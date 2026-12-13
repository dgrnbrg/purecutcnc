/**
 * Copyright 2026 Franja (Frank) Povazanj
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * Tiled GPU HeightMap Rasterizer + `#1050` CPU Sub-Cell Thin-Fin Hybrid Pass
 * + 16M-Cell Binary Undercut-Slab Rasterizer.
 *
 * - Pass 1 (GPU): Orthographic Z-up triangle hardware rasterization into `R32F`
 *   using `MAX_EXT` (`EXT_float_blend`) or `DEPTH_COMPONENT32F` (`gl.GREATER`),
 *   or WebGPU WGSL `atomicMax` via order-preserving sortable float keys.
 * - Pass 2 (CPU `#1050` hybrid): Sub-cell / narrow triangles (`minAxisSpan < cellSize`
 *   or narrow altitude) that miss every cell center run through the `#1050`
 *   1%-local-peak clipped-maximum pass over the read-back centre-sampled map,
 *   preserving thin `0.02 mm` vertical fins with zero MSAA misses.
 * - Undercut-slab rasterizer: Z-clips triangles into `[low, high]` and runs
 *   exact 2D SAT cell-box vs. triangle rasterization over `512 x 512` tiles up
 *   to `16,000,000` cells, updating `marked`, `rowFirst`, `rowLast`, and the
 *   `64 x 64` `activeTiles` bitset.
 */

import {
  GPU_BUFFER_USAGE,
  GPU_MAP_MODE,
  recordGpuKernelDispatch,
  runWithWebgl2Scope,
  withWebgpuGpuLease,
  type DisposableGpuScope,
  type GpuProviderLike,
  type OffscreenCanvasLike,
  type Webgl2GpuBatchScope,
  type Webgl2Lease,
} from './lease'
import { planHaloTiles, stitchHaloTile } from './tiling'

export const GPU_HEIGHTMAP_MIN_CELLS = 65_536
export const GPU_HEIGHTMAP_TILE_INTERIOR = 512
export const GPU_HEIGHTMAP_EMPTY_SENTINEL = -1e38
const THIN_FEATURE_PEAK_FRACTION = 0.01

export interface HeightMapGpuResult {
  readonly data: Float32Array
  readonly width: number
  readonly height: number
  readonly originX: number
  readonly originY: number
  readonly cellSize: number
  readonly cellRise?: number
  readonly backend: 'webgpu' | 'webgl2'
  readonly tileCount: number
  readonly thinCandidateCount: number
  readonly thinClipAppliedCount: number
}

export interface ThinFinHybridHooks {
  readonly buildPeakLimitMap: (
    data: Float32Array,
    width: number,
    height: number,
    minRow: number,
    maxRow: number,
    minCol: number,
    maxCol: number,
    coverageBit: 1 | 2,
  ) => Float32Array
  readonly triangleMaxZInCell: (
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number,
    cx: number,
    cy: number,
    cz: number,
    minX: number,
    minY: number,
    maxX: number,
    maxY: number,
  ) => number
  readonly thinFeaturePeakThreshold: (cellSize: number) => number
}

export interface HeightMapGpuOptions {
  readonly minCells?: number
  readonly tileInterior?: number
  readonly trackCellRise?: boolean
  readonly triangles?: Uint32Array
  readonly forceGpu?: boolean
  readonly forceSoftwareGpu?: boolean
  readonly skipThinFinHybrid?: boolean
  readonly batchScope?: Webgl2GpuBatchScope
  readonly createCanvas?: (width: number, height: number) => OffscreenCanvasLike
  readonly thinFinHooks?: ThinFinHybridHooks
  readonly gpu?: GpuProviderLike
}

export interface UndercutSlabTriangle {
  readonly p0: { readonly x: number; readonly y: number; readonly z: number }
  readonly p1: { readonly x: number; readonly y: number; readonly z: number }
  readonly p2: { readonly x: number; readonly y: number; readonly z: number }
  readonly minZ: number
  readonly maxZ: number
}

export interface UndercutSlabGpuOptions {
  readonly minCells?: number
  readonly tileInterior?: number
  readonly forceGpu?: boolean
  readonly forceSoftwareGpu?: boolean
  readonly batchScope?: Webgl2GpuBatchScope
  readonly createCanvas?: (width: number, height: number) => OffscreenCanvasLike
}

export interface UndercutSlabGpuResult {
  readonly any: boolean
  readonly backend: 'webgl2'
  readonly tileCount: number
}

// ── WebGL2 & WebGPU Shader Sources ──────────────────────────────────────────

const HEIGHTMAP_BLEND_VS_GLSL = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
uniform vec2 uTileOrigin;
uniform vec2 uTileSpan;
out float vZ;
void main() {
  vec2 uv = (aPos.xy - uTileOrigin) / uTileSpan;
  gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
  vZ = aPos.z;
}
`

const HEIGHTMAP_BLEND_FS_GLSL = `#version 300 es
precision highp float;
in float vZ;
out vec4 outColor;
void main() {
  outColor = vec4(vZ, 0.0, 0.0, 1.0);
}
`

const HEIGHTMAP_DEPTH_VS_GLSL = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
uniform vec2 uTileOrigin;
uniform vec2 uTileSpan;
uniform float uZMin;
uniform float uInvZSpan;
out float vZ;
void main() {
  vec2 uv = (aPos.xy - uTileOrigin) / uTileSpan;
  float zNorm = clamp((aPos.z - uZMin) * uInvZSpan, 0.0, 1.0);
  gl_Position = vec4(uv * 2.0 - 1.0, zNorm * 2.0 - 1.0, 1.0);
  vZ = aPos.z;
}
`

const HEIGHTMAP_EDGE_BLEND_VS_GLSL = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aEndA;
layout(location = 1) in vec3 aEndB;
uniform vec2 uTilePixels;
flat out vec3 vEndA;
flat out vec3 vEndB;
void main() {
  vec2 uv = aEndA.xy / uTilePixels;
  gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
  vEndA = aEndA;
  vEndB = aEndB;
}
`

const HEIGHTMAP_EDGE_DEPTH_VS_GLSL = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aEndA;
layout(location = 1) in vec3 aEndB;
uniform vec2 uTilePixels;
uniform float uZMin;
uniform float uInvZSpan;
flat out vec3 vEndA;
flat out vec3 vEndB;
void main() {
  vec2 uv = aEndA.xy / uTilePixels;
  float zNorm = clamp((aEndA.z - uZMin) * uInvZSpan, 0.0, 1.0);
  gl_Position = vec4(uv * 2.0 - 1.0, zNorm * 2.0 - 1.0, 1.0);
  vEndA = aEndA;
  vEndB = aEndB;
}
`

const HEIGHTMAP_EDGE_FS_GLSL = `#version 300 es
precision highp float;
flat in vec3 vEndA;
flat in vec3 vEndB;
out vec4 outColor;
void main() {
  vec2 p = gl_FragCoord.xy;
  vec2 ab = vEndB.xy - vEndA.xy;
  float lenSq = dot(ab, ab);
  if (lenSq <= 1e-12) {
    vec2 dp = p - vEndA.xy;
    if (dot(dp, dp) > 4e-8) discard;
    outColor = vec4(max(vEndA.z, vEndB.z), 0.0, 0.0, 1.0);
    return;
  }
  vec2 ap = p - vEndA.xy;
  float t = dot(ap, ab) / lenSq;
  if (t < -1e-4 || t > 1.0 + 1e-4) discard;
  float crossVal = ap.x * ab.y - ap.y * ab.x;
  float perpSq = (crossVal * crossVal) / lenSq;
  if (perpSq > 4e-8) discard;
  float z = mix(vEndA.z, vEndB.z, clamp(t, 0.0, 1.0));
  outColor = vec4(z, 0.0, 0.0, 1.0);
}
`

export const HEIGHTMAP_WGSL_SHADER = /* wgsl */ `
struct Params {
  width: u32,
  height: u32,
  triCount: u32,
  _pad: u32,
  originX: f32,
  originY: f32,
  cellSize: f32,
  _pad2: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> triVerts: array<f32>;
@group(0) @binding(2) var<storage, read_write> heightBits: array<atomic<u32>>;

fn floatToOrderedUint(v: f32) -> u32 {
  let b = bitcast<u32>(v);
  let mask = select(0x80000000u, 0xFFFFFFFFu, (b & 0x80000000u) != 0u);
  return b ^ mask;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= params.triCount) {
    return;
  }
  let base = t * 9u;
  let v0x = triVerts[base + 0u];
  let v0y = triVerts[base + 1u];
  let v0z = triVerts[base + 2u];
  let v1x = triVerts[base + 3u];
  let v1y = triVerts[base + 4u];
  let v1z = triVerts[base + 5u];
  let v2x = triVerts[base + 6u];
  let v2y = triVerts[base + 7u];
  let v2z = triVerts[base + 8u];

  let e0x = v1x - v0x;
  let e0y = v1y - v0y;
  let e1x = v2x - v0x;
  let e1y = v2y - v0y;
  let denom = e0x * e1y - e0y * e1x;
  if (abs(denom) < 1e-15) {
    return;
  }

  let tMinX = min(v0x, min(v1x, v2x));
  let tMaxX = max(v0x, max(v1x, v2x));
  let tMinY = min(v0y, min(v1y, v2y));
  let tMaxY = max(v0y, max(v1y, v2y));

  let cStart = max(0, i32(floor((tMinX - params.originX) / params.cellSize)));
  let cEnd = min(i32(params.width) - 1, i32(floor((tMaxX - params.originX) / params.cellSize)));
  let rStart = max(0, i32(floor((tMinY - params.originY) / params.cellSize)));
  let rEnd = min(i32(params.height) - 1, i32(floor((tMaxY - params.originY) / params.cellSize)));
  if (cStart > cEnd || rStart > rEnd) {
    return;
  }

  for (var r = rStart; r <= rEnd; r = r + 1) {
    let cy = params.originY + (f32(r) + 0.5) * params.cellSize;
    for (var c = cStart; c <= cEnd; c = c + 1) {
      let cx = params.originX + (f32(c) + 0.5) * params.cellSize;
      let px = cx - v0x;
      let py = cy - v0y;
      let u = (px * e1y - py * e1x) / denom;
      let v = (py * e0x - px * e0y) / denom;
      if (u < 0.0 || v < 0.0 || u + v > 1.0) {
        continue;
      }
      let w = 1.0 - u - v;
      let z = w * v0z + u * v1z + v * v2z;
      let idx = u32(r) * params.width + u32(c);
      atomicMax(&heightBits[idx], floatToOrderedUint(z));
    }
  }
}
`

const UNDERCUT_SLAB_VS_GLSL = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aQuadCell;
layout(location = 1) in vec2 aV0;
layout(location = 2) in vec2 aV1;
layout(location = 3) in vec2 aV2;
uniform vec2 uTileDims;
out vec2 vV0;
out vec2 vV1;
out vec2 vV2;
void main() {
  vec2 uv = aQuadCell / uTileDims;
  gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
  vV0 = aV0;
  vV1 = aV1;
  vV2 = aV2;
}
`

const UNDERCUT_SLAB_FS_GLSL = `#version 300 es
precision highp float;
in vec2 vV0;
in vec2 vV1;
in vec2 vV2;
out vec4 outColor;

bool boxOutsideEdge(vec2 a, vec2 b, vec2 center) {
  vec2 e = b - a;
  vec2 n = vec2(e.y, -e.x);
  vec2 support = center + vec2(n.x >= 0.0 ? -0.5 : 0.5, n.y >= 0.0 ? -0.5 : 0.5);
  return dot(n, support - a) > 1e-6;
}

bool segmentIntersectsBox(vec2 p, vec2 q, vec2 center) {
  if (max(p.x, q.x) < center.x - 0.5 || min(p.x, q.x) > center.x + 0.5 ||
      max(p.y, q.y) < center.y - 0.5 || min(p.y, q.y) > center.y + 0.5) {
    return false;
  }
  vec2 d = q - p;
  vec2 n = vec2(d.y, -d.x);
  float r = 0.5 * (abs(n.x) + abs(n.y));
  return abs(dot(n, center - p)) <= r + 1e-6;
}

void main() {
  vec2 center = gl_FragCoord.xy;
  vec2 bMin = min(vV0, min(vV1, vV2));
  vec2 bMax = max(vV0, max(vV1, vV2));
  if (bMax.x < center.x - 0.5 || bMin.x > center.x + 0.5 ||
      bMax.y < center.y - 0.5 || bMin.y > center.y + 0.5) {
    discard;
  }
  vec2 a = vV0;
  vec2 b = vV1;
  vec2 c = vV2;
  float area2 = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
  if (area2 < 0.0) {
    vec2 tmp = b;
    b = c;
    c = tmp;
  }
  if (abs(area2) >= 1e-12) {
    if (boxOutsideEdge(a, b, center) || boxOutsideEdge(b, c, center) || boxOutsideEdge(c, a, center)) {
      discard;
    }
  } else {
    if (!segmentIntersectsBox(a, b, center) &&
        !segmentIntersectsBox(b, c, center) &&
        !segmentIntersectsBox(c, a, center)) {
      discard;
    }
  }
  outColor = vec4(1.0, 0.0, 0.0, 1.0);
}
`

// ── Self-Contained #1050 Clipping & Peak Helpers ────────────────────────────

const CLIP_VERTICES = 8
const clipA = new Float64Array(CLIP_VERTICES * 3)
const clipB = new Float64Array(CLIP_VERTICES * 3)

function clipPolygonAtEdgeLocal(
  src: Float64Array,
  srcCount: number,
  axis: 0 | 1,
  limit: number,
  keepAbove: boolean,
  dst: Float64Array,
): number {
  let out = 0
  let prev = srcCount - 1
  let prevX = src[prev * 3]
  let prevY = src[prev * 3 + 1]
  let prevZ = src[prev * 3 + 2]
  let prevInside = keepAbove
    ? (axis === 0 ? prevX : prevY) >= limit
    : (axis === 0 ? prevX : prevY) <= limit
  for (let v = 0; v < srcCount; v += 1) {
    const curX = src[v * 3]
    const curY = src[v * 3 + 1]
    const curZ = src[v * 3 + 2]
    const curCoord = axis === 0 ? curX : curY
    const inside = keepAbove ? curCoord >= limit : curCoord <= limit
    if (inside !== prevInside) {
      const prevCoord = axis === 0 ? prevX : prevY
      const denom = curCoord - prevCoord
      const t = denom !== 0 ? (limit - prevCoord) / denom : 0
      dst[out * 3] = prevX + (curX - prevX) * t
      dst[out * 3 + 1] = prevY + (curY - prevY) * t
      dst[out * 3 + 2] = prevZ + (curZ - prevZ) * t
      out += 1
    }
    if (inside) {
      dst[out * 3] = curX
      dst[out * 3 + 1] = curY
      dst[out * 3 + 2] = curZ
      out += 1
    }
    prev = v
    prevX = curX
    prevY = curY
    prevZ = curZ
    prevInside = inside
  }
  return out
}

function defaultTriangleMaxZInCell(
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  cx: number,
  cy: number,
  cz: number,
  minX: number,
  minY: number,
  maxX: number,
  maxY: number,
): number {
  clipA[0] = ax; clipA[1] = ay; clipA[2] = az
  clipA[3] = bx; clipA[4] = by; clipA[5] = bz
  clipA[6] = cx; clipA[7] = cy; clipA[8] = cz
  let count = clipPolygonAtEdgeLocal(clipA, 3, 0, minX, true, clipB)
  if (count === 0) return Number.NEGATIVE_INFINITY
  count = clipPolygonAtEdgeLocal(clipB, count, 0, maxX, false, clipA)
  if (count === 0) return Number.NEGATIVE_INFINITY
  count = clipPolygonAtEdgeLocal(clipA, count, 1, minY, true, clipB)
  if (count === 0) return Number.NEGATIVE_INFINITY
  count = clipPolygonAtEdgeLocal(clipB, count, 1, maxY, false, clipA)
  if (count === 0) return Number.NEGATIVE_INFINITY
  let area2 = 0
  for (let v = 0; v < count; v += 1) {
    const next = (v + 1) % count
    area2 += clipA[v * 3] * clipA[next * 3 + 1] - clipA[next * 3] * clipA[v * 3 + 1]
  }
  if (!(Math.abs(area2) > 1e-12 * (maxX - minX) * (maxY - minY))) {
    return Number.NEGATIVE_INFINITY
  }
  let maxZ = Number.NEGATIVE_INFINITY
  for (let v = 0; v < count; v += 1) {
    const z = clipA[v * 3 + 2]
    if (z > maxZ) maxZ = z
  }
  return maxZ
}

function defaultBuildPeakLimitMap(
  data: Float32Array,
  width: number,
  height: number,
  minRow: number,
  maxRow: number,
  minCol: number,
  maxCol: number,
): Float32Array {
  const limit = new Float32Array(width * height)
  for (let row = minRow; row <= maxRow; row += 1) {
    const nr0 = Math.max(0, row - 1)
    const nr1 = Math.min(height - 1, row + 1)
    for (let col = minCol; col <= maxCol; col += 1) {
      const nc0 = Math.max(0, col - 1)
      const nc1 = Math.min(width - 1, col + 1)
      let m = Number.NEGATIVE_INFINITY
      for (let nr = nr0; nr <= nr1; nr += 1) {
        const off = nr * width
        for (let nc = nc0; nc <= nc1; nc += 1) {
          const z = data[off + nc]
          if (z > m) m = z
        }
      }
      limit[row * width + col] = m
    }
  }
  return limit
}

// ── WebGL2 Helpers ──────────────────────────────────────────────────────────

function compileWebgl2Program(
  lease: Webgl2Lease,
  vsSource: string,
  fsSource: string,
): WebGLProgram {
  const { gl, scope } = lease
  const vs = gl.createShader(gl.VERTEX_SHADER)
  const fs = gl.createShader(gl.FRAGMENT_SHADER)
  if (!vs || !fs) throw new Error('Failed to create WebGL2 shader')
  scope.trackShader(vs)
  scope.trackShader(fs)

  gl.shaderSource(vs, vsSource)
  gl.compileShader(vs)
  if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
    throw new Error(`Vertex shader compile failed: ${gl.getShaderInfoLog(vs) ?? 'unknown'}`)
  }

  gl.shaderSource(fs, fsSource)
  gl.compileShader(fs)
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
    throw new Error(`Fragment shader compile failed: ${gl.getShaderInfoLog(fs) ?? 'unknown'}`)
  }

  const program = gl.createProgram()
  if (!program) throw new Error('Failed to create WebGL2 program')
  scope.trackProgram(program)
  gl.attachShader(program, vs)
  gl.attachShader(program, fs)
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(`Program link failed: ${gl.getProgramInfoLog(program) ?? 'unknown'}`)
  }
  return program
}

function createRenderTexture(
  lease: Webgl2Lease,
  width: number,
  height: number,
  internalFormat: number,
  format: number,
  type: number,
  scope: DisposableGpuScope = lease.scope,
): WebGLTexture {
  const { gl } = lease
  const tex = gl.createTexture()
  if (!tex) throw new Error('Failed to create WebGL2 texture')
  scope.trackTexture(tex)
  gl.bindTexture(gl.TEXTURE_2D, tex)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, width, height, 0, format, type, null)
  return tex
}

function assertFboComplete(gl: WebGL2RenderingContext): void {
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER)
  if (status !== gl.FRAMEBUFFER_COMPLETE) {
    throw new Error(`Incomplete WebGL2 framebuffer: 0x${status.toString(16)}`)
  }
}

// ── HeightMap Preparation & #1050 Hybrid Pass ───────────────────────────────

const EDGE_BATCH_MAX_TRIS = 16_384
const scratchEdgeBuf = new Float32Array(EDGE_BATCH_MAX_TRIS * 36)
let scratchReadRgbaF32 = new Float32Array(0)
let scratchTileFloatOut = new Float32Array(0)
let scratchTileIndexBuf = new Uint32Array(0)
let scratchActiveTris = new Int32Array(0)
let scratchSubsetIndexBuf = new Uint32Array(0)

function getReadRgbaF32Scratch(needed: number): Float32Array {
  if (scratchReadRgbaF32.length < needed) scratchReadRgbaF32 = new Float32Array(needed)
  return scratchReadRgbaF32
}

function getTileFloatOutScratch(needed: number): Float32Array {
  if (scratchTileFloatOut.length < needed) scratchTileFloatOut = new Float32Array(needed)
  return scratchTileFloatOut
}

function getTileIndexScratch(needed: number): Uint32Array {
  if (scratchTileIndexBuf.length < needed) scratchTileIndexBuf = new Uint32Array(needed)
  return scratchTileIndexBuf
}

function getActiveTrisScratch(needed: number): Int32Array {
  if (scratchActiveTris.length < needed) scratchActiveTris = new Int32Array(needed)
  return scratchActiveTris
}

function getSubsetIndexScratch(needed: number): Uint32Array {
  if (scratchSubsetIndexBuf.length < needed) scratchSubsetIndexBuf = new Uint32Array(needed)
  return scratchSubsetIndexBuf
}

function ensureUnsharedF32(arr: Float32Array): Float32Array {
  if (typeof SharedArrayBuffer !== 'undefined' && arr.buffer instanceof SharedArrayBuffer) {
    return new Float32Array(arr)
  }
  return arr
}

function ensureUnsharedU32(arr: Uint32Array, length = arr.length): Uint32Array {
  const view = length === arr.length ? arr : arr.subarray(0, length)
  if (typeof SharedArrayBuffer !== 'undefined' && view.buffer instanceof SharedArrayBuffer) {
    return new Uint32Array(view)
  }
  return view
}

interface PreparedHeightMapMesh {
  readonly width: number
  readonly height: number
  readonly zMin: number
  readonly zMax: number
  readonly tileTris: number[][]
  readonly activeTris: Int32Array
  readonly activeTriCount: number
  readonly thinTriangles: number[]
  readonly cellRise: number
}

function triangleCoversAnyCellCenter(
  v0x: number,
  v0y: number,
  e0x: number,
  e0y: number,
  e1x: number,
  e1y: number,
  denom: number,
  colStart: number,
  colEnd: number,
  rowStart: number,
  rowEnd: number,
  originX: number,
  originY: number,
  cellSize: number,
): boolean {
  const e2x = e1x - e0x
  const e2y = e1y - e0y
  const sumEdgeSq = e0x * e0x + e0y * e0y + e1x * e1x + e1y * e1y + e2x * e2x + e2y * e2y
  // Sound Cauchy-Schwarz pre-sqrt bound: (|e0|+|e1|+|e2|)^2 <= 3 * (e0^2 + e1^2 + e2^2),
  // so denom^2 > 3 * sumEdgeSq * (0.75 * cellSize)^2 guarantees inradius > 0.75 * cellSize
  // (> cellSize / sqrt(2)) and therefore an enclosed cell center without any sqrt/hypot.
  if (denom * denom > 3 * sumEdgeSq * (0.5625 * cellSize * cellSize)) {
    return true
  }
  for (let row = rowStart; row <= rowEnd; row += 1) {
    const cy = originY + (row + 0.5) * cellSize
    const py = cy - v0y
    for (let col = colStart; col <= colEnd; col += 1) {
      const cx = originX + (col + 0.5) * cellSize
      const px = cx - v0x
      const u = (px * e1y - py * e1x) / denom
      const v = (py * e0x - px * e0y) / denom
      if (u >= 0 && v >= 0 && u + v <= 1) {
        return true
      }
    }
  }
  return false
}

function prepareHeightMapTiles(
  positions: Float32Array,
  index: Uint32Array,
  bbox: { minX: number; maxX: number; minY: number; maxY: number },
  cellSize: number,
  width: number,
  height: number,
  tileInterior: number,
  options: HeightMapGpuOptions,
  singleTile: boolean,
  computeZRange: boolean,
): PreparedHeightMapMesh {
  const tileCols = singleTile ? 1 : Math.ceil(width / tileInterior)
  const tileRows = singleTile ? 1 : Math.ceil(height / tileInterior)
  const tileTris: number[][] = singleTile
    ? []
    : Array.from({ length: tileCols * tileRows }, () => [])
  const thinTriangles: number[] = []

  const triangles = options.triangles
  const triCount = triangles ? triangles.length : Math.floor(index.length / 3)
  const activeTris = singleTile ? getActiveTrisScratch(triCount) : scratchActiveTris
  let activeTriCount = 0

  const trackRise = options.trackCellRise === true
  let cellRise = 0
  let zMin = Number.POSITIVE_INFINITY
  let zMax = Number.NEGATIVE_INFINITY
  const invCellSize = 1 / cellSize
  const minX = bbox.minX
  const minY = bbox.minY

  for (let t = 0; t < triCount; t += 1) {
    const i = triangles ? triangles[t] : t * 3
    const i0 = index[i] * 3
    const i1 = index[i + 1] * 3
    const i2 = index[i + 2] * 3

    const v0x = positions[i0], v0y = positions[i0 + 1]
    const v1x = positions[i1], v1y = positions[i1 + 1]
    const v2x = positions[i2], v2y = positions[i2 + 1]

    const tMinX = v0x < v1x ? (v0x < v2x ? v0x : v2x) : (v1x < v2x ? v1x : v2x)
    const tMaxX = v0x > v1x ? (v0x > v2x ? v0x : v2x) : (v1x > v2x ? v1x : v2x)
    const tMinY = v0y < v1y ? (v0y < v2y ? v0y : v2y) : (v1y < v2y ? v1y : v2y)
    const tMaxY = v0y > v1y ? (v0y > v2y ? v0y : v2y) : (v1y > v2y ? v1y : v2y)

    const colStart = Math.max(0, Math.floor((tMinX - minX) * invCellSize))
    const colEnd = Math.min(width - 1, Math.floor((tMaxX - minX) * invCellSize))
    const rowStart = Math.max(0, Math.floor((tMinY - minY) * invCellSize))
    const rowEnd = Math.min(height - 1, Math.floor((tMaxY - minY) * invCellSize))
    if (colStart > colEnd || rowStart > rowEnd) continue

    const e0x = v1x - v0x, e0y = v1y - v0y
    const e1x = v2x - v0x, e1y = v2y - v0y
    const denom = e0x * e1y - e0y * e1x
    if (Math.abs(denom) < 1e-15) continue

    if (computeZRange) {
      const v0z = positions[i0 + 2], v1z = positions[i1 + 2], v2z = positions[i2 + 2]
      const tMinZ = Math.min(v0z, v1z, v2z)
      const tMaxZ = Math.max(v0z, v1z, v2z)
      if (tMinZ < zMin) zMin = tMinZ
      if (tMaxZ > zMax) zMax = tMaxZ
    }

    if (
      !triangleCoversAnyCellCenter(
        v0x,
        v0y,
        e0x,
        e0y,
        e1x,
        e1y,
        denom,
        colStart,
        colEnd,
        rowStart,
        rowEnd,
        minX,
        minY,
        cellSize,
      )
    ) {
      thinTriangles.push(i)
    } else if (trackRise) {
      const v0z = positions[i0 + 2], v1z = positions[i1 + 2], v2z = positions[i2 + 2]
      const dz0 = v1z - v0z
      const dz1 = v2z - v0z
      const dzdx = (dz0 * e1y - dz1 * e0y) / denom
      const dzdy = (dz1 * e0x - dz0 * e1x) / denom
      const rise = ((Math.abs(dzdx) + Math.abs(dzdy)) * cellSize) / 2
      if (Number.isFinite(rise) && rise > cellRise) cellRise = rise
    }

    if (singleTile) {
      activeTris[activeTriCount] = i
      activeTriCount += 1
    } else {
      const tc0 = Math.floor(colStart / tileInterior)
      const tc1 = Math.floor(colEnd / tileInterior)
      const tr0 = Math.floor(rowStart / tileInterior)
      const tr1 = Math.floor(rowEnd / tileInterior)
      for (let tr = tr0; tr <= tr1; tr += 1) {
        const rowBase = tr * tileCols
        for (let tc = tc0; tc <= tc1; tc += 1) {
          tileTris[rowBase + tc].push(i)
        }
      }
    }
  }

  return { width, height, zMin, zMax, tileTris, activeTris, activeTriCount, thinTriangles, cellRise }
}

function runThinFeatureHybridPass(
  data: Float32Array,
  positions: Float32Array,
  index: Uint32Array,
  bbox: { minX: number; maxX: number; minY: number; maxY: number },
  cellSize: number,
  width: number,
  height: number,
  thinTriangles: readonly number[],
  trackCellRise: boolean,
  initialCellRise: number,
  hooks?: ThinFinHybridHooks,
): { cellRise: number; thinClipAppliedCount: number } {
  if (thinTriangles.length === 0) {
    return { cellRise: initialCellRise, thinClipAppliedCount: 0 }
  }

  let cellRise = initialCellRise
  const noCentreTris: number[] = []

  for (let k = 0; k < thinTriangles.length; k += 1) {
    const i = thinTriangles[k]
    const i0 = index[i] * 3
    const i1 = index[i + 1] * 3
    const i2 = index[i + 2] * 3

    const v0x = positions[i0], v0y = positions[i0 + 1], v0z = positions[i0 + 2]
    const v1x = positions[i1], v1y = positions[i1 + 1], v1z = positions[i1 + 2]
    const v2x = positions[i2], v2y = positions[i2 + 1], v2z = positions[i2 + 2]

    const tMinX = Math.min(v0x, v1x, v2x)
    const tMaxX = Math.max(v0x, v1x, v2x)
    const tMinY = Math.min(v0y, v1y, v2y)
    const tMaxY = Math.max(v0y, v1y, v2y)

    const colStart = Math.max(0, Math.floor((tMinX - bbox.minX) / cellSize))
    const colEnd = Math.min(width - 1, Math.floor((tMaxX - bbox.minX) / cellSize))
    const rowStart = Math.max(0, Math.floor((tMinY - bbox.minY) / cellSize))
    const rowEnd = Math.min(height - 1, Math.floor((tMaxY - bbox.minY) / cellSize))
    if (colStart > colEnd || rowStart > rowEnd) continue

    const e0x = v1x - v0x, e0y = v1y - v0y
    const e1x = v2x - v0x, e1y = v2y - v0y
    const denom = e0x * e1y - e0y * e1x
    if (Math.abs(denom) < 1e-15) continue

    let touched = false
    for (let row = rowStart; row <= rowEnd; row += 1) {
      const cy = bbox.minY + (row + 0.5) * cellSize
      const rowOff = row * width
      for (let col = colStart; col <= colEnd; col += 1) {
        const cx = bbox.minX + (col + 0.5) * cellSize
        const px = cx - v0x
        const py = cy - v0y
        const u = (px * e1y - py * e1x) / denom
        const v = (py * e0x - px * e0y) / denom
        if (u < 0 || v < 0 || u + v > 1) continue
        const w = 1 - u - v
        const z = w * v0z + u * v1z + v * v2z
        const idx = rowOff + col
        if (z > data[idx]) data[idx] = z
        touched = true
      }
    }

    if (touched) {
      if (trackCellRise) {
        const dz0 = v1z - v0z
        const dz1 = v2z - v0z
        const dzdx = (dz0 * e1y - dz1 * e0y) / denom
        const dzdy = (dz1 * e0x - dz0 * e1x) / denom
        const rise = ((Math.abs(dzdx) + Math.abs(dzdy)) * cellSize) / 2
        if (Number.isFinite(rise) && rise > cellRise) cellRise = rise
      }
    } else {
      noCentreTris.push(i)
    }
  }

  if (noCentreTris.length === 0) {
    return { cellRise, thinClipAppliedCount: 0 }
  }

  const peakThreshold = hooks
    ? hooks.thinFeaturePeakThreshold(cellSize)
    : cellSize * THIN_FEATURE_PEAK_FRACTION
  const peakLimit = hooks
    ? hooks.buildPeakLimitMap(data, width, height, 0, height - 1, 0, width - 1, 1)
    : defaultBuildPeakLimitMap(data, width, height, 0, height - 1, 0, width - 1)
  const clipFn = hooks ? hooks.triangleMaxZInCell : defaultTriangleMaxZInCell

  let thinClipAppliedCount = 0
  for (let k = 0; k < noCentreTris.length; k += 1) {
    const i = noCentreTris[k]
    const i0 = index[i] * 3
    const i1 = index[i + 1] * 3
    const i2 = index[i + 2] * 3

    const v0x = positions[i0], v0y = positions[i0 + 1], v0z = positions[i0 + 2]
    const v1x = positions[i1], v1y = positions[i1 + 1], v1z = positions[i1 + 2]
    const v2x = positions[i2], v2y = positions[i2 + 1], v2z = positions[i2 + 2]

    const tMinX = Math.min(v0x, v1x, v2x)
    const tMaxX = Math.max(v0x, v1x, v2x)
    const tMinY = Math.min(v0y, v1y, v2y)
    const tMaxY = Math.max(v0y, v1y, v2y)
    const triMaxZ = Math.max(v0z, v1z, v2z)

    const colStart = Math.max(0, Math.floor((tMinX - bbox.minX) / cellSize))
    const colEnd = Math.min(width - 1, Math.floor((tMaxX - bbox.minX) / cellSize))
    const rowStart = Math.max(0, Math.floor((tMinY - bbox.minY) / cellSize))
    const rowEnd = Math.min(height - 1, Math.floor((tMaxY - bbox.minY) / cellSize))
    if (colStart > colEnd || rowStart > rowEnd) continue

    let possible = false
    for (let row = rowStart; row <= rowEnd && !possible; row += 1) {
      const rowOff = row * width
      for (let col = colStart; col <= colEnd; col += 1) {
        if (triMaxZ > peakLimit[rowOff + col] + peakThreshold) {
          possible = true
          break
        }
      }
    }
    if (!possible) continue

    for (let row = rowStart; row <= rowEnd; row += 1) {
      const cellMinY = bbox.minY + row * cellSize
      const rowOff = row * width
      for (let col = colStart; col <= colEnd; col += 1) {
        const idx = rowOff + col
        if (!(triMaxZ > peakLimit[idx] + peakThreshold)) continue
        const cellMinX = bbox.minX + col * cellSize
        const exact = clipFn(
          v0x, v0y, v0z,
          v1x, v1y, v1z,
          v2x, v2y, v2z,
          cellMinX, cellMinY, cellMinX + cellSize, cellMinY + cellSize,
        )
        if (exact === Number.NEGATIVE_INFINITY) continue
        if (!(exact > peakLimit[idx] + peakThreshold)) continue
        if (exact > data[idx]) {
          data[idx] = exact
          thinClipAppliedCount += 1
        }
      }
    }
  }

  return { cellRise, thinClipAppliedCount }
}

// ── Synchronous WebGL2 HeightMap Rasterizer ─────────────────────────────────

/**
 * Opportunistically rasterize a 3D `HeightMap` on the GPU using an exclusive
 * `OffscreenCanvas` WebGL2 lease + `#1050` CPU sub-cell thin-fin hybrid pass.
 *
 * Returns `null` cleanly when the grid is below threshold, GPU is unavailable,
 * or a software rasterizer is rejected.
 */
export function tryRasterizeHeightMapGpu(
  positions: Float32Array,
  index: Uint32Array,
  bbox: { minX: number; maxX: number; minY: number; maxY: number },
  cellSize: number,
  options: HeightMapGpuOptions = {},
): HeightMapGpuResult | null {
  const minCells = options.minCells ?? GPU_HEIGHTMAP_MIN_CELLS
  const width = Math.max(1, Math.ceil((bbox.maxX - bbox.minX) / cellSize))
  const height = Math.max(1, Math.ceil((bbox.maxY - bbox.minY) / cellSize))
  if (width * height < minCells && options.forceGpu !== true) {
    return null
  }

  let leaseResult: {
    data: Float32Array
    tileCount: number
    thinTriangles: number[]
    cellRise: number
  } | null = null
  try {
    leaseResult = runWithWebgl2Scope(
      options.batchScope,
      {
        width: Math.min(512, width),
        height: Math.min(512, height),
        minTextureSize: Math.min(512, Math.max(width, height)),
        forceSoftwareGpu: options.forceSoftwareGpu,
        requireBlendMinMax: true,
        createCanvas: options.createCanvas,
      },
      (lease, callScope, batch) => {
        const { gl, capabilities, blendMinMaxExt } = lease
        const effectiveTileInterior = Math.max(
          1,
          Math.floor(
            options.tileInterior
              ?? (width <= 1024 && height <= 1024 && capabilities.maxTextureSize >= 1024
                ? 1024
                : GPU_HEIGHTMAP_TILE_INTERIOR),
          ),
        )
        const plan = planHaloTiles(width, height, effectiveTileInterior, 0)
        if (
          plan.maxPaddedWidth > capabilities.maxTextureSize
          || plan.maxPaddedHeight > capabilities.maxTextureSize
        ) {
          throw new Error('HeightMap tile dimensions exceed MAX_TEXTURE_SIZE')
        }

        const singleTile = plan.tiles.length === 1
        const useFloatBlend = capabilities.hasFloatBlend
        const prepared = prepareHeightMapTiles(
          positions,
          index,
          bbox,
          cellSize,
          width,
          height,
          effectiveTileInterior,
          options,
          singleTile,
          !useFloatBlend,
        )

        if (singleTile && prepared.activeTriCount === 0) {
          const empty = new Float32Array(width * height)
          empty.fill(Number.NEGATIVE_INFINITY)
          return {
            data: empty,
            tileCount: 1,
            thinTriangles: prepared.thinTriangles,
            cellRise: prepared.cellRise,
          }
        }

        const mainProgKey = useFloatBlend ? 'heightmap:main:blend' : 'heightmap:main:depth'
        const edgeProgKey = useFloatBlend ? 'heightmap:edge:blend' : 'heightmap:edge:depth'
        const mainVs = useFloatBlend ? HEIGHTMAP_BLEND_VS_GLSL : HEIGHTMAP_DEPTH_VS_GLSL
        const edgeVs = useFloatBlend ? HEIGHTMAP_EDGE_BLEND_VS_GLSL : HEIGHTMAP_EDGE_DEPTH_VS_GLSL
        const program = batch !== null
          ? batch.getOrCreateProgram(mainProgKey, (l) =>
              compileWebgl2Program(l, mainVs, HEIGHTMAP_BLEND_FS_GLSL))
          : compileWebgl2Program(lease, mainVs, HEIGHTMAP_BLEND_FS_GLSL)
        const edgeProgram = batch !== null
          ? batch.getOrCreateProgram(edgeProgKey, (l) =>
              compileWebgl2Program(l, edgeVs, HEIGHTMAP_EDGE_FS_GLSL))
          : compileWebgl2Program(lease, edgeVs, HEIGHTMAP_EDGE_FS_GLSL)
        if (!program || !edgeProgram) {
          throw new Error('Failed to create WebGL2 HeightMap programs')
        }

        const fbo = gl.createFramebuffer()
        const vbo = gl.createBuffer()
        const ebo = gl.createBuffer()
        const edgeVbo = gl.createBuffer()
        const vao = gl.createVertexArray()
        const edgeVao = gl.createVertexArray()
        if (!fbo || !vbo || !ebo || !edgeVbo || !vao || !edgeVao) {
          throw new Error('Failed to create WebGL2 HeightMap objects')
        }
        callScope.trackFramebuffer(fbo)
        callScope.trackBuffer(vbo)
        callScope.trackBuffer(ebo)
        callScope.trackBuffer(edgeVbo)
        callScope.trackVertexArray(vao)
        callScope.trackVertexArray(edgeVao)

        const texW = plan.maxPaddedWidth
        const texH = plan.maxPaddedHeight
        const colorTex = createRenderTexture(lease, texW, texH, gl.R32F, gl.RED, gl.FLOAT, callScope)
        const depthTex = useFloatBlend
          ? null
          : createRenderTexture(
              lease,
              texW,
              texH,
              gl.DEPTH_COMPONENT32F,
              gl.DEPTH_COMPONENT,
              gl.FLOAT,
              callScope,
            )

        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, colorTex, 0)
        if (depthTex !== null) {
          gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depthTex, 0)
        }
        assertFboComplete(gl)

        gl.disable(gl.CULL_FACE)
        if (useFloatBlend) {
          gl.disable(gl.DEPTH_TEST)
          gl.enable(gl.BLEND)
          gl.blendEquation(blendMinMaxExt.MAX_EXT)
          gl.blendFunc(gl.ONE, gl.ONE)
        } else {
          gl.disable(gl.BLEND)
          gl.enable(gl.DEPTH_TEST)
          gl.depthMask(true)
          gl.depthFunc(gl.GREATER)
        }

        gl.useProgram(program)
        gl.bindVertexArray(vao)
        gl.bindBuffer(gl.ARRAY_BUFFER, vbo)
        gl.bufferData(gl.ARRAY_BUFFER, ensureUnsharedF32(positions), gl.STATIC_DRAW)
        gl.enableVertexAttribArray(0)
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0)
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo)

        let singleTileDrawCount = 0
        if (singleTile) {
          const subset = options.triangles
          if (subset !== undefined) {
            singleTileDrawCount = subset.length * 3
            if (singleTileDrawCount > 0) {
              const packed = getSubsetIndexScratch(singleTileDrawCount)
              for (let k = 0; k < subset.length; k += 1) {
                const i = subset[k]
                const dst = k * 3
                packed[dst] = index[i]
                packed[dst + 1] = index[i + 1]
                packed[dst + 2] = index[i + 2]
              }
              gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, packed.subarray(0, singleTileDrawCount), gl.STATIC_DRAW)
            }
          } else {
            singleTileDrawCount = Math.floor(index.length / 3) * 3
            if (singleTileDrawCount > 0) {
              gl.bufferData(
                gl.ELEMENT_ARRAY_BUFFER,
                ensureUnsharedU32(index, singleTileDrawCount),
                gl.STATIC_DRAW,
              )
            }
          }
        }

        const uTileOriginLoc = gl.getUniformLocation(program, 'uTileOrigin')
        const uTileSpanLoc = gl.getUniformLocation(program, 'uTileSpan')
        const uZMinLoc = useFloatBlend ? null : gl.getUniformLocation(program, 'uZMin')
        const uInvZSpanLoc = useFloatBlend ? null : gl.getUniformLocation(program, 'uInvZSpan')

        gl.bindVertexArray(edgeVao)
        gl.bindBuffer(gl.ARRAY_BUFFER, edgeVbo)
        gl.enableVertexAttribArray(0)
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0)
        gl.enableVertexAttribArray(1)
        gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12)
        const uEdgeTilePixelsLoc = gl.getUniformLocation(edgeProgram, 'uTilePixels')
        const uEdgeZMinLoc = useFloatBlend ? null : gl.getUniformLocation(edgeProgram, 'uZMin')
        const uEdgeInvZSpanLoc = useFloatBlend ? null : gl.getUniformLocation(edgeProgram, 'uInvZSpan')

        if (!useFloatBlend) {
          const rawMin = Number.isFinite(prepared.zMin) ? prepared.zMin : 0
          const rawMax = Number.isFinite(prepared.zMax) ? prepared.zMax : rawMin + 1
          const rawSpan = Math.max(1e-6, rawMax - rawMin)
          const zMin = rawMin - rawSpan * 1e-5
          const zSpan = rawSpan * (1 + 2e-5)
          gl.uniform1f(uZMinLoc, zMin)
          gl.uniform1f(uInvZSpanLoc, 1 / zSpan)
          gl.useProgram(edgeProgram)
          gl.uniform1f(uEdgeZMinLoc, zMin)
          gl.uniform1f(uEdgeInvZSpanLoc, 1 / zSpan)
          gl.useProgram(program)
        }

        const outData = new Float32Array(width * height)
        if (!singleTile) {
          outData.fill(Number.NEGATIVE_INFINITY)
        }

        const readRgba = getReadRgbaF32Scratch(texW * texH * 4)
        const tileFloatOut = singleTile ? outData : getTileFloatOutScratch(texW * texH)
        const invCellSize = 1 / cellSize

        for (let ti = 0; ti < plan.tiles.length; ti += 1) {
          const tile = plan.tiles[ti]
          const tris = singleTile ? null : prepared.tileTris[ti]
          const triCountForTile = singleTile ? prepared.activeTriCount : tris!.length
          if (triCountForTile === 0) {
            if (singleTile) outData.fill(Number.NEGATIVE_INFINITY)
            continue
          }

          const tileOriginX = bbox.minX + tile.col0 * cellSize
          const tileOriginY = bbox.minY + tile.row0 * cellSize
          const tileSpanX = tile.interiorWidth * cellSize
          const tileSpanY = tile.interiorHeight * cellSize

          gl.viewport(0, 0, tile.interiorWidth, tile.interiorHeight)
          gl.clearColor(GPU_HEIGHTMAP_EMPTY_SENTINEL, 0, 0, 1)
          if (useFloatBlend) {
            gl.clear(gl.COLOR_BUFFER_BIT)
          } else {
            gl.clearDepth(0)
            gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
          }

          gl.useProgram(program)
          gl.bindVertexArray(vao)
          gl.uniform2f(uTileOriginLoc, tileOriginX, tileOriginY)
          gl.uniform2f(uTileSpanLoc, tileSpanX, tileSpanY)
          if (singleTile) {
            if (singleTileDrawCount > 0) {
              gl.drawElements(gl.TRIANGLES, singleTileDrawCount, gl.UNSIGNED_INT, 0)
            }
          } else {
            const neededIndices = triCountForTile * 3
            const tileIndexBuf = getTileIndexScratch(neededIndices)
            const tileList = tris!
            for (let k = 0; k < triCountForTile; k += 1) {
              const idxStart = tileList[k]
              const dst = k * 3
              tileIndexBuf[dst] = index[idxStart]
              tileIndexBuf[dst + 1] = index[idxStart + 1]
              tileIndexBuf[dst + 2] = index[idxStart + 2]
            }
            gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo)
            gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, tileIndexBuf.subarray(0, neededIndices), gl.DYNAMIC_DRAW)
            gl.drawElements(gl.TRIANGLES, neededIndices, gl.UNSIGNED_INT, 0)
          }

          // Inclusion pass for exact cell-center boundary edges skipped by WebGL2 top-left fill.
          gl.useProgram(edgeProgram)
          gl.bindVertexArray(edgeVao)
          gl.bindBuffer(gl.ARRAY_BUFFER, edgeVbo)
          gl.uniform2f(uEdgeTilePixelsLoc, tile.interiorWidth, tile.interiorHeight)
          const activeList = singleTile ? prepared.activeTris : tris!
          for (let batchStart = 0; batchStart < triCountForTile; batchStart += EDGE_BATCH_MAX_TRIS) {
            const batchEnd = Math.min(triCountForTile, batchStart + EDGE_BATCH_MAX_TRIS)
            const batchCount = batchEnd - batchStart
            for (let b = 0; b < batchCount; b += 1) {
              const idxStart = activeList[batchStart + b]
              const i0 = index[idxStart] * 3
              const i1 = index[idxStart + 1] * 3
              const i2 = index[idxStart + 2] * 3
              const p0x = (positions[i0] - tileOriginX) * invCellSize
              const p0y = (positions[i0 + 1] - tileOriginY) * invCellSize
              const p0z = positions[i0 + 2]
              const p1x = (positions[i1] - tileOriginX) * invCellSize
              const p1y = (positions[i1 + 1] - tileOriginY) * invCellSize
              const p1z = positions[i1 + 2]
              const p2x = (positions[i2] - tileOriginX) * invCellSize
              const p2y = (positions[i2 + 1] - tileOriginY) * invCellSize
              const p2z = positions[i2 + 2]
              const eOff = b * 36
              // Edge 0-1 (2 verts)
              scratchEdgeBuf[eOff] = p0x; scratchEdgeBuf[eOff + 1] = p0y; scratchEdgeBuf[eOff + 2] = p0z
              scratchEdgeBuf[eOff + 3] = p1x; scratchEdgeBuf[eOff + 4] = p1y; scratchEdgeBuf[eOff + 5] = p1z
              scratchEdgeBuf[eOff + 6] = p1x; scratchEdgeBuf[eOff + 7] = p1y; scratchEdgeBuf[eOff + 8] = p1z
              scratchEdgeBuf[eOff + 9] = p0x; scratchEdgeBuf[eOff + 10] = p0y; scratchEdgeBuf[eOff + 11] = p0z
              // Edge 1-2 (2 verts)
              scratchEdgeBuf[eOff + 12] = p1x; scratchEdgeBuf[eOff + 13] = p1y; scratchEdgeBuf[eOff + 14] = p1z
              scratchEdgeBuf[eOff + 15] = p2x; scratchEdgeBuf[eOff + 16] = p2y; scratchEdgeBuf[eOff + 17] = p2z
              scratchEdgeBuf[eOff + 18] = p2x; scratchEdgeBuf[eOff + 19] = p2y; scratchEdgeBuf[eOff + 20] = p2z
              scratchEdgeBuf[eOff + 21] = p1x; scratchEdgeBuf[eOff + 22] = p1y; scratchEdgeBuf[eOff + 23] = p1z
              // Edge 2-0 (2 verts)
              scratchEdgeBuf[eOff + 24] = p2x; scratchEdgeBuf[eOff + 25] = p2y; scratchEdgeBuf[eOff + 26] = p2z
              scratchEdgeBuf[eOff + 27] = p0x; scratchEdgeBuf[eOff + 28] = p0y; scratchEdgeBuf[eOff + 29] = p0z
              scratchEdgeBuf[eOff + 30] = p0x; scratchEdgeBuf[eOff + 31] = p0y; scratchEdgeBuf[eOff + 32] = p0z
              scratchEdgeBuf[eOff + 33] = p2x; scratchEdgeBuf[eOff + 34] = p2y; scratchEdgeBuf[eOff + 35] = p2z
            }
            gl.bufferData(gl.ARRAY_BUFFER, scratchEdgeBuf.subarray(0, batchCount * 36), gl.DYNAMIC_DRAW)
            gl.drawArrays(gl.LINES, 0, batchCount * 6)
          }

          const pxCount = tile.interiorWidth * tile.interiorHeight
          gl.readPixels(
            0,
            0,
            tile.interiorWidth,
            tile.interiorHeight,
            gl.RGBA,
            gl.FLOAT,
            readRgba.subarray(0, pxCount * 4),
          )
          if (singleTile) {
            for (let p = 0; p < pxCount; p += 1) {
              const z = readRgba[p * 4]
              outData[p] = z > -1e37 && Number.isFinite(z) ? z : Number.NEGATIVE_INFINITY
            }
          } else {
            for (let p = 0; p < pxCount; p += 1) {
              const z = readRgba[p * 4]
              tileFloatOut[p] = z > -1e37 && Number.isFinite(z) ? z : Number.NEGATIVE_INFINITY
            }
            stitchHaloTile(outData, width, height, tile, tileFloatOut, {
              srcStride: tile.interiorWidth,
              srcOffsetX: 0,
              srcOffsetY: 0,
            })
          }
        }

        return {
          data: outData,
          tileCount: plan.tiles.length,
          thinTriangles: prepared.thinTriangles,
          cellRise: prepared.cellRise,
        }
      },
    )
  } catch {
    return null
  }

  if (leaseResult === null) return null

  const hybrid = options.skipThinFinHybrid === true
    ? { cellRise: leaseResult.cellRise, thinClipAppliedCount: 0 }
    : runThinFeatureHybridPass(
        leaseResult.data,
        positions,
        index,
        bbox,
        cellSize,
        width,
        height,
        leaseResult.thinTriangles,
        options.trackCellRise === true,
        leaseResult.cellRise,
        options.thinFinHooks,
      )

  recordGpuKernelDispatch('heightMap')

  return {
    data: leaseResult.data,
    width,
    height,
    originX: bbox.minX,
    originY: bbox.minY,
    cellSize,
    ...(options.trackCellRise ? { cellRise: hybrid.cellRise } : null),
    backend: 'webgl2',
    tileCount: leaseResult.tileCount,
    thinCandidateCount: leaseResult.thinTriangles.length,
    thinClipAppliedCount: hybrid.thinClipAppliedCount,
  }
}

// ── Async WebGPU (with WebGL2 fallback) HeightMap Rasterizer ────────────────

function floatToOrderedUintJs(v: number): number {
  const f32 = new Float32Array(1)
  const u32 = new Uint32Array(f32.buffer)
  f32[0] = v
  const b = u32[0]
  return ((b & 0x80000000) !== 0 ? ~b : b ^ 0x80000000) >>> 0
}

function orderedUintToFloatJs(key: number): number {
  const u32 = new Uint32Array(1)
  const f32 = new Float32Array(u32.buffer)
  const b = (key & 0x80000000) !== 0 ? key ^ 0x80000000 : ~key
  u32[0] = b >>> 0
  return f32[0]
}

export async function rasterizeHeightMapGpuAsync(
  positions: Float32Array,
  index: Uint32Array,
  bbox: { minX: number; maxX: number; minY: number; maxY: number },
  cellSize: number,
  options: HeightMapGpuOptions = {},
): Promise<HeightMapGpuResult | null> {
  const minCells = options.minCells ?? GPU_HEIGHTMAP_MIN_CELLS
  const width = Math.max(1, Math.ceil((bbox.maxX - bbox.minX) / cellSize))
  const height = Math.max(1, Math.ceil((bbox.maxY - bbox.minY) / cellSize))
  if (width * height < minCells && options.forceGpu !== true) {
    return null
  }

  const webgpuData = await withWebgpuGpuLease(
    { forceSoftwareGpu: options.forceSoftwareGpu, gpu: options.gpu },
    async (lease) => {
      const { device } = lease
      const triangles = options.triangles
      const triCount = triangles ? triangles.length : Math.floor(index.length / 3)
      const cellCount = width * height
      const vertBufData = new Float32Array(Math.max(1, triCount * 9))
      const thinTriangles: number[] = []
      let cellRise = 0
      let validTris = 0

      for (let t = 0; t < triCount; t += 1) {
        const i = triangles ? triangles[t] : t * 3
        const i0 = index[i] * 3
        const i1 = index[i + 1] * 3
        const i2 = index[i + 2] * 3
        const v0x = positions[i0], v0y = positions[i0 + 1], v0z = positions[i0 + 2]
        const v1x = positions[i1], v1y = positions[i1 + 1], v1z = positions[i1 + 2]
        const v2x = positions[i2], v2y = positions[i2 + 1], v2z = positions[i2 + 2]
        const tMinX = Math.min(v0x, v1x, v2x)
        const tMaxX = Math.max(v0x, v1x, v2x)
        const tMinY = Math.min(v0y, v1y, v2y)
        const tMaxY = Math.max(v0y, v1y, v2y)
        const colStart = Math.max(0, Math.floor((tMinX - bbox.minX) / cellSize))
        const colEnd = Math.min(width - 1, Math.floor((tMaxX - bbox.minX) / cellSize))
        const rowStart = Math.max(0, Math.floor((tMinY - bbox.minY) / cellSize))
        const rowEnd = Math.min(height - 1, Math.floor((tMaxY - bbox.minY) / cellSize))
        if (colStart > colEnd || rowStart > rowEnd) continue
        const e0x = v1x - v0x, e0y = v1y - v0y
        const e1x = v2x - v0x, e1y = v2y - v0y
        const denom = e0x * e1y - e0y * e1x
        if (Math.abs(denom) < 1e-15) continue
        const off = validTris * 9
        vertBufData[off] = v0x; vertBufData[off + 1] = v0y; vertBufData[off + 2] = v0z
        vertBufData[off + 3] = v1x; vertBufData[off + 4] = v1y; vertBufData[off + 5] = v1z
        vertBufData[off + 6] = v2x; vertBufData[off + 7] = v2y; vertBufData[off + 8] = v2z
        validTris += 1

        if (
          !triangleCoversAnyCellCenter(
            v0x,
            v0y,
            e0x,
            e0y,
            e1x,
            e1y,
            denom,
            colStart,
            colEnd,
            rowStart,
            rowEnd,
            bbox.minX,
            bbox.minY,
            cellSize,
          )
        ) {
          thinTriangles.push(i)
        } else if (options.trackCellRise) {
          const dz0 = v1z - v0z
          const dz1 = v2z - v0z
          const rise = ((Math.abs((dz0 * e1y - dz1 * e0y) / denom) + Math.abs((dz1 * e0x - dz0 * e1x) / denom)) * cellSize) / 2
          if (Number.isFinite(rise) && rise > cellRise) cellRise = rise
        }
      }

      const initKey = floatToOrderedUintJs(GPU_HEIGHTMAP_EMPTY_SENTINEL)
      const initialHeights = new Uint32Array(cellCount)
      initialHeights.fill(initKey)

      const uniformBuf = device.createBuffer({
        size: 32,
        usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
      })
      const triBuf = device.createBuffer({
        size: Math.max(36, validTris * 36),
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
      })
      const heightBuf = device.createBuffer({
        size: cellCount * 4,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST,
      })
      const readBuf = device.createBuffer({
        size: cellCount * 4,
        usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
      })

      try {
        const u32Params = new Uint32Array(8)
        const f32Params = new Float32Array(u32Params.buffer)
        u32Params[0] = width
        u32Params[1] = height
        u32Params[2] = validTris
        u32Params[3] = 0
        f32Params[4] = bbox.minX
        f32Params[5] = bbox.minY
        f32Params[6] = cellSize
        f32Params[7] = 0

        device.queue.writeBuffer(uniformBuf, 0, u32Params)
        if (validTris > 0) {
          device.queue.writeBuffer(triBuf, 0, vertBufData.subarray(0, validTris * 9))
        }
        device.queue.writeBuffer(heightBuf, 0, initialHeights)

        const module = device.createShaderModule({ code: HEIGHTMAP_WGSL_SHADER, label: 'heightmap' })
        const pipeline = device.createComputePipeline({
          layout: 'auto',
          compute: { module, entryPoint: 'main' },
        })
        const bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uniformBuf } },
            { binding: 1, resource: { buffer: triBuf } },
            { binding: 2, resource: { buffer: heightBuf } },
          ],
        })

        const encoder = device.createCommandEncoder()
        if (validTris > 0) {
          const pass = encoder.beginComputePass()
          pass.setPipeline(pipeline)
          pass.setBindGroup(0, bindGroup)
          pass.dispatchWorkgroups(Math.ceil(validTris / 64), 1, 1)
          pass.end()
        }
        encoder.copyBufferToBuffer(heightBuf, 0, readBuf, 0, cellCount * 4)
        device.queue.submit([encoder.finish()])

        await readBuf.mapAsync(GPU_MAP_MODE.READ)
        const mapped = new Uint32Array(readBuf.getMappedRange())
        const out = new Float32Array(cellCount)
        for (let i = 0; i < cellCount; i += 1) {
          const z = orderedUintToFloatJs(mapped[i])
          out[i] = z > -1e37 && Number.isFinite(z) ? z : Number.NEGATIVE_INFINITY
        }
        readBuf.unmap()

        return { data: out, thinTriangles, cellRise }
      } finally {
        uniformBuf.destroy()
        triBuf.destroy()
        heightBuf.destroy()
        readBuf.destroy()
      }
    },
  ).catch(() => null)

  if (webgpuData !== null) {
    const hybrid = options.skipThinFinHybrid === true
      ? { cellRise: webgpuData.cellRise, thinClipAppliedCount: 0 }
      : runThinFeatureHybridPass(
          webgpuData.data,
          positions,
          index,
          bbox,
          cellSize,
          width,
          height,
          webgpuData.thinTriangles,
          options.trackCellRise === true,
          webgpuData.cellRise,
          options.thinFinHooks,
        )
    recordGpuKernelDispatch('heightMap')
    return {
      data: webgpuData.data,
      width,
      height,
      originX: bbox.minX,
      originY: bbox.minY,
      cellSize,
      ...(options.trackCellRise ? { cellRise: hybrid.cellRise } : null),
      backend: 'webgpu',
      tileCount: 1,
      thinCandidateCount: webgpuData.thinTriangles.length,
      thinClipAppliedCount: hybrid.thinClipAppliedCount,
    }
  }

  return tryRasterizeHeightMapGpu(positions, index, bbox, cellSize, options)
}

// ── 16M-Cell Undercut-Slab Binary GPU Rasterizer ────────────────────────────

const SLAB_CLIP_STRIDE = 3
const gpuSlabClipA = new Float64Array(8 * SLAB_CLIP_STRIDE)
const gpuSlabClipB = new Float64Array(8 * SLAB_CLIP_STRIDE)

function clipSlabPolygonAtZ(
  src: Float64Array,
  count: number,
  dst: Float64Array,
  level: number,
  above: boolean,
): number {
  let outCount = 0
  for (let i = 0; i < count; i += 1) {
    const nextIdx = i + 1 < count ? i + 1 : 0
    const ci = i * SLAB_CLIP_STRIDE
    const ni = nextIdx * SLAB_CLIP_STRIDE
    const cz = src[ci + 2]
    const nz = src[ni + 2]
    const currentIn = above ? cz >= level : cz <= level
    if (currentIn) {
      const oi = outCount * SLAB_CLIP_STRIDE
      dst[oi] = src[ci]
      dst[oi + 1] = src[ci + 1]
      dst[oi + 2] = cz
      outCount += 1
    }
    const nextIn = above ? nz >= level : nz <= level
    if (currentIn !== nextIn) {
      const t = (level - cz) / (nz - cz)
      const oi = outCount * SLAB_CLIP_STRIDE
      dst[oi] = src[ci] + (src[ni] - src[ci]) * t
      dst[oi + 1] = src[ci + 1] + (src[ni + 1] - src[ci + 1]) * t
      dst[oi + 2] = level
      outCount += 1
    }
  }
  return outCount
}

/**
 * Opportunistically rasterize up to `16,000,000`-cell Z-slab undercut shadows
 * onto `marked`, updating `rowFirst`, `rowLast`, and the `64x64` `activeTiles`
 * bitset. Returns `null` when below threshold or GPU is unavailable.
 */
export function tryRasterizeUndercutSlabGpu(
  triangles: readonly UndercutSlabTriangle[],
  low: number,
  high: number,
  originX: number,
  originY: number,
  cell: number,
  cols: number,
  rows: number,
  marked: Uint8Array,
  covered: Uint8Array | null,
  rowFirst: Int32Array,
  rowLast: Int32Array,
  activeTiles: Uint32Array,
  tileCols: number,
  options: UndercutSlabGpuOptions = {},
): UndercutSlabGpuResult | null {
  const minCells = options.minCells ?? GPU_HEIGHTMAP_MIN_CELLS
  if (cols * rows < minCells && options.forceGpu !== true) {
    return null
  }
  const tileInterior = Math.max(1, Math.floor(options.tileInterior ?? GPU_HEIGHTMAP_TILE_INTERIOR))
  const plan = planHaloTiles(cols, rows, tileInterior, 0)
  const tileBins: number[][] = Array.from({ length: plan.tiles.length }, () => [])

  // Each fan triangle stores 6 cell-space coords: ax, ay, bx, by, cx, cy.
  const fanCoords: number[] = []
  let fanTriCount = 0

  for (let ti = 0; ti < triangles.length; ti += 1) {
    const tri = triangles[ti]
    if (tri.maxZ <= low || tri.minZ >= high) continue
    let buf = gpuSlabClipA
    let other = gpuSlabClipB
    buf[0] = tri.p0.x; buf[1] = tri.p0.y; buf[2] = tri.p0.z
    buf[3] = tri.p1.x; buf[4] = tri.p1.y; buf[5] = tri.p1.z
    buf[6] = tri.p2.x; buf[7] = tri.p2.y; buf[8] = tri.p2.z
    let count = 3
    if (tri.minZ < low) {
      count = clipSlabPolygonAtZ(buf, count, other, low, true)
      const tmp = buf; buf = other; other = tmp
    }
    if (count >= 3 && tri.maxZ > high) {
      count = clipSlabPolygonAtZ(buf, count, other, high, false)
      const tmp = buf; buf = other; other = tmp
    }
    if (count < 3) continue

    const ax = (buf[0] - originX) / cell
    const ay = (buf[1] - originY) / cell
    for (let v = 1; v + 1 < count; v += 1) {
      const bx = (buf[v * SLAB_CLIP_STRIDE] - originX) / cell
      const by = (buf[v * SLAB_CLIP_STRIDE + 1] - originY) / cell
      const cx = (buf[(v + 1) * SLAB_CLIP_STRIDE] - originX) / cell
      const cy = (buf[(v + 1) * SLAB_CLIP_STRIDE + 1] - originY) / cell

      const minC = Math.max(0, Math.floor(Math.min(ax, bx, cx)))
      const maxC = Math.min(cols - 1, Math.floor(Math.max(ax, bx, cx)))
      const minR = Math.max(0, Math.floor(Math.min(ay, by, cy)))
      const maxR = Math.min(rows - 1, Math.floor(Math.max(ay, by, cy)))
      if (minC > maxC || minR > maxR) continue

      const triIdx = fanTriCount
      fanTriCount += 1
      fanCoords.push(ax, ay, bx, by, cx, cy)

      const tc0 = Math.floor(minC / tileInterior)
      const tc1 = Math.floor(maxC / tileInterior)
      const tr0 = Math.floor(minR / tileInterior)
      const tr1 = Math.floor(maxR / tileInterior)
      for (let tr = tr0; tr <= tr1; tr += 1) {
        const rowOff = tr * plan.tileCols
        for (let tc = tc0; tc <= tc1; tc += 1) {
          tileBins[rowOff + tc].push(triIdx)
        }
      }
    }
  }

  if (fanTriCount === 0) {
    return { any: false, backend: 'webgl2', tileCount: plan.tiles.length }
  }

  let anyMarked: boolean | null = null
  try {
    anyMarked = runWithWebgl2Scope(
      options.batchScope,
      {
        width: plan.maxPaddedWidth,
        height: plan.maxPaddedHeight,
        minTextureSize: Math.max(plan.maxPaddedWidth, plan.maxPaddedHeight),
        forceSoftwareGpu: options.forceSoftwareGpu,
        requireBlendMinMax: false,
        createCanvas: options.createCanvas,
      },
      (lease, callScope, batch) => {
        const { gl } = lease
        const program = batch !== null
          ? batch.getOrCreateProgram('undercut:slab', (l) =>
              compileWebgl2Program(l, UNDERCUT_SLAB_VS_GLSL, UNDERCUT_SLAB_FS_GLSL))
          : compileWebgl2Program(lease, UNDERCUT_SLAB_VS_GLSL, UNDERCUT_SLAB_FS_GLSL)
        if (!program) throw new Error('Failed to create WebGL2 Undercut program')
        const fbo = gl.createFramebuffer()
        const vbo = gl.createBuffer()
        const vao = gl.createVertexArray()
        if (!fbo || !vbo || !vao) throw new Error('Failed to create WebGL2 Undercut objects')
        callScope.trackFramebuffer(fbo)
        callScope.trackBuffer(vbo)
        callScope.trackVertexArray(vao)

        const texW = plan.maxPaddedWidth
        const texH = plan.maxPaddedHeight
        const maskTex = createRenderTexture(lease, texW, texH, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, callScope)
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, maskTex, 0)
        assertFboComplete(gl)

        gl.disable(gl.CULL_FACE)
        gl.disable(gl.DEPTH_TEST)
        gl.disable(gl.BLEND)
        gl.useProgram(program)
        gl.bindVertexArray(vao)
        gl.bindBuffer(gl.ARRAY_BUFFER, vbo)

        // 8 floats per vertex: quadXY (2), v0 (2), v1 (2), v2 (2)
        const stride = 32
        gl.enableVertexAttribArray(0)
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, stride, 0)
        gl.enableVertexAttribArray(1)
        gl.vertexAttribPointer(1, 2, gl.FLOAT, false, stride, 8)
        gl.enableVertexAttribArray(2)
        gl.vertexAttribPointer(2, 2, gl.FLOAT, false, stride, 16)
        gl.enableVertexAttribArray(3)
        gl.vertexAttribPointer(3, 2, gl.FLOAT, false, stride, 24)

        const uTileDimsLoc = gl.getUniformLocation(program, 'uTileDims')
        const readRgba = new Uint8Array(texW * texH * 4)
        let quadVerts = new Float32Array(0)
        let any = false

        for (let ti = 0; ti < plan.tiles.length; ti += 1) {
          const tile = plan.tiles[ti]
          const bin = tileBins[ti]
          if (bin.length === 0) continue

          const floatsNeeded = bin.length * 6 * 8
          if (quadVerts.length < floatsNeeded) {
            quadVerts = new Float32Array(floatsNeeded)
          }

          let vertCount = 0
          for (let b = 0; b < bin.length; b += 1) {
            const fOff = bin[b] * 6
            const ax = fanCoords[fOff] - tile.col0
            const ay = fanCoords[fOff + 1] - tile.row0
            const bx = fanCoords[fOff + 2] - tile.col0
            const by = fanCoords[fOff + 3] - tile.row0
            const cx = fanCoords[fOff + 4] - tile.col0
            const cy = fanCoords[fOff + 5] - tile.row0

            const qx0 = Math.max(0, Math.floor(Math.min(ax, bx, cx)))
            const qx1 = Math.min(tile.interiorWidth, Math.floor(Math.max(ax, bx, cx)) + 1)
            const qy0 = Math.max(0, Math.floor(Math.min(ay, by, cy)))
            const qy1 = Math.min(tile.interiorHeight, Math.floor(Math.max(ay, by, cy)) + 1)
            if (qx0 >= qx1 || qy0 >= qy1) continue

            const writeVert = (qx: number, qy: number): void => {
              const vo = vertCount * 8
              quadVerts[vo] = qx
              quadVerts[vo + 1] = qy
              quadVerts[vo + 2] = ax
              quadVerts[vo + 3] = ay
              quadVerts[vo + 4] = bx
              quadVerts[vo + 5] = by
              quadVerts[vo + 6] = cx
              quadVerts[vo + 7] = cy
              vertCount += 1
            }

            writeVert(qx0, qy0)
            writeVert(qx1, qy0)
            writeVert(qx1, qy1)
            writeVert(qx0, qy0)
            writeVert(qx1, qy1)
            writeVert(qx0, qy1)
          }
          if (vertCount === 0) continue

          gl.viewport(0, 0, tile.interiorWidth, tile.interiorHeight)
          gl.clearColor(0, 0, 0, 0)
          gl.clear(gl.COLOR_BUFFER_BIT)
          gl.uniform2f(uTileDimsLoc, tile.interiorWidth, tile.interiorHeight)
          gl.bufferData(gl.ARRAY_BUFFER, quadVerts.subarray(0, vertCount * 8), gl.DYNAMIC_DRAW)
          gl.drawArrays(gl.TRIANGLES, 0, vertCount)

          const pxCount = tile.interiorWidth * tile.interiorHeight
          gl.readPixels(
            0,
            0,
            tile.interiorWidth,
            tile.interiorHeight,
            gl.RGBA,
            gl.UNSIGNED_BYTE,
            readRgba.subarray(0, pxCount * 4),
          )

          for (let lr = 0; lr < tile.interiorHeight; lr += 1) {
            const row = tile.row0 + lr
            const rowBase = row * cols
            const tileRowOffset = (row >> 6) * tileCols
            const localRowOff = lr * tile.interiorWidth
            for (let lc = 0; lc < tile.interiorWidth; lc += 1) {
              if (readRgba[(localRowOff + lc) * 4] === 0) continue
              const col = tile.col0 + lc
              const at = rowBase + col
              if (covered !== null && covered[at] !== 0) continue
              marked[at] = 1
              if (col < rowFirst[row]) rowFirst[row] = col
              if (col > rowLast[row]) rowLast[row] = col
              const bitIdx = tileRowOffset + (col >> 6)
              activeTiles[bitIdx >>> 5] |= 1 << (bitIdx & 31)
              any = true
            }
          }
        }

        return any
      },
    )
  } catch {
    return null
  }

  if (anyMarked === null) return null
  recordGpuKernelDispatch('undercut')
  return {
    any: anyMarked,
    backend: 'webgl2',
    tileCount: plan.tiles.length,
  }
}
