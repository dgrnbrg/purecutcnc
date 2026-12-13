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
 * GPU `Verify` Model-Target Rasterizer & Deviation Analysis (Plan C2 Pass 4).
 *
 * - Pass 4A: WebGL2 `MAX_EXT` orthographic target-mesh rasterization into
 *   `R32F` `targetZTex` (with `DEPTH_COMPONENT32F` `gl.GREATER` fallback when
 *   `EXT_float_blend` is unavailable).
 * - `#1268` / `#1307` CPU Sub-Cell Boundary Hybrid Pass: triangles covering zero
 *   cell centers (thin ridges, crests, narrow slivers) and narrow-bbox
 *   triangles are clipped exactly against cell boxes (`triangleMaxZInCell`) and
 *   composited into `targetZTex` with `MAX_EXT`, guaranteeing zero sub-cell
 *   feature drops or false gouges on vertical walls and fine ridges.
 * - Pass 4B: GPU per-cell `topZ - targetZ` deviation FBO shader (`R32F`).
 * - Async non-blocking `PIXEL_PACK_BUFFER` (`gl.fenceSync` + `getBufferSubData`)
 *   readback into `classifyModelDeviation`, `releaseScrap`, and
 *   `modelDeviationRegions` (`computeModelDeviation`'s summarizer).
 */

import { evaluateGpuSimulationEligibility, type GpuReplayResourceCounts } from './gpuReplay'
import {
  cellsSweptByCutter,
  classifyModelDeviation,
  modelDeviationRegions,
  releaseScrap,
  type ModelCellAllowances,
  type ModelDeviationClassification,
  type ModelDeviationRegion,
  type ModelDeviationTolerance,
} from './modelDeviation'
import type { ModelTargetMeshBuffer } from './tiledReplay'
import type { SimulationGrid, SimulationReplayItem } from './types'

// ── #1268 / #1307 CPU Sub-Cell Boundary Hybrid Pass ─────────────────────────

const CLIP_BUF_VERTICES = 8
const _clipA = new Float64Array(CLIP_BUF_VERTICES * 3)
const _clipB = new Float64Array(CLIP_BUF_VERTICES * 3)

function clipPolyEdge(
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

/**
 * Exact Sutherland-Hodgman polygon clip of a triangle `(a, b, c)` against the
 * cell box `[minX, maxX] × [minY, maxY]`, returning the maximum Z inside the
 * clipped intersection (or `-Infinity` if the clipped polygon has negligible area).
 */
export function triangleMaxZInCell(
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number,
  minX: number, minY: number, maxX: number, maxY: number,
): number {
  _clipA[0] = ax; _clipA[1] = ay; _clipA[2] = az
  _clipA[3] = bx; _clipA[4] = by; _clipA[5] = bz
  _clipA[6] = cx; _clipA[7] = cy; _clipA[8] = cz
  let count = clipPolyEdge(_clipA, 3, 0, minX, true, _clipB)
  if (count === 0) return Number.NEGATIVE_INFINITY
  count = clipPolyEdge(_clipB, count, 0, maxX, false, _clipA)
  if (count === 0) return Number.NEGATIVE_INFINITY
  count = clipPolyEdge(_clipA, count, 1, minY, true, _clipB)
  if (count === 0) return Number.NEGATIVE_INFINITY
  count = clipPolyEdge(_clipB, count, 1, maxY, false, _clipA)
  if (count === 0) return Number.NEGATIVE_INFINITY

  let area2 = 0
  for (let v = 0; v < count; v += 1) {
    const next = (v + 1) % count
    area2 += _clipA[v * 3] * _clipA[next * 3 + 1] - _clipA[next * 3] * _clipA[v * 3 + 1]
  }
  if (!(Math.abs(area2) > 1e-12 * (maxX - minX) * (maxY - minY))) {
    return Number.NEGATIVE_INFINITY
  }

  let maxZ = Number.NEGATIVE_INFINITY
  for (let v = 0; v < count; v += 1) {
    const z = _clipA[v * 3 + 2]
    if (z > maxZ) maxZ = z
  }
  return maxZ
}

export interface SubCellTriangleRef {
  readonly meshIndex: number
  readonly triIndexOffset: number
}

export interface SubCellHybridClassification {
  readonly noCentreTriangles: readonly SubCellTriangleRef[]
  readonly narrowCentreTriangles: readonly SubCellTriangleRef[]
  readonly zMin: number
  readonly zMax: number
}

function triangleCoversCellCenter(
  v0x: number, v0y: number,
  e0x: number, e0y: number,
  e1x: number, e1y: number,
  denom: number,
  colStart: number, colEnd: number,
  rowStart: number, rowEnd: number,
  originX: number, originY: number,
  cellSize: number,
): boolean {
  const e2x = e1x - e0x
  const e2y = e1y - e0y
  const e0Sq = e0x * e0x + e0y * e0y
  const e1Sq = e1x * e1x + e1y * e1y
  const e2Sq = e2x * e2x + e2y * e2y
  if (denom * denom > 3 * (e0Sq + e1Sq + e2Sq) * (0.5625 * cellSize * cellSize)) {
    return true
  }
  const perim = Math.sqrt(e0Sq) + Math.sqrt(e1Sq) + Math.sqrt(e2Sq)
  const inradius = perim > 0 ? Math.abs(denom) / perim : 0
  if (inradius > 0.75 * cellSize) return true
  const eps = 1e-9
  for (let row = rowStart; row <= rowEnd; row += 1) {
    const cy = originY + (row + 0.5) * cellSize
    const py = cy - v0y
    for (let col = colStart; col <= colEnd; col += 1) {
      const cx = originX + (col + 0.5) * cellSize
      const px = cx - v0x
      const u = (px * e1y - py * e1x) / denom
      const v = (py * e0x - px * e0y) / denom
      if (u >= -eps && v >= -eps && u + v <= 1 + eps) return true
    }
  }
  return false
}

/**
 * Identify sub-cell perimeter/ridge/sliver triangles (`#1268` / `#1307`) that
 * cover zero cell centers (`noCentreTriangles`) or have XY bbox narrower than
 * one cell while covering a cell center (`narrowCentreTriangles`), while also
 * tracking triangle Z bounds in a single pass.
 */
export function collectSubCellVerifyTriangles(
  grid: Pick<SimulationGrid, 'originX' | 'originY' | 'cellSize' | 'cols' | 'rows'>,
  meshes: readonly ModelTargetMeshBuffer[],
): SubCellHybridClassification {
  const { originX, originY, cellSize, cols, rows } = grid
  const noCentreTriangles: SubCellTriangleRef[] = []
  const narrowCentreTriangles: SubCellTriangleRef[] = []
  let zMin = Number.POSITIVE_INFINITY
  let zMax = Number.NEGATIVE_INFINITY

  for (let meshIndex = 0; meshIndex < meshes.length; meshIndex += 1) {
    const { positions, stride, index } = meshes[meshIndex]
    for (let t = 0; t + 2 < index.length; t += 3) {
      const i0 = index[t] * stride
      const i1 = index[t + 1] * stride
      const i2 = index[t + 2] * stride
      const x0 = positions[i0], y0 = positions[i0 + 1], z0 = positions[i0 + 2]
      const x1 = positions[i1], y1 = positions[i1 + 1], z1 = positions[i1 + 2]
      const x2 = positions[i2], y2 = positions[i2 + 1], z2 = positions[i2 + 2]

      const e0x = x1 - x0, e0y = y1 - y0
      const e1x = x2 - x0, e1y = y2 - y0
      const denom = e0x * e1y - e0y * e1x
      if (Math.abs(denom) <= 1e-12) continue

      if (z0 < zMin) zMin = z0
      if (z0 > zMax) zMax = z0
      if (z1 < zMin) zMin = z1
      if (z1 > zMax) zMax = z1
      if (z2 < zMin) zMin = z2
      if (z2 > zMax) zMax = z2

      const minX = Math.min(x0, x1, x2)
      const maxX = Math.max(x0, x1, x2)
      const minY = Math.min(y0, y1, y2)
      const maxY = Math.max(y0, y1, y2)

      const colStart = Math.max(0, Math.floor((minX - originX) / cellSize))
      const colEnd = Math.min(cols - 1, Math.floor((maxX - originX) / cellSize))
      const rowStart = Math.max(0, Math.floor((minY - originY) / cellSize))
      const rowEnd = Math.min(rows - 1, Math.floor((maxY - originY) / cellSize))
      if (colStart > colEnd || rowStart > rowEnd) continue

      const narrow = (maxX - minX) < cellSize || (maxY - minY) < cellSize
      const coversCenter = triangleCoversCellCenter(
        x0, y0, e0x, e0y, e1x, e1y, denom,
        colStart, colEnd, rowStart, rowEnd,
        originX, originY, cellSize,
      )
      if (!coversCenter) {
        noCentreTriangles.push({ meshIndex, triIndexOffset: t })
      } else if (narrow) {
        narrowCentreTriangles.push({ meshIndex, triIndexOffset: t })
      }
    }
  }

  return { noCentreTriangles, narrowCentreTriangles, zMin, zMax }
}

export interface SubCellHybridCellUpdate {
  readonly col: number
  readonly row: number
  readonly z: number
}

/**
 * Evaluate exact `#1307` sub-cell hybrid Z values for `hybrid`. Returns the
 * sparse per-cell updates `(col, row, maxZ)` and optionally writes them into
 * `targetHeights` (taking `max(targetHeights[cell], z)`).
 */
export function evaluateSubCellHybridUpdates(
  grid: Pick<SimulationGrid, 'originX' | 'originY' | 'cellSize' | 'cols' | 'rows' | 'stockBottomZ'>,
  meshes: readonly ModelTargetMeshBuffer[],
  hybrid: SubCellHybridClassification,
  targetHeights?: Float32Array,
): SubCellHybridCellUpdate[] {
  const { originX, originY, cellSize, cols, rows, stockBottomZ } = grid
  const bestByCell = new Map<number, number>()
  const eps = 1e-9

  const recordCell = (col: number, row: number, z: number): void => {
    const clamped = z < stockBottomZ ? stockBottomZ : z
    const cell = row * cols + col
    const prev = bestByCell.get(cell)
    if (prev === undefined || clamped > prev) {
      bestByCell.set(cell, clamped)
    }
    if (targetHeights && clamped > targetHeights[cell]) {
      targetHeights[cell] = clamped
    }
  }

  for (let i = 0; i < hybrid.narrowCentreTriangles.length; i += 1) {
    const ref = hybrid.narrowCentreTriangles[i]
    const { positions, stride, index } = meshes[ref.meshIndex]
    const i0 = index[ref.triIndexOffset] * stride
    const i1 = index[ref.triIndexOffset + 1] * stride
    const i2 = index[ref.triIndexOffset + 2] * stride
    const x0 = positions[i0], y0 = positions[i0 + 1], z0 = positions[i0 + 2]
    const x1 = positions[i1], y1 = positions[i1 + 1], z1 = positions[i1 + 2]
    const x2 = positions[i2], y2 = positions[i2 + 1], z2 = positions[i2 + 2]
    const area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    if (Math.abs(area) <= 1e-12) continue
    const inv = 1 / area
    const colStart = Math.max(0, Math.ceil((Math.min(x0, x1, x2) - originX) / cellSize - 0.5))
    const colEnd = Math.min(cols - 1, Math.floor((Math.max(x0, x1, x2) - originX) / cellSize - 0.5))
    const rowStart = Math.max(0, Math.ceil((Math.min(y0, y1, y2) - originY) / cellSize - 0.5))
    const rowEnd = Math.min(rows - 1, Math.floor((Math.max(y0, y1, y2) - originY) / cellSize - 0.5))
    for (let row = rowStart; row <= rowEnd; row += 1) {
      const py = originY + (row + 0.5) * cellSize
      for (let col = colStart; col <= colEnd; col += 1) {
        const px = originX + (col + 0.5) * cellSize
        const w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv
        const w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv
        const w2 = 1 - w0 - w1
        if (w0 < -eps || w1 < -eps || w2 < -eps) continue
        recordCell(col, row, w0 * z0 + w1 * z1 + w2 * z2)
      }
    }
  }

  for (let i = 0; i < hybrid.noCentreTriangles.length; i += 1) {
    const ref = hybrid.noCentreTriangles[i]
    const { positions, stride, index } = meshes[ref.meshIndex]
    const i0 = index[ref.triIndexOffset] * stride
    const i1 = index[ref.triIndexOffset + 1] * stride
    const i2 = index[ref.triIndexOffset + 2] * stride
    const x0 = positions[i0], y0 = positions[i0 + 1], z0 = positions[i0 + 2]
    const x1 = positions[i1], y1 = positions[i1 + 1], z1 = positions[i1 + 2]
    const x2 = positions[i2], y2 = positions[i2 + 1], z2 = positions[i2 + 2]
    const colStart = Math.max(0, Math.floor((Math.min(x0, x1, x2) - originX) / cellSize))
    const colEnd = Math.min(cols - 1, Math.floor((Math.max(x0, x1, x2) - originX) / cellSize))
    const rowStart = Math.max(0, Math.floor((Math.min(y0, y1, y2) - originY) / cellSize))
    const rowEnd = Math.min(rows - 1, Math.floor((Math.max(y0, y1, y2) - originY) / cellSize))
    for (let row = rowStart; row <= rowEnd; row += 1) {
      const cellMinY = originY + row * cellSize
      for (let col = colStart; col <= colEnd; col += 1) {
        const cellMinX = originX + col * cellSize
        const clippedMaxZ = triangleMaxZInCell(
          x0, y0, z0, x1, y1, z1, x2, y2, z2,
          cellMinX, cellMinY, cellMinX + cellSize, cellMinY + cellSize,
        )
        if (clippedMaxZ > Number.NEGATIVE_INFINITY) {
          recordCell(col, row, clippedMaxZ)
        }
      }
    }
  }

  const updates: SubCellHybridCellUpdate[] = []
  for (const [cell, z] of bestByCell.entries()) {
    const col = cell % cols
    const row = (cell - col) / cols
    updates.push({ col, row, z })
  }
  return updates
}

// ── WebGL2 Pass 4 Shaders ───────────────────────────────────────────────────

const TARGET_RASTER_BLEND_VS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  layout(location = 0) in vec3 aPos;
  uniform vec2 uOrigin;
  uniform vec2 uSpan;
  out float vZ;
  void main() {
    vec2 uv = (aPos.xy - uOrigin) / uSpan;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
    vZ = aPos.z;
  }
`

const TARGET_RASTER_DEPTH_VS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  layout(location = 0) in vec3 aPos;
  uniform vec2 uOrigin;
  uniform vec2 uSpan;
  uniform float uZMin;
  uniform float uInvZSpan;
  out float vZ;
  void main() {
    vec2 uv = (aPos.xy - uOrigin) / uSpan;
    float zNorm = clamp((aPos.z - uZMin) * uInvZSpan, 0.0, 1.0);
    gl_Position = vec4(uv * 2.0 - 1.0, 1.0 - zNorm * 2.0, 1.0);
    vZ = aPos.z;
  }
`

const TARGET_RASTER_FS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  uniform float uStockBottomZ;
  in float vZ;
  out float outTargetZ;
  void main() {
    outTargetZ = max(vZ, uStockBottomZ);
  }
`

const HYBRID_CELL_VS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  layout(location = 0) in vec2 aCorner;
  layout(location = 1) in vec3 aCellZ;
  uniform ivec2 uGridSize;
  out float vZ;
  void main() {
    vec2 texelPos = aCellZ.xy + aCorner;
    vec2 ndc = (texelPos / vec2(uGridSize)) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    vZ = aCellZ.z;
  }
`

const HYBRID_CELL_DEPTH_VS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  layout(location = 0) in vec2 aCorner;
  layout(location = 1) in vec3 aCellZ;
  uniform ivec2 uGridSize;
  uniform float uZMin;
  uniform float uInvZSpan;
  out float vZ;
  void main() {
    vec2 texelPos = aCellZ.xy + aCorner;
    vec2 ndc = (texelPos / vec2(uGridSize)) * 2.0 - 1.0;
    float zNorm = clamp((aCellZ.z - uZMin) * uInvZSpan, 0.0, 1.0);
    gl_Position = vec4(ndc, 1.0 - zNorm * 2.0, 1.0);
    vZ = aCellZ.z;
  }
`

const DEVIATION_QUAD_VS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  in vec2 aCorner;
  void main() {
    gl_Position = vec4(aCorner * 2.0 - 1.0, 0.0, 1.0);
  }
`

const DEVIATION_PASS_FS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  uniform highp sampler2D uTopZ;
  uniform highp sampler2D uTargetZ;
  uniform ivec2 uGridSize;
  out float outDeviation;
  void main() {
    ivec2 cell = clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), uGridSize - ivec2(1));
    float s = texelFetch(uTopZ, cell, 0).r;
    float t = texelFetch(uTargetZ, cell, 0).r;
    outDeviation = s - t;
  }
`

// ── GPU Verify Session & Async PBO Readback ─────────────────────────────────

class VerifyResourceTracker {
  readonly textures: WebGLTexture[] = []
  readonly framebuffers: WebGLFramebuffer[] = []
  readonly renderbuffers: WebGLRenderbuffer[] = []
  readonly buffers: WebGLBuffer[] = []
  readonly vertexArrays: WebGLVertexArrayObject[] = []
  readonly programs: WebGLProgram[] = []
  readonly shaders: WebGLShader[] = []
  readonly syncs = new Set<WebGLSync>()
  disposed = false

  counts(): GpuReplayResourceCounts {
    return {
      textures: this.textures.length,
      framebuffers: this.framebuffers.length,
      renderbuffers: this.renderbuffers.length,
      buffers: this.buffers.length,
      vertexArrays: this.vertexArrays.length,
      programs: this.programs.length,
      shaders: this.shaders.length,
      syncs: this.syncs.size,
    }
  }

  compile(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram | null {
    const vs = gl.createShader(gl.VERTEX_SHADER)
    const fs = gl.createShader(gl.FRAGMENT_SHADER)
    if (!vs || !fs) {
      if (vs) gl.deleteShader(vs)
      if (fs) gl.deleteShader(fs)
      return null
    }
    this.shaders.push(vs, fs)
    gl.shaderSource(vs, vsSrc)
    gl.compileShader(vs)
    if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) return null
    gl.shaderSource(fs, fsSrc)
    gl.compileShader(fs)
    if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) return null
    const prog = gl.createProgram()
    if (!prog) return null
    this.programs.push(prog)
    gl.attachShader(prog, vs)
    gl.attachShader(prog, fs)
    gl.linkProgram(prog)
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return null
    return prog
  }

  createTexR32F(gl: WebGL2RenderingContext, width: number, height: number, data: Float32Array | null = null): WebGLTexture | null {
    const tex = gl.createTexture()
    if (!tex) return null
    this.textures.push(tex)
    gl.bindTexture(gl.TEXTURE_2D, tex)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false)
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, width, height, 0, gl.RED, gl.FLOAT, data)
    gl.bindTexture(gl.TEXTURE_2D, null)
    return tex
  }

  disposeAll(gl: WebGL2RenderingContext): void {
    if (this.disposed) return
    this.disposed = true
    try {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null)
      gl.bindRenderbuffer(gl.RENDERBUFFER, null)
      gl.bindVertexArray(null)
      gl.bindBuffer(gl.ARRAY_BUFFER, null)
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null)
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null)
      gl.bindTexture(gl.TEXTURE_2D, null)
    } catch {
      // Context may already be lost.
    }
    for (const s of this.syncs) {
      try { gl.deleteSync(s) } catch { /* ignore */ }
    }
    this.syncs.clear()
    for (const v of this.vertexArrays) {
      try { gl.deleteVertexArray(v) } catch { /* ignore */ }
    }
    this.vertexArrays.length = 0
    for (const f of this.framebuffers) {
      try { gl.deleteFramebuffer(f) } catch { /* ignore */ }
    }
    this.framebuffers.length = 0
    for (const r of this.renderbuffers) {
      try { gl.deleteRenderbuffer(r) } catch { /* ignore */ }
    }
    this.renderbuffers.length = 0
    for (const b of this.buffers) {
      try { gl.deleteBuffer(b) } catch { /* ignore */ }
    }
    this.buffers.length = 0
    for (const t of this.textures) {
      try { gl.deleteTexture(t) } catch { /* ignore */ }
    }
    this.textures.length = 0
    for (const p of this.programs) {
      try { gl.deleteProgram(p) } catch { /* ignore */ }
    }
    this.programs.length = 0
    for (const sh of this.shaders) {
      try { gl.deleteShader(sh) } catch { /* ignore */ }
    }
    this.shaders.length = 0
  }
}

export interface GpuVerifyContext {
  readonly gl: WebGL2RenderingContext
  readonly onResetGlState?: () => void
  readonly forceSoftwareGpu?: boolean
}

export interface GpuVerifySessionOptions {
  readonly externalTopZTex?: WebGLTexture
  readonly forceSoftwareGpu?: boolean
  readonly onResetGlState?: () => void
  readonly skipDeviationPass?: boolean
  readonly reuseCachedResources?: boolean
}

export interface GpuVerifyReadbackResult {
  readonly target: Float32Array
  readonly deviation: Float32Array | null
}

export interface GpuVerifySession {
  readonly cols: number
  readonly rows: number
  readonly targetZTex: WebGLTexture
  readonly deviationTex: WebGLTexture | null
  /** Rasterize target meshes via `MAX_EXT` + `#1307` sub-cell hybrid pass, then optionally compute `topZ - targetZ`. */
  runTargetAndDeviation(meshes: readonly ModelTargetMeshBuffer[], topZTexOverride?: WebGLTexture): number
  /** Compute `topZ - targetZ` deviation when `target` heights were supplied by CPU/worker. */
  runDeviationFromTargetHeights(targetHeights: Float32Array, topZTexOverride?: WebGLTexture): void
  /** Non-blocking async PBO readback of `targetZ` (and `deviation` when enabled). */
  readbackAsync(signal?: AbortSignal): Promise<GpuVerifyReadbackResult | null>
  /** Synchronous readback helper for deterministic tests. */
  readbackSync(): GpuVerifyReadbackResult
  getLiveResourceCounts(): GpuReplayResourceCounts
  dispose(): void
}

const CLEAR_DEPTH_ONE = new Float32Array([1.0])

interface RasterUniformLocs {
  readonly uOrigin: WebGLUniformLocation | null
  readonly uSpan: WebGLUniformLocation | null
  readonly uZMin: WebGLUniformLocation | null
  readonly uInvZSpan: WebGLUniformLocation | null
  readonly uStockBottomZ: WebGLUniformLocation | null
}

interface HybridUniformLocs {
  readonly uGridSize: WebGLUniformLocation | null
  readonly uZMin: WebGLUniformLocation | null
  readonly uInvZSpan: WebGLUniformLocation | null
  readonly uStockBottomZ: WebGLUniformLocation | null
}

interface DevUniformLocs {
  readonly uTopZ: WebGLUniformLocation | null
  readonly uTargetZ: WebGLUniformLocation | null
  readonly uGridSize: WebGLUniformLocation | null
}

interface GpuVerifyResources {
  readonly res: VerifyResourceTracker
  readonly hasFloatBlend: boolean
  cols: number
  rows: number
  readonly rasterProg: WebGLProgram
  readonly hybridProg: WebGLProgram
  devProg: WebGLProgram | null
  readonly rasterLocs: RasterUniformLocs
  readonly hybridLocs: HybridUniformLocs
  devLocs: DevUniformLocs | null
  readonly targetZTex: WebGLTexture
  ownedTopZTex: WebGLTexture | null
  deviationTex: WebGLTexture | null
  readonly fboTarget: WebGLFramebuffer
  fboDev: WebGLFramebuffer | null
  readonly fboRead: WebGLFramebuffer
  readonly depthRbo: WebGLRenderbuffer | null
  readonly triVbo: WebGLBuffer
  readonly triEbo: WebGLBuffer
  readonly quadVbo: WebGLBuffer
  readonly hybridVbo: WebGLBuffer
  readonly pboTarget: WebGLBuffer
  pboDev: WebGLBuffer | null
  readonly triVao: WebGLVertexArrayObject
  readonly quadVao: WebGLVertexArrayObject
  readonly hybridVao: WebGLVertexArrayObject
  rgbaScratch: Float32Array
  hybridScratch: Float32Array
  readonly clearColorBuf: Float32Array
  inUse: boolean
}

const gpuVerifyCache = new WeakMap<WebGL2RenderingContext, GpuVerifyResources>()

/** Dispose any cached GPU verify WebGL2 resources associated with `gl`. */
export function disposeCachedGpuVerifyResources(gl: WebGL2RenderingContext | null | undefined): void {
  if (!gl) return
  const cached = gpuVerifyCache.get(gl)
  if (!cached) return
  gpuVerifyCache.delete(gl)
  cached.inUse = false
  cached.res.disposeAll(gl)
}

/** Inspect live cached GPU verify resource counts on `gl` (returns `null` when none cached). */
export function getCachedGpuVerifyResourceCounts(gl: WebGL2RenderingContext | null | undefined): GpuReplayResourceCounts | null {
  if (!gl) return null
  const cached = gpuVerifyCache.get(gl)
  return cached ? cached.res.counts() : null
}

function restoreVerifyGlState(gl: WebGL2RenderingContext, onResetGlState?: () => void): void {
  gl.bindFramebuffer(gl.FRAMEBUFFER, null)
  gl.bindRenderbuffer(gl.RENDERBUFFER, null)
  gl.bindVertexArray(null)
  gl.bindBuffer(gl.ARRAY_BUFFER, null)
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null)
  gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null)
  gl.bindTexture(gl.TEXTURE_2D, null)
  gl.disable(gl.BLEND)
  gl.disable(gl.DEPTH_TEST)
  gl.disable(gl.CULL_FACE)
  gl.disable(gl.SCISSOR_TEST)
  gl.colorMask(true, true, true, true)
  gl.depthMask(true)
  onResetGlState?.()
}

function ensureDeviationPipeline(
  gl: WebGL2RenderingContext,
  r: GpuVerifyResources,
  cols: number,
  rows: number,
  needOwnedTopZ: boolean,
  topZData: Float32Array,
): boolean {
  if (!r.devProg) {
    const devProg = r.res.compile(gl, DEVIATION_QUAD_VS_GLSL, DEVIATION_PASS_FS_GLSL)
    if (!devProg) return false
    r.devProg = devProg
    r.devLocs = {
      uTopZ: gl.getUniformLocation(devProg, 'uTopZ'),
      uTargetZ: gl.getUniformLocation(devProg, 'uTargetZ'),
      uGridSize: gl.getUniformLocation(devProg, 'uGridSize'),
    }
  }
  if (!r.deviationTex) {
    const deviationTex = r.res.createTexR32F(gl, cols, rows, null)
    if (!deviationTex) return false
    r.deviationTex = deviationTex
  }
  if (!r.fboDev) {
    const fboDev = gl.createFramebuffer()
    if (!fboDev) return false
    r.res.framebuffers.push(fboDev)
    r.fboDev = fboDev
    gl.bindFramebuffer(gl.FRAMEBUFFER, fboDev)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, r.deviationTex, 0)
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null)
      return false
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
  }
  if (!r.pboDev) {
    const pboDev = gl.createBuffer()
    if (!pboDev) return false
    r.res.buffers.push(pboDev)
    r.pboDev = pboDev
  }
  if (needOwnedTopZ) {
    if (!r.ownedTopZTex) {
      const owned = r.res.createTexR32F(gl, cols, rows, topZData)
      if (!owned) return false
      r.ownedTopZTex = owned
    } else {
      gl.bindTexture(gl.TEXTURE_2D, r.ownedTopZTex)
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false)
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4)
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, cols, rows, gl.RED, gl.FLOAT, topZData)
      gl.bindTexture(gl.TEXTURE_2D, null)
    }
  }
  return true
}

function allocateGpuVerifyResources(
  gl: WebGL2RenderingContext,
  cols: number,
  rows: number,
  hasFloatBlend: boolean,
  skipDeviationPass: boolean,
  needOwnedTopZ: boolean,
  topZData: Float32Array,
): GpuVerifyResources | null {
  const res = new VerifyResourceTracker()
  try {
    const rasterProg = res.compile(
      gl,
      hasFloatBlend ? TARGET_RASTER_BLEND_VS_GLSL : TARGET_RASTER_DEPTH_VS_GLSL,
      TARGET_RASTER_FS_GLSL,
    )
    const hybridProg = res.compile(
      gl,
      hasFloatBlend ? HYBRID_CELL_VS_GLSL : HYBRID_CELL_DEPTH_VS_GLSL,
      TARGET_RASTER_FS_GLSL,
    )
    if (!rasterProg || !hybridProg) {
      res.disposeAll(gl)
      return null
    }

    const targetZTex = res.createTexR32F(gl, cols, rows, null)
    const fboTarget = gl.createFramebuffer()
    const fboRead = gl.createFramebuffer()
    const depthRbo = hasFloatBlend ? null : gl.createRenderbuffer()
    const triVbo = gl.createBuffer()
    const triEbo = gl.createBuffer()
    const quadVbo = gl.createBuffer()
    const hybridVbo = gl.createBuffer()
    const pboTarget = gl.createBuffer()
    const triVao = gl.createVertexArray()
    const quadVao = gl.createVertexArray()
    const hybridVao = gl.createVertexArray()

    if (
      !targetZTex
      || !fboTarget || !fboRead
      || (!hasFloatBlend && !depthRbo)
      || !triVbo || !triEbo || !quadVbo || !hybridVbo || !pboTarget
      || !triVao || !quadVao || !hybridVao
    ) {
      if (fboTarget) res.framebuffers.push(fboTarget)
      if (fboRead) res.framebuffers.push(fboRead)
      if (depthRbo) res.renderbuffers.push(depthRbo)
      if (triVbo) res.buffers.push(triVbo)
      if (triEbo) res.buffers.push(triEbo)
      if (quadVbo) res.buffers.push(quadVbo)
      if (hybridVbo) res.buffers.push(hybridVbo)
      if (pboTarget) res.buffers.push(pboTarget)
      if (triVao) res.vertexArrays.push(triVao)
      if (quadVao) res.vertexArrays.push(quadVao)
      if (hybridVao) res.vertexArrays.push(hybridVao)
      res.disposeAll(gl)
      return null
    }

    res.framebuffers.push(fboTarget, fboRead)
    if (depthRbo) res.renderbuffers.push(depthRbo)
    res.buffers.push(triVbo, triEbo, quadVbo, hybridVbo, pboTarget)
    res.vertexArrays.push(triVao, quadVao, hybridVao)

    gl.bindFramebuffer(gl.FRAMEBUFFER, fboTarget)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, targetZTex, 0)
    if (depthRbo) {
      gl.bindRenderbuffer(gl.RENDERBUFFER, depthRbo)
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT32F, cols, rows)
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRbo)
    }
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      res.disposeAll(gl)
      return null
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)

    gl.bindBuffer(gl.ARRAY_BUFFER, quadVbo)
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW)

    gl.bindVertexArray(quadVao)
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0)

    gl.bindVertexArray(triVao)
    gl.bindBuffer(gl.ARRAY_BUFFER, triVbo)
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, triEbo)
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0)

    gl.bindVertexArray(hybridVao)
    gl.bindBuffer(gl.ARRAY_BUFFER, quadVbo)
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0)
    gl.bindBuffer(gl.ARRAY_BUFFER, hybridVbo)
    gl.enableVertexAttribArray(1)
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 12, 0)
    gl.vertexAttribDivisor(1, 1)

    gl.bindVertexArray(null)
    gl.bindBuffer(gl.ARRAY_BUFFER, null)
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null)

    const bundle: GpuVerifyResources = {
      res,
      hasFloatBlend,
      cols,
      rows,
      rasterProg,
      hybridProg,
      devProg: null,
      rasterLocs: {
        uOrigin: gl.getUniformLocation(rasterProg, 'uOrigin'),
        uSpan: gl.getUniformLocation(rasterProg, 'uSpan'),
        uZMin: gl.getUniformLocation(rasterProg, 'uZMin'),
        uInvZSpan: gl.getUniformLocation(rasterProg, 'uInvZSpan'),
        uStockBottomZ: gl.getUniformLocation(rasterProg, 'uStockBottomZ'),
      },
      hybridLocs: {
        uGridSize: gl.getUniformLocation(hybridProg, 'uGridSize'),
        uZMin: gl.getUniformLocation(hybridProg, 'uZMin'),
        uInvZSpan: gl.getUniformLocation(hybridProg, 'uInvZSpan'),
        uStockBottomZ: gl.getUniformLocation(hybridProg, 'uStockBottomZ'),
      },
      devLocs: null,
      targetZTex,
      ownedTopZTex: null,
      deviationTex: null,
      fboTarget,
      fboDev: null,
      fboRead,
      depthRbo,
      triVbo,
      triEbo,
      quadVbo,
      hybridVbo,
      pboTarget,
      pboDev: null,
      triVao,
      quadVao,
      hybridVao,
      rgbaScratch: new Float32Array(cols * rows * 4),
      hybridScratch: new Float32Array(0),
      clearColorBuf: new Float32Array([0, 0, 0, 1]),
      inUse: false,
    }

    if (!skipDeviationPass && !ensureDeviationPipeline(gl, bundle, cols, rows, needOwnedTopZ, topZData)) {
      res.disposeAll(gl)
      return null
    }
    return bundle
  } catch {
    res.disposeAll(gl)
    return null
  }
}

function resizeCachedTextures(
  gl: WebGL2RenderingContext,
  r: GpuVerifyResources,
  cols: number,
  rows: number,
): void {
  const resizeTex = (tex: WebGLTexture | null): void => {
    if (!tex) return
    gl.bindTexture(gl.TEXTURE_2D, tex)
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false)
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, cols, rows, 0, gl.RED, gl.FLOAT, null)
  }
  resizeTex(r.targetZTex)
  resizeTex(r.deviationTex)
  resizeTex(r.ownedTopZTex)
  gl.bindTexture(gl.TEXTURE_2D, null)
  if (r.depthRbo) {
    gl.bindRenderbuffer(gl.RENDERBUFFER, r.depthRbo)
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT32F, cols, rows)
    gl.bindRenderbuffer(gl.RENDERBUFFER, null)
  }
  r.rgbaScratch = new Float32Array(cols * rows * 4)
  r.cols = cols
  r.rows = rows
}

/**
 * Create a WebGL2 Pass 4 `Verify` session computing orthographic `MAX_EXT`
 * target heightfields (`+ #1307` sub-cell hybrid) and optionally `topZ - targetZ` deviation.
 */
export function createGpuVerifySession(
  gl: WebGL2RenderingContext,
  grid: Pick<SimulationGrid, 'cols' | 'rows' | 'originX' | 'originY' | 'cellSize' | 'stockBottomZ' | 'stockTopZ' | 'topZ' | 'wrap' | 'profiledCutterReplay'>,
  options: GpuVerifySessionOptions = {},
): GpuVerifySession | null {
  const elig = evaluateGpuSimulationEligibility(gl, grid, {
    forceSoftwareGpu: options.forceSoftwareGpu,
  })
  if (!elig.eligible) return null

  const { cols, rows } = grid
  const skipDeviationPass = options.skipDeviationPass ?? false
  const needOwnedTopZ = !skipDeviationPass && !options.externalTopZTex
  const wantCached = options.reuseCachedResources === true

  let resources: GpuVerifyResources | null = null
  let ownsResources = true

  if (wantCached) {
    let cached = gpuVerifyCache.get(gl)
    if (cached) {
      const valid = !cached.res.disposed
        && cached.hasFloatBlend === elig.hasFloatBlend
        && gl.isProgram(cached.rasterProg)
        && gl.isTexture(cached.targetZTex)
      if (!valid) {
        gpuVerifyCache.delete(gl)
        cached.res.disposeAll(gl)
        cached = undefined
      }
    }
    if (cached && !cached.inUse) {
      if (cached.cols !== cols || cached.rows !== rows) {
        resizeCachedTextures(gl, cached, cols, rows)
      }
      if (!skipDeviationPass && !ensureDeviationPipeline(gl, cached, cols, rows, needOwnedTopZ, grid.topZ)) {
        gpuVerifyCache.delete(gl)
        cached.res.disposeAll(gl)
        restoreVerifyGlState(gl, options.onResetGlState)
        return null
      }
      cached.inUse = true
      resources = cached
      ownsResources = false
    } else if (!cached) {
      const created = allocateGpuVerifyResources(
        gl, cols, rows, elig.hasFloatBlend, skipDeviationPass, needOwnedTopZ, grid.topZ,
      )
      if (!created) {
        restoreVerifyGlState(gl, options.onResetGlState)
        return null
      }
      created.inUse = true
      gpuVerifyCache.set(gl, created)
      resources = created
      ownsResources = false
    }
  }

  if (!resources) {
    resources = allocateGpuVerifyResources(
      gl, cols, rows, elig.hasFloatBlend, skipDeviationPass, needOwnedTopZ, grid.topZ,
    )
    if (!resources) {
      restoreVerifyGlState(gl, options.onResetGlState)
      return null
    }
    ownsResources = true
  }

  const r = resources
  const res = r.res
  const restore = (): void => restoreVerifyGlState(gl, options.onResetGlState)
  const topZTex = options.externalTopZTex ?? r.ownedTopZTex

  let disposed = false

  const computeDeviationPass = (activeTopZTex: WebGLTexture): void => {
    if (!r.devProg || !r.devLocs || !r.fboDev || !r.deviationTex) return
    gl.bindFramebuffer(gl.FRAMEBUFFER, r.fboDev)
    gl.viewport(0, 0, cols, rows)
    gl.disable(gl.BLEND)
    gl.disable(gl.DEPTH_TEST)
    gl.disable(gl.SCISSOR_TEST)
    gl.colorMask(true, true, true, true)
    gl.useProgram(r.devProg)
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, activeTopZTex)
    gl.uniform1i(r.devLocs.uTopZ, 0)
    gl.activeTexture(gl.TEXTURE1)
    gl.bindTexture(gl.TEXTURE_2D, r.targetZTex)
    gl.uniform1i(r.devLocs.uTargetZ, 1)
    gl.uniform2i(r.devLocs.uGridSize, cols, rows)
    gl.bindVertexArray(r.quadVao)
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
    gl.bindVertexArray(null)
  }

  const waitSync = (sync: WebGLSync, signal?: AbortSignal): Promise<boolean> => {
    const cleanup = (): void => {
      if (res.syncs.delete(sync)) {
        try { gl.deleteSync(sync) } catch { /* ignore */ }
      }
    }
    if (disposed || res.disposed || signal?.aborted || gl.isContextLost()) {
      cleanup()
      return Promise.resolve(false)
    }
    const immediate = gl.clientWaitSync(sync, 0, 0)
    if (immediate === gl.ALREADY_SIGNALED || immediate === gl.CONDITION_SATISFIED) {
      cleanup()
      return Promise.resolve(true)
    }
    if (immediate === gl.WAIT_FAILED) {
      cleanup()
      return Promise.resolve(false)
    }
    return new Promise((resolve) => {
      let settled = false
      let channel: MessageChannel | null = typeof MessageChannel === 'function' ? new MessageChannel() : null
      let timerId: ReturnType<typeof setTimeout> | null = null
      const finish = (ok: boolean): void => {
        if (settled) return
        settled = true
        signal?.removeEventListener('abort', onAbort)
        if (timerId !== null) {
          clearTimeout(timerId)
          timerId = null
        }
        if (channel) {
          channel.port1.onmessage = null
          channel.port1.close()
          channel.port2.close()
          channel = null
        }
        cleanup()
        resolve(ok)
      }
      const onAbort = (): void => finish(false)
      signal?.addEventListener('abort', onAbort, { once: true })
      const schedule = (): void => {
        if (settled) return
        if (channel) channel.port2.postMessage(undefined)
        else timerId = setTimeout(poll, 0)
      }
      const poll = (): void => {
        if (settled) return
        if (disposed || res.disposed || signal?.aborted || gl.isContextLost()) {
          finish(false)
          return
        }
        const st = gl.clientWaitSync(sync, 0, 0)
        if (st === gl.ALREADY_SIGNALED || st === gl.CONDITION_SATISFIED) {
          finish(true)
          return
        }
        if (st === gl.WAIT_FAILED) {
          finish(false)
          return
        }
        schedule()
      }
      if (channel) {
        channel.port1.onmessage = poll
      }
      schedule()
    })
  }

  const readR32FAsync = async (
    tex: WebGLTexture,
    pbo: WebGLBuffer,
    signal?: AbortSignal,
  ): Promise<Float32Array | null> => {
    if (disposed || res.disposed || signal?.aborted || gl.isContextLost()) return null
    const count = cols * rows
    const rgba = r.rgbaScratch
    gl.bindFramebuffer(gl.FRAMEBUFFER, r.fboRead)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0)
    gl.readBuffer(gl.COLOR_ATTACHMENT0)
    gl.pixelStorei(gl.PACK_ALIGNMENT, 4)
    gl.pixelStorei(gl.PACK_ROW_LENGTH, 0)
    gl.pixelStorei(gl.PACK_SKIP_PIXELS, 0)
    gl.pixelStorei(gl.PACK_SKIP_ROWS, 0)
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo)
    gl.bufferData(gl.PIXEL_PACK_BUFFER, rgba.byteLength, gl.STREAM_READ)
    gl.readPixels(0, 0, cols, rows, gl.RGBA, gl.FLOAT, 0)
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)

    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0)
    if (!sync) {
      restore()
      return null
    }
    res.syncs.add(sync)
    gl.flush()
    restore()

    const ok = await waitSync(sync, signal)
    if (!ok || disposed || res.disposed || signal?.aborted || gl.isContextLost()) return null

    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo)
    gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, rgba)
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null)

    const out = new Float32Array(count)
    for (let i = 0; i < count; i += 1) {
      out[i] = rgba[i * 4]
    }
    return out
  }

  const readR32FSync = (tex: WebGLTexture): Float32Array => {
    const count = cols * rows
    const rgba = r.rgbaScratch
    gl.bindFramebuffer(gl.FRAMEBUFFER, r.fboRead)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0)
    gl.readBuffer(gl.COLOR_ATTACHMENT0)
    gl.pixelStorei(gl.PACK_ALIGNMENT, 4)
    gl.pixelStorei(gl.PACK_ROW_LENGTH, 0)
    gl.pixelStorei(gl.PACK_SKIP_PIXELS, 0)
    gl.pixelStorei(gl.PACK_SKIP_ROWS, 0)
    gl.readPixels(0, 0, cols, rows, gl.RGBA, gl.FLOAT, rgba)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    const out = new Float32Array(count)
    for (let i = 0; i < count; i += 1) {
      out[i] = rgba[i * 4]
    }
    return out
  }

  return {
    cols,
    rows,
    targetZTex: r.targetZTex,
    deviationTex: skipDeviationPass ? null : r.deviationTex,
    runTargetAndDeviation(meshes: readonly ModelTargetMeshBuffer[], topZTexOverride?: WebGLTexture): number {
      if (disposed || res.disposed || gl.isContextLost()) return 0
      const hybrid = collectSubCellVerifyTriangles(grid, meshes)
      const hybridUpdates = evaluateSubCellHybridUpdates(grid, meshes, hybrid)

      let zMin = Number.isFinite(hybrid.zMin) ? Math.min(grid.stockBottomZ, hybrid.zMin) : grid.stockBottomZ
      let zMax = Number.isFinite(hybrid.zMax) ? Math.max(grid.stockTopZ, hybrid.zMax) : grid.stockTopZ
      for (let u = 0; u < hybridUpdates.length; u += 1) {
        const z = hybridUpdates[u].z
        if (z < zMin) zMin = z
        if (z > zMax) zMax = z
      }
      const zSpan = Math.max(1e-4, zMax - zMin)
      const zLo = zMin - zSpan * 0.01
      const invZSpan = 1 / (zSpan * 1.02)

      gl.bindFramebuffer(gl.FRAMEBUFFER, r.fboTarget)
      gl.viewport(0, 0, cols, rows)
      gl.disable(gl.CULL_FACE)
      gl.disable(gl.SCISSOR_TEST)
      gl.colorMask(true, true, true, true)
      r.clearColorBuf[0] = grid.stockBottomZ
      gl.clearBufferfv(gl.COLOR, 0, r.clearColorBuf)

      if (elig.hasFloatBlend) {
        gl.disable(gl.DEPTH_TEST)
        gl.enable(gl.BLEND)
        gl.blendEquation(elig.maxExt)
        gl.blendFunc(gl.ONE, gl.ONE)
      } else {
        gl.disable(gl.BLEND)
        gl.enable(gl.DEPTH_TEST)
        gl.depthMask(true)
        gl.clearBufferfv(gl.DEPTH, 0, CLEAR_DEPTH_ONE)
        gl.depthFunc(gl.LESS)
      }

      const spanX = cols * grid.cellSize
      const spanY = rows * grid.cellSize

      gl.useProgram(r.rasterProg)
      gl.uniform2f(r.rasterLocs.uOrigin, grid.originX, grid.originY)
      gl.uniform2f(r.rasterLocs.uSpan, spanX, spanY)
      gl.uniform1f(r.rasterLocs.uStockBottomZ, grid.stockBottomZ)
      if (!elig.hasFloatBlend) {
        gl.uniform1f(r.rasterLocs.uZMin, zLo)
        gl.uniform1f(r.rasterLocs.uInvZSpan, invZSpan)
      }

      gl.bindVertexArray(r.triVao)
      gl.bindBuffer(gl.ARRAY_BUFFER, r.triVbo)
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, r.triEbo)
      let lastStride = 0
      for (let m = 0; m < meshes.length; m += 1) {
        const { positions, stride, index } = meshes[m]
        if (index.length === 0 || positions.length === 0) continue
        if (stride !== lastStride) {
          gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride * 4, 0)
          lastStride = stride
        }
        gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STREAM_DRAW)
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STREAM_DRAW)
        gl.drawElements(gl.TRIANGLES, index.length, gl.UNSIGNED_INT, 0)
      }
      gl.bindVertexArray(null)
      gl.bindBuffer(gl.ARRAY_BUFFER, null)
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null)

      if (hybridUpdates.length > 0) {
        const needed = hybridUpdates.length * 3
        if (r.hybridScratch.length < needed) {
          r.hybridScratch = new Float32Array(needed)
        }
        const hybridData = r.hybridScratch.subarray(0, needed)
        for (let i = 0; i < hybridUpdates.length; i += 1) {
          hybridData[i * 3] = hybridUpdates[i].col
          hybridData[i * 3 + 1] = hybridUpdates[i].row
          hybridData[i * 3 + 2] = hybridUpdates[i].z
        }
        gl.useProgram(r.hybridProg)
        gl.uniform2i(r.hybridLocs.uGridSize, cols, rows)
        gl.uniform1f(r.hybridLocs.uStockBottomZ, grid.stockBottomZ)
        if (!elig.hasFloatBlend) {
          gl.uniform1f(r.hybridLocs.uZMin, zLo)
          gl.uniform1f(r.hybridLocs.uInvZSpan, invZSpan)
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, r.hybridVbo)
        gl.bufferData(gl.ARRAY_BUFFER, hybridData, gl.STREAM_DRAW)
        gl.bindVertexArray(r.hybridVao)
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, hybridUpdates.length)
        gl.bindVertexArray(null)
      }

      if (!skipDeviationPass) {
        const activeTopZ = topZTexOverride ?? topZTex
        if (activeTopZ) computeDeviationPass(activeTopZ)
      }
      restore()
      return hybridUpdates.length
    },
    runDeviationFromTargetHeights(targetHeights: Float32Array, topZTexOverride?: WebGLTexture): void {
      if (disposed || res.disposed || gl.isContextLost() || skipDeviationPass) return
      const activeTopZ = topZTexOverride ?? topZTex
      if (!activeTopZ || !r.devProg || !r.fboDev || !r.deviationTex) return
      gl.bindTexture(gl.TEXTURE_2D, r.targetZTex)
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false)
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4)
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, cols, rows, gl.RED, gl.FLOAT, targetHeights)
      gl.bindTexture(gl.TEXTURE_2D, null)
      computeDeviationPass(activeTopZ)
      restore()
    },
    async readbackAsync(signal?: AbortSignal): Promise<GpuVerifyReadbackResult | null> {
      const target = await readR32FAsync(r.targetZTex, r.pboTarget, signal)
      if (!target) return null
      if (skipDeviationPass || !r.deviationTex || !r.pboDev) {
        return { target, deviation: null }
      }
      const deviation = await readR32FAsync(r.deviationTex, r.pboDev, signal)
      if (!deviation) return null
      return { target, deviation }
    },
    readbackSync(): GpuVerifyReadbackResult {
      const target = readR32FSync(r.targetZTex)
      const deviation = (!skipDeviationPass && r.deviationTex) ? readR32FSync(r.deviationTex) : null
      restore()
      return { target, deviation }
    },
    getLiveResourceCounts(): GpuReplayResourceCounts {
      return res.counts()
    },
    dispose() {
      if (disposed) return
      disposed = true
      if (ownsResources) {
        res.disposeAll(gl)
      } else {
        r.inUse = false
      }
      restore()
    },
  }
}

/**
 * GPU Pass 4A model-target rasterizer returning `Float32Array` cell heights
 * (or `null` when GPU execution is unavailable, ineligible, or aborted).
 */
export async function rasterModelTargetHeightsGpuAsync(
  gl: WebGL2RenderingContext,
  grid: Pick<SimulationGrid, 'cols' | 'rows' | 'originX' | 'originY' | 'cellSize' | 'stockBottomZ' | 'stockTopZ' | 'topZ' | 'wrap' | 'profiledCutterReplay'>,
  meshes: readonly ModelTargetMeshBuffer[],
  options: {
    readonly forceSoftwareGpu?: boolean
    readonly signal?: AbortSignal
    readonly onResetGlState?: () => void
    readonly reuseCachedResources?: boolean
  } = {},
): Promise<Float32Array | null> {
  const session = createGpuVerifySession(gl, grid, {
    forceSoftwareGpu: options.forceSoftwareGpu,
    onResetGlState: options.onResetGlState,
    skipDeviationPass: true,
    reuseCachedResources: options.reuseCachedResources ?? true,
  })
  if (!session) return null
  try {
    session.runTargetAndDeviation(meshes)
    const readback = await session.readbackAsync(options.signal)
    return readback ? readback.target : null
  } finally {
    session.dispose()
  }
}

export interface GpuModelDeviationOutcome {
  readonly target: Float32Array
  readonly classification: ModelDeviationClassification
  readonly regions: ModelDeviationRegion[]
  readonly hybridUpdateCount: number
}

/**
 * End-to-end GPU Pass 4 verification: rasterizes `meshes` via `MAX_EXT` +
 * `#1307` sub-cell hybrid pass, skips unused deviation FBO/readback by default,
 * reads back `targetZ` via async PBO, and runs `classifyModelDeviation`,
 * `releaseScrap`, and `modelDeviationRegions`.
 */
export async function runGpuModelVerifyAsync(
  gl: WebGL2RenderingContext,
  grid: SimulationGrid,
  meshes: readonly ModelTargetMeshBuffer[],
  allowances: ModelCellAllowances,
  tolerance: number | ModelDeviationTolerance,
  cellOperation: Int32Array,
  operationIds: readonly string[],
  options: {
    readonly items?: readonly SimulationReplayItem[]
    readonly intendedCeilings?: Float32Array
    readonly groupReach?: (operationId: string | null) => number
    readonly externalTopZTex?: WebGLTexture
    readonly forceSoftwareGpu?: boolean
    readonly signal?: AbortSignal
    readonly onResetGlState?: () => void
    readonly skipDeviationPass?: boolean
    readonly reuseCachedResources?: boolean
  } = {},
): Promise<GpuModelDeviationOutcome | null> {
  const session = createGpuVerifySession(gl, grid, {
    externalTopZTex: options.externalTopZTex,
    forceSoftwareGpu: options.forceSoftwareGpu,
    onResetGlState: options.onResetGlState,
    skipDeviationPass: options.skipDeviationPass ?? true,
    reuseCachedResources: options.reuseCachedResources ?? true,
  })
  if (!session) return null
  try {
    const hybridUpdateCount = session.runTargetAndDeviation(meshes, options.externalTopZTex)
    const readback = await session.readbackAsync(options.signal)
    if (!readback) return null

    const lat = Math.max(0, typeof tolerance === 'number' ? tolerance : tolerance.lateral)
    const vert = Math.max(0, typeof tolerance === 'number' ? tolerance : tolerance.vertical)
    const classification = classifyModelDeviation(
      grid,
      readback.target,
      allowances,
      { lateral: lat, vertical: vert },
      options.intendedCeilings,
    )
    if (options.items && options.items.length > 0) {
      const swept = cellsSweptByCutter(grid, options.items)
      releaseScrap(grid, readback.target, classification, cellOperation, swept, vert)
    }
    const regions = modelDeviationRegions(
      grid,
      readback.target,
      classification,
      cellOperation,
      operationIds,
      options.groupReach,
    )
    return {
      target: readback.target,
      classification,
      regions,
      hybridUpdateCount,
    }
  } finally {
    session.dispose()
  }
}
