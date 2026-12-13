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
 * Tiled GPU `(bestCol << 16) | bestRow` Argmax Cutter-Drop Kernel +
 * CPU IEEE-754 `Float64` `3x3` Exact Refiner (`0-ULP` parity with
 * `heightMapPyramid.ts` / `safeToolTipZAtBruteForce`).
 *
 * - Supports `flat`, `ball`, `v_bit`, and `tapered_ball` profiles.
 * - Uses `planHaloTiles(width, height, tileInterior, H)` where
 *   `H = ceil((outerRadius + pad) / cellSize) + 2` so cutter footprints
 *   crossing tile boundaries never miss adjacent walls.
 * - GPU kernel outputs packed `Uint32` `(bestCol << 16) | bestRow`
 *   (`0xFFFFFFFF` sentinel when empty) + near-tie flag; CPU evaluates `3x3`
 *   in `Float64` and expands to pyramid fallback only when an adjacent cliff
 *   discontinuity or distant Float32 tie exceeds `3x3`.
 */

import type { NormalizedTool } from '../toolpaths/types'
import {
  getCachedCircularRowChords,
  getCachedHeightBlockPyramid,
  safeToolTipZAtWithPyramid,
  type PyramidCutterProfile,
  type PyramidHeightGrid,
} from '../toolpaths/surfacePyramid'
import {
  GPU_BUFFER_USAGE,
  GPU_MAP_MODE,
  recordGpuKernelDispatch,
  runWithWebgl2Scope,
  withWebgpuGpuLease,
  type GpuProviderLike,
  type OffscreenCanvasLike,
  type Webgl2GpuBatchScope,
  type Webgl2Lease,
} from './lease'
import {
  computeCutterHalo,
  extractHaloTileF32,
  planHaloTiles,
  stitchHaloTile,
} from './tiling'

export const ARGMAX_MIN_CELLS = 65_536
export const ARGMAX_DEFAULT_TILE_INTERIOR = 512
export const ARGMAX_EMPTY_SENTINEL = 0xffff_ffff
export const ARGMAX_MAX_PACKED_DIM = 65_534

export interface ArgmaxRefinerStats {
  refined3x3Cells: number
  pyramidFallbackCells: number
}

export interface ArgmaxCutterDropGpuOptions {
  readonly validMask?: Uint8Array
  readonly axialLeave?: number
  readonly cellPad?: number
  readonly onlyFiniteDataCells?: boolean
  readonly minCells?: number
  readonly tileInterior?: number
  readonly haloOverride?: number
  readonly forceGpu?: boolean
  readonly forceSoftwareGpu?: boolean
  readonly batchScope?: Webgl2GpuBatchScope
  readonly createCanvas?: (width: number, height: number) => OffscreenCanvasLike
  readonly gpu?: GpuProviderLike
  readonly fallbackQuery?: (
    x: number,
    y: number,
    seedFloor: number | undefined,
  ) => number
}

export interface ArgmaxCutterDropGpuResult {
  readonly cutterLocationZ: Float64Array
  readonly valid: Uint8Array
  readonly validCells: number
  readonly seedTipZ: Float64Array
  readonly argmaxPacked: Uint32Array
  readonly nearTieMask: Uint8Array
  readonly backend: 'webgpu' | 'webgl2'
  readonly tileCount: number
  readonly haloUsed: number
  readonly subgroupsUsed: boolean
  readonly stats: ArgmaxRefinerStats
}

export interface RefineArgmaxOptions {
  readonly validMask?: Uint8Array
  readonly axialLeave?: number
  readonly cellPad?: number
  readonly onlyFiniteDataCells?: boolean
  readonly nearTieMask?: Uint8Array
  readonly stats?: ArgmaxRefinerStats
  readonly fallbackQuery?: (
    x: number,
    y: number,
    seedFloor: number | undefined,
  ) => number
}

export interface RefineArgmaxResult {
  readonly cutterLocationZ: Float64Array
  readonly valid: Uint8Array
  readonly validCells: number
  readonly seedTipZ: Float64Array
}

// ── Cutter Profile & Exact Float64 Cell Evaluation ──────────────────────────

export function toArgmaxCutterProfile(tool: NormalizedTool): PyramidCutterProfile {
  if (tool.type === 'tapered_ball_endmill' && tool.taperedBall) {
    const tb = tool.taperedBall
    return {
      kind: 'tapered_ball',
      shankRadius: tb.outerRadius,
      tipRadius: tb.tipRadius,
      cotTaperAngle: tb.cotBeta,
      cuttingLength: tb.cuttingLength,
      tanRadius: tb.tanRadius,
      fluteTopRadius: tb.fluteTopRadius,
      coneOffset: tb.apexOffset,
    }
  }
  if (tool.type === 'ball_endmill') {
    return { kind: 'ball', radius: tool.radius }
  }
  if (tool.type === 'v_bit' && tool.vBitAngle && tool.vBitAngle > 0) {
    return {
      kind: 'v_bit',
      radius: tool.radius,
      cotHalfAngle: 1 / Math.tan(((tool.vBitAngle / 2) * Math.PI) / 180),
    }
  }
  return { kind: 'flat', radius: tool.radius }
}

function cutterOuterRadius(cutter: PyramidCutterProfile): number {
  return cutter.kind === 'tapered_ball' ? cutter.shankRadius : cutter.radius
}

function evaluateCutterCellF64(
  cellZ: number,
  dSq: number,
  pad: number,
  outerRadius: number,
  outerRadiusSq: number,
  cutter: PyramidCutterProfile,
): number {
  if (cutter.kind === 'tapered_ball') {
    const d = pad > 0 ? Math.max(0, Math.sqrt(dSq) - pad) : Math.sqrt(dSq)
    if (d > outerRadius) return Number.NEGATIVE_INFINITY
    const offset = d <= cutter.fluteTopRadius
      ? d <= cutter.tanRadius
        ? cutter.tipRadius - Math.sqrt(Math.max(0, cutter.tipRadius * cutter.tipRadius - d * d))
        : cutter.coneOffset + cutter.cotTaperAngle * d
      : cutter.cuttingLength
    return cellZ - offset
  }
  const reachSq = pad > 0 ? Math.pow(Math.max(0, Math.sqrt(dSq) - pad), 2) : dSq
  if (reachSq > outerRadiusSq) return Number.NEGATIVE_INFINITY
  switch (cutter.kind) {
    case 'flat':
      return cellZ
    case 'ball':
      return cellZ - cutter.radius + Math.sqrt(Math.max(0, outerRadiusSq - reachSq))
    case 'v_bit':
      return cellZ - Math.sqrt(reachSq) * cutter.cotHalfAngle
  }
}

export function packArgmaxColRow(col: number, row: number): number {
  if (col < 0 || row < 0 || col > ARGMAX_MAX_PACKED_DIM || row > ARGMAX_MAX_PACKED_DIM) {
    return ARGMAX_EMPTY_SENTINEL
  }
  return (((col & 0xffff) << 16) | (row & 0xffff)) >>> 0
}

// ── WebGL2 & WebGPU Argmax Shaders ──────────────────────────────────────────

const ARGMAX_VS_GLSL = `#version 300 es
precision highp float;
const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
void main() {
  gl_Position = vec4(POS[gl_VertexID], 0.0, 1.0);
}
`

const ARGMAX_FS_GLSL = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uHeightTex;
uniform int uPaddedW;
uniform int uPaddedH;
uniform int uPaddedCol0;
uniform int uPaddedRow0;
uniform int uLocalCol0;
uniform int uLocalRow0;
uniform int uReachCells;
uniform float uCellSize;
uniform int uCutterKind; // 0=flat, 1=ball, 2=v_bit, 3=tapered_ball
uniform float uOuterRadius;
uniform float uPad;
uniform float uCotHalfAngle;
uniform float uTipRadius;
uniform float uTanRadius;
uniform float uFluteTopRadius;
uniform float uConeOffset;
uniform float uCotTaperAngle;
uniform float uCuttingLength;

layout(location = 0) out uvec4 outPacked;

float evalCutter(float cellZ, float dSq) {
  float reachSq = dSq;
  float d = 0.0;
  if (uPad > 0.0) {
    d = max(0.0, sqrt(dSq) - uPad);
    if (d > uOuterRadius + 1e-6) return -1e38;
    reachSq = d * d;
  } else {
    float limit = uOuterRadius + 1e-6;
    if (dSq > limit * limit) return -1e38;
    if (uCutterKind >= 2) d = sqrt(dSq);
  }
  if (uCutterKind == 0) {
    return cellZ;
  } else if (uCutterKind == 1) {
    return cellZ - uOuterRadius + sqrt(max(0.0, uOuterRadius * uOuterRadius - reachSq));
  } else if (uCutterKind == 2) {
    return cellZ - d * uCotHalfAngle;
  } else {
    float offset = uCuttingLength;
    if (d <= uFluteTopRadius) {
      if (d <= uTanRadius) {
        offset = uTipRadius - sqrt(max(0.0, uTipRadius * uTipRadius - reachSq));
      } else {
        offset = uConeOffset + uCotTaperAngle * d;
      }
    }
    return cellZ - offset;
  }
}

void main() {
  ivec2 local = ivec2(gl_FragCoord.xy);
  int pcCenter = uLocalCol0 + local.x;
  int prCenter = uLocalRow0 + local.y;

  int pcMin = max(0, pcCenter - uReachCells);
  int pcMax = min(uPaddedW - 1, pcCenter + uReachCells);
  int prMin = max(0, prCenter - uReachCells);
  int prMax = min(uPaddedH - 1, prCenter + uReachCells);

  float bestZ = -1e37;
  int bestPc = -1;
  int bestPr = -1;
  float centerZ = texelFetch(uHeightTex, ivec2(pcCenter, prCenter), 0).r;
  if (centerZ > -1e30 && centerZ < 1e30) {
    bestZ = evalCutter(centerZ, 0.0);
    bestPc = pcCenter;
    bestPr = prCenter;
  }
  float maxReachSq = (uOuterRadius + uPad + 1e-5) * (uOuterRadius + uPad + 1e-5);

  for (int pr = prMin; pr <= prMax; pr += 1) {
    float dy = float(pr - prCenter) * uCellSize;
    float dySq = dy * dy;
    if (dySq > maxReachSq) continue;
    for (int pc = pcMin; pc <= pcMax; pc += 1) {
      float cellZ = texelFetch(uHeightTex, ivec2(pc, pr), 0).r;
      if (!(cellZ > -1e30 && cellZ < 1e30)) continue;
      if (cellZ <= bestZ) continue;
      float dx = float(pc - pcCenter) * uCellSize;
      float dSq = dx * dx + dySq;
      if (dSq > maxReachSq) continue;
      float z = evalCutter(cellZ, dSq);
      if (z > bestZ) {
        bestZ = z;
        bestPc = pc;
        bestPr = pr;
      }
    }
  }

  if (bestPc < 0) {
    outPacked = uvec4(0xFFFFFFFFu, 0u, 0u, 1u);
    return;
  }

  uint nearTie = 0u;
  float rimSlack = (uCutterKind == 1 || uCutterKind == 3) ? max(1e-3, 1.5e-3 * uOuterRadius) : 0.0;
  float tieEps = max(rimSlack, 2e-5 * (1.0 + abs(bestZ) + uOuterRadius));
  float tieFloor = bestZ - tieEps;
  for (int pr = prMin; pr <= prMax; pr += 1) {
    if (abs(pr - bestPr) <= 1) continue;
    float dy = float(pr - prCenter) * uCellSize;
    float dySq = dy * dy;
    if (dySq > maxReachSq) continue;
    for (int pc = pcMin; pc <= pcMax; pc += 1) {
      float cellZ = texelFetch(uHeightTex, ivec2(pc, pr), 0).r;
      if (!(cellZ > -1e30 && cellZ < 1e30)) continue;
      if (cellZ < tieFloor) continue;
      float dx = float(pc - pcCenter) * uCellSize;
      float dSq = dx * dx + dySq;
      if (dSq > maxReachSq) continue;
      float z = evalCutter(cellZ, dSq);
      if (z >= tieFloor) {
        nearTie = 1u;
        break;
      }
    }
    if (nearTie != 0u) break;
  }
  if (nearTie == 0u) {
    int rStart = max(prMin, bestPr - 1);
    int rEnd = min(prMax, bestPr + 1);
    for (int pr = rStart; pr <= rEnd; pr += 1) {
      float dy = float(pr - prCenter) * uCellSize;
      float dySq = dy * dy;
      for (int pc = pcMin; pc <= pcMax; pc += 1) {
        if (abs(pc - bestPc) <= 1) continue;
        float cellZ = texelFetch(uHeightTex, ivec2(pc, pr), 0).r;
        if (!(cellZ > -1e30 && cellZ < 1e30)) continue;
        if (cellZ < tieFloor) continue;
        float dx = float(pc - pcCenter) * uCellSize;
        float dSq = dx * dx + dySq;
        if (dSq > maxReachSq) continue;
        float z = evalCutter(cellZ, dSq);
        if (z >= tieFloor) {
          nearTie = 1u;
          break;
        }
      }
      if (nearTie != 0u) break;
    }
  }

  uint gCol = uint(uPaddedCol0 + bestPc);
  uint gRow = uint(uPaddedRow0 + bestPr);
  uint packed = ((gCol & 0xFFFFu) << 16u) | (gRow & 0xFFFFu);
  outPacked = uvec4(packed, nearTie, 0u, 1u);
}
`

const ARGMAX_CUTTER_WGSL_COMMON = /* wgsl */ `
struct ArgmaxParams {
  paddedW: u32,
  paddedH: u32,
  paddedCol0: u32,
  paddedRow0: u32,
  localCol0: u32,
  localRow0: u32,
  interiorW: u32,
  interiorH: u32,
  reachCells: i32,
  cutterKind: u32,
  cellSize: f32,
  outerRadius: f32,
  pad: f32,
  cotHalfAngle: f32,
  tipRadius: f32,
  tanRadius: f32,
  fluteTopRadius: f32,
  coneOffset: f32,
  cotTaperAngle: f32,
  cuttingLength: f32,
}

fn evalCutterWgsl(p: ArgmaxParams, cellZ: f32, dSq: f32) -> f32 {
  let d = select(sqrt(dSq), max(0.0, sqrt(dSq) - p.pad), p.pad > 0.0);
  if (d > p.outerRadius + 1e-6) {
    return -1e38;
  }
  let reachSq = d * d;
  if (p.cutterKind == 0u) {
    return cellZ;
  }
  if (p.cutterKind == 1u) {
    return cellZ - p.outerRadius + sqrt(max(0.0, p.outerRadius * p.outerRadius - reachSq));
  }
  if (p.cutterKind == 2u) {
    return cellZ - d * p.cotHalfAngle;
  }
  var offset = p.cuttingLength;
  if (d <= p.fluteTopRadius) {
    if (d <= p.tanRadius) {
      offset = p.tipRadius - sqrt(max(0.0, p.tipRadius * p.tipRadius - reachSq));
    } else {
      offset = p.coneOffset + p.cotTaperAngle * d;
    }
  }
  return cellZ - offset;
}
`

/**
 * WebGPU shared-memory tiled argmax WGSL kernel (`16x16` workgroup).
 */
export const ARGMAX_SHARED_MEM_WGSL = /* wgsl */ `
${ARGMAX_CUTTER_WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: ArgmaxParams;
@group(0) @binding(1) var<storage, read> heightData: array<f32>;
@group(0) @binding(2) var<storage, read_write> outPacked: array<u32>;
@group(0) @binding(3) var<storage, read_write> outNearTie: array<u32>;

const WG_SIZE: u32 = 16u;
const MAX_SHARED_SIDE: u32 = 32u;
var<workgroup> sharedTile: array<f32, 1024>;

@compute @workgroup_size(16, 16)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let lx = gid.x;
  let ly = gid.y;
  let inBounds = lx < params.interiorW && ly < params.interiorH;
  let useShared = params.reachCells <= 8;
  let sharedStride = WG_SIZE + u32(max(0, params.reachCells)) * 2u;
  let sharedActive = useShared && sharedStride <= MAX_SHARED_SIDE;
  let basePc = i32(params.localCol0 + (gid.x - lid.x)) - params.reachCells;
  let basePr = i32(params.localRow0 + (gid.y - lid.y)) - params.reachCells;

  if (sharedActive) {
    let tid = lid.y * WG_SIZE + lid.x;
    let totalShared = sharedStride * sharedStride;
    for (var k = tid; k < totalShared; k = k + (WG_SIZE * WG_SIZE)) {
      let sx = i32(k % sharedStride);
      let sy = i32(k / sharedStride);
      let pc = basePc + sx;
      let pr = basePr + sy;
      var val = -1e38;
      if (pc >= 0 && pc < i32(params.paddedW) && pr >= 0 && pr < i32(params.paddedH)) {
        val = heightData[u32(pr) * params.paddedW + u32(pc)];
      }
      sharedTile[k] = val;
    }
  }
  workgroupBarrier();

  if (!inBounds) {
    return;
  }

  let pcCenter = i32(params.localCol0 + lx);
  let prCenter = i32(params.localRow0 + ly);
  let pcMin = max(0, pcCenter - params.reachCells);
  let pcMax = min(i32(params.paddedW) - 1, pcCenter + params.reachCells);
  let prMin = max(0, prCenter - params.reachCells);
  let prMax = min(i32(params.paddedH) - 1, prCenter + params.reachCells);

  var bestZ = -1e37;
  var bestPc = -1;
  var bestPr = -1;
  let maxReach = params.outerRadius + params.pad + 1e-5;
  let maxReachSq = maxReach * maxReach;

  for (var pr = prMin; pr <= prMax; pr = pr + 1) {
    let dy = f32(pr - prCenter) * params.cellSize;
    let dySq = dy * dy;
    if (dySq > maxReachSq) { continue; }
    let sy = pr - basePr;
    for (var pc = pcMin; pc <= pcMax; pc = pc + 1) {
      var cellZ: f32;
      if (sharedActive) {
        cellZ = sharedTile[u32(sy) * sharedStride + u32(pc - basePc)];
      } else {
        cellZ = heightData[u32(pr) * params.paddedW + u32(pc)];
      }
      if (!(cellZ > -1e30 && cellZ < 1e30)) { continue; }
      let dx = f32(pc - pcCenter) * params.cellSize;
      let dSq = dx * dx + dySq;
      if (dSq > maxReachSq) { continue; }
      let z = evalCutterWgsl(params, cellZ, dSq);
      if (z > bestZ) {
        bestZ = z;
        bestPc = pc;
        bestPr = pr;
      }
    }
  }

  let outIdx = ly * params.interiorW + lx;
  if (bestPc < 0) {
    outPacked[outIdx] = 0xFFFFFFFFu;
    outNearTie[outIdx] = 0u;
    return;
  }

  var nearTie = 0u;
  let rimSlack = select(
    0.0,
    max(1e-3, 1.5e-3 * params.outerRadius),
    params.cutterKind == 1u || params.cutterKind == 3u,
  );
  let tieEps = max(rimSlack, 2e-5 * (1.0 + abs(bestZ) + params.outerRadius));
  for (var pr = prMin; pr <= prMax; pr = pr + 1) {
    let dy = f32(pr - prCenter) * params.cellSize;
    let dySq = dy * dy;
    if (dySq > maxReachSq) { continue; }
    let sy = pr - basePr;
    for (var pc = pcMin; pc <= pcMax; pc = pc + 1) {
      if (abs(pc - bestPc) <= 1 && abs(pr - bestPr) <= 1) { continue; }
      var cellZ: f32;
      if (sharedActive) {
        cellZ = sharedTile[u32(sy) * sharedStride + u32(pc - basePc)];
      } else {
        cellZ = heightData[u32(pr) * params.paddedW + u32(pc)];
      }
      if (!(cellZ > -1e30 && cellZ < 1e30)) { continue; }
      let dx = f32(pc - pcCenter) * params.cellSize;
      let dSq = dx * dx + dySq;
      if (dSq > maxReachSq) { continue; }
      let z = evalCutterWgsl(params, cellZ, dSq);
      if (z >= bestZ - tieEps) {
        nearTie = 1u;
        break;
      }
    }
    if (nearTie != 0u) { break; }
  }

  let gCol = params.paddedCol0 + u32(bestPc);
  let gRow = params.paddedRow0 + u32(bestPr);
  outPacked[outIdx] = ((gCol & 0xFFFFu) << 16u) | (gRow & 0xFFFFu);
  outNearTie[outIdx] = nearTie;
}
`

/**
 * WebGPU `subgroups` fast-path WGSL kernel using `subgroupMax` reduction
 * per output cell (`enable subgroups;`), with cross-subgroup shared-memory
 * reduction so wave32 (`subgroupSize < 64`) never drops lanes or races.
 */
export const ARGMAX_SUBGROUPS_WGSL = /* wgsl */ `
enable subgroups;

${ARGMAX_CUTTER_WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: ArgmaxParams;
@group(0) @binding(1) var<storage, read> heightData: array<f32>;
@group(0) @binding(2) var<storage, read_write> outPacked: array<u32>;
@group(0) @binding(3) var<storage, read_write> outNearTie: array<u32>;

var<workgroup> wgBestZ: array<f32, 64>;
var<workgroup> wgBestPc: array<i32, 64>;
var<workgroup> wgBestPr: array<i32, 64>;
var<workgroup> wgTieFlags: array<u32, 64>;
var<workgroup> wgFinalZ: f32;
var<workgroup> wgFinalPc: i32;
var<workgroup> wgFinalPr: i32;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32,
  @builtin(subgroup_invocation_id) sgLane: u32,
  @builtin(subgroup_size) sgSize: u32,
) {
  let lx = wid.x;
  let ly = wid.y;
  if (lx >= params.interiorW || ly >= params.interiorH) {
    return;
  }

  let pcCenter = i32(params.localCol0 + lx);
  let prCenter = i32(params.localRow0 + ly);
  let pcMin = max(0, pcCenter - params.reachCells);
  let pcMax = min(i32(params.paddedW) - 1, pcCenter + params.reachCells);
  let prMin = max(0, prCenter - params.reachCells);
  let prMax = min(i32(params.paddedH) - 1, prCenter + params.reachCells);
  let spanW = pcMax - pcMin + 1;
  let spanH = prMax - prMin + 1;
  let totalCand = spanW * spanH;
  let maxReach = params.outerRadius + params.pad + 1e-5;
  let maxReachSq = maxReach * maxReach;

  var laneBestZ = -1e37;
  var laneBestPc = -1;
  var laneBestPr = -1;

  for (var idx = i32(lidx); idx < totalCand; idx = idx + 64) {
    let pr = prMin + (idx / spanW);
    let pc = pcMin + (idx % spanW);
    let cellZ = heightData[u32(pr) * params.paddedW + u32(pc)];
    if (!(cellZ > -1e30 && cellZ < 1e30)) { continue; }
    let dx = f32(pc - pcCenter) * params.cellSize;
    let dy = f32(pr - prCenter) * params.cellSize;
    let dSq = dx * dx + dy * dy;
    if (dSq > maxReachSq) { continue; }
    let z = evalCutterWgsl(params, cellZ, dSq);
    if (z > laneBestZ) {
      laneBestZ = z;
      laneBestPc = pc;
      laneBestPr = pr;
    }
  }

  let sgBestZ = subgroupMax(laneBestZ);
  let isWinnerLane = laneBestZ == sgBestZ && laneBestPc >= 0;
  let winnerMask = subgroupBallot(isWinnerLane);
  var winnerLane = 0u;
  var hasSgWinner = false;
  if (winnerMask.x != 0u) {
    winnerLane = countTrailingZeros(winnerMask.x);
    hasSgWinner = true;
  } else if (winnerMask.y != 0u) {
    winnerLane = 32u + countTrailingZeros(winnerMask.y);
    hasSgWinner = true;
  } else if (winnerMask.z != 0u) {
    winnerLane = 64u + countTrailingZeros(winnerMask.z);
    hasSgWinner = true;
  } else if (winnerMask.w != 0u) {
    winnerLane = 96u + countTrailingZeros(winnerMask.w);
    hasSgWinner = true;
  }
  let sgBestPc = subgroupShuffle(laneBestPc, winnerLane);
  let sgBestPr = subgroupShuffle(laneBestPr, winnerLane);

  wgBestZ[lidx] = select(-1e37, sgBestZ, hasSgWinner && sgBestZ > -1e36);
  wgBestPc[lidx] = select(-1, sgBestPc, hasSgWinner && sgBestZ > -1e36);
  wgBestPr[lidx] = select(-1, sgBestPr, hasSgWinner && sgBestZ > -1e36);
  workgroupBarrier();

  let stride = max(1u, sgSize);
  if (lidx == 0u) {
    var bestZ = -1e37;
    var bestPc = -1;
    var bestPr = -1;
    for (var k = 0u; k < 64u; k = k + stride) {
      let candZ = wgBestZ[k];
      let candPc = wgBestPc[k];
      if (candPc >= 0 && candZ > bestZ) {
        bestZ = candZ;
        bestPc = candPc;
        bestPr = wgBestPr[k];
      }
    }
    wgFinalZ = bestZ;
    wgFinalPc = bestPc;
    wgFinalPr = bestPr;
  }
  workgroupBarrier();

  let outIdx = ly * params.interiorW + lx;
  let globalBestZ = wgFinalZ;
  let bestPc = wgFinalPc;
  let bestPr = wgFinalPr;
  if (globalBestZ <= -1e36 || bestPc < 0) {
    if (lidx == 0u) {
      outPacked[outIdx] = 0xFFFFFFFFu;
      outNearTie[outIdx] = 0u;
    }
    return;
  }

  let rimSlack = select(
    0.0,
    max(1e-3, 1.5e-3 * params.outerRadius),
    params.cutterKind == 1u || params.cutterKind == 3u,
  );
  let tieEps = max(rimSlack, 2e-5 * (1.0 + abs(globalBestZ) + params.outerRadius));
  var laneTie = 0u;
  for (var idx = i32(lidx); idx < totalCand; idx = idx + 64) {
    let pr = prMin + (idx / spanW);
    let pc = pcMin + (idx % spanW);
    if (abs(pc - bestPc) <= 1 && abs(pr - bestPr) <= 1) { continue; }
    let cellZ = heightData[u32(pr) * params.paddedW + u32(pc)];
    if (!(cellZ > -1e30 && cellZ < 1e30)) { continue; }
    let dx = f32(pc - pcCenter) * params.cellSize;
    let dy = f32(pr - prCenter) * params.cellSize;
    let dSq = dx * dx + dy * dy;
    if (dSq > maxReachSq) { continue; }
    let z = evalCutterWgsl(params, cellZ, dSq);
    if (z >= globalBestZ - tieEps) {
      laneTie = 1u;
      break;
    }
  }
  let sgTie = subgroupAny(laneTie != 0u);
  wgTieFlags[lidx] = select(0u, 1u, sgTie);
  workgroupBarrier();

  if (lidx == 0u) {
    var anyTie = 0u;
    for (var k = 0u; k < 64u; k = k + stride) {
      if (wgTieFlags[k] != 0u) {
        anyTie = 1u;
        break;
      }
    }
    let gCol = params.paddedCol0 + u32(bestPc);
    let gRow = params.paddedRow0 + u32(bestPr);
    outPacked[outIdx] = ((gCol & 0xFFFFu) << 16u) | (gRow & 0xFFFFu);
    outNearTie[outIdx] = anyTie;
  }
}
`

// ── CPU IEEE-754 Float64 3x3 Refiner + Cliff Discontinuity Expansion ────────

/**
 * Refine GPU-computed `argmaxPacked` (`(bestCol << 16) | bestRow`) indices in
 * strict IEEE-754 `Float64` over the `3x3` neighborhood around `(bestCol, bestRow)`.
 *
 * - Handles `±1` cell `Float32` argmax ties without pyramid expansion on smooth
 *   surfaces while maintaining `0-ULP` `Object.is` parity with
 *   `safeToolTipZAtBruteForce`.
 * - Automatically expands to `fallbackQuery` / `safeToolTipZAtWithPyramid`
 *   when an adjacent cliff discontinuity or distant `Float32` near-tie exceeds `3x3`.
 */
export function refineArgmaxCutterDropF64(
  heightMap: PyramidHeightGrid,
  tool: NormalizedTool,
  argmaxPacked: Uint32Array,
  options: RefineArgmaxOptions = {},
): RefineArgmaxResult {
  const { width, height, originX, originY, cellSize, data } = heightMap
  const cellCount = width * height
  if (width <= 0 || height <= 0 || !(cellSize > 0)) {
    return {
      cutterLocationZ: new Float64Array(0),
      valid: new Uint8Array(0),
      validCells: 0,
      seedTipZ: new Float64Array(0),
    }
  }

  const cutter = toArgmaxCutterProfile(tool)
  const outerRadius = cutterOuterRadius(cutter)
  const outerRadiusSq = outerRadius * outerRadius
  const pad = options.cellPad && options.cellPad > 0 ? options.cellPad : 0
  const neighbourRadius = outerRadius + pad
  const neighborCells = Math.ceil(neighbourRadius / cellSize)
  const axialLeave = options.axialLeave ?? 0
  const onlyFinite = options.onlyFiniteDataCells ?? false
  const mask = options.validMask
  const nearTieMask = options.nearTieMask
  const stats = options.stats

  const valid = mask ? new Uint8Array(mask) : new Uint8Array(cellCount)
  if (!mask) {
    for (let i = 0; i < cellCount; i += 1) {
      valid[i] = onlyFinite ? (Number.isFinite(data[i]) ? 1 : 0) : 1
    }
  }

  const cutterLocationZ = new Float64Array(cellCount)
  cutterLocationZ.fill(Number.NaN)
  const seedTipZ = new Float64Array(cellCount)
  seedTipZ.fill(Number.NEGATIVE_INFINITY)

  let blockPyramid: ReturnType<typeof getCachedHeightBlockPyramid> | null = null
  let rowChords: Int32Array | null = null
  const cliffJumpThreshold = Math.max(2 * cellSize, 0.25 * outerRadius)
  const fallback = options.fallbackQuery

  let minNeighborDrop = 0
  if (pad === 0 && cellSize > 0) {
    if (cutter.kind === 'ball') {
      minNeighborDrop = cellSize >= outerRadius
        ? Number.POSITIVE_INFINITY
        : cutter.radius - Math.sqrt(Math.max(0, outerRadiusSq - cellSize * cellSize))
    } else if (cutter.kind === 'v_bit') {
      minNeighborDrop = cellSize * cutter.cotHalfAngle
    } else if (cutter.kind === 'tapered_ball') {
      minNeighborDrop = evaluateCutterCellF64(0, cellSize * cellSize, 0, outerRadius, outerRadiusSq, cutter) * -1
    }
  }
  const canFastFlatCenter = pad === 0 && (cutter.kind === 'flat' || minNeighborDrop > 1e-11)

  let validCells = 0

  for (let row = 0; row < height; row += 1) {
    const y = originY + (row + 0.5) * cellSize
    const rowOff = row * width
    const rFootMin = Math.max(0, row - neighborCells)
    const rFootMax = Math.min(height - 1, row + neighborCells)
    for (let col = 0; col < width; col += 1) {
      const at = rowOff + col
      if (valid[at] === 0) continue
      if (onlyFinite && !Number.isFinite(data[at])) {
        valid[at] = 0
        continue
      }

      const x = originX + (col + 0.5) * cellSize
      const packed = argmaxPacked[at]
      let z = Number.NEGATIVE_INFINITY

      if (packed === ARGMAX_EMPTY_SENTINEL) {
        if (Number.isFinite(data[at]) || pad > 0) {
          if (fallback !== undefined) {
            z = fallback(x, y, undefined)
          } else {
            if (blockPyramid === null) blockPyramid = getCachedHeightBlockPyramid(heightMap)
            if (rowChords === null) rowChords = getCachedCircularRowChords(neighbourRadius, cellSize)
            z = safeToolTipZAtWithPyramid(x, y, heightMap, blockPyramid, cutter, pad, rowChords)
          }
          if (stats !== undefined) stats.pyramidFallbackCells += 1
        }
      } else {
        const bestCol = (packed >>> 16) & 0xffff
        const bestRow = packed & 0xffff
        if (bestCol >= width || bestRow >= height) {
          if (fallback !== undefined) {
            z = fallback(x, y, undefined)
          } else {
            if (blockPyramid === null) blockPyramid = getCachedHeightBlockPyramid(heightMap)
            if (rowChords === null) rowChords = getCachedCircularRowChords(neighbourRadius, cellSize)
            z = safeToolTipZAtWithPyramid(x, y, heightMap, blockPyramid, cutter, pad, rowChords)
          }
          if (stats !== undefined) stats.pyramidFallbackCells += 1
        } else if (
          canFastFlatCenter
          && bestCol === col
          && bestRow === row
          && (nearTieMask === undefined || nearTieMask[at] === 0)
          && Number.isFinite(data[at])
        ) {
          const centerDataZ = data[at]
          const r0 = rFootMin > row - 1 ? rFootMin : row - 1
          const r1 = rFootMax < row + 1 ? rFootMax : row + 1
          const cFootMin = col - neighborCells > 0 ? col - neighborCells : 0
          const cFootMax = col + neighborCells < width - 1 ? col + neighborCells : width - 1
          const c0 = cFootMin > col - 1 ? cFootMin : col - 1
          const c1 = cFootMax < col + 1 ? cFootMax : col + 1

          let fastOk = true
          let min3x3 = centerDataZ
          for (let r = r0; r <= r1 && fastOk; r += 1) {
            const rOff = r * width
            for (let c = c0; c <= c1; c += 1) {
              const cz = data[rOff + c]
              if (!Number.isFinite(cz) || cz > centerDataZ) {
                fastOk = false
                break
              }
              if (cz < min3x3) min3x3 = cz
            }
          }
          if (fastOk && (centerDataZ - min3x3) <= cliffJumpThreshold) {
            const centerTipZ = evaluateCutterCellF64(centerDataZ, 0, 0, outerRadius, outerRadiusSq, cutter)
            seedTipZ[at] = centerTipZ
            z = centerTipZ
            if (stats !== undefined) stats.refined3x3Cells += 1
          } else {
            // Fall through to full 3x3 check below
            const r0Full = Math.max(rFootMin, bestRow - 1)
            const r1Full = Math.min(rFootMax, bestRow + 1)
            const c0Full = Math.max(cFootMin, bestCol - 1)
            const c1Full = Math.min(cFootMax, bestCol + 1)
            let best3x3Z = Number.NEGATIVE_INFINITY
            let winCol = bestCol
            let winRow = bestRow
            let center3x3TipZ = Number.NEGATIVE_INFINITY
            let min3x3DataZ = Number.POSITIVE_INFINITY
            let max3x3DataZ = Number.NEGATIVE_INFINITY

            for (let r = r0Full; r <= r1Full; r += 1) {
              const cy = originY + (r + 0.5) * cellSize
              const dy = cy - y
              const dySq = dy * dy
              const rOff = r * width
              for (let c = c0Full; c <= c1Full; c += 1) {
                const cellZ = data[rOff + c]
                if (Number.isFinite(cellZ)) {
                  if (cellZ < min3x3DataZ) min3x3DataZ = cellZ
                  if (cellZ > max3x3DataZ) max3x3DataZ = cellZ
                } else {
                  min3x3DataZ = Number.NEGATIVE_INFINITY
                  continue
                }
                const cx = originX + (c + 0.5) * cellSize
                const dx = cx - x
                const dSq = dx * dx + dySq
                const cz = evaluateCutterCellF64(cellZ, dSq, pad, outerRadius, outerRadiusSq, cutter)
                if (r === bestRow && c === bestCol) center3x3TipZ = cz
                if (cz > best3x3Z) {
                  best3x3Z = cz
                  winCol = c
                  winRow = r
                }
              }
            }
            const centerBeats3x3 = !Number.isFinite(best3x3Z) || centerDataZ > best3x3Z
            if (centerBeats3x3) seedTipZ[at] = centerDataZ
            else if (Number.isFinite(best3x3Z)) seedTipZ[at] = best3x3Z
            const winDx = (winCol - col) * cellSize
            const winDy = (winRow - row) * cellSize
            const nearRimSphereUncertainty = (
              (cutter.kind === 'ball' && (winDx * winDx + winDy * winDy) > 0.9 * outerRadiusSq)
              || (cutter.kind === 'tapered_ball'
                && Math.hypot(winDx, winDy) <= cutter.tanRadius + cellSize
                && (winDx * winDx + winDy * winDy) > 0.9 * cutter.tipRadius * cutter.tipRadius)
            )
            const hasCliffIn3x3 = Number.isFinite(max3x3DataZ)
              && (!Number.isFinite(min3x3DataZ) || (max3x3DataZ - min3x3DataZ) > cliffJumpThreshold)
            const shiftedAtSteepEdge = (winCol !== bestCol || winRow !== bestRow)
              && Number.isFinite(best3x3Z)
              && (!Number.isFinite(center3x3TipZ) || (best3x3Z - center3x3TipZ) > 0.5 * cellSize)
            if (!Number.isFinite(best3x3Z) || centerBeats3x3 || nearRimSphereUncertainty || hasCliffIn3x3 || shiftedAtSteepEdge) {
              if (fallback !== undefined) {
                z = fallback(x, y, Number.isFinite(best3x3Z) ? best3x3Z : undefined)
              } else {
                if (blockPyramid === null) blockPyramid = getCachedHeightBlockPyramid(heightMap)
                if (rowChords === null) rowChords = getCachedCircularRowChords(neighbourRadius, cellSize)
                z = safeToolTipZAtWithPyramid(x, y, heightMap, blockPyramid, cutter, pad, rowChords)
              }
              if (stats !== undefined) stats.pyramidFallbackCells += 1
            } else {
              z = best3x3Z
              if (stats !== undefined) stats.refined3x3Cells += 1
            }
          }
        } else {
          const cFootMin = Math.max(0, col - neighborCells)
          const cFootMax = Math.min(width - 1, col + neighborCells)
          const r0 = Math.max(rFootMin, bestRow - 1)
          const r1 = Math.min(rFootMax, bestRow + 1)
          const c0 = Math.max(cFootMin, bestCol - 1)
          const c1 = Math.min(cFootMax, bestCol + 1)

          let best3x3Z = Number.NEGATIVE_INFINITY
          let winCol = bestCol
          let winRow = bestRow
          let center3x3TipZ = Number.NEGATIVE_INFINITY
          let min3x3DataZ = Number.POSITIVE_INFINITY
          let max3x3DataZ = Number.NEGATIVE_INFINITY

          for (let r = r0; r <= r1; r += 1) {
            const cy = originY + (r + 0.5) * cellSize
            const dy = cy - y
            const dySq = dy * dy
            const rOff = r * width
            for (let c = c0; c <= c1; c += 1) {
              const cellZ = data[rOff + c]
              if (Number.isFinite(cellZ)) {
                if (cellZ < min3x3DataZ) min3x3DataZ = cellZ
                if (cellZ > max3x3DataZ) max3x3DataZ = cellZ
              } else {
                min3x3DataZ = Number.NEGATIVE_INFINITY
                continue
              }
              const cx = originX + (c + 0.5) * cellSize
              const dx = cx - x
              const dSq = dx * dx + dySq
              const cz = evaluateCutterCellF64(cellZ, dSq, pad, outerRadius, outerRadiusSq, cutter)
              if (r === bestRow && c === bestCol) {
                center3x3TipZ = cz
              }
              if (cz > best3x3Z) {
                best3x3Z = cz
                winCol = c
                winRow = r
              }
            }
          }

          const centerDataZ = data[at]
          const centerBeats3x3 = Number.isFinite(centerDataZ)
            && (!Number.isFinite(best3x3Z) || centerDataZ > best3x3Z)
          if (centerBeats3x3) {
            seedTipZ[at] = centerDataZ
          } else if (Number.isFinite(best3x3Z)) {
            seedTipZ[at] = best3x3Z
          }

          let nearRimSphereUncertainty = false
          if (cutter.kind === 'ball') {
            const winDx = (winCol - col) * cellSize
            const winDy = (winRow - row) * cellSize
            if (pad === 0) {
              nearRimSphereUncertainty = (winDx * winDx + winDy * winDy) > 0.9 * outerRadiusSq
            } else {
              const winD = Math.max(0, Math.hypot(winDx, winDy) - pad)
              nearRimSphereUncertainty = winD * winD > 0.9 * outerRadiusSq
            }
          } else if (cutter.kind === 'tapered_ball') {
            const winDx = (winCol - col) * cellSize
            const winDy = (winRow - row) * cellSize
            const rawD = Math.hypot(winDx, winDy)
            const winD = pad > 0 ? Math.max(0, rawD - pad) : rawD
            nearRimSphereUncertainty = winD <= cutter.tanRadius + cellSize
              && winD * winD > 0.9 * cutter.tipRadius * cutter.tipRadius
          }

          const hasCliffIn3x3 = Number.isFinite(max3x3DataZ)
            && (!Number.isFinite(min3x3DataZ) || (max3x3DataZ - min3x3DataZ) > cliffJumpThreshold)
          const shiftedAtSteepEdge = (winCol !== bestCol || winRow !== bestRow)
            && Number.isFinite(best3x3Z)
            && (!Number.isFinite(center3x3TipZ) || (best3x3Z - center3x3TipZ) > 0.5 * cellSize)
          const hasNearTie = nearTieMask !== undefined && nearTieMask[at] !== 0
          const needsPyramid = !Number.isFinite(best3x3Z)
            || centerBeats3x3
            || nearRimSphereUncertainty
            || hasCliffIn3x3
            || shiftedAtSteepEdge
            || hasNearTie

          if (needsPyramid) {
            if (fallback !== undefined) {
              z = fallback(x, y, Number.isFinite(best3x3Z) ? best3x3Z : undefined)
            } else {
              if (blockPyramid === null) blockPyramid = getCachedHeightBlockPyramid(heightMap)
              if (rowChords === null) rowChords = getCachedCircularRowChords(neighbourRadius, cellSize)
              z = safeToolTipZAtWithPyramid(x, y, heightMap, blockPyramid, cutter, pad, rowChords)
            }
            if (stats !== undefined) stats.pyramidFallbackCells += 1
          } else {
            z = best3x3Z
            if (stats !== undefined) stats.refined3x3Cells += 1
          }
        }
      }

      if (!Number.isFinite(z)) {
        valid[at] = 0
        continue
      }
      cutterLocationZ[at] = axialLeave !== 0 ? z + axialLeave : z
      validCells += 1
    }
  }

  return {
    cutterLocationZ,
    valid,
    validCells,
    seedTipZ,
  }
}

// ── WebGL2 & WebGPU Argmax Dispatch ─────────────────────────────────────────

function cutterUniforms(
  cutter: PyramidCutterProfile,
  pad: number,
  cellSize: number,
): {
  kind: number
  outerRadius: number
  pad: number
  cotHalfAngle: number
  tipRadius: number
  tanRadius: number
  fluteTopRadius: number
  coneOffset: number
  cotTaperAngle: number
  cuttingLength: number
} {
  if (cutter.kind === 'ball') {
    return {
      kind: 1,
      outerRadius: cutter.radius,
      pad,
      cotHalfAngle: 0,
      tipRadius: cutter.radius,
      tanRadius: 0,
      fluteTopRadius: 0,
      coneOffset: 0,
      cotTaperAngle: 0,
      cuttingLength: 0,
    }
  }
  if (cutter.kind === 'v_bit') {
    return {
      kind: 2,
      outerRadius: cutter.radius,
      pad,
      cotHalfAngle: cutter.cotHalfAngle,
      tipRadius: 0,
      tanRadius: 0,
      fluteTopRadius: 0,
      coneOffset: 0,
      cotTaperAngle: 0,
      cuttingLength: 0,
    }
  }
  if (cutter.kind === 'tapered_ball') {
    return {
      kind: 3,
      outerRadius: cutter.shankRadius,
      pad,
      cotHalfAngle: 0,
      tipRadius: cutter.tipRadius,
      tanRadius: cutter.tanRadius,
      fluteTopRadius: cutter.fluteTopRadius,
      coneOffset: cutter.coneOffset,
      cotTaperAngle: cutter.cotTaperAngle,
      cuttingLength: cutter.cuttingLength,
    }
  }
  void cellSize
  return {
    kind: 0,
    outerRadius: cutter.radius,
    pad,
    cotHalfAngle: 0,
    tipRadius: 0,
    tanRadius: 0,
    fluteTopRadius: 0,
    coneOffset: 0,
    cotTaperAngle: 0,
    cuttingLength: 0,
  }
}

function compileArgmaxProgram(lease: Webgl2Lease): WebGLProgram {
  const { gl, scope } = lease
  const vs = gl.createShader(gl.VERTEX_SHADER)
  const fs = gl.createShader(gl.FRAGMENT_SHADER)
  if (!vs || !fs) throw new Error('Failed to create WebGL2 Argmax shader')
  scope.trackShader(vs)
  scope.trackShader(fs)

  gl.shaderSource(vs, ARGMAX_VS_GLSL)
  gl.compileShader(vs)
  if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
    throw new Error(`Argmax VS compile error: ${gl.getShaderInfoLog(vs) ?? 'unknown'}`)
  }
  gl.shaderSource(fs, ARGMAX_FS_GLSL)
  gl.compileShader(fs)
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
    throw new Error(`Argmax FS compile error: ${gl.getShaderInfoLog(fs) ?? 'unknown'}`)
  }
  const program = gl.createProgram()
  if (!program) throw new Error('Failed to create WebGL2 Argmax program')
  scope.trackProgram(program)
  gl.attachShader(program, vs)
  gl.attachShader(program, fs)
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(`Argmax link error: ${gl.getProgramInfoLog(program) ?? 'unknown'}`)
  }
  return program
}

let scratchArgmaxReadRgba = new Uint32Array(0)

function getArgmaxReadRgbaScratch(needed: number): Uint32Array {
  if (scratchArgmaxReadRgba.length < needed) {
    scratchArgmaxReadRgba = new Uint32Array(needed)
  }
  return scratchArgmaxReadRgba
}

/**
 * Synchronous tiled GPU argmax + `Float64` `3x3` refiner using `OffscreenCanvas` WebGL2.
 * Returns `null` cleanly when below threshold, unsupported, or software-rejected.
 */
export function tryBuildCutterLocationGridGpu(
  heightMap: PyramidHeightGrid,
  tool: NormalizedTool,
  options: ArgmaxCutterDropGpuOptions = {},
): ArgmaxCutterDropGpuResult | null {
  const { width, height, cellSize, data, wallCoverage } = heightMap
  if (width <= 0 || height <= 0 || !(cellSize > 0)) return null
  if (wallCoverage !== undefined) return null
  if (width > ARGMAX_MAX_PACKED_DIM || height > ARGMAX_MAX_PACKED_DIM) return null

  const minCells = options.minCells ?? ARGMAX_MIN_CELLS
  if (width * height < minCells && options.forceGpu !== true) {
    return null
  }

  const cutter = toArgmaxCutterProfile(tool)
  const outerRadius = cutterOuterRadius(cutter)
  const pad = options.cellPad && options.cellPad > 0 ? options.cellPad : 0
  const reachRadius = outerRadius + pad
  const reachCells = Math.ceil(reachRadius / cellSize)
  const tileInterior = Math.max(1, Math.floor(options.tileInterior ?? ARGMAX_DEFAULT_TILE_INTERIOR))
  const halo = options.haloOverride !== undefined
    ? Math.max(0, Math.floor(options.haloOverride))
    : computeCutterHalo(reachRadius, cellSize)

  const plan = planHaloTiles(width, height, tileInterior, halo)
  const maxTexNeeded = Math.max(plan.maxPaddedWidth, plan.maxPaddedHeight)
  const uniforms = cutterUniforms(cutter, pad, cellSize)

  let gpuOut: { argmaxPacked: Uint32Array; nearTieMask: Uint8Array } | null = null
  try {
    gpuOut = runWithWebgl2Scope(
      options.batchScope,
      {
        width: tileInterior,
        height: tileInterior,
        minTextureSize: maxTexNeeded,
        forceSoftwareGpu: options.forceSoftwareGpu,
        requireBlendMinMax: false,
        createCanvas: options.createCanvas,
      },
      (lease, callScope, batch) => {
        const { gl } = lease
        if (maxTexNeeded > lease.capabilities.maxTextureSize) {
          throw new Error('Tile padded dimensions exceed MAX_TEXTURE_SIZE')
        }
        const program = batch !== null
          ? batch.getOrCreateProgram('argmax:webgl2', compileArgmaxProgram)
          : compileArgmaxProgram(lease)
        if (!program) {
          throw new Error('Failed to create WebGL2 Argmax program')
        }
        const fbo = gl.createFramebuffer()
        const vao = gl.createVertexArray()
        const inputTex = gl.createTexture()
        const outTex = gl.createTexture()
        if (!fbo || !vao || !inputTex || !outTex) {
          throw new Error('Failed to create WebGL2 Argmax textures/FBO')
        }
        callScope.trackFramebuffer(fbo)
        callScope.trackVertexArray(vao)
        callScope.trackTexture(inputTex)
        callScope.trackTexture(outTex)

        gl.bindTexture(gl.TEXTURE_2D, inputTex)
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)

        gl.bindTexture(gl.TEXTURE_2D, outTex)
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA32UI,
          tileInterior,
          tileInterior,
          0,
          gl.RGBA_INTEGER,
          gl.UNSIGNED_INT,
          null,
        )

        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, outTex, 0)
        const fboStatus = gl.checkFramebufferStatus(gl.FRAMEBUFFER)
        if (fboStatus !== gl.FRAMEBUFFER_COMPLETE) {
          throw new Error(`Incomplete Argmax FBO: 0x${fboStatus.toString(16)}`)
        }

        gl.disable(gl.BLEND)
        gl.disable(gl.DEPTH_TEST)
        gl.disable(gl.CULL_FACE)
        gl.useProgram(program)
        gl.bindVertexArray(vao)

        gl.activeTexture(gl.TEXTURE0)
        gl.bindTexture(gl.TEXTURE_2D, inputTex)
        gl.uniform1i(gl.getUniformLocation(program, 'uHeightTex'), 0)
        gl.uniform1i(gl.getUniformLocation(program, 'uReachCells'), reachCells)
        gl.uniform1f(gl.getUniformLocation(program, 'uCellSize'), cellSize)
        gl.uniform1i(gl.getUniformLocation(program, 'uCutterKind'), uniforms.kind)
        gl.uniform1f(gl.getUniformLocation(program, 'uOuterRadius'), uniforms.outerRadius)
        gl.uniform1f(gl.getUniformLocation(program, 'uPad'), uniforms.pad)
        gl.uniform1f(gl.getUniformLocation(program, 'uCotHalfAngle'), uniforms.cotHalfAngle)
        gl.uniform1f(gl.getUniformLocation(program, 'uTipRadius'), uniforms.tipRadius)
        gl.uniform1f(gl.getUniformLocation(program, 'uTanRadius'), uniforms.tanRadius)
        gl.uniform1f(gl.getUniformLocation(program, 'uFluteTopRadius'), uniforms.fluteTopRadius)
        gl.uniform1f(gl.getUniformLocation(program, 'uConeOffset'), uniforms.coneOffset)
        gl.uniform1f(gl.getUniformLocation(program, 'uCotTaperAngle'), uniforms.cotTaperAngle)
        gl.uniform1f(gl.getUniformLocation(program, 'uCuttingLength'), uniforms.cuttingLength)

        const uPaddedWLoc = gl.getUniformLocation(program, 'uPaddedW')
        const uPaddedHLoc = gl.getUniformLocation(program, 'uPaddedH')
        const uPaddedCol0Loc = gl.getUniformLocation(program, 'uPaddedCol0')
        const uPaddedRow0Loc = gl.getUniformLocation(program, 'uPaddedRow0')
        const uLocalCol0Loc = gl.getUniformLocation(program, 'uLocalCol0')
        const uLocalRow0Loc = gl.getUniformLocation(program, 'uLocalRow0')

        const argmaxPacked = new Uint32Array(width * height)
        const nearTieMask = new Uint8Array(width * height)
        const readRgba = getArgmaxReadRgbaScratch(tileInterior * tileInterior * 4)
        const tilePackedOut = new Uint32Array(tileInterior * tileInterior)
        const tileTieOut = new Uint8Array(tileInterior * tileInterior)

        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)

        for (let ti = 0; ti < plan.tiles.length; ti += 1) {
          const tile = plan.tiles[ti]
          const patch = extractHaloTileF32(data, width, height, tile, 'clamp-to-grid')
          for (let p = 0; p < patch.length; p += 1) {
            if (!Number.isFinite(patch[p])) patch[p] = -1e38
          }

          gl.bindTexture(gl.TEXTURE_2D, inputTex)
          gl.texImage2D(
            gl.TEXTURE_2D,
            0,
            gl.R32F,
            tile.paddedWidth,
            tile.paddedHeight,
            0,
            gl.RED,
            gl.FLOAT,
            patch,
          )

          gl.uniform1i(uPaddedWLoc, tile.paddedWidth)
          gl.uniform1i(uPaddedHLoc, tile.paddedHeight)
          gl.uniform1i(uPaddedCol0Loc, tile.paddedCol0)
          gl.uniform1i(uPaddedRow0Loc, tile.paddedRow0)
          gl.uniform1i(uLocalCol0Loc, tile.localCol0)
          gl.uniform1i(uLocalRow0Loc, tile.localRow0)

          gl.viewport(0, 0, tile.interiorWidth, tile.interiorHeight)
          gl.drawArrays(gl.TRIANGLES, 0, 3)

          const pxCount = tile.interiorWidth * tile.interiorHeight
          gl.readPixels(
            0,
            0,
            tile.interiorWidth,
            tile.interiorHeight,
            gl.RGBA_INTEGER,
            gl.UNSIGNED_INT,
            readRgba.subarray(0, pxCount * 4),
          )
          if (plan.tiles.length === 1) {
            for (let p = 0; p < pxCount; p += 1) {
              argmaxPacked[p] = readRgba[p * 4]
              nearTieMask[p] = readRgba[p * 4 + 1] !== 0 ? 1 : 0
            }
          } else {
            for (let p = 0; p < pxCount; p += 1) {
              tilePackedOut[p] = readRgba[p * 4]
              tileTieOut[p] = readRgba[p * 4 + 1] !== 0 ? 1 : 0
            }
            stitchHaloTile(argmaxPacked, width, height, tile, tilePackedOut, {
              srcStride: tile.interiorWidth,
              srcOffsetX: 0,
              srcOffsetY: 0,
            })
            stitchHaloTile(nearTieMask, width, height, tile, tileTieOut, {
              srcStride: tile.interiorWidth,
              srcOffsetX: 0,
              srcOffsetY: 0,
            })
          }
        }

        return { argmaxPacked, nearTieMask }
      },
    )
  } catch {
    return null
  }

  if (gpuOut === null) return null

  const stats: ArgmaxRefinerStats = {
    refined3x3Cells: 0,
    pyramidFallbackCells: 0,
  }
  const refined = refineArgmaxCutterDropF64(heightMap, tool, gpuOut.argmaxPacked, {
    validMask: options.validMask,
    axialLeave: options.axialLeave,
    cellPad: pad,
    onlyFiniteDataCells: options.onlyFiniteDataCells,
    nearTieMask: gpuOut.nearTieMask,
    stats,
    fallbackQuery: options.fallbackQuery,
  })

  recordGpuKernelDispatch('argmax')

  return {
    cutterLocationZ: refined.cutterLocationZ,
    valid: refined.valid,
    validCells: refined.validCells,
    seedTipZ: refined.seedTipZ,
    argmaxPacked: gpuOut.argmaxPacked,
    nearTieMask: gpuOut.nearTieMask,
    backend: 'webgl2',
    tileCount: plan.tiles.length,
    haloUsed: halo,
    subgroupsUsed: false,
    stats,
  }
}

/**
 * Async WebGPU (preferring `subgroups` reduction when supported, falling back
 * to workgroup shared-memory, then WebGL2) tiled argmax + `Float64` `3x3` refiner.
 */
export async function buildCutterLocationGridGpuAsync(
  heightMap: PyramidHeightGrid,
  tool: NormalizedTool,
  options: ArgmaxCutterDropGpuOptions = {},
): Promise<ArgmaxCutterDropGpuResult | null> {
  const { width, height, cellSize, data, wallCoverage } = heightMap
  if (width <= 0 || height <= 0 || !(cellSize > 0)) return null
  if (wallCoverage !== undefined) return null
  if (width > ARGMAX_MAX_PACKED_DIM || height > ARGMAX_MAX_PACKED_DIM) return null

  const minCells = options.minCells ?? ARGMAX_MIN_CELLS
  if (width * height < minCells && options.forceGpu !== true) {
    return null
  }

  const cutter = toArgmaxCutterProfile(tool)
  const outerRadius = cutterOuterRadius(cutter)
  const pad = options.cellPad && options.cellPad > 0 ? options.cellPad : 0
  const reachRadius = outerRadius + pad
  const reachCells = Math.ceil(reachRadius / cellSize)
  const tileInterior = Math.max(1, Math.floor(options.tileInterior ?? ARGMAX_DEFAULT_TILE_INTERIOR))
  const halo = options.haloOverride !== undefined
    ? Math.max(0, Math.floor(options.haloOverride))
    : computeCutterHalo(reachRadius, cellSize)

  const plan = planHaloTiles(width, height, tileInterior, halo)
  const uniforms = cutterUniforms(cutter, pad, cellSize)

  const webgpuOut = await withWebgpuGpuLease(
    { forceSoftwareGpu: options.forceSoftwareGpu, gpu: options.gpu },
    async (lease) => {
      const { device, capabilities } = lease
      const useSubgroups = capabilities.hasSubgroups
      const module = device.createShaderModule({
        code: useSubgroups ? ARGMAX_SUBGROUPS_WGSL : ARGMAX_SHARED_MEM_WGSL,
        label: useSubgroups ? 'argmax-subgroups' : 'argmax-shared',
      })
      const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      })

      const argmaxPacked = new Uint32Array(width * height)
      const nearTieMask = new Uint8Array(width * height)
      const uniformBytes = 80
      const maxPaddedLen = plan.maxPaddedWidth * plan.maxPaddedHeight
      const maxInteriorLen = tileInterior * tileInterior

      const uniformBuf = device.createBuffer({
        size: uniformBytes,
        usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
      })
      const heightBuf = device.createBuffer({
        size: Math.max(4, maxPaddedLen * 4),
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
      })
      const outPackedBuf = device.createBuffer({
        size: Math.max(4, maxInteriorLen * 4),
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC,
      })
      const outTieBuf = device.createBuffer({
        size: Math.max(4, maxInteriorLen * 4),
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC,
      })
      const readPackedBuf = device.createBuffer({
        size: Math.max(4, maxInteriorLen * 4),
        usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
      })
      const readTieBuf = device.createBuffer({
        size: Math.max(4, maxInteriorLen * 4),
        usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
      })

      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniformBuf } },
          { binding: 1, resource: { buffer: heightBuf } },
          { binding: 2, resource: { buffer: outPackedBuf } },
          { binding: 3, resource: { buffer: outTieBuf } },
        ],
      })

      const u32Params = new Uint32Array(20)
      const i32Params = new Int32Array(u32Params.buffer)
      const f32Params = new Float32Array(u32Params.buffer)

      try {
        for (let ti = 0; ti < plan.tiles.length; ti += 1) {
          const tile = plan.tiles[ti]
          const patch = extractHaloTileF32(data, width, height, tile, 'clamp-to-grid')
          for (let p = 0; p < patch.length; p += 1) {
            if (!Number.isFinite(patch[p])) patch[p] = -1e38
          }

          u32Params[0] = tile.paddedWidth
          u32Params[1] = tile.paddedHeight
          u32Params[2] = tile.paddedCol0
          u32Params[3] = tile.paddedRow0
          u32Params[4] = tile.localCol0
          u32Params[5] = tile.localRow0
          u32Params[6] = tile.interiorWidth
          u32Params[7] = tile.interiorHeight
          i32Params[8] = reachCells
          u32Params[9] = uniforms.kind
          f32Params[10] = cellSize
          f32Params[11] = uniforms.outerRadius
          f32Params[12] = uniforms.pad
          f32Params[13] = uniforms.cotHalfAngle
          f32Params[14] = uniforms.tipRadius
          f32Params[15] = uniforms.tanRadius
          f32Params[16] = uniforms.fluteTopRadius
          f32Params[17] = uniforms.coneOffset
          f32Params[18] = uniforms.cotTaperAngle
          f32Params[19] = uniforms.cuttingLength

          device.queue.writeBuffer(uniformBuf, 0, u32Params)
          device.queue.writeBuffer(heightBuf, 0, patch)

          const pxCount = tile.interiorWidth * tile.interiorHeight
          const encoder = device.createCommandEncoder()
          const pass = encoder.beginComputePass()
          pass.setPipeline(pipeline)
          pass.setBindGroup(0, bindGroup)
          if (useSubgroups) {
            pass.dispatchWorkgroups(tile.interiorWidth, tile.interiorHeight, 1)
          } else {
            pass.dispatchWorkgroups(
              Math.ceil(tile.interiorWidth / 16),
              Math.ceil(tile.interiorHeight / 16),
              1,
            )
          }
          pass.end()
          encoder.copyBufferToBuffer(outPackedBuf, 0, readPackedBuf, 0, pxCount * 4)
          encoder.copyBufferToBuffer(outTieBuf, 0, readTieBuf, 0, pxCount * 4)
          device.queue.submit([encoder.finish()])

          await readPackedBuf.mapAsync(GPU_MAP_MODE.READ, 0, pxCount * 4)
          const packedSlice = new Uint32Array(readPackedBuf.getMappedRange(0, pxCount * 4)).slice()
          readPackedBuf.unmap()

          await readTieBuf.mapAsync(GPU_MAP_MODE.READ, 0, pxCount * 4)
          const tieView = new Uint32Array(readTieBuf.getMappedRange(0, pxCount * 4))
          const tieSlice = new Uint8Array(pxCount)
          for (let p = 0; p < pxCount; p += 1) {
            tieSlice[p] = tieView[p] !== 0 ? 1 : 0
          }
          readTieBuf.unmap()

          stitchHaloTile(argmaxPacked, width, height, tile, packedSlice, {
            srcStride: tile.interiorWidth,
            srcOffsetX: 0,
            srcOffsetY: 0,
          })
          stitchHaloTile(nearTieMask, width, height, tile, tieSlice, {
            srcStride: tile.interiorWidth,
            srcOffsetX: 0,
            srcOffsetY: 0,
          })
        }

        return { argmaxPacked, nearTieMask, subgroupsUsed: useSubgroups }
      } finally {
        uniformBuf.destroy()
        heightBuf.destroy()
        outPackedBuf.destroy()
        outTieBuf.destroy()
        readPackedBuf.destroy()
        readTieBuf.destroy()
      }
    },
  ).catch(() => null)

  if (webgpuOut !== null) {
    const stats: ArgmaxRefinerStats = {
      refined3x3Cells: 0,
      pyramidFallbackCells: 0,
    }
    const refined = refineArgmaxCutterDropF64(heightMap, tool, webgpuOut.argmaxPacked, {
      validMask: options.validMask,
      axialLeave: options.axialLeave,
      cellPad: pad,
      onlyFiniteDataCells: options.onlyFiniteDataCells,
      nearTieMask: webgpuOut.nearTieMask,
      stats,
      fallbackQuery: options.fallbackQuery,
    })
    recordGpuKernelDispatch('argmax')
    return {
      cutterLocationZ: refined.cutterLocationZ,
      valid: refined.valid,
      validCells: refined.validCells,
      seedTipZ: refined.seedTipZ,
      argmaxPacked: webgpuOut.argmaxPacked,
      nearTieMask: webgpuOut.nearTieMask,
      backend: 'webgpu',
      tileCount: plan.tiles.length,
      haloUsed: halo,
      subgroupsUsed: webgpuOut.subgroupsUsed,
      stats,
    }
  }

  return tryBuildCutterLocationGridGpu(heightMap, tool, options)
}
