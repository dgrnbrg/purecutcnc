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

import {
  effectiveToolTipRadius,
  taperedBallSurfaceOffset,
  toolDeadTipAngleDeg,
  type TaperedBallProfile,
} from '../../taperedBallGeometry'
import type { Tool } from '../../types/project'
import type { Units } from '../../utils/units'
import type { ComputeJob, ComputeJobResult, ComputeKernelInstance } from '../computePool/protocol'
import { fingerprintHeightMap } from './exactCutterSupport'
import {
  chooseHeightMapCellSize,
  computeXYBounds,
  getCachedHeightMap,
  type FinishSurfaceParallelCacheHost,
  type HeightMap,
} from './finishSurfaceParallel'
import {
  SURFACE_KERNEL_IDS,
  runSurfaceKernelBatch,
  type SurfaceComputePoolProvider,
} from './surfaceParallelKernels'
import { getCachedHeightBlockPyramid, type BlockSummaryPyramid } from './surfacePyramid'
import type { ToolpathMove } from './types'
import type { ToolpathWarning } from './warningCodes'

export type ToolFitAdvisoryKind =
  | 'exceeds_cutting_length'   // axial engagement / wall depth > tool.cuttingLength (shank rub/lift!)
  | 'deep_unroughed_plug'      // unchained/single-pass cutter enters residualStock > 3 * effectiveTipRadius
  | 'unreached_concave_detail' // local concave curvature < -1/(r_tip + tol) over >= 4*pi*r_tip^2 -> recommend + Add Rest
  | 'dead_tip_rubbing'         // deadTipDistanceRatio > 0.25 (< 12°) -> recommend flat shallow pass or larger ball
  | 'undersized_primary_ball'  // unchained r_tip <= 0.85mm across broad gentle stock (> 85% low curvature) -> recommend larger root ball + Rest

export interface ToolFitAdvisory {
  readonly kind: ToolFitAdvisoryKind
  readonly severity: 'info' | 'warning'
  readonly maxDepthExcessMm?: number
  readonly unreachedAreaMm2?: number
  readonly recommendedMaxTipRadius?: number
  readonly deadTipPercent?: number
}

export interface BallContactTelemetry {
  readonly latitudeBins: readonly [number, number, number, number, number, number, number, number, number] // 0-10°..80-90°
  readonly taperFlankDistance: number
  readonly totalCutDistance: number
  readonly deadTipDistanceRatio: number
  readonly downhillDistanceRatio: number
  readonly climbDistanceRatio: number
  readonly conventionalDistanceRatio: number
  readonly wearUniformityIndex: number // 0..100 normalized Shannon entropy
  readonly advisories: readonly ToolFitAdvisory[]
  // Ephemeral 0..255 quantized per-move buffers (never serialized to .camj; 255 = rapid sentinel):
  readonly moveContactAngles: Uint8Array
  readonly moveStepoverRatio?: Uint8Array       // populated by S5
  readonly moveChipLoadRatio?: Uint8Array       // populated by S7
  readonly moveRemainingStockRatio?: Uint8Array // populated from S2 surfaceStockMap
}

export interface BallContactToolInput {
  readonly type: Tool['type'] | string
  readonly diameter: number
  readonly radius: number
  readonly cuttingLength?: number
  readonly taperedBall?: TaperedBallProfile | null
}

export interface BallContactSurfaceMeshInput extends FinishSurfaceParallelCacheHost {
  readonly positions: Float32Array
  readonly index: Uint32Array
}

export interface BallContactAnalysisInput {
  readonly moves: readonly ToolpathMove[]
  readonly tool: BallContactToolInput
  readonly heightMap?: HeightMap
  readonly surfaceMesh?: BallContactSurfaceMeshInput
  readonly units?: Units
  readonly modelTopZ?: number
  readonly effectiveBottom?: number
  readonly stockTopZ?: number
  readonly priorStockMap?: Float32Array
  readonly isRestOperation?: boolean
  readonly hasPrecedingRough?: boolean
  readonly shankClearanceHit?: boolean
  readonly precomputedCurvature?: { readonly kappa2: Float32Array }
  readonly moveStepoverRatio?: Uint8Array
  readonly stepoverRatioAtMove?: (move: ToolpathMove) => number | undefined
  readonly moveChipLoadRatio?: Uint8Array
  readonly chipLoadMaxBoostScale?: number
  readonly moveRemainingStockRatio?: Uint8Array
}

export const RAPID_CONTACT_SENTINEL = 255
const DEAD_TIP_RATIO_THRESHOLD = 0.25
const UNDERSIZED_TIP_RADIUS_MM = 0.85
const LOW_CURVATURE_LIMIT_PER_MM = 1 / 3.175 // <= curvature of a 1/4" (3.175 mm radius) root ball
const UNDERSIZED_LOW_CURVATURE_SHARE = 0.85
const CLIMB_DIRECTION_SIN_THRESHOLD = 0.05
const DOWNHILL_SLOPE_EPS = 1e-6

type BallContactRefreshContext = Omit<BallContactAnalysisInput, 'moves' | 'moveRemainingStockRatio' | 'moveChipLoadRatio'>
const ballContactRefreshContextMap = new WeakMap<BallContactTelemetry, BallContactRefreshContext>()

function resolveHeightMap(input: BallContactAnalysisInput): HeightMap | null {
  if (input.heightMap) return input.heightMap
  const mesh = input.surfaceMesh
  if (!mesh || mesh.positions.length === 0 || mesh.index.length === 0) return null
  const cache = mesh.finishHeightMapCache
  if (cache && cache.size > 0) {
    let best: HeightMap | null = null
    for (const candidate of cache.values()) {
      if (!best || candidate.cellSize < best.cellSize) {
        best = candidate
      }
    }
    if (best) return best
  }
  const bbox = computeXYBounds(mesh.positions)
  const rTip = Math.max(1e-3, effectiveToolTipRadius(input.tool))
  const cellSize = chooseHeightMapCellSize(bbox, Math.max(1e-3, rTip / 3), [])
  return getCachedHeightMap(mesh, mesh.positions, mesh.index, bbox, cellSize)
}

function sampleBilinearHeight(heightMap: HeightMap, x: number, y: number): number {
  const { width, height, originX, originY, cellSize, data } = heightMap
  if (width <= 0 || height <= 0) return -Infinity
  const gx = (x - originX) / cellSize - 0.5
  const gy = (y - originY) / cellSize - 0.5
  const x0 = Math.max(0, Math.min(width - 1, Math.floor(gx)))
  const y0 = Math.max(0, Math.min(height - 1, Math.floor(gy)))
  const x1 = Math.max(0, Math.min(width - 1, x0 + 1))
  const y1 = Math.max(0, Math.min(height - 1, y0 + 1))
  const fx = Math.max(0, Math.min(1, gx - x0))
  const fy = Math.max(0, Math.min(1, gy - y0))

  const w00 = (1 - fx) * (1 - fy)
  const w10 = fx * (1 - fy)
  const w01 = (1 - fx) * fy
  const w11 = fx * fy

  const z00 = data[y0 * width + x0]
  const z10 = data[y0 * width + x1]
  const z01 = data[y1 * width + x0]
  const z11 = data[y1 * width + x1]

  let sum = 0
  let wSum = 0
  if (Number.isFinite(z00)) { sum += w00 * z00; wSum += w00 }
  if (Number.isFinite(z10)) { sum += w10 * z10; wSum += w10 }
  if (Number.isFinite(z01)) { sum += w01 * z01; wSum += w01 }
  if (Number.isFinite(z11)) { sum += w11 * z11; wSum += w11 }

  return wSum > 1e-12 ? sum / wSum : -Infinity
}

function sampleGridArrayAt(
  values: Float32Array,
  heightMap: HeightMap,
  x: number,
  y: number,
): number {
  const { width, height, originX, originY, cellSize } = heightMap
  if (width <= 0 || height <= 0) return -Infinity
  const ix = Math.max(0, Math.min(width - 1, Math.floor((x - originX) / cellSize)))
  const iy = Math.max(0, Math.min(height - 1, Math.floor((y - originY) / cellSize)))
  const idx = iy * width + ix
  return idx >= 0 && idx < values.length ? values[idx] : -Infinity
}

interface ContactSample {
  readonly hasContact: boolean
  readonly angleDeg: number
  readonly isTaperFlank: boolean
  readonly contactD: number
  readonly ux: number
  readonly uy: number
  readonly hasDirection: boolean
  readonly maxFootprintSurfZ: number
}

function cutterSurfaceOffset(
  d: number,
  rTip: number,
  rOuter: number,
  tapered: TaperedBallProfile | null,
): number {
  if (tapered) return taperedBallSurfaceOffset(tapered, d)
  const clamped = Math.min(rOuter, Math.max(0, d))
  if (clamped >= rTip) return rTip
  return rTip - Math.sqrt(Math.max(0, rTip * rTip - clamped * clamped))
}

function findContactAt(
  x: number,
  y: number,
  zTip: number,
  heightMap: HeightMap,
  pyramid: BlockSummaryPyramid,
  rTip: number,
  rOuter: number,
  tapered: TaperedBallProfile | null,
  cuttingLength: number | undefined,
): ContactSample {
  const { width, height, originX, originY, cellSize, data } = heightMap
  const rSearch = rOuter + 0.5 * cellSize
  const rSearchSq = rSearch * rSearch
  const rOuterSq = rOuter * rOuter

  let bestZReq = -Infinity
  let bestPx = x
  let bestPy = y
  let bestD = 0
  let hasContact = false
  let maxFootprintSurfZ = -Infinity

  const centerZ = sampleBilinearHeight(heightMap, x, y)
  if (Number.isFinite(centerZ)) {
    bestZReq = centerZ
    maxFootprintSurfZ = centerZ
    hasContact = true
  }

  const minIx = Math.max(0, Math.floor((x - rSearch - originX) / cellSize))
  const maxIx = Math.min(width - 1, Math.floor((x + rSearch - originX) / cellSize))
  const minIy = Math.max(0, Math.floor((y - rSearch - originY) / cellSize))
  const maxIy = Math.min(height - 1, Math.floor((y + rSearch - originY) / cellSize))

  if (minIx <= maxIx && minIy <= maxIy) {
    const minBx = minIx >> 2
    const maxBx = maxIx >> 2
    const minBy = minIy >> 2
    const maxBy = maxIy >> 2

    for (let by = minBy; by <= maxBy; by += 1) {
      const blockMinY = originY + by * 4 * cellSize
      const blockMaxY = originY + Math.min(height, (by + 1) * 4) * cellSize
      const dyBlock = y < blockMinY ? blockMinY - y : y > blockMaxY ? y - blockMaxY : 0

      for (let bx = minBx; bx <= maxBx; bx += 1) {
        const blockMax = pyramid.maxZ[by * pyramid.cols + bx]
        if (!Number.isFinite(blockMax)) continue

        const blockMinX = originX + bx * 4 * cellSize
        const blockMaxX = originX + Math.min(width, (bx + 1) * 4) * cellSize
        const dxBlock = x < blockMinX ? blockMinX - x : x > blockMaxX ? x - blockMaxX : 0
        const dMinSq = dxBlock * dxBlock + dyBlock * dyBlock
        if (dMinSq > rSearchSq) continue

        const dMin = Math.sqrt(dMinSq)
        const minCutterOffset = dMin <= rOuter ? cutterSurfaceOffset(dMin, rTip, rOuter, tapered) : rTip
        const canBeatContact = blockMax - minCutterOffset > bestZReq
        const canExceedFlute = cuttingLength !== undefined && blockMax - zTip > cuttingLength
        if (!canBeatContact && !canExceedFlute && blockMax <= maxFootprintSurfZ) continue

        const iyStart = Math.max(minIy, by * 4)
        const iyEnd = Math.min(maxIy, by * 4 + 3)
        const ixStart = Math.max(minIx, bx * 4)
        const ixEnd = Math.min(maxIx, bx * 4 + 3)

        for (let iy = iyStart; iy <= iyEnd; iy += 1) {
          const cy = originY + (iy + 0.5) * cellSize
          const dy = cy - y
          const rowOffset = iy * width
          for (let ix = ixStart; ix <= ixEnd; ix += 1) {
            const cx = originX + (ix + 0.5) * cellSize
            const dx = cx - x
            const dSq = dx * dx + dy * dy
            if (dSq > rSearchSq) continue
            const sz = data[rowOffset + ix]
            if (!Number.isFinite(sz)) continue
            if (sz > maxFootprintSurfZ) maxFootprintSurfZ = sz
            if (dSq <= rOuterSq) {
              const d = Math.sqrt(dSq)
              const zReq = sz - cutterSurfaceOffset(d, rTip, rOuter, tapered)
              if (zReq > bestZReq) {
                bestZReq = zReq
                bestPx = cx
                bestPy = cy
                bestD = d
                hasContact = true
              }
            }
          }
        }
      }
    }
  }

  if (!hasContact) {
    return {
      hasContact: false,
      angleDeg: 0,
      isTaperFlank: false,
      contactD: 0,
      ux: 0,
      uy: 0,
      hasDirection: false,
      maxFootprintSurfZ,
    }
  }

  // Sub-cell bilinear refinement around the winning cell so analytic 45° cones
  // and tilted planes converge accurately regardless of grid phase, while
  // strictly preserving d = 0 on flat planes.
  let span = cellSize
  for (let level = 0; level < 4; level += 1) {
    const step = span
    const seedX = bestPx
    const seedY = bestPy
    for (let ky = -1; ky <= 1; ky += 1) {
      for (let kx = -1; kx <= 1; kx += 1) {
        let qx = seedX + kx * step
        let qy = seedY + ky * step
        let dx = qx - x
        let dy = qy - y
        let d = Math.hypot(dx, dy)
        if (d > rOuter) {
          const scale = rOuter / d
          qx = x + dx * scale
          qy = y + dy * scale
          dx = qx - x
          dy = qy - y
          d = rOuter
        }
        const sz = sampleBilinearHeight(heightMap, qx, qy)
        if (!Number.isFinite(sz)) continue
        const zReq = sz - cutterSurfaceOffset(d, rTip, rOuter, tapered)
        if (zReq > bestZReq + 1e-12) {
          bestZReq = zReq
          bestPx = qx
          bestPy = qy
          bestD = d
        }
      }
    }
    span *= 0.4
  }

  // Re-evaluate exact centre (d = 0) to guarantee flat regions stay at 0°
  if (Number.isFinite(centerZ) && centerZ >= bestZReq - 1e-12) {
    bestPx = x
    bestPy = y
    bestD = 0
  }

  const isTaperFlank = tapered !== null && bestD > tapered.tanRadius + 1e-5 * tapered.tipRadius
  const angleDeg = isTaperFlank && tapered
    ? Math.max(0, Math.min(90, 90 - tapered.taperAngle))
    : (Math.asin(Math.min(1, bestD / Math.max(1e-9, rTip))) * 180) / Math.PI

  const uxRaw = bestPx - x
  const uyRaw = bestPy - y
  const uLen = Math.hypot(uxRaw, uyRaw)
  const hasDirection = uLen > 1e-6 * Math.max(1, rTip)

  return {
    hasContact: true,
    angleDeg,
    isTaperFlank,
    contactD: bestD,
    ux: hasDirection ? uxRaw / uLen : 0,
    uy: hasDirection ? uyRaw / uLen : 0,
    hasDirection,
    maxFootprintSurfZ,
  }
}

interface CurvatureDiagnosticsSummary {
  readonly unreachedAreaMm2: number
  readonly hasUnreachedRadii: boolean
  readonly recommendedMaxTipRadius: number
  readonly validCurvatureCells: number
  readonly lowCurvatureCells: number
}

interface CachedKappa2Entry {
  readonly width: number
  readonly height: number
  readonly cellSize: number
  readonly dataSig: string
  readonly kappa2: Float32Array
  readonly summaries: Map<string, CurvatureDiagnosticsSummary>
}

const cachedKappa2ByData = new WeakMap<Float32Array, CachedKappa2Entry>()
const cachedSummariesByExternalKappa2 = new WeakMap<Float32Array, Map<string, CurvatureDiagnosticsSummary>>()

function exactFloat32Signature(arr: Float32Array): string {
  const len = arr.length
  if (len === 0) return '0'
  let h1 = (0x811c9dc5 ^ len) | 0
  let h2 = (0x9e3779b9 ^ len) | 0
  if ((arr.byteOffset & 3) === 0) {
    const words = new Uint32Array(arr.buffer, arr.byteOffset, len)
    for (let i = 0; i < len; i += 1) {
      const w = words[i]
      h1 = Math.imul(h1 ^ w, 0x01000193)
      h2 = Math.imul(h2 ^ (w + i), 0x85ebca6b)
    }
  } else {
    const view = new DataView(arr.buffer, arr.byteOffset, arr.byteLength)
    for (let i = 0; i < len; i += 1) {
      const w = view.getUint32(i * 4, true)
      h1 = Math.imul(h1 ^ w, 0x01000193)
      h2 = Math.imul(h2 ^ (w + i), 0x85ebca6b)
    }
  }
  return `${len}:${(h1 >>> 0).toString(16)}-${(h2 >>> 0).toString(16)}`
}

function computeCurvatureDiagnosticsSummary(
  heightMap: HeightMap,
  kappa2: Float32Array,
  mmPerUnit: number,
  rTip: number,
): CurvatureDiagnosticsSummary {
  const { width, height, cellSize, data } = heightMap
  const cellAreaMm2 = cellSize * cellSize * mmPerUnit * mmPerUnit
  const rTipTol = rTip * 1.05
  const concaveLimit = -1 / rTipTol
  const inv2Cell = cellSize > 0 ? 1 / (2 * cellSize) : 0
  const invMmPerUnit = 1 / mmPerUnit

  let unreachedAreaMm2 = 0
  const unreachedRadii: number[] = []
  let validCurvatureCells = 0
  let lowCurvatureCells = 0

  const totalCells = width * height
  for (let idx = 0; idx < totalCells; idx += 1) {
    const k = kappa2[idx]
    if (!Number.isFinite(k)) continue
    validCurvatureCells += 1

    const kPerMm = k * invMmPerUnit
    if (Math.abs(kPerMm) <= LOW_CURVATURE_LIMIT_PER_MM) {
      lowCurvatureCells += 1
    }

    if (k < concaveLimit) {
      const ix = idx % width
      const iy = (idx - ix) / width
      let areaFactor = 1
      if (ix > 0 && ix < width - 1 && iy > 0 && iy < height - 1) {
        const zm = data[idx - 1]
        const zp = data[idx + 1]
        const zn = data[idx - width]
        const zs = data[idx + width]
        if (Number.isFinite(zm) && Number.isFinite(zp) && Number.isFinite(zn) && Number.isFinite(zs)) {
          const zx = (zp - zm) * inv2Cell
          const zy = (zs - zn) * inv2Cell
          areaFactor = Math.sqrt(1 + zx * zx + zy * zy)
        }
      }
      unreachedAreaMm2 += cellAreaMm2 * areaFactor
      unreachedRadii.push(-1 / k)
    }
  }

  let recommendedMaxTipRadius = 0
  const hasUnreachedRadii = unreachedRadii.length > 0
  if (hasUnreachedRadii) {
    unreachedRadii.sort((a, b) => a - b)
    const recommendedRaw = percentileSorted(unreachedRadii, 0.25)
    recommendedMaxTipRadius = Math.max(
      cellSize * 0.5,
      Math.min(rTip * 0.5, recommendedRaw),
    )
  }

  return {
    unreachedAreaMm2,
    hasUnreachedRadii,
    recommendedMaxTipRadius,
    validCurvatureCells,
    lowCurvatureCells,
  }
}

function getCachedCurvatureDiagnostics(
  heightMap: HeightMap,
  externalKappa2: Float32Array | undefined,
  mmPerUnit: number,
  rTip: number,
): CurvatureDiagnosticsSummary {
  const dataSig = exactFloat32Signature(heightMap.data)
  if (externalKappa2) {
    let map = cachedSummariesByExternalKappa2.get(externalKappa2)
    if (!map) {
      map = new Map()
      cachedSummariesByExternalKappa2.set(externalKappa2, map)
    }
    const extSig = exactFloat32Signature(externalKappa2)
    const key = `${heightMap.width}:${heightMap.height}:${heightMap.cellSize}:${dataSig}:${extSig}:${mmPerUnit}:${rTip}`
    let summary = map.get(key)
    if (!summary) {
      summary = computeCurvatureDiagnosticsSummary(heightMap, externalKappa2, mmPerUnit, rTip)
      map.set(key, summary)
    }
    return summary
  }

  let entry = cachedKappa2ByData.get(heightMap.data)
  if (
    !entry
    || entry.width !== heightMap.width
    || entry.height !== heightMap.height
    || entry.cellSize !== heightMap.cellSize
    || entry.dataSig !== dataSig
  ) {
    entry = {
      width: heightMap.width,
      height: heightMap.height,
      cellSize: heightMap.cellSize,
      dataSig,
      kappa2: computeSmoothedConcavityKappa2(heightMap),
      summaries: new Map(),
    }
    cachedKappa2ByData.set(heightMap.data, entry)
  }

  const summaryKey = `${mmPerUnit}:${rTip}`
  let summary = entry.summaries.get(summaryKey)
  if (!summary) {
    summary = computeCurvatureDiagnosticsSummary(heightMap, entry.kappa2, mmPerUnit, rTip)
    entry.summaries.set(summaryKey, summary)
  }
  return summary
}

function computeSmoothedConcavityKappa2(heightMap: HeightMap): Float32Array {
  const { width, height, cellSize, data } = heightMap
  const count = width * height
  const temp = new Float32Array(count)
  const smoothed = new Float32Array(count)
  const kappa2 = new Float32Array(count)
  kappa2.fill(Number.NaN)

  if (width < 3 || height < 3 || !(cellSize > 0)) return kappa2

  // Separable 3x3 Gaussian smoothing [0.25, 0.5, 0.25] along X then Y,
  // ignoring non-finite void cells and normalizing weights.
  for (let iy = 0; iy < height; iy += 1) {
    const row = iy * width
    for (let ix = 0; ix < width; ix += 1) {
      let acc = 0
      let wSum = 0
      const z0 = ix > 0 ? data[row + ix - 1] : Number.NaN
      const z1 = data[row + ix]
      const z2 = ix + 1 < width ? data[row + ix + 1] : Number.NaN
      if (Number.isFinite(z0)) { acc += 0.25 * z0; wSum += 0.25 }
      if (Number.isFinite(z1)) { acc += 0.5 * z1; wSum += 0.5 }
      if (Number.isFinite(z2)) { acc += 0.25 * z2; wSum += 0.25 }
      temp[row + ix] = wSum > 0 && Number.isFinite(z1) ? acc / wSum : Number.NaN
    }
  }

  for (let iy = 0; iy < height; iy += 1) {
    const row = iy * width
    for (let ix = 0; ix < width; ix += 1) {
      const z1 = temp[row + ix]
      if (!Number.isFinite(z1)) {
        smoothed[row + ix] = Number.NaN
        continue
      }
      let acc = 0
      let wSum = 0
      const z0 = iy > 0 ? temp[(iy - 1) * width + ix] : Number.NaN
      const z2 = iy + 1 < height ? temp[(iy + 1) * width + ix] : Number.NaN
      if (Number.isFinite(z0)) { acc += 0.25 * z0; wSum += 0.25 }
      acc += 0.5 * z1; wSum += 0.5
      if (Number.isFinite(z2)) { acc += 0.25 * z2; wSum += 0.25 }
      smoothed[row + ix] = acc / wSum
    }
  }

  const inv2h = 1 / (2 * cellSize)
  const invH2 = 1 / (cellSize * cellSize)
  const inv4H2 = 1 / (4 * cellSize * cellSize)

  for (let iy = 1; iy < height - 1; iy += 1) {
    const rowPrev = (iy - 1) * width
    const row = iy * width
    const rowNext = (iy + 1) * width
    for (let ix = 1; ix < width - 1; ix += 1) {
      const zc = smoothed[row + ix]
      const zm = smoothed[row + ix - 1]
      const zp = smoothed[row + ix + 1]
      const zn = smoothed[rowPrev + ix]
      const zs = smoothed[rowNext + ix]
      const zmm = smoothed[rowPrev + ix - 1]
      const zpm = smoothed[rowPrev + ix + 1]
      const zmp = smoothed[rowNext + ix - 1]
      const zpp = smoothed[rowNext + ix + 1]
      if (
        !Number.isFinite(zc) || !Number.isFinite(zm) || !Number.isFinite(zp)
        || !Number.isFinite(zn) || !Number.isFinite(zs) || !Number.isFinite(zmm)
        || !Number.isFinite(zpm) || !Number.isFinite(zmp) || !Number.isFinite(zpp)
      ) {
        continue
      }

      const zx = (zp - zm) * inv2h
      const zy = (zs - zn) * inv2h
      const zxx = (zp - 2 * zc + zm) * invH2
      const zyy = (zs - 2 * zc + zn) * invH2
      const zxy = (zpp - zpm - zmp + zmm) * inv4H2

      const g = 1 + zx * zx + zy * zy
      const w = Math.sqrt(g)
      const meanH = -((1 + zy * zy) * zxx - 2 * zx * zy * zxy + (1 + zx * zx) * zyy) / (2 * g * w)
      const gaussK = (zxx * zyy - zxy * zxy) / (g * g)
      const disc = Math.max(0, meanH * meanH - gaussK)
      kappa2[row + ix] = meanH - Math.sqrt(disc)
    }
  }

  return kappa2
}

function percentileSorted(sorted: number[], fraction: number): number {
  if (sorted.length === 0) return 0
  const idx = Math.max(0, Math.min(sorted.length - 1, Math.floor(fraction * (sorted.length - 1))))
  return sorted[idx]
}

export interface BallContactChunkSetup {
  readonly heightMap: HeightMap
  readonly tool: BallContactToolInput
  readonly stockTopZ: number
  readonly priorStockMap?: Float32Array
  readonly isRestOperation: boolean
  readonly hasPrecedingRough: boolean
  readonly computeRemainingStockRatio: boolean
}

export interface BallContactChunkJob {
  readonly startIndex: number
  readonly kinds: Uint8Array
  readonly coords: Float64Array
}

export interface BallContactChunkResult {
  readonly startIndex: number
  readonly moveContactAngles: Uint8Array
  readonly moveRemainingStockRatio?: Uint8Array
  readonly bins: readonly [number, number, number, number, number, number, number, number, number]
  readonly taperFlankDistance: number
  readonly totalCutDistance: number
  readonly deadTipDistance: number
  readonly downhillDistance: number
  readonly climbDistance: number
  readonly conventionalDistance: number
  readonly maxDepthExcessUnits: number
  readonly shankLiftHit: boolean
  readonly maxResidualUnits: number
  readonly minCutZ: number
}

export interface AnalyzeBallContactAsyncOptions {
  readonly surfaceBatchPool?: SurfaceComputePoolProvider
  readonly contextKey?: string
  readonly signal?: AbortSignal
}

function resolveToolContactParams(tool: BallContactToolInput): {
  readonly tapered: TaperedBallProfile | null
  readonly rTip: number
  readonly rOuter: number
  readonly deadTipAngle: number
  readonly cuttingLength: number | undefined
} {
  const tapered = tool.type === 'tapered_ball_endmill' ? (tool.taperedBall ?? null) : null
  const rTip = Math.max(1e-6, tapered ? tapered.tipRadius : effectiveToolTipRadius(tool))
  const rOuter = Math.max(rTip, tapered ? tapered.outerRadius : tool.radius)
  const deadTipAngle = toolDeadTipAngleDeg(tool)
  const cuttingLength = tool.cuttingLength !== undefined && tool.cuttingLength > 0
    ? tool.cuttingLength
    : undefined
  return { tapered, rTip, rOuter, deadTipAngle, cuttingLength }
}

function evaluateBallContactPacked(
  startIndex: number,
  kinds: Uint8Array,
  coords: Float64Array,
  heightMap: HeightMap,
  pyramid: BlockSummaryPyramid,
  tool: BallContactToolInput,
  stockTopZ: number,
  priorStockMap: Float32Array | undefined,
  isRestOperation: boolean,
  hasPrecedingRough: boolean,
  computeRemainingStockRatio: boolean,
): BallContactChunkResult {
  const count = kinds.length
  const moveContactAngles = new Uint8Array(count)
  moveContactAngles.fill(RAPID_CONTACT_SENTINEL)
  const moveRemainingStockRatio = computeRemainingStockRatio && priorStockMap
    ? new Uint8Array(count).fill(RAPID_CONTACT_SENTINEL)
    : undefined

  const { tapered, rTip, rOuter, deadTipAngle, cuttingLength } = resolveToolContactParams(tool)
  const bins: [number, number, number, number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0, 0, 0, 0]
  let taperFlankDistance = 0
  let totalCutDistance = 0
  let deadTipDistance = 0
  let downhillDistance = 0
  let climbDistance = 0
  let conventionalDistance = 0
  let maxDepthExcessUnits = 0
  let shankLiftHit = false
  let maxResidualUnits = 0
  let minCutZ = Infinity

  const sampleStep = Math.max(heightMap.cellSize, 0.5 * rTip)

  for (let i = 0; i < count; i += 1) {
    if (kinds[i] === 0) continue
    const off = i * 6
    const fromX = coords[off]
    const fromY = coords[off + 1]
    const fromZ = coords[off + 2]
    const dx = coords[off + 3] - fromX
    const dy = coords[off + 4] - fromY
    const dz = coords[off + 5] - fromZ
    const segLen3D = Math.hypot(dx, dy, dz)
    if (!(segLen3D > 1e-9)) continue

    const xyLen = Math.hypot(dx, dy)
    const vx = xyLen > 1e-9 ? dx / xyLen : 0
    const vy = xyLen > 1e-9 ? dy / xyLen : 0
    const isDownhill = xyLen > 1e-9 && dz < -DOWNHILL_SLOPE_EPS * segLen3D

    const sampleCount = Math.min(64, Math.max(1, Math.ceil(segLen3D / sampleStep)))
    const ds = segLen3D / sampleCount

    let angleWeightSum = 0
    let angleDistSum = 0
    let residualWeightSum = 0
    let residualDistSum = 0

    for (let s = 0; s < sampleCount; s += 1) {
      const t = (s + 0.5) / sampleCount
      const px = fromX + dx * t
      const py = fromY + dy * t
      const pz = fromZ + dz * t
      if (pz < minCutZ) minCutZ = pz

      const contact = findContactAt(
        px,
        py,
        pz,
        heightMap,
        pyramid,
        rTip,
        rOuter,
        tapered,
        cuttingLength,
      )
      if (!contact.hasContact) continue

      totalCutDistance += ds
      if (isDownhill) downhillDistance += ds

      if (contact.isTaperFlank) {
        taperFlankDistance += ds
      } else {
        const binIndex = Math.min(8, Math.max(0, Math.floor(contact.angleDeg / 10)))
        bins[binIndex] += ds
        if (contact.angleDeg < deadTipAngle) {
          deadTipDistance += ds
        }
      }

      if (contact.hasDirection && xyLen > 1e-9) {
        const cross = vx * contact.uy - vy * contact.ux
        if (cross < -CLIMB_DIRECTION_SIN_THRESHOLD) {
          climbDistance += ds
        } else if (cross > CLIMB_DIRECTION_SIN_THRESHOLD) {
          conventionalDistance += ds
        }
      }

      if (cuttingLength !== undefined && Number.isFinite(contact.maxFootprintSurfZ)) {
        const localDepth = contact.maxFootprintSurfZ - pz
        if (localDepth > cuttingLength + 1e-4) {
          const excess = localDepth - cuttingLength
          if (excess > maxDepthExcessUnits) maxDepthExcessUnits = excess
        } else if (
          tapered !== null
          && localDepth >= cuttingLength - 1e-4
          && contact.contactD >= tapered.fluteTopRadius - 0.5 * heightMap.cellSize
        ) {
          shankLiftHit = true
        }
      }

      if (priorStockMap) {
        const localStockTop = sampleGridArrayAt(priorStockMap, heightMap, px, py)
        if (Number.isFinite(localStockTop)) {
          const residual = localStockTop - pz
          if (!isRestOperation && residual > maxResidualUnits) {
            maxResidualUnits = residual
          }
          if (moveRemainingStockRatio) {
            residualWeightSum += Math.max(0, residual) * ds
            residualDistSum += ds
          }
        }
      } else if (!isRestOperation && !hasPrecedingRough && Number.isFinite(stockTopZ)) {
        const residual = stockTopZ - pz
        if (residual > maxResidualUnits) maxResidualUnits = residual
      }

      angleWeightSum += contact.angleDeg * ds
      angleDistSum += ds
    }

    if (angleDistSum > 0) {
      const meanAngle = angleWeightSum / angleDistSum
      moveContactAngles[i] = Math.min(254, Math.max(0, Math.round((meanAngle / 90) * 254)))
    }
    if (moveRemainingStockRatio && residualDistSum > 0) {
      const meanResidual = residualWeightSum / residualDistSum
      const ratio = Math.min(1, Math.max(0, meanResidual / (3 * rTip)))
      moveRemainingStockRatio[i] = Math.min(254, Math.max(0, Math.round(ratio * 254)))
    }
  }

  return {
    startIndex,
    moveContactAngles,
    ...(moveRemainingStockRatio ? { moveRemainingStockRatio } : {}),
    bins,
    taperFlankDistance,
    totalCutDistance,
    deadTipDistance,
    downhillDistance,
    climbDistance,
    conventionalDistance,
    maxDepthExcessUnits,
    shankLiftHit,
    maxResidualUnits,
    minCutZ,
  }
}

export function createBallContactChunkKernelInstance(
  setup: BallContactChunkSetup,
): ComputeKernelInstance<BallContactChunkJob, BallContactChunkResult> {
  const pyramid = getCachedHeightBlockPyramid(setup.heightMap)
  return {
    run(jobs: readonly ComputeJob<BallContactChunkJob>[]) {
      return jobs.map((job) => ({
        jobIndex: job.jobIndex,
        payload: evaluateBallContactPacked(
          job.payload.startIndex,
          job.payload.kinds,
          job.payload.coords,
          setup.heightMap,
          pyramid,
          setup.tool,
          setup.stockTopZ,
          setup.priorStockMap,
          setup.isRestOperation,
          setup.hasPrecedingRough,
          setup.computeRemainingStockRatio,
        ),
      }))
    },
  }
}

function finalizeBallContactTelemetry(
  input: BallContactAnalysisInput,
  heightMap: HeightMap,
  pyramid: BlockSummaryPyramid,
  bins: [number, number, number, number, number, number, number, number, number],
  taperFlankDistance: number,
  totalCutDistance: number,
  deadTipDistance: number,
  downhillDistance: number,
  climbDistance: number,
  conventionalDistance: number,
  maxDepthExcessUnits: number,
  shankLiftHit: boolean,
  maxResidualUnits: number,
  minCutZ: number,
  moveContactAngles: Uint8Array,
  computedStepoverRatio: Uint8Array | null,
  resolvedMoveChipLoadRatio: Uint8Array | undefined,
  computedRemainingStockRatio: Uint8Array | null,
): BallContactTelemetry {
  const units: Units = input.units ?? 'mm'
  const mmPerUnit = units === 'inch' ? 25.4 : 1
  const { tapered, rTip, cuttingLength } = resolveToolContactParams(input.tool)
  const isRestOperation = Boolean(input.isRestOperation)

  const deadTipDistanceRatio = totalCutDistance > 0 ? deadTipDistance / totalCutDistance : 0
  const downhillDistanceRatio = totalCutDistance > 0 ? downhillDistance / totalCutDistance : 0
  const climbDistanceRatio = totalCutDistance > 0 ? climbDistance / totalCutDistance : 0
  const conventionalDistanceRatio = totalCutDistance > 0 ? conventionalDistance / totalCutDistance : 0

  let wearUniformityIndex = 0
  if (totalCutDistance > 0) {
    const zoneCount = tapered ? 10 : 9
    let entropy = 0
    for (let b = 0; b < 9; b += 1) {
      const p = bins[b] / totalCutDistance
      if (p > 1e-12) entropy -= p * Math.log(p)
    }
    if (tapered) {
      const pTaper = taperFlankDistance / totalCutDistance
      if (pTaper > 1e-12) entropy -= pTaper * Math.log(pTaper)
    }
    wearUniformityIndex = Math.max(0, Math.min(100, (entropy / Math.log(zoneCount)) * 100))
  }

  const minUnreachedAreaMm2 = 4 * Math.PI * rTip * rTip * mmPerUnit * mmPerUnit
  const {
    unreachedAreaMm2,
    hasUnreachedRadii,
    recommendedMaxTipRadius,
    validCurvatureCells,
    lowCurvatureCells,
  } = getCachedCurvatureDiagnostics(heightMap, input.precomputedCurvature?.kappa2, mmPerUnit, rTip)

  const advisories: ToolFitAdvisory[] = []

  if (cuttingLength !== undefined && (maxDepthExcessUnits > 1e-4 || shankLiftHit)) {
    const topRef = input.modelTopZ ?? (Number.isFinite(pyramid.maxFiniteZ) ? pyramid.maxFiniteZ : 0)
    const bottomRef = Number.isFinite(minCutZ) ? minCutZ : (input.effectiveBottom ?? topRef)
    const spanExcess = Math.max(0, topRef - bottomRef - cuttingLength)
    const excessUnits = maxDepthExcessUnits > 1e-4 ? maxDepthExcessUnits : spanExcess
    advisories.push({
      kind: 'exceeds_cutting_length',
      severity: 'warning',
      maxDepthExcessMm: Number((excessUnits * mmPerUnit).toFixed(3)),
    })
  }

  if (!isRestOperation && totalCutDistance > 0 && maxResidualUnits > 3 * rTip + 1e-4) {
    advisories.push({
      kind: 'deep_unroughed_plug',
      severity: 'warning',
      maxDepthExcessMm: Number(((maxResidualUnits - 3 * rTip) * mmPerUnit).toFixed(3)),
    })
  }

  if (unreachedAreaMm2 >= minUnreachedAreaMm2 && hasUnreachedRadii) {
    advisories.push({
      kind: 'unreached_concave_detail',
      severity: 'info',
      unreachedAreaMm2: Number(unreachedAreaMm2.toFixed(2)),
      recommendedMaxTipRadius: Number(recommendedMaxTipRadius.toFixed(4)),
    })
  }

  if (totalCutDistance > 0 && deadTipDistanceRatio > DEAD_TIP_RATIO_THRESHOLD) {
    advisories.push({
      kind: 'dead_tip_rubbing',
      severity: 'warning',
      deadTipPercent: Math.round(deadTipDistanceRatio * 1000) / 10,
    })
  }

  const rTipMm = rTip * mmPerUnit
  if (
    !isRestOperation
    && totalCutDistance > 0
    && rTipMm <= UNDERSIZED_TIP_RADIUS_MM
    && validCurvatureCells > 0
    && lowCurvatureCells / validCurvatureCells > UNDERSIZED_LOW_CURVATURE_SHARE
  ) {
    advisories.push({
      kind: 'undersized_primary_ball',
      severity: 'info',
    })
  }

  const moveStepoverRatio = input.moveStepoverRatio ?? computedStepoverRatio ?? undefined
  const moveRemainingStockRatio = input.moveRemainingStockRatio ?? computedRemainingStockRatio ?? undefined

  const telemetry: BallContactTelemetry = {
    latitudeBins: bins,
    taperFlankDistance,
    totalCutDistance,
    deadTipDistanceRatio,
    downhillDistanceRatio,
    climbDistanceRatio,
    conventionalDistanceRatio,
    wearUniformityIndex,
    advisories,
    moveContactAngles,
    ...(moveStepoverRatio ? { moveStepoverRatio } : {}),
    ...(resolvedMoveChipLoadRatio ? { moveChipLoadRatio: resolvedMoveChipLoadRatio } : {}),
    ...(moveRemainingStockRatio ? { moveRemainingStockRatio } : {}),
  }
  const {
    moves: _moves,
    moveRemainingStockRatio: _moveRemainingStockRatio,
    moveChipLoadRatio: _moveChipLoadRatio,
    ...restContext
  } = input
  const refreshContext: BallContactRefreshContext = {
    ...restContext,
    ...(input.moveChipLoadRatio !== undefined && restContext.chipLoadMaxBoostScale === undefined
      ? { chipLoadMaxBoostScale: 2.5 }
      : {}),
  }
  ballContactRefreshContextMap.set(telemetry, refreshContext)
  return telemetry
}

interface PreparedBallContactBatch {
  readonly pyramid: BlockSummaryPyramid
  readonly setup: BallContactChunkSetup
  readonly jobs: ComputeJob<BallContactChunkJob>[]
  readonly resolvedMoveChipLoadRatio: Uint8Array | undefined
  readonly computedStepoverRatio: Uint8Array | null
  readonly computeRemainingStockRatio: boolean
}

function prepareBallContactChunks(
  input: BallContactAnalysisInput,
  heightMap: HeightMap,
): PreparedBallContactBatch | null {
  const { moves, tool } = input
  if (moves.length < 128) return null

  const chunkSize = Math.max(64, Math.ceil(moves.length / 24))
  if (moves.length <= chunkSize) return null

  const chipLoadMaxScale = input.chipLoadMaxBoostScale !== undefined
    && Number.isFinite(input.chipLoadMaxBoostScale)
    && input.chipLoadMaxBoostScale > 0
    ? input.chipLoadMaxBoostScale
    : 2.5
  const computedChipLoadRatio = !input.moveChipLoadRatio && input.chipLoadMaxBoostScale !== undefined
    ? (() => {
        const out = new Uint8Array(moves.length)
        for (let i = 0; i < moves.length; i += 1) {
          const move = moves[i]
          if (move.kind !== 'cut' && move.kind !== 'lead_in' && move.kind !== 'lead_out') {
            out[i] = RAPID_CONTACT_SENTINEL
          } else {
            const scale = move.feedScale ?? 1
            const ratio = Math.min(1, Math.max(0, scale / chipLoadMaxScale))
            out[i] = Math.min(254, Math.max(0, Math.round(ratio * 254)))
          }
        }
        return out
      })()
    : null
  const resolvedMoveChipLoadRatio = input.moveChipLoadRatio ?? computedChipLoadRatio ?? undefined

  const computedStepoverRatio = !input.moveStepoverRatio && input.stepoverRatioAtMove
    ? (() => {
        const out = new Uint8Array(moves.length).fill(RAPID_CONTACT_SENTINEL)
        const fn = input.stepoverRatioAtMove!
        for (let i = 0; i < moves.length; i += 1) {
          const move = moves[i]
          if (move.kind === 'rapid' || move.kind === 'plunge') continue
          const segLen3D = Math.hypot(move.to.x - move.from.x, move.to.y - move.from.y, move.to.z - move.from.z)
          if (!(segLen3D > 1e-9)) continue
          const rawStepoverRatio = fn(move)
          if (rawStepoverRatio !== undefined && Number.isFinite(rawStepoverRatio)) {
            const clampedRatio = Math.min(1, Math.max(0, rawStepoverRatio))
            out[i] = Math.min(254, Math.max(0, Math.round(clampedRatio * 254)))
          }
        }
        return out
      })()
    : null

  const pyramid = getCachedHeightBlockPyramid(heightMap)
  const stockTopZ = input.stockTopZ ?? input.modelTopZ ?? (Number.isFinite(pyramid.maxFiniteZ) ? pyramid.maxFiniteZ : 0)
  const priorStockMap = input.priorStockMap
  const isRestOperation = Boolean(input.isRestOperation)
  const hasPrecedingRough = Boolean(input.hasPrecedingRough)
  const computeRemainingStockRatio = Boolean(!input.moveRemainingStockRatio && priorStockMap)

  const jobs: ComputeJob<BallContactChunkJob>[] = []
  for (let start = 0; start < moves.length; start += chunkSize) {
    const end = Math.min(moves.length, start + chunkSize)
    const count = end - start
    const kinds = new Uint8Array(count)
    const coords = new Float64Array(count * 6)
    for (let k = 0; k < count; k += 1) {
      const m = moves[start + k]
      kinds[k] = m.kind === 'rapid' || m.kind === 'plunge' ? 0 : 1
      const off = k * 6
      coords[off] = m.from.x
      coords[off + 1] = m.from.y
      coords[off + 2] = m.from.z
      coords[off + 3] = m.to.x
      coords[off + 4] = m.to.y
      coords[off + 5] = m.to.z
    }
    jobs.push({
      jobIndex: jobs.length,
      payload: { startIndex: start, kinds, coords },
    })
  }

  if (jobs.length < 2) return null

  return {
    pyramid,
    setup: {
      heightMap,
      tool,
      stockTopZ,
      ...(priorStockMap ? { priorStockMap } : {}),
      isRestOperation,
      hasPrecedingRough,
      computeRemainingStockRatio,
    },
    jobs,
    resolvedMoveChipLoadRatio,
    computedStepoverRatio,
    computeRemainingStockRatio,
  }
}

function assembleBallContactChunks(
  input: BallContactAnalysisInput,
  heightMap: HeightMap,
  prepared: PreparedBallContactBatch,
  results: readonly ComputeJobResult<BallContactChunkResult>[],
): BallContactTelemetry {
  const moveContactAngles = new Uint8Array(input.moves.length)
  moveContactAngles.fill(RAPID_CONTACT_SENTINEL)
  const computedRemainingStockRatio = prepared.computeRemainingStockRatio
    ? new Uint8Array(input.moves.length).fill(RAPID_CONTACT_SENTINEL)
    : null

  const bins: [number, number, number, number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0, 0, 0, 0]
  let taperFlankDistance = 0
  let totalCutDistance = 0
  let deadTipDistance = 0
  let downhillDistance = 0
  let climbDistance = 0
  let conventionalDistance = 0
  let maxDepthExcessUnits = 0
  let shankLiftHit = Boolean(input.shankClearanceHit)
  let maxResidualUnits = 0
  let minCutZ = Infinity

  for (let r = 0; r < results.length; r += 1) {
    const chunk = results[r].payload
    moveContactAngles.set(chunk.moveContactAngles, chunk.startIndex)
    if (computedRemainingStockRatio && chunk.moveRemainingStockRatio) {
      computedRemainingStockRatio.set(chunk.moveRemainingStockRatio, chunk.startIndex)
    }
    for (let b = 0; b < 9; b += 1) {
      bins[b] += chunk.bins[b]
    }
    taperFlankDistance += chunk.taperFlankDistance
    totalCutDistance += chunk.totalCutDistance
    deadTipDistance += chunk.deadTipDistance
    downhillDistance += chunk.downhillDistance
    climbDistance += chunk.climbDistance
    conventionalDistance += chunk.conventionalDistance
    if (chunk.maxDepthExcessUnits > maxDepthExcessUnits) maxDepthExcessUnits = chunk.maxDepthExcessUnits
    if (chunk.shankLiftHit) shankLiftHit = true
    if (chunk.maxResidualUnits > maxResidualUnits) maxResidualUnits = chunk.maxResidualUnits
    if (chunk.minCutZ < minCutZ) minCutZ = chunk.minCutZ
  }

  return finalizeBallContactTelemetry(
    input,
    heightMap,
    prepared.pyramid,
    bins,
    taperFlankDistance,
    totalCutDistance,
    deadTipDistance,
    downhillDistance,
    climbDistance,
    conventionalDistance,
    maxDepthExcessUnits,
    shankLiftHit,
    maxResidualUnits,
    minCutZ,
    moveContactAngles,
    prepared.computedStepoverRatio,
    prepared.resolvedMoveChipLoadRatio,
    computedRemainingStockRatio,
  )
}

export async function analyzeBallContactAsync(
  input: BallContactAnalysisInput,
  options?: AnalyzeBallContactAsyncOptions,
): Promise<BallContactTelemetry> {
  if (options?.signal?.aborted) {
    const abortError = new Error('ball contact analysis aborted')
    abortError.name = 'AbortError'
    throw abortError
  }

  if (!options?.surfaceBatchPool || input.moves.length < 128) {
    return analyzeBallContact(input)
  }

  const heightMap = resolveHeightMap(input)
  if (!heightMap) {
    return analyzeBallContact(input)
  }

  const prepared = prepareBallContactChunks(input, heightMap)
  if (!prepared) {
    return analyzeBallContact(input)
  }

  const { tool, priorStockMap } = input
  let priorSig = 'none'
  if (priorStockMap) {
    let h = (0x811c9dc5 ^ priorStockMap.length) >>> 0
    const step = Math.max(1, Math.floor(priorStockMap.length / 32))
    for (let i = 0; i < priorStockMap.length; i += step) {
      const v = Math.round((Number.isFinite(priorStockMap[i]) ? priorStockMap[i] : 0) * 1e4) | 0
      h = Math.imul(h ^ v, 0x01000193) >>> 0
    }
    priorSig = `${priorStockMap.length}:${h.toString(16)}`
  }
  const tb = tool.taperedBall
  const taperedSig = tb ? `${tb.outerRadius}:${tb.tipRadius}:${tb.taperAngle}:${tb.cuttingLength ?? 0}` : 'none'
  const setupSig = `${fingerprintHeightMap(heightMap)}:${tool.type}:${tool.diameter}:${tool.radius}:${taperedSig}:${prepared.setup.stockTopZ}:${Boolean(input.isRestOperation)}:${Boolean(input.hasPrecedingRough)}:${priorSig}`
  const resolvedContextKey = options.contextKey
    ? `${options.contextKey}|bc:${setupSig}`
    : `ball-contact:${setupSig}`

  const results = await runSurfaceKernelBatch(
    options.surfaceBatchPool,
    SURFACE_KERNEL_IDS.ballContactChunks,
    prepared.setup,
    prepared.jobs,
    createBallContactChunkKernelInstance,
    { contextKey: resolvedContextKey, signal: options.signal },
  )

  return assembleBallContactChunks(input, heightMap, prepared, results)
}

export function analyzeBallContact(input: BallContactAnalysisInput): BallContactTelemetry {
  const units: Units = input.units ?? 'mm'
  const mmPerUnit = units === 'inch' ? 25.4 : 1
  const { moves, tool } = input
  const moveContactAngles = new Uint8Array(moves.length)
  moveContactAngles.fill(RAPID_CONTACT_SENTINEL)

  const bins: [number, number, number, number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0, 0, 0, 0]
  const tapered = tool.type === 'tapered_ball_endmill' ? (tool.taperedBall ?? null) : null
  const rTip = Math.max(1e-6, tapered ? tapered.tipRadius : effectiveToolTipRadius(tool))
  const rOuter = Math.max(rTip, tapered ? tapered.outerRadius : tool.radius)
  const deadTipAngle = toolDeadTipAngleDeg(tool)
  const cuttingLength = tool.cuttingLength !== undefined && tool.cuttingLength > 0
    ? tool.cuttingLength
    : undefined

  const chipLoadMaxScale = input.chipLoadMaxBoostScale !== undefined
    && Number.isFinite(input.chipLoadMaxBoostScale)
    && input.chipLoadMaxBoostScale > 0
    ? input.chipLoadMaxBoostScale
    : 2.5
  const computedChipLoadRatio = !input.moveChipLoadRatio && input.chipLoadMaxBoostScale !== undefined
    ? (() => {
        const out = new Uint8Array(moves.length)
        for (let i = 0; i < moves.length; i += 1) {
          const move = moves[i]
          if (move.kind !== 'cut' && move.kind !== 'lead_in' && move.kind !== 'lead_out') {
            out[i] = RAPID_CONTACT_SENTINEL
          } else {
            const scale = move.feedScale ?? 1
            const ratio = Math.min(1, Math.max(0, scale / chipLoadMaxScale))
            out[i] = Math.min(254, Math.max(0, Math.round(ratio * 254)))
          }
        }
        return out
      })()
    : null
  const resolvedMoveChipLoadRatio = input.moveChipLoadRatio ?? computedChipLoadRatio ?? undefined

  const heightMap = resolveHeightMap(input)
  if (!heightMap) {
    const emptyTelemetry: BallContactTelemetry = {
      latitudeBins: bins,
      taperFlankDistance: 0,
      totalCutDistance: 0,
      deadTipDistanceRatio: 0,
      downhillDistanceRatio: 0,
      climbDistanceRatio: 0,
      conventionalDistanceRatio: 0,
      wearUniformityIndex: 0,
      advisories: [],
      moveContactAngles,
      ...(input.moveStepoverRatio ? { moveStepoverRatio: input.moveStepoverRatio } : {}),
      ...(resolvedMoveChipLoadRatio ? { moveChipLoadRatio: resolvedMoveChipLoadRatio } : {}),
      ...(input.moveRemainingStockRatio ? { moveRemainingStockRatio: input.moveRemainingStockRatio } : {}),
    }
    const {
      moves: _moves,
      moveRemainingStockRatio: _moveRemainingStockRatio,
      moveChipLoadRatio: _moveChipLoadRatio,
      ...restContext
    } = input
    const refreshContext: BallContactRefreshContext = {
      ...restContext,
      ...(input.moveChipLoadRatio !== undefined && restContext.chipLoadMaxBoostScale === undefined
        ? { chipLoadMaxBoostScale: 2.5 }
        : {}),
    }
    ballContactRefreshContextMap.set(emptyTelemetry, refreshContext)
    return emptyTelemetry
  }

  const prepared = prepareBallContactChunks(input, heightMap)
  if (prepared) {
    const instance = createBallContactChunkKernelInstance(prepared.setup)
    try {
      const results = instance.run(prepared.jobs)
      return assembleBallContactChunks(input, heightMap, prepared, results)
    } finally {
      instance.dispose?.()
    }
  }

  const pyramid = getCachedHeightBlockPyramid(heightMap)
  const stockTopZ = input.stockTopZ ?? input.modelTopZ ?? (Number.isFinite(pyramid.maxFiniteZ) ? pyramid.maxFiniteZ : 0)
  const priorStockMap = input.priorStockMap
  const isRestOperation = Boolean(input.isRestOperation)
  const hasPrecedingRough = Boolean(input.hasPrecedingRough)
  const computedRemainingStockRatio = !input.moveRemainingStockRatio && priorStockMap
    ? new Uint8Array(moves.length).fill(RAPID_CONTACT_SENTINEL)
    : null
  const computedStepoverRatio = !input.moveStepoverRatio && input.stepoverRatioAtMove
    ? new Uint8Array(moves.length).fill(RAPID_CONTACT_SENTINEL)
    : null

  let taperFlankDistance = 0
  let totalCutDistance = 0
  let deadTipDistance = 0
  let downhillDistance = 0
  let climbDistance = 0
  let conventionalDistance = 0
  let maxDepthExcessUnits = 0
  let shankLiftHit = Boolean(input.shankClearanceHit)
  let maxResidualUnits = 0
  let minCutZ = Infinity

  const sampleStep = Math.max(heightMap.cellSize, 0.5 * rTip)

  for (let i = 0; i < moves.length; i += 1) {
    const move = moves[i]
    if (move.kind === 'rapid' || move.kind === 'plunge') {
      moveContactAngles[i] = RAPID_CONTACT_SENTINEL
      continue
    }

    const dx = move.to.x - move.from.x
    const dy = move.to.y - move.from.y
    const dz = move.to.z - move.from.z
    const segLen3D = Math.hypot(dx, dy, dz)
    if (!(segLen3D > 1e-9)) {
      moveContactAngles[i] = RAPID_CONTACT_SENTINEL
      continue
    }

    const xyLen = Math.hypot(dx, dy)
    if (computedStepoverRatio && input.stepoverRatioAtMove) {
      const rawStepoverRatio = input.stepoverRatioAtMove(move)
      if (rawStepoverRatio !== undefined && Number.isFinite(rawStepoverRatio)) {
        const clampedRatio = Math.min(1, Math.max(0, rawStepoverRatio))
        computedStepoverRatio[i] = Math.min(254, Math.max(0, Math.round(clampedRatio * 254)))
      }
    }
    const vx = xyLen > 1e-9 ? dx / xyLen : 0
    const vy = xyLen > 1e-9 ? dy / xyLen : 0
    const isDownhill = xyLen > 1e-9 && dz < -DOWNHILL_SLOPE_EPS * segLen3D

    const sampleCount = Math.min(64, Math.max(1, Math.ceil(segLen3D / sampleStep)))
    const ds = segLen3D / sampleCount

    let angleWeightSum = 0
    let angleDistSum = 0
    let residualWeightSum = 0
    let residualDistSum = 0

    for (let s = 0; s < sampleCount; s += 1) {
      const t = (s + 0.5) / sampleCount
      const px = move.from.x + dx * t
      const py = move.from.y + dy * t
      const pz = move.from.z + dz * t
      if (pz < minCutZ) minCutZ = pz

      const contact = findContactAt(
        px,
        py,
        pz,
        heightMap,
        pyramid,
        rTip,
        rOuter,
        tapered,
        cuttingLength,
      )
      if (!contact.hasContact) continue

      totalCutDistance += ds
      if (isDownhill) downhillDistance += ds

      if (contact.isTaperFlank) {
        taperFlankDistance += ds
      } else {
        const binIndex = Math.min(8, Math.max(0, Math.floor(contact.angleDeg / 10)))
        bins[binIndex] += ds
        if (contact.angleDeg < deadTipAngle) {
          deadTipDistance += ds
        }
      }

      if (contact.hasDirection && xyLen > 1e-9) {
        // PureCutCNC Y-down convention (Contract 01 §3):
        // cross = vx * uy - vy * ux; cross < 0 -> Climb, cross > 0 -> Conventional.
        const cross = vx * contact.uy - vy * contact.ux
        if (cross < -CLIMB_DIRECTION_SIN_THRESHOLD) {
          climbDistance += ds
        } else if (cross > CLIMB_DIRECTION_SIN_THRESHOLD) {
          conventionalDistance += ds
        }
      }

      if (cuttingLength !== undefined && Number.isFinite(contact.maxFootprintSurfZ)) {
        const localDepth = contact.maxFootprintSurfZ - pz
        if (localDepth > cuttingLength + 1e-4) {
          const excess = localDepth - cuttingLength
          if (excess > maxDepthExcessUnits) maxDepthExcessUnits = excess
        } else if (
          tapered !== null
          && localDepth >= cuttingLength - 1e-4
          && contact.contactD >= tapered.fluteTopRadius - 0.5 * heightMap.cellSize
        ) {
          shankLiftHit = true
        }
      }

      if (priorStockMap) {
        const localStockTop = sampleGridArrayAt(priorStockMap, heightMap, px, py)
        if (Number.isFinite(localStockTop)) {
          const residual = localStockTop - pz
          if (!isRestOperation && residual > maxResidualUnits) {
            maxResidualUnits = residual
          }
          if (computedRemainingStockRatio) {
            residualWeightSum += Math.max(0, residual) * ds
            residualDistSum += ds
          }
        }
      } else if (!isRestOperation && !hasPrecedingRough && Number.isFinite(stockTopZ)) {
        const residual = stockTopZ - pz
        if (residual > maxResidualUnits) maxResidualUnits = residual
      }

      angleWeightSum += contact.angleDeg * ds
      angleDistSum += ds
    }

    if (angleDistSum > 0) {
      const meanAngle = angleWeightSum / angleDistSum
      moveContactAngles[i] = Math.min(254, Math.max(0, Math.round((meanAngle / 90) * 254)))
    } else {
      moveContactAngles[i] = RAPID_CONTACT_SENTINEL
    }
    if (computedRemainingStockRatio && residualDistSum > 0) {
      const meanResidual = residualWeightSum / residualDistSum
      const ratio = Math.min(1, Math.max(0, meanResidual / (3 * rTip)))
      computedRemainingStockRatio[i] = Math.min(254, Math.max(0, Math.round(ratio * 254)))
    }
  }

  const deadTipDistanceRatio = totalCutDistance > 0 ? deadTipDistance / totalCutDistance : 0
  const downhillDistanceRatio = totalCutDistance > 0 ? downhillDistance / totalCutDistance : 0
  const climbDistanceRatio = totalCutDistance > 0 ? climbDistance / totalCutDistance : 0
  const conventionalDistanceRatio = totalCutDistance > 0 ? conventionalDistance / totalCutDistance : 0

  // Normalized Shannon entropy across active contact zones (9 spherical bins + taper flank when tapered ball).
  let wearUniformityIndex = 0
  if (totalCutDistance > 0) {
    const zoneCount = tapered ? 10 : 9
    let entropy = 0
    for (let b = 0; b < 9; b += 1) {
      const p = bins[b] / totalCutDistance
      if (p > 1e-12) entropy -= p * Math.log(p)
    }
    if (tapered) {
      const pTaper = taperFlankDistance / totalCutDistance
      if (pTaper > 1e-12) entropy -= pTaper * Math.log(pTaper)
    }
    wearUniformityIndex = Math.max(0, Math.min(100, (entropy / Math.log(zoneCount)) * 100))
  }

  // Curvature diagnostics (zero S4 coupling: use caller's kappa2 when supplied, otherwise cached 3x3 smoothed FD).
  const minUnreachedAreaMm2 = 4 * Math.PI * rTip * rTip * mmPerUnit * mmPerUnit
  const {
    unreachedAreaMm2,
    hasUnreachedRadii,
    recommendedMaxTipRadius,
    validCurvatureCells,
    lowCurvatureCells,
  } = getCachedCurvatureDiagnostics(heightMap, input.precomputedCurvature?.kappa2, mmPerUnit, rTip)

  const advisories: ToolFitAdvisory[] = []

  // 1. exceeds_cutting_length
  if (cuttingLength !== undefined && (maxDepthExcessUnits > 1e-4 || shankLiftHit)) {
    const topRef = input.modelTopZ ?? (Number.isFinite(pyramid.maxFiniteZ) ? pyramid.maxFiniteZ : 0)
    const bottomRef = Number.isFinite(minCutZ) ? minCutZ : (input.effectiveBottom ?? topRef)
    const spanExcess = Math.max(0, topRef - bottomRef - cuttingLength)
    const excessUnits = maxDepthExcessUnits > 1e-4 ? maxDepthExcessUnits : spanExcess
    advisories.push({
      kind: 'exceeds_cutting_length',
      severity: 'warning',
      maxDepthExcessMm: Number((excessUnits * mmPerUnit).toFixed(3)),
    })
  }

  // 2. deep_unroughed_plug
  if (!isRestOperation && totalCutDistance > 0 && maxResidualUnits > 3 * rTip + 1e-4) {
    advisories.push({
      kind: 'deep_unroughed_plug',
      severity: 'warning',
      maxDepthExcessMm: Number(((maxResidualUnits - 3 * rTip) * mmPerUnit).toFixed(3)),
    })
  }

  // 3. unreached_concave_detail
  if (unreachedAreaMm2 >= minUnreachedAreaMm2 && hasUnreachedRadii) {
    advisories.push({
      kind: 'unreached_concave_detail',
      severity: 'info',
      unreachedAreaMm2: Number(unreachedAreaMm2.toFixed(2)),
      recommendedMaxTipRadius: Number(recommendedMaxTipRadius.toFixed(4)),
    })
  }

  // 4. dead_tip_rubbing
  if (totalCutDistance > 0 && deadTipDistanceRatio > DEAD_TIP_RATIO_THRESHOLD) {
    advisories.push({
      kind: 'dead_tip_rubbing',
      severity: 'warning',
      deadTipPercent: Math.round(deadTipDistanceRatio * 1000) / 10,
    })
  }

  // 5. undersized_primary_ball
  const rTipMm = rTip * mmPerUnit
  if (
    !isRestOperation
    && totalCutDistance > 0
    && rTipMm <= UNDERSIZED_TIP_RADIUS_MM
    && validCurvatureCells > 0
    && lowCurvatureCells / validCurvatureCells > UNDERSIZED_LOW_CURVATURE_SHARE
  ) {
    advisories.push({
      kind: 'undersized_primary_ball',
      severity: 'info',
    })
  }

  const moveStepoverRatio = input.moveStepoverRatio ?? computedStepoverRatio ?? undefined
  const moveRemainingStockRatio = input.moveRemainingStockRatio ?? computedRemainingStockRatio ?? undefined

  const telemetry: BallContactTelemetry = {
    latitudeBins: bins,
    taperFlankDistance,
    totalCutDistance,
    deadTipDistanceRatio,
    downhillDistanceRatio,
    climbDistanceRatio,
    conventionalDistanceRatio,
    wearUniformityIndex,
    advisories,
    moveContactAngles,
    ...(moveStepoverRatio ? { moveStepoverRatio } : {}),
    ...(resolvedMoveChipLoadRatio ? { moveChipLoadRatio: resolvedMoveChipLoadRatio } : {}),
    ...(moveRemainingStockRatio ? { moveRemainingStockRatio } : {}),
  }
  const {
    moves: _moves,
    moveRemainingStockRatio: _moveRemainingStockRatio,
    moveChipLoadRatio: _moveChipLoadRatio,
    ...restContext
  } = input
  const refreshContext: BallContactRefreshContext = {
    ...restContext,
    ...(input.moveChipLoadRatio !== undefined && restContext.chipLoadMaxBoostScale === undefined
      ? { chipLoadMaxBoostScale: 2.5 }
      : {}),
  }
  ballContactRefreshContextMap.set(telemetry, refreshContext)
  return telemetry
}

/**
 * Recompute per-move contact buffers (`moveContactAngles` and `moveRemainingStockRatio`)
 * after post-generation transforms (`optimizeLinearMoves`, `applyClampWarnings`) modify
 * the move array length or segmentation.
 */
export function refreshBallContactTelemetry(
  telemetry: BallContactTelemetry,
  moves: readonly ToolpathMove[],
): BallContactTelemetry {
  const ctx = ballContactRefreshContextMap.get(telemetry)
  if (!ctx) return telemetry
  return analyzeBallContact({
    ...ctx,
    moves,
  })
}

export async function refreshBallContactTelemetryAsync(
  telemetry: BallContactTelemetry,
  moves: readonly ToolpathMove[],
  options?: AnalyzeBallContactAsyncOptions,
): Promise<BallContactTelemetry> {
  const ctx = ballContactRefreshContextMap.get(telemetry)
  if (!ctx) return telemetry
  return analyzeBallContactAsync(
    {
      ...ctx,
      moves,
    },
    options,
  )
}

export function ballContactAdvisoriesToWarnings(
  telemetry: BallContactTelemetry,
  units: Units = 'mm',
  tipRadius?: number,
): ToolpathWarning[] {
  const warnings: ToolpathWarning[] = []
  const unitLabel = units === 'inch' ? 'in' : 'mm'
  const decimals = units === 'inch' ? 4 : 2

  for (const advisory of telemetry.advisories) {
    switch (advisory.kind) {
      case 'exceeds_cutting_length':
        warnings.push({
          code: 'finishBitFitExceedsCuttingLength',
          params: { excessMm: (advisory.maxDepthExcessMm ?? 0).toFixed(2) },
        })
        break
      case 'deep_unroughed_plug':
        warnings.push({
          code: 'finishBitFitDeepUnroughedPlug',
          params: { excessMm: (advisory.maxDepthExcessMm ?? 0).toFixed(2) },
        })
        break
      case 'unreached_concave_detail':
        warnings.push({
          code: 'finishBitFitUnreachedConcaveDetail',
          params: {
            areaMm2: (advisory.unreachedAreaMm2 ?? 0).toFixed(1),
            recommendedMaxTipRadius: (advisory.recommendedMaxTipRadius ?? 0).toFixed(decimals),
            units: unitLabel,
          },
        })
        break
      case 'dead_tip_rubbing':
        warnings.push({
          code: 'finishBitFitDeadTipRubbing',
          params: { deadTipPercent: String(advisory.deadTipPercent ?? 0) },
        })
        break
      case 'undersized_primary_ball':
        warnings.push({
          code: 'finishBitFitUndersizedPrimaryBall',
          params: {
            tipDiameter: tipRadius !== undefined ? (tipRadius * 2).toFixed(decimals) : '?',
            units: unitLabel,
          },
        })
        break
    }
  }

  return warnings
}

export function isBallContactSupportedTool(tool: { type: string } | null | undefined): boolean {
  return tool?.type === 'ball_endmill' || tool?.type === 'tapered_ball_endmill'
}

export const BIT_FIT_WARNING_CODES: readonly ToolpathWarning['code'][] = [
  'finishBitFitExceedsCuttingLength',
  'finishBitFitDeepUnroughedPlug',
  'finishBitFitUnreachedConcaveDetail',
  'finishBitFitDeadTipRubbing',
  'finishBitFitUndersizedPrimaryBall',
]
