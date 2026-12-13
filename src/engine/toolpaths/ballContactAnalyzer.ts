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
import {
  chooseHeightMapCellSize,
  computeXYBounds,
  getCachedHeightMap,
  type FinishSurfaceParallelCacheHost,
  type HeightMap,
} from './finishSurfaceParallel'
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

interface MaxZBlockPyramid {
  readonly cols: number
  readonly rows: number
  readonly blockMaxZ: Float32Array
  readonly minFiniteZ: number
  readonly maxFiniteZ: number
}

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

function buildMaxZPyramid(heightMap: HeightMap): MaxZBlockPyramid {
  const { width, height, data } = heightMap
  const cols = Math.ceil(width / 4)
  const rows = Math.ceil(height / 4)
  const blockMaxZ = new Float32Array(cols * rows)
  let minFiniteZ = Infinity
  let maxFiniteZ = -Infinity

  for (let by = 0; by < rows; by += 1) {
    const yStart = by * 4
    const yEnd = Math.min(height, yStart + 4)
    for (let bx = 0; bx < cols; bx += 1) {
      const xStart = bx * 4
      const xEnd = Math.min(width, xStart + 4)
      let blockMax = -Infinity
      for (let iy = yStart; iy < yEnd; iy += 1) {
        const rowOffset = iy * width
        for (let ix = xStart; ix < xEnd; ix += 1) {
          const z = data[rowOffset + ix]
          if (!Number.isFinite(z)) continue
          if (z > blockMax) blockMax = z
          if (z < minFiniteZ) minFiniteZ = z
          if (z > maxFiniteZ) maxFiniteZ = z
        }
      }
      blockMaxZ[by * cols + bx] = blockMax
    }
  }

  return { cols, rows, blockMaxZ, minFiniteZ, maxFiniteZ }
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
  pyramid: MaxZBlockPyramid,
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
        const blockMax = pyramid.blockMaxZ[by * pyramid.cols + bx]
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

function cellSurfaceAreaFactor(heightMap: HeightMap, ix: number, iy: number): number {
  const { width, height, cellSize, data } = heightMap
  if (ix <= 0 || ix >= width - 1 || iy <= 0 || iy >= height - 1) return 1
  const zm = data[iy * width + ix - 1]
  const zp = data[iy * width + ix + 1]
  const zn = data[(iy - 1) * width + ix]
  const zs = data[(iy + 1) * width + ix]
  if (!Number.isFinite(zm) || !Number.isFinite(zp) || !Number.isFinite(zn) || !Number.isFinite(zs)) {
    return 1
  }
  const zx = (zp - zm) / (2 * cellSize)
  const zy = (zs - zn) / (2 * cellSize)
  return Math.sqrt(1 + zx * zx + zy * zy)
}

function percentileSorted(sorted: number[], fraction: number): number {
  if (sorted.length === 0) return 0
  const idx = Math.max(0, Math.min(sorted.length - 1, Math.floor(fraction * (sorted.length - 1))))
  return sorted[idx]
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

  const pyramid = buildMaxZPyramid(heightMap)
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

  // Curvature diagnostics (zero S4 coupling: use caller's kappa2 when supplied, otherwise 3x3 smoothed FD).
  const kappa2 = input.precomputedCurvature?.kappa2 ?? computeSmoothedConcavityKappa2(heightMap)
  const cellAreaMm2 = heightMap.cellSize * heightMap.cellSize * mmPerUnit * mmPerUnit
  const rTipTol = rTip * 1.05
  const concaveLimit = -1 / rTipTol
  const minUnreachedAreaMm2 = 4 * Math.PI * rTip * rTip * mmPerUnit * mmPerUnit

  let unreachedAreaMm2 = 0
  const unreachedRadii: number[] = []
  let validCurvatureCells = 0
  let lowCurvatureCells = 0

  const totalCells = heightMap.width * heightMap.height
  for (let idx = 0; idx < totalCells; idx += 1) {
    const k = kappa2[idx]
    if (!Number.isFinite(k)) continue
    validCurvatureCells += 1

    const kPerMm = k / mmPerUnit
    if (Math.abs(kPerMm) <= LOW_CURVATURE_LIMIT_PER_MM) {
      lowCurvatureCells += 1
    }

    if (k < concaveLimit) {
      const ix = idx % heightMap.width
      const iy = (idx - ix) / heightMap.width
      const areaFactor = cellSurfaceAreaFactor(heightMap, ix, iy)
      unreachedAreaMm2 += cellAreaMm2 * areaFactor
      unreachedRadii.push(-1 / k)
    }
  }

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
  if (unreachedAreaMm2 >= minUnreachedAreaMm2 && unreachedRadii.length > 0) {
    unreachedRadii.sort((a, b) => a - b)
    const recommendedRaw = percentileSorted(unreachedRadii, 0.25)
    const recommendedMaxTipRadius = Math.max(
      heightMap.cellSize * 0.5,
      Math.min(rTip * 0.5, recommendedRaw),
    )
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
