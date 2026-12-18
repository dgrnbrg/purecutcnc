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

import { effectiveToolTipRadius } from '../../taperedBallGeometry'
import type { Operation, Point } from '../../types/project'
import type { Units } from '../../utils/units'
import { appendAll } from './appendAll'
import { retractToSafe, transitionToCutEntry } from './pocket'
import type { NormalizedTool, ToolpathMove, ToolpathPoint } from './types'

/**
 * Air-skip threshold for progressive 3D rest peel layers:
 * skip samples where `z_peel,k >= stockZ - 1e-4`.
 */
export const PEEL_AIR_SKIP_EPSILON = 1e-4

/**
 * Semi-finish stepover multiplier for intermediate peel layers (`1.5×` detail spacing).
 */
export const PEEL_SEMI_FINISH_SPACING_MULTIPLIER = 1.5

/**
 * Lateral stagger factor (`0.5 * stepdown`) applied across alternating peel layers.
 */
export const PEEL_STAGGER_STEPDOWN_FACTOR = 0.5

const MAX_PEEL_LAYERS = 1024
const MAX_RESIDUAL_GRID_SAMPLES = 400_000
const MAX_ACTIVE_CELL_GRID = 1_200_000
const MAX_SAMPLES_PER_INTERVAL = 20_000
const MAX_CONVEX_REFINE_DEPTH = 8
const STEPDOWN_EPSILON = 1e-6

export function computeConvexRefineEpsilon(
  cellSize: number,
  effectiveMaxStepdown: number,
  units: Units,
): number {
  const unitFloor = units === 'inch' ? 0.005 / 25.4 : 0.005
  const unitCap = units === 'inch' ? 0.01 / 25.4 : 0.01
  const raw = Math.max(cellSize * 0.03, unitFloor)
  const stepdownCap = Number.isFinite(effectiveMaxStepdown) && effectiveMaxStepdown > 0
    ? 0.02 * effectiveMaxStepdown
    : unitCap
  return Math.max(1e-6, Math.min(raw, stepdownCap, unitCap))
}

export interface PeelPoint2D {
  readonly x: number
  readonly y: number
}

/**
 * Structural subset of `SurfaceInProcessStockMap` (`src/engine/toolpaths/surfaceStockMap.ts`)
 * so `[S2b]` peel planning remains decoupled from `[S2a]` compilation order.
 */
export interface SurfaceStockMapLike {
  readonly width: number
  readonly height: number
  readonly minX: number
  readonly minY: number
  readonly cellSize: number
  readonly stockZ: Float32Array
  sampleStockZ(x: number, y: number): number
}

export interface SurfaceRest3dPeelLayer {
  readonly layerIndex: number
  readonly depthBelowStock: number
  readonly spacing: number
  readonly staggerOffset: number
}

export interface SurfaceRest3dPeelPlan {
  readonly maxResidualDepth: number
  readonly effectiveMaxStepdown: number
  readonly peelPassCount: number
  readonly layers: readonly SurfaceRest3dPeelLayer[]
}

export interface SurfaceRest3dPeelOptions {
  readonly stockMap: SurfaceStockMapLike
  readonly finalCutZ: (x: number, y: number) => number
  readonly tool: Pick<NormalizedTool, 'radius' | 'type' | 'taperedBall' | 'cuttingLength'>
  readonly operation?: Partial<Pick<Operation, 'stepdown' | 'debugToolpath'>>
  readonly units?: Units
  readonly effectiveMaxStepdown?: number
  readonly spacing: number
  readonly regions: readonly (readonly PeelPoint2D[])[]
  readonly safeZ: number
  readonly angleDeg?: number
  readonly sampleSpacing?: number
  readonly minCutZAtPoint?: (point: Point) => number
  readonly maxResidualDepth?: number
  readonly includeFinalPass?: boolean
}

export interface SurfaceRest3dPeelLayerMoves {
  readonly layerIndex: number
  readonly isFinalPass: boolean
  readonly spacing: number
  readonly staggerOffset: number
  readonly moves: ToolpathMove[]
}

export interface SurfaceRest3dPeelResult {
  readonly plan: SurfaceRest3dPeelPlan
  readonly layers: readonly SurfaceRest3dPeelLayerMoves[]
  readonly moves: ToolpathMove[]
  readonly stepLevels: Set<number>
}

interface BBox2D {
  minX: number
  maxX: number
  minY: number
  maxY: number
}

interface SampledCutPoint {
  x: number
  y: number
  z: number
  rotX: number
}

/**
 * Zero-knob automatic stepdown rule:
 * use `operation.stepdown` when explicitly positive, otherwise
 * `Math.min(tool.cuttingLength ?? Infinity, 3 * effectiveToolTipRadius(tool))`.
 */
export function resolveEffectiveMaxStepdown(
  operation: Partial<Pick<Operation, 'stepdown'>>,
  tool: Pick<NormalizedTool, 'radius' | 'type' | 'taperedBall' | 'cuttingLength'>,
): number {
  if (typeof operation.stepdown === 'number' && Number.isFinite(operation.stepdown) && operation.stepdown > 0) {
    return operation.stepdown
  }
  const tipRadius = effectiveToolTipRadius(tool)
  const fluteLength =
    typeof tool.cuttingLength === 'number' && Number.isFinite(tool.cuttingLength) && tool.cuttingLength > 0
      ? tool.cuttingLength
      : tool.taperedBall && Number.isFinite(tool.taperedBall.cuttingLength) && tool.taperedBall.cuttingLength > 0
        ? tool.taperedBall.cuttingLength
        : Infinity
  return Math.min(fluteLength, 3 * tipRadius)
}

/**
 * Progressive surface-following peel Z at `(x, y)` for layer `k` (`1 <= k < K`):
 * `z_peel,k(x, y) = Math.max(finalCutZ(x, y), stockZ(x, y) - k * effectiveMaxStepdown)`.
 */
export function peelLayerTargetZ(
  stockZ: number,
  finalZ: number,
  layerIndex: number,
  effectiveMaxStepdown: number,
): number {
  if (!Number.isFinite(stockZ) || !Number.isFinite(finalZ)) return Number.NaN
  return Math.max(finalZ, stockZ - layerIndex * effectiveMaxStepdown)
}

/**
 * Air-skipping predicate: skip points where `z_peel,k >= referenceStockZ - airSkipEpsilon`.
 */
export function isPeelAirPoint(
  peelZ: number,
  referenceStockZ: number,
  airSkipEpsilon = PEEL_AIR_SKIP_EPSILON,
): boolean {
  if (!Number.isFinite(peelZ) || !Number.isFinite(referenceStockZ)) return true
  return peelZ >= referenceStockZ - airSkipEpsilon
}

/**
 * Per-layer active predicate for progressive 3D rest peel layer `k` (`1 <= k < K`):
 * only cut where the raw layer slice `stockZ - k * stepdown` remains strictly above
 * `finalZ + skipEps` (so shallow areas with `stockZ - finalZ <= stepdown`
 * receive 0 peel passes and are cut once by the final pass) and below `stockZ`.
 */
export function isPeelLayerSampleActive(
  stockZ: number,
  finalZ: number,
  layerIndex: number,
  effectiveMaxStepdown: number,
): boolean {
  if (!Number.isFinite(stockZ) || !Number.isFinite(finalZ) || !(effectiveMaxStepdown > 0)) {
    return false
  }
  const skipEps = Math.min(PEEL_AIR_SKIP_EPSILON, effectiveMaxStepdown * 1e-3)
  const rawPeelZ = stockZ - layerIndex * effectiveMaxStepdown
  if (!Number.isFinite(rawPeelZ)) return false
  if (rawPeelZ <= finalZ + skipEps) return false
  return !isPeelAirPoint(rawPeelZ, stockZ, skipEps)
}

/**
 * Lateral stagger offset for peel layer `k`.
 * Odd layers (`k = 1, 3, ...`) shift by `0.5 * effectiveMaxStepdown` wrapped into `(0, peelSpacing)`
 * (falling back to `0.5 * peelSpacing` if `0.5 * effectiveMaxStepdown` is an exact multiple of `peelSpacing`)
 * so consecutive layers and the `K = 2` peel-vs-final pass do not track identical lines.
 */
export function computePeelStaggerOffset(
  layerIndex: number,
  effectiveMaxStepdown: number,
  peelSpacing: number,
): number {
  if (layerIndex % 2 === 0 || !(peelSpacing > 0) || !(effectiveMaxStepdown > 0)) return 0
  const raw = PEEL_STAGGER_STEPDOWN_FACTOR * effectiveMaxStepdown
  const wrapped = raw % peelSpacing
  if (wrapped > 1e-6 && wrapped < peelSpacing - 1e-6) {
    return wrapped
  }
  return 0.5 * peelSpacing
}

function computeRegionsBBox(regions: readonly (readonly PeelPoint2D[])[]): BBox2D | null {
  let minX = Infinity
  let maxX = -Infinity
  let minY = Infinity
  let maxY = -Infinity
  let hasPoint = false

  for (const loop of regions) {
    if (loop.length < 3) continue
    for (const pt of loop) {
      if (!Number.isFinite(pt.x) || !Number.isFinite(pt.y)) continue
      hasPoint = true
      if (pt.x < minX) minX = pt.x
      if (pt.x > maxX) maxX = pt.x
      if (pt.y < minY) minY = pt.y
      if (pt.y > maxY) maxY = pt.y
    }
  }

  return hasPoint && maxX > minX && maxY > minY ? { minX, maxX, minY, maxY } : null
}

/**
 * Even-odd point-in-polygon test across all closed loops in `regions`.
 */
export function pointInPeelRegions(
  x: number,
  y: number,
  regions: readonly (readonly PeelPoint2D[])[],
): boolean {
  let inside = false
  for (const loop of regions) {
    const n = loop.length
    if (n < 3) continue
    for (let i = 0, j = n - 1; i < n; j = i, i += 1) {
      const xi = loop[i].x
      const yi = loop[i].y
      const xj = loop[j].x
      const yj = loop[j].y
      const intersects = (yi > y) !== (yj > y)
        && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi
      if (intersects) inside = !inside
    }
  }
  return inside
}

/**
 * Measure the localized maximum unroughed residual depth `stockZ(x, y) - finalCutZ(x, y)`
 * inside `regions`.
 */
export function computeLocalizedMaxResidual(
  stockMap: SurfaceStockMapLike,
  finalCutZ: (x: number, y: number) => number,
  regions: readonly (readonly PeelPoint2D[])[],
  sampleStep?: number,
  minCutZAtPoint?: (point: Point) => number,
): number {
  const bbox = computeRegionsBBox(regions)
  if (!bbox) return 0

  const baseStep = sampleStep && sampleStep > 0 && Number.isFinite(sampleStep)
    ? sampleStep
    : Math.max(stockMap.cellSize * 0.5, 1e-4)
  const spanX = bbox.maxX - bbox.minX
  const spanY = bbox.maxY - bbox.minY
  const estCols = Math.max(1, Math.ceil(spanX / baseStep))
  const estRows = Math.max(1, Math.ceil(spanY / baseStep))
  const scale = estCols * estRows > MAX_RESIDUAL_GRID_SAMPLES
    ? Math.sqrt((estCols * estRows) / MAX_RESIDUAL_GRID_SAMPLES)
    : 1
  const step = baseStep * scale
  const cols = Math.max(1, Math.ceil(spanX / step))
  const rows = Math.max(1, Math.ceil(spanY / step))

  let maxResidual = 0
  for (let r = 0; r <= rows; r += 1) {
    const y = Math.min(bbox.maxY, bbox.minY + (r + 0.5) * (spanY / (rows + 1)))
    for (let c = 0; c <= cols; c += 1) {
      const x = Math.min(bbox.maxX, bbox.minX + (c + 0.5) * (spanX / (cols + 1)))
      if (!pointInPeelRegions(x, y, regions)) continue
      const stock = stockMap.sampleStockZ(x, y)
      const rawFinal = finalCutZ(x, y)
      if (!Number.isFinite(stock) || !Number.isFinite(rawFinal)) continue
      const targetFinal = minCutZAtPoint ? Math.max(rawFinal, minCutZAtPoint({ x, y })) : rawFinal
      const residual = stock - targetFinal
      if (residual > maxResidual) maxResidual = residual
    }
  }
  return maxResidual
}

/**
 * Plan progressive `v_carve_medial`-style peel layers whenever
 * `maxResidualDepth > effectiveMaxStepdown`.
 */
export function planSurfaceRest3dPeel(options: {
  readonly stockMap: SurfaceStockMapLike
  readonly finalCutZ: (x: number, y: number) => number
  readonly tool: Pick<NormalizedTool, 'radius' | 'type' | 'taperedBall' | 'cuttingLength'>
  readonly operation?: Partial<Pick<Operation, 'stepdown'>>
  readonly effectiveMaxStepdown?: number
  readonly spacing: number
  readonly regions: readonly (readonly PeelPoint2D[])[]
  readonly maxResidualDepth?: number
  readonly minCutZAtPoint?: (point: Point) => number
}): SurfaceRest3dPeelPlan {
  const effectiveMaxStepdown =
    options.effectiveMaxStepdown !== undefined && Number.isFinite(options.effectiveMaxStepdown)
      ? options.effectiveMaxStepdown
      : resolveEffectiveMaxStepdown(options.operation ?? {}, options.tool)

  const maxResidualDepth =
    options.maxResidualDepth !== undefined && Number.isFinite(options.maxResidualDepth)
      ? Math.max(0, options.maxResidualDepth)
      : computeLocalizedMaxResidual(
          options.stockMap,
          options.finalCutZ,
          options.regions,
          undefined,
          options.minCutZAtPoint,
        )

  const skipEps = Number.isFinite(effectiveMaxStepdown) && effectiveMaxStepdown > 0
    ? Math.min(PEEL_AIR_SKIP_EPSILON, effectiveMaxStepdown * 1e-3)
    : PEEL_AIR_SKIP_EPSILON

  if (
    options.regions.length === 0
    || !(effectiveMaxStepdown > 1e-6)
    || !Number.isFinite(effectiveMaxStepdown)
    || !(maxResidualDepth > effectiveMaxStepdown + skipEps)
  ) {
    return {
      maxResidualDepth,
      effectiveMaxStepdown,
      peelPassCount: 1,
      layers: [],
    }
  }

  const totalPasses = Math.min(MAX_PEEL_LAYERS, Math.max(2, Math.ceil(maxResidualDepth / effectiveMaxStepdown)))
  const peelSpacing = PEEL_SEMI_FINISH_SPACING_MULTIPLIER * Math.max(options.spacing, 1e-4)
  const layers: SurfaceRest3dPeelLayer[] = []
  for (let k = 1; k < totalPasses; k += 1) {
    layers.push({
      layerIndex: k,
      depthBelowStock: k * effectiveMaxStepdown,
      spacing: peelSpacing,
      staggerOffset: computePeelStaggerOffset(k, effectiveMaxStepdown, peelSpacing),
    })
  }

  return {
    maxResidualDepth,
    effectiveMaxStepdown,
    peelPassCount: totalPasses,
    layers,
  }
}

function scanlineIntervalsForPeelContours(
  rotatedContours: readonly (readonly PeelPoint2D[])[],
  rotY: number,
): Array<[number, number]> {
  const intersections: number[] = []
  for (const contour of rotatedContours) {
    const n = contour.length
    if (n < 3) continue
    for (let i = 0; i < n; i += 1) {
      const a = contour[i]
      const b = contour[(i + 1) % n]
      if (Math.abs(a.y - b.y) <= 1e-9) continue
      const intersects = (a.y <= rotY && b.y > rotY) || (b.y <= rotY && a.y > rotY)
      if (!intersects) continue
      const t = (rotY - a.y) / (b.y - a.y)
      intersections.push(a.x + (b.x - a.x) * t)
    }
  }

  intersections.sort((a, b) => a - b)
  const intervals: Array<[number, number]> = []
  for (let i = 0; i + 1 < intersections.length; i += 2) {
    const start = intersections[i]
    const end = intersections[i + 1]
    if (end - start > 1e-9) {
      intervals.push([start, end])
    }
  }
  return intervals
}

function refineConvexRunSegments(
  run: readonly SampledCutPoint[],
  targetZAt: (x: number, y: number, atLeast: number) => number,
  convexRefineEpsilon: number,
): SampledCutPoint[] {
  if (run.length < 2) return [...run]
  const out: SampledCutPoint[] = [run[0]]

  const emitSpan = (a: SampledCutPoint, b: SampledCutPoint, depth: number): void => {
    const dxy = Math.hypot(b.x - a.x, b.y - a.y)
    const dz = Math.abs(b.z - a.z)
    const isSteepCliff = dxy > 1e-9 && dz > 2 * dxy

    let bestT = 0.5
    let bestViolation = 0
    let bestSurfaceZ = 0
    let maxAbsDeviation = 0
    for (const t of [0.125, 0.25, 0.5, 0.75, 0.875]) {
      const px = a.x + (b.x - a.x) * t
      const py = a.y + (b.y - a.y) * t
      const chordZ = a.z + (b.z - a.z) * t
      const surfaceZ = targetZAt(px, py, chordZ)
      if (Number.isFinite(surfaceZ)) {
        const deviation = Math.abs(surfaceZ - chordZ)
        if (deviation > maxAbsDeviation) maxAbsDeviation = deviation
        const violation = surfaceZ - chordZ
        if (violation > convexRefineEpsilon && violation > bestViolation) {
          bestViolation = violation
          bestT = t
          bestSurfaceZ = surfaceZ
        }
      }
    }

    if (bestViolation > convexRefineEpsilon || (isSteepCliff && maxAbsDeviation > convexRefineEpsilon)) {
      if (depth < MAX_CONVEX_REFINE_DEPTH) {
        const splitT = bestViolation > convexRefineEpsilon ? bestT : 0.5
        const splitPx = a.x + (b.x - a.x) * splitT
        const splitPy = a.y + (b.y - a.y) * splitT
        const splitChordZ = a.z + (b.z - a.z) * splitT
        const splitZ = bestViolation > convexRefineEpsilon
          ? bestSurfaceZ
          : targetZAt(splitPx, splitPy, splitChordZ)
        if (Number.isFinite(splitZ)) {
          const mid: SampledCutPoint = {
            x: splitPx,
            y: splitPy,
            z: splitZ,
            rotX: a.rotX + (b.rotX - a.rotX) * splitT,
          }
          emitSpan(a, mid, depth + 1)
          emitSpan(mid, b, depth + 1)
          return
        }
      }
      // At a vertical discontinuity where bisection hits depth limit, emit a
      // non-gouging L-step (stay at the higher Z across XY, plunge/retract vertically).
      const safeHighZ = Math.max(a.z, b.z, bestViolation > 0 ? bestSurfaceZ : -Infinity)
      if (a.z < safeHighZ - convexRefineEpsilon) {
        out.push({ x: a.x, y: a.y, z: safeHighZ, rotX: a.rotX })
      }
      if (b.z < safeHighZ - convexRefineEpsilon) {
        out.push({ x: b.x, y: b.y, z: safeHighZ, rotX: b.rotX })
      }
    }
    out.push(b)
  }

  for (let i = 0; i + 1 < run.length; i += 1) {
    emitSpan(run[i], run[i + 1], 0)
  }
  return out
}

/**
 * Refine linear `cut` move chords against an exact non-gouging surface Z floor
 * (`targetZAt`), lifting any endpoint below the floor and subdividing convex ridge
 * dips where intermediate chord samples fall below `targetZAt - convexRefineEpsilon`.
 * Preserves move metadata (`kind`, `source`, `feedScale`, etc.) across split segments.
 */
export function refineConvexToolpathMoves(
  moves: readonly ToolpathMove[],
  targetZAt: (x: number, y: number, atLeast: number) => number,
  convexRefineEpsilon: number,
  canExceedOnSegment?: (ax: number, ay: number, bx: number, by: number, minZLimit: number) => boolean,
  outStepLevels?: Set<number>,
): ToolpathMove[] {
  if (moves.length === 0) return []
  const out: ToolpathMove[] = []
  let liftedPrevToZ: number | null = null

  for (const move of moves) {
    if (move.kind === 'rapid') {
      if (liftedPrevToZ !== null && move.from.z !== liftedPrevToZ) {
        out.push({
          ...move,
          from: { ...move.from, z: liftedPrevToZ },
          ...(move.to.z < liftedPrevToZ ? { to: { ...move.to, z: liftedPrevToZ } } : {}),
        })
      } else {
        out.push(move)
      }
      liftedPrevToZ = null
      continue
    }
    if (move.kind === 'plunge') {
      if (canExceedOnSegment && !canExceedOnSegment(move.from.x, move.from.y, move.to.x, move.to.y, move.to.z)) {
        out.push(move)
        liftedPrevToZ = null
        continue
      }
      const floorTo = targetZAt(move.to.x, move.to.y, move.to.z)
      if (Number.isFinite(floorTo) && floorTo > move.to.z) {
        if (outStepLevels) outStepLevels.add(floorTo)
        out.push({ ...move, to: { ...move.to, z: floorTo } })
        liftedPrevToZ = floorTo
      } else {
        out.push(move)
        liftedPrevToZ = null
      }
      continue
    }
    const minEndpointZ = Math.min(move.from.z, move.to.z)
    if (canExceedOnSegment && !canExceedOnSegment(move.from.x, move.from.y, move.to.x, move.to.y, minEndpointZ)) {
      out.push(move)
      liftedPrevToZ = null
      continue
    }
    const floorFrom = targetZAt(move.from.x, move.from.y, move.from.z)
    const floorTo = targetZAt(move.to.x, move.to.y, move.to.z)
    const zFrom = Number.isFinite(floorFrom) && floorFrom > move.from.z ? floorFrom : move.from.z
    const zTo = Number.isFinite(floorTo) && floorTo > move.to.z ? floorTo : move.to.z
    if (outStepLevels) {
      if (zFrom > move.from.z) outStepLevels.add(zFrom)
      if (zTo > move.to.z) outStepLevels.add(zTo)
    }

    if (move.kind !== 'cut') {
      if (zFrom === move.from.z && zTo === move.to.z) {
        out.push(move)
        liftedPrevToZ = null
      } else {
        out.push({
          ...move,
          from: { ...move.from, z: zFrom },
          to: { ...move.to, z: zTo },
        })
        liftedPrevToZ = zTo > move.to.z ? zTo : null
      }
      continue
    }

    const refined = refineConvexRunSegments(
      [
        { x: move.from.x, y: move.from.y, z: zFrom, rotX: 0 },
        { x: move.to.x, y: move.to.y, z: zTo, rotX: 0 },
      ],
      targetZAt,
      convexRefineEpsilon,
    )
    if (refined.length <= 2) {
      if (zFrom === move.from.z && zTo === move.to.z) {
        out.push(move)
        liftedPrevToZ = null
      } else {
        out.push({
          ...move,
          from: { ...move.from, z: zFrom },
          to: { ...move.to, z: zTo },
        })
        liftedPrevToZ = zTo > move.to.z ? zTo : null
      }
      continue
    }
    for (let i = 0; i < refined.length - 1; i += 1) {
      const a = refined[i]
      const b = refined[i + 1]
      if (outStepLevels) outStepLevels.add(b.z)
      out.push({
        ...move,
        from: { ...move.from, x: a.x, y: a.y, z: a.z },
        to: { ...move.to, x: b.x, y: b.y, z: b.z },
      })
    }
    const tailZ = refined[refined.length - 1].z
    liftedPrevToZ = tailZ > move.to.z ? tailZ : null
  }
  return out
}

interface PeelResidualGrid {
  readonly cStart: number
  readonly cEnd: number
  readonly rStart: number
  readonly rEnd: number
  readonly gridW: number
  readonly gridH: number
  readonly cellUpperResidual: Float32Array
}

function markPeelRegionMask(
  mask: Uint8Array,
  cStart: number,
  rStart: number,
  gridW: number,
  gridH: number,
  minX: number,
  minY: number,
  cellSize: number,
  regions: readonly (readonly PeelPoint2D[])[],
): void {
  for (let dr = 0; dr < gridH; dr += 1) {
    const y = minY + (rStart + dr + 0.5) * cellSize
    const intervals = scanlineIntervalsForPeelContours(regions, y)
    if (intervals.length === 0) continue
    const rowOff = dr * gridW
    for (const [x1, x2] of intervals) {
      const first = Math.max(0, Math.floor((x1 - minX) / cellSize) - cStart - 1)
      const last = Math.min(gridW - 1, Math.floor((x2 - minX) / cellSize) - cStart + 1)
      for (let dc = first; dc <= last; dc += 1) {
        mask[rowOff + dc] = 1
      }
      if (dr > 0) {
        const prevRow = (dr - 1) * gridW
        for (let dc = first; dc <= last; dc += 1) mask[prevRow + dc] = 1
      }
      if (dr + 1 < gridH) {
        const nextRow = (dr + 1) * gridW
        for (let dc = first; dc <= last; dc += 1) mask[nextRow + dc] = 1
      }
    }
  }
}

function buildPeelResidualGrid(
  stockMap: SurfaceStockMapLike,
  finalCutZ: (x: number, y: number) => number,
  bbox: BBox2D,
  regions: readonly (readonly PeelPoint2D[])[],
): PeelResidualGrid | null {
  if (!(stockMap.cellSize > 0) || stockMap.width <= 0 || stockMap.height <= 0) return null
  const cStart = Math.max(0, Math.floor((bbox.minX - stockMap.minX) / stockMap.cellSize) - 1)
  const cEnd = Math.min(stockMap.width - 1, Math.floor((bbox.maxX - stockMap.minX) / stockMap.cellSize) + 1)
  const rStart = Math.max(0, Math.floor((bbox.minY - stockMap.minY) / stockMap.cellSize) - 1)
  const rEnd = Math.min(stockMap.height - 1, Math.floor((bbox.maxY - stockMap.minY) / stockMap.cellSize) + 1)
  if (cStart > cEnd || rStart > rEnd) return null
  const gridW = cEnd - cStart + 1
  const gridH = rEnd - rStart + 1
  if (gridW * gridH > MAX_ACTIVE_CELL_GRID) return null

  const regionMask = new Uint8Array(gridW * gridH)
  markPeelRegionMask(regionMask, cStart, rStart, gridW, gridH, stockMap.minX, stockMap.minY, stockMap.cellSize, regions)

  const cellFinal = new Float32Array(gridW * gridH)
  cellFinal.fill(Number.NaN)
  for (let dr = 0; dr < gridH; dr += 1) {
    const r = rStart + dr
    const y = stockMap.minY + (r + 0.5) * stockMap.cellSize
    const rowOff = dr * gridW
    for (let dc = 0; dc < gridW; dc += 1) {
      if (regionMask[rowOff + dc] === 0) continue
      const c = cStart + dc
      const x = stockMap.minX + (c + 0.5) * stockMap.cellSize
      const fz = finalCutZ(x, y)
      cellFinal[rowOff + dc] = Number.isFinite(fz) ? fz : Number.NaN
    }
  }

  const cellUpperResidual = new Float32Array(gridW * gridH)
  cellUpperResidual.fill(Number.NEGATIVE_INFINITY)
  for (let dr = 0; dr < gridH; dr += 1) {
    const r0 = Math.max(0, dr - 1)
    const r1 = Math.min(gridH - 1, dr + 1)
    for (let dc = 0; dc < gridW; dc += 1) {
      const c0 = Math.max(0, dc - 1)
      const c1 = Math.min(gridW - 1, dc + 1)
      let maxStock = Number.NEGATIVE_INFINITY
      let minFinal = Number.POSITIVE_INFINITY
      for (let nr = r0; nr <= r1; nr += 1) {
        const stockRow = (rStart + nr) * stockMap.width
        const finalRow = nr * gridW
        for (let nc = c0; nc <= c1; nc += 1) {
          const s = stockMap.stockZ[stockRow + cStart + nc]
          if (Number.isFinite(s) && s > maxStock) maxStock = s
          const f = cellFinal[finalRow + nc]
          if (Number.isFinite(f) && f < minFinal) minFinal = f
        }
      }
      if (Number.isFinite(maxStock) && Number.isFinite(minFinal)) {
        cellUpperResidual[dr * gridW + dc] = maxStock - minFinal
      }
    }
  }

  return { cStart, cEnd, rStart, rEnd, gridW, gridH, cellUpperResidual }
}

interface LayerActiveWindow {
  readonly empty: boolean
  readonly rotMinX: number
  readonly rotMaxX: number
  readonly rotMinY: number
  readonly rotMaxY: number
  readonly minResidual: number
}

function computeLayerActiveWindow(
  grid: PeelResidualGrid,
  stockMap: SurfaceStockMapLike,
  minResidual: number,
  cosNeg: number,
  sinNeg: number,
): LayerActiveWindow {
  let rotMinX = Infinity
  let rotMaxX = -Infinity
  let rotMinY = Infinity
  let rotMaxY = -Infinity
  let any = false
  const cs = stockMap.cellSize

  for (let dr = 0; dr < grid.gridH; dr += 1) {
    const r = grid.rStart + dr
    const y0 = stockMap.minY + r * cs
    const y1 = y0 + cs
    const rowOff = dr * grid.gridW
    for (let dc = 0; dc < grid.gridW; dc += 1) {
      if (!(grid.cellUpperResidual[rowOff + dc] > minResidual)) continue
      any = true
      const c = grid.cStart + dc
      const x0 = stockMap.minX + c * cs
      const x1 = x0 + cs
      for (const [px, py] of [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] as const) {
        const rx = px * cosNeg - py * sinNeg
        const ry = px * sinNeg + py * cosNeg
        if (rx < rotMinX) rotMinX = rx
        if (rx > rotMaxX) rotMaxX = rx
        if (ry < rotMinY) rotMinY = ry
        if (ry > rotMaxY) rotMaxY = ry
      }
    }
  }

  return { empty: !any, rotMinX, rotMaxX, rotMinY, rotMaxY, minResidual }
}

function generateSinglePassMoves(options: {
  readonly stockMap: SurfaceStockMapLike
  readonly finalCutZ: (x: number, y: number) => number
  readonly effectiveMaxStepdown: number
  readonly convexRefineEpsilon: number
  readonly regions: readonly (readonly PeelPoint2D[])[]
  readonly rotatedContours: readonly (readonly PeelPoint2D[])[]
  readonly rotMinY: number
  readonly rotMaxY: number
  readonly cosPos: number
  readonly sinPos: number
  readonly spacing: number
  readonly staggerOffset: number
  readonly sampleStep: number
  readonly layerIndex: number
  readonly isFinalPass: boolean
  readonly safeZ: number
  readonly minCutZAtPoint?: (point: Point) => number
  readonly sourceTag?: string
  readonly outStepLevels: Set<number>
  readonly residualGrid?: PeelResidualGrid | null
  readonly activeWindow?: LayerActiveWindow | null
}): ToolpathMove[] {
  const {
    stockMap,
    finalCutZ,
    effectiveMaxStepdown,
    convexRefineEpsilon,
    regions,
    rotatedContours,
    rotMinY,
    rotMaxY,
    cosPos,
    sinPos,
    spacing,
    staggerOffset,
    sampleStep,
    layerIndex,
    isFinalPass,
    safeZ,
    minCutZAtPoint,
    sourceTag,
    outStepLevels,
    residualGrid,
    activeWindow,
  } = options

  if (activeWindow?.empty) return []

  const moves: ToolpathMove[] = []
  let pos: ToolpathPoint | null = null
  const skipEps = Math.min(PEEL_AIR_SKIP_EPSILON, effectiveMaxStepdown * 1e-3)

  const isPointPossiblyActive = (x: number, y: number): boolean => {
    if (!residualGrid || !activeWindow) return true
    const c = Math.floor((x - stockMap.minX) / stockMap.cellSize)
    const r = Math.floor((y - stockMap.minY) / stockMap.cellSize)
    if (c < residualGrid.cStart || c > residualGrid.cEnd || r < residualGrid.rStart || r > residualGrid.rEnd) {
      return true
    }
    const idx = (r - residualGrid.rStart) * residualGrid.gridW + (c - residualGrid.cStart)
    return residualGrid.cellUpperResidual[idx] > activeWindow.minResidual
  }

  const targetZAt = (x: number, y: number): number => {
    const stock = stockMap.sampleStockZ(x, y)
    const rawFinal = finalCutZ(x, y)
    if (!Number.isFinite(stock) || !Number.isFinite(rawFinal)) return Number.NaN
    const targetFinal = minCutZAtPoint ? Math.max(rawFinal, minCutZAtPoint({ x, y })) : rawFinal
    if (isFinalPass) return targetFinal
    return peelLayerTargetZ(stock, targetFinal, layerIndex, effectiveMaxStepdown)
  }

  const prevZAt = (x: number, y: number): number => {
    const stock = stockMap.sampleStockZ(x, y)
    if (!Number.isFinite(stock)) return Number.NaN
    if (layerIndex <= 1) return stock
    const rawFinal = finalCutZ(x, y)
    if (!Number.isFinite(rawFinal)) return Number.NaN
    const targetFinal = minCutZAtPoint ? Math.max(rawFinal, minCutZAtPoint({ x, y })) : rawFinal
    return peelLayerTargetZ(stock, targetFinal, layerIndex - 1, effectiveMaxStepdown)
  }

  const linkMaxDistance = spacing * 6
  const canLinkDirectly = (from: ToolpathPoint, to: ToolpathPoint): boolean => {
    const dist = Math.hypot(to.x - from.x, to.y - from.y)
    if (dist > linkMaxDistance) return false
    const steps = Math.max(2, Math.ceil(dist / sampleStep))
    for (let i = 0; i <= steps; i += 1) {
      const t = i / steps
      const x = from.x + (to.x - from.x) * t
      const y = from.y + (to.y - from.y) * t
      const z = from.z + (to.z - from.z) * t
      if (!pointInPeelRegions(x, y, regions)) return false
      const layerZ = targetZAt(x, y)
      const prevZ = prevZAt(x, y)
      if (!Number.isFinite(layerZ) || !Number.isFinite(prevZ)) return false
      if (z < layerZ - STEPDOWN_EPSILON) return false
      if (prevZ - z > effectiveMaxStepdown + STEPDOWN_EPSILON) return false
    }
    return true
  }

  const buildLiftedPeelLink = (from: ToolpathPoint, to: ToolpathPoint): SampledCutPoint[] | null => {
    const dist = Math.hypot(to.x - from.x, to.y - from.y)
    if (dist <= sampleStep || dist > linkMaxDistance) return null
    const steps = Math.max(2, Math.ceil(dist / sampleStep))
    const raw: SampledCutPoint[] = [{ x: from.x, y: from.y, z: from.z, rotX: 0 }]
    for (let i = 1; i < steps; i += 1) {
      const t = i / steps
      const x = from.x + (to.x - from.x) * t
      const y = from.y + (to.y - from.y) * t
      const chordZ = from.z + (to.z - from.z) * t
      if (!pointInPeelRegions(x, y, regions)) return null
      const layerZ = targetZAt(x, y)
      const prevZ = prevZAt(x, y)
      if (!Number.isFinite(layerZ) || !Number.isFinite(prevZ)) return null
      const z = Math.max(chordZ, layerZ)
      if (z >= safeZ) return null
      if (prevZ - z > effectiveMaxStepdown + STEPDOWN_EPSILON) return null
      raw.push({ x, y, z, rotX: 0 })
    }
    raw.push({ x: to.x, y: to.y, z: to.z, rotX: 0 })
    const refinedLink = refineConvexRunSegments(raw, targetZAt, convexRefineEpsilon)
    for (let i = 1; i < refinedLink.length - 1; i += 1) {
      const pt = refinedLink[i]
      if (pt.z >= safeZ || !pointInPeelRegions(pt.x, pt.y, regions)) return null
    }
    return refinedLink
  }

  const phase = (spacing * 0.5 + staggerOffset) % spacing
  const baseStartRotY = rotMinY + phase
  const firstLineIndex = activeWindow
    ? Math.max(0, Math.floor((activeWindow.rotMinY - spacing - baseStartRotY) / spacing))
    : 0
  const startRotY = baseStartRotY + firstLineIndex * spacing
  const endRotY = activeWindow ? Math.min(rotMaxY, activeWindow.rotMaxY + spacing) : rotMaxY

  const collectedRuns: SampledCutPoint[][] = []
  for (let rotY = startRotY; rotY < endRotY; rotY += spacing) {
    const intervals = scanlineIntervalsForPeelContours(rotatedContours, rotY)
    if (intervals.length === 0) continue

    for (const [rawX1, rawX2] of intervals) {
      const x1 = activeWindow ? Math.max(rawX1, activeWindow.rotMinX - sampleStep) : rawX1
      const x2 = activeWindow ? Math.min(rawX2, activeWindow.rotMaxX + sampleStep) : rawX2
      if (!(x2 - x1 > 1e-9)) continue
      const count = Math.min(MAX_SAMPLES_PER_INTERVAL, Math.max(2, Math.ceil((x2 - x1) / sampleStep)))
      let currentRun: SampledCutPoint[] = []

      for (let i = 0; i <= count; i += 1) {
        const rotX = x1 + ((x2 - x1) * i) / count
        const x = rotX * cosPos - rotY * sinPos
        const y = rotX * sinPos + rotY * cosPos
        if (!isPointPossiblyActive(x, y)) {
          if (currentRun.length >= 2) collectedRuns.push(currentRun)
          currentRun = []
          continue
        }
        const stock = stockMap.sampleStockZ(x, y)
        const rawFinal = finalCutZ(x, y)
        if (!Number.isFinite(stock) || !Number.isFinite(rawFinal)) {
          if (currentRun.length >= 2) collectedRuns.push(currentRun)
          currentRun = []
          continue
        }
        const targetFinal = minCutZAtPoint ? Math.max(rawFinal, minCutZAtPoint({ x, y })) : rawFinal
        if (isFinalPass) {
          currentRun.push({ x, y, z: targetFinal, rotX })
          continue
        }

        if (!isPeelLayerSampleActive(stock, targetFinal, layerIndex, effectiveMaxStepdown)) {
          if (currentRun.length >= 2) collectedRuns.push(currentRun)
          currentRun = []
          continue
        }
        const zPeel = peelLayerTargetZ(stock, targetFinal, layerIndex, effectiveMaxStepdown)
        const refStock = layerIndex <= 1
          ? stock
          : peelLayerTargetZ(stock, targetFinal, layerIndex - 1, effectiveMaxStepdown)
        if (isPeelAirPoint(zPeel, refStock, skipEps)) {
          if (currentRun.length >= 2) collectedRuns.push(currentRun)
          currentRun = []
          continue
        }
        currentRun.push({ x, y, z: zPeel, rotX })
      }
      if (currentRun.length >= 2) collectedRuns.push(currentRun)
    }
  }

  if (collectedRuns.length > 0) {
    const gridCell = Math.max(linkMaxDistance, spacing * 4, 1e-4)
    const endpointGrid = new Map<string, Array<{ idx: number; reverse: boolean }>>()
    const addEndpoint = (x: number, y: number, idx: number, reverse: boolean): void => {
      const key = `${Math.floor(x / gridCell)}:${Math.floor(y / gridCell)}`
      let bucket = endpointGrid.get(key)
      if (!bucket) {
        bucket = []
        endpointGrid.set(key, bucket)
      }
      bucket.push({ idx, reverse })
    }
    for (let i = 0; i < collectedRuns.length; i += 1) {
      const run = collectedRuns[i]
      addEndpoint(run[0].x, run[0].y, i, false)
      addEndpoint(run[run.length - 1].x, run[run.length - 1].y, i, true)
    }

    const used = new Uint8Array(collectedRuns.length)
    let remainingCount = collectedRuns.length
    const maxLinkDistSq = linkMaxDistance * linkMaxDistance

    while (remainingCount > 0) {
      let chosenIdx = -1
      let chosenReverse = false
      let preLifted: SampledCutPoint[] | null = null
      let preDirect = false

      if (pos && pos.z < safeZ) {
        const gx = Math.floor(pos.x / gridCell)
        const gy = Math.floor(pos.y / gridCell)
        const candidates: Array<{ idx: number; reverse: boolean; distSq: number }> = []
        for (let dy = -1; dy <= 1; dy += 1) {
          for (let dx = -1; dx <= 1; dx += 1) {
            const bucket = endpointGrid.get(`${gx + dx}:${gy + dy}`)
            if (!bucket) continue
            for (const ep of bucket) {
              if (used[ep.idx]) continue
              const run = collectedRuns[ep.idx]
              const pt = ep.reverse ? run[run.length - 1] : run[0]
              const d2 = (pt.x - pos.x) ** 2 + (pt.y - pos.y) ** 2
              if (d2 <= maxLinkDistSq) {
                candidates.push({ idx: ep.idx, reverse: ep.reverse, distSq: d2 })
              }
            }
          }
        }
        candidates.sort((a, b) => a.distSq - b.distSq)
        for (const cand of candidates) {
          const run = collectedRuns[cand.idx]
          const entryPt = cand.reverse ? run[run.length - 1] : run[0]
          const entryToolPt: ToolpathPoint = { x: entryPt.x, y: entryPt.y, z: entryPt.z }
          if (canLinkDirectly(pos, entryToolPt)) {
            chosenIdx = cand.idx
            chosenReverse = cand.reverse
            preDirect = true
            break
          }
          const lifted = buildLiftedPeelLink(pos, entryToolPt)
          if (lifted && lifted.length >= 2) {
            chosenIdx = cand.idx
            chosenReverse = cand.reverse
            preLifted = lifted
            break
          }
        }
      }

      if (chosenIdx < 0) {
        let bestDist = Infinity
        for (let i = 0; i < collectedRuns.length; i += 1) {
          if (used[i]) continue
          const run = collectedRuns[i]
          const startP = run[0]
          const endP = run[run.length - 1]
          const dStart = pos ? (startP.x - pos.x) ** 2 + (startP.y - pos.y) ** 2 : 0
          const dEnd = pos ? (endP.x - pos.x) ** 2 + (endP.y - pos.y) ** 2 : 0
          const nearest = Math.min(dStart, dEnd)
          if (nearest < bestDist) {
            bestDist = nearest
            chosenIdx = i
            chosenReverse = dEnd < dStart
          }
        }
      }

      used[chosenIdx] = 1
      remainingCount -= 1
      const chosen = chosenReverse ? [...collectedRuns[chosenIdx]].reverse() : collectedRuns[chosenIdx]
      const refined = refineConvexRunSegments(chosen, targetZAt, convexRefineEpsilon)
      if (refined.length < 2) continue

      for (const pt of refined) {
        outStepLevels.add(pt.z)
      }

      const entry: ToolpathPoint = { x: refined[0].x, y: refined[0].y, z: refined[0].z }
      if (preLifted && pos && pos.z < safeZ) {
        for (let li = 0; li < preLifted.length - 1; li += 1) {
          outStepLevels.add(preLifted[li + 1].z)
          moves.push({
            kind: 'cut',
            from: { x: preLifted[li].x, y: preLifted[li].y, z: preLifted[li].z },
            to: { x: preLifted[li + 1].x, y: preLifted[li + 1].y, z: preLifted[li + 1].z },
            ...(sourceTag ? { source: sourceTag } : {}),
          })
        }
        pos = entry
      } else if (preDirect && pos && pos.z < safeZ) {
        pos = transitionToCutEntry(moves, pos, entry, safeZ, linkMaxDistance, canLinkDirectly)
      } else {
        if (pos && pos.z < safeZ && !canLinkDirectly(pos, entry)) {
          const lifted = buildLiftedPeelLink(pos, entry)
          if (lifted && lifted.length >= 2) {
            for (let li = 0; li < lifted.length - 1; li += 1) {
              outStepLevels.add(lifted[li + 1].z)
              moves.push({
                kind: 'cut',
                from: { x: lifted[li].x, y: lifted[li].y, z: lifted[li].z },
                to: { x: lifted[li + 1].x, y: lifted[li + 1].y, z: lifted[li + 1].z },
                ...(sourceTag ? { source: sourceTag } : {}),
              })
            }
            pos = entry
          } else {
            pos = retractToSafe(moves, pos, safeZ)
          }
        }
        pos = transitionToCutEntry(moves, pos, entry, safeZ, linkMaxDistance, canLinkDirectly)
      }

      const cutMoves: ToolpathMove[] = new Array<ToolpathMove>(refined.length - 1)
      for (let i = 0; i < refined.length - 1; i += 1) {
        cutMoves[i] = {
          kind: 'cut',
          from: { x: refined[i].x, y: refined[i].y, z: refined[i].z },
          to: { x: refined[i + 1].x, y: refined[i + 1].y, z: refined[i + 1].z },
          ...(sourceTag ? { source: sourceTag } : {}),
        }
      }
      appendAll(moves, cutMoves)
      const tail = refined[refined.length - 1]
      pos = { x: tail.x, y: tail.y, z: tail.z }
    }
  }

  if (pos && pos.z < safeZ) {
    retractToSafe(moves, pos, safeZ)
  }
  if (sourceTag) {
    for (let i = 0; i < moves.length; i += 1) {
      if (!moves[i].source) {
        moves[i] = { ...moves[i], source: sourceTag }
      }
    }
  }
  return moves
}

/**
 * Generate progressive `v_carve_medial`-style peel moves (and optionally the final
 * full-detail pass) over `(stockMap, finalCutZ, tool, effectiveMaxStepdown, spacing, regions)`.
 *
 * When integrating with `[S2a]` (`finishSurface.ts`), pass `includeFinalPass: false`
 * to emit only the `K - 1` peel layers prior to running the full-detail finishing strategy.
 */
export function generateSurfaceRest3dPeelMoves(
  options: SurfaceRest3dPeelOptions,
): SurfaceRest3dPeelResult {
  const stepLevels = new Set<number>()
  const plan = planSurfaceRest3dPeel({
    stockMap: options.stockMap,
    finalCutZ: options.finalCutZ,
    tool: options.tool,
    operation: options.operation,
    effectiveMaxStepdown: options.effectiveMaxStepdown,
    spacing: options.spacing,
    regions: options.regions,
    maxResidualDepth: options.maxResidualDepth,
    minCutZAtPoint: options.minCutZAtPoint,
  })

  const bbox = computeRegionsBBox(options.regions)
  const includeFinalPass = options.includeFinalPass ?? true
  if (!bbox || !(options.spacing > 0) || !Number.isFinite(options.spacing)) {
    return { plan, layers: [], moves: [], stepLevels }
  }

  const angleRad = ((options.angleDeg ?? 0) * Math.PI) / 180
  const cosNeg = Math.cos(-angleRad)
  const sinNeg = Math.sin(-angleRad)
  const cosPos = Math.cos(angleRad)
  const sinPos = Math.sin(angleRad)

  const rotatedContours = options.regions.map((loop) =>
    loop.map((pt) => ({
      x: pt.x * cosNeg - pt.y * sinNeg,
      y: pt.x * sinNeg + pt.y * cosNeg,
    })),
  )

  let rotMinY = Infinity
  let rotMaxY = -Infinity
  for (const loop of rotatedContours) {
    for (const pt of loop) {
      if (pt.y < rotMinY) rotMinY = pt.y
      if (pt.y > rotMaxY) rotMaxY = pt.y
    }
  }

  if (!Number.isFinite(rotMinY) || !Number.isFinite(rotMaxY) || rotMaxY <= rotMinY) {
    return { plan, layers: [], moves: [], stepLevels }
  }

  const tipRadius = effectiveToolTipRadius(options.tool)
  const defaultSample = Math.max(
    1e-4,
    Math.min(
      options.stockMap.cellSize * 0.5,
      options.spacing * 0.5,
      Math.max(1e-4, tipRadius * 0.5),
    ),
  )
  const sampleStep =
    options.sampleSpacing && options.sampleSpacing > 0 && Number.isFinite(options.sampleSpacing)
      ? Math.max(1e-4, options.sampleSpacing)
      : defaultSample

  const convexRefineEpsilon = computeConvexRefineEpsilon(
    options.stockMap.cellSize,
    plan.effectiveMaxStepdown,
    options.units ?? 'mm',
  )
  const residualGrid = plan.layers.length > 0
    ? buildPeelResidualGrid(options.stockMap, options.finalCutZ, bbox, options.regions)
    : null

  const layerResults: SurfaceRest3dPeelLayerMoves[] = []
  const allMoves: ToolpathMove[] = []

  const skipEps = Math.min(PEEL_AIR_SKIP_EPSILON, plan.effectiveMaxStepdown * 1e-3)
  for (const layer of plan.layers) {
    const sourceTag = options.operation?.debugToolpath
      ? `rest3dPeel:layer_${layer.layerIndex}`
      : undefined
    const minResidualForLayer = layer.layerIndex * plan.effectiveMaxStepdown + skipEps
    const activeWindow = residualGrid
      ? computeLayerActiveWindow(residualGrid, options.stockMap, minResidualForLayer, cosNeg, sinNeg)
      : null
    const layerMoves = generateSinglePassMoves({
      stockMap: options.stockMap,
      finalCutZ: options.finalCutZ,
      effectiveMaxStepdown: plan.effectiveMaxStepdown,
      convexRefineEpsilon,
      regions: options.regions,
      rotatedContours,
      rotMinY,
      rotMaxY,
      cosPos,
      sinPos,
      spacing: layer.spacing,
      staggerOffset: layer.staggerOffset,
      sampleStep,
      layerIndex: layer.layerIndex,
      isFinalPass: false,
      safeZ: options.safeZ,
      minCutZAtPoint: options.minCutZAtPoint,
      sourceTag,
      outStepLevels: stepLevels,
      residualGrid,
      activeWindow,
    })
    layerResults.push({
      layerIndex: layer.layerIndex,
      isFinalPass: false,
      spacing: layer.spacing,
      staggerOffset: layer.staggerOffset,
      moves: layerMoves,
    })
    appendAll(allMoves, layerMoves)
  }

  if (includeFinalPass) {
    const finalLayerIndex = plan.peelPassCount
    const sourceTag = options.operation?.debugToolpath ? 'rest3dPeel:final' : undefined
    const finalMoves = generateSinglePassMoves({
      stockMap: options.stockMap,
      finalCutZ: options.finalCutZ,
      effectiveMaxStepdown: plan.effectiveMaxStepdown,
      convexRefineEpsilon,
      regions: options.regions,
      rotatedContours,
      rotMinY,
      rotMaxY,
      cosPos,
      sinPos,
      spacing: options.spacing,
      staggerOffset: 0,
      sampleStep,
      layerIndex: finalLayerIndex,
      isFinalPass: true,
      safeZ: options.safeZ,
      minCutZAtPoint: options.minCutZAtPoint,
      sourceTag,
      outStepLevels: stepLevels,
    })
    layerResults.push({
      layerIndex: finalLayerIndex,
      isFinalPass: true,
      spacing: options.spacing,
      staggerOffset: 0,
      moves: finalMoves,
    })
    appendAll(allMoves, finalMoves)
  }

  return {
    plan,
    layers: layerResults,
    moves: allMoves,
    stepLevels,
  }
}
