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
 * 3D surface finish cut-direction planning, zero-retract bottom-to-top contour
 * ordering, and opt-in macro-crest uphill partitioning (`[S6]`).
 *
 * Authoritative PureCutCNC Y-down convention (Contract 01 §3):
 *   Project space has +X right, +Y down, +Z up; post-processing maps Y_m = -Y_p
 *   into right-handed Cartesian machine space. For a CW spindle, unit feed
 *   tangent v_p = (vx, vy) and uncut-stock advance u_p = (ux, uy):
 *     cross = vx * uy - vy * ux
 *     cross < 0  =>  Climb        (machine Y-up: v_m x u_m > 0)
 *     cross > 0  =>  Conventional (machine Y-up: v_m x u_m < 0)
 */

import { toolDeadTipAngleDeg } from '../../taperedBallGeometry'
import type { Point, Tool } from '../../types/project'
import { appendAll } from './appendAll'
import { buildLiftedLink, liftedLinkMoves } from './liftedLink'
import type { RetainedMaterialCheck } from './retainedMaterial'
import type { ToolpathMove, ToolpathPoint } from './types'

export type SurfaceCutDirection = 'climb' | 'conventional' | 'either'
export type ResolvedCutDirection = 'climb' | 'conventional'

export interface XYVector {
  readonly x: number
  readonly y: number
}

export interface SurfaceContourInput<T = unknown> {
  readonly points: readonly ToolpathPoint[]
  readonly closed: boolean
  readonly payload?: T
}

export interface OrderedSurfaceContour<T = unknown> {
  readonly points: ToolpathPoint[]
  readonly closed: boolean
  readonly meanZ: number
  readonly minZ: number
  readonly maxZ: number
  readonly originalIndex: number
  readonly payload?: T
}

export interface PlanBottomToTopContoursOptions {
  readonly tool?: { readonly type?: Tool['type'] | string } | null
  readonly direction?: SurfaceCutDirection
  readonly uncutAdvanceAt?: (point: ToolpathPoint, tangent: XYVector) => XYVector | null
  readonly tieEpsilon?: number
  readonly enabled?: boolean
}

export interface ParallelScanlineRun {
  readonly rotY: number
  readonly points: readonly ToolpathPoint[]
}

export interface ParallelFlankRun {
  readonly rotY: number
  readonly points: ToolpathPoint[]
  readonly travelSign: 1 | -1
  readonly rotXMin: number
  readonly rotXMax: number
  readonly stripId: number
  readonly crestSplitCount: number
}

export interface SplitScanlineOptions {
  readonly angleDeg?: number
  readonly cellSize: number
  readonly tipRadius: number
  readonly tool?: { readonly type?: Tool['type'] | string }
  readonly direction?: SurfaceCutDirection
  readonly uphillSplit: boolean
  readonly overlapRatio?: number
}

export interface ParallelSurfacePlanOptions extends SplitScanlineOptions {
  readonly stepoverDistance: number
  readonly direction: SurfaceCutDirection
}

export interface ParallelEmitLinksOptions {
  readonly surfaceTipZ: (x: number, y: number) => number
  readonly safeZ: number
  readonly linkSampleSpacing: number
  readonly maxLinkDistance?: number
  readonly microClearance?: number
  readonly linkInside?: (from: Point, to: Point) => boolean
  readonly retainedCheck?: RetainedMaterialCheck | null
  readonly initialPosition?: ToolpathPoint | null
}

export interface ParallelEmitMovesResult {
  readonly moves: ToolpathMove[]
  readonly finalPosition: ToolpathPoint | null
  readonly retractedCount: number
  readonly liftedLinkCount: number
  readonly stepLevels: Set<number>
}

const DEFAULT_TIE_EPSILON = 1e-7
const DEFAULT_CREST_OVERLAP_RATIO = 0.25
const DEFAULT_LINK_CLEARANCE = 0.5
const VECTOR_EPSILON = 1e-12

export function isUphillFinishTool(
  tool: { readonly type?: Tool['type'] | string } | null | undefined,
): boolean {
  return tool?.type === 'ball_endmill' || tool?.type === 'tapered_ball_endmill'
}

/**
 * 2D scalar cross product in PureCutCNC Y-down project coordinates:
 * `v_p x u_p = vx * uy - vy * ux`.
 */
export function crossProductYDown(feedTangent: XYVector, uncutStockAdvance: XYVector): number {
  return feedTangent.x * uncutStockAdvance.y - feedTangent.y * uncutStockAdvance.x
}

/**
 * Classify a 2D cut vector against the local uncut-stock advance vector in
 * PureCutCNC Y-down project coordinates (`cross < 0` => Climb, `cross > 0` => Conventional).
 */
export function classifyCutDirectionYDown(
  feedTangent: XYVector,
  uncutStockAdvance: XYVector,
  sinThreshold = 1e-6,
): SurfaceCutDirection {
  const vLen = Math.hypot(feedTangent.x, feedTangent.y)
  const uLen = Math.hypot(uncutStockAdvance.x, uncutStockAdvance.y)
  if (vLen <= VECTOR_EPSILON || uLen <= VECTOR_EPSILON) return 'either'
  const vx = feedTangent.x / vLen
  const vy = feedTangent.y / vLen
  const ux = uncutStockAdvance.x / uLen
  const uy = uncutStockAdvance.y / uLen
  const cross = vx * uy - vy * ux
  if (cross < -sinThreshold) return 'climb'
  if (cross > sinThreshold) return 'conventional'
  return 'either'
}

/**
 * For a scanline cutting along `travelSign * e_rotX`, returns the `rotY`
 * stepover sign (`+1` ascending `rotY`, `-1` descending `rotY`) that yields
 * the requested Climb or Conventional cut under Y-down coordinates.
 */
export function scanlineStepSignForDirection(
  travelSign: 1 | -1,
  direction: ResolvedCutDirection,
): 1 | -1 {
  // In rotated right-handed frame (e_rotX x e_rotY = +1 in Y-down):
  //   cross = travelSign * stepSign
  //   Climb (cross < 0)        => stepSign = -travelSign
  //   Conventional (cross > 0) => stepSign = +travelSign
  if (direction === 'climb') {
    return travelSign === 1 ? -1 : 1
  }
  return travelSign
}

/**
 * Symmetric helper: given `rotY` stepover direction (`+1` ascending `rotY`,
 * `-1` descending `rotY`), returns the `rotX` feed direction (`+1` or `-1`).
 */
export function scanlineTravelSignForDirection(
  stepSign: 1 | -1,
  direction: ResolvedCutDirection,
): 1 | -1 {
  if (direction === 'climb') {
    return stepSign === 1 ? -1 : 1
  }
  return stepSign
}

function pointsClose3D(a: ToolpathPoint, b: ToolpathPoint): boolean {
  return Math.abs(a.x - b.x) <= 1e-9 && Math.abs(a.y - b.y) <= 1e-9 && Math.abs(a.z - b.z) <= 1e-9
}

export function contourMeanZ(points: readonly ToolpathPoint[], closed = true): number {
  if (points.length === 0) return 0
  const end = closed && points.length > 1 && pointsClose3D(points[0], points[points.length - 1])
    ? points.length - 1
    : points.length
  let sum = 0
  let count = 0
  for (let i = 0; i < end; i += 1) {
    const z = points[i].z
    if (Number.isFinite(z)) {
      sum += z
      count += 1
    }
  }
  return count > 0 ? sum / count : 0
}

function contourZStats(
  points: readonly ToolpathPoint[],
  closed: boolean,
): { meanZ: number; minZ: number; maxZ: number } {
  if (points.length === 0) return { meanZ: 0, minZ: 0, maxZ: 0 }
  const end = closed && points.length > 1 && pointsClose3D(points[0], points[points.length - 1])
    ? points.length - 1
    : points.length
  let sum = 0
  let count = 0
  let minZ = Number.POSITIVE_INFINITY
  let maxZ = Number.NEGATIVE_INFINITY
  for (let i = 0; i < end; i += 1) {
    const z = points[i].z
    if (!Number.isFinite(z)) continue
    sum += z
    count += 1
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
  }
  if (count === 0) return { meanZ: 0, minZ: 0, maxZ: 0 }
  return { meanZ: sum / count, minZ, maxZ }
}

/**
 * Orient a polyline or closed contour according to PureCutCNC's Y-down Climb
 * or Conventional rule using the caller-provided local uncut-stock advance
 * vector (e.g. surface uphill gradient `nabla z`).
 */
export function orientContourByUncutAdvanceYDown<T extends Point>(
  points: readonly T[],
  uncutAdvanceAt: (point: T, tangent: XYVector) => XYVector | null,
  direction: SurfaceCutDirection,
  closed = true,
): T[] {
  const copy = points.map((p) => ({ ...p }))
  if (direction === 'either' || copy.length < 2) return copy

  let weightedCross = 0
  const segmentLimit = closed && !pointsCloseXY(copy[0], copy[copy.length - 1])
    ? copy.length
    : copy.length - 1

  for (let i = 0; i < segmentLimit; i += 1) {
    const a = copy[i]
    const b = copy[(i + 1) % copy.length]
    const dx = b.x - a.x
    const dy = b.y - a.y
    const len = Math.hypot(dx, dy)
    if (len <= VECTOR_EPSILON) continue
    const tangent: XYVector = { x: dx / len, y: dy / len }
    const u = uncutAdvanceAt(a, tangent)
    if (!u) continue
    const uLen = Math.hypot(u.x, u.y)
    if (uLen <= VECTOR_EPSILON) continue
    const ux = u.x / uLen
    const uy = u.y / uLen
    weightedCross += len * (tangent.x * uy - tangent.y * ux)
  }

  if (Math.abs(weightedCross) <= VECTOR_EPSILON) return copy

  const needsReverse =
    (direction === 'climb' && weightedCross > 0)
    || (direction === 'conventional' && weightedCross < 0)
  return needsReverse ? copy.reverse() : copy
}

function pointsCloseXY(a: Point, b: Point): boolean {
  return Math.abs(a.x - b.x) <= 1e-9 && Math.abs(a.y - b.y) <= 1e-9
}

/**
 * Rotate a closed contour's vertex seam to the point closest to `anchor`
 * without altering its traversal winding or introducing extra retracts.
 */
export function rotateClosedContourToNearestPoint(
  points: readonly ToolpathPoint[],
  anchor: XYVector,
): ToolpathPoint[] {
  if (points.length < 3) return points.map((p) => ({ ...p }))
  const hasClosingDuplicate = pointsClose3D(points[0], points[points.length - 1])
  const uniqueCount = hasClosingDuplicate ? points.length - 1 : points.length
  if (uniqueCount < 2) return points.map((p) => ({ ...p }))

  let bestIndex = 0
  let bestDistSq = Number.POSITIVE_INFINITY
  for (let i = 0; i < uniqueCount; i += 1) {
    const dx = points[i].x - anchor.x
    const dy = points[i].y - anchor.y
    const distSq = dx * dx + dy * dy
    if (distSq < bestDistSq) {
      bestDistSq = distSq
      bestIndex = i
    }
  }

  const rotated: ToolpathPoint[] = []
  for (let i = 0; i < uniqueCount; i += 1) {
    rotated.push({ ...points[(bestIndex + i) % uniqueCount] })
  }
  if (hasClosingDuplicate) {
    rotated.push({ ...rotated[0] })
  }
  return rotated
}

/**
 * Order Waterline and Constant Scallop contours bottom-to-top (ascending mean Z)
 * automatically for ball and tapered-ball endmills with zero added retracts,
 * preserving same-Z tie order and honoring `climb | conventional | either`.
 */
export function planBottomToTopContours<T>(
  contours: readonly SurfaceContourInput<T>[],
  options: PlanBottomToTopContoursOptions = {},
): OrderedSurfaceContour<T>[] {
  const tieEpsilon = options.tieEpsilon ?? DEFAULT_TIE_EPSILON
  const direction = options.direction ?? 'either'
  const shouldReorder = options.enabled ?? (options.tool ? isUphillFinishTool(options.tool) : true)

  const mapped: OrderedSurfaceContour<T>[] = contours.map((contour, originalIndex) => {
    const orientedPoints = options.uncutAdvanceAt && direction !== 'either'
      ? orientContourByUncutAdvanceYDown(
          contour.points,
          options.uncutAdvanceAt,
          direction,
          contour.closed,
        )
      : contour.points.map((p) => ({ ...p }))
    const stats = contourZStats(orientedPoints, contour.closed)
    return {
      points: orientedPoints,
      closed: contour.closed,
      meanZ: stats.meanZ,
      minZ: stats.minZ,
      maxZ: stats.maxZ,
      originalIndex,
      ...(contour.payload !== undefined ? { payload: contour.payload } : {}),
    }
  })

  if (!shouldReorder || mapped.length <= 1) return mapped

  return [...mapped].sort((a, b) => {
    const dz = a.meanZ - b.meanZ
    if (Math.abs(dz) > tieEpsilon) return dz
    return a.originalIndex - b.originalIndex
  })
}

/**
 * Macro-crest prominence threshold for Parallel uphill crest-splitting:
 * `Math.max(2 * cellSize, 0.25 * r_tip)`.
 */
export function macroCrestProminenceThreshold(cellSize: number, tipRadius: number): number {
  return Math.max(2 * Math.max(0, cellSize), 0.25 * Math.max(0, tipRadius))
}

/**
 * Crest overlap distance added past a macro-crest apex (`0.25 * r_tip`).
 */
export function crestOverlapDistance(tipRadius: number): number {
  return DEFAULT_CREST_OVERLAP_RATIO * Math.max(0, tipRadius)
}

/**
 * Check whether a candidate crest meets both the prominence threshold and the
 * `toolDeadTipAngleDeg(tool)` (`12°`) flank steepness gate.
 */
export function isUphillSplitTrigger(
  prominence: number,
  leftSlope: number,
  rightSlope: number,
  cellSize: number,
  tipRadius: number,
  tool?: { readonly type?: string },
): boolean {
  const deadTipSlope = Math.tan((toolDeadTipAngleDeg(tool) * Math.PI) / 180)
  return (
    prominence > macroCrestProminenceThreshold(cellSize, tipRadius)
    && leftSlope >= deadTipSlope
    && rightSlope >= deadTipSlope
  )
}

function projectToRotX(point: Point, cosNeg: number, sinNeg: number): number {
  return point.x * cosNeg - point.y * sinNeg
}

function extractRawExtremaIndices(zs: readonly number[]): number[] {
  const n = zs.length
  if (n <= 2) return n === 0 ? [] : n === 1 ? [0] : [0, 1]

  const extrema: number[] = [0]
  let prevTrend = 0 // +1 rising, -1 falling
  let i = 0
  while (i < n - 1) {
    let j = i + 1
    while (j < n && Math.abs(zs[j] - zs[i]) <= 1e-12) {
      j += 1
    }
    if (j >= n) break
    const trend = zs[j] > zs[i] ? 1 : -1
    if (prevTrend !== 0 && trend !== prevTrend) {
      // Turn occurred on plateau [i .. j-1]; use its midpoint so flat-topped
      // ridges split symmetrically across the plateau.
      const plateauMid = Math.floor((i + (j - 1)) / 2)
      if (plateauMid > extrema[extrema.length - 1] && plateauMid < n - 1) {
        extrema.push(plateauMid)
      }
    }
    prevTrend = trend
    i = j - 1 + 1
  }
  if (extrema[extrema.length - 1] !== n - 1) {
    extrema.push(n - 1)
  }
  return extrema
}

function legFlankSlope(
  zs: readonly number[],
  rotXs: readonly number[],
  idxA: number,
  idxB: number,
): number {
  const lo = Math.min(idxA, idxB)
  const hi = Math.max(idxA, idxB)
  const zLo = zs[lo]
  const zHi = zs[hi]
  const dz = Math.abs(zHi - zLo)
  const ds = Math.abs(rotXs[hi] - rotXs[lo])
  if (ds <= 1e-9 || dz <= 1e-12) return 0

  // Measure both full chord slope and steepest plateau-trimmed flank slope so a
  // wide flat-topped mesa with steep walls still qualifies while gentle domes do not.
  let slope = dz / ds
  const highIdx = zHi >= zLo ? hi : lo
  const lowIdx = highIdx === hi ? lo : hi
  const zPeak = zs[highIdx]
  const zThreshold = zPeak - 0.05 * dz
  let edgeIdx = highIdx
  if (highIdx > lowIdx) {
    for (let k = lowIdx; k <= highIdx; k += 1) {
      if (zs[k] >= zThreshold) {
        edgeIdx = k
        break
      }
    }
  } else {
    for (let k = lowIdx; k >= highIdx; k -= 1) {
      if (zs[k] >= zThreshold) {
        edgeIdx = k
        break
      }
    }
  }
  const trimmedDs = Math.abs(rotXs[edgeIdx] - rotXs[lowIdx])
  const trimmedDz = Math.abs(zs[edgeIdx] - zs[lowIdx])
  if (trimmedDs > 1e-9) {
    slope = Math.max(slope, trimmedDz / trimmedDs)
  }
  return slope
}

function pruneMacroExtrema(
  zs: readonly number[],
  rotXs: readonly number[],
  prominenceThreshold: number,
  deadTipSlope: number,
): number[] {
  const extrema = extractRawExtremaIndices(zs)
  if (extrema.length <= 2) return extrema

  // Iterative 1D topological persistence pruning: remove the weakest leg
  // whenever an interior crest/valley fails prominence or dead-tip flank slope.
  while (extrema.length > 2) {
    let worstLeg = -1
    let worstDz = Number.POSITIVE_INFINITY

    for (let k = 0; k < extrema.length - 1; k += 1) {
      const a = extrema[k]
      const b = extrema[k + 1]
      const dz = Math.abs(zs[b] - zs[a])
      const slope = legFlankSlope(zs, rotXs, a, b)
      const violates = dz <= prominenceThreshold || slope < deadTipSlope
      if (!violates) continue

      const isInterior = k > 0 && k < extrema.length - 2
      if (isInterior) {
        const prevDz = Math.abs(zs[a] - zs[extrema[k - 1]])
        const nextDz = Math.abs(zs[extrema[k + 2]] - zs[b])
        if (dz <= prevDz + 1e-12 && dz <= nextDz + 1e-12 && dz < worstDz) {
          worstDz = dz
          worstLeg = k
        }
      } else if (dz < worstDz) {
        worstDz = dz
        worstLeg = k
      }
    }

    if (worstLeg < 0) break

    if (worstLeg === 0) {
      const a = extrema[0]
      const b = extrema[1]
      const c = extrema[2]
      // Collapse first leg by keeping path start `a` and restoring strict alternation.
      const abUp = zs[b] >= zs[a]
      const acUp = zs[c] >= zs[a]
      if (abUp === acUp) {
        extrema.splice(1, 2)
      } else {
        extrema.splice(1, 1)
      }
    } else if (worstLeg === extrema.length - 2) {
      const nLast = extrema.length - 1
      const a = extrema[nLast - 2]
      const b = extrema[nLast - 1]
      const c = extrema[nLast]
      const bcUp = zs[c] >= zs[b]
      const acUp = zs[c] >= zs[a]
      if (bcUp === acUp) {
        extrema.splice(nLast - 2, 2)
      } else {
        extrema.splice(nLast - 1, 1)
      }
    } else {
      extrema.splice(worstLeg, 2)
    }
  }

  return extrema
}

function buildPositiveFlankWithCrestOverlap(
  pts: readonly ToolpathPoint[],
  rotXs: readonly number[],
  startIdx: number,
  crestIdx: number,
  isInteriorCrest: boolean,
  overlapDist: number,
): ToolpathPoint[] {
  const out: ToolpathPoint[] = []
  for (let i = startIdx; i <= crestIdx; i += 1) {
    out.push({ ...pts[i] })
  }
  if (!isInteriorCrest || overlapDist <= 1e-9 || crestIdx >= pts.length - 1) {
    return out
  }

  const crestZ = pts[crestIdx].z
  const targetRotX = Math.min(rotXs[rotXs.length - 1], rotXs[crestIdx] + overlapDist)
  for (let j = crestIdx + 1; j < pts.length; j += 1) {
    if (rotXs[j] <= targetRotX + 1e-9) {
      out.push({ x: pts[j].x, y: pts[j].y, z: Math.max(crestZ, pts[j].z) })
      if (rotXs[j] >= targetRotX - 1e-9) break
    } else {
      const prevRotX = rotXs[j - 1]
      const span = rotXs[j] - prevRotX
      if (span > 1e-12) {
        const t = (targetRotX - prevRotX) / span
        const prevPt = pts[j - 1]
        const nextPt = pts[j]
        out.push({
          x: prevPt.x + (nextPt.x - prevPt.x) * t,
          y: prevPt.y + (nextPt.y - prevPt.y) * t,
          z: crestZ,
        })
      }
      break
    }
  }
  return out
}

function buildNegativeFlankWithCrestOverlap(
  pts: readonly ToolpathPoint[],
  rotXs: readonly number[],
  crestIdx: number,
  endIdx: number,
  isInteriorCrest: boolean,
  overlapDist: number,
): ToolpathPoint[] {
  const out: ToolpathPoint[] = []
  for (let i = endIdx; i >= crestIdx; i -= 1) {
    out.push({ ...pts[i] })
  }
  if (!isInteriorCrest || overlapDist <= 1e-9 || crestIdx <= 0) {
    return out
  }

  const crestZ = pts[crestIdx].z
  const targetRotX = Math.max(rotXs[0], rotXs[crestIdx] - overlapDist)
  for (let j = crestIdx - 1; j >= 0; j -= 1) {
    if (rotXs[j] >= targetRotX - 1e-9) {
      out.push({ x: pts[j].x, y: pts[j].y, z: Math.max(crestZ, pts[j].z) })
      if (rotXs[j] <= targetRotX + 1e-9) break
    } else {
      const prevRotX = rotXs[j + 1]
      const span = prevRotX - rotXs[j]
      if (span > 1e-12) {
        const t = (prevRotX - targetRotX) / span
        const prevPt = pts[j + 1]
        const nextPt = pts[j]
        out.push({
          x: prevPt.x + (nextPt.x - prevPt.x) * t,
          y: prevPt.y + (nextPt.y - prevPt.y) * t,
          z: crestZ,
        })
      }
      break
    }
  }
  return out
}

/**
 * Split a single Parallel scanline run at macro-crests (and valleys when
 * multiple ridges exist) so every resulting flank cuts uphill with
 * `0.25 * r_tip` crest overlap held at `z >= crestZ` (`0%` downhill moves).
 */
export function splitParallelScanlineRun(
  run: ParallelScanlineRun,
  options: SplitScanlineOptions,
): ParallelFlankRun[] {
  if (run.points.length < 2) return []

  const angleRad = ((options.angleDeg ?? 0) * Math.PI) / 180
  const cosNeg = Math.cos(-angleRad)
  const sinNeg = Math.sin(-angleRad)

  const ordered = run.points.map((p) => ({ ...p }))
  const firstRotX = projectToRotX(ordered[0], cosNeg, sinNeg)
  const lastRotX = projectToRotX(ordered[ordered.length - 1], cosNeg, sinNeg)
  if (lastRotX < firstRotX) ordered.reverse()

  const rotXs = ordered.map((p) => projectToRotX(p, cosNeg, sinNeg))
  const zs = ordered.map((p) => p.z)
  const rotXMin = rotXs[0]
  const rotXMax = rotXs[rotXs.length - 1]

  if (!options.uphillSplit) {
    const travelSign: 1 | -1 = options.direction === 'either'
      ? (lastRotX >= firstRotX ? 1 : -1)
      : 1
    const points = travelSign === 1 ? ordered : [...ordered].reverse()
    return [{
      rotY: run.rotY,
      points,
      travelSign,
      rotXMin,
      rotXMax,
      stripId: 0,
      crestSplitCount: 0,
    }]
  }

  const prominenceThreshold = macroCrestProminenceThreshold(options.cellSize, options.tipRadius)
  const deadTipSlope = Math.tan((toolDeadTipAngleDeg(options.tool) * Math.PI) / 180)
  const overlapDist = (options.overlapRatio ?? DEFAULT_CREST_OVERLAP_RATIO) * Math.max(0, options.tipRadius)

  const extrema = pruneMacroExtrema(zs, rotXs, prominenceThreshold, deadTipSlope)
  if (extrema.length <= 2) {
    const dzNet = zs[zs.length - 1] - zs[0]
    const maxLocalSlope = legFlankSlope(zs, rotXs, 0, ordered.length - 1)
    const hasSignificantSlope = Math.abs(dzNet) > prominenceThreshold
      || (Math.abs(dzNet) > 1e-6 && maxLocalSlope >= deadTipSlope)
    const travelSign: 1 | -1 = hasSignificantSlope
      ? (dzNet >= 0 ? 1 : -1)
      : 1
    const points = travelSign === 1 ? ordered : [...ordered].reverse()
    return [{
      rotY: run.rotY,
      points,
      travelSign,
      rotXMin,
      rotXMax,
      stripId: 0,
      crestSplitCount: 0,
    }]
  }

  const crestSplitCount = extrema.reduce((acc, idx, pos) => {
    if (pos === 0 || pos === extrema.length - 1) return acc
    const prevZ = zs[extrema[pos - 1]]
    const currZ = zs[idx]
    const nextZ = zs[extrema[pos + 1]]
    return currZ > prevZ && currZ > nextZ ? acc + 1 : acc
  }, 0)

  const flanks: ParallelFlankRun[] = []
  for (let k = 0; k < extrema.length - 1; k += 1) {
    const a = extrema[k]
    const b = extrema[k + 1]
    if (b <= a) continue

    const rising = zs[b] >= zs[a]
    if (rising) {
      const isInteriorCrest = k + 1 < extrema.length - 1
      const points = buildPositiveFlankWithCrestOverlap(
        ordered,
        rotXs,
        a,
        b,
        isInteriorCrest,
        overlapDist,
      )
      if (points.length >= 2) {
        flanks.push({
          rotY: run.rotY,
          points,
          travelSign: 1,
          rotXMin: rotXs[a],
          rotXMax: isInteriorCrest ? Math.min(rotXMax, rotXs[b] + overlapDist) : rotXs[b],
          stripId: 0,
          crestSplitCount,
        })
      }
    } else {
      const isInteriorCrest = k > 0
      const points = buildNegativeFlankWithCrestOverlap(
        ordered,
        rotXs,
        a,
        b,
        isInteriorCrest,
        overlapDist,
      )
      if (points.length >= 2) {
        flanks.push({
          rotY: run.rotY,
          points,
          travelSign: -1,
          rotXMin: isInteriorCrest ? Math.max(rotXMin, rotXs[a] - overlapDist) : rotXs[a],
          rotXMax: rotXs[b],
          stripId: 0,
          crestSplitCount,
        })
      }
    }
  }

  return flanks
}

interface FlankStrip {
  readonly stripId: number
  readonly travelSign: 1 | -1
  readonly runs: ParallelFlankRun[]
  lastRotY: number
  lastRotXMin: number
  lastRotXMax: number
}

function intervalsOverlapOrNear(
  aMin: number,
  aMax: number,
  bMin: number,
  bMax: number,
  tolerance: number,
): boolean {
  return aMin <= bMax + tolerance && bMin <= aMax + tolerance
}

function groupIntoFlankStrips(
  runs: readonly ParallelFlankRun[],
  travelSign: 1 | -1,
  stepoverDistance: number,
  startStripId: number,
): FlankStrip[] {
  const sorted = [...runs].sort((a, b) => a.rotY - b.rotY || a.rotXMin - b.rotXMin)
  const strips: FlankStrip[] = []
  const maxRowGap = Math.max(stepoverDistance * 1.6, 1e-3)
  const xOverlapTolerance = Math.max(stepoverDistance * 1.5, 1e-3)
  let nextId = startStripId

  for (const run of sorted) {
    let bestStrip: FlankStrip | null = null
    let bestCenterDist = Number.POSITIVE_INFINITY
    const runMid = 0.5 * (run.rotXMin + run.rotXMax)

    for (const strip of strips) {
      const yGap = run.rotY - strip.lastRotY
      if (yGap <= 1e-9 || yGap > maxRowGap) continue
      if (!intervalsOverlapOrNear(strip.lastRotXMin, strip.lastRotXMax, run.rotXMin, run.rotXMax, xOverlapTolerance)) {
        continue
      }
      const stripMid = 0.5 * (strip.lastRotXMin + strip.lastRotXMax)
      const dist = Math.abs(runMid - stripMid)
      if (dist < bestCenterDist) {
        bestCenterDist = dist
        bestStrip = strip
      }
    }

    if (bestStrip) {
      bestStrip.runs.push({ ...run, stripId: bestStrip.stripId })
      bestStrip.lastRotY = run.rotY
      bestStrip.lastRotXMin = run.rotXMin
      bestStrip.lastRotXMax = run.rotXMax
    } else {
      const stripId = nextId
      nextId += 1
      strips.push({
        stripId,
        travelSign,
        runs: [{ ...run, stripId }],
        lastRotY: run.rotY,
        lastRotXMin: run.rotXMin,
        lastRotXMax: run.rotXMax,
      })
    }
  }

  return strips
}

/**
 * Split (when `uphillSplit` is active) and partition Parallel scanline runs
 * into `+rotX` (`-rotY` Climb / `+rotY` Conventional) and `-rotX` (`+rotY` Climb /
 * `-rotY` Conventional) flank strips.
 *
 * When `uphillSplit === false && direction === 'either'`, returns the input
 * runs unsplit in their original order for byte-identical legacy parity.
 */
export function planParallelSurfaceRuns(
  scanlines: readonly ParallelScanlineRun[],
  options: ParallelSurfacePlanOptions,
): ParallelFlankRun[] {
  if (!options.uphillSplit && options.direction === 'either') {
    const angleRad = ((options.angleDeg ?? 0) * Math.PI) / 180
    const cosNeg = Math.cos(-angleRad)
    const sinNeg = Math.sin(-angleRad)
    return scanlines.map((scanline) => {
      const points = scanline.points.map((p) => ({ ...p }))
      let rotXMin = Number.POSITIVE_INFINITY
      let rotXMax = Number.NEGATIVE_INFINITY
      for (const p of points) {
        const rx = projectToRotX(p, cosNeg, sinNeg)
        if (rx < rotXMin) rotXMin = rx
        if (rx > rotXMax) rotXMax = rx
      }
      const firstRx = points.length > 0 ? projectToRotX(points[0], cosNeg, sinNeg) : 0
      const lastRx = points.length > 0 ? projectToRotX(points[points.length - 1], cosNeg, sinNeg) : 0
      return {
        rotY: scanline.rotY,
        points,
        travelSign: lastRx >= firstRx ? 1 : -1,
        rotXMin: Number.isFinite(rotXMin) ? rotXMin : 0,
        rotXMax: Number.isFinite(rotXMax) ? rotXMax : 0,
        stripId: 0,
        crestSplitCount: 0,
      }
    })
  }

  const allFlanks: ParallelFlankRun[] = []
  for (const scanline of scanlines) {
    appendAll(allFlanks, splitParallelScanlineRun(scanline, options))
  }

  const posFlanks = allFlanks.filter((r) => r.travelSign === 1)
  const negFlanks = allFlanks.filter((r) => r.travelSign === -1)

  const posStrips = groupIntoFlankStrips(posFlanks, 1, options.stepoverDistance, 0)
  const negStrips = groupIntoFlankStrips(negFlanks, -1, options.stepoverDistance, posStrips.length)

  const posStepSign: 1 | -1 = options.direction === 'either'
    ? 1
    : scanlineStepSignForDirection(1, options.direction)
  const negStepSign: 1 | -1 = options.direction === 'either'
    ? -1
    : scanlineStepSignForDirection(-1, options.direction)

  const ordered: ParallelFlankRun[] = []
  for (const strip of posStrips) {
    const stripRuns = posStepSign === 1 ? strip.runs : [...strip.runs].reverse()
    appendAll(ordered, stripRuns)
  }
  for (const strip of negStrips) {
    const stripRuns = negStepSign === 1 ? strip.runs : [...strip.runs].reverse()
    appendAll(ordered, stripRuns)
  }

  return ordered
}

/**
 * Emit 3D cut moves and `#1377` `liftedLink.ts` micro-clearance links for
 * planned Parallel flank runs. Never emits full `retractToSafe` unless an
 * obstacle (`!linkInside`, `!retainedCheck.segmentIsClear`, non-finite surface,
 * or `z >= safeZ`) blocks the micro-link.
 */
export function emitParallelSurfaceMoves(
  runs: readonly ParallelFlankRun[],
  options: ParallelEmitLinksOptions,
): ParallelEmitMovesResult {
  const moves: ToolpathMove[] = []
  const stepLevels = new Set<number>()
  let pos: ToolpathPoint | null = options.initialPosition ? { ...options.initialPosition } : null
  let retractedCount = 0
  let liftedLinkCount = 0

  const clearance = Math.max(0, options.microClearance ?? DEFAULT_LINK_CLEARANCE)
  const linkInside = options.linkInside ?? (() => true)
  const retainedCheck = options.retainedCheck ?? null
  const maxLinkDistance = options.maxLinkDistance ?? Number.POSITIVE_INFINITY

  const liftedLink = buildLiftedLink({
    surfaceTipZ: (x, y) => {
      const z = options.surfaceTipZ(x, y)
      return Number.isFinite(z) ? z + clearance : z
    },
    spacing: Math.max(1e-6, options.linkSampleSpacing),
    linkInside,
    retainedCheck,
    safeZ: options.safeZ,
    maxDistance: maxLinkDistance,
  })

  for (const run of runs) {
    if (run.points.length < 2) continue
    const entryPoint = run.points[0]

    if (pos === null || pos.z >= options.safeZ - 1e-9) {
      if (pos === null || Math.hypot(entryPoint.x - pos.x, entryPoint.y - pos.y) > 1e-9) {
        const startPos: ToolpathPoint = pos ?? { x: entryPoint.x, y: entryPoint.y, z: options.safeZ }
        if (Math.abs(startPos.x - entryPoint.x) > 1e-9 || Math.abs(startPos.y - entryPoint.y) > 1e-9) {
          moves.push({
            kind: 'rapid',
            from: startPos,
            to: { x: entryPoint.x, y: entryPoint.y, z: options.safeZ },
          })
        }
        pos = { x: entryPoint.x, y: entryPoint.y, z: options.safeZ }
      }
      if (Math.abs(pos.z - entryPoint.z) > 1e-9) {
        moves.push({ kind: 'plunge', from: pos, to: entryPoint })
        pos = { ...entryPoint }
      }
    } else {
      const distXY = Math.hypot(entryPoint.x - pos.x, entryPoint.y - pos.y)
      if (distXY <= 1e-9 && Math.abs(entryPoint.z - pos.z) <= 1e-9) {
        pos = { ...entryPoint }
      } else {
        let linked = false
        const lifted = liftedLink(pos, entryPoint)
        if (lifted) {
          appendAll(moves, liftedLinkMoves(lifted))
          pos = { ...lifted[lifted.length - 1] }
          liftedLinkCount += 1
          linked = true
        } else if (
          distXY <= Math.max(1e-6, options.linkSampleSpacing)
          && distXY <= maxLinkDistance
          && linkInside(pos, entryPoint)
          && (retainedCheck === null || retainedCheck.segmentIsClear(pos, entryPoint))
        ) {
          const midX = 0.5 * (pos.x + entryPoint.x)
          const midY = 0.5 * (pos.y + entryPoint.y)
          const midSurfaceZ = options.surfaceTipZ(midX, midY)
          if (Number.isFinite(midSurfaceZ) && Math.max(pos.z, entryPoint.z, midSurfaceZ + clearance) < options.safeZ) {
            const safeMidZ = Math.max(pos.z, entryPoint.z, midSurfaceZ + clearance)
            const liftPts: ToolpathPoint[] = safeMidZ > Math.max(pos.z, entryPoint.z) + 1e-9
              ? [pos, { x: midX, y: midY, z: safeMidZ }, entryPoint]
              : [pos, entryPoint]
            appendAll(moves, liftedLinkMoves(liftPts))
            pos = { ...entryPoint }
            liftedLinkCount += 1
            linked = true
          }
        }

        if (!linked) {
          const retractPos: ToolpathPoint = { x: pos.x, y: pos.y, z: options.safeZ }
          if (pos.z < options.safeZ - 1e-9) {
            moves.push({ kind: 'rapid', from: pos, to: retractPos })
          }
          const aboveEntry: ToolpathPoint = { x: entryPoint.x, y: entryPoint.y, z: options.safeZ }
          if (Math.hypot(aboveEntry.x - retractPos.x, aboveEntry.y - retractPos.y) > 1e-9) {
            moves.push({ kind: 'rapid', from: retractPos, to: aboveEntry })
          }
          moves.push({ kind: 'plunge', from: aboveEntry, to: entryPoint })
          pos = { ...entryPoint }
          retractedCount += 1
        }
      }
    }

    for (const pt of run.points) {
      stepLevels.add(pt.z)
    }
    for (let i = 1; i < run.points.length; i += 1) {
      moves.push({
        kind: 'cut',
        from: run.points[i - 1],
        to: run.points[i],
      })
    }
    pos = { ...run.points[run.points.length - 1] }
  }

  return {
    moves,
    finalPosition: pos,
    retractedCount,
    liftedLinkCount,
    stepLevels,
  }
}
