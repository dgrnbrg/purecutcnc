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
 * 3D surface finish cut-direction planning and zero-retract bottom-to-top
 * contour ordering (`[S6]`).
 *
 * Authoritative PureCutCNC Y-down convention (Contract 01 §3):
 *   Project space has +X right, +Y down, +Z up; post-processing maps Y_m = -Y_p
 *   into right-handed Cartesian machine space. For a CW spindle, unit feed
 *   tangent v_p = (vx, vy) and uncut-stock advance u_p = (ux, uy):
 *     cross = vx * uy - vy * ux
 *     cross < 0  =>  Climb        (machine Y-up: v_m x u_m > 0)
 *     cross > 0  =>  Conventional (machine Y-up: v_m x u_m < 0)
 */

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

export interface ParallelPlannedRun {
  readonly rotY: number
  readonly points: ToolpathPoint[]
  readonly travelSign: 1 | -1
  readonly rotXMin: number
  readonly rotXMax: number
  readonly stripId: number
}

export interface ParallelSurfacePlanOptions {
  readonly angleDeg?: number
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

function pointsCloseXY(a: Point, b: Point): boolean {
  return Math.abs(a.x - b.x) <= 1e-9 && Math.abs(a.y - b.y) <= 1e-9
}

function pointsClose3D(a: ToolpathPoint, b: ToolpathPoint): boolean {
  return pointsCloseXY(a, b) && Math.abs(a.z - b.z) <= 1e-9
}

export function contourMeanZ(points: readonly ToolpathPoint[], closed = true): number {
  return contourZStats(points, closed).meanZ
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

function projectToRotX(point: Point, cosNeg: number, sinNeg: number): number {
  return point.x * cosNeg - point.y * sinNeg
}

interface RowStrip {
  readonly stripId: number
  readonly runs: ParallelPlannedRun[]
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

function groupIntoRowStrips(
  runs: readonly ParallelPlannedRun[],
  stepoverDistance: number,
): RowStrip[] {
  const sorted = [...runs].sort((a, b) => a.rotY - b.rotY || a.rotXMin - b.rotXMin)
  const strips: RowStrip[] = []
  const maxRowGap = Math.max(stepoverDistance * 1.6, 1e-3)
  const xOverlapTolerance = Math.max(stepoverDistance * 1.5, 1e-3)
  let nextId = 0

  for (const run of sorted) {
    let bestStrip: RowStrip | null = null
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
 * Order unsplit Parallel scanline runs for `'either'` (legacy continuous
 * order) or unidirectional `'climb'` / `'conventional'` (each run oriented
 * along `+rotX`, grouped into contiguous row strips and stepped along
 * `scanlineStepSignForDirection(1, direction)`).
 */
export function planParallelSurfaceRuns(
  scanlines: readonly ParallelScanlineRun[],
  options: ParallelSurfacePlanOptions,
): ParallelPlannedRun[] {
  const angleRad = ((options.angleDeg ?? 0) * Math.PI) / 180
  const cosNeg = Math.cos(-angleRad)
  const sinNeg = Math.sin(-angleRad)

  if (options.direction === 'either') {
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
      }
    })
  }

  const orientedRuns: ParallelPlannedRun[] = []
  for (const scanline of scanlines) {
    if (scanline.points.length < 2) continue
    const points = scanline.points.map((p) => ({ ...p }))
    const firstRx = projectToRotX(points[0], cosNeg, sinNeg)
    const lastRx = projectToRotX(points[points.length - 1], cosNeg, sinNeg)
    if (lastRx < firstRx) points.reverse()
    let rotXMin = Number.POSITIVE_INFINITY
    let rotXMax = Number.NEGATIVE_INFINITY
    for (const p of points) {
      const rx = projectToRotX(p, cosNeg, sinNeg)
      if (rx < rotXMin) rotXMin = rx
      if (rx > rotXMax) rotXMax = rx
    }
    orientedRuns.push({
      rotY: scanline.rotY,
      points,
      travelSign: 1,
      rotXMin: Number.isFinite(rotXMin) ? rotXMin : 0,
      rotXMax: Number.isFinite(rotXMax) ? rotXMax : 0,
      stripId: 0,
    })
  }

  const strips = groupIntoRowStrips(orientedRuns, options.stepoverDistance)
  const stepSign = scanlineStepSignForDirection(1, options.direction)
  const ordered: ParallelPlannedRun[] = []
  for (const strip of strips) {
    const stripRuns = stepSign === 1 ? strip.runs : [...strip.runs].reverse()
    appendAll(ordered, stripRuns)
  }
  return ordered
}

/**
 * Emit 3D cut moves and `#1377` `liftedLink.ts` micro-clearance links for
 * planned Parallel runs. Never emits full `retractToSafe` unless an
 * obstacle (`!linkInside`, `!retainedCheck.segmentIsClear`, non-finite surface,
 * or `z >= safeZ`) blocks the micro-link.
 */
export function emitParallelSurfaceMoves(
  runs: readonly ParallelPlannedRun[],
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
