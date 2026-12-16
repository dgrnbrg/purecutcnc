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

import type { Operation, Point, Project, SketchFeature } from '../../types/project'
import type { ToolpathWarning } from './warningCodes'
import type { ClipperPath, NormalizedTool, ToolpathMove, ToolpathPoint } from './types'
import { appendAll } from './appendAll'
import { DEFAULT_CLIPPER_SCALE, applyContourDirectionBySide } from './geometry'
import { buildRegionMask } from './regions'
import { resolveRegionDomainCentre } from './regionDomain'
import {
  appendClampBlockedWarnings,
  buildProtectedFootprintPaths,
  clampsBlockingArea,
  clipperPathsToTupleContours,
  differenceClipperPaths,
  intersectClipperPaths,
  unionClipperPaths,
} from './modelProtection'
import {
  buildSurfaceSlopeDomain,
  createSurfaceDomainCheck,
  intersectSurfaceSlopeDomain,
  type SurfaceDomainCheck,
} from './finishSurfaceSlope'
import {
  buildStraightSurfaceLinkCheck,
  chooseHeightMapCellSize,
  computeXYBounds,
  getCachedHeightMap,
  modelSilhouettePathsForFinishSurface,
  safeToolTipZAt,
  smoothToolTipZAt,
  type FinishSurfaceParallelCacheHost,
  type HeightMap,
} from './finishSurfaceParallel'
import { buildCutterLocationGrid as buildPyramidCutterLocationGrid } from './heightMapPyramid'
import { retractToSafe, transitionToCutEntry } from './pocket'
import { finishScallopSpacing, hasConfiguredFinishScallopHeight } from './scallopHeight'
import { effectiveToolTipRadius } from '../../taperedBallGeometry'
import { adaptiveScallopSpacing, buildSurfaceCurvatureField } from './surfaceCurvatureField'
import type { RetainedMaterialBand, RetainedMaterialCheck } from './retainedMaterial'
import type { ComputeJob, ComputeJobResult, ComputeKernelInstance } from '../computePool/protocol'
import {
  SURFACE_KERNEL_IDS,
  createChunkedSurfaceJobs,
  createSurfaceSupportAndFloor,
  formatSurfaceToolSignature,
  runSurfaceKernelBatch,
  type SurfaceComputePoolProvider,
  type SurfaceFloorConstraintContext,
} from './surfaceParallelKernels'
import { createHash64, formatHash64, mixFloat64Hash, mixU32Hash } from '../bufferHash'
import type { FinishModelSurface } from './finishModelSurface'
import { refineSurfacePathAtCliffs } from './surfacePathCliffs'
import { buildExactCutterSupport, fingerprintHeightMap, type ExactCutterSupport } from './exactCutterSupport'
import { buildLiftedLink, liftedLinkMoves } from './liftedLink'
import { exactMeshBufferFingerprint } from './workerGeometryCache'
import { contourMeanZ, isUphillFinishTool } from './surfaceDirectionPlanner'
import {
  buildGeodesicDistanceField,
  extractConstantDistanceContours,
  type ConstantDistanceContour,
  type ConstantScallopGrid,
} from './constantScallopField'

interface PlannedContour {
  level: number
  points: Point[]
  closed: boolean
  boundary: boolean
}

interface LiftedContour {
  points: ToolpathPoint[]
  closed: boolean
  keepOrientation?: boolean
}

function rowIntersections(paths: ClipperPath[], y: number): number[] {
  const intersections: number[] = []
  const scaledY = y * DEFAULT_CLIPPER_SCALE
  for (const path of paths) {
    for (let index = 0; index < path.length; index += 1) {
      const a = path[index]
      const b = path[(index + 1) % path.length]
      if (a.Y === b.Y) continue
      const crosses = (a.Y <= scaledY && b.Y > scaledY) || (b.Y <= scaledY && a.Y > scaledY)
      if (!crosses) continue
      const t = (scaledY - a.Y) / (b.Y - a.Y)
      intersections.push((a.X + (b.X - a.X) * t) / DEFAULT_CLIPPER_SCALE)
    }
  }
  return intersections.sort((left, right) => left - right)
}

function markDomainRow(mask: Uint8Array, heightMap: HeightMap, row: number, paths: ClipperPath[]): void {
  const y = heightMap.originY + (row + 0.5) * heightMap.cellSize
  const intersections = rowIntersections(paths, y)
  for (let index = 0; index + 1 < intersections.length; index += 2) {
    const first = Math.max(0, Math.ceil((intersections[index] - heightMap.originX) / heightMap.cellSize - 0.5))
    const last = Math.min(
      heightMap.width - 1,
      Math.floor((intersections[index + 1] - heightMap.originX) / heightMap.cellSize - 0.5),
    )
    for (let col = first; col <= last; col += 1) mask[row * heightMap.width + col] = 1
  }
}

function buildCutterLocationGrid(
  heightMap: HeightMap,
  domain: ClipperPath[],
  tool: NormalizedTool,
  axialLeave: number,
): ConstantScallopGrid | null {
  const cellCount = heightMap.width * heightMap.height
  const mask = new Uint8Array(cellCount)
  for (let row = 0; row < heightMap.height; row += 1) markDomainRow(mask, heightMap, row, domain)
  const { cutterLocationZ, valid, validCells } = buildPyramidCutterLocationGrid(heightMap, tool, {
    validMask: mask,
    axialLeave,
  })
  if (validCells === 0) return null
  return {
    width: heightMap.width,
    height: heightMap.height,
    originX: heightMap.originX,
    originY: heightMap.originY,
    cellSize: heightMap.cellSize,
    cutterLocationZ,
    valid,
  }
}

function clipperBoundaryContours(paths: ClipperPath[]): PlannedContour[] {
  return clipperPathsToTupleContours(paths)
    .filter((points) => points.length >= 3)
    .map((points) => ({
      level: 0,
      points: points.map(([x, y]) => ({ x, y })),
      closed: true,
      boundary: true,
    }))
}

function pointInPolygon(point: Point, polygon: Point[]): boolean {
  let inside = false
  for (let index = 0, previous = polygon.length - 1; index < polygon.length; previous = index, index += 1) {
    const a = polygon[index]
    const b = polygon[previous]
    const crosses = (a.y > point.y) !== (b.y > point.y)
      && point.x < (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x
    if (crosses) inside = !inside
  }
  return inside
}

function containmentRoles(contours: Point[][]): boolean[] {
  return contours.map((contour, index) => {
    const point = contour[0]
    let depth = 0
    for (let other = 0; other < contours.length; other += 1) {
      if (other !== index && pointInPolygon(point, contours[other])) depth += 1
    }
    return depth % 2 === 0
  })
}

function orientContourBatch(contours: PlannedContour[], direction: Operation['cutDirection']): PlannedContour[] {
  const points = contours.map((contour) => contour.points)
  const closed = contours.map((contour) => contour.closed)
  const roles = containmentRoles(points)
  const oriented = applyContourDirectionBySide(points, direction, 'tool-inside', closed, undefined, roles)
  return contours.map((contour, index) => ({ ...contour, points: oriented[index] }))
}

function plannedSort(left: PlannedContour, right: PlannedContour): number {
  if (left.level !== right.level) return left.level - right.level
  const leftPoint = left.points.reduce((best, point) => point.y < best.y || (point.y === best.y && point.x < best.x) ? point : best)
  const rightPoint = right.points.reduce((best, point) => point.y < best.y || (point.y === best.y && point.x < best.x) ? point : best)
  return leftPoint.y - rightPoint.y || leftPoint.x - rightPoint.x || left.points.length - right.points.length
}

function planContours(domain: ClipperPath[], distanceContours: ConstantDistanceContour[]): PlannedContour[] {
  const byLevel = new Map<number, PlannedContour[]>()
  const append = (contour: PlannedContour): void => {
    const entries = byLevel.get(contour.level) ?? []
    entries.push(contour)
    byLevel.set(contour.level, entries)
  }
  clipperBoundaryContours(domain).forEach(append)
  distanceContours.forEach((contour) => append({ ...contour, boundary: false }))
  const planned: PlannedContour[] = []
  for (const entries of byLevel.values()) appendAll(planned, orientContourBatch(entries, 'conventional'))
  return planned.sort(plannedSort)
}

function applyDirection(contours: PlannedContour[], direction: Operation['cutDirection']): PlannedContour[] {
  if (direction === 'conventional' || direction === 'either') return contours
  const byLevel = new Map<number, PlannedContour[]>()
  for (const contour of contours) {
    const entries = byLevel.get(contour.level) ?? []
    entries.push(contour)
    byLevel.set(contour.level, entries)
  }
  const directed: PlannedContour[] = []
  for (const entries of byLevel.values()) appendAll(directed, orientContourBatch(entries, direction))
  return directed.sort(plannedSort)
}

function densify(points: Point[], closed: boolean, maximumStep: number): Point[] {
  const dense: Point[] = []
  const segmentCount = closed ? points.length : points.length - 1
  for (let index = 0; index < segmentCount; index += 1) {
    const from = points[index]
    const to = points[(index + 1) % points.length]
    const steps = Math.max(1, Math.ceil(Math.hypot(to.x - from.x, to.y - from.y) / maximumStep))
    for (let step = 0; step < steps; step += 1) {
      const t = step / steps
      dense.push({ x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t })
    }
  }
  if (!closed) dense.push(points[points.length - 1])
  return dense
}

function splitByDomain(
  contour: PlannedContour,
  domain: SurfaceDomainCheck,
): Array<{ points: Point[]; closed: boolean }> {
  if (contour.boundary) return [{ points: contour.points, closed: true }]
  const points = contour.points
  const edgeCount = contour.closed ? points.length : points.length - 1
  // Each vertex is the end of one edge and the start of the next, so its
  // containment is tested once here rather than twice through `linkInside`
  // (issue #922). The predicates are pure, so the verdicts are unchanged.
  const inside = points.map((point) => domain.containsPoint(point))
  const fragments: Array<{ points: Point[]; closed: boolean }> = []
  let current: Point[] = []
  let allInside = true
  const flush = (): void => {
    if (current.length >= 2) fragments.push({ points: current, closed: false })
    current = []
  }
  for (let index = 0; index < edgeCount; index += 1) {
    const from = points[index]
    const toIndex = (index + 1) % points.length
    const to = points[toIndex]
    if (!(inside[index] && inside[toIndex] && domain.segmentStaysInside(from, to))) {
      allInside = false
      flush()
      continue
    }
    if (current.length === 0) current.push(from)
    current.push(to)
  }
  if (allInside && contour.closed) return [{ points, closed: true }]
  flush()
  return fragments
}

function liftFragment(
  fragment: { points: Point[]; closed: boolean },
  heightMap: HeightMap,
  tool: NormalizedTool,
  axialLeave: number,
  minCutZAtPoint: (point: Point) => number,
  hasMachinableSurface: (point: Point, liftedSurfaceZ: number) => boolean,
  support: ExactCutterSupport | null,
  onShankClearance?: () => void,
): LiftedContour[] {
  const lifted: LiftedContour[] = []
  const shankTracker = onShankClearance && tool.taperedBall ? { hit: false } : undefined
  // The map's drop, raised to the exact one where a cliff is in reach (issue #1295).
  const tipZAt = (x: number, y: number): number => {
    if (shankTracker) shankTracker.hit = false
    const mapped = smoothToolTipZAt(x, y, heightMap, tool, shankTracker)
    return support ? support.tipZAt(x, y, mapped) : mapped
  }
  let current: ToolpathPoint[] = []
  let previousFloor: number | null = null
  // The Z this pass gives a vertex, for the cliff refinement to add its own
  // with (issue #938).
  const vertexZ = (x: number, y: number): number => {
    const surfaceZ = tipZAt(x, y)
    return Number.isFinite(surfaceZ) ? Math.max(surfaceZ + axialLeave, minCutZAtPoint({ x, y })) : surfaceZ
  }
  const flush = (closed = false): void => {
    if (current.length >= (closed ? 3 : 2)) {
      lifted.push({ points: refineSurfacePathAtCliffs(current, vertexZ, heightMap.cellSize, closed), closed })
    }
    current = []
    previousFloor = null
  }
  for (const point of fragment.points) {
    if (shankTracker) shankTracker.hit = false
    const mapped = smoothToolTipZAt(point.x, point.y, heightMap, tool, shankTracker)
    const surfaceZ = support ? support.tipZAt(point.x, point.y, mapped) : mapped
    const shankHit = Boolean(onShankClearance && (support?.lastTipHitShank?.() || (shankTracker?.hit && surfaceZ === mapped)))
    if (!Number.isFinite(surfaceZ)) {
      flush()
      continue
    }
    // Nothing to cut here — the surface is below a floor another operation
    // owns (issue #711). Break the pass exactly as a missing sample does,
    // rather than clamping up and cutting air along the limit.
    if (!hasMachinableSurface(point, surfaceZ + axialLeave)) {
      flush()
      continue
    }
    if (shankHit && onShankClearance) onShankClearance()
    const floor = minCutZAtPoint(point)
    if (previousFloor !== null && Math.abs(previousFloor - floor) > 1e-9) flush()
    current.push({ x: point.x, y: point.y, z: Math.max(surfaceZ + axialLeave, floor) })
    previousFloor = floor
  }
  flush(fragment.closed && lifted.length === 0)
  return lifted
}

/**
 * Turn a lifted contour so it begins nearest the cutter (issue #716).
 *
 * This is the lever that keep-down linking actually needs, and it is specific
 * to this strategy: a **closed** level set has no natural start, so it may begin
 * anywhere on the loop, and starting it next to where the previous pass ended
 * turns a full retract into a link one spacing long. Without it the contour
 * order alone decides nothing — measured on the domed test fixture, every one of
 * 21 passes retracted despite all of them being nested rings a single spacing
 * apart, because `joinSegments` had started each loop wherever its first
 * marching-squares segment happened to fall.
 *
 * Open fragments keep their two ends and are merely reversed when the far end is
 * nearer, which is what `finishSurfaceParallel.ts` does with its scanlines.
 */
function presentToCutter(contour: LiftedContour, position: ToolpathPoint | null): LiftedContour {
  if (contour.keepOrientation || !position || contour.points.length < 2) return contour
  const distanceTo = (point: ToolpathPoint): number =>
    (point.x - position.x) ** 2 + (point.y - position.y) ** 2 + (point.z - position.z) ** 2
  if (!contour.closed) {
    const first = distanceTo(contour.points[0])
    const last = distanceTo(contour.points[contour.points.length - 1])
    return last < first ? { ...contour, points: [...contour.points].reverse() } : contour
  }
  let bestAt = 0
  let best = Number.POSITIVE_INFINITY
  for (let index = 0; index < contour.points.length; index += 1) {
    const candidate = distanceTo(contour.points[index])
    if (candidate < best) { best = candidate; bestAt = index }
  }
  if (bestAt === 0) return contour
  return { ...contour, points: [...contour.points.slice(bestAt), ...contour.points.slice(0, bestAt)] }
}

function toCutMoves(contour: LiftedContour): ToolpathMove[] {
  const moves: ToolpathMove[] = []
  const edgeCount = contour.closed ? contour.points.length : contour.points.length - 1
  for (let index = 0; index < edgeCount; index += 1) {
    moves.push({ kind: 'cut', from: contour.points[index], to: contour.points[(index + 1) % contour.points.length] })
  }
  return moves
}

/**
 * How far a keep-down link may reach, in pass spacings (issue #716).
 *
 * Adjacent level sets are one spacing apart by construction, so the natural
 * scale is a small multiple of it, and the safety of a link is decided by
 * `buildLinkCheck` rather than by distance. Measured gaps between consecutive
 * contours run to about 3x the spacing on `Oldman-splash-final.camj` and 1.5x
 * on `Makera_Model.camj`, so a bound at the median leaves most retracts in
 * place. Swept, as non-cutting share of the whole operation:
 *
 *   reach   guitar   Makera   Oldman
 *   none      3.3 %   13.3 %   35.6 %
 *      2x     1.9 %    3.6 %   27.3 %
 *      6x     1.4 %    1.1 %   21.9 %
 *     12x     1.0 %    0.7 %   19.4 %
 *     24x     0.6 %    0.5 %   19.0 %
 *     48x     0.4 %    0.5 %   18.6 %
 *
 * 12 is where it flattens. Past it Oldman gives up only 0.8 points across a
 * fourfold reach, because its remaining retracts are refused by the link check
 * and not by distance — 38.9 % of that model's surface sits below its pocket
 * floor, so the machinable area is genuinely several islands.
 *
 * The bound also has to stay under the point where keeping down costs more than
 * lifting: a link travels at cutting feed, so it is cheaper than a retract only
 * while `length / feed` beats the climb and descent at plunge feed. That
 * break-even is about 1.8 in on Oldman and 55 mm on the guitar, against links of
 * 0.26 in and 8.3 mm at this reach — an order of magnitude of headroom.
 */
const LINK_REACH_IN_SPACINGS = 12


/**
 * May the cutter travel from `from` to `to` without lifting to safe Z?
 *
 * Unlike waterline, no constant-scallop contour is at constant Z, so a link
 * between two of them descends or climbs along its length. The check therefore
 * interpolates Z across the candidate link and requires it to stay above the
 * cutter-location surface at every sample — the same test
 * `finishSurfaceParallel.ts` applies to its own Z-varying scanline links — and
 * additionally requires the link to stay inside the composed domain, so it can
 * never cut across a region the slope filter, an ordered region or model
 * protection removed.
 */
export function buildLinkCheck(
  heightMap: HeightMap,
  tool: NormalizedTool,
  axialLeave: number,
  linkInside: (from: Point, to: Point) => boolean,
  retainedCheck: RetainedMaterialCheck | null,
  support: ExactCutterSupport | null,
  minCutZAtPoint?: (point: Point) => number,
): (from: ToolpathPoint, to: ToolpathPoint) => boolean {
  return buildStraightSurfaceLinkCheck({
    heightMap,
    tool,
    axialLeave,
    linkInside,
    retainedCheck,
    support,
    minCutZAtPoint,
  })
}

/**
 * Visit the lifted passes nearest-first (issue #716).
 *
 * `plannedSort` orders by (level, minY, minX). The level part is meaningful; the
 * bounding-box part has no relation to where the cutter is, and on a model whose
 * machinable area is several islands it scatters the path badly —
 * `Oldman-splash-final.camj` opened with jumps of 1.60, 1.57, 1.61, 1.64 and
 * 1.65 in across a 4 x 3 in part, crossing it and coming back.
 *
 * **This has to order the lifted pieces, not the planned contours**, which is
 * the part that took a wrong turn twice. A single level set is split by the
 * composed domain into however many fragments survive, and those were emitted in
 * their order *along the contour*: ordering the contours left the cutter jumping
 * between one contour's own fragments, so the opening was byte-identical to the
 * static sort even with a greedy in place. Instrumenting it showed the greedy
 * picking correctly at 0.013-0.025 in each time while the cutter position it was
 * measuring from had already been thrown across the part.
 *
 * Two orderings that do not work here, both tried and measured:
 *   - *Greedy within each level.* A no-op — most levels hold a single contour.
 *   - *Waterline's bounding-box IoU column clustering.* Waterline's rings sit
 *     above one another on a vertical wall so their boxes coincide; constant
 *     scallop's are insets that shrink at every level, so IoU > 0.5 clusters 36
 *     runs into 28 groups, mostly singletons.
 *
 * Level order is therefore not preserved, and for a finishing pass it need not
 * be: every pass cuts the same geometry whatever the order, the engagement is a
 * scallop ridge either way, and it is the link check rather than the ordering
 * that keeps a move safe.
 *
 * Nearest *point*, not nearest endpoint, because `presentToCutter` may enter a
 * closed loop anywhere. Deterministic: it starts from the first piece in the
 * planned order and ties break on that same position.
 */
function orderPiecesForTravel(
  pieces: LiftedContour[],
  uphillOrdered: boolean,
  spacing: number,
  cellSize: number,
  linkMaxDistance: number,
  liftedLink: (from: ToolpathPoint, to: ToolpathPoint) => ToolpathPoint[] | null,
  safeLinkCheck: (from: ToolpathPoint, to: ToolpathPoint) => boolean,
): LiftedContour[] {
  if (pieces.length <= 1) return pieces

  const orderedByTravel: LiftedContour[] = []
  const used = new Uint8Array(pieces.length)
  let simPos: ToolpathPoint | null = null

  for (let emitted = 0; emitted < pieces.length; emitted += 1) {
    let best = -1
    let bestDistance = Number.POSITIVE_INFINITY
    for (let candidate = 0; candidate < pieces.length; candidate += 1) {
      if (used[candidate] === 1) continue
      if (simPos === null) { best = candidate; break }
      for (const point of pieces[candidate].points) {
        const distance = (point.x - simPos.x) ** 2 + (point.y - simPos.y) ** 2 + (point.z - simPos.z) ** 2
        if (distance < bestDistance) { bestDistance = distance; best = candidate }
      }
    }
    if (best < 0) break
    used[best] = 1
    const presented = presentToCutter(pieces[best], simPos)
    orderedByTravel.push(presented)
    simPos = presented.closed
      ? presented.points[0]
      : presented.points[presented.points.length - 1]
  }

  if (!uphillOrdered) return orderedByTravel

  const canKeepDownBetween = (from: ToolpathPoint, entry: ToolpathPoint): boolean => {
    const dist = Math.hypot(entry.x - from.x, entry.y - from.y)
    if (dist > linkMaxDistance) return false
    return liftedLink(from, entry) !== null || safeLinkCheck(from, entry)
  }

  const chains: LiftedContour[][] = []
  let currentChain: LiftedContour[] = []
  let chainEndPos: ToolpathPoint | null = null
  for (const presented of orderedByTravel) {
    const entry = presented.points[0]
    if (chainEndPos !== null && !canKeepDownBetween(chainEndPos, entry)) {
      if (currentChain.length > 0) chains.push(currentChain)
      currentChain = [presented]
    } else {
      currentChain.push(presented)
    }
    chainEndPos = presented.closed
      ? presented.points[0]
      : presented.points[presented.points.length - 1]
  }
  if (currentChain.length > 0) chains.push(currentChain)

  const reverseThreshold = Math.max(cellSize, spacing * 0.25)
  const tryOrientChainBottomToTop = (chain: LiftedContour[]): LiftedContour[] => {
    if (chain.length <= 1) return chain
    const firstZ = contourMeanZ(chain[0].points, chain[0].closed)
    const lastZ = contourMeanZ(chain[chain.length - 1].points, chain[chain.length - 1].closed)
    if (!(firstZ - lastZ > reverseThreshold) || !chain.every((piece) => piece.closed)) {
      return chain.map((piece) => ({ ...piece, keepOrientation: true }))
    }
    const reversed: LiftedContour[] = []
    let pos: ToolpathPoint | null = null
    for (let i = chain.length - 1; i >= 0; i -= 1) {
      const candidate = presentToCutter({ points: chain[i].points, closed: chain[i].closed }, pos)
      if (pos !== null && !canKeepDownBetween(pos, candidate.points[0])) {
        return chain.map((piece) => ({ ...piece, keepOrientation: true }))
      }
      reversed.push({ ...candidate, keepOrientation: true })
      pos = candidate.points[0]
    }
    return reversed
  }

  const orderedChains = chains.map((chain, chainIdx) => {
    const arranged = tryOrientChainBottomToTop(chain)
    let minMeanZ = Number.POSITIVE_INFINITY
    for (const p of arranged) {
      const mz = contourMeanZ(p.points, p.closed)
      if (mz < minMeanZ) minMeanZ = mz
    }
    return { chain: arranged, minMeanZ, chainIdx }
  })

  if (orderedChains.length > 1) {
    orderedChains.sort((a, b) => {
      const dz = a.minMeanZ - b.minMeanZ
      if (Math.abs(dz) > 1e-7) return dz
      return a.chainIdx - b.chainIdx
    })
  }

  const result: LiftedContour[] = []
  for (const entry of orderedChains) {
    appendAll(result, entry.chain)
  }
  return result
}

export interface ConstantScallopWorkerSetup {
  readonly heightMap: HeightMap
  readonly positions: Float32Array
  readonly index: Uint32Array
  readonly tool: NormalizedTool
  readonly axialLeave: number
  readonly domain: ClipperPath[]
  readonly floor: SurfaceFloorConstraintContext
  readonly retainedBands: readonly RetainedMaterialBand[] | null
}

export interface ConstantScallopContourJob {
  readonly contours: ReadonlyArray<PlannedContour>
}

export interface ConstantScallopContourResult {
  readonly pieces: Array<{ readonly points: ToolpathPoint[]; readonly closed: boolean }>
  readonly shankClearanceHit: boolean
}

export interface ConstantScallopParallelContext {
  readonly surfaceBatchPool?: SurfaceComputePoolProvider
  readonly floorContext: SurfaceFloorConstraintContext
  readonly retainedBands: readonly RetainedMaterialBand[] | null
  readonly contextKey?: string
  readonly signal?: AbortSignal
}

function liftAndClipContours(
  contours: readonly PlannedContour[],
  domainCheck: SurfaceDomainCheck,
  heightMap: HeightMap,
  tool: NormalizedTool,
  axialLeave: number,
  minCutZAtPoint: (point: Point) => number,
  hasMachinableSurface: (point: Point, liftedSurfaceZ: number) => boolean,
  retainedCheck: RetainedMaterialCheck | null,
  support: ExactCutterSupport | null,
  onShankClearance: () => void,
): LiftedContour[] {
  const pieces: LiftedContour[] = []
  for (const contour of contours) {
    const dense = { ...contour, points: densify(contour.points, contour.closed, heightMap.cellSize) }
    for (const fragment of splitByDomain(dense, domainCheck)) {
      const lifted = liftFragment(
        fragment,
        heightMap,
        tool,
        axialLeave,
        minCutZAtPoint,
        hasMachinableSurface,
        support,
        onShankClearance,
      )
      // Break a pass where the cutter body would enter retained 2.5D material
      // (issue #773). The distance field knows nothing of it, so a level set
      // runs straight up to a pocket wall; this is where it stops.
      for (const piece of lifted) {
        appendAll(pieces, retainedCheck === null
          ? [piece]
          : retainedCheck.splitPolyline(piece.points, piece.closed, (point) => point.z, (x, y, z) => ({ x, y, z })))
      }
    }
  }
  return pieces
}

export function createConstantScallopKernelInstance(
  setup: ConstantScallopWorkerSetup,
): ComputeKernelInstance<ConstantScallopContourJob, ConstantScallopContourResult> {
  const domainCheck = createSurfaceDomainCheck(setup.domain)
  const { support, floorPredicates, retainedCheck } = createSurfaceSupportAndFloor({
    heightMap: setup.heightMap,
    positions: setup.positions,
    index: setup.index,
    tool: setup.tool,
    axialLeave: setup.axialLeave,
    floor: setup.floor,
    retainedBands: setup.retainedBands,
  })
  return {
    run(jobs) {
      return jobs.map((job) => {
        let shankClearanceHit = false
        const pieces = liftAndClipContours(
          job.payload.contours,
          domainCheck,
          setup.heightMap,
          setup.tool,
          setup.axialLeave,
          floorPredicates.minCutZAtPoint,
          floorPredicates.hasMachinableSurface,
          retainedCheck,
          support,
          () => {
            shankClearanceHit = true
          },
        )
        return {
          jobIndex: job.jobIndex,
          payload: { pieces, shankClearanceHit },
        }
      })
    },
  }
}

interface PreparedConstantScallopEmission {
  readonly domainCheck: SurfaceDomainCheck
  readonly support: ExactCutterSupport | null
  readonly safeLinkCheck: (from: ToolpathPoint, to: ToolpathPoint) => boolean
  readonly linkMaxDistance: number
  readonly liftedLink: (from: ToolpathPoint, to: ToolpathPoint) => ToolpathPoint[] | null
  readonly directedContours: PlannedContour[]
  readonly uphillOrdered: boolean
}

function prepareConstantScallopEmission(
  contours: PlannedContour[],
  domain: ClipperPath[],
  heightMap: HeightMap,
  tool: NormalizedTool,
  operation: Operation,
  safeZ: number,
  spacing: number,
  minCutZAtPoint: (point: Point) => number,
  retainedCheck: RetainedMaterialCheck | null,
  support: ExactCutterSupport | null,
): PreparedConstantScallopEmission {
  const domainCheck = createSurfaceDomainCheck(domain)
  const axialLeave = Math.max(0, operation.stockToLeaveAxial)
  const safeLinkCheck = buildLinkCheck(
    heightMap,
    tool,
    axialLeave,
    domainCheck.linkInside,
    retainedCheck,
    support,
    minCutZAtPoint,
  )
  const linkMaxDistance = spacing * LINK_REACH_IN_SPACINGS
  const liftedLink = buildLiftedLink({
    surfaceTipZ: (x, y) => {
      const mapped = smoothToolTipZAt(x, y, heightMap, tool)
      const surfaceZ = support ? support.tipZAt(x, y, mapped) : mapped
      if (!Number.isFinite(surfaceZ)) return surfaceZ
      return Math.max(surfaceZ + axialLeave, minCutZAtPoint({ x, y }))
    },
    spacing: heightMap.cellSize / 2,
    linkInside: domainCheck.linkInside,
    retainedCheck,
    safeZ,
    maxDistance: linkMaxDistance,
    heightMap,
    tool,
    axialLeave,
    support,
    minCutZAtPoint,
  })
  return {
    domainCheck,
    support,
    safeLinkCheck,
    linkMaxDistance,
    liftedLink,
    directedContours: applyDirection(contours, operation.cutDirection),
    uphillOrdered: isUphillFinishTool(tool),
  }
}

function emitOrderedConstantScallopPieces(
  pieces: LiftedContour[],
  emission: PreparedConstantScallopEmission,
  heightMap: HeightMap,
  safeZ: number,
  spacing: number,
): { moves: ToolpathMove[]; stepLevels: Set<number> } {
  const moves: ToolpathMove[] = []
  const stepLevels = new Set<number>()
  const orderedPieces = orderPiecesForTravel(
    pieces,
    emission.uphillOrdered,
    spacing,
    heightMap.cellSize,
    emission.linkMaxDistance,
    emission.liftedLink,
    emission.safeLinkCheck,
  )

  let position: ToolpathPoint | null = null
  for (const lifted of orderedPieces) {
    const presented = presentToCutter(lifted, position)
    const entry = presented.points[0]
    // A link kept down follows the surface rather than cutting the chord
    // over a crest between two passes (issue #1295); it ends on the entry, so
    // the transition below has nothing left to travel.
    if (position && position.z < safeZ) {
      const liftedLinkPoints = emission.liftedLink(position, entry)
      if (liftedLinkPoints) {
        appendAll(moves, liftedLinkMoves(liftedLinkPoints))
        position = liftedLinkPoints[liftedLinkPoints.length - 1]
      }
    }
    // `transitionToCutEntry`'s same-XY shortcut bypasses its own link
    // check, so an unsafe link from a position still down in the cut has to
    // be retracted here first — the same guard the parallel strategy uses.
    if (position && position.z < safeZ && !emission.safeLinkCheck(position, entry)) {
      position = retractToSafe(moves, position, safeZ)
    }
    position = transitionToCutEntry(moves, position, entry, safeZ, emission.linkMaxDistance, emission.safeLinkCheck)
    appendAll(moves, toCutMoves(presented))
    for (const point of presented.points) stepLevels.add(point.z)
    // Deliberately no retract: the cutter stays down and the next
    // transition decides. `generateFinishSurfaceToolpath` retracts once at
    // the end of the operation. A closed loop ends where it started, so the
    // position left behind is its entry point.
    position = presented.closed
      ? presented.points[0]
      : presented.points[presented.points.length - 1]
  }
  return { moves, stepLevels }
}

function resolveDomain(
  project: Project,
  operation: Operation,
  modelFeatures: SketchFeature[],
  regionFeatures: SketchFeature[],
  tool: NormalizedTool,
  heightMap: HeightMap,
  warnings: ToolpathWarning[],
  restDomainPaths: ClipperPath[] | null = null,
): ClipperPath[] {
  const silhouette = modelFeatures.length === 1
    ? modelSilhouettePathsForFinishSurface(modelFeatures[0])
    : unionClipperPaths(modelFeatures.flatMap((feature) => modelSilhouettePathsForFinishSurface(feature)))
  const regionMask = restDomainPaths ? null : buildRegionMask(regionFeatures)
  const centreInset = tool.radius + Math.max(0, operation.stockToLeaveRadial ?? 0)
  let domain = restDomainPaths
    ? intersectClipperPaths(silhouette, restDomainPaths)
    : resolveRegionDomainCentre(silhouette, regionMask, centreInset)
  const slope = buildSurfaceSlopeDomain(
    operation,
    heightMap,
    (x, y) => safeToolTipZAt(x, y, heightMap, tool),
    warnings,
    tool,
  )
  if (slope !== null) domain = intersectSurfaceSlopeDomain(domain, slope)
  // Name the clamps that actually ate into this operation, the same way the 2D
  // generators do. Avoiding a clamp without saying so leaves an unexplained bare
  // patch on the finished surface (issue #458).
  appendClampBlockedWarnings(
    warnings,
    clampsBlockingArea(project, domain, { expansion: tool.radius }),
  )
  const protectedPaths = buildProtectedFootprintPaths(project, {
    targetFeatureIds: new Set(operation.target.source === 'features' ? operation.target.featureIds : []),
    featureExpansion: centreInset,
    clampExpansion: tool.radius,
    includeTabs: false,
    machiningEnvelopePaths: silhouette,
  })
  return differenceClipperPaths(domain, protectedPaths)
}

function prepareConstantScallopContext(
  project: Project,
  operation: Operation,
  modelFeatures: SketchFeature[],
  regionFeatures: SketchFeature[],
  tool: NormalizedTool,
  surface: FinishModelSurface,
  safeZ: number,
  minCutZAtPoint: (point: Point) => number,
  warnings: ToolpathWarning[],
  retainedCheck: RetainedMaterialCheck | null,
  restDomainPaths: ClipperPath[] | null,
): {
  readonly empty: boolean
  readonly spacing?: number
  readonly heightMap?: HeightMap
  readonly domain?: ClipperPath[]
  readonly support?: ExactCutterSupport | null
  readonly emission?: PreparedConstantScallopEmission
} {
  const stepoverRatio = operation.stepover ?? 0.5
  const tipRadius = effectiveToolTipRadius(tool)
  const spacing = finishScallopSpacing(operation, tool) ?? stepoverRatio * (2 * tipRadius)
  if (!(spacing > 0) || !Number.isFinite(spacing)) {
    warnings.push({ code: 'stepoverRatioRange' })
    return { empty: true }
  }
  // Every target model, as one surface (issue #934).
  const { positions: transformedPos, index } = surface.mesh
  const cacheHost = surface.mesh as FinishSurfaceParallelCacheHost
  const bounds = computeXYBounds(transformedPos)
  const requestedCellSize = Math.max(1e-6, Math.min(tipRadius / 5, spacing))
  const cellSize = chooseHeightMapCellSize(bounds, requestedCellSize, warnings)
  if (cellSize > spacing + 1e-9) {
    warnings.push({
      code: 'constantScallopResolutionTooCoarse',
      params: { spacing: spacing.toFixed(4), cellSize: cellSize.toFixed(4) },
    })
    return { empty: true }
  }
  const heightMap = getCachedHeightMap(cacheHost, transformedPos, index, bounds, cellSize)
  const domain = resolveDomain(project, operation, modelFeatures, regionFeatures, tool, heightMap, warnings, restDomainPaths)
  if (domain.length === 0) {
    if (!warnings.some((warning) => warning.code === 'finishSlopeEmpty')) {
      warnings.push({ code: 'constantScallopEmpty' })
    }
    return { empty: true }
  }
  const grid = buildCutterLocationGrid(heightMap, domain, tool, Math.max(0, operation.stockToLeaveAxial))
  const scallopSpacing = finishScallopSpacing(operation, tool)
  const adaptiveScallopActive = hasConfiguredFinishScallopHeight(operation) && scallopSpacing !== null
  let field = null
  let contourSpacing = spacing
  if (grid) {
    if (adaptiveScallopActive && operation.finishScallopHeight !== undefined) {
      const curvatureField = buildSurfaceCurvatureField(heightMap, tipRadius)
      const sFlat = spacing
      const sMin = Math.max(2 * cellSize, 0.06 * tipRadius)
      const sMax = Math.min(0.90 * tipRadius, 3.0 * sFlat)
      const localSpacing = new Float64Array(grid.valid.length)
      const boundsSpec = { sFlat, sMin, sMax }
      for (let i = 0; i < grid.valid.length; i += 1) {
        if (grid.valid[i] === 0) {
          localSpacing[i] = sFlat
          continue
        }
        const kappa = curvatureField.kappa1[i]
        const sSurface = adaptiveScallopSpacing(operation.finishScallopHeight, tipRadius, 1.0, kappa, boundsSpec)
        // `grid.cutterLocationZ` is the offset surface traced by the cutter
        // tip (`r_tip` inward on concave features), so converting surface
        // arc-length `sSurface` to cutter-location distance scales concave
        // spacing by `1 + r_tip * kappa` (clamped to `[sMin, sMax]`).
        const offsetScale = kappa < 0 ? Math.max(0.25, 1 + tipRadius * kappa) : 1
        localSpacing[i] = Math.min(sMax, Math.max(sMin, sSurface * offsetScale))
      }
      field = buildGeodesicDistanceField(grid, { localSpacing })
      contourSpacing = 1
    } else {
      field = buildGeodesicDistanceField(grid)
    }
  }
  if (!field) {
    warnings.push({ code: 'constantScallopEmpty' })
    return { empty: true }
  }
  const contours = planContours(
    domain,
    extractConstantDistanceContours(field, contourSpacing, adaptiveScallopActive ? { fillMedialGaps: true } : undefined),
  )
  const support = buildExactCutterSupport(surface.mesh, heightMap, tool)
  const emission = prepareConstantScallopEmission(
    contours,
    domain,
    heightMap,
    tool,
    operation,
    safeZ,
    spacing,
    minCutZAtPoint,
    retainedCheck,
    support,
  )
  return { empty: false, spacing, heightMap, domain, support, emission }
}

function buildConstantScallopContourJobs(
  directedContours: readonly PlannedContour[],
): ComputeJob<ConstantScallopContourJob>[] {
  return createChunkedSurfaceJobs(directedContours, 24, (contours) => ({ contours }))
}

function foldConstantScallopResults(
  results: readonly ComputeJobResult<ConstantScallopContourResult>[],
  warnings: ToolpathWarning[],
): LiftedContour[] {
  const pieces: LiftedContour[] = []
  let shankClearanceHit = false
  for (let i = 0; i < results.length; i += 1) {
    const payload = results[i].payload
    appendAll(pieces, payload.pieces)
    if (payload.shankClearanceHit) shankClearanceHit = true
  }
  if (shankClearanceHit) {
    warnings.push({ code: 'taperedBallShankClearance' })
  }
  return pieces
}

export function generateFinishSurfaceConstantScallop(
  project: Project,
  operation: Operation,
  modelFeatures: SketchFeature[],
  regionFeatures: SketchFeature[],
  tool: NormalizedTool,
  surface: FinishModelSurface,
  safeZ: number,
  minCutZAtPoint: (point: Point) => number,
  hasMachinableSurface: (point: Point, liftedSurfaceZ: number) => boolean,
  warnings: ToolpathWarning[],
  retainedCheck: RetainedMaterialCheck | null = null,
  restDomainPaths: ClipperPath[] | null = null,
): { moves: ToolpathMove[]; stepLevels: Set<number> } {
  const prepared = prepareConstantScallopContext(
    project,
    operation,
    modelFeatures,
    regionFeatures,
    tool,
    surface,
    safeZ,
    minCutZAtPoint,
    warnings,
    retainedCheck,
    restDomainPaths,
  )
  if (prepared.empty || !prepared.emission || !prepared.heightMap || prepared.spacing === undefined) {
    return { moves: [], stepLevels: new Set() }
  }
  let shankClearanceHit = false
  const pieces = liftAndClipContours(
    prepared.emission.directedContours,
    prepared.emission.domainCheck,
    prepared.heightMap,
    tool,
    Math.max(0, operation.stockToLeaveAxial),
    minCutZAtPoint,
    hasMachinableSurface,
    retainedCheck,
    prepared.support ?? null,
    () => { shankClearanceHit = true },
  )
  if (shankClearanceHit) {
    warnings.push({ code: 'taperedBallShankClearance' })
  }
  return emitOrderedConstantScallopPieces(pieces, prepared.emission, prepared.heightMap, safeZ, prepared.spacing)
}

export async function generateFinishSurfaceConstantScallopAsync(
  project: Project,
  operation: Operation,
  modelFeatures: SketchFeature[],
  regionFeatures: SketchFeature[],
  tool: NormalizedTool,
  surface: FinishModelSurface,
  safeZ: number,
  minCutZAtPoint: (point: Point) => number,
  hasMachinableSurface: (point: Point, liftedSurfaceZ: number) => boolean,
  warnings: ToolpathWarning[],
  retainedCheck: RetainedMaterialCheck | null = null,
  restDomainPaths: ClipperPath[] | null = null,
  parallelContext?: ConstantScallopParallelContext,
): Promise<{ moves: ToolpathMove[]; stepLevels: Set<number> }> {
  if (!parallelContext?.surfaceBatchPool) {
    return generateFinishSurfaceConstantScallop(
      project,
      operation,
      modelFeatures,
      regionFeatures,
      tool,
      surface,
      safeZ,
      minCutZAtPoint,
      hasMachinableSurface,
      warnings,
      retainedCheck,
      restDomainPaths,
    )
  }
  const prepared = prepareConstantScallopContext(
    project,
    operation,
    modelFeatures,
    regionFeatures,
    tool,
    surface,
    safeZ,
    minCutZAtPoint,
    warnings,
    retainedCheck,
    restDomainPaths,
  )
  if (prepared.empty || !prepared.emission || !prepared.heightMap || !prepared.domain || prepared.spacing === undefined) {
    return { moves: [], stepLevels: new Set() }
  }
  const jobs = buildConstantScallopContourJobs(prepared.emission.directedContours)
  const axialLeave = Math.max(0, operation.stockToLeaveAxial)
  const setup: ConstantScallopWorkerSetup = {
    heightMap: prepared.heightMap,
    positions: surface.mesh.positions,
    index: surface.mesh.index,
    tool,
    axialLeave,
    domain: prepared.domain,
    floor: parallelContext.floorContext,
    retainedBands: parallelContext.retainedBands,
  }
  const meshFp = exactMeshBufferFingerprint(surface.mesh.positions, surface.mesh.index)
  const hmFp = fingerprintHeightMap(prepared.heightMap)
  const domainState = createHash64()
  mixU32Hash(domainState, prepared.domain.length)
  for (let p = 0; p < prepared.domain.length; p += 1) {
    const path = prepared.domain[p]
    mixU32Hash(domainState, path.length, p)
    for (let i = 0; i < path.length; i += 1) {
      mixFloat64Hash(domainState, path[i].X)
      mixFloat64Hash(domainState, path[i].Y)
    }
  }
  const extraKey = JSON.stringify({
    axialLeave,
    domain: formatHash64(domainState),
    floor: parallelContext.floorContext,
    retainedBands: parallelContext.retainedBands,
  })
  const contextKey = `cs:${parallelContext.contextKey ?? 'default'}:${meshFp}:${hmFp}:${formatSurfaceToolSignature(tool)}:${extraKey}`
  const results = await runSurfaceKernelBatch(
    parallelContext.surfaceBatchPool,
    SURFACE_KERNEL_IDS.constantScallopContours,
    setup,
    jobs,
    createConstantScallopKernelInstance,
    { contextKey, signal: parallelContext.signal },
  )
  const pieces = foldConstantScallopResults(results, warnings)
  return emitOrderedConstantScallopPieces(pieces, prepared.emission, prepared.heightMap, safeZ, prepared.spacing)
}
