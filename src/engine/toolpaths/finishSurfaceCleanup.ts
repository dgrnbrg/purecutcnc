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

import type { Operation, Point, Project } from '../../types/project'
import type { PocketToolpathResult, ResolvedPocketRegion, ToolpathBounds, ToolpathMove, ToolpathPoint } from './types'
import { DEFAULT_CLIPPER_SCALE, applyContourDirection, normalizeWinding, toClipperPath } from './geometry'
import {
  applyLevelFeed,
  buildContourLoops,
  buildInsetRegions,
  buildPocketParallelSegments,
  contourStartPoint,
  cutSeedLeftoverExcursions,
  executeDifference,
  orderClosedContoursGreedy,
  orderOpenSegmentsGreedy,
  polyTreeToRegions,
  resolveSlotFeedScale,
  retractToSafe,
  rotateContourToNearestEntry,
  spliceTangentSLink,
  toClosedCutMoves,
  toOpenCutMoves,
  transitionToCutEntry,
  updateBounds,
  SLOT_FEED_ADJACENCY_FACTOR,
  SLOT_FEED_ENGAGEMENT_FACTOR,
  SLOT_FEED_OWN_TRAIL_FACTOR,
} from './pocket'
import { cornerSmoothingRadius, smoothClosedContours } from './offsetSmoothing'
import {
  planSeedCircles,
  seedBaselineIsland,
  seedCircleContours,
  seedStartRadius,
  type SeedCirclePlan,
} from './seedClearing'
import { planSeedLeftovers, type SeedLeftoverExcursion } from './seedLeftover'
import { areaCoverage, effectivePocketPattern, usesTangentLinks } from './pocketPatterns'
import { pocketTangentLinkOptions } from './tangentLink'
import { EngagementTelemetryAccumulator, nominalEngagement } from './engagement'
import {
  calculateClipperArea,
  differenceClipperPaths,
  featureFootprintPaths,
  intersectClipperPaths,
  relatedSubtractFeatures,
  relatedIntersectingAddFeatures,
  unionClipperPaths,
} from './modelProtection'
import { splitFeatureTargets } from './regions'
import {
  clipperPolyRegionsToResolvedPocketRegions,
  collectPocketRegionContours,
  resolve3DSurfaceStepdown,
  resolve3DSurfaceStepdownAsync,
} from './surfaceStepdown3d'
import {
  CLIPPER_WASM_CLIP_TYPE,
  CLIPPER_WASM_JOIN_TYPE,
  booleanOpPolyTree,
  differencePathsWasm,
  intersectPathsWasm,
  pointInPathsWasm,
  runInsetRingLoopWasm,
  unionPathsWasm,
  type ClipperPolyRegion,
} from '../clipperWasm'
import type { Resolved3DSurfaceLevel } from './surfaceStepdown3d'
import { restoreCurveChords, serializeCurveChords, type SerializedCurveChord } from './curveChordEvidence'
import type { ClipperPath } from './types'
import { appendAll } from './appendAll'
import type { ComputeJob, ComputeKernelInstance } from '../computePool/protocol'
import {
  SURFACE_KERNEL_IDS,
  runSurfaceKernelBatch,
  type SurfaceComputePoolProvider,
} from './surfaceParallelKernels'

const KEY_SCALE = 1_000
const CLEANUP_SAMPLE_LEVEL_COUNT = 32
const WALL_COLUMN_OVERLAP_THRESHOLD = 0.5
const WALL_PROBE_EPSILON = 1e-3

interface CleanupWallPath {
  z: number
  points: Point[]
  closed: boolean
  path: ReturnType<typeof contourPath> | null
  area: number
  bbox: {
    minX: number
    maxX: number
    minY: number
    maxY: number
  }
}

interface CleanupWallColumn {
  deepest: CleanupWallPath
}

interface CleanupFloorOffsetPasses {
  contours: Point[][]
  segments: Point[][]
}

interface CleanupLevelContext {
  targetFootprintPaths: ClipperPath[]
}

function resolveCleanupSamplingStepdown(modelTopZ: number, effectiveBottom: number): number {
  const machinableHeight = Math.max(modelTopZ - effectiveBottom, 0)
  return Math.max(machinableHeight / CLEANUP_SAMPLE_LEVEL_COUNT, 1 / DEFAULT_CLIPPER_SCALE)
}

function roundedKey(value: number): string {
  return (Math.round(value * KEY_SCALE) / KEY_SCALE).toFixed(3)
}

function trimClosedLoop(points: Point[]): Point[] {
  if (points.length > 1) {
    const first = points[0]
    const last = points[points.length - 1]
    if (Math.abs(first.x - last.x) <= 1e-9 && Math.abs(first.y - last.y) <= 1e-9) {
      return points.slice(0, -1)
    }
  }
  return points
}

function bestRotatedKey(keys: string[]): string {
  if (keys.length === 0) {
    return ''
  }

  let best = ''
  for (let start = 0; start < keys.length; start += 1) {
    const rotated = keys.slice(start).concat(keys.slice(0, start)).join('|')
    if (best === '' || rotated < best) {
      best = rotated
    }
  }
  return best
}

function contourKey(points: Point[]): string {
  const trimmed = trimClosedLoop(points)
  const keys = trimmed.map((point) => `${roundedKey(point.x)},${roundedKey(point.y)}`)
  const forward = bestRotatedKey(keys)
  const reversed = bestRotatedKey([...keys].reverse())
  return forward < reversed ? forward : reversed
}

function openPathKey(points: Point[]): string {
  const trimmed = trimClosedLoop(points)
  const keys = trimmed.map((point) => `${roundedKey(point.x)},${roundedKey(point.y)}`)
  const forward = keys.join('|')
  const reversed = [...keys].reverse().join('|')
  return forward < reversed ? forward : reversed
}

function pathKey(points: Point[], closed: boolean): string {
  return closed ? contourKey(points) : openPathKey(points)
}

function segmentKey(from: Point, to: Point): string {
  const forward = `${roundedKey(from.x)},${roundedKey(from.y)}|${roundedKey(to.x)},${roundedKey(to.y)}`
  const reverse = `${roundedKey(to.x)},${roundedKey(to.y)}|${roundedKey(from.x)},${roundedKey(from.y)}`
  return forward < reverse ? forward : reverse
}

function contourPath(points: Point[]) {
  return toClipperPath(normalizeWinding(trimClosedLoop(points), false), DEFAULT_CLIPPER_SCALE)
}

function cleanupUnion(paths: ClipperPath[]): ClipperPath[] {
  return serializeCurveChords(paths).length > 0 ? unionClipperPaths(paths) : unionPathsWasm(paths)
}

function cleanupDifference(subject: ClipperPath[], clip: ClipperPath[]): ClipperPath[] {
  return serializeCurveChords(subject).length > 0 || serializeCurveChords(clip).length > 0
    ? differenceClipperPaths(subject, clip)
    : differencePathsWasm(subject, clip)
}

function cleanupIntersect(subject: ClipperPath[], clip: ClipperPath[]): ClipperPath[] {
  return serializeCurveChords(subject).length > 0 || serializeCurveChords(clip).length > 0
    ? intersectClipperPaths(subject, clip)
    : intersectPathsWasm(subject, clip)
}

function regionAreaPaths(region: ResolvedPocketRegion) {
  return cleanupDifference(
    [contourPath(region.outer)],
    region.islands.map((island) => contourPath(island)),
  )
}

function contourOverlapScore(left: CleanupWallPath, right: CleanupWallPath): number {
  let areaScore = 0
  if (left.path && right.path && left.area > 1e-6 && right.area > 1e-6) {
    const intersectionArea = Math.abs(calculateClipperArea(
      cleanupIntersect([left.path], [right.path]),
    ))
    if (intersectionArea > 1e-6) {
      const unionArea = left.area + right.area - intersectionArea
      areaScore = unionArea > 1e-6 ? intersectionArea / unionArea : 0
    }
  }

  const intersectionWidth = Math.max(0, Math.min(left.bbox.maxX, right.bbox.maxX) - Math.max(left.bbox.minX, right.bbox.minX))
  const intersectionHeight = Math.max(0, Math.min(left.bbox.maxY, right.bbox.maxY) - Math.max(left.bbox.minY, right.bbox.minY))
  const intersectionArea = intersectionWidth * intersectionHeight
  const leftBBoxArea = Math.max(0, left.bbox.maxX - left.bbox.minX) * Math.max(0, left.bbox.maxY - left.bbox.minY)
  const rightBBoxArea = Math.max(0, right.bbox.maxX - right.bbox.minX) * Math.max(0, right.bbox.maxY - right.bbox.minY)
  const bboxUnionArea = leftBBoxArea + rightBBoxArea - intersectionArea
  const bboxScore = bboxUnionArea > 1e-9 ? intersectionArea / bboxUnionArea : 0

  return Math.max(areaScore, bboxScore)
}

function pushMapArrayValue<T>(map: Map<number, T[]>, z: number, value: T): void {
  const existing = map.get(z)
  if (existing) {
    existing.push(value)
    return
  }
  map.set(z, [value])
}

function regionIntersectsTargetFootprint(
  region: ResolvedPocketRegion,
  targetFootprintPaths: ClipperPath[],
): boolean {
  if (targetFootprintPaths.length === 0) {
    return false
  }
  const intersection = cleanupIntersect(regionAreaPaths(region), targetFootprintPaths)
  return Math.abs(calculateClipperArea(intersection)) > 1e-6
}

function contourBBox(points: Point[]) {
  const xs = points.map((point) => point.x)
  const ys = points.map((point) => point.y)
  return {
    minX: Math.min(...xs),
    maxX: Math.max(...xs),
    minY: Math.min(...ys),
    maxY: Math.max(...ys),
  }
}

function simplifyOpenPath(points: Point[]): Point[] {
  if (points.length <= 2) {
    return points
  }

  const simplified = [points[0]]
  for (let index = 1; index < points.length; index += 1) {
    const point = points[index]
    const previous = simplified[simplified.length - 1]
    if (Math.abs(previous.x - point.x) <= 1e-9 && Math.abs(previous.y - point.y) <= 1e-9) {
      continue
    }
    simplified.push(point)
  }
  return simplified
}

function extractPathsFromMask(trimmed: Point[], selected: boolean[]): Array<{ points: Point[]; closed: boolean }> {
  if (trimmed.length < 2 || selected.length !== trimmed.length) {
    return []
  }

  if (selected.every(Boolean) && trimmed.length >= 3) {
    return [{ points: trimmed, closed: true }]
  }

  const firstGapIndex = selected.findIndex((keep) => !keep)
  if (firstGapIndex === -1) {
    return []
  }

  const extracted: Array<{ points: Point[]; closed: boolean }> = []
  let current: Point[] = []

  for (let offset = 1; offset <= trimmed.length; offset += 1) {
    const segmentIndex = (firstGapIndex + offset) % trimmed.length
    if (selected[segmentIndex]) {
      if (current.length === 0) {
        current.push(trimmed[segmentIndex])
      }
      current.push(trimmed[(segmentIndex + 1) % trimmed.length])
      continue
    }

    const simplified = simplifyOpenPath(current)
    if (simplified.length >= 2) {
      extracted.push({ points: simplified, closed: false })
    }
    current = []
  }

  return extracted
}

function classifyTargetSide(
  from: Point,
  to: Point,
  targetFootprintPaths: ClipperPath[],
  probeDistance: number,
): 'left' | 'right' | 'none' | 'both' {
  const dx = to.x - from.x
  const dy = to.y - from.y
  const length = Math.hypot(dx, dy)
  if (length <= 1e-9 || targetFootprintPaths.length === 0) {
    return 'none'
  }

  const midpoint = {
    x: (from.x + to.x) * 0.5,
    y: (from.y + to.y) * 0.5,
  }
  const leftNormal = { x: -dy / length, y: dx / length }
  const rightNormal = { x: dy / length, y: -dx / length }
  const leftProbe = {
    x: midpoint.x + leftNormal.x * probeDistance,
    y: midpoint.y + leftNormal.y * probeDistance,
  }
  const rightProbe = {
    x: midpoint.x + rightNormal.x * probeDistance,
    y: midpoint.y + rightNormal.y * probeDistance,
  }
  const leftInside = pointInPathsWasm(
    targetFootprintPaths,
    Math.round(leftProbe.x * DEFAULT_CLIPPER_SCALE),
    Math.round(leftProbe.y * DEFAULT_CLIPPER_SCALE),
  )
  const rightInside = pointInPathsWasm(
    targetFootprintPaths,
    Math.round(rightProbe.x * DEFAULT_CLIPPER_SCALE),
    Math.round(rightProbe.y * DEFAULT_CLIPPER_SCALE),
  )

  if (leftInside && rightInside) return 'both'
  if (leftInside) return 'left'
  if (rightInside) return 'right'
  return 'none'
}

function extractTargetFacingPaths(
  contour: Point[],
  targetFootprintPaths: ClipperPath[],
  probeDistance: number,
): Array<{ points: Point[]; closed: boolean }> {
  const trimmed = trimClosedLoop(contour)
  if (trimmed.length < 2) {
    return []
  }

  const segmentSides = trimmed.map((point, index) => {
    const next = trimmed[(index + 1) % trimmed.length]
    return classifyTargetSide(point, next, targetFootprintPaths, probeDistance)
  })

  const leftCount = segmentSides.filter((side) => side === 'left').length
  const rightCount = segmentSides.filter((side) => side === 'right').length
  const bothCount = segmentSides.filter((side) => side === 'both').length

  if (leftCount === 0 && rightCount === 0) {
    return bothCount > 0 && trimmed.length >= 3
      ? [{ points: trimmed, closed: true }]
      : []
  }

  const extracted = new Map<string, { points: Point[]; closed: boolean }>()
  const selectedMasks = leftCount === rightCount
    ? [
      segmentSides.map((side) => side === 'left' || side === 'both'),
      segmentSides.map((side) => side === 'right' || side === 'both'),
    ]
    : [segmentSides.map((side) => side === (leftCount > rightCount ? 'left' : 'right') || side === 'both')]

  for (const selected of selectedMasks) {
    for (const path of extractPathsFromMask(trimmed, selected)) {
      extracted.set(pathKey(path.points, path.closed), path)
    }
  }

  return [...extracted.values()]
}

function splitContourBySuppressedSegments(
  contour: Point[],
  suppressedSegments: ReadonlySet<string>,
): Array<{ points: Point[]; closed: boolean }> {
  const trimmed = trimClosedLoop(contour)
  if (trimmed.length < 2) {
    return []
  }

  if (suppressedSegments.size === 0) {
    return trimmed.length >= 3 ? [{ points: trimmed, closed: true }] : []
  }

  const selected = trimmed.map((point, index) => {
    const next = trimmed[(index + 1) % trimmed.length]
    return !suppressedSegments.has(segmentKey(point, next))
  })

  return extractPathsFromMask(trimmed, selected)
}

/**
 * Build the floor passes for one region, plus whatever seed clearing has
 * already emptied inside it.
 *
 * `seedIslands` is the insertion point for seeded circles (issue #609). The
 * builder below already understands an island as "offset around this, never cut
 * it", so a seed stack's virtual island needs no new traversal — but it is an
 * exclusion, not a lap, so it is added only to what the inset recursion sees.
 * The depth-0 boundary contours still come from the region's own outer and
 * islands, which is what keeps the suppressed-wall-segment contract intact: the
 * set of contours suppression is applied to is byte-for-byte the unseeded one.
 * (This mirrors `pocket.ts`, which builds the seeded tree and then restores the
 * root's original island list for the same reason.)
 */
interface CleanupFloorRegion {
  region: ResolvedPocketRegion
  seedIslands: Point[][]
}

function buildCleanupFloorOffsetPasses(
  regions: readonly CleanupFloorRegion[],
  stepoverDistance: number,
  suppressedBoundarySegments: ReadonlySet<string>,
): CleanupFloorOffsetPasses {
  const uniqueContours = new Map<string, Point[]>()
  const uniqueSegments = new Map<string, Point[]>()

  const pushPass = (pass: { points: Point[]; closed: boolean }): void => {
    const key = pathKey(pass.points, pass.closed)
    if (pass.closed) {
      if (!uniqueContours.has(key)) {
        uniqueContours.set(key, pass.points)
      }
      return
    }
    if (!uniqueSegments.has(key)) {
      uniqueSegments.set(key, pass.points)
    }
  }

  const visitRegion = (region: ResolvedPocketRegion, depth: number, seedIslands: Point[][]): void => {
    const boundaryContours = [region.outer, ...region.islands].filter((points) => points.length >= 3)
    for (const contour of boundaryContours) {
      if (depth === 0) {
        for (const pass of splitContourBySuppressedSegments(contour, suppressedBoundarySegments)) {
          pushPass(pass)
        }
      } else {
        pushPass({ points: contour, closed: true })
      }
    }

    const insetSource = seedIslands.length === 0
      ? region
      : { ...region, islands: [...region.islands, ...seedIslands] }
    const stepoverScaled = Math.round(stepoverDistance * DEFAULT_CLIPPER_SCALE)
    if (
      depth === 0
      && stepoverScaled > 0
      && serializeCurveChords([insetSource.outer, ...insetSource.islands]).length === 0
    ) {
      const emitWasmRingsDepthFirst = (initialFrontier: ClipperPolyRegion[]): void => {
        let frontier = initialFrontier
        while (frontier.length > 0) {
          const rings = runInsetRingLoopWasm({
            baseRegions: frontier,
            initialInsetScaled: stepoverScaled,
            stepoverScaled,
            maxRings: 512,
            outerJoinType: CLIPPER_WASM_JOIN_TYPE.Miter,
            islandJoinType: CLIPPER_WASM_JOIN_TYPE.Miter,
          })
          if (rings.length === 0) break
          for (let r = 0; r < rings.length; r += 1) {
            const ringRegions = rings[r]
            if (ringRegions.length > 1) {
              for (let c = 0; c < ringRegions.length; c += 1) {
                const branch = ringRegions[c]
                const children = clipperPolyRegionsToResolvedPocketRegions(
                  [branch],
                  insetSource.targetFeatureIds,
                  insetSource.islandFeatureIds,
                )
                for (let k = 0; k < children.length; k += 1) {
                  const childContours = [children[k].outer, ...children[k].islands].filter((points) => points.length >= 3)
                  for (const contour of childContours) {
                    pushPass({ points: contour, closed: true })
                  }
                }
                emitWasmRingsDepthFirst([branch])
              }
              return
            }
            const children = clipperPolyRegionsToResolvedPocketRegions(
              ringRegions,
              insetSource.targetFeatureIds,
              insetSource.islandFeatureIds,
            )
            for (let c = 0; c < children.length; c += 1) {
              const child = children[c]
              const childContours = [child.outer, ...child.islands].filter((points) => points.length >= 3)
              for (const contour of childContours) {
                pushPass({ points: contour, closed: true })
              }
            }
          }
          if (rings.length < 512) break
          frontier = rings[rings.length - 1]
        }
      }
      emitWasmRingsDepthFirst([{
        outer: contourPath(insetSource.outer),
        islands: insetSource.islands
          .filter((island) => island.length >= 3)
          .map((island) => contourPath(island)),
      }])
      return
    }
    for (const child of buildInsetRegions(insetSource, stepoverDistance)) {
      visitRegion(child, depth + 1, [])
    }
  }

  for (const entry of regions) {
    visitRegion(entry.region, 0, entry.seedIslands)
  }

  return {
    contours: [...uniqueContours.values()],
    segments: [...uniqueSegments.values()],
  }
}

/** One residual floor region plus the seed stacks phase 1 will cut inside it. */
interface CleanupFloorSeededRegion {
  region: ResolvedPocketRegion
  plans: SeedCirclePlan[]
}

/**
 * The excursions that recover whatever the extended seed islands strand on a
 * cleanup floor (issue #576's probe, wired for #609).
 *
 * `seedIslandRadius` extends each island out to the stock boundary the stack
 * actually reached, which is what deletes the graze rings — and also what can
 * strand stock where an extended island merges with a wall or a real island and
 * the inset recursion collapses over a partial ring. Skipping the probe here
 * would ship the defect #590 just fixed everywhere else.
 *
 * Candidates come from this file's own builder around the PRE-extension island,
 * so every one is a path the cleanup floor already emits and an excursion is a
 * subpath of a legal tool-centre path rather than fresh geometry. Only the
 * closed passes are candidates: an open pass is a boundary run the wall pass
 * already suppressed, and re-cutting it is exactly what the suppression exists
 * to prevent.
 */
function planCleanupFloorSeedLeftovers(
  seeded: readonly CleanupFloorSeededRegion[],
  stepoverDistance: number,
  suppressedBoundarySegments: ReadonlySet<string>,
  toolRadius: number,
  direction: Operation['cutDirection'],
  emitted: readonly Point[][],
): SeedLeftoverExcursion[] {
  const plans = seeded.flatMap((entry) => entry.plans)
  if (plans.length === 0) {
    return []
  }
  // With the radial leave at or beyond the tool radius every island is the
  // pre-#576 one, the passes are the shipped passes, and there is nothing to
  // recover — so the baseline build is never paid for.
  if (!plans.some((plan) => plan.islandRadius > plan.lastRadius)) {
    return []
  }

  const baseline = buildCleanupFloorOffsetPasses(
    seeded.map((entry) => ({
      region: entry.region,
      seedIslands: entry.plans.map((plan) => seedBaselineIsland(plan, stepoverDistance)),
    })),
    stepoverDistance,
    suppressedBoundarySegments,
  )
  // Deepest first. The stock an enlarged island strands sits between the seed
  // disc and the innermost pass the extended build still emits, so the deepest
  // candidates claim it with the shortest paths and leave the long outer ones
  // fully covered.
  const candidates = applyContourDirection([...baseline.contours].reverse(), direction)
  return planSeedLeftovers(candidates, emitted, toolRadius)
}

function collectCleanupWallPaths(
  descendingLevels: Resolved3DSurfaceLevel[],
  levelContexts: ReadonlyMap<number, CleanupLevelContext>,
  probeDistance: number,
  direction: Operation['cutDirection'],
): Map<number, CleanupWallPath[]> {
  const wallPathsByZ = new Map<number, CleanupWallPath[]>()
  const columns: CleanupWallColumn[] = []

  for (const level of descendingLevels) {
    const levelContext = levelContexts.get(level.z)
    const targetFootprintPaths = levelContext?.targetFootprintPaths ?? []
    const uniqueContours = new Map<string, CleanupWallPath>()
    for (const region of level.insetRegions) {
      for (const rawContour of buildContourLoops([region])) {
        const contour = applyContourDirection([rawContour], direction ?? 'conventional')[0]
        const extractedPaths = extractTargetFacingPaths(
          contour,
          targetFootprintPaths,
          probeDistance,
        )
        for (const extractedPath of extractedPaths) {
          const key = pathKey(extractedPath.points, extractedPath.closed)
          if (uniqueContours.has(key)) {
            continue
          }

          const bbox = contourBBox(extractedPath.points)
          const path = extractedPath.closed ? contourPath(extractedPath.points) : null
          uniqueContours.set(key, {
            z: level.z,
            points: extractedPath.points,
            closed: extractedPath.closed,
            path,
            area: path ? Math.abs(calculateClipperArea([path])) : 0,
            bbox,
          })
        }
      }
    }

    const levelContours = [...uniqueContours.values()]
    const candidateMatches: Array<{ columnIndex: number; contourIndex: number; score: number }> = []
    for (let contourIndex = 0; contourIndex < levelContours.length; contourIndex += 1) {
      const contour = levelContours[contourIndex]
      for (let columnIndex = 0; columnIndex < columns.length; columnIndex += 1) {
        const score = contourOverlapScore(contour, columns[columnIndex].deepest)
        if (score >= WALL_COLUMN_OVERLAP_THRESHOLD) {
          candidateMatches.push({ columnIndex, contourIndex, score })
        }
      }
    }

    candidateMatches.sort((left, right) => {
      if (right.score !== left.score) {
        return right.score - left.score
      }
      if (right.contourIndex !== left.contourIndex) {
        return right.contourIndex - left.contourIndex
      }
      return right.columnIndex - left.columnIndex
    })

    const assignedColumns = new Set<number>()
    const assignedContours = new Set<number>()
    for (const match of candidateMatches) {
      if (assignedColumns.has(match.columnIndex) || assignedContours.has(match.contourIndex)) {
        continue
      }

      columns[match.columnIndex].deepest = levelContours[match.contourIndex]
      assignedColumns.add(match.columnIndex)
      assignedContours.add(match.contourIndex)
    }

    for (let contourIndex = 0; contourIndex < levelContours.length; contourIndex += 1) {
      if (assignedContours.has(contourIndex)) {
        continue
      }
      columns.push({
        deepest: levelContours[contourIndex],
      })
    }
  }

  for (const column of columns) {
    pushMapArrayValue(wallPathsByZ, column.deepest.z, column.deepest)
  }

  for (const [z, paths] of wallPathsByZ.entries()) {
    wallPathsByZ.set(z, pruneDuplicateWallPaths(paths))
  }

  return wallPathsByZ
}

function pruneDuplicateWallPaths(paths: CleanupWallPath[]): CleanupWallPath[] {
  const kept: CleanupWallPath[] = []
  const seenKeys = new Set<string>()
  const sorted = [...paths].sort((left, right) => {
    if (left.closed !== right.closed) {
      return left.closed ? -1 : 1
    }
    return left.area - right.area
  })

  for (const candidate of sorted) {
    const candidateKey = pathKey(candidate.points, candidate.closed)
    if (seenKeys.has(candidateKey)) {
      continue
    }
    const duplicate = kept.some((existing) => {
      if (!candidate.closed || !existing.closed) {
        return false
      }
      if (!candidate.path || !existing.path) {
        return false
      }
      return contourOverlapScore(candidate, existing) >= 0.98
    })
    if (!duplicate) {
      seenKeys.add(candidateKey)
      kept.push(candidate)
    }
  }

  return kept
}

export interface CleanupLevelWorkerSetup {
  readonly effectiveStepover: number
  readonly toolDiameter: number
  readonly toolRadius: number
  readonly radialLeave: number
  readonly floorSmoothRadius: number | undefined
  readonly floorSeedStart: number
  readonly direction: 'climb' | 'conventional' | 'either'
  readonly pocketAngle: number
  readonly floorCoverageRings: boolean
  readonly floorCoverageRasterSegments: boolean
}

export interface CleanupWallSegmentInput {
  readonly points: Point[]
  readonly closed: boolean
}

export interface CleanupLevelWorkerItem {
  readonly z: number
  readonly wallPaths: readonly CleanupWallSegmentInput[]
  readonly wallChords?: SerializedCurveChord[]
  readonly floorRegions: ResolvedPocketRegion[]
  readonly floorRegionChords?: SerializedCurveChord[]
}

export interface CleanupLevelWorkerJob {
  readonly items: readonly CleanupLevelWorkerItem[]
}

export interface CleanupLevelFloorPlan {
  readonly z: number
  readonly floorContours: Point[][]
  readonly floorContourChords?: SerializedCurveChord[]
  readonly floorSegments: Point[][]
  readonly floorSegmentChords?: SerializedCurveChord[]
  readonly seedStacks: Point[][][]
  readonly seedStackChords?: SerializedCurveChord[]
  readonly seedLeftovers: SeedLeftoverExcursion[]
  readonly seedLeftoverChords?: SerializedCurveChord[]
}

export interface CleanupLevelWorkerResult {
  readonly plans: CleanupLevelFloorPlan[]
}

function computeCleanupLevelFloorPlan(
  item: CleanupLevelWorkerItem,
  setup: CleanupLevelWorkerSetup,
): CleanupLevelFloorPlan {
  const suppressedWallSegments = new Set<string>()
  for (const wallPath of item.wallPaths) {
    const trimmed = trimClosedLoop(wallPath.points)
    if (trimmed.length < 2) continue
    const segmentCount = wallPath.closed ? trimmed.length : trimmed.length - 1
    for (let index = 0; index < segmentCount; index += 1) {
      const nextIndex = wallPath.closed ? (index + 1) % trimmed.length : index + 1
      suppressedWallSegments.add(segmentKey(trimmed[index], trimmed[nextIndex]))
    }
  }

  const seededFloorRegions: CleanupFloorSeededRegion[] = item.floorRegions.map((region) => ({
    region,
    plans: setup.floorSeedStart > 0
      ? planSeedCircles(
        region,
        setup.floorSeedStart,
        setup.effectiveStepover,
        setup.toolDiameter,
        setup.radialLeave,
      )
      : [],
  }))
  const offsetFloorPasses = setup.floorCoverageRings
    ? buildCleanupFloorOffsetPasses(
      seededFloorRegions.map((entry) => ({
        region: entry.region,
        seedIslands: entry.plans.map((plan) => plan.island),
      })),
      setup.effectiveStepover,
      suppressedWallSegments,
    )
    : { contours: [], segments: [] }
  const floorContours = setup.floorCoverageRings
    ? applyContourDirection(
      smoothClosedContours(offsetFloorPasses.contours, setup.floorSmoothRadius),
      setup.direction,
    )
    : []
  const floorSegments = setup.floorCoverageRasterSegments
    ? buildPocketParallelSegments(item.floorRegions, setup.effectiveStepover, setup.pocketAngle)
    : setup.floorCoverageRings
      ? applyContourDirection(offsetFloorPasses.segments, setup.direction)
      : []
  const seedStacks = seededFloorRegions.flatMap((entry) => entry.plans.map((plan) => (
    applyContourDirection(seedCircleContours(plan, setup.effectiveStepover), setup.direction)
  )))
  const seedLeftovers = planCleanupFloorSeedLeftovers(
    seededFloorRegions,
    setup.effectiveStepover,
    suppressedWallSegments,
    setup.toolRadius,
    setup.direction,
    [...seedStacks.flat(), ...floorContours],
  )
  return {
    z: item.z,
    floorContours,
    floorSegments,
    seedStacks,
    seedLeftovers,
  }
}

export function createCleanupLevelKernelInstance(
  setup: CleanupLevelWorkerSetup,
): ComputeKernelInstance<CleanupLevelWorkerJob, CleanupLevelWorkerResult> {
  return {
    run(jobs) {
      return jobs.map((job) => ({
        jobIndex: job.jobIndex,
        payload: {
          plans: job.payload.items.map((item) => {
            restoreCurveChords(item.wallPaths.map((wp) => wp.points), item.wallChords)
            restoreCurveChords(collectPocketRegionContours(item.floorRegions), item.floorRegionChords)
            const plan = computeCleanupLevelFloorPlan(item, setup)
            const floorContourChords = serializeCurveChords(plan.floorContours)
            const floorSegmentChords = serializeCurveChords(plan.floorSegments)
            const seedStackChords = serializeCurveChords(plan.seedStacks.flat())
            const seedLeftoverChords = serializeCurveChords(plan.seedLeftovers.map((ex) => ex.points))
            return {
              ...plan,
              ...(floorContourChords.length > 0 ? { floorContourChords } : {}),
              ...(floorSegmentChords.length > 0 ? { floorSegmentChords } : {}),
              ...(seedStackChords.length > 0 ? { seedStackChords } : {}),
              ...(seedLeftoverChords.length > 0 ? { seedLeftoverChords } : {}),
            }
          }),
        },
      }))
    },
  }
}

function batchCleanupLevelJobs(
  items: readonly CleanupLevelWorkerItem[],
): ComputeJob<CleanupLevelWorkerJob>[] {
  if (items.length === 0) return []
  const batchSize = Math.max(1, Math.ceil(items.length / 24))
  const jobs: ComputeJob<CleanupLevelWorkerJob>[] = []
  for (let start = 0; start < items.length; start += batchSize) {
    jobs.push({
      jobIndex: jobs.length,
      payload: { items: items.slice(start, start + batchSize) },
    })
  }
  return jobs
}

export interface FinishSurfaceCleanupAsyncOptions {
  readonly surfaceBatchPool?: SurfaceComputePoolProvider
}

export function generateFinishSurfaceCleanupToolpath(
  project: Project,
  operation: Operation,
): PocketToolpathResult {
  return runFinishSurfaceCleanupPipeline(project, operation, false, undefined) as PocketToolpathResult
}

export async function generateFinishSurfaceCleanupToolpathAsync(
  project: Project,
  operation: Operation,
  options?: FinishSurfaceCleanupAsyncOptions,
): Promise<PocketToolpathResult> {
  if (!options?.surfaceBatchPool) {
    return generateFinishSurfaceCleanupToolpath(project, operation)
  }
  return await (runFinishSurfaceCleanupPipeline(
    project,
    operation,
    true,
    options.surfaceBatchPool,
  ) as Promise<PocketToolpathResult>)
}

function runFinishSurfaceCleanupPipeline(
  project: Project,
  operation: Operation,
  runAsync: boolean,
  surfaceBatchPool: SurfaceComputePoolProvider | undefined,
): PocketToolpathResult | Promise<PocketToolpathResult> {
  const stepdownOptions = {
    operationLabel: '3D surface cleanup',
    resolveStepdown: ({ modelTopZ, effectiveBottom }: { modelTopZ: number; effectiveBottom: number }) =>
      resolveCleanupSamplingStepdown(modelTopZ, effectiveBottom),
    surfaceBatchPool,
  }
  const continueAfterStepdown = (
    resolvedResult: Awaited<ReturnType<typeof resolve3DSurfaceStepdownAsync>>,
  ): PocketToolpathResult | Promise<PocketToolpathResult> => {
    if (!resolvedResult.ok) {
      return resolvedResult.result
    }

    if (!operation.finishWalls && !operation.finishFloor) {
      return {
        operationId: operation.id,
        moves: [],
        warnings: [{ code: 'surfaceFinishBothDisabled' }],
        bounds: null,
        stepLevels: [],
      }
    }

    const { resolved } = resolvedResult
    const warnings = [...resolved.warnings]
    if (operation.stockToLeaveRadial > 0 || operation.stockToLeaveAxial > 0) {
      warnings.push({ code: 'cleanupStockToLeaveOffsets' })
    }
    const descendingLevels = [...resolved.levels].sort((a, b) => b.z - a.z)
    const splitTargets = operation.target.source === 'features'
      ? splitFeatureTargets(project, operation.target.featureIds)
      : null
    const modelFeatures = splitTargets?.machiningFeatures.filter(
      (feature) => feature.operation === 'model' && feature.kind === 'stl',
    ) ?? []
    const modelFootprintPaths = modelFeatures.length === 1
      ? featureFootprintPaths(modelFeatures[0])
      : cleanupUnion(modelFeatures.flatMap((feature) => featureFootprintPaths(feature)))
    const relatedSubtracts = modelFeatures.length > 0
      ? relatedSubtractFeatures(
        project,
        new Set(operation.target.source === 'features' ? operation.target.featureIds : []),
        modelFootprintPaths,
      )
      : []
    const intersectingAdds = modelFeatures.length > 0
      ? relatedIntersectingAddFeatures(
        project,
        new Set(operation.target.source === 'features' ? operation.target.featureIds : []),
        modelFootprintPaths,
      )
      : []
    const levelContexts = new Map<number, CleanupLevelContext>()
    for (const level of resolved.levels) {
      const activeSubtractPaths = cleanupUnion(
        relatedSubtracts
          .filter((subtract) => level.z <= subtract.topZ + 1e-9 && level.z >= subtract.bottomZ - 1e-9)
          .flatMap((subtract) => subtract.paths),
      )
      const activeIntersectingAddPaths = intersectingAdds
        .filter((feature) => level.z <= feature.topZ + 1e-9 && level.z >= feature.bottomZ - 1e-9)
        .flatMap((feature) => feature.paths)
      levelContexts.set(level.z, {
        targetFootprintPaths: cleanupUnion([
          ...modelFootprintPaths,
          ...activeSubtractPaths,
          ...activeIntersectingAddPaths,
        ]),
      })
    }

    const wallProbeDistance = resolved.tool.radius + Math.max(0, operation.stockToLeaveRadial)
      + WALL_PROBE_EPSILON + resolved.decimationTolerance
    const wallPathsByZ = operation.finishWalls
      ? collectCleanupWallPaths(
        descendingLevels,
        levelContexts,
        wallProbeDistance,
        resolved.direction,
      )
      : new Map<number, CleanupWallPath[]>()

    const floorRegionsByZ = new Map<number, ResolvedPocketRegion[]>()
    if (operation.finishFloor) {
      let coveredByDeeper: ReturnType<typeof regionAreaPaths> = []
      for (const level of [...resolved.levels].sort((a, b) => a.z - b.z)) {
        if (!level.isCriticalFloorLevel) {
          continue
        }

        const currentLevelPaths = cleanupUnion(level.insetRegions.flatMap((region) => regionAreaPaths(region)))
        const residualPaths = coveredByDeeper.length > 0
          ? cleanupDifference(currentLevelPaths, coveredByDeeper)
          : currentLevelPaths

        if (residualPaths.length > 0) {
          const residualRegions = serializeCurveChords(residualPaths).length > 0
            ? polyTreeToRegions(executeDifference(residualPaths, []), [], [])
            : clipperPolyRegionsToResolvedPocketRegions(
              booleanOpPolyTree(residualPaths, [], CLIPPER_WASM_CLIP_TYPE.Union),
            )
          const levelTargetFootprintPaths = levelContexts.get(level.z)?.targetFootprintPaths ?? []
          for (const region of residualRegions) {
            if (!regionIntersectsTargetFootprint(region, levelTargetFootprintPaths)) {
              continue
            }
            pushMapArrayValue(floorRegionsByZ, level.z, region)
          }
        }

        coveredByDeeper = cleanupUnion([
          ...coveredByDeeper,
          ...currentLevelPaths,
        ])
      }
    }

    const stepLevels = new Set<number>([
      ...wallPathsByZ.keys(),
      ...floorRegionsByZ.keys(),
    ])
    if (stepLevels.size === 0) {
      warnings.push({ code: 'cleanupNoContours' })
      return {
        operationId: resolved.operationId,
        moves: [],
        warnings,
        bounds: null,
        stepLevels: [],
      }
    }

    const sortedLevels = [...stepLevels].sort((a, b) => b - a)
    const floorSmoothRadius = cornerSmoothingRadius(
      operation.roundOutsideCorners,
      resolved.tool.radius,
      resolved.effectiveStepover,
    )
    const floorCoverage = areaCoverage(effectivePocketPattern(operation.kind, operation.pocketPattern))
    const radialLeave = Math.max(0, operation.stockToLeaveRadial)
    const floorSeedStart = floorCoverage.seedCircles
      ? seedStartRadius(operation, resolved.tool.radius)
      : 0
    const floorSetup: CleanupLevelWorkerSetup = {
      effectiveStepover: resolved.effectiveStepover,
      toolDiameter: resolved.tool.radius * 2,
      toolRadius: resolved.tool.radius,
      radialLeave,
      floorSmoothRadius,
      floorSeedStart,
      direction: resolved.direction,
      pocketAngle: operation.pocketAngle ?? 0,
      floorCoverageRings: floorCoverage.rings,
      floorCoverageRasterSegments: floorCoverage.rasterSegments,
    }
    const floorWorkItems: CleanupLevelWorkerItem[] = []
    for (const z of sortedLevels) {
      const floorRegions = floorRegionsByZ.get(z) ?? []
      if (floorRegions.length === 0) continue
      const wallPaths = wallPathsByZ.get(z) ?? []
      const wallInputs = wallPaths.map((wp) => ({ points: wp.points, closed: wp.closed }))
      const wallChords = serializeCurveChords(wallInputs.map((wp) => wp.points))
      const floorRegionChords = serializeCurveChords(collectPocketRegionContours(floorRegions))
      floorWorkItems.push({
        z,
        wallPaths: wallInputs,
        ...(wallChords.length > 0 ? { wallChords } : {}),
        floorRegions,
        ...(floorRegionChords.length > 0 ? { floorRegionChords } : {}),
      })
    }

    const emitFromFloorPlans = (plans: readonly CleanupLevelFloorPlan[]): PocketToolpathResult => {
      const floorPlanByZ = new Map<number, CleanupLevelFloorPlan>()
      for (const plan of plans) floorPlanByZ.set(plan.z, plan)

      const moves: ToolpathMove[] = []
      const slotScale = resolveSlotFeedScale(operation)
      const slotDistance = Math.max(
        resolved.tool.radius * 2 * SLOT_FEED_ENGAGEMENT_FACTOR,
        resolved.effectiveStepover * SLOT_FEED_ADJACENCY_FACTOR,
      )
      const ownTrailTolerance = resolved.effectiveStepover * SLOT_FEED_OWN_TRAIL_FACTOR
      const telemetry = operation.pocketFeedReduction === 'engagement'
        ? new EngagementTelemetryAccumulator(nominalEngagement(resolved.effectiveStepover, resolved.tool.radius))
        : null
      let currentPosition: ToolpathPoint | null = null

      for (const z of sortedLevels) {
        const levelStartIndex = moves.length
        const wallPaths = wallPathsByZ.get(z) ?? []
        const wallContours = wallPaths
          .filter((path) => path.closed)
          .map((path) => path.points)
        const wallSegments = wallPaths
          .filter((path) => !path.closed)
          .map((path) => path.points)

        if (wallContours.length > 0) {
          const orderedContours = orderClosedContoursGreedy(
            wallContours,
            currentPosition ? { x: currentPosition.x, y: currentPosition.y } : null,
          )

          for (const contour of orderedContours) {
            const entryPoint = contourStartPoint(contour, z)
            currentPosition = transitionToCutEntry(
              moves,
              currentPosition,
              entryPoint,
              resolved.safeZ,
              resolved.maxLinkDistance,
            )
            const cutMoves = toClosedCutMoves(contour, z)
            appendAll(moves, cutMoves)
            currentPosition = cutMoves.at(-1)?.to ?? currentPosition
          }

          currentPosition = retractToSafe(moves, currentPosition, resolved.safeZ)
        }

        if (wallSegments.length > 0) {
          const orderedSegments = orderOpenSegmentsGreedy(
            wallSegments,
            currentPosition ? { x: currentPosition.x, y: currentPosition.y } : null,
          )
          for (const segment of orderedSegments) {
            const entryPoint = contourStartPoint(segment, z)
            currentPosition = transitionToCutEntry(
              moves,
              currentPosition,
              entryPoint,
              resolved.safeZ,
              resolved.maxLinkDistance,
            )
            const cutMoves = toOpenCutMoves(segment, z)
            appendAll(moves, cutMoves)
            currentPosition = cutMoves.at(-1)?.to ?? currentPosition
          }

          currentPosition = retractToSafe(moves, currentPosition, resolved.safeZ)
        }

        const floorRegions = floorRegionsByZ.get(z) ?? []
        const floorPlan = floorPlanByZ.get(z)
        if (floorRegions.length === 0 || !floorPlan) {
          continue
        }

        const { floorContours, floorSegments, seedStacks, seedLeftovers } = floorPlan
        const seedTangentLink = seedStacks.length > 0
          ? pocketTangentLinkOptions(operation.roundLinkCorners, resolved.tool.radius * 2, floorRegions)
          : undefined
        const floorTangentLink = usesTangentLinks(operation.kind, operation.pocketPattern) && operation.roundLinkCorners
          ? pocketTangentLinkOptions(operation.roundLinkCorners, resolved.tool.radius * 2, floorRegions)
          : undefined
        for (const circles of seedStacks) {
          currentPosition = retractToSafe(moves, currentPosition, resolved.safeZ)
          let previousCircleEnd: ToolpathPoint | null = null
          for (const baseCircle of circles) {
            const circle = rotateContourToNearestEntry(baseCircle, previousCircleEnd ?? currentPosition)
            const linkStartIndex = moves.length
            currentPosition = transitionToCutEntry(
              moves,
              currentPosition,
              contourStartPoint(circle, z),
              resolved.safeZ,
              resolved.maxLinkDistance,
            )
            let circleMoves = toClosedCutMoves(circle, z)
            const splice = spliceTangentSLink(moves, linkStartIndex, circle, circleMoves, seedTangentLink)
            if (splice) {
              circleMoves = splice.cutMoves
              currentPosition = splice.nextPosition
            }
            appendAll(moves, circleMoves)
            currentPosition = circleMoves.at(-1)?.to ?? currentPosition
            previousCircleEnd = currentPosition
          }
        }

        const orderedFloorContours = orderClosedContoursGreedy(
          floorContours,
          currentPosition ? { x: currentPosition.x, y: currentPosition.y } : null,
        )
        for (const contour of orderedFloorContours) {
          const linkStartIndex = moves.length
          currentPosition = transitionToCutEntry(
            moves,
            currentPosition,
            contourStartPoint(contour, z),
            resolved.safeZ,
            resolved.maxLinkDistance,
          )
          let cutMoves = toClosedCutMoves(contour, z)
          const splice = spliceTangentSLink(moves, linkStartIndex, contour, cutMoves, floorTangentLink)
          if (splice) {
            cutMoves = splice.cutMoves
            currentPosition = splice.nextPosition
          }
          appendAll(moves, cutMoves)
          currentPosition = cutMoves.at(-1)?.to ?? currentPosition
        }

        const orderedFloorSegments = orderOpenSegmentsGreedy(
          floorSegments,
          currentPosition ? { x: currentPosition.x, y: currentPosition.y } : null,
        )
        for (const segment of orderedFloorSegments) {
          const entryPoint = contourStartPoint(segment, z)
          currentPosition = transitionToCutEntry(
            moves,
            currentPosition,
            entryPoint,
            resolved.safeZ,
            resolved.maxLinkDistance,
          )
          const cutMoves = toOpenCutMoves(segment, z)
          appendAll(moves, cutMoves)
          currentPosition = cutMoves.at(-1)?.to ?? currentPosition
        }

        if (seedLeftovers.length > 0) {
          currentPosition = cutSeedLeftoverExcursions(
            moves,
            seedLeftovers,
            z,
            resolved.safeZ,
            currentPosition,
          )
        }

        applyLevelFeed(
          moves,
          levelStartIndex,
          operation,
          slotScale,
          slotDistance,
          ownTrailTolerance,
          resolved.tool.radius * 2,
          resolved.effectiveStepover,
          telemetry,
        )

        currentPosition = retractToSafe(moves, currentPosition, resolved.safeZ)
      }

      if (currentPosition && currentPosition.z !== resolved.safeZ) {
        retractToSafe(moves, currentPosition, resolved.safeZ)
      }

      let bounds: ToolpathBounds | null = null
      for (const move of moves) {
        bounds = updateBounds(bounds, move.from)
        bounds = updateBounds(bounds, move.to)
      }

      return {
        operationId: resolved.operationId,
        moves,
        warnings,
        bounds,
        stepLevels: sortedLevels,
        ...(telemetry ? { engagementTelemetry: telemetry.toTelemetry() } : {}),
      }
    }

    if (runAsync && surfaceBatchPool) {
      const jobs = batchCleanupLevelJobs(floorWorkItems)
      return runSurfaceKernelBatch(
        surfaceBatchPool,
        SURFACE_KERNEL_IDS.cleanupLevels,
        floorSetup,
        jobs,
        createCleanupLevelKernelInstance,
      ).then((jobResults) => {
        const plans: CleanupLevelFloorPlan[] = []
        for (let i = 0; i < jobResults.length; i += 1) {
          for (const plan of jobResults[i].payload.plans) {
            restoreCurveChords(plan.floorContours, plan.floorContourChords)
            restoreCurveChords(plan.floorSegments, plan.floorSegmentChords)
            restoreCurveChords(plan.seedStacks.flat(), plan.seedStackChords)
            restoreCurveChords(plan.seedLeftovers.map((ex) => ex.points), plan.seedLeftoverChords)
            plans.push(plan)
          }
        }
        return emitFromFloorPlans(plans)
      })
    }

    const plans = floorWorkItems.map((item) => computeCleanupLevelFloorPlan(item, floorSetup))
    return emitFromFloorPlans(plans)
  }

  if (runAsync && surfaceBatchPool) {
    return resolve3DSurfaceStepdownAsync(project, operation, stepdownOptions).then(continueAfterStepdown)
  }
  return continueAfterStepdown(resolve3DSurfaceStepdown(project, operation, stepdownOptions))
}
