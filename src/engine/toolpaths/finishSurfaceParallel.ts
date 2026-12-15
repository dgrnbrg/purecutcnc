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

import { getProfileBounds, type Operation, type Point, type Project, type SketchFeature } from '../../types/project'
import { isSharedMemoryAvailable } from '../computePool/sharedMemory'
import type { ToolpathWarning } from './warningCodes'
import type { ClipperPath, NormalizedTool, ToolpathMove, ToolpathPoint } from './types'
import { DEFAULT_CLIPPER_SCALE, flattenProfile, normalizeWinding, toClipperPath } from './geometry'
import { buildSurfaceSlopeDomain, createSurfaceDomainLinkCheck, intersectSurfaceSlopeDomain } from './finishSurfaceSlope'
import { retractToSafe, transitionToCutEntry } from './pocket'
import { buildRegionMask } from './regions'
import { resolveRegionDomainCentre } from './regionDomain'
import { significantSilhouettePaths } from './silhouette'
import { appendClampBlockedWarnings, buildProtectedFootprintPaths, clampsBlockingArea, clipperPathsToTupleContours, differenceClipperPaths, intersectClipperPaths, unionClipperPaths } from './modelProtection'
import { appendAll } from './appendAll'
import { finishScallopSpacing, hasConfiguredFinishScallopHeight } from './scallopHeight'
import type { RetainedMaterialBand, RetainedMaterialCheck } from './retainedMaterial'
import type { ComputeJob, ComputeJobResult, ComputeKernelInstance } from '../computePool/protocol'
import {
  SURFACE_KERNEL_IDS,
  buildSurfaceFloorPredicates,
  reconstructRetainedMaterialCheck,
  runSurfaceKernelBatch,
  type SurfaceComputePoolProvider,
  type SurfaceFloorConstraintContext,
} from './surfaceParallelKernels'
import type { FinishModelSurface } from './finishModelSurface'
import { buildHeightMapCliffOracle, refineSurfacePathAtCliffs } from './surfacePathCliffs'
import {
  adaptiveScallopSpacing,
  buildSurfaceCurvatureField,
  directionalCurvatureAndCosSlope,
  type SurfaceCurvatureField,
} from './surfaceCurvatureField'
import { optimizeSurfaceLinks } from './surfaceLinkOptimizer'
import {
  getCachedCircularRowChords,
  getCachedHeightBlockPyramid,
  safeToolTipZAtWithPyramid,
  type PyramidCutterProfile,
} from './surfacePyramid'
import {
  getCachedHeightMapPyramid,
  latticeDipBound,
  queryPyramidSmoothContact,
  queryPyramidToolTipZ,
  segmentClearsPyramid,
  toPyramidCutterProfile,
  type HeightMapPyramid,
} from './heightMapPyramid'
import { buildExactCutterSupport, fingerprintHeightMap, type ExactCutterSupport } from './exactCutterSupport'
import { buildLiftedLink, liftedLinkMoves } from './liftedLink'
import {
  buildWorkerGeometryCacheKey,
  exactMeshBufferFingerprint,
  getCachedArtifact,
  getOrBuildCachedArtifact,
  getOrBuildCachedArtifactAsync,
} from './workerGeometryCache'
import { effectiveToolTipRadius, taperedBallSurfaceOffset, type TaperedBallProfile } from '../../taperedBallGeometry'
import { convertLength } from '../../utils/units'
import {
  emitParallelSurfaceMoves,
  isUphillFinishTool,
  planParallelSurfaceRuns,
  type ParallelScanlineRun,
} from './surfaceDirectionPlanner'

function computeContourBounds(
  contours: Iterable<Array<Array<[number, number]>>>,
): { minX: number; maxX: number; minY: number; maxY: number } | null {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity
  for (const contourSet of contours) {
    for (const contour of contourSet) {
      for (const [x, y] of contour) {
        if (x < minX) minX = x
        if (x > maxX) maxX = x
        if (y < minY) minY = y
        if (y > maxY) maxY = y
      }
    }
  }
  return Number.isFinite(minX) && Number.isFinite(maxX) && Number.isFinite(minY) && Number.isFinite(maxY)
    ? { minX, maxX, minY, maxY }
    : null
}

function pointEpsilonEqual(a: Point, b: Point): boolean {
  return Math.abs(a.x - b.x) < 1e-9 && Math.abs(a.y - b.y) < 1e-9
}

function rotatePoint(point: Point, cosTheta: number, sinTheta: number): Point {
  return {
    x: point.x * cosTheta - point.y * sinTheta,
    y: point.x * sinTheta + point.y * cosTheta,
  }
}

function scanlineIntervalsForContours(contours: Point[][], y: number): Array<[number, number]> {
  const intersections: number[] = []
  for (const contour of contours) {
    const closed = contour.length > 0 && pointEpsilonEqual(contour[0], contour[contour.length - 1])
      ? contour
      : [...contour, contour[0]]

    for (let index = 0; index < closed.length - 1; index += 1) {
      const a = closed[index]
      const b = closed[index + 1]

      if (Math.abs(a.y - b.y) <= 1e-9) continue

      const intersects = (a.y <= y && b.y > y) || (b.y <= y && a.y > y)
      if (!intersects) continue

      const t = (y - a.y) / (b.y - a.y)
      intersections.push(a.x + (b.x - a.x) * t)
    }
  }

  intersections.sort((left, right) => left - right)

  const intervals: Array<[number, number]> = []
  for (let index = 0; index + 1 < intersections.length; index += 2) {
    const start = intersections[index]
    const end = intersections[index + 1]
    if (end - start > 1e-9) {
      intervals.push([start, end])
    }
  }
  return intervals
}

export function computeXYBounds(positions: Float32Array): { minX: number; maxX: number; minY: number; maxY: number } {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i]
    const y = positions[i + 1]
    if (x < minX) minX = x
    if (x > maxX) maxX = x
    if (y < minY) minY = y
    if (y > maxY) maxY = y
  }
  return { minX, maxX, minY, maxY }
}

function computeRegionFeatureBounds(regionFeatures: SketchFeature[]): { minX: number; maxX: number; minY: number; maxY: number } | null {
  if (regionFeatures.length === 0) return null

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity
  for (const region of regionFeatures) {
    const bounds = getProfileBounds(region.sketch.profile)
    if (bounds.minX < minX) minX = bounds.minX
    if (bounds.maxX > maxX) maxX = bounds.maxX
    if (bounds.minY < minY) minY = bounds.minY
    if (bounds.maxY > maxY) maxY = bounds.maxY
  }

  return Number.isFinite(minX) && Number.isFinite(maxX) && Number.isFinite(minY) && Number.isFinite(maxY)
    ? { minX, maxX, minY, maxY }
    : null
}

function clampExpandedBoundsToModel(
  bounds: { minX: number; maxX: number; minY: number; maxY: number },
  modelBounds: { minX: number; maxX: number; minY: number; maxY: number },
  padding: number,
): { minX: number; maxX: number; minY: number; maxY: number } {
  const expanded = {
    minX: Math.max(modelBounds.minX, bounds.minX - padding),
    maxX: Math.min(modelBounds.maxX, bounds.maxX + padding),
    minY: Math.max(modelBounds.minY, bounds.minY - padding),
    maxY: Math.min(modelBounds.maxY, bounds.maxY + padding),
  }

  return expanded.maxX > expanded.minX && expanded.maxY > expanded.minY
    ? expanded
    : modelBounds
}

function toOpenCutMoves3D(points: ToolpathPoint[]): ToolpathMove[] {
  const count = points.length - 1
  if (count < 1) return []
  const moves = new Array<ToolpathMove>(count)
  for (let i = 0; i < count; i += 1) {
    moves[i] = {
      kind: 'cut',
      from: points[i],
      to: points[i + 1],
    }
  }
  return moves
}

function clampSurfaceSegmentToMinZ(
  segment: Array<{ x: number; y: number; z: number; rotX: number }>,
  minZAtPoint: (point: Point) => number,
): ToolpathPoint[] {
  const clamped = new Array<ToolpathPoint>(segment.length)
  for (let i = 0; i < segment.length; i += 1) {
    const point = segment[i]
    clamped[i] = {
      x: point.x,
      y: point.y,
      z: Math.max(point.z, minZAtPoint(point)),
    }
  }
  return clamped
}

/**
 * Split a scanline wherever the depth limit steps, leaving Z untouched.
 *
 * This used to clamp each point up to the floor as well. It no longer does, so
 * that `applyGougeProtection` produces the *unclamped* cutter-location surface
 * and `hasMachinableSurface` can tell a real surface from one sitting under a
 * floor another operation owns (issue #711). Nothing is lost by dropping the
 * clamp: `clampSurfaceSegmentToMinZ` still runs afterwards, and `Math.max` is
 * associative, so the emitted Z is unchanged.
 */
function splitSurfaceSegmentOnFloorChange(
  segment: Array<{ x: number; y: number; z: number; rotX: number }>,
  minZAtPoint: (point: Point) => number,
): Array<Array<{ x: number; y: number; z: number; rotX: number }>> {
  const chunks: Array<Array<{ x: number; y: number; z: number; rotX: number }>> = []
  let current: Array<{ x: number; y: number; z: number; rotX: number }> = []
  let currentFloor: number | null = null

  for (const point of segment) {
    const floorZ = minZAtPoint(point)

    if (currentFloor !== null && Math.abs(floorZ - currentFloor) > 1e-9) {
      if (current.length >= 2) {
        chunks.push(current)
      }
      current = []
    }

    current.push(point)
    currentFloor = floorZ
  }

  if (current.length >= 2) {
    chunks.push(current)
  }

  return chunks
}

/**
 * Drop the stretches of a gouge-protected scanline that have no machinable
 * surface under them, returning the runs that survive (issue #711). Points are
 * judged on their lifted cutter-location Z, which is why this runs after
 * `applyGougeProtection` and before the floor clamp.
 */
function splitSegmentAtUnmachinableSurface(
  segment: Array<{ x: number; y: number; z: number; rotX: number }>,
  hasMachinableSurface: (point: Point, liftedSurfaceZ: number) => boolean,
): Array<Array<{ x: number; y: number; z: number; rotX: number }>> {
  const chunks: Array<Array<{ x: number; y: number; z: number; rotX: number }>> = []
  let current: Array<{ x: number; y: number; z: number; rotX: number }> = []
  for (const point of segment) {
    if (hasMachinableSurface(point, point.z)) {
      current.push(point)
      continue
    }
    if (current.length >= 2) chunks.push(current)
    current = []
  }
  if (current.length >= 2) chunks.push(current)
  return chunks
}

/**
 * The most cells one height map may hold. Exported because a worker pool has to
 * budget the maps it lets its workers build before it starts any of them
 * (#1115 slice p-d2): `chooseHeightMapCellSize` caps a map at this many cells,
 * so it is also the largest per-angle heap one worker can be asked for.
 */
export const MAX_HEIGHT_MAP_CELLS = 1_000_000

/**
 * Scratch records for the no-centre clip candidates, reused across height maps.
 * The raster builds one map at a time, and the map it returns never references
 * these arrays, so a single set grown to the largest map seen is enough. A fine
 * mesh produces hundreds of thousands of candidates per map and dozens of maps
 * per operation; allocating them per map is measurable GC.
 */
interface CandidateScratch {
  triangles: Int32Array
  maxZ: Float64Array
  cells: Int32Array
  boxes: Int32Array
}
let candidateScratch: CandidateScratch | undefined

function candidateWorkspace(capacity: number): CandidateScratch {
  const current = candidateScratch
  if (current !== undefined && current.triangles.length >= capacity) return current
  const next = Math.max(capacity, current !== undefined ? current.triangles.length * 2 : 4096)
  candidateScratch = {
    triangles: new Int32Array(next),
    maxZ: new Float64Array(next),
    cells: new Int32Array(next),
    boxes: new Int32Array(next * 4),
  }
  return candidateScratch
}

export interface HeightMap {
  data: Float32Array
  width: number
  height: number
  originX: number
  originY: number
  cellSize: number
  /**
   * With `trackCellRise`, the largest `(|dz/dx| + |dz/dy|) * cellSize / 2` over
   * the **centre-sampled** triangles that rasterised a cell (issue #1045 slice
   * F). A #1050 no-centre triangle contributes its exact maximum inside the
   * cell, so it is excluded: it cannot under-read and must not inflate this one
   * scalar. Omitted (or 0) otherwise.
   */
  cellRise?: number
  /**
   * Coverage of each cell by the wall triangles a caller separated out with
   * `HeightMapBuildOptions.wallTriangleStart` (#1095 slice D), one byte per cell:
   * `1` when only model triangles covered the cell, `2` when only wall triangles
   * did, `3` when both, `0` when neither. Omitted when the caller marks no
   * walls.
   */
  wallCoverage?: Uint8Array
  /**
   * The highest **model** material in each cell, for the cells a wall triangle
   * also covered (`wallCoverage` has bit `2`). A padded sample that only reaches
   * such a cell must read this, not {@link data}: `data` holds the wall's top,
   * which is stock to keep, and lifting the tip over it is exactly the air pass
   * #1095 slice D removes. `-Infinity` when no model covers the cell. Omitted
   * when no walls are marked.
   */
  modelOnly?: Float32Array
}

type CoverageContours = Array<Array<[number, number]>>
export type FinishSurfaceParallelCacheHost = { finishHeightMapCache?: Map<string, HeightMap> }

export function chooseHeightMapCellSize(
  bbox: { minX: number; maxX: number; minY: number; maxY: number },
  requestedCellSize: number,
  warnings: ToolpathWarning[],
): number {
  let cellSize = Math.max(requestedCellSize, 1e-6)
  const spanX = Math.max(0, bbox.maxX - bbox.minX)
  const spanY = Math.max(0, bbox.maxY - bbox.minY)
  const requestedWidth = Math.max(1, Math.ceil(spanX / cellSize))
  const requestedHeight = Math.max(1, Math.ceil(spanY / cellSize))
  const requestedCells = requestedWidth * requestedHeight
  if (requestedCells <= MAX_HEIGHT_MAP_CELLS) return cellSize

  cellSize *= Math.sqrt(requestedCells / MAX_HEIGHT_MAP_CELLS)
  warnings.push({
    code: 'surfaceHeightMapReduced',
    params: { from: requestedCells.toLocaleString(), to: MAX_HEIGHT_MAP_CELLS.toLocaleString() },
  })
  return cellSize
}

/**
 * A band of the height map to rasterise, in cell indices. The grid itself --
 * `originX/originY`, `cellSize`, `width`, `height` and the full-size `data`
 * array -- is unaffected, so a windowed map has exactly the geometry a full map
 * would; only the cells outside the band stay at `-Infinity` (issue #1015 slice
 * L). A caller that reads one row (or column) of cells and their tool-reach
 * neighbours can therefore pay for those rows alone.
 */
export interface HeightMapWindow {
  /** Lowest row to rasterise, inclusive. */
  readonly minRow?: number
  /** Highest row to rasterise, inclusive. */
  readonly maxRow?: number
  /** Lowest column to rasterise, inclusive. */
  readonly minCol?: number
  /** Highest column to rasterise, inclusive. */
  readonly maxCol?: number
}

export interface HeightMapBuildOptions {
  /** Rasterise only this band of rows / columns. */
  readonly window?: HeightMapWindow
  /**
   * Triangle starts (every third `index` entry) to rasterise, in any order;
   * every triangle when omitted. A cell's value is the maximum over the
   * triangles covering it, so a caller that rasterises a superset of the
   * triangles that can touch its window gets exactly the full map's values
   * there.
   */
  readonly triangles?: Uint32Array
  /**
   * Track the largest rise a centre-sampled triangle's plane makes across half
   * of one cell (issue #1045 slice F). Reported as {@link HeightMap.cellRise},
   * it bounds how far a cell-centre height can sit below the true surface
   * inside that cell, so a caller that reads the map as a support can pad its
   * tip by exactly that much. #1050's clipped no-centre contributions are exact
   * and are deliberately not counted.
   */
  readonly trackCellRise?: boolean
  /**
   * The first triangle that belongs to a **retained wall** — stock the operation
   * must not cut, as opposed to the model surface (#1095 slice D). `triangles`
   * are triangle starts, so a triangle is a wall when its start is at least
   * `wallTriangleStart * 3`. A cell a wall covers and the model does not is
   * recorded in {@link HeightMap.wallCoverage} as `2`.
   *
   * A wall cell is what makes a tangent pass read as contact: a vertical face
   * at exactly one cutter radius smears the wall's top into the cell that
   * straddles the face, and the conservative cell pad
   * (`safeToolTipZAt`'s `cellPad`) then lifts a pass the cutter only *touches*.
   * Marking the cells lets that caller keep the pad for model geometry while
   * treating a wall cell as contact only when the unpadded footprint reaches it.
   */
  readonly wallTriangleStart?: number
}

/**
 * Scratch polygons for {@link triangleMaxZInCell}. A triangle clipped by four
 * cell edges has at most 7 vertices, so 8 is enough; module scope keeps the
 * no-centre path allocation-free, and the helper never calls itself.
 */
const CLIP_VERTICES = 8
const clipA = new Float64Array(CLIP_VERTICES * 3)
const clipB = new Float64Array(CLIP_VERTICES * 3)

/**
 * Clip one polygon against one axis-aligned cell edge, carrying Z by linear
 * interpolation so a clipped vertex keeps the triangle's plane height.
 *
 * `keepAbove` selects `coord >= limit` (the cell's low edge) instead of
 * `coord <= limit` (its high edge). Vertices are packed `x, y, z`.
 */
function clipPolygonAtEdge(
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
  for (let v = 0; v < srcCount; v++) {
    const curX = src[v * 3]
    const curY = src[v * 3 + 1]
    const curZ = src[v * 3 + 2]
    const curCoord = axis === 0 ? curX : curY
    const inside = keepAbove ? curCoord >= limit : curCoord <= limit
    if (inside !== prevInside) {
      // The edge crosses the boundary. On the way **in**, the intersection
      // comes before the vertex; on the way out, after it. Keeping that order
      // is what stops the clipped polygon from self-intersecting (and its
      // signed area from cancelling to zero) at a cell edge.
      const prevCoord = axis === 0 ? prevX : prevY
      const denom = curCoord - prevCoord
      const t = denom !== 0 ? (limit - prevCoord) / denom : 0
      dst[out * 3] = prevX + (curX - prevX) * t
      dst[out * 3 + 1] = prevY + (curY - prevY) * t
      dst[out * 3 + 2] = prevZ + (curZ - prevZ) * t
      out++
    }
    if (inside) {
      dst[out * 3] = curX
      dst[out * 3 + 1] = curY
      dst[out * 3 + 2] = curZ
      out++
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
 * The highest point of a triangle inside an axis-aligned cell (issue #1050).
 *
 * The height map samples one cell centre, so a narrow feature that misses
 * every centre used to contribute nothing and could be cut through silently.
 * For a triangle that covers no cell centre the rasteriser raises each cell it
 * overlaps to this value instead: clip the triangle to the cell and take the
 * maximum Z at a clipped-polygon vertex, because Z is linear over the triangle
 * and a linear function on a convex polygon peaks at a vertex.
 *
 * Returns `-Infinity` when the triangle only touches the cell boundary: a
 * zero-area sliver occupies no cell, so it must not lift one.
 */
export function triangleMaxZInCell(
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number,
  minX: number, minY: number, maxX: number, maxY: number,
): number {
  clipA[0] = ax; clipA[1] = ay; clipA[2] = az
  clipA[3] = bx; clipA[4] = by; clipA[5] = bz
  clipA[6] = cx; clipA[7] = cy; clipA[8] = cz
  let count = clipPolygonAtEdge(clipA, 3, 0, minX, true, clipB)
  if (count === 0) return Number.NEGATIVE_INFINITY
  count = clipPolygonAtEdge(clipB, count, 0, maxX, false, clipA)
  if (count === 0) return Number.NEGATIVE_INFINITY
  count = clipPolygonAtEdge(clipA, count, 1, minY, true, clipB)
  if (count === 0) return Number.NEGATIVE_INFINITY
  count = clipPolygonAtEdge(clipB, count, 1, maxY, false, clipA)
  if (count === 0) return Number.NEGATIVE_INFINITY
  // A boundary touch clips to a line: area zero. Reject it before its (real)
  // Z can lift a cell the triangle does not actually occupy.
  let area2 = 0
  for (let v = 0; v < count; v++) {
    const next = (v + 1) % count
    area2 += clipA[v * 3] * clipA[next * 3 + 1] - clipA[next * 3] * clipA[v * 3 + 1]
  }
  if (!(Math.abs(area2) > 1e-12 * (maxX - minX) * (maxY - minY))) {
    return Number.NEGATIVE_INFINITY
  }
  let maxZ = Number.NEGATIVE_INFINITY
  for (let v = 0; v < count; v++) {
    const z = clipA[v * 3 + 2]
    if (z > maxZ) maxZ = z
  }
  return maxZ
}

/**
 * The fraction of a cell by which a no-centre triangle's clipped maximum must
 * stand above the cell's own centre sample **and** all eight of its neighbours'
 * before it counts as a local peak the centre sampling missed (issue #1050
 * slice B).
 *
 * A smooth surface cannot clear a positive threshold. Across one cell a plane's
 * height changes by at most `g * cell` for a gradient magnitude `g`; the highest
 * of the eight neighbours is the uphill diagonal, at least `g * cell` above the
 * centre, while the clipped maximum inside the cell is at most
 * `g * cell * sqrt(2) / 2` above it. A curved-but-smooth surface leaves only
 * the sagitta of one cell -- a fraction of a percent of the cell on the meshes
 * that matter -- and float32 vertex noise is smaller again. One percent is two
 * orders of magnitude below a real thin feature (the 0.02 mm fin on 0.1 mm
 * cells is 20 % of a cell, the 1 mm tube on 1 mm cells 50 %), so a fin or tube
 * clears it while a smooth steep wall never does.
 */
export const THIN_FEATURE_PEAK_FRACTION = 0.01

/** The absolute height, in project units, of the local-peak test above. */
export function thinFeaturePeakThreshold(cellSize: number): number {
  return cellSize * THIN_FEATURE_PEAK_FRACTION
}

/** Which height category a triangle contributes to the #1095 wall bookkeeping. */
type CoverageBit = 1 | 2

/**
 * What the centre-sampled map already reads, for the height category a triangle
 * belongs to. A retained wall's top is not the model surface (#1095 slice D), so
 * a model triangle is compared with the *model-only* height of a wall-covered
 * cell and a wall triangle with the cell's full top. Without that split a wall
 * standing beside a floor would mask -- or be masked by -- the other surface.
 */
function readCellHeight(
  data: Float32Array,
  idx: number,
  coverageBit: CoverageBit,
  wallCoverage: Uint8Array | undefined,
  modelOnly: Float32Array | undefined,
): number {
  if (coverageBit === 1 && wallCoverage !== undefined && (wallCoverage[idx] & 2) !== 0) {
    return modelOnly !== undefined ? modelOnly[idx] : data[idx]
  }
  return data[idx]
}

/**
 * The highest centre-sampled height in a cell's 3x3 neighbourhood, for the
 * height category a triangle belongs to (issue #1050 slice B). A clipped
 * maximum is a local peak only when it beats this by more than the threshold.
 *
 * `windowMinRow..windowMaxRow`/`windowMinCol..windowMaxCol` are the cells the
 * caller actually rasterised. A neighbour outside that band (but inside the
 * grid) has no sample, so the cell cannot be judged: `+Infinity` makes every
 * comparison against it fail. Only a full map -- whose band is the whole grid --
 * decides the grid's own edge cells; a neighbour outside the grid proper is
 * genuinely absent, exactly as in a full map. (The window's edge cells are
 * outside the tool's reach, so the sampler never reads them.)
 */
function neighbourhoodLimit(
  data: Float32Array,
  width: number,
  height: number,
  row: number,
  col: number,
  coverageBit: CoverageBit,
  windowMinRow: number,
  windowMaxRow: number,
  windowMinCol: number,
  windowMaxCol: number,
  wallCoverage?: Uint8Array,
  modelOnly?: Float32Array,
): number {
  const minRow = Math.max(0, row - 1)
  const maxRow = Math.min(height - 1, row + 1)
  const minCol = Math.max(0, col - 1)
  const maxCol = Math.min(width - 1, col + 1)
  let limit = Number.NEGATIVE_INFINITY
  for (let nr = minRow; nr <= maxRow; nr++) {
    for (let nc = minCol; nc <= maxCol; nc++) {
      if ((nr < windowMinRow || nr > windowMaxRow || nc < windowMinCol || nc > windowMaxCol)
        && nr >= 0 && nr < height && nc >= 0 && nc < width) {
        return Number.POSITIVE_INFINITY
      }
      const read = readCellHeight(data, nr * width + nc, coverageBit, wallCoverage, modelOnly)
      if (read > limit) limit = read
    }
  }
  return limit
}

/**
 * Precompute {@link neighbourhoodLimit} for every cell in the rasterised window
 * (issue #1050 slice B). The clip pass then tests a candidate with one array read
 * per cell instead of nine, which is what keeps a fine smooth mesh close to the
 * centre-sampled raster's cost. Only window cells are written, and the clip
 * pass never reads outside the window.
 */
export function buildPeakLimitMap(
  data: Float32Array,
  width: number,
  height: number,
  minRow: number,
  maxRow: number,
  minCol: number,
  maxCol: number,
  coverageBit: CoverageBit,
  wallCoverage?: Uint8Array,
  modelOnly?: Float32Array,
): Float32Array {
  // Only the window is written, and only the window is ever read: the clip pass
  // clamps candidate cells to the window, so the zero-filled rest is inert. That
  // keeps a windowed map from paying a full-grid fill on every angle.
  const limit = new Float32Array(width * height)
  for (let row = minRow; row <= maxRow; row++) {
    for (let col = minCol; col <= maxCol; col++) {
      limit[row * width + col] = neighbourhoodLimit(data, width, height, row, col,
        coverageBit, minRow, maxRow, minCol, maxCol, wallCoverage, modelOnly)
    }
  }
  return limit
}

/**
 * Whether a no-centre triangle's clipped maximum inside a cell is a local peak
 * the centre sampling missed (issue #1050 slice B).
 *
 * It has to beat the cell's own centre-sampled height **and** every one of the
 * eight neighbours' by more than `threshold`. A fin or a thin tube between
 * centres is such a peak; a wall's vertical face beside a floor is not, because
 * the neighbour on the high side already reads the wall's top, and a smooth
 * surface never is, because its uphill neighbour reads at least what the
 * clipped maximum can add (see {@link THIN_FEATURE_PEAK_FRACTION}).
 *
 * This is the reference form of the rule, used by the tests; the kernels
 * compare against a precomputed {@link buildPeakLimitMap} instead.
 */
export function clippedMaxIsLocalPeak(
  z: number,
  data: Float32Array,
  width: number,
  height: number,
  row: number,
  col: number,
  threshold: number,
  coverageBit: CoverageBit,
  windowMinRow: number,
  windowMaxRow: number,
  windowMinCol: number,
  windowMaxCol: number,
  wallCoverage?: Uint8Array,
  modelOnly?: Float32Array,
): boolean {
  return z > neighbourhoodLimit(data, width, height, row, col, coverageBit,
    windowMinRow, windowMaxRow, windowMinCol, windowMaxCol, wallCoverage, modelOnly) + threshold
}

/**
 * Rasterise a triangle mesh into a height map, one value per cell.
 *
 * A cell's value is normally the highest triangle at the cell's centre. That
 * loses any feature narrower than a cell (issue #1050), so a triangle that
 * covers **no** cell centre may also raise a cell to the highest point of the
 * triangle inside it -- but only when that height is a local peak the centre
 * sampling missed ({@link clippedMaxIsLocalPeak}). A smooth fine mesh therefore
 * keeps exactly its centre-sampled map and its old cost.
 *
 * The rule is two-pass: all centre samples are rasterised first (collecting the
 * no-centre triangles as candidates), then a single 3x3 neighbourhood-max map is
 * built from those samples and every candidate is rejected in O(1) per cell it
 * overlaps before anything is clipped. The comparison heights are always the
 * centre-sampled map before any clipped contribution, so the order candidates
 * are visited in cannot change the result. A triangle that covers a centre is
 * rasterised exactly as before, and the no-centre decision is made over the
 * whole grid even when a window is rasterised, so a windowed map still agrees
 * with a full one apart from cells at the window edge (whose missing neighbours
 * read `-Infinity`; those cells are outside the tool's reach).
 */
export function buildHeightMap(
  positions: Float32Array,
  index: Uint32Array,
  bbox: { minX: number; maxX: number; minY: number; maxY: number },
  cellSize: number,
  options?: HeightMapBuildOptions,
): HeightMap {
  const width = Math.max(1, Math.ceil((bbox.maxX - bbox.minX) / cellSize))
  const height = Math.max(1, Math.ceil((bbox.maxY - bbox.minY) / cellSize))
  const cellCount = width * height
  const useShared = isSharedMemoryAvailable()
  const data = useShared
    ? new Float32Array(new SharedArrayBuffer(cellCount * Float32Array.BYTES_PER_ELEMENT))
    : new Float32Array(cellCount)
  data.fill(-Infinity)
  let cellRise = 0
  // #1095 slice D: one byte per cell recording whether the height came from the
  // model, from a retained wall, or both. Only allocated when the caller names
  // the wall triangles, so every existing caller pays nothing.
  const wallStart = options?.wallTriangleStart
  const wallCoverage = wallStart !== undefined
    ? (useShared ? new Uint8Array(new SharedArrayBuffer(cellCount)) : new Uint8Array(cellCount))
    : undefined
  // The model-only height for the cells a wall also covers. `-Infinity` is the
  // no-model value; a wall-only cell starts there and stays there.
  const modelOnly = wallStart !== undefined
    ? (useShared
        ? new Float32Array(new SharedArrayBuffer(cellCount * Float32Array.BYTES_PER_ELEMENT))
        : new Float32Array(cellCount)
      ).fill(-Infinity)
    : undefined

  const minRow = Math.max(0, options?.window?.minRow ?? 0)
  const maxRow = Math.min(height - 1, options?.window?.maxRow ?? height - 1)
  const minCol = Math.max(0, options?.window?.minCol ?? 0)
  const maxCol = Math.min(width - 1, options?.window?.maxCol ?? width - 1)
  const triangles = options?.triangles
  const triangleCount = triangles ? triangles.length : Math.floor(index.length / 3)
  if (minRow > maxRow || minCol > maxCol) {
    return {
      data, width, height, originX: bbox.minX, originY: bbox.minY, cellSize,
      ...(wallCoverage !== undefined ? { wallCoverage } : null),
      ...(modelOnly !== undefined ? { modelOnly } : null),
    }
  }

  const wallStartIndex = wallStart !== undefined ? wallStart * 3 : Infinity
  const peakThreshold = thinFeaturePeakThreshold(cellSize)
  // #1050 slice C: a no-centre triangle is collected with its global maximum
  // and the cell box it overlaps. Once every centre sample is in place, a
  // precomputed 3x3 neighbourhood-max map lets the clip pass reject it with one
  // comparison per overlapped cell, so only the handful of genuine local peaks
  // is ever projected and clipped. The cheap rejection is what keeps a fine
  // smooth mesh near the centre-sampled raster's cost.
  let peakLimit: Float32Array | undefined
  let modelPeakLimit: Float32Array | undefined
  let candidates: Int32Array | undefined
  let candidateMax: Float64Array | undefined
  let candidateCell: Int32Array | undefined
  let candidateBBox: Int32Array | undefined
  let candidateCount = 0
  for (let t = 0; t < triangleCount; t++) {
    const i = triangles ? triangles[t] : t * 3
    const coverageBit: CoverageBit = i >= wallStartIndex ? 2 : 1
    const i0 = index[i] * 3
    const i1 = index[i + 1] * 3
    const i2 = index[i + 2] * 3

    const v0x = positions[i0],     v0y = positions[i0 + 1], v0z = positions[i0 + 2]
    const v1x = positions[i1],     v1y = positions[i1 + 1], v1z = positions[i1 + 2]
    const v2x = positions[i2],     v2y = positions[i2 + 1], v2z = positions[i2 + 2]

    const tMinX = Math.min(v0x, v1x, v2x)
    const tMaxX = Math.max(v0x, v1x, v2x)
    const tMinY = Math.min(v0y, v1y, v2y)
    const tMaxY = Math.max(v0y, v1y, v2y)

    const fullColStart = Math.max(0, Math.floor((tMinX - bbox.minX) / cellSize))
    const fullColEnd   = Math.min(width - 1, Math.floor((tMaxX - bbox.minX) / cellSize))
    const fullRowStart = Math.max(0, Math.floor((tMinY - bbox.minY) / cellSize))
    const fullRowEnd   = Math.min(height - 1, Math.floor((tMaxY - bbox.minY) / cellSize))
    const colStart = Math.max(minCol, fullColStart)
    const colEnd   = Math.min(maxCol, fullColEnd)
    const rowStart = Math.max(minRow, fullRowStart)
    const rowEnd   = Math.min(maxRow, fullRowEnd)
    if (colStart > colEnd || rowStart > rowEnd) continue

    const e0x = v1x - v0x, e0y = v1y - v0y
    const e1x = v2x - v0x, e1y = v2y - v0y
    const denom = e0x * e1y - e0y * e1x
    if (Math.abs(denom) < 1e-15) continue
    let triangleRise = 0
    if (options?.trackCellRise) {
      const dz0 = v1z - v0z
      const dz1 = v2z - v0z
      const dzdx = (dz0 * e1y - dz1 * e0y) / denom
      const dzdy = (dz1 * e0x - dz0 * e1x) / denom
      const rise = (Math.abs(dzdx) + Math.abs(dzdy)) * cellSize / 2
      if (Number.isFinite(rise)) triangleRise = rise
    }
    let touched = false
    for (let row = rowStart; row <= rowEnd; row++) {
      for (let col = colStart; col <= colEnd; col++) {
        const cx = bbox.minX + (col + 0.5) * cellSize
        const cy = bbox.minY + (row + 0.5) * cellSize

        const px = cx - v0x, py = cy - v0y
        const u = (px * e1y - py * e1x) / denom
        const v = (py * e0x - px * e0y) / denom
        if (u < 0 || v < 0 || u + v > 1) continue

        const w = 1 - u - v
        const z = w * v0z + u * v1z + v * v2z
        const idx = row * width + col
        if (wallCoverage !== undefined && modelOnly !== undefined) {
          const coverage = wallCoverage[idx]
          if (coverageBit === 2) {
            if ((coverage & 2) === 0) modelOnly[idx] = data[idx]
            wallCoverage[idx] = coverage | 2
          } else {
            if ((coverage & 2) !== 0 && z > modelOnly[idx]) modelOnly[idx] = z
            wallCoverage[idx] |= 1
          }
        }
        if (z > data[idx]) data[idx] = z
        touched = true
      }
    }
    if (touched) {
      // Only a centre-sampled triangle can under-read the surface between its
      // centre and the cell edge. A no-centre triangle contributes the exact
      // maximum inside the cell, so it needs no rise allowance and must not
      // inflate the one scalar the around sampler adds to every sample.
      if (triangleRise > cellRise) cellRise = triangleRise
      continue
    }
    // A triangle that covers no cell centre contributes nothing to the
    // centre-sampled map, which is how a fin narrower than a cell used to
    // vanish. Before treating it as a clip candidate, decide whether it covers
    // a centre *outside* this window: a full map would then have sampled it
    // normally and must not also clip, so a windowed map has to agree with the
    // full one (the strip-culling sampler relies on that).
    let centreOutsideWindow = false
    if (fullColStart < colStart || fullColEnd > colEnd || fullRowStart < rowStart || fullRowEnd > rowEnd) {
      for (let row = fullRowStart; row <= fullRowEnd && !centreOutsideWindow; row++) {
        const rowInWindow = row >= rowStart && row <= rowEnd
        for (let col = fullColStart; col <= fullColEnd; col++) {
          if (rowInWindow && col >= colStart && col <= colEnd) continue
          const cx = bbox.minX + (col + 0.5) * cellSize
          const cy = bbox.minY + (row + 0.5) * cellSize
          const px = cx - v0x, py = cy - v0y
          const u = (px * e1y - py * e1x) / denom
          const v = (py * e0x - px * e0y) / denom
          if (u >= 0 && v >= 0 && u + v <= 1) {
            centreOutsideWindow = true
            break
          }
        }
      }
    }
    if (centreOutsideWindow) continue
    if (candidates === undefined) {
      const scratch = candidateWorkspace(triangleCount)
      candidates = scratch.triangles
      candidateMax = scratch.maxZ
      candidateCell = scratch.cells
      candidateBBox = scratch.boxes
    }
    const tris = candidates!
    const maxes = candidateMax!
    const cells = candidateCell!
    const boxes = candidateBBox!
    const k = candidateCount++
    tris[k] = i
    const triangleMaxZ = v0z > v1z ? (v0z > v2z ? v0z : v2z) : (v1z > v2z ? v1z : v2z)
    const singleCell = colStart === colEnd && rowStart === rowEnd
      && tMinX >= bbox.minX + colStart * cellSize
      && tMaxX <= bbox.minX + (colStart + 1) * cellSize
      && tMinY >= bbox.minY + rowStart * cellSize
      && tMaxY <= bbox.minY + (rowStart + 1) * cellSize
    maxes[k] = triangleMaxZ
    cells[k] = singleCell ? rowStart * width + colStart : -1
    const b = k * 4
    boxes[b] = colStart
    boxes[b + 1] = colEnd
    boxes[b + 2] = rowStart
    boxes[b + 3] = rowEnd
  }

  // Clip pass, #1050 slice C: a no-centre triangle can only raise a cell its
  // clipped maximum stands above by more than the threshold. The global maximum
  // of the triangle is an upper bound for every clipped maximum, so one
  // comparison per overlapped cell rejects almost every candidate on a fine
  // smooth mesh; only a survivor is projected and clipped exactly.
  //
  // The neighbourhood-max map is computed once from the centre-sampled map,
  // before any clipped contribution, so the order candidates are visited in
  // cannot change the result. Two maps only when the caller marks retained
  // walls (#1095 slice D): a model triangle is judged against the model surface,
  // a wall triangle against the cell's full top.
  const tris = candidates
  const maxes = candidateMax
  const cells = candidateCell
  const boxes = candidateBBox
  if (tris !== undefined && maxes !== undefined && cells !== undefined && boxes !== undefined) {
    peakLimit = buildPeakLimitMap(data, width, height, minRow, maxRow, minCol, maxCol,
      wallCoverage !== undefined ? 2 : 1, wallCoverage, modelOnly)
    if (wallCoverage !== undefined) {
      modelPeakLimit = buildPeakLimitMap(data, width, height, minRow, maxRow, minCol, maxCol,
        1, wallCoverage, modelOnly)
    }
    const raiseCell = (idx: number, z: number, coverageBit: CoverageBit): void => {
      if (wallCoverage !== undefined && modelOnly !== undefined) {
        const coverage = wallCoverage[idx]
        if (coverageBit === 2) {
          // A clipped wall contribution never changes the model-only height: the
          // centre samples already recorded it, and `data` may hold an earlier
          // clipped raise (issue #1095 slice D).
          wallCoverage[idx] = coverage | 2
        } else {
          if ((coverage & 2) !== 0 && z > modelOnly[idx]) modelOnly[idx] = z
          wallCoverage[idx] |= 1
        }
      }
      if (z > data[idx]) data[idx] = z
    }
    for (let k = 0; k < candidateCount; k++) {
      const i = tris[k]
      const coverageBit: CoverageBit = i >= wallStartIndex ? 2 : 1
      const limit = coverageBit === 1 && modelPeakLimit !== undefined ? modelPeakLimit : peakLimit
      const z = maxes[k]
      const cell = cells[k]
      if (cell >= 0) {
        // The whole triangle lies in one cell, so its clipped maximum is its
        // global maximum and most fine-mesh triangles take this path.
        if (z > limit[cell] + peakThreshold) raiseCell(cell, z, coverageBit)
        continue
      }
      const b = k * 4
      const colStart = boxes[b]
      const colEnd = boxes[b + 1]
      const rowStart = boxes[b + 2]
      const rowEnd = boxes[b + 3]
      // The global maximum is an upper bound for every clipped maximum. One
      // comparison per overlapped cell rejects the smooth-surface candidates
      // before any projection is paid for.
      let possible = false
      for (let row = rowStart; row <= rowEnd && !possible; row++) {
        for (let col = colStart; col <= colEnd; col++) {
          if (z > limit[row * width + col] + peakThreshold) {
            possible = true
            break
          }
        }
      }
      if (!possible) continue
      const i0 = index[i] * 3
      const i1 = index[i + 1] * 3
      const i2 = index[i + 2] * 3
      const v0x = positions[i0], v0y = positions[i0 + 1], v0z = positions[i0 + 2]
      const v1x = positions[i1], v1y = positions[i1 + 1], v1z = positions[i1 + 2]
      const v2x = positions[i2], v2y = positions[i2 + 1], v2z = positions[i2 + 2]
      const e0x = v1x - v0x, e0y = v1y - v0y
      const e1x = v2x - v0x, e1y = v2y - v0y
      if (Math.abs(e0x * e1y - e0y * e1x) < 1e-15) continue
      for (let row = rowStart; row <= rowEnd; row++) {
        for (let col = colStart; col <= colEnd; col++) {
          const idx = row * width + col
          if (!(z > limit[idx] + peakThreshold)) continue
          const cellMinX = bbox.minX + col * cellSize
          const cellMinY = bbox.minY + row * cellSize
          const exact = triangleMaxZInCell(v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
            cellMinX, cellMinY, cellMinX + cellSize, cellMinY + cellSize)
          if (exact === Number.NEGATIVE_INFINITY) continue
          if (!(exact > limit[idx] + peakThreshold)) continue
          raiseCell(idx, exact, coverageBit)
        }
      }
    }
  }
  return {
    data, width, height, originX: bbox.minX, originY: bbox.minY, cellSize,
    ...(options?.trackCellRise ? { cellRise } : null),
    ...(wallCoverage !== undefined ? { wallCoverage } : null),
    ...(modelOnly !== undefined ? { modelOnly } : null),
  }
}

export const HEIGHTMAP_PARALLEL_MIN_TRIS = 50_000
export const HEIGHTMAP_PARALLEL_MIN_CELLS = 120_000

export interface BuildHeightMapAsyncOptions {
  readonly surfaceBatchPool?: SurfaceComputePoolProvider
  readonly contextKey?: string
  readonly signal?: AbortSignal
  /** Force non-SAB band copy path even when `SharedArrayBuffer` is available (for parity tests). */
  readonly forceNonSab?: boolean
}

export interface HeightMapBandSetup {
  readonly positions: Float32Array
  readonly index: Uint32Array
  readonly originX: number
  readonly originY: number
  readonly cellSize: number
  readonly width: number
  readonly height: number
  readonly minRow: number
  readonly maxRow: number
  readonly minCol: number
  readonly maxCol: number
  readonly wallStart?: number
  readonly trackCellRise: boolean
}

export interface HeightMapBandJob {
  readonly bandMinRow: number
  readonly bandMaxRow: number
  /**
   * Optional per-call SharedArrayBuffer targets passed on each job (never on
   * cached `setup`) so repeated `buildHeightMapAsync` calls with the same
   * `contextKey` always write into their own freshly allocated buffers.
   */
  readonly sabData: Float32Array | null
  readonly sabWallCoverage: Uint8Array | null
  readonly sabModelOnly: Float32Array | null
}

export interface HeightMapBandResult {
  readonly bandMinRow: number
  readonly bandMaxRow: number
  readonly cellRise: number
  readonly bandData?: Float32Array
  readonly bandWallCoverage?: Uint8Array
  readonly bandModelOnly?: Float32Array
  readonly candidateTris?: Int32Array
  readonly candidateMaxZ?: Float64Array
  readonly candidateCells?: Int32Array
  readonly candidateBoxes?: Int32Array
}

const sabMeshMirrorCache = new WeakMap<
  Float32Array,
  WeakMap<Uint32Array, { readonly positions: Float32Array; readonly index: Uint32Array }>
>()

export function getSabBackedMeshBuffers(
  positions: Float32Array,
  index: Uint32Array,
): { readonly positions: Float32Array; readonly index: Uint32Array } {
  if (!isSharedMemoryAvailable()) return { positions, index }
  const posIsSab = typeof SharedArrayBuffer === 'function' && positions.buffer instanceof SharedArrayBuffer
  const idxIsSab = typeof SharedArrayBuffer === 'function' && index.buffer instanceof SharedArrayBuffer
  if (posIsSab && idxIsSab) return { positions, index }
  let byIndex = sabMeshMirrorCache.get(positions)
  const cached = byIndex?.get(index)
  if (cached) return cached
  const sabPos = posIsSab
    ? positions
    : (() => {
        const out = new Float32Array(new SharedArrayBuffer(positions.byteLength))
        out.set(positions)
        return out
      })()
  const sabIdx = idxIsSab
    ? index
    : (() => {
        const out = new Uint32Array(new SharedArrayBuffer(index.byteLength))
        out.set(index)
        return out
      })()
  const pair = { positions: sabPos, index: sabIdx }
  if (!byIndex) {
    byIndex = new WeakMap()
    sabMeshMirrorCache.set(positions, byIndex)
  }
  byIndex.set(index, pair)
  return pair
}

export function createHeightMapBandKernelInstance(
  setup: HeightMapBandSetup,
): ComputeKernelInstance<HeightMapBandJob, HeightMapBandResult> {
  const {
    positions,
    index,
    originX,
    originY,
    cellSize,
    width,
    height,
    minRow,
    maxRow,
    minCol,
    maxCol,
    wallStart,
    trackCellRise,
  } = setup
  const triangleCount = Math.floor(index.length / 3)
  const wallStartIndex = wallStart !== undefined ? wallStart * 3 : Infinity
  const hasWalls = wallStart !== undefined
  const invCellSize = 1 / cellSize

  return {
    run(jobs: readonly ComputeJob<HeightMapBandJob>[]): ComputeJobResult<HeightMapBandResult>[] {
      return jobs.map((job) => {
        const { bandMinRow, bandMaxRow, sabData, sabWallCoverage, sabModelOnly } = job.payload
        const bandRows = Math.max(0, bandMaxRow - bandMinRow + 1)
        const bandCells = bandRows * width
        const useSab = sabData !== null
        const targetData = useSab ? sabData : new Float32Array(bandCells).fill(-Infinity)
        const targetWall = hasWalls
          ? (useSab ? sabWallCoverage! : new Uint8Array(bandCells))
          : undefined
        const targetModelOnly = hasWalls
          ? (useSab ? sabModelOnly! : new Float32Array(bandCells).fill(-Infinity))
          : undefined
        const rowBaseOffset = useSab ? 0 : bandMinRow

        let cellRise = 0
        let candTris: number[] | null = null
        let candMaxZ: number[] | null = null
        let candCells: number[] | null = null
        let candBoxes: number[] | null = null

        for (let t = 0; t < triangleCount; t += 1) {
          const i = t * 3
          const i0 = index[i] * 3
          const i1 = index[i + 1] * 3
          const i2 = index[i + 2] * 3

          const v0y = positions[i0 + 1], v1y = positions[i1 + 1], v2y = positions[i2 + 1]
          const tMinY = v0y < v1y ? (v0y < v2y ? v0y : v2y) : (v1y < v2y ? v1y : v2y)
          const tMaxY = v0y > v1y ? (v0y > v2y ? v0y : v2y) : (v1y > v2y ? v1y : v2y)
          const fullRowStart = Math.max(0, Math.floor((tMinY - originY) * invCellSize))
          const fullRowEnd = Math.min(height - 1, Math.floor((tMaxY - originY) * invCellSize))
          const winRowStart = Math.max(minRow, fullRowStart)
          const winRowEnd = Math.min(maxRow, fullRowEnd)
          if (winRowEnd < bandMinRow || winRowStart > bandMaxRow || winRowStart > winRowEnd) continue

          const v0x = positions[i0], v1x = positions[i1], v2x = positions[i2]
          const tMinX = v0x < v1x ? (v0x < v2x ? v0x : v2x) : (v1x < v2x ? v1x : v2x)
          const tMaxX = v0x > v1x ? (v0x > v2x ? v0x : v2x) : (v1x > v2x ? v1x : v2x)
          const fullColStart = Math.max(0, Math.floor((tMinX - originX) * invCellSize))
          const fullColEnd = Math.min(width - 1, Math.floor((tMaxX - originX) * invCellSize))
          const colStart = Math.max(minCol, fullColStart)
          const colEnd = Math.min(maxCol, fullColEnd)
          if (colStart > colEnd) continue

          const e0x = v1x - v0x, e0y = v1y - v0y
          const e1x = v2x - v0x, e1y = v2y - v0y
          const denom = e0x * e1y - e0y * e1x
          if (Math.abs(denom) < 1e-15) continue

          const v0z = positions[i0 + 2], v1z = positions[i1 + 2], v2z = positions[i2 + 2]
          const coverageBit: CoverageBit = i >= wallStartIndex ? 2 : 1
          let triangleRise = 0
          if (trackCellRise) {
            const dz0 = v1z - v0z
            const dz1 = v2z - v0z
            const dzdx = (dz0 * e1y - dz1 * e0y) / denom
            const dzdy = (dz1 * e0x - dz0 * e1x) / denom
            const rise = (Math.abs(dzdx) + Math.abs(dzdy)) * cellSize / 2
            if (Number.isFinite(rise)) triangleRise = rise
          }

          const localRowStart = Math.max(bandMinRow, winRowStart)
          const localRowEnd = Math.min(bandMaxRow, winRowEnd)
          let touchedInBand = false
          for (let row = localRowStart; row <= localRowEnd; row += 1) {
            const cy = originY + (row + 0.5) * cellSize
            const py = cy - v0y
            const rowOff = (row - rowBaseOffset) * width
            for (let col = colStart; col <= colEnd; col += 1) {
              const cx = originX + (col + 0.5) * cellSize
              const px = cx - v0x
              const u = (px * e1y - py * e1x) / denom
              const v = (py * e0x - px * e0y) / denom
              if (u < 0 || v < 0 || u + v > 1) continue

              const w = 1 - u - v
              const z = w * v0z + u * v1z + v * v2z
              const idx = rowOff + col
              if (targetWall !== undefined && targetModelOnly !== undefined) {
                const coverage = targetWall[idx]
                if (coverageBit === 2) {
                  if ((coverage & 2) === 0) targetModelOnly[idx] = targetData[idx]
                  targetWall[idx] = coverage | 2
                } else {
                  if ((coverage & 2) !== 0 && z > targetModelOnly[idx]) targetModelOnly[idx] = z
                  targetWall[idx] |= 1
                }
              }
              if (z > targetData[idx]) targetData[idx] = z
              touchedInBand = true
            }
          }

          if (touchedInBand) {
            if (triangleRise > cellRise) cellRise = triangleRise
            continue
          }

          // Owner-band rule: only the band containing `winRowStart` checks
          // whether this triangle is a no-centre clip candidate, preventing
          // duplicate candidates across adjacent row-bands.
          if (winRowStart < bandMinRow || winRowStart > bandMaxRow) continue

          let touchedOutsideBand = false
          if (
            fullColStart < colStart
            || fullColEnd > colEnd
            || fullRowStart < localRowStart
            || fullRowEnd > localRowEnd
          ) {
            for (let row = fullRowStart; row <= fullRowEnd && !touchedOutsideBand; row += 1) {
              const rowInBand = row >= localRowStart && row <= localRowEnd
              const cy = originY + (row + 0.5) * cellSize
              const py = cy - v0y
              for (let col = fullColStart; col <= fullColEnd; col += 1) {
                if (rowInBand && col >= colStart && col <= colEnd) continue
                const cx = originX + (col + 0.5) * cellSize
                const px = cx - v0x
                const u = (px * e1y - py * e1x) / denom
                const v = (py * e0x - px * e0y) / denom
                if (u >= 0 && v >= 0 && u + v <= 1) {
                  touchedOutsideBand = true
                  break
                }
              }
            }
          }
          if (touchedOutsideBand) continue

          if (candTris === null) {
            candTris = []
            candMaxZ = []
            candCells = []
            candBoxes = []
          }
          const triangleMaxZ = v0z > v1z ? (v0z > v2z ? v0z : v2z) : (v1z > v2z ? v1z : v2z)
          const singleCell = colStart === colEnd && winRowStart === winRowEnd
            && tMinX >= originX + colStart * cellSize
            && tMaxX <= originX + (colStart + 1) * cellSize
            && tMinY >= originY + winRowStart * cellSize
            && tMaxY <= originY + (winRowStart + 1) * cellSize
          candTris.push(i)
          candMaxZ!.push(triangleMaxZ)
          candCells!.push(singleCell ? winRowStart * width + colStart : -1)
          candBoxes!.push(colStart, colEnd, winRowStart, winRowEnd)
        }

        return {
          jobIndex: job.jobIndex,
          payload: {
            bandMinRow,
            bandMaxRow,
            cellRise,
            ...(useSab ? {} : { bandData: targetData }),
            ...(!useSab && targetWall !== undefined ? { bandWallCoverage: targetWall } : {}),
            ...(!useSab && targetModelOnly !== undefined ? { bandModelOnly: targetModelOnly } : {}),
            ...(candTris !== null
              ? {
                  candidateTris: Int32Array.from(candTris),
                  candidateMaxZ: Float64Array.from(candMaxZ!),
                  candidateCells: Int32Array.from(candCells!),
                  candidateBoxes: Int32Array.from(candBoxes!),
                }
              : {}),
          },
        }
      })
    },
  }
}

export async function buildHeightMapAsync(
  positions: Float32Array,
  index: Uint32Array,
  bbox: { minX: number; maxX: number; minY: number; maxY: number },
  cellSize: number,
  options?: HeightMapBuildOptions,
  asyncOptions?: BuildHeightMapAsyncOptions,
): Promise<HeightMap> {
  if (asyncOptions?.signal?.aborted) {
    const err = new Error('HeightMap build aborted')
    err.name = 'AbortError'
    throw err
  }
  const width = Math.max(1, Math.ceil((bbox.maxX - bbox.minX) / cellSize))
  const height = Math.max(1, Math.ceil((bbox.maxY - bbox.minY) / cellSize))
  const cellCount = width * height
  const triangleCount = options?.triangles ? options.triangles.length : Math.floor(index.length / 3)
  const minRow = Math.max(0, options?.window?.minRow ?? 0)
  const maxRow = Math.min(height - 1, options?.window?.maxRow ?? height - 1)
  const minCol = Math.max(0, options?.window?.minCol ?? 0)
  const maxCol = Math.min(width - 1, options?.window?.maxCol ?? width - 1)
  const activeRows = Math.max(0, maxRow - minRow + 1)

  if (
    !asyncOptions?.surfaceBatchPool
    || options?.triangles !== undefined
    || minRow > maxRow
    || minCol > maxCol
    || activeRows < 16
    || triangleCount < HEIGHTMAP_PARALLEL_MIN_TRIS
    || cellCount < HEIGHTMAP_PARALLEL_MIN_CELLS
  ) {
    return buildHeightMap(positions, index, bbox, cellSize, options)
  }

  const useShared = !asyncOptions.forceNonSab && isSharedMemoryAvailable()
  const data = useShared
    ? new Float32Array(new SharedArrayBuffer(cellCount * Float32Array.BYTES_PER_ELEMENT))
    : new Float32Array(cellCount)
  data.fill(-Infinity)

  const wallStart = options?.wallTriangleStart
  const wallCoverage = wallStart !== undefined
    ? (useShared ? new Uint8Array(new SharedArrayBuffer(cellCount)) : new Uint8Array(cellCount))
    : undefined
  const modelOnly = wallStart !== undefined
    ? (useShared
        ? new Float32Array(new SharedArrayBuffer(cellCount * Float32Array.BYTES_PER_ELEMENT))
        : new Float32Array(cellCount)
      ).fill(-Infinity)
    : undefined

  const meshForWorkers = useShared ? getSabBackedMeshBuffers(positions, index) : { positions, index }
  const setup: HeightMapBandSetup = {
    positions: meshForWorkers.positions,
    index: meshForWorkers.index,
    originX: bbox.minX,
    originY: bbox.minY,
    cellSize,
    width,
    height,
    minRow,
    maxRow,
    minCol,
    maxCol,
    ...(wallStart !== undefined ? { wallStart } : {}),
    trackCellRise: Boolean(options?.trackCellRise),
  }

  const bandCount = Math.min(6, Math.max(2, Math.ceil(activeRows / 64)))
  const rowsPerBand = Math.ceil(activeRows / bandCount)
  const sabDataTarget = useShared ? data : null
  const sabWallTarget = useShared && wallCoverage !== undefined ? wallCoverage : null
  const sabModelOnlyTarget = useShared && modelOnly !== undefined ? modelOnly : null
  const jobs: ComputeJob<HeightMapBandJob>[] = []
  for (let r = minRow; r <= maxRow; r += rowsPerBand) {
    jobs.push({
      jobIndex: jobs.length,
      payload: {
        bandMinRow: r,
        bandMaxRow: Math.min(maxRow, r + rowsPerBand - 1),
        sabData: sabDataTarget,
        sabWallCoverage: sabWallTarget,
        sabModelOnly: sabModelOnlyTarget,
      },
    })
  }

  const meshFp = exactMeshBufferFingerprint(positions, index)
  const resolvedContextKey = `hm:${asyncOptions.contextKey ?? 'default'}:${meshFp}:${bbox.minX},${bbox.minY},${width}x${height}:${cellSize}:${minRow},${maxRow},${minCol},${maxCol}:${wallStart ?? 'n'}:${options?.trackCellRise ? 1 : 0}:${useShared ? 'sab' : 'copy'}`

  const bandResults = await runSurfaceKernelBatch<HeightMapBandSetup, HeightMapBandJob, HeightMapBandResult>(
    asyncOptions.surfaceBatchPool,
    SURFACE_KERNEL_IDS.heightMapBands,
    setup,
    jobs,
    createHeightMapBandKernelInstance,
    { contextKey: resolvedContextKey, signal: asyncOptions.signal },
  )

  let cellRise = 0
  let totalCandidates = 0
  for (let b = 0; b < bandResults.length; b += 1) {
    const res = bandResults[b].payload
    if (res.cellRise > cellRise) cellRise = res.cellRise
    if (!useShared && res.bandData) {
      const dstOffset = res.bandMinRow * width
      data.set(res.bandData, dstOffset)
      if (wallCoverage && res.bandWallCoverage) wallCoverage.set(res.bandWallCoverage, dstOffset)
      if (modelOnly && res.bandModelOnly) modelOnly.set(res.bandModelOnly, dstOffset)
    }
    if (res.candidateTris) totalCandidates += res.candidateTris.length
  }

  if (totalCandidates > 0) {
    const wallStartIndex = wallStart !== undefined ? wallStart * 3 : Infinity
    const peakThreshold = thinFeaturePeakThreshold(cellSize)
    const peakLimit = buildPeakLimitMap(data, width, height, minRow, maxRow, minCol, maxCol,
      wallCoverage !== undefined ? 2 : 1, wallCoverage, modelOnly)
    const modelPeakLimit = wallCoverage !== undefined
      ? buildPeakLimitMap(data, width, height, minRow, maxRow, minCol, maxCol, 1, wallCoverage, modelOnly)
      : undefined
    const raiseCell = (idx: number, z: number, coverageBit: CoverageBit): void => {
      if (wallCoverage !== undefined && modelOnly !== undefined) {
        const coverage = wallCoverage[idx]
        if (coverageBit === 2) {
          wallCoverage[idx] = coverage | 2
        } else {
          if ((coverage & 2) !== 0 && z > modelOnly[idx]) modelOnly[idx] = z
          wallCoverage[idx] |= 1
        }
      }
      if (z > data[idx]) data[idx] = z
    }
    const passCount = wallCoverage !== undefined ? 2 : 1
    for (let pass = 0; pass < passCount; pass += 1) {
      const targetCoverageBit: CoverageBit | 0 = passCount === 2 ? (pass === 0 ? 1 : 2) : 0
      for (let b = 0; b < bandResults.length; b += 1) {
        const res = bandResults[b].payload
        const tris = res.candidateTris
        const maxes = res.candidateMaxZ
        const cells = res.candidateCells
        const boxes = res.candidateBoxes
        if (!tris || !maxes || !cells || !boxes) continue
        for (let k = 0; k < tris.length; k += 1) {
          const i = tris[k]
          const coverageBit: CoverageBit = i >= wallStartIndex ? 2 : 1
          if (targetCoverageBit !== 0 && coverageBit !== targetCoverageBit) continue
          const limit = coverageBit === 1 && modelPeakLimit !== undefined ? modelPeakLimit : peakLimit
          const z = maxes[k]
          const cell = cells[k]
          if (cell >= 0) {
            if (z > limit[cell] + peakThreshold) raiseCell(cell, z, coverageBit)
            continue
          }
          const bo = k * 4
          const colStart = boxes[bo]
          const colEnd = boxes[bo + 1]
          const rowStart = boxes[bo + 2]
          const rowEnd = boxes[bo + 3]
          let possible = false
          for (let row = rowStart; row <= rowEnd && !possible; row += 1) {
            for (let col = colStart; col <= colEnd; col += 1) {
              if (z > limit[row * width + col] + peakThreshold) {
                possible = true
                break
              }
            }
          }
          if (!possible) continue
          const i0 = index[i] * 3
          const i1 = index[i + 1] * 3
          const i2 = index[i + 2] * 3
          const v0x = positions[i0], v0y = positions[i0 + 1], v0z = positions[i0 + 2]
          const v1x = positions[i1], v1y = positions[i1 + 1], v1z = positions[i1 + 2]
          const v2x = positions[i2], v2y = positions[i2 + 1], v2z = positions[i2 + 2]
          const e0x = v1x - v0x, e0y = v1y - v0y
          const e1x = v2x - v0x, e1y = v2y - v0y
          if (Math.abs(e0x * e1y - e0y * e1x) < 1e-15) continue
          for (let row = rowStart; row <= rowEnd; row += 1) {
            for (let col = colStart; col <= colEnd; col += 1) {
              const idx = row * width + col
              if (!(z > limit[idx] + peakThreshold)) continue
              const cellMinX = bbox.minX + col * cellSize
              const cellMinY = bbox.minY + row * cellSize
              const exact = triangleMaxZInCell(v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
                cellMinX, cellMinY, cellMinX + cellSize, cellMinY + cellSize)
              if (exact === Number.NEGATIVE_INFINITY) continue
              if (!(exact > limit[idx] + peakThreshold)) continue
              raiseCell(idx, exact, coverageBit)
            }
          }
        }
      }
    }
  }

  return {
    data, width, height, originX: bbox.minX, originY: bbox.minY, cellSize,
    ...(options?.trackCellRise ? { cellRise } : null),
    ...(wallCoverage !== undefined ? { wallCoverage } : null),
    ...(modelOnly !== undefined ? { modelOnly } : null),
  }
}

const IDENTITY_HEIGHTMAP_MATRIX = { a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 } as const

class CachedHeightMapView extends Map<string, HeightMap> {
  private readonly workerKeys = new Map<string, string>()

  registerWorkerKey(localKey: string, workerKey: string): void {
    this.workerKeys.set(localKey, workerKey)
  }

  override get size(): number {
    let count = 0
    for (const workerKey of this.workerKeys.values()) {
      if (getCachedArtifact<HeightMap>(workerKey) !== undefined) count += 1
    }
    return count
  }

  override has(key: string): boolean {
    return this.get(key) !== undefined
  }

  override get(key: string): HeightMap | undefined {
    const workerKey = this.workerKeys.get(key)
    if (workerKey !== undefined) {
      const cached = getCachedArtifact<HeightMap>(workerKey)
      if (cached !== undefined) return cached
    }
    return super.get(key)
  }

  override *values(): MapIterator<HeightMap> {
    for (const workerKey of this.workerKeys.values()) {
      const cached = getCachedArtifact<HeightMap>(workerKey)
      if (cached !== undefined) yield cached
    }
  }

  override *entries(): MapIterator<[string, HeightMap]> {
    for (const [localKey, workerKey] of this.workerKeys.entries()) {
      const cached = getCachedArtifact<HeightMap>(workerKey)
      if (cached !== undefined) yield [localKey, cached]
    }
  }

  override [Symbol.iterator](): MapIterator<[string, HeightMap]> {
    return this.entries()
  }
}

function heightMapCacheKey(
  bbox: { minX: number; maxX: number; minY: number; maxY: number },
  cellSize: number,
): string {
  return [
    bbox.minX,
    bbox.maxX,
    bbox.minY,
    bbox.maxY,
    cellSize,
  ].map((value) => value.toFixed(6)).join('|')
}

function estimateHeightMapBytes(heightMap: HeightMap): number {
  return (
    64
    + heightMap.data.byteLength
    + (heightMap.wallCoverage?.byteLength ?? 0)
    + (heightMap.modelOnly?.byteLength ?? 0)
  )
}

export function getCachedHeightMap(
  host: FinishSurfaceParallelCacheHost,
  positions: Float32Array,
  index: Uint32Array,
  bbox: { minX: number; maxX: number; minY: number; maxY: number },
  cellSize: number,
): HeightMap {
  const localKey = heightMapCacheKey(bbox, cellSize)
  const existingMap = host.finishHeightMapCache
  if (existingMap && !(existingMap instanceof CachedHeightMapView)) {
    const legacyCached = existingMap.get(localKey)
    if (legacyCached) return legacyCached
  }

  const meshHash = exactMeshBufferFingerprint(positions, index)
  const workerKey = buildWorkerGeometryCacheKey({
    kind: 'heightMap',
    definitionId: 'mesh-heightmap',
    meshHash,
    transform: IDENTITY_HEIGHTMAP_MATRIX,
    zTop: 0,
    zBottom: 0,
    query: { cellSize, bbox },
  })
  const heightMap = getOrBuildCachedArtifact(
    workerKey,
    () => buildHeightMap(positions, index, bbox, cellSize),
    { estimateBytes: estimateHeightMapBytes },
  )

  if (!Object.isFrozen(host)) {
    if (!host.finishHeightMapCache) {
      const view = new CachedHeightMapView()
      view.registerWorkerKey(localKey, workerKey)
      host.finishHeightMapCache = view
    } else if (host.finishHeightMapCache instanceof CachedHeightMapView) {
      host.finishHeightMapCache.registerWorkerKey(localKey, workerKey)
    } else {
      host.finishHeightMapCache.set(localKey, heightMap)
    }
  }
  return heightMap
}

export async function getCachedHeightMapAsync(
  host: FinishSurfaceParallelCacheHost,
  positions: Float32Array,
  index: Uint32Array,
  bbox: { minX: number; maxX: number; minY: number; maxY: number },
  cellSize: number,
  asyncOptions?: BuildHeightMapAsyncOptions,
): Promise<HeightMap> {
  const localKey = heightMapCacheKey(bbox, cellSize)
  const existingMap = host.finishHeightMapCache
  if (existingMap && !(existingMap instanceof CachedHeightMapView)) {
    const legacyCached = existingMap.get(localKey)
    if (legacyCached) return legacyCached
  }

  const meshHash = exactMeshBufferFingerprint(positions, index)
  const workerKey = buildWorkerGeometryCacheKey({
    kind: 'heightMap',
    definitionId: 'mesh-heightmap',
    meshHash,
    transform: IDENTITY_HEIGHTMAP_MATRIX,
    zTop: 0,
    zBottom: 0,
    query: { cellSize, bbox },
  })
  const heightMap = await getOrBuildCachedArtifactAsync(
    workerKey,
    () => buildHeightMapAsync(positions, index, bbox, cellSize, undefined, asyncOptions),
    { estimateBytes: estimateHeightMapBytes },
  )

  if (!Object.isFrozen(host)) {
    if (!host.finishHeightMapCache) {
      const view = new CachedHeightMapView()
      view.registerWorkerKey(localKey, workerKey)
      host.finishHeightMapCache = view
    } else if (host.finishHeightMapCache instanceof CachedHeightMapView) {
      host.finishHeightMapCache.registerWorkerKey(localKey, workerKey)
    } else {
      host.finishHeightMapCache.set(localKey, heightMap)
    }
  }
  return heightMap
}

const pyramidCutterProfileCache = new WeakMap<NormalizedTool, PyramidCutterProfile>()

function getPyramidCutterProfile(tool: NormalizedTool): PyramidCutterProfile {
  const cached = pyramidCutterProfileCache.get(tool)
  if (cached !== undefined) return cached
  let profile: PyramidCutterProfile
  if (tool.type === 'ball_endmill') {
    profile = { kind: 'ball', radius: tool.radius }
  } else if (tool.type === 'v_bit' && tool.vBitAngle && tool.vBitAngle > 0) {
    profile = {
      kind: 'v_bit',
      radius: tool.radius,
      cotHalfAngle: 1 / Math.tan(((tool.vBitAngle / 2) * Math.PI) / 180),
    }
  } else {
    profile = { kind: 'flat', radius: tool.radius }
  }
  pyramidCutterProfileCache.set(tool, profile)
  return profile
}

const taperedBallPyramidProfileCache = new WeakMap<TaperedBallProfile, PyramidCutterProfile>()

function getTaperedBallPyramidProfile(profile: TaperedBallProfile): PyramidCutterProfile {
  const cached = taperedBallPyramidProfileCache.get(profile)
  if (cached !== undefined) return cached
  const built: PyramidCutterProfile = {
    kind: 'tapered_ball',
    shankRadius: profile.outerRadius,
    tipRadius: profile.tipRadius,
    cotTaperAngle: profile.cotBeta,
    cuttingLength: profile.cuttingLength,
    tanRadius: profile.tanRadius,
    fluteTopRadius: profile.fluteTopRadius,
    coneOffset: profile.apexOffset,
  }
  taperedBallPyramidProfileCache.set(profile, built)
  return built
}

function taperedBallSafeToolTipZAt(
  x: number,
  y: number,
  heightMap: HeightMap,
  profile: TaperedBallProfile,
  pad: number,
  shankTracker?: { hit: boolean },
): number {
  const { width, height, originX, originY, cellSize, data, wallCoverage, modelOnly } = heightMap
  const toolRadius = profile.outerRadius
  const radiusSq = toolRadius * toolRadius
  const neighbourRadius = toolRadius + pad
  const neighborCells = Math.ceil(neighbourRadius / cellSize)
  if (neighborCells >= 8) {
    return queryPyramidToolTipZ(
      x,
      y,
      heightMap,
      getCachedHeightMapPyramid(heightMap),
      getTaperedBallPyramidProfile(profile),
      pad,
      undefined,
      shankTracker,
    )
  }
  const col = Math.floor((x - originX) / cellSize)
  const row = Math.floor((y - originY) / cellSize)
  const minC = col - neighborCells > 0 ? col - neighborCells : 0
  const maxC = col + neighborCells < width - 1 ? col + neighborCells : width - 1
  const minR = row - neighborCells > 0 ? row - neighborCells : 0
  const maxR = row + neighborCells < height - 1 ? row + neighborCells : height - 1
  if (minC > maxC || minR > maxR) return Number.NEGATIVE_INFINITY

  let bestFluteZ = Number.NEGATIVE_INFINITY
  let bestShankZ = Number.NEGATIVE_INFINITY
  let safeZ = Number.NEGATIVE_INFINITY
  const checkShank = profile.fluteTopRadius < profile.outerRadius - 1e-12
  const trackShank = shankTracker !== undefined && checkShank
  const rowChords = getCachedCircularRowChords(neighbourRadius, cellSize)
  const pyramid = getCachedHeightBlockPyramid(heightMap)
  let seededCenter = false

  if (row >= minR && row <= maxR && col >= minC && col <= maxC) {
    seededCenter = true
    const idx = row * width + col
    let centerZ = data[idx]
    const cx = originX + (col + 0.5) * cellSize
    const cy = originY + (row + 0.5) * cellSize
    const dSq = (cx - x) * (cx - x) + (cy - y) * (cy - y)
    const coverage = wallCoverage?.[idx]
    if (pad > 0 && coverage !== undefined && (coverage & 2) !== 0 && dSq > radiusSq) {
      centerZ = modelOnly?.[idx] ?? Number.NEGATIVE_INFINITY
    }
    if (Number.isFinite(centerZ)) {
      const d = pad > 0 ? Math.max(0, Math.sqrt(dSq) - pad) : Math.sqrt(dSq)
      if (d <= toolRadius) {
        if (d <= profile.fluteTopRadius) {
          const z = centerZ - taperedBallSurfaceOffset(profile, d)
          bestFluteZ = z
          safeZ = z
        } else if (checkShank) {
          const z = centerZ - profile.cuttingLength
          bestShankZ = z
          safeZ = z
        }
      }
    }
  }

  const bCols = pyramid.cols
  const blockMaxZ = pyramid.maxZ
  const br0 = minR >> 2
  const br1 = maxR >> 2
  const bc0 = minC >> 2
  const bc1 = maxC >> 2
  const eps = 1e-11

  for (let br = br0; br <= br1; br += 1) {
    const rStart = (br << 2) < minR ? minR : (br << 2)
    const rEnd = (br << 2) + 3 > maxR ? maxR : (br << 2) + 3
    const minDr = row < rStart ? rStart - row : row > rEnd ? row - rEnd : 0
    const maxDcInBlockRow = minDr < rowChords.length ? rowChords[minDr] : -1
    if (maxDcInBlockRow < 0) continue

    const bcStart = (col - maxDcInBlockRow) >> 2 > bc0 ? (col - maxDcInBlockRow) >> 2 : bc0
    const bcEnd = (col + maxDcInBlockRow) >> 2 < bc1 ? (col + maxDcInBlockRow) >> 2 : bc1
    if (bcStart > bcEnd) continue

    const yLo = originY + (rStart + 0.5) * cellSize
    const yHi = originY + (rEnd + 0.5) * cellSize
    const dyMin = y < yLo ? yLo - y : y > yHi ? y - yHi : 0
    const dyMinSq = dyMin * dyMin
    const bOff = br * bCols

    for (let bc = bcStart; bc <= bcEnd; bc += 1) {
      const bm = blockMaxZ[bOff + bc]
      const slack = Number.isFinite(safeZ) ? (trackShank ? 1e-9 : eps) * (1 + (safeZ > 0 ? safeZ : -safeZ)) : 0
      if (!Number.isFinite(bm) || bm <= safeZ - slack) continue

      const cStart = (bc << 2) < minC ? minC : (bc << 2)
      const cEnd = (bc << 2) + 3 > maxC ? maxC : (bc << 2) + 3
      const xLo = originX + (cStart + 0.5) * cellSize
      const xHi = originX + (cEnd + 0.5) * cellSize
      const dxMin = x < xLo ? xLo - x : x > xHi ? x - xHi : 0
      const dMinSq = dxMin * dxMin + dyMinSq
      const reachMin = pad > 0 ? Math.max(0, Math.sqrt(dMinSq) - pad) : Math.sqrt(dMinSq)
      if (reachMin > toolRadius + eps) continue

      const minOffset = reachMin <= profile.fluteTopRadius
        ? taperedBallSurfaceOffset(profile, reachMin)
        : checkShank ? profile.cuttingLength : Number.POSITIVE_INFINITY
      if (bm - minOffset <= safeZ - slack) continue

      for (let nr = rStart; nr <= rEnd; nr += 1) {
        const dr = nr >= row ? nr - row : row - nr
        const dcMax = dr < rowChords.length ? rowChords[dr] : -1
        if (dcMax < 0) continue
        const ncLo = col - dcMax > cStart ? col - dcMax : cStart
        const ncHi = col + dcMax < cEnd ? col + dcMax : cEnd
        if (ncLo > ncHi) continue

        const cy = originY + (nr + 0.5) * cellSize
        const dy = cy - y
        const dySq = dy * dy
        const rowOff = nr * width
        for (let nc = ncLo; nc <= ncHi; nc += 1) {
          if (seededCenter && nr === row && nc === col) continue
          const idx = rowOff + nc
          let cellZ = data[idx]
          const cx = originX + (nc + 0.5) * cellSize
          const dx = cx - x
          const dSq = dx * dx + dySq
          const coverage = wallCoverage?.[idx]
          if (pad > 0 && coverage !== undefined && (coverage & 2) !== 0 && dSq > radiusSq) {
            cellZ = modelOnly?.[idx] ?? Number.NEGATIVE_INFINITY
          }
          if (!Number.isFinite(cellZ) || cellZ <= safeZ - slack) continue
          if (pad === 0 && dSq > radiusSq) continue
          const d = pad > 0 ? Math.max(0, Math.sqrt(dSq) - pad) : Math.sqrt(dSq)
          if (d > toolRadius) continue
          if (d <= profile.fluteTopRadius) {
            const z = cellZ - taperedBallSurfaceOffset(profile, d)
            if (z > bestFluteZ) bestFluteZ = z
            if (z > safeZ) safeZ = z
          } else if (checkShank) {
            const z = cellZ - profile.cuttingLength
            if (z > bestShankZ) bestShankZ = z
            if (z > safeZ) safeZ = z
          }
        }
      }
    }
  }
  if (shankTracker && bestShankZ > bestFluteZ + 1e-9) {
    shankTracker.hit = true
  }
  return safeZ
}

/**
 * Minimum tool-tip Z at (x, y) given the height map and tool kinematics.
 * Same logic as `applyGougeProtection` but for a single XY query. Returns
 * `-Infinity` if no model cells fall under the tool footprint (free travel).
 */
export function safeToolTipZAt(
  x: number,
  y: number,
  heightMap: HeightMap,
  tool: NormalizedTool,
  /**
   * Half the distance across one cell, when a caller reads the map as an upper
   * bound over each cell's square rather than a point sample (issue #1045 slice
   * F). Any cell whose nearest point can reach the tool is included, and the
   * tool's lift is measured from that nearest point, so the support is an
   * over-estimate of the true one.
   */
  cellPad = 0,
  shankTracker?: { hit: boolean },
): number {
  const pad = cellPad > 0 ? cellPad : 0
  if (tool.type === 'tapered_ball_endmill' && tool.taperedBall) {
    return taperedBallSafeToolTipZAt(x, y, heightMap, tool.taperedBall, pad, shankTracker)
  }
  const profile = getPyramidCutterProfile(tool)
  const neighborCells = Math.ceil((tool.radius + pad) / heightMap.cellSize)
  if (neighborCells >= 8) {
    return queryPyramidToolTipZ(
      x,
      y,
      heightMap,
      getCachedHeightMapPyramid(heightMap),
      profile,
      pad,
      undefined,
      shankTracker,
    )
  }
  const pyramid = getCachedHeightBlockPyramid(heightMap)
  const chords = getCachedCircularRowChords(tool.radius + pad, heightMap.cellSize)
  return safeToolTipZAtWithPyramid(x, y, heightMap, pyramid, profile, pad, chords)
}

/**
 * Sub-samples per cell side for {@link smoothToolTipZAt} (issue #1212). Odd, so
 * the sub-grid contains every cell centre. A lattice read's dip falls with the
 * square of its spacing, so 3 leaves a ninth of the single-sample ripple:
 * 0.00007 in on a 0.025 in cell under a 1/4 in ball, against the 0.000625 in
 * that showed as a honeycomb on the guitar top.
 */
const SUBSAMPLES_PER_CELL = 3

/**
 * The tool-tip Z a sample at `sampleZ` and squared lateral distance `dSq`
 * allows, or -Infinity out of the tool's reach. Written exactly as
 * `safeToolTipZAt` writes it, operation for operation, so the read below
 * reproduces that one bit for bit and can never sit below it by rounding.
 */
function constrainedTipZ(sampleZ: number, dSq: number, tool: NormalizedTool, cotHalfAngle: number): number {
  const radiusSq = tool.radius * tool.radius
  if (dSq > radiusSq) return Number.NEGATIVE_INFINITY
  if (tool.type === 'ball_endmill') return sampleZ - tool.radius + Math.sqrt(radiusSq - dSq)
  if (tool.type === 'tapered_ball_endmill' && tool.taperedBall) {
    const d = Math.sqrt(dSq)
    return d <= tool.taperedBall.fluteTopRadius
      ? sampleZ - taperedBallSurfaceOffset(tool.taperedBall, d)
      : sampleZ - tool.taperedBall.cuttingLength
  }
  return cotHalfAngle > 0 ? sampleZ - Math.sqrt(dSq) * cotHalfAngle : sampleZ
}

export interface StraightSurfaceLinkCheckOptions {
  heightMap: HeightMap
  tool: NormalizedTool
  axialLeave: number
  linkInside: (from: Point, to: Point) => boolean
  retainedCheck: RetainedMaterialCheck | null
  support: ExactCutterSupport | null
  minCutZAtPoint?: (point: Point) => number
}

/**
 * Whether a straight 3D keep-down link between two finishing passes may stay
 * down (issues #773, #1295, #1301, #1354, #1377).
 *
 * Shared by the parallel and constant-scallop strategies so both enforce:
 * - machinable domain (`linkInside`) and retained-material clearance,
 * - at least one interior sample (`steps >= 2`) so sub-half-cell links left by
 *   `buildLiftedLink` are still checked at their midpoint,
 * - `minCutZAtPoint` before mesh finiteness so sloped 3D links bridging an
 *   off-mesh gap over a holding tab cannot sever the tab, and
 * - `smoothToolTipZAt` + exact cliff `support` + `axialLeave` with exact `<`
 *   (no cushion).
 */
export function buildStraightSurfaceLinkCheck(
  options: StraightSurfaceLinkCheckOptions,
): (from: ToolpathPoint, to: ToolpathPoint) => boolean {
  const { heightMap, tool, axialLeave, linkInside, retainedCheck, support, minCutZAtPoint } = options
  const cellSize = heightMap.cellSize
  const spacing = cellSize / 2
  const outerRadius = tool.type === 'tapered_ball_endmill' && tool.taperedBall
    ? tool.taperedBall.outerRadius
    : tool.radius
  const neighborCells = cellSize > 0 ? Math.ceil(outerRadius / cellSize) : 0
  const minLinkLength = 4 * cellSize
  let pyramid: HeightMapPyramid | null = null
  return (from: ToolpathPoint, to: ToolpathPoint): boolean => {
    if (!linkInside(from, to)) return false
    // Exact: a link that dips half a height-map cell into a pocket wall or a
    // plate is a gouge, not sampling noise (issue #773).
    if (retainedCheck !== null && !retainedCheck.segmentIsClear(from, to)) return false
    const dx = to.x - from.x
    const dy = to.y - from.y
    const dz = to.z - from.z
    const length = Math.hypot(dx, dy)
    if (length === 0) return true
    if (length >= minLinkLength && neighborCells >= 12) {
      if (pyramid === null) pyramid = getCachedHeightMapPyramid(heightMap)
      if (segmentClearsPyramid(from, to, heightMap, pyramid, tool, axialLeave, support, minCutZAtPoint)) {
        return true
      }
    }
    const steps = Math.max(2, Math.ceil(length / spacing))
    for (let i = 1; i < steps; i += 1) {
      const t = i / steps
      const x = from.x + dx * t
      const y = from.y + dy * t
      const chordZ = from.z + dz * t
      if (minCutZAtPoint !== undefined) {
        const floorZ = minCutZAtPoint({ x, y })
        if (Number.isFinite(floorZ) && chordZ < floorZ) return false
      }
      const mapped = smoothToolTipZAt(x, y, heightMap, tool)
      const required = support ? support.tipZAt(x, y, mapped) : mapped
      if (!Number.isFinite(required)) continue
      if (chordZ < required + axialLeave) return false
    }
    return true
  }
}

/**
 * Whether a link between two scanlines may stay down (issues #773, #1301,
 * #1354, #1377): delegates to {@link buildStraightSurfaceLinkCheck} so
 * parallel and constant scallop enforce the same smooth-surface, exact-cliff,
 * axial-leave, floor/tab, and sub-half-cell checks with no cushion.
 */
export function buildScanlineLinkCheck(
  heightMap: HeightMap,
  tool: NormalizedTool,
  support: ExactCutterSupport | null,
  linkInside: (from: Point, to: Point) => boolean,
  retainedCheck: RetainedMaterialCheck | null,
  axialLeave = 0,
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
 * Minimum tool-tip Z at (x, y), free of the one-cell ripple `safeToolTipZAt`
 * carries (issue #1212).
 *
 * `safeToolTipZAt` reads each cell as a point at its centre, so its value is a
 * drop-cutter over a lattice of points. It peaks over every cell centre and
 * dips between centres, by up to `(cell / 2)^2 / 2R` along a row for a ball. A
 * pass whose vertices fall alternately on centres and on cell edges -- which
 * marching squares on the centre grid produces for constant scallop -- zigzags
 * by that much from one vertex to the next (0.000625 in for a 0.025 in cell
 * under a 1/4 in ball, the honeycomb #1209's exact shading shows on the guitar
 * top).
 *
 * This finds the cell that read's tool actually touches, then drops the tool
 * again on the raw heights of that cell and its eight neighbours interpolated
 * bilinearly and sampled {@link SUBSAMPLES_PER_CELL} times per cell side. On a
 * smooth surface the finer contact lies within a cell of the coarse one, so
 * nothing farther can win; looking at fewer samples can in any case only lower
 * the result, and the sub-grid holds the contact cell's centre at its own
 * height, so the result is never below `safeToolTipZAt`: no gouge, only filled
 * dips. Sampling the whole footprint finely was measured too, and cost up to 10x
 * the generate time on a steep cone for the same smoothness. Interpolating the
 * cutter-location Z between centres instead was tried first and measured short:
 * on slopes steeper than about `cell / 2R` the centre read follows the uphill
 * cell's sphere and is convex between centres, so it won and the zigzag
 * survived on 29 % of the guitar's vertices. A sub-sample with any non-finite
 * corner is skipped, so the model's edge is not smeared outward.
 *
 * The raise is capped at the deepest dip the single-sample read can have: the
 * tool's drop at `h`, half a cell's diagonal, which is `R - sqrt(R^2 - h^2)` for
 * a ball and `h * cot(half angle)` for a V-bit. Without the cap, a pass beside a
 * cutter-location cliff (a ball standing next to a vertical wall) would ride on
 * the interpolated ramp across the wall's cell, up to a cell's width off the
 * floor at the wall's foot, which leaves stock behind rather than filling
 * ripple. A flat end mill's read does not fall off with distance, so it keeps
 * the direct read.
 */
export function smoothToolTipZAt(
  x: number,
  y: number,
  heightMap: HeightMap,
  tool: NormalizedTool,
  shankTracker?: { hit: boolean },
): number {
  const { width, height, originX, originY, cellSize, data } = heightMap
  const maxRaise = latticeDipBound(cellSize, tool)
  if (!(maxRaise > 0)) return safeToolTipZAt(x, y, heightMap, tool, 0, shankTracker)
  const cotHalfAngle = tool.type === 'v_bit' && tool.vBitAngle && tool.vBitAngle > 0
    ? 1 / Math.tan((tool.vBitAngle / 2) * Math.PI / 180)
    : 0
  const taperedBall = tool.type === 'tapered_ball_endmill' ? tool.taperedBall ?? null : null
  const checkShank = taperedBall !== null && taperedBall.fluteTopRadius < taperedBall.outerRadius - 1e-12
  const fluteTopSq = taperedBall ? taperedBall.fluteTopRadius * taperedBall.fluteTopRadius : 0

  // The single-sample read, as `safeToolTipZAt` computes it with no pad, and
  // the cell it touches, accelerated by #1201 circular row chords + 4x4 max pyramid.
  const radius = taperedBall ? taperedBall.outerRadius : tool.radius
  const radiusSq = radius * radius
  const reach = Math.ceil(radius / cellSize)
  const col = Math.floor((x - originX) / cellSize)
  const row = Math.floor((y - originY) / cellSize)
  const minR = row - reach > 0 ? row - reach : 0
  const maxR = row + reach < height - 1 ? row + reach : height - 1
  const minC = col - reach > 0 ? col - reach : 0
  const maxC = col + reach < width - 1 ? col + reach : width - 1
  if (minR > maxR || minC > maxC) return Number.NEGATIVE_INFINITY

  let direct = Number.NEGATIVE_INFINITY
  let bestFluteDirect = Number.NEGATIVE_INFINITY
  let bestShankDirect = Number.NEGATIVE_INFINITY
  let contactCol = -1
  let contactRow = -1

  const isBall = tool.type === 'ball_endmill'
  const trackShank = shankTracker !== undefined && checkShank
  if (reach >= 8) {
    const contact = queryPyramidSmoothContact(
      x,
      y,
      heightMap,
      getCachedHeightMapPyramid(heightMap),
      toPyramidCutterProfile(tool),
      shankTracker,
    )
    direct = contact.direct
    contactCol = contact.contactCol
    contactRow = contact.contactRow
    bestFluteDirect = contact.bestFluteDirect
    bestShankDirect = contact.bestShankDirect
  } else {
    const cellSlack = trackShank ? 1e-9 : 1e-12
    const pyramid = getCachedHeightBlockPyramid(heightMap)
    const rowChords = getCachedCircularRowChords(radius, cellSize)
    let seededCenter = false

    if (row >= minR && row <= maxR && col >= minC && col <= maxC) {
      seededCenter = true
      const centerZ = data[row * width + col]
      if (Number.isFinite(centerZ)) {
        const dx = originX + (col + 0.5) * cellSize - x
        const dy = originY + (row + 0.5) * cellSize - y
        const dSq = dx * dx + dy * dy
        if (dSq <= radiusSq) {
          const z = constrainedTipZ(centerZ, dSq, tool, cotHalfAngle)
          if (checkShank) {
            if (dSq > fluteTopSq) {
              bestShankDirect = z
            } else {
              bestFluteDirect = z
            }
          }
          direct = z
          contactCol = col
          contactRow = row
        }
      }
    }

    const bCols = pyramid.cols
    const blockMaxZ = pyramid.maxZ
    const br0 = minR >> 2
    const br1 = maxR >> 2
    const bc0 = minC >> 2
    const bc1 = maxC >> 2

    for (let br = br0; br <= br1; br += 1) {
      const rStart = (br << 2) < minR ? minR : (br << 2)
      const rEnd = (br << 2) + 3 > maxR ? maxR : (br << 2) + 3
      const minDr = row < rStart ? rStart - row : row > rEnd ? row - rEnd : 0
      const maxDcInBlockRow = minDr < rowChords.length ? rowChords[minDr] : -1
      if (maxDcInBlockRow < 0) continue

      const bcStart = (col - maxDcInBlockRow) >> 2 > bc0 ? (col - maxDcInBlockRow) >> 2 : bc0
      const bcEnd = (col + maxDcInBlockRow) >> 2 < bc1 ? (col + maxDcInBlockRow) >> 2 : bc1
      if (bcStart > bcEnd) continue

      const yLo = originY + (rStart + 0.5) * cellSize
      const yHi = originY + (rEnd + 0.5) * cellSize
      const dyMin = y < yLo ? yLo - y : y > yHi ? y - yHi : 0
      const dyMinSq = dyMin * dyMin
      const bOff = br * bCols

      for (let bc = bcStart; bc <= bcEnd; bc += 1) {
        const bm = blockMaxZ[bOff + bc]
        if (!Number.isFinite(bm) || !(bm + cellSlack > direct)) continue

        const cStart = (bc << 2) < minC ? minC : (bc << 2)
        const cEnd = (bc << 2) + 3 > maxC ? maxC : (bc << 2) + 3
        const xLo = originX + (cStart + 0.5) * cellSize
        const xHi = originX + (cEnd + 0.5) * cellSize
        const dxMin = x < xLo ? xLo - x : x > xHi ? x - xHi : 0
        const dMinSq = dxMin * dxMin + dyMinSq
        if (dMinSq > radiusSq + 1e-11 * radiusSq) continue

        const pruneSlack = Number.isFinite(direct) ? (trackShank ? 1e-9 : 1e-11) * (1 + (direct > 0 ? direct : -direct)) : 0
        if (isBall) {
          const u = radius + direct - bm - pruneSlack
          if (u > 0 && radiusSq - dMinSq < u * u) continue
        } else {
          let minOffset = 0
          if (taperedBall !== null) {
            const dMin = Math.sqrt(dMinSq)
            minOffset = dMin <= taperedBall.fluteTopRadius
              ? taperedBallSurfaceOffset(taperedBall, dMin)
              : taperedBall.cuttingLength
          } else if (cotHalfAngle > 0) {
            minOffset = Math.sqrt(dMinSq) * cotHalfAngle
          }
          if (bm - minOffset < direct - pruneSlack) continue
        }

        for (let r = rStart; r <= rEnd; r += 1) {
          const dr = r >= row ? r - row : row - r
          const dcMax = dr < rowChords.length ? rowChords[dr] : -1
          if (dcMax < 0) continue
          const ncLo = col - dcMax > cStart ? col - dcMax : cStart
          const ncHi = col + dcMax < cEnd ? col + dcMax : cEnd
          if (ncLo > ncHi) continue

          const dy = originY + (r + 0.5) * cellSize - y
          const dySq = dy * dy
          const rowOff = r * width
          for (let c = ncLo; c <= ncHi; c += 1) {
            if (seededCenter && r === row && c === col) continue
            const cellZ = data[rowOff + c]
            if (!Number.isFinite(cellZ) || !(cellZ + cellSlack > direct)) continue
            const dx = originX + (c + 0.5) * cellSize - x
            const dSq = dx * dx + dySq
            if (dSq > radiusSq) continue
            const z = constrainedTipZ(cellZ, dSq, tool, cotHalfAngle)
            if (checkShank) {
              if (dSq > fluteTopSq) {
                if (z > bestShankDirect) bestShankDirect = z
              } else if (z > bestFluteDirect) {
                bestFluteDirect = z
              }
            }
            if (z > direct || (z === direct && (r < contactRow || (r === contactRow && c < contactCol)))) {
              direct = z
              contactCol = c
              contactRow = r
            }
          }
        }
      }
    }
  }
  if (!Number.isFinite(direct)) return direct

  const ceiling = direct + maxRaise
  const step = 1 / SUBSAMPLES_PER_CELL
  const half = (SUBSAMPLES_PER_CELL - 1) / 2
  let best = direct
  let bestFluteSub = bestFluteDirect
  let bestShankSub = bestShankDirect
  for (let r = Math.max(0, contactRow - 1); r <= Math.min(height - 1, contactRow + 1); r += 1) {
    for (let c = Math.max(0, contactCol - 1); c <= Math.min(width - 1, contactCol + 1); c += 1) {
      for (let j = -half; j <= half; j += 1) {
        // Grid position of the sub-sample, in centre units (cell c's centre at c).
        const gv = r + j * step
        const r0 = Math.floor(gv)
        const fv = gv - r0
        const r1 = fv > 0 ? r0 + 1 : r0
        if (r0 < 0 || r1 >= height) continue
        const dy = originY + (gv + 0.5) * cellSize - y
        for (let i = -half; i <= half; i += 1) {
          const gu = c + i * step
          const c0 = Math.floor(gu)
          const fu = gu - c0
          const c1 = fu > 0 ? c0 + 1 : c0
          if (c0 < 0 || c1 >= width) continue
          const z00 = data[r0 * width + c0]
          const z10 = data[r0 * width + c1]
          const z01 = data[r1 * width + c0]
          const z11 = data[r1 * width + c1]
          if (!Number.isFinite(z00) || !Number.isFinite(z10) || !Number.isFinite(z01) || !Number.isFinite(z11)) continue
          const dx = originX + (gu + 0.5) * cellSize - x
          const sampleZ = (z00 * (1 - fu) + z10 * fu) * (1 - fv) + (z01 * (1 - fu) + z11 * fu) * fv
          const dSq = dx * dx + dy * dy
          const z = constrainedTipZ(sampleZ, dSq, tool, cotHalfAngle)
          if (checkShank) {
            if (dSq > fluteTopSq) {
              if (z > bestShankSub) bestShankSub = z
            } else if (z > bestFluteSub) {
              bestFluteSub = z
            }
          }
          if (z > best) best = z
        }
      }
    }
  }
  if (shankTracker && checkShank && bestShankSub > bestFluteSub + 1e-9) {
    shankTracker.hit = true
  }
  return best > ceiling ? ceiling : best
}

let gougeBatchCap = 0
let gougeBatchXs = new Float64Array(0)
let gougeBatchYs = new Float64Array(0)
let gougeBatchMappeds = new Float64Array(0)
let gougeBatchShankHits = new Uint8Array(0)

function ensureGougeBatchScratch(count: number): void {
  if (count <= gougeBatchCap) return
  const nextCap = Math.max(count, gougeBatchCap * 2, 256)
  gougeBatchCap = nextCap
  gougeBatchXs = new Float64Array(nextCap)
  gougeBatchYs = new Float64Array(nextCap)
  gougeBatchMappeds = new Float64Array(nextCap)
  gougeBatchShankHits = new Uint8Array(nextCap)
}

type SupportWithOptionalBatch = ExactCutterSupport & {
  tipZBatch?: (
    xs: ArrayLike<number>,
    ys: ArrayLike<number>,
    atLeasts: ArrayLike<number>,
  ) => { readonly tipZs: Float64Array; readonly shankHits: Uint8Array }
}

/**
 * Raise each scan point to the kinematic cutter-location surface, plus the
 * operation's axial stock to leave.
 *
 * The leave belongs here and not on the raw sample this receives: gouge
 * protection raises Z to a minimum, so an offset applied beforehand would be
 * swallowed wherever that minimum binds. Before issue #712 the leave was not
 * applied at all — `finishSurfaceParallel.ts` never read
 * `stockToLeaveAxial`, so a parallel finish asked to leave stock cut the part
 * to final size, silently, while waterline and constant scallop both honoured
 * it. At a leave of zero the arithmetic below is what it always was.
 */
function applyGougeProtection(
  scanPoints: Array<{ x: number; y: number; z: number; rotX: number }>,
  heightMap: HeightMap,
  tool: NormalizedTool,
  axialLeave: number,
  /** The exact drop where the map has a cliff in reach (issue #1301); absent: the map alone. */
  support: ExactCutterSupport | null = null,
  onShankClearance?: () => void,
): void {
  // The kinematic constraint is `safeToolTipZAt`'s, read through its smooth
  // form so a scanline does not carry the height map's one-cell ripple (issue
  // #1212); this loop used to inline the unpadded lattice read. For a model
  // cell at lateral distance d (d <= R) and height cellZ, the tip must satisfy:
  //   - Ball endmill:          sp.z >= cellZ - R + sqrt(R² - d²)   (sphere clearance)
  //   - Tapered ball endmill:  sp.z >= cellZ - taperedBallSurfaceOffset(d) (and >= cellZ - L)
  //   - Flat endmill:          sp.z >= cellZ                       (cylinder clearance)
  //   - V-bit (cone θ):        sp.z >= cellZ - d / tan(θ/2)
  //   - Other:                 fall back to flat (conservative — never gouges)
  const n = scanPoints.length
  const shankTracker = onShankClearance && tool.taperedBall ? { hit: false } : undefined
  const batchSupport = support as SupportWithOptionalBatch | null
  if (batchSupport !== null && typeof batchSupport.tipZBatch === 'function' && n >= 8) {
    ensureGougeBatchScratch(n)
    const xs = gougeBatchXs
    const ys = gougeBatchYs
    const mappeds = gougeBatchMappeds
    const shankTrackerHits = gougeBatchShankHits
    for (let pi = 0; pi < n; pi += 1) {
      const sp = scanPoints[pi]
      if (shankTracker) shankTracker.hit = false
      const mapped = smoothToolTipZAt(sp.x, sp.y, heightMap, tool, shankTracker)
      xs[pi] = sp.x
      ys[pi] = sp.y
      mappeds[pi] = mapped
      if (shankTracker) shankTrackerHits[pi] = shankTracker.hit ? 1 : 0
    }
    const batchRes = batchSupport.tipZBatch(xs.subarray(0, n), ys.subarray(0, n), mappeds.subarray(0, n))
    for (let pi = 0; pi < n; pi += 1) {
      const sp = scanPoints[pi]
      const mapped = mappeds[pi]
      const constrained = batchRes.tipZs[pi]
      const safeZ = constrained > sp.z ? constrained : sp.z
      if (
        onShankClearance
        && (batchRes.shankHits[pi] !== 0 || (shankTracker !== undefined && shankTrackerHits[pi] !== 0 && constrained === mapped))
      ) {
        onShankClearance()
      }
      sp.z = safeZ + axialLeave
    }
    return
  }

  for (let pi = 0; pi < n; pi++) {
    const sp = scanPoints[pi]
    if (shankTracker) shankTracker.hit = false
    const mapped = smoothToolTipZAt(sp.x, sp.y, heightMap, tool, shankTracker)
    const constrained = support ? support.tipZAt(sp.x, sp.y, mapped) : mapped
    const safeZ = constrained > sp.z ? constrained : sp.z
    if (onShankClearance && (support?.lastTipHitShank?.() || (shankTracker?.hit && constrained === mapped))) {
      onShankClearance()
    }
    // The leave lifts the cutter-location surface as a whole, so every point
    // rises by exactly it — matching `liftFragment`'s `surfaceZ + axialLeave`
    // in finishSurfaceConstantScallop.ts. At a leave of zero this is the
    // original assignment unchanged.
    sp.z = safeZ + axialLeave
  }
}

export function queryHeightMapTopZ(heightMap: HeightMap, x: number, y: number): number | null {
  const { width, height, originX, originY, cellSize, data } = heightMap
  const gridX = (x - originX) / cellSize - 0.5
  const gridY = (y - originY) / cellSize - 0.5

  const col0 = Math.floor(gridX)
  const row0 = Math.floor(gridY)
  const col1 = col0 + 1
  const row1 = row0 + 1
  const tx = gridX - col0
  const ty = gridY - row0

  let weightedZ = 0
  let totalWeight = 0
  let sampleCount = 0

  const w00 = (1 - tx) * (1 - ty)
  if (w00 > 1e-12 && col0 >= 0 && col0 < width && row0 >= 0 && row0 < height) {
    const z = data[row0 * width + col0]
    if (isFinite(z)) {
      weightedZ += z * w00
      totalWeight += w00
      sampleCount += 1
    }
  }
  const w10 = tx * (1 - ty)
  if (w10 > 1e-12 && col1 >= 0 && col1 < width && row0 >= 0 && row0 < height) {
    const z = data[row0 * width + col1]
    if (isFinite(z)) {
      weightedZ += z * w10
      totalWeight += w10
      sampleCount += 1
    }
  }
  const w01 = (1 - tx) * ty
  if (w01 > 1e-12 && col0 >= 0 && col0 < width && row1 >= 0 && row1 < height) {
    const z = data[row1 * width + col0]
    if (isFinite(z)) {
      weightedZ += z * w01
      totalWeight += w01
      sampleCount += 1
    }
  }
  const w11 = tx * ty
  if (w11 > 1e-12 && col1 >= 0 && col1 < width && row1 >= 0 && row1 < height) {
    const z = data[row1 * width + col1]
    if (isFinite(z)) {
      weightedZ += z * w11
      totalWeight += w11
      sampleCount += 1
    }
  }

  if (sampleCount === 0) {
    const centerCol = Math.floor((x - originX) / cellSize)
    const centerRow = Math.floor((y - originY) / cellSize)
    let nearestZ: number | null = null
    let nearestDistSq = Infinity

    for (let r = Math.max(0, centerRow - 2); r <= Math.min(height - 1, centerRow + 2); r += 1) {
      const dy = originY + (r + 0.5) * cellSize - y
      const dySq = dy * dy
      for (let c = Math.max(0, centerCol - 2); c <= Math.min(width - 1, centerCol + 2); c += 1) {
        const z = data[r * width + c]
        if (!isFinite(z)) continue
        const dx = originX + (c + 0.5) * cellSize - x
        const distSq = dx * dx + dySq
        if (distSq < nearestDistSq) {
          nearestDistSq = distSq
          nearestZ = z
        }
      }
    }

    return nearestZ
  }

  return totalWeight > 1e-12 ? weightedZ / totalWeight : null
}

function buildTopSurfaceSegment(
  x1: number,
  x2: number,
  rotY: number,
  cosPos: number,
  sinPos: number,
  heightMap: HeightMap,
  sampleDistance: number,
): Array<{ x: number; y: number; z: number; rotX: number }> {
  const length = Math.abs(x2 - x1)
  const sampleCount = Math.max(1, Math.ceil(length / sampleDistance))
  const points: Array<{ x: number; y: number; z: number; rotX: number }> = []

  for (let index = 0; index <= sampleCount; index += 1) {
    const t = index / sampleCount
    const rotX = x1 + (x2 - x1) * t
    const point = rotatePoint({ x: rotX, y: rotY }, cosPos, sinPos)
    const topZ = queryHeightMapTopZ(heightMap, point.x, point.y)
    if (topZ === null) continue

    points.push({
      x: point.x,
      y: point.y,
      z: topZ,
      rotX,
    })
  }

  return points
}

function modelSilhouetteContours(modelFeature: SketchFeature): CoverageContours {
  if (modelFeature.kind === 'stl' && modelFeature.stl?.silhouettePaths?.length) {
    return significantSilhouettePaths(modelFeature.stl.silhouettePaths)
      .map((path) => path.map((point) => [point.x, point.y]))
  }

  const flattened = flattenProfile(modelFeature.sketch.profile)
  return flattened.points.length >= 3
    ? [flattened.points.map((point) => [point.x, point.y])]
    : []
}

function coverageContoursToClipperPaths(contours: CoverageContours): ClipperPath[] {
  return contours
    .filter((contour) => contour.length >= 3)
    .map((contour) => toClipperPath(
      normalizeWinding(contour.map(([x, y]) => ({ x, y })), false),
      DEFAULT_CLIPPER_SCALE,
    ))
}

export function modelSilhouettePathsForFinishSurface(modelFeature: SketchFeature): ClipperPath[] {
  return unionClipperPaths(coverageContoursToClipperPaths(modelSilhouetteContours(modelFeature)))
}

/**
 * The outline a finish covers (issue #934): one target's silhouette as it
 * always was, or several joined so the pass covers each place once.
 */
function targetSilhouetteContours(modelFeatures: SketchFeature[]): CoverageContours {
  if (modelFeatures.length === 1) return modelSilhouetteContours(modelFeatures[0])
  return clipperPathsToTupleContours(unionClipperPaths(
    modelFeatures.flatMap((feature) => coverageContoursToClipperPaths(modelSilhouetteContours(feature))),
  ))
}

function subtractProtectedContours(contours: CoverageContours, protectedPaths: ClipperPath[]): CoverageContours {
  if (contours.length === 0 || protectedPaths.length === 0) return contours
  const clipped = differenceClipperPaths(
    unionClipperPaths(coverageContoursToClipperPaths(contours)),
    protectedPaths,
  )
  return clipperPathsToTupleContours(clipped)
}

export interface FinishSurfaceParallelResult {
  moves: ToolpathMove[]
  stepLevels: Set<number>
  stepoverRatioAtMove?: (move: ToolpathMove) => number | undefined
}

interface AdaptiveStripRecord {
  rotY: number
  xStart: number
  xEnd: number
  spacing: number
}

function isFiniteCurvatureCell(z: number): boolean {
  return Number.isFinite(z) && Math.abs(z) < 1e30
}

function findNearestFiniteCurvatureCell(
  field: SurfaceCurvatureField,
  x: number,
  y: number,
  heightMap: HeightMap,
): number {
  const { width, height, smoothedZ } = field
  const { originX, originY, cellSize } = heightMap
  if (width <= 0 || height <= 0 || !(cellSize > 0)) return -1
  const col = Math.floor((x - originX) / cellSize)
  const row = Math.floor((y - originY) / cellSize)
  if (col >= 0 && col < width && row >= 0 && row < height) {
    const idx = row * width + col
    if (isFiniteCurvatureCell(smoothedZ[idx])) return idx
  }
  const gx = (x - originX) / cellSize - 0.5
  const gy = (y - originY) / cellSize - 0.5
  const c0 = Math.max(0, Math.min(width - 1, Math.floor(gx)))
  const r0 = Math.max(0, Math.min(height - 1, Math.floor(gy)))
  const c1 = Math.min(width - 1, c0 + 1)
  const r1 = Math.min(height - 1, r0 + 1)
  let bestIdx = -1
  let bestDistSq = Infinity
  for (let r = r0; r <= r1; r += 1) {
    const dy = originY + (r + 0.5) * cellSize - y
    for (let c = c0; c <= c1; c += 1) {
      const idx = r * width + c
      if (!isFiniteCurvatureCell(smoothedZ[idx])) continue
      const dx = originX + (c + 0.5) * cellSize - x
      const d2 = dx * dx + dy * dy
      if (d2 < bestDistSq) {
        bestDistSq = d2
        bestIdx = idx
      }
    }
  }
  return bestIdx
}

function findBallContactCell(
  field: SurfaceCurvatureField,
  worldX: number,
  worldY: number,
  heightMap: HeightMap,
  tipRadius: number,
): number {
  const centerIdx = findNearestFiniteCurvatureCell(field, worldX, worldY, heightMap)
  if (centerIdx < 0) return -1
  const { width, height, smoothedZ } = field
  const { originX, originY, cellSize } = heightMap
  const cCol = centerIdx % width
  const cRow = (centerIdx - cCol) / width
  const rSearch = Math.min(tipRadius, tipRadius * 0.98)
  const rSearchSq = rSearch * rSearch
  const rTipSq = tipRadius * tipRadius
  const reachCells = Math.ceil(rSearch / cellSize)
  const stride = Math.max(1, Math.floor(tipRadius / (5 * cellSize)))

  let bestIdx = centerIdx
  let bestTipZ = smoothedZ[centerIdx]

  const minR = Math.max(0, cRow - reachCells)
  const maxR = Math.min(height - 1, cRow + reachCells)
  const minC = Math.max(0, cCol - reachCells)
  const maxC = Math.min(width - 1, cCol + reachCells)

  for (let r = minR; r <= maxR; r += stride) {
    const cy = originY + (r + 0.5) * cellSize
    const dy = cy - worldY
    const dySq = dy * dy
    if (dySq > rSearchSq) continue
    const rowOff = r * width
    for (let c = minC; c <= maxC; c += stride) {
      const idx = rowOff + c
      const sz = smoothedZ[idx]
      if (!isFiniteCurvatureCell(sz)) continue
      const dx = originX + (c + 0.5) * cellSize - worldX
      const dSq = dx * dx + dySq
      if (dSq > rSearchSq) continue
      const offset = tipRadius - Math.sqrt(Math.max(0, rTipSq - dSq))
      const reqTipZ = sz - offset
      if (reqTipZ > bestTipZ) {
        bestTipZ = reqTipZ
        bestIdx = idx
      }
    }
  }
  return bestIdx
}

function blockMaxPredictedScallop(
  field: SurfaceCurvatureField,
  blockIdx: number,
  sCurr: number,
  tipRadius: number,
): number {
  const gMax = field.maxGradBlock[blockIdx]
  const kMax = field.maxCurvBlock[blockIdx]
  const cosMin = 1 / Math.sqrt(1 + gMax * gMax)
  const sBase3d = sCurr / Math.max(1e-6, cosMin)

  const invReffConv = 1 / tipRadius + kMax
  const rEffMin = Math.max(0.1 * tipRadius, 1 / invReffConv)
  const hConv = sBase3d >= 2 * rEffMin
    ? rEffMin
    : rEffMin - Math.sqrt(Math.max(0, rEffMin * rEffMin - 0.25 * sBase3d * sBase3d))

  const invReffConc = 1 / tipRadius - kMax
  const rEffMax = invReffConc <= 1 / (6 * tipRadius)
    ? 6 * tipRadius
    : 1 / invReffConc
  const sConc3d = sBase3d * (rEffMax / tipRadius)
  const hConc = sConc3d >= 2 * rEffMax
    ? rEffMax
    : rEffMax - Math.sqrt(Math.max(0, rEffMax * rEffMax - 0.25 * sConc3d * sConc3d))

  return hConv > hConc ? hConv : hConc
}

function cellPredictedScallop(
  field: SurfaceCurvatureField,
  cellIdx: number,
  crossUx: number,
  crossUy: number,
  sCurr: number,
  tipRadius: number,
): number {
  const { cosThetaPerp, kappaPerp } = directionalCurvatureAndCosSlope(field, cellIdx, crossUx, crossUy)
  const invReff = 1 / tipRadius + kappaPerp
  const rEff = invReff <= 1 / (6 * tipRadius)
    ? 6 * tipRadius
    : Math.max(0.1 * tipRadius, 1 / invReff)
  const contactScale = rEff > tipRadius ? rEff / tipRadius : 1
  const s3d = (sCurr * contactScale) / Math.max(1e-6, cosThetaPerp)
  if (s3d >= 2 * rEff) return rEff
  return rEff - Math.sqrt(Math.max(0, rEff * rEff - 0.25 * s3d * s3d))
}

function intersectSpanWithIntervals(
  spanStart: number,
  spanEnd: number,
  intervals: ReadonlyArray<[number, number]>,
): Array<[number, number]> {
  const out: Array<[number, number]> = []
  for (let i = 0; i < intervals.length; i += 1) {
    const a = Math.max(spanStart, intervals[i][0])
    const b = Math.min(spanEnd, intervals[i][1])
    if (b - a > 1e-6) {
      out.push([a, b])
    }
  }
  return out
}

export interface ParallelScanlineSegmentPoint {
  x: number
  y: number
  z: number
  rotX: number
}

export interface ParallelScanlineWorkerSetup {
  readonly heightMap: HeightMap
  readonly positions: Float32Array
  readonly index: Uint32Array
  readonly tool: NormalizedTool
  readonly axialLeave: number
  readonly topSurfaceSampleDistance: number
  readonly heightMapCellSize: number
  readonly cosPos: number
  readonly sinPos: number
  readonly floor: SurfaceFloorConstraintContext
  readonly retainedBands: readonly RetainedMaterialBand[] | null
  readonly mode: 'full' | 'segment-protect'
  readonly hasVisibleTabs: boolean
  readonly maxTabTop: number
  readonly hasMultipleSubtractSteps: boolean
}

export interface ParallelScanlineRowInput {
  readonly rotY: number
  readonly intervals: ReadonlyArray<readonly [number, number]>
}

export interface ParallelScanlineWorkerJob {
  readonly rows: ReadonlyArray<ParallelScanlineRowInput>
}

export interface ParallelScanlineRowOutput {
  readonly rotY: number
  readonly runs: ToolpathPoint[][]
  readonly runIntervalIndices: number[]
  readonly floorSegments: ParallelScanlineSegmentPoint[][]
  readonly stepLevels: number[]
}

export interface ParallelScanlineWorkerResult {
  readonly rows: ParallelScanlineRowOutput[]
  readonly shankClearanceHit: boolean
}

export interface ParallelSurfaceExecutionContext {
  readonly surfaceBatchPool?: SurfaceComputePoolProvider
  readonly floorContext: SurfaceFloorConstraintContext
  readonly retainedBands: readonly RetainedMaterialBand[] | null
  readonly contextKey?: string
  readonly signal?: AbortSignal
}

function buildParallelCliffCheckExtraFloor(
  hasVisibleTabs: boolean,
  maxTabTop: number,
  hasMultipleSubtractSteps: boolean,
  heightMapCellSize: number,
  minCutZAtPoint: (point: Point) => number,
): ((ax: number, ay: number, bx: number, by: number, limit: number) => boolean) | undefined {
  if (!hasVisibleTabs && !hasMultipleSubtractSteps) return undefined
  return (ax, ay, bx, by, limit) => {
    if (!hasMultipleSubtractSteps && maxTabTop <= limit) return false
    const len = Math.hypot(bx - ax, by - ay)
    const steps = Math.max(2, Math.ceil(len / (heightMapCellSize * 0.5)))
    for (let i = 1; i < steps; i += 1) {
      const t = i / steps
      if (minCutZAtPoint({ x: ax + (bx - ax) * t, y: ay + (by - ay) * t }) > limit) return true
    }
    return false
  }
}

interface ParallelScanlineRowEvaluatorContext {
  readonly heightMap: HeightMap
  readonly tool: NormalizedTool
  readonly axialLeave: number
  readonly topSurfaceSampleDistance: number
  readonly heightMapCellSize: number
  readonly cosPos: number
  readonly sinPos: number
  readonly support: ExactCutterSupport | null
  readonly minCutZAtPoint: (point: Point) => number
  readonly hasMachinableSurface: (point: Point, liftedSurfaceZ: number) => boolean
  readonly retainedCheck: RetainedMaterialCheck | null
  readonly scanPointZ: (x: number, y: number) => number
  readonly parallelCliffOracle: ReturnType<typeof buildHeightMapCliffOracle> | undefined
  readonly mode: 'full' | 'segment-protect'
}

function evaluateParallelScanlineRow(
  row: ParallelScanlineRowInput,
  ctx: ParallelScanlineRowEvaluatorContext,
  onShankClearance: () => void,
): ParallelScanlineRowOutput {
  if (ctx.mode === 'full') {
    const runs: ToolpathPoint[][] = []
    const runIntervalIndices: number[] = []
    const stepSet = new Set<number>()
    for (let ii = 0; ii < row.intervals.length; ii += 1) {
      const [x1, x2] = row.intervals[ii]
      const segment = buildTopSurfaceSegment(
        x1,
        x2,
        row.rotY,
        ctx.cosPos,
        ctx.sinPos,
        ctx.heightMap,
        ctx.topSurfaceSampleDistance,
      )
      if (segment.length < 2) continue
      for (const floorSegment of splitSurfaceSegmentOnFloorChange(segment, ctx.minCutZAtPoint)) {
        applyGougeProtection(floorSegment, ctx.heightMap, ctx.tool, ctx.axialLeave, ctx.support, onShankClearance)
        for (const machinable of splitSegmentAtUnmachinableSurface(floorSegment, ctx.hasMachinableSurface)) {
          const clampedPoints = refineSurfacePathAtCliffs(
            clampSurfaceSegmentToMinZ(machinable, ctx.minCutZAtPoint),
            ctx.scanPointZ,
            ctx.heightMapCellSize,
            false,
            ctx.parallelCliffOracle,
          )
          const splitRuns = ctx.retainedCheck === null
            ? [clampedPoints]
            : ctx.retainedCheck
              .splitPolyline(clampedPoints, false, (point) => point.z, (x, y, z) => ({ x, y, z }))
              .map((run) => run.points)
          for (const cutPoints3D of splitRuns) {
            if (cutPoints3D.length >= 2) {
              for (const sp of cutPoints3D) stepSet.add(sp.z)
              runs.push(cutPoints3D)
              runIntervalIndices.push(ii)
            }
          }
        }
      }
    }
    return {
      rotY: row.rotY,
      runs,
      runIntervalIndices,
      floorSegments: [],
      stepLevels: [...stepSet],
    }
  }

  const floorSegments: ParallelScanlineSegmentPoint[][] = []
  for (let ii = 0; ii < row.intervals.length; ii += 1) {
    const [x1, x2] = row.intervals[ii]
    const segment = buildTopSurfaceSegment(
      x1,
      x2,
      row.rotY,
      ctx.cosPos,
      ctx.sinPos,
      ctx.heightMap,
      ctx.topSurfaceSampleDistance,
    )
    if (segment.length < 2) continue
    for (const floorSegment of splitSurfaceSegmentOnFloorChange(segment, ctx.minCutZAtPoint)) {
      applyGougeProtection(floorSegment, ctx.heightMap, ctx.tool, ctx.axialLeave, ctx.support, onShankClearance)
      floorSegments.push(floorSegment)
    }
  }
  return {
    rotY: row.rotY,
    runs: [],
    runIntervalIndices: [],
    floorSegments,
    stepLevels: [],
  }
}

export function createParallelScanlineKernelInstance(
  setup: ParallelScanlineWorkerSetup,
): ComputeKernelInstance<ParallelScanlineWorkerJob, ParallelScanlineWorkerResult> {
  const {
    heightMap,
    positions,
    index,
    tool,
    axialLeave,
    topSurfaceSampleDistance,
    heightMapCellSize,
    cosPos,
    sinPos,
    floor,
    retainedBands,
    mode,
    hasVisibleTabs,
    maxTabTop,
    hasMultipleSubtractSteps,
  } = setup
  const floorPredicates = buildSurfaceFloorPredicates(floor)
  const retainedCheck = reconstructRetainedMaterialCheck(retainedBands, tool, axialLeave)
  const support = buildExactCutterSupport({ positions, index }, heightMap, tool)
  const tipZAt = (x: number, y: number): number => {
    const mapped = smoothToolTipZAt(x, y, heightMap, tool)
    return support ? support.tipZAt(x, y, mapped) : mapped
  }
  const scanPointZ = (x: number, y: number): number => {
    const lifted = Math.max(queryHeightMapTopZ(heightMap, x, y) ?? Number.NEGATIVE_INFINITY, tipZAt(x, y))
    if (!Number.isFinite(lifted)) return lifted
    return Math.max(lifted + axialLeave, floorPredicates.minCutZAtPoint({ x, y }))
  }
  const parallelCliffOracle = mode === 'full'
    ? buildHeightMapCliffOracle({
        heightMap,
        tool,
        axialLeave,
        smooth: true,
        includeRawTopZ: true,
        support,
        endpointsDominateTipZ: true,
        checkExtraFloor: buildParallelCliffCheckExtraFloor(
          hasVisibleTabs,
          maxTabTop,
          hasMultipleSubtractSteps,
          heightMapCellSize,
          floorPredicates.minCutZAtPoint,
        ),
      })
    : undefined
  const rowCtx: ParallelScanlineRowEvaluatorContext = {
    heightMap,
    tool,
    axialLeave,
    topSurfaceSampleDistance,
    heightMapCellSize,
    cosPos,
    sinPos,
    support,
    minCutZAtPoint: floorPredicates.minCutZAtPoint,
    hasMachinableSurface: floorPredicates.hasMachinableSurface,
    retainedCheck,
    scanPointZ,
    parallelCliffOracle,
    mode,
  }

  return {
    run(jobs) {
      return jobs.map((job) => {
        let shankClearanceHit = false
        const onShank = (): void => {
          shankClearanceHit = true
        }
        const rowsOut: ParallelScanlineRowOutput[] = []
        for (let ri = 0; ri < job.payload.rows.length; ri += 1) {
          rowsOut.push(evaluateParallelScanlineRow(job.payload.rows[ri], rowCtx, onShank))
        }
        return {
          jobIndex: job.jobIndex,
          payload: { rows: rowsOut, shankClearanceHit },
        }
      })
    },
  }
}

function batchParallelScanlineRowJobs(
  rows: readonly ParallelScanlineRowInput[],
): ComputeJob<ParallelScanlineWorkerJob>[] {
  if (rows.length === 0) return []
  const batchSize = Math.max(1, Math.ceil(rows.length / 24))
  const jobs: ComputeJob<ParallelScanlineWorkerJob>[] = []
  for (let start = 0; start < rows.length; start += batchSize) {
    jobs.push({
      jobIndex: jobs.length,
      payload: { rows: rows.slice(start, start + batchSize) },
    })
  }
  return jobs
}

export function generateFinishSurfaceParallel(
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
  precomputedCurvature?: SurfaceCurvatureField,
): FinishSurfaceParallelResult {
  return runFinishSurfaceParallelPipeline(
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
    precomputedCurvature,
    undefined,
  ) as FinishSurfaceParallelResult
}

export async function generateFinishSurfaceParallelAsync(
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
  precomputedCurvature?: SurfaceCurvatureField,
  parallelContext?: ParallelSurfaceExecutionContext,
): Promise<FinishSurfaceParallelResult> {
  if (!parallelContext?.surfaceBatchPool) {
    return generateFinishSurfaceParallel(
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
      precomputedCurvature,
    )
  }
  // Pre-warm the heightmap in parallel across the ComputePool on cold starts so
  // `runFinishSurfaceParallelPipeline` hits the warm `workerGeometryCache`.
  {
    const { positions: transformedPos, index } = surface.mesh
    const modelBbox = computeXYBounds(transformedPos)
    const tipRadius = effectiveToolTipRadius(tool)
    const stepoverRatio = operation.stepover ?? 0.5
    const stepoverDistance = Math.max(
      finishScallopSpacing(operation, tool) ?? stepoverRatio * (2 * tipRadius),
      1e-3,
    )
    const adaptiveActive = hasConfiguredFinishScallopHeight(operation)
    const regionMask = restDomainPaths ? null : buildRegionMask(regionFeatures)
    const regionBounds = restDomainPaths
      ? null
      : regionMask && !regionMask.baseIncludesSubject
        ? computeRegionFeatureBounds(regionFeatures)
        : null
    const heightMapBbox = regionBounds
      ? clampExpandedBoundsToModel(regionBounds, modelBbox, tool.radius)
      : modelBbox
    const requestedCellSize = adaptiveActive
      ? Math.min(tipRadius / 3, stepoverDistance * 0.5, Math.max(0.03 * tipRadius, stepoverDistance * 0.125))
      : Math.min(tipRadius / 3, stepoverDistance * 0.5)
    const heightMapCellSize = chooseHeightMapCellSize(heightMapBbox, requestedCellSize, [])
    await getCachedHeightMapAsync(
      surface.mesh as FinishSurfaceParallelCacheHost,
      transformedPos,
      index,
      heightMapBbox,
      heightMapCellSize,
      {
        surfaceBatchPool: parallelContext.surfaceBatchPool,
        contextKey: parallelContext.contextKey,
        signal: parallelContext.signal,
      },
    )
  }
  return await (runFinishSurfaceParallelPipeline(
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
    precomputedCurvature,
    parallelContext,
  ) as Promise<FinishSurfaceParallelResult>)
}

function runFinishSurfaceParallelPipeline(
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
  retainedCheck: RetainedMaterialCheck | null,
  restDomainPaths: ClipperPath[] | null,
  precomputedCurvature: SurfaceCurvatureField | undefined,
  parallelContext: ParallelSurfaceExecutionContext | undefined,
): FinishSurfaceParallelResult | Promise<FinishSurfaceParallelResult> {
  const stepoverRatio = operation.stepover ?? 0.5
  const tipRadius = effectiveToolTipRadius(tool)
  const configuredScallop = hasConfiguredFinishScallopHeight(operation)
    ? finishScallopSpacing(operation, tool)
    : null
  const adaptiveActive = configuredScallop !== null
  const hTarget = adaptiveActive ? (operation.finishScallopHeight ?? 0) : 0
  const adaptiveStyle = operation.finishParallelAdaptiveStyle === 'variable_pitch'
    ? 'variable_pitch'
    : 'local_infill'
  const stepoverDistance = Math.max(
    configuredScallop ?? stepoverRatio * (2 * tipRadius),
    1e-3,
  )
  const angleDeg = operation.pocketAngle ?? 0
  const direction = operation.cutDirection ?? 'either'
  const uphillSplit = operation.finishParallelUphillSplit === true && isUphillFinishTool(tool)
  const useDirectionPlanner = uphillSplit || direction !== 'either'
  const uphillLinkClearance = convertLength(0.5, 'mm', project.meta.units)
  // Issue #712: this strategy never read the field, so the value was stored,
  // shown in the panel, and silently dropped.
  const axialLeave = Math.max(0, operation.stockToLeaveAxial)

  if (operation.debugToolpath) {
    warnings.push({ code: 'debug', params: { text: `Debug: parallel mode, angle=${angleDeg}°, stepover=${stepoverDistance.toFixed(4)}` } })
  }

  // Every target model, as one surface (issue #934).
  const { positions: transformedPos, index } = surface.mesh
  const sliceIndexHost = surface.mesh as FinishSurfaceParallelCacheHost
  const modelBbox = computeXYBounds(transformedPos)
  const regionMask = restDomainPaths ? null : buildRegionMask(regionFeatures)
  const regionBounds = restDomainPaths
    ? null
    : regionMask && !regionMask.baseIncludesSubject
      ? computeRegionFeatureBounds(regionFeatures)
      : null
  const heightMapBbox = regionBounds
    ? clampExpandedBoundsToModel(regionBounds, modelBbox, tool.radius)
    : modelBbox
  const requestedWaterlineCellSize = adaptiveActive
    ? Math.min(tipRadius / 3, stepoverDistance * 0.5, Math.max(0.03 * tipRadius, stepoverDistance * 0.125))
    : Math.min(tipRadius / 3, stepoverDistance * 0.5)
  const heightMapCellSize = chooseHeightMapCellSize(heightMapBbox, requestedWaterlineCellSize, warnings)
  const heightMap = getCachedHeightMap(sliceIndexHost, transformedPos, index, heightMapBbox, heightMapCellSize)
  const sFlat = stepoverDistance
  const sMinRaw = Math.max(2 * heightMapCellSize, 0.06 * tipRadius)
  const sMax = Math.min(0.90 * tipRadius, 3.0 * sFlat)
  const effectiveSMin = Math.min(sMinRaw, sMax)
  const adaptiveBounds = { sFlat, sMin: effectiveSMin, sMax }
  const curvatureField = adaptiveActive
    ? (precomputedCurvature !== undefined
      && precomputedCurvature.width === heightMap.width
      && precomputedCurvature.height === heightMap.height
      && Math.abs(precomputedCurvature.cellSize - heightMap.cellSize) <= 1e-9
      ? precomputedCurvature
      : buildSurfaceCurvatureField(heightMap, tipRadius))
    : null
  let hasConcaveWidening = false
  if (curvatureField !== null) {
    const { smoothedZ, gradX, gradY, kappa1, kappa2 } = curvatureField
    for (let i = 0; i < smoothedZ.length; i += 1) {
      if (!isFiniteCurvatureCell(smoothedZ[i])) continue
      const kMin = kappa1[i] < kappa2[i] ? kappa1[i] : kappa2[i]
      if (!(kMin < -1e-4)) continue
      const gx = gradX[i]
      const gy = gradY[i]
      const cosTheta = 1 / Math.sqrt(1 + gx * gx + gy * gy)
      if (adaptiveScallopSpacing(hTarget, tipRadius, cosTheta, kMin, adaptiveBounds) > 1.05 * sFlat) {
        hasConcaveWidening = true
        break
      }
    }
  }
  const sBase = hasConcaveWidening
    ? (2 * sFlat <= sMax ? Math.max(effectiveSMin, 2 * sFlat) : Math.max(effectiveSMin, Math.min(sMax, sFlat)))
    : Math.max(effectiveSMin, Math.min(sMax, sFlat))
  const slopeDomain = buildSurfaceSlopeDomain(operation, heightMap,
    (x, y) => safeToolTipZAt(x, y, heightMap, tool), warnings, tool)
  if (slopeDomain !== null && slopeDomain.length === 0) return { moves: [], stepLevels: new Set() }
  let linkInSlopeDomain: ((from: Point, to: Point) => boolean) | null = null
  let linkInPlannedDomain: ((from: Point, to: Point) => boolean) | null = null
  const topSurfaceSampleDistance = adaptiveActive
    ? Math.max(heightMapCellSize, Math.min(effectiveSMin, tipRadius * 0.12))
    : Math.max(heightMapCellSize, Math.min(stepoverDistance, tipRadius * 0.5))
  // Where the map has a cliff in reach, the cutter dropped exactly on the mesh
  // (issue #1301): a wall edge between cell centres is placed up to a cell off.
  const support = buildExactCutterSupport(surface.mesh, heightMap, tool)
  const tipZAt = (x: number, y: number): number => {
    const mapped = smoothToolTipZAt(x, y, heightMap, tool)
    return support ? support.tipZAt(x, y, mapped) : mapped
  }

  // Safe link check for scanline → scanline transitions. The straight 3D
  // segment from one scanline's end to the next scanline's start (already
  // gouge-protected at the endpoints) is allowed when the linearly
  // interpolated link Z stays above the kinematic safe Z along the way. The
  // common flat-pocket-floor case: surface Z = link Z everywhere, link is
  // accepted, and the tool moves straight across at constant Z instead of
  // retracting and re-plunging on every scanline.
  const linkSampleSpacing = heightMapCellSize / 2
  const safeLinkCheck = buildScanlineLinkCheck(
    heightMap,
    tool,
    support,
    (from, to) => slopeDomain === null || (linkInSlopeDomain?.(from, to) ?? false),
    retainedCheck,
    axialLeave,
    minCutZAtPoint,
  )
  // Allow the link to extend up to a couple of stepovers — slightly more than
  // the natural Y jump between adjacent scanlines so segments with small X
  // misalignment still link. For 3D rest passes with curved pocket boundaries,
  // allow up to 4x stepover so angled pocket walls keep down via liftedLink.
  const baseLinkMaxDistance = restDomainPaths ? stepoverDistance * 4 : stepoverDistance * 2
  const linkMaxDistance = adaptiveActive
    ? Math.max(baseLinkMaxDistance, 4 * sMax)
    : baseLinkMaxDistance

  /**
   * The Z this strategy gives a scan point at (x, y), every clamp included:
   * what `applyGougeProtection` and `clampSurfaceSegmentToMinZ` make of a
   * sample there. A vertex the cliff refinement adds is one a scanline would
   * have placed itself (issue #938).
   */
  const scanPointZ = (x: number, y: number): number => {
    const lifted = Math.max(queryHeightMapTopZ(heightMap, x, y) ?? Number.NEGATIVE_INFINITY, tipZAt(x, y))
    if (!Number.isFinite(lifted)) return lifted
    return Math.max(lifted + axialLeave, minCutZAtPoint({ x, y }))
  }
  const visibleTabs = (project.tabs ?? []).filter((t) => t.visible)
  const hasVisibleTabs = visibleTabs.length > 0
  const maxTabTop = hasVisibleTabs ? Math.max(...visibleTabs.map((t) => t.z_top)) : Number.NEGATIVE_INFINITY
  const hasMultipleSubtractSteps = project.features.filter(
    (f) => f.visible && project.featureDefinitions?.[f.definitionId]?.operation === 'subtract',
  ).length > 1
  const parallelCliffOracle = buildHeightMapCliffOracle({
    heightMap,
    tool,
    axialLeave,
    smooth: true,
    includeRawTopZ: true,
    support,
    endpointsDominateTipZ: true,
    checkExtraFloor: hasVisibleTabs || hasMultipleSubtractSteps
      ? (ax, ay, bx, by, limit) => {
          if (!hasMultipleSubtractSteps && maxTabTop <= limit) return false
          const len = Math.hypot(bx - ax, by - ay)
          const steps = Math.max(2, Math.ceil(len / (heightMapCellSize * 0.5)))
          for (let i = 1; i < steps; i += 1) {
            const t = i / steps
            if (minCutZAtPoint({ x: ax + (bx - ax) * t, y: ay + (by - ay) * t }) > limit) return true
          }
          return false
        }
      : undefined,
  })
  let shankClearanceHit = false
  const liftedLink = buildLiftedLink({
    surfaceTipZ: scanPointZ,
    spacing: linkSampleSpacing,
    linkInside: (from, to) => slopeDomain === null || (linkInSlopeDomain?.(from, to) ?? false),
    retainedCheck,
    safeZ,
    maxDistance: linkMaxDistance,
    heightMap,
    tool,
    axialLeave,
    support,
    minCutZAtPoint,
  })

  const angleRad = (angleDeg * Math.PI) / 180
  const cosNeg = Math.cos(-angleRad)
  const sinNeg = Math.sin(-angleRad)
  const cosPos = Math.cos(angleRad)
  const sinPos = Math.sin(angleRad)
  const crossUx = -sinPos
  const crossUy = cosPos

  const adaptiveStripRecords: AdaptiveStripRecord[] = []
  let adaptiveStripOriginY = 0
  const adaptiveRowSpacings: Array<{ rotY: number; spacing: number }> = []

  const emitPlannedScanlines = (
    scanlines: readonly ParallelScanlineRun[],
    rowGapDistance: number,
    moves: ToolpathMove[],
    outStepLevels: Set<number>,
    initialPosition: ToolpathPoint | null,
  ): ToolpathPoint | null => {
    if (scanlines.length === 0) return initialPosition
    const plannedRuns = planParallelSurfaceRuns(scanlines, {
      angleDeg,
      stepoverDistance: rowGapDistance,
      cellSize: heightMapCellSize,
      tipRadius,
      tool,
      direction,
      uphillSplit,
    })
    if (hasVisibleTabs || hasMultipleSubtractSteps) {
      for (const run of plannedRuns) {
        for (const pt of run.points) {
          const floor = minCutZAtPoint(pt)
          if (floor > pt.z) pt.z = floor
        }
      }
    }
    const emitted = emitParallelSurfaceMoves(plannedRuns, {
      surfaceTipZ: scanPointZ,
      safeZ,
      linkSampleSpacing,
      microClearance: uphillLinkClearance,
      linkInside: linkInPlannedDomain ?? (() => true),
      retainedCheck,
      initialPosition,
    })
    for (const z of emitted.stepLevels) {
      outStepLevels.add(z)
    }
    appendAll(moves, emitted.moves)
    return emitted.finalPosition
  }

  function foldSegmentProtectRows(
    rowOutputs: readonly ParallelScanlineRowOutput[],
    moves: ToolpathMove[],
    outStepLevels: Set<number>,
    pos: ToolpathPoint | null,
  ): ToolpathPoint | null {
    for (let ri = 0; ri < rowOutputs.length; ri += 1) {
      const scanSegments = rowOutputs[ri].floorSegments.map((seg) => [...seg])
      if (scanSegments.length === 0) continue

      scanSegments.sort((a, b) => a[0].rotX - b[0].rotX)

      const remainingSegments = [...scanSegments]
      while (remainingSegments.length > 0) {
        let bestIdx = 0
        let bestReverse = false
        let bestDist = Number.POSITIVE_INFINITY
        for (let i = 0; i < remainingSegments.length; i += 1) {
          const seg = remainingSegments[i]
          const startP = seg[0]
          const endP = seg[seg.length - 1]
          const dStart = pos ? (startP.x - pos.x) ** 2 + (startP.y - pos.y) ** 2 : 0
          const dEnd = pos ? (endP.x - pos.x) ** 2 + (endP.y - pos.y) ** 2 : 0
          const local = Math.min(dStart, dEnd)
          if (local < bestDist) {
            bestDist = local
            bestIdx = i
            bestReverse = dEnd < dStart
          }
        }
        const segment = remainingSegments.splice(bestIdx, 1)[0]
        if (bestReverse) segment.reverse()

        for (const machinable of splitSegmentAtUnmachinableSurface(segment, hasMachinableSurface)) {
          const clampedPoints = refineSurfacePathAtCliffs(
            clampSurfaceSegmentToMinZ(machinable, minCutZAtPoint),
            scanPointZ,
            heightMapCellSize,
            false,
            parallelCliffOracle,
          )
          const runs = retainedCheck === null
            ? [clampedPoints]
            : retainedCheck
              .splitPolyline(clampedPoints, false, (point) => point.z, (x, y, z) => ({ x, y, z }))
              .map((run) => run.points)

          for (const cutPoints3D of runs) {
            for (const sp of cutPoints3D) {
              outStepLevels.add(sp.z)
            }
            const entryPoint = cutPoints3D[0]

            if (pos && pos.z < safeZ) {
              const lifted = liftedLink(pos, entryPoint)
              if (lifted) {
                appendAll(moves, liftedLinkMoves(lifted))
                pos = lifted[lifted.length - 1]
              }
            }

            if (pos && pos.z < safeZ && (
              (slopeDomain !== null && !safeLinkCheck(pos, entryPoint))
              || (retainedCheck !== null && !retainedCheck.segmentIsClear(pos, entryPoint))
            )) {
              pos = retractToSafe(moves, pos, safeZ)
            }
            pos = transitionToCutEntry(moves, pos, entryPoint, safeZ, linkMaxDistance, safeLinkCheck)
            appendAll(moves, toOpenCutMoves3D(cutPoints3D))
            pos = cutPoints3D[cutPoints3D.length - 1]
          }
        }
      }
    }

    return pos
  }

  function planScanlineEmission(
    contours: CoverageContours,
    bbox: { minX: number; maxX: number; minY: number; maxY: number },
    startScanIndex: number,
  ): {
    readonly mode: 'full' | 'segment-protect'
    readonly rows: ParallelScanlineRowInput[]
    readonly emitFromRowOutputs: (
      rowOutputs: readonly ParallelScanlineRowOutput[],
      moves: ToolpathMove[],
      outStepLevels: Set<number>,
      position: ToolpathPoint | null,
    ) => ToolpathPoint | null
  } {
    const corners = [
      { x: bbox.minX, y: bbox.minY },
      { x: bbox.maxX, y: bbox.minY },
      { x: bbox.maxX, y: bbox.maxY },
      { x: bbox.minX, y: bbox.maxY },
    ].map((p) => rotatePoint(p, cosNeg, sinNeg))

    const rotMinX = Math.min(...corners.map((c) => c.x))
    const rotMaxX = Math.max(...corners.map((c) => c.x))
    const rotMinY = Math.min(...corners.map((c) => c.y))
    const rotMaxY = Math.max(...corners.map((c) => c.y))
    const rotatedContours = contours.map((contour) => contour.map(([x, y]) => rotatePoint({ x, y }, cosNeg, sinNeg)))
    void startScanIndex

    if (adaptiveActive && curvatureField !== null) {
      const bCols = (curvatureField.width + 3) >> 2
      const bRows = (curvatureField.height + 3) >> 2
      const blockReach = Math.ceil(tipRadius / (4 * heightMapCellSize))
      const scallopLimit = 1.05 * hTarget

      const needsInfillAtRotXY = (rotX: number, rotY: number, sCurr: number): boolean => {
        const worldX = rotX * cosPos - rotY * sinPos
        const worldY = rotX * sinPos + rotY * cosPos
        const centerIdx = findNearestFiniteCurvatureCell(curvatureField, worldX, worldY, heightMap)
        if (centerIdx < 0) return false
        const col = centerIdx % curvatureField.width
        const row = (centerIdx - col) / curvatureField.width
        const bcCenter = col >> 2
        const brCenter = row >> 2
        const bcLo = Math.max(0, bcCenter - blockReach)
        const bcHi = Math.min(bCols - 1, bcCenter + blockReach)
        const brLo = Math.max(0, brCenter - blockReach)
        const brHi = Math.min(bRows - 1, brCenter + blockReach)
        let anyBlockNeeds = false
        for (let br = brLo; br <= brHi && !anyBlockNeeds; br += 1) {
          const bRowOff = br * bCols
          for (let bc = bcLo; bc <= bcHi; bc += 1) {
            if (blockMaxPredictedScallop(curvatureField, bRowOff + bc, sCurr, tipRadius) > scallopLimit) {
              anyBlockNeeds = true
              break
            }
          }
        }
        if (!anyBlockNeeds) return false

        const contactIdx = findBallContactCell(curvatureField, worldX, worldY, heightMap, tipRadius)
        if (contactIdx < 0) return false
        return cellPredictedScallop(curvatureField, contactIdx, crossUx, crossUy, sCurr, tipRadius) > scallopLimit
          || (contactIdx !== centerIdx
            && cellPredictedScallop(curvatureField, centerIdx, crossUx, crossUy, sCurr, tipRadius) > scallopLimit)
      }

      const localAdaptiveSpacingAtRotXY = (rotX: number, rotY: number): number => {
        const worldX = rotX * cosPos - rotY * sinPos
        const worldY = rotX * sinPos + rotY * cosPos
        const centerIdx = findNearestFiniteCurvatureCell(curvatureField, worldX, worldY, heightMap)
        if (centerIdx < 0) return Math.min(sMax, Math.max(effectiveSMin, sFlat))
        const contactIdx = findBallContactCell(curvatureField, worldX, worldY, heightMap, tipRadius)
        const evalSpacing = (cellIdx: number): number => {
          const { cosThetaPerp, kappaPerp } = directionalCurvatureAndCosSlope(
            curvatureField,
            cellIdx,
            crossUx,
            crossUy,
          )
          const spacing = adaptiveScallopSpacing(hTarget, tipRadius, cosThetaPerp, kappaPerp, adaptiveBounds)
          if (kappaPerp < 0) {
            const invReff = 1 / tipRadius + kappaPerp
            const rEff = invReff <= 1 / (6 * tipRadius)
              ? 6 * tipRadius
              : Math.max(0.1 * tipRadius, 1 / invReff)
            if (rEff > tipRadius) {
              return Math.min(sMax, Math.max(effectiveSMin, spacing * (tipRadius / rEff)))
            }
          }
          return spacing
        }
        const sCenter = evalSpacing(centerIdx)
        if (contactIdx < 0 || contactIdx === centerIdx) return sCenter
        return Math.min(sCenter, evalSpacing(contactIdx))
      }

      if (adaptiveStyle === 'local_infill') {
        adaptiveStripOriginY = rotMinY
        const edgePad = Math.min(sBase, sFlat) * 0.5
        const firstY = rotMinY + edgePad
        const lastYTarget = rotMaxY - edgePad
        const scaffoldYs: number[] = []
        if (lastYTarget <= firstY + 1e-6) {
          scaffoldYs.push(0.5 * (rotMinY + rotMaxY))
        } else {
          for (let y = firstY; y < lastYTarget - 1e-6; y += sBase) {
            scaffoldYs.push(y)
          }
          const prevY = scaffoldYs[scaffoldYs.length - 1]
          if (lastYTarget - prevY > 0.25 * effectiveSMin) {
            scaffoldYs.push(lastYTarget)
          }
        }

        const rows: ParallelScanlineRowInput[] = []
        const rowSpacings: number[] = []
        for (let si = 0; si < scaffoldYs.length; si += 1) {
          const rotY = scaffoldYs[si]
          const intervals = scanlineIntervalsForContours(rotatedContours, rotY)
          if (intervals.length > 0) {
            rows.push({ rotY, intervals })
            rowSpacings.push(sBase)
          }
        }

        const minStripLength = 1.5 * tipRadius
        const feather = 0.5 * tipRadius
        const sampleStep = Math.max(heightMapCellSize * 0.75, Math.min(heightMapCellSize, 0.25 * tipRadius))
        const bisectStrip = (
          yLo: number,
          yHi: number,
          xLo: number,
          xHi: number,
          depth: number,
        ): void => {
          const sCurr = yHi - yLo
          if (depth > 4 || sCurr <= effectiveSMin || xHi - xLo < minStripLength - 1e-6) return
          const yMid = 0.5 * (yLo + yHi)
          const yQuarterLo = yLo + 0.25 * sCurr
          const yQuarterHi = yLo + 0.75 * sCurr
          const sChild = 0.5 * sCurr

          const sampleCount = Math.max(2, Math.ceil((xHi - xLo) / sampleStep))
          const rawSpans: Array<[number, number]> = []
          let runStart: number | null = null
          let prevX = xLo

          for (let k = 0; k <= sampleCount; k += 1) {
            const rotX = xLo + ((xHi - xLo) * k) / sampleCount
            const needs = needsInfillAtRotXY(rotX, yMid, sCurr)
              || needsInfillAtRotXY(rotX, yQuarterLo, sCurr)
              || needsInfillAtRotXY(rotX, yQuarterHi, sCurr)
            if (needs) {
              if (runStart === null) runStart = rotX
            } else if (runStart !== null) {
              rawSpans.push([runStart, prevX])
              runStart = null
            }
            prevX = rotX
          }
          if (runStart !== null) {
            rawSpans.push([runStart, xHi])
          }
          if (rawSpans.length === 0) return

          const feathered: Array<[number, number]> = []
          for (let r = 0; r < rawSpans.length; r += 1) {
            const fStart = Math.max(xLo, rawSpans[r][0] - feather)
            const fEnd = Math.min(xHi, rawSpans[r][1] + feather)
            if (feathered.length > 0 && fStart <= feathered[feathered.length - 1][1] + 1e-6) {
              feathered[feathered.length - 1][1] = Math.max(feathered[feathered.length - 1][1], fEnd)
            } else {
              feathered.push([fStart, fEnd])
            }
          }

          const intervalsAtMid = scanlineIntervalsForContours(rotatedContours, yMid)
          for (let f = 0; f < feathered.length; f += 1) {
            const [mStart, mEnd] = feathered[f]
            if (mEnd - mStart < minStripLength - 1e-6) continue

            const clippedIntervals = intersectSpanWithIntervals(mStart, mEnd, intervalsAtMid)
            if (clippedIntervals.length > 0) {
              rows.push({ rotY: yMid, intervals: clippedIntervals })
              rowSpacings.push(sChild)
            }

            if (depth < 4 && sChild > effectiveSMin) {
              bisectStrip(yLo, yMid, mStart, mEnd, depth + 1)
              bisectStrip(yMid, yHi, mStart, mEnd, depth + 1)
            }
          }
        }

        for (let si = 0; si + 1 < scaffoldYs.length; si += 1) {
          bisectStrip(scaffoldYs[si], scaffoldYs[si + 1], rotMinX, rotMaxX, 1)
        }

        return {
          mode: 'full',
          rows,
          emitFromRowOutputs(rowOutputs, moves, outStepLevels, pos) {
            const collectedRuns: ToolpathPoint[][] = []
            const collectedScanlines: ParallelScanlineRun[] = []
            for (let ri = 0; ri < rowOutputs.length; ri += 1) {
              const rowIn = rows[ri]
              const rowOut = rowOutputs[ri]
              const spacingForRow = rowSpacings[ri]
              for (const z of rowOut.stepLevels) outStepLevels.add(z)
              const hasRunsByInterval = new Uint8Array(rowIn.intervals.length)
              for (let k = 0; k < rowOut.runs.length; k += 1) {
                const points = rowOut.runs[k]
                const ii = rowOut.runIntervalIndices[k]
                hasRunsByInterval[ii] = 1
                collectedRuns.push(points)
                if (useDirectionPlanner) {
                  collectedScanlines.push({ rotY: rowOut.rotY, points })
                }
              }
              for (let ii = 0; ii < rowIn.intervals.length; ii += 1) {
                if (hasRunsByInterval[ii] === 1) {
                  const [x1, x2] = rowIn.intervals[ii]
                  adaptiveStripRecords.push({
                    rotY: rowIn.rotY,
                    xStart: x1,
                    xEnd: x2,
                    spacing: spacingForRow,
                  })
                }
              }
            }
            if (useDirectionPlanner) {
              return emitPlannedScanlines(collectedScanlines, Math.max(stepoverDistance, sMax), moves, outStepLevels, pos)
            }
            if (collectedRuns.length > 0) {
              const optimized = optimizeSurfaceLinks({
                segments: collectedRuns,
                maxStepover: sMax,
                maxLinkDistance: linkMaxDistance,
                safeZ,
                startPoint: pos,
                liftedLink,
                straightLinkCheck: safeLinkCheck,
                retainedCheck,
              })
              appendAll(moves, optimized.moves)
              pos = optimized.endPoint
            }
            return pos
          },
        }
      }

      const rowStepSampleDist = Math.max(heightMapCellSize, Math.min(effectiveSMin * 0.5, tipRadius * 0.25))
      const rowStepAt = (rotY: number): number => {
        const intervals = scanlineIntervalsForContours(rotatedContours, rotY)
        if (intervals.length === 0) return effectiveSMin
        const samples: number[] = []
        for (let ii = 0; ii < intervals.length; ii += 1) {
          const [x1, x2] = intervals[ii]
          const len = x2 - x1
          const count = Math.max(2, Math.ceil(len / rowStepSampleDist))
          for (let k = 0; k <= count; k += 1) {
            const rotX = x1 + (len * k) / count
            samples.push(localAdaptiveSpacingAtRotXY(rotX, rotY))
          }
        }
        if (samples.length === 0) return effectiveSMin
        samples.sort((a, b) => a - b)
        const p5Idx = Math.max(0, Math.min(samples.length - 1, Math.floor(0.05 * (samples.length - 1))))
        return Math.min(sMax, Math.max(effectiveSMin, samples[p5Idx]))
      }

      const rowPlans: Array<{ rotY: number; spacing: number }> = []
      const startLookaheadStep = rowStepAt(rotMinY + 0.5 * Math.min(sFlat, sBase))
      let curRotY = rotMinY + 0.5 * Math.min(sFlat, startLookaheadStep)
      while (curRotY < rotMaxY - 1e-6) {
        const stepCurr = rowStepAt(curRotY)
        const stepHalf = rowStepAt(Math.min(rotMaxY, curRotY + 0.5 * stepCurr))
        const probeStep = Math.min(stepCurr, stepHalf)
        const stepEnd = rowStepAt(Math.min(rotMaxY, curRotY + probeStep))
        const step = Math.min(sMax, Math.max(effectiveSMin, Math.min(probeStep, stepEnd)))
        rowPlans.push({ rotY: curRotY, spacing: step })
        curRotY += step
      }
      if (rowPlans.length === 0) {
        const midY = 0.5 * (rotMinY + rotMaxY)
        rowPlans.push({ rotY: midY, spacing: rowStepAt(midY) })
      } else {
        const lastPlan = rowPlans[rowPlans.length - 1]
        if (rotMaxY - lastPlan.rotY > 0.65 * lastPlan.spacing) {
          const tailProbeStep = rowStepAt(Math.max(rotMinY, rotMaxY - 0.5 * effectiveSMin))
          const tailY = rotMaxY - 0.5 * Math.min(sFlat, tailProbeStep)
          if (tailY > lastPlan.rotY + 0.25 * effectiveSMin) {
            rowPlans.push({ rotY: tailY, spacing: Math.min(sMax, Math.max(effectiveSMin, tailProbeStep)) })
          }
        }
      }

      const rows: ParallelScanlineRowInput[] = []
      for (let ri = 0; ri < rowPlans.length; ri += 1) {
        const { rotY, spacing } = rowPlans[ri]
        adaptiveRowSpacings.push({ rotY, spacing })
        rows.push({ rotY, intervals: scanlineIntervalsForContours(rotatedContours, rotY) })
      }
      if (useDirectionPlanner) {
        return {
          mode: 'full',
          rows,
          emitFromRowOutputs(rowOutputs, moves, outStepLevels, pos) {
            const collectedScanlines: ParallelScanlineRun[] = []
            for (const rowOut of rowOutputs) {
              for (const z of rowOut.stepLevels) outStepLevels.add(z)
              for (const points of rowOut.runs) collectedScanlines.push({ rotY: rowOut.rotY, points })
            }
            return emitPlannedScanlines(collectedScanlines, Math.max(stepoverDistance, sMax), moves, outStepLevels, pos)
          },
        }
      }
      return {
        mode: 'segment-protect',
        rows,
        emitFromRowOutputs(rowOutputs, moves, outStepLevels, pos) {
          return foldSegmentProtectRows(rowOutputs, moves, outStepLevels, pos)
        },
      }
    }

    const rows: ParallelScanlineRowInput[] = []
    for (let rotY = rotMinY + stepoverDistance / 2; rotY < rotMaxY; rotY += stepoverDistance) {
      rows.push({ rotY, intervals: scanlineIntervalsForContours(rotatedContours, rotY) })
    }

    if (restDomainPaths) {
      return {
        mode: 'full',
        rows,
        emitFromRowOutputs(rowOutputs, moves, outStepLevels, pos) {
          if (useDirectionPlanner) {
            const collectedScanlines: ParallelScanlineRun[] = []
            for (const rowOut of rowOutputs) {
              for (const z of rowOut.stepLevels) outStepLevels.add(z)
              for (const points of rowOut.runs) collectedScanlines.push({ rotY: rowOut.rotY, points })
            }
            return emitPlannedScanlines(collectedScanlines, stepoverDistance, moves, outStepLevels, pos)
          }
          const collectedRuns: ToolpathPoint[][] = []
          for (const rowOut of rowOutputs) {
            for (const z of rowOut.stepLevels) outStepLevels.add(z)
            appendAll(collectedRuns, rowOut.runs)
          }
          if (collectedRuns.length > 0) {
            const gridCell = Math.max(linkMaxDistance, stepoverDistance * 4, 1e-4)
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
              let preLifted: ToolpathPoint[] | null = null
              if (pos !== null && pos.z < safeZ) {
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
                  const entry = cand.reverse ? run[run.length - 1] : run[0]
                  if (retainedCheck !== null && !retainedCheck.segmentIsClear(pos, entry)) continue
                  const lifted = liftedLink(pos, entry)
                  if (lifted) {
                    chosenIdx = cand.idx
                    chosenReverse = cand.reverse
                    preLifted = lifted
                    break
                  }
                  if (safeLinkCheck(pos, entry)) {
                    chosenIdx = cand.idx
                    chosenReverse = cand.reverse
                    break
                  }
                }
              }
              if (chosenIdx < 0) {
                let bestDistSq = Number.POSITIVE_INFINITY
                for (let i = 0; i < collectedRuns.length; i += 1) {
                  if (used[i]) continue
                  const run = collectedRuns[i]
                  const startP = run[0]
                  const endP = run[run.length - 1]
                  const dStart = pos ? (startP.x - pos.x) ** 2 + (startP.y - pos.y) ** 2 : 0
                  const dEnd = pos ? (endP.x - pos.x) ** 2 + (endP.y - pos.y) ** 2 : 0
                  const local = Math.min(dStart, dEnd)
                  if (local < bestDistSq) {
                    bestDistSq = local
                    chosenIdx = i
                    chosenReverse = dEnd < dStart
                  }
                }
              }
              used[chosenIdx] = 1
              remainingCount -= 1
              const rawRun = collectedRuns[chosenIdx]
              const cutPoints3D = chosenReverse ? [...rawRun].reverse() : rawRun
              const entryPoint = cutPoints3D[0]
              if (preLifted) {
                appendAll(moves, liftedLinkMoves(preLifted))
                pos = preLifted[preLifted.length - 1]
              } else if (pos && pos.z < safeZ) {
                const lifted = liftedLink(pos, entryPoint)
                if (lifted) {
                  appendAll(moves, liftedLinkMoves(lifted))
                  pos = lifted[lifted.length - 1]
                }
              }
              if (pos && pos.z < safeZ && (
                (slopeDomain !== null && !safeLinkCheck(pos, entryPoint))
                || (retainedCheck !== null && !retainedCheck.segmentIsClear(pos, entryPoint))
              )) {
                pos = retractToSafe(moves, pos, safeZ)
              }
              pos = transitionToCutEntry(moves, pos, entryPoint, safeZ, linkMaxDistance, safeLinkCheck)
              appendAll(moves, toOpenCutMoves3D(cutPoints3D))
              pos = cutPoints3D[cutPoints3D.length - 1]
            }
          }
          return pos
        },
      }
    }

    if (useDirectionPlanner) {
      return {
        mode: 'full',
        rows,
        emitFromRowOutputs(rowOutputs, moves, outStepLevels, pos) {
          const collectedScanlines: ParallelScanlineRun[] = []
          for (const rowOut of rowOutputs) {
            for (const z of rowOut.stepLevels) outStepLevels.add(z)
            for (const points of rowOut.runs) collectedScanlines.push({ rotY: rowOut.rotY, points })
          }
          return emitPlannedScanlines(collectedScanlines, stepoverDistance, moves, outStepLevels, pos)
        },
      }
    }

    return {
      mode: 'segment-protect',
      rows,
      emitFromRowOutputs(rowOutputs, moves, outStepLevels, pos) {
        return foldSegmentProtectRows(rowOutputs, moves, outStepLevels, pos)
      },
    }
  }

  const allMoves: ToolpathMove[] = []
  const allStepLevels = new Set<number>()
  const scanIndex = 0
  const baseContours = targetSilhouetteContours(modelFeatures)
  const baseCoveragePaths = unionClipperPaths(coverageContoursToClipperPaths(baseContours))
  // Tabs are NOT 2D-subtracted from coverage here — they were being subtracted
  // unconditionally, which carved a hole above every tab regardless of how far
  // below the cut surface the tab actually sat. Tab preservation is instead
  // handled per-point via minCutZAtPoint, which clamps cut Z up to tab.z_top
  // only where the surface would otherwise dip into a tab.
  // Name the clamps that actually ate into this operation, the same way the 2D
  // generators do. Avoiding a clamp without saying so leaves an unexplained bare
  // patch on the finished surface (issue #458).
  appendClampBlockedWarnings(
    warnings,
    clampsBlockingArea(project, baseCoveragePaths, { expansion: tool.radius }),
  )
  const protectedPaths = buildProtectedFootprintPaths(project, {
    targetFeatureIds: new Set(operation.target.source === 'features' ? operation.target.featureIds : []),
    featureExpansion: tool.radius + Math.max(0, operation.stockToLeaveRadial),
    clampExpansion: tool.radius,
    includeTabs: false,
    machiningEnvelopePaths: baseCoveragePaths,
  })
  const baseBounds = computeContourBounds([baseContours])
  if (!baseBounds) {
    warnings.push({ code: 'surfaceSilhouetteDegenerate' })
    return { moves: allMoves, stepLevels: allStepLevels }
  }

  // Resolve the region mask into the coverage domain before scanline
  // generation.  The coverage contours define the tool-centre area (the
  // scanline endpoints stay on the silhouette boundary, and the tool body
  // extends radius beyond), so use the centre-domain resolver: both
  // polarities dilate by centreInset.
  const centreInset = tool.radius + Math.max(0, operation.stockToLeaveRadial ?? 0)
  const coverageContours = restDomainPaths
    ? clipperPathsToTupleContours(intersectClipperPaths(baseCoveragePaths, restDomainPaths))
    : regionMask
      ? clipperPathsToTupleContours(resolveRegionDomainCentre(baseCoveragePaths, regionMask, centreInset))
      : baseContours
  const slopeContours = slopeDomain === null ? coverageContours
    : clipperPathsToTupleContours(intersectSurfaceSlopeDomain(coverageContoursToClipperPaths(coverageContours), slopeDomain))
  if (slopeDomain !== null && slopeContours.length === 0) {
    warnings.push({ code: 'finishSlopeEmpty' })
    return { moves: allMoves, stepLevels: allStepLevels }
  }
  const clippedContours = subtractProtectedContours(slopeContours, protectedPaths)
  if (slopeDomain !== null) linkInSlopeDomain = createSurfaceDomainLinkCheck(coverageContoursToClipperPaths(clippedContours))
  if (useDirectionPlanner && (slopeDomain !== null || regionMask !== null || restDomainPaths !== null || protectedPaths.length > 0)) {
    linkInPlannedDomain = linkInSlopeDomain ?? createSurfaceDomainLinkCheck(coverageContoursToClipperPaths(clippedContours))
  }
  const clippedBounds = computeContourBounds([clippedContours])
  const finishParallelResult = (): FinishSurfaceParallelResult => {
    if (shankClearanceHit) {
      warnings.push({ code: 'taperedBallShankClearance' })
    }

    if (!adaptiveActive) {
      return { moves: allMoves, stepLevels: allStepLevels }
    }

    const tipDiameter = 2 * tipRadius
    let stepoverRatioAtMove: ((move: ToolpathMove) => number | undefined) | undefined
    if (adaptiveStyle === 'variable_pitch' && adaptiveRowSpacings.length > 0) {
      const rows = adaptiveRowSpacings
      stepoverRatioAtMove = (move: ToolpathMove): number | undefined => {
        if (move.kind === 'rapid' || move.kind === 'plunge') return undefined
        const mx = 0.5 * (move.from.x + move.to.x)
        const my = 0.5 * (move.from.y + move.to.y)
        const rotY = mx * sinNeg + my * cosNeg
        let lo = 0
        let hi = rows.length - 1
        while (lo < hi) {
          const mid = (lo + hi) >> 1
          if (rows[mid].rotY < rotY) lo = mid + 1
          else hi = mid
        }
        let bestIdx = lo
        if (lo > 0 && Math.abs(rows[lo - 1].rotY - rotY) < Math.abs(rows[lo].rotY - rotY)) {
          bestIdx = lo - 1
        }
        return rows[bestIdx].spacing / tipDiameter
      }
    } else if (adaptiveStyle === 'local_infill' && adaptiveStripRecords.length > 0) {
      const bandHeight = Math.max(sBase, 1e-6)
      const stripBands = new Map<number, AdaptiveStripRecord[]>()
      for (let i = 0; i < adaptiveStripRecords.length; i += 1) {
        const rec = adaptiveStripRecords[i]
        const band = Math.floor((rec.rotY - adaptiveStripOriginY) / bandHeight)
        let list = stripBands.get(band)
        if (!list) {
          list = []
          stripBands.set(band, list)
        }
        list.push(rec)
      }
      stepoverRatioAtMove = (move: ToolpathMove): number | undefined => {
        if (move.kind === 'rapid' || move.kind === 'plunge') return undefined
        const mx = 0.5 * (move.from.x + move.to.x)
        const my = 0.5 * (move.from.y + move.to.y)
        const rotX = mx * cosNeg - my * sinNeg
        const rotY = mx * sinNeg + my * cosNeg
        const centerBand = Math.floor((rotY - adaptiveStripOriginY) / bandHeight)
        let bestSpacing = sBase
        for (let b = centerBand - 1; b <= centerBand + 1; b += 1) {
          const list = stripBands.get(b)
          if (!list) continue
          for (let i = 0; i < list.length; i += 1) {
            const rec = list[i]
            if (
              rec.spacing < bestSpacing
              && Math.abs(rec.rotY - rotY) <= 1.05 * rec.spacing
              && rotX >= rec.xStart - 1e-4
              && rotX <= rec.xEnd + 1e-4
            ) {
              bestSpacing = rec.spacing
            }
          }
        }
        return bestSpacing / tipDiameter
      }
    }

    return {
      moves: allMoves,
      stepLevels: allStepLevels,
      ...(stepoverRatioAtMove !== undefined ? { stepoverRatioAtMove } : {}),
    }
  }

  if (!clippedBounds) {
    if (operation.debugToolpath && regionMask && !regionMask.baseIncludesSubject) {
      warnings.push({ code: 'debug', params: { text: 'Debug: region mask does not intersect the model silhouette' } })
    } else if (operation.debugToolpath) {
      warnings.push({ code: 'debug', params: { text: 'Debug: protected footprints remove all finish surface coverage' } })
    }
    return finishParallelResult()
  }

  const planned = planScanlineEmission(clippedContours, clippedBounds, scanIndex)
  const floorContext: SurfaceFloorConstraintContext = parallelContext?.floorContext ?? {
    stockFloor: Number.NEGATIVE_INFINITY,
    effectiveBottom: Number.NEGATIVE_INFINITY,
    tabFootprints: [],
    relatedSubtracts: [],
  }
  const retainedBands = parallelContext?.retainedBands ?? null
  const buildWorkerSetup = (): ParallelScanlineWorkerSetup => ({
    heightMap,
    positions: transformedPos,
    index,
    tool,
    axialLeave,
    topSurfaceSampleDistance,
    heightMapCellSize,
    cosPos,
    sinPos,
    floor: floorContext,
    retainedBands,
    mode: planned.mode,
    hasVisibleTabs,
    maxTabTop,
    hasMultipleSubtractSteps,
  })
  const foldAndEmit = (rowOutputs: readonly ParallelScanlineRowOutput[]): FinishSurfaceParallelResult => {
    planned.emitFromRowOutputs(rowOutputs, allMoves, allStepLevels, null)
    return finishParallelResult()
  }

  if (parallelContext?.surfaceBatchPool && planned.rows.length > 0) {
    const jobs = batchParallelScanlineRowJobs(planned.rows)
    const meshFp = exactMeshBufferFingerprint(transformedPos, index)
    const hmFp = fingerprintHeightMap(heightMap)
    const tb = tool.taperedBall
    const toolSig = `${tool.type}:${tool.diameter}:${tool.vBitAngle ?? 'none'}:${tb ? `${tb.tipRadius},${tb.taperAngle},${tb.cuttingLength}` : ''}`
    const extraKey = JSON.stringify({
      axialLeave,
      topSurfaceSampleDistance,
      heightMapCellSize,
      cosPos,
      sinPos,
      mode: planned.mode,
      hasVisibleTabs,
      maxTabTop,
      hasMultipleSubtractSteps,
      floor: floorContext,
      retainedBands,
    })
    const contextKey = `parallel:${parallelContext.contextKey ?? 'default'}:${meshFp}:${hmFp}:${toolSig}:${extraKey}`
    return runSurfaceKernelBatch(
      parallelContext.surfaceBatchPool,
      SURFACE_KERNEL_IDS.parallelScanlines,
      buildWorkerSetup(),
      jobs,
      createParallelScanlineKernelInstance,
      { contextKey, signal: parallelContext.signal },
    ).then((jobResults) => {
      const rowOutputs: ParallelScanlineRowOutput[] = []
      for (let i = 0; i < jobResults.length; i += 1) {
        const res = jobResults[i].payload
        if (res.shankClearanceHit) shankClearanceHit = true
        appendAll(rowOutputs, res.rows)
      }
      return foldAndEmit(rowOutputs)
    })
  }

  const rowCtx: ParallelScanlineRowEvaluatorContext = {
    heightMap,
    tool,
    axialLeave,
    topSurfaceSampleDistance,
    heightMapCellSize,
    cosPos,
    sinPos,
    support,
    minCutZAtPoint,
    hasMachinableSurface,
    retainedCheck,
    scanPointZ,
    parallelCliffOracle,
    mode: planned.mode,
  }
  const onShank = (): void => {
    shankClearanceHit = true
  }
  const rowOutputs: ParallelScanlineRowOutput[] = planned.rows.map((row) =>
    evaluateParallelScanlineRow(row, rowCtx, onShank))
  return foldAndEmit(rowOutputs)
}
