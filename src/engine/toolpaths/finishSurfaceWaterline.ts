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

import { buildSurfaceSlopeDomain, createSurfaceDomainLinkCheck, intersectSurfaceSlopeDomain } from './finishSurfaceSlope'
import ClipperLib from 'clipper-lib'
import type { ToolpathWarning } from './warningCodes'
import type { CutDirection, Operation, Project, SketchFeature } from '../../types/project'
import { convertLength } from '../../utils/units'

export interface IntersectingAddFeature {
  feature: SketchFeature
  paths: ClipperPath[]
  bottomZ: number
  topZ: number
}
import {
  DEFAULT_CLIPPER_SCALE,
  applyContourDirectionBySide,
  checkMaxCutDepthWarning,
  isClockwise,
  normalizeWinding,
  toClipperPath,
} from './geometry'
import { buildExactCutterSupport, type ExactCutterSupport } from './exactCutterSupport'
import { sliceMeshAtLevelsBatch, sliceMeshAtZ } from './meshSlicing'
import { getCachedModelSliceIndex } from './modelSection'
import { simplifyClosedRing } from './arcReconstruction'
import { restoreCurveChords, serializeCurveChords, type SerializedCurveChord } from './curveChordEvidence'
import {
  chooseHeightMapCellSize,
  computeXYBounds,
  getCachedHeightMap,
  safeToolTipZAt,
  type FinishSurfaceParallelCacheHost,
  type HeightMap,
} from './finishSurfaceParallel'
import {
  appendClampBlockedWarnings,
  buildProtectedFootprintPaths,
  clampsBlockingArea,
  differenceClipperPaths,
  intersectClipperPaths,
  offsetClipperPaths,
  pathsContainEnvelope,
  pointInClipperPaths,
  safeSubtractBottomZAtPoint,
  unionClipperPaths,
  unionClipperPathsEvenOdd,
} from './modelProtection'
import { retractToSafe, rotateContourToNearestEntry, toClosedCutMoves, toOpenCutMoves, transitionToCutEntry } from './pocket'
import { resolveRegionDomainCentre } from './regionDomain'
import { buildRegionMask } from './regions'
import {
  CLIPPER_WASM_END_TYPE,
  CLIPPER_WASM_FILL_TYPE,
  CLIPPER_WASM_JOIN_TYPE,
  differencePathsWasm,
  intersectPathsWasm,
  offsetPolygons,
  pointInPathsWasm,
  unionPathsWasm,
  xorPathsWasm,
} from '../clipperWasm'
import type { ClipperPath, NormalizedTool, ToolpathMove, ToolpathPoint } from './types'
import { appendAll } from './appendAll'
import {
  DEFAULT_WATERLINE_STEEP_SLOPE_DEGREES,
  finishScallopSpacing,
  finishScallopWaterlineStepdown,
  hasConfiguredFinishScallopHeight,
} from './scallopHeight'
import {
  adaptiveScallopSpacing,
  buildSurfaceCurvatureField,
  directionalCurvatureAndCosSlope,
} from './surfaceCurvatureField'
import {
  effectiveToolTipRadius,
  taperedBallGeometry,
  taperedBallReach,
  type TaperedBallProfile,
} from '../../taperedBallGeometry'
import type { RetainedMaterialCheck } from './retainedMaterial'
import type { FinishModelSurface } from './finishModelSurface'
import type { ComputeJob, ComputeKernelInstance } from '../computePool/protocol'
import {
  SURFACE_KERNEL_IDS,
  runSurfaceKernelBatch,
  type SurfaceComputePoolProvider,
} from './surfaceParallelKernels'
import { buildHeightMapCliffOracle, refineSurfacePathAtCliffs, type CliffRefineOracle } from './surfacePathCliffs'
import { isUphillFinishTool } from './surfaceDirectionPlanner'

const WATERLINE_LENGTH_EPSILON_MM = 0.01

/**
 * The exact cutter support a zero-stock waterline ring is dropped on (#1347),
 * or null when nothing would read it.
 *
 * The height map is the model sampled at cell centres, so a wall's top edge
 * between two centres is seen up to a cell late, and a flat cutter that
 * overhangs it by less than that reads the floor beside the wall: the ring is
 * emitted at the floor with the cutter standing inside the wall, by more the
 * coarser the map. Dropping the cutter on the mesh's own triangles there, as
 * parallel and constant scallop do, finds the wall.
 *
 * A waterline ring is tangent to its wall by construction, and an exact drop at
 * the full radius would lift a ring that rounding left a few microns inside the
 * wall onto the wall's top, leaving the wall unfinished. The drop is therefore
 * made with the radius short by `lengthEpsilon`, the generator's length
 * tolerance: the cutter never stands further inside the model than that,
 * whatever the cell size.
 *
 * Flat end mills and V-bits only; a ball's contact at a wall is not a step and
 * its rings are not changed here. Only rings projected onto the target contact
 * read the support, so with stock to leave it is not built.
 */
export function buildWaterlineCutterSupport(
  mesh: Parameters<typeof buildExactCutterSupport>[0],
  heightMap: HeightMap,
  tool: NormalizedTool,
  lengthEpsilon: number,
  projectsToTargetContact: boolean,
): ExactCutterSupport | null {
  if (!projectsToTargetContact) return null
  if (tool.type === 'tapered_ball_endmill' && tool.taperedBall) {
    const profile = tool.taperedBall
    if (profile.outerRadius <= lengthEpsilon) return null
    const shrunkOuter = Math.max(profile.outerRadius - lengthEpsilon, profile.tipRadius + 1e-6)
    const shrunk = taperedBallGeometry({
      diameter: 2 * shrunkOuter,
      tipRadius: profile.tipRadius,
      taperAngle: profile.taperAngle,
      cuttingLength: profile.cuttingLength,
    })
    if (!shrunk) return null
    return buildExactCutterSupport(mesh, heightMap, {
      ...tool,
      radius: shrunk.outerRadius,
      diameter: 2 * shrunk.outerRadius,
      taperedBall: shrunk,
    })
  }
  if ((tool.type !== 'flat_endmill' && tool.type !== 'v_bit') || tool.radius <= lengthEpsilon) return null
  return buildExactCutterSupport(mesh, heightMap, { ...tool, radius: tool.radius - lengthEpsilon })
}

/**
 * How many times over the adaptive refinement may cover the model footprint
 * (issue #698).
 *
 * The refinement's cost is the length of path it emits, and covering an area
 * `A` at spacing `s` costs `A / s` of path. So the bound is stated as an area
 * ratio, with the spacing cancelling out of it: the refinement may cover
 * `WATERLINE_REFINEMENT_COVERAGE * footprintArea`, and when the bands and caps
 * it has to fill add up to more than that, every one of them is machined at a
 * proportionally coarser spacing
 *
 *     effective = requested * demandArea / (COVERAGE * footprintArea)
 *
 * rather than the first ones getting everything they ask for and the rest
 * getting nothing.
 *
 * **What this replaces was a single global ring counter spent top-down**, which
 * made a finer Adaptive spacing produce *worse* coverage: halving the spacing
 * doubled what each band consumed, so the counter ran out higher up the model
 * and everything below it was left uncut. On a synthetic hills-and-flats
 * fixture (3 mm ball, 0.5 mm stepdown) the share of flat area never cut ran
 * 14.3 / 14.3 / 16.2 / 33.9 % at 1.20 / 0.60 / 0.30 / 0.15 mm — backwards, and
 * at 0.15 mm no better than switching adaptive refinement off entirely.
 *
 * Stating the bound this way fixes that by construction rather than by tuning.
 * `demandArea` is a property of the model and the coarse level set, not of the
 * spacing — measured at 1.00x footprint on the hills fixture at 0.30 mm and the
 * same 1.00x at 0.15 mm — so `effective` is a *fixed multiple* of `requested`.
 * Halving Adaptive spacing halves the spacing actually machined, budget or no
 * budget. It is also scale-free, which a ring count is not: a 600 mm part gets
 * 100x the budget of a 60 mm one, so the same setting means the same thing on
 * both.
 *
 * Measured demand, i.e. what each fixture would need for the budget never to
 * bind at all:
 *
 *     hills fixture, 0.30 mm and 0.15 mm    1.00x footprint
 *     hills fixture, 0.25 mm stepdown       3.43x footprint
 *     Makera_Model.camj, default            4.56x footprint
 *
 * 2 sits well above the first and below the last on purpose. The hills fixture
 * is the one whose acceptance criterion is monotone coverage, and it clears the
 * bound at every spacing tested, so its refinement is never coarsened. Makera
 * is the one that pays, and what it buys there is the pair of criteria that
 * pull against each other, since cusp height goes as the *square* of spacing:
 *
 *                      spacing            flat p90   never cut   moves     gen
 *     shipped          0.0100 in          0.992 mm      0.3 %  115,828    8.6 s
 *     COVERAGE 3       0.0100 -> 0.0152   0.048 mm      0.0 %  177,119   24.2 s
 *     COVERAGE 2       0.0100 -> 0.0228   0.064 mm      0.0 %  117,791   14.1 s
 *     COVERAGE 1.5     0.0100 -> 0.0304   0.098 mm      0.0 %   90,157   11.8 s
 *     no bound         0.0100             0.041 mm      0.0 %  271,836   33.1 s
 *
 * 3 costs 2.8x the shipped generation time, and 1.5 lands on the 0.10 mm cusp
 * budget with nothing to spare. 2 is the only row with room on both.
 */
const WATERLINE_REFINEMENT_COVERAGE = 2

/**
 * Catastrophic backstop on inserted rings — **not** the allocator (issue #698).
 *
 * `WATERLINE_REFINEMENT_COVERAGE` bounds the refinement's total path length but
 * not the number of rings that length is cut into, and a model dense in tiny
 * peaks emits very short rings that each still cost a Clipper offset and a
 * link. This stops that case spinning, and nothing else — it sits an order of
 * magnitude above both calibration fixtures (2,199 rings on the hills fixture
 * at 0.15 mm, 2,888 on Makera with no bound at all), so an ordinary model never
 * reaches it. When it does fire the operation says so with
 * `waterlineRefinementTruncated`, because unlike coarsening it leaves the
 * surface uneven rather than uniformly rougher.
 */
const WATERLINE_PROJECTED_MAX_TOTAL_RINGS = 20_000
const WATERLINE_ADAPTIVE_Z_KEY_DECIMALS = 6
const WATERLINE_PROJECTED_MIN_BBOX_OVERLAP = 0.05
const WATERLINE_PROJECTED_PARENT_MAX_AREA_RATIO = 8

/**
 * Deviation a waterline finish contour may carry, in mm (issue #685).
 *
 * `sliceMeshAtZDetailed` emits one contour vertex per triangle-edge crossing
 * and nothing downstream thinned it — `cleanClipperPath(path, 1.0)` drops
 * vertices closer than 0.1 um at `DEFAULT_CLIPPER_SCALE`, i.e. nothing for a
 * real mesh. Every one of them then entered a `ClipperOffset.Execute` per Z
 * level over a shadow that only ever grows, and that cost is superlinear in the
 * total: the mesh behind #673 handed 3,978,229 contour vertices to Clipper and
 * spent 177.9 s of a 305.2 s run inside that one offset.
 *
 * **This is not #677's tolerance and cannot be argued the way #677's was.** In
 * roughing the contours are a keep-out, so thinning could be paid for by
 * expanding the keep-out by the error measured — the error always moves the
 * boundary away from the model and the worst case is extra stock. Here the
 * offset contours *are* the cut path, so the error lands in the finished
 * surface and can go either way.
 *
 * **The obvious bound is wrong, and measuring it is what found that out.**
 * `simplifyClosedRing` reports a true Hausdorff bound, and it is tempting to
 * conclude that a constant offset carries it through to the ring. It does not:
 * an outward offset at a *concave* corner is trimmed where the two walls'
 * offsets collide, and moving each wall by `d` moves that trim vertex along the
 * valley bisector by `d / sin(theta / 2)`, which is unbounded as the valley
 * narrows. Measured on `Oldman-splash-final.camj` at 5 um, the emitted ring
 * moves by up to **129x** the tolerance.
 *
 * That excursion is a tool-*centre* artifact, not a surface error. At a trim
 * vertex the cutter is simultaneously tangent to both valley walls — it has
 * bottomed out — so what moves is where it stops, not what it removes. The
 * surface is the boundary the cutter stays tangent to, and that is the shadow
 * the ring is offset from. Measured there, on the same two models, per boundary
 * vertex against the undecimated boundary:
 *
 *                          p50     p99     p99.9   worst
 *     #673's relief       0.0d    1.0d    1.3d     1.5d  (7.4 um)
 *     Oldman-splash       0.0d    1.0d    1.3d     5.0d  (25.0 um)
 *
 * 5 um is chosen against that measurement rather than against the nominal
 * bound. Oldman's own scallop between adjacent passes — a 1.5875 mm ball at its
 * 0.02 in micro-stepover — is 21.7 um, so even that model's worst single vertex
 * sits at the finish the pass already leaves, and 99.9% of its surface is
 * inside 6.5 um.
 *
 * Tightening does not buy what it looks like it should: at 2.5 um the worst case
 * only improves to 5.1 um and 17.8 um, the operation costs 31% more, and the
 * densest slice grows to 10,531 vertices, which spends most of the headroom
 * under `DEFAULT_WATERLINE_SLICE_VERTEX_BUDGET`. Loosening falls off a cliff: at
 * 10 um Oldman's worst case jumps to 294 um, because features start collapsing
 * rather than merely shifting.
 *
 * It is expressed in mm and converted, because waterline runs in project units
 * and `sliceDecimationTolerance`'s `clamp(r * 0.01, 0.002, 0.02)` — fine where
 * it lives, since roughing re-expands the keep-out by the measured error — would
 * mean 51-508 um on an inch project.
 */
export const WATERLINE_SLICE_DECIMATION_TOLERANCE_MM = 0.005

/**
 * Contour vertices one mesh slice may hand to Clipper before the operation is
 * refused (issue #685).
 *
 * Decimation buys a large constant factor but not a complexity class, so this
 * is the backstop for a mesh dense enough to blow through it. Measured through
 * `generateFinishSurfaceWaterline` with decimation in place and this budget
 * disabled, node v26.0.0 on an i7-8850H, two fixture families that agree:
 *
 *     densest slice   wall          CPU        source
 *              649    3.2 s         4.1 s      Oldman-splash-final.camj (real)
 *            4 001    3.2 s         4.6 s      tapered relief tube, sawtooth
 *            8 001    9.8-16.0 s   11.4-12.2 s tapered relief tube, sawtooth
 *            8 334    9.6 s        11.7 s      the mesh behind #673 (real)
 *           16 001   40.4-151.3 s  43.6-68.1 s tapered relief tube, sawtooth
 *           32 001  197.9-208.6 s 204.2-216.2 s tapered relief tube, sawtooth
 *
 * The synthetic tube and the real relief landing within 15% of each other at
 * ~8 000 is the cross-validation #677 could not get, and it is why this number
 * is trusted where that issue's island harness was not.
 *
 * **Deliberately per-slice, and the first draft of this was per-operation.** A
 * cumulative count was tried first and does not work: the same real mesh spends
 * 210 428 vertices in 6.8 s at a 0.005 in stepdown and 77 918 in 9.6 s at
 * 0.02 in, because a finer stepdown gives the adaptive refinement less to
 * insert. Meanwhile the tube spends 224 007 in 198 s. Any threshold that
 * refuses the tube refuses the real file too. The vertex count of a *single*
 * slice is what the superlinear `ClipperOffset.Execute` is charged for, and it
 * is the quantity that orders the table above correctly.
 *
 * 12 000 is about the geometric mid-point of the densest usable row (8 334 real
 * at 11.7 s) and the lowest unusable one (16 001 at 43.6-68.1 s), and
 * interpolates to roughly 20 s. It is only 1.4x over the densest real mesh
 * measured, which is tighter headroom than #677 has, and that is a property of
 * this resolver rather than a choice: real relief work already sits at ten
 * seconds here, so a ten-second refusal point is not available. A mesh twice
 * that dense takes the better part of a minute, which is past where a browser's
 * slow-script watchdog starts complaining — refusing it with an actionable
 * message beats freezing the tab, which is #673's failure mode.
 *
 * The freeze itself is #675's to remove; this only bounds it.
 */
export const DEFAULT_WATERLINE_SLICE_VERTEX_BUDGET = 12_000

/**
 * Densest slice the operation has produced, checked as slices are built.
 *
 * Once `exceeded` is set every further mesh slice returns empty, which winds the
 * level builds and the adaptive refinement down within one iteration instead of
 * letting them run to completion on a mesh already known to be unbounded. The
 * caller then refuses the whole operation rather than emitting a partial
 * program built from the slices that happened to fit.
 *
 * `spent` is a diagnostic only — it is reported by `debugToolpath` and nothing
 * is refused on it; see the budget constant for why it cannot be the instrument.
 */
interface WaterlineSliceBudget {
  limit: number
  spent: number
  maxSlice: number
  exceeded: boolean
  /** Z of the slice that crossed the limit. */
  exceededAtZ: number
}

interface XYPoint {
  x: number
  y: number
}

function heightMapWithIntersectingAddTops(
  baseHeightMap: HeightMap,
  intersectingAdds: IntersectingAddFeature[],
): HeightMap {
  if (intersectingAdds.length === 0) return baseHeightMap

  const data = new Float32Array(baseHeightMap.data)
  const { width, height, originX, originY, cellSize } = baseHeightMap

  for (const add of intersectingAdds) {
    if (add.paths.length === 0) continue

    let minX = Number.POSITIVE_INFINITY
    let maxX = Number.NEGATIVE_INFINITY
    let minY = Number.POSITIVE_INFINITY
    let maxY = Number.NEGATIVE_INFINITY
    for (const path of add.paths) {
      for (const point of path) {
        const x = point.X / DEFAULT_CLIPPER_SCALE
        const y = point.Y / DEFAULT_CLIPPER_SCALE
        if (x < minX) minX = x
        if (x > maxX) maxX = x
        if (y < minY) minY = y
        if (y > maxY) maxY = y
      }
    }

    const colStart = Math.max(0, Math.floor((minX - originX) / cellSize))
    const colEnd = Math.min(width - 1, Math.floor((maxX - originX) / cellSize))
    const rowStart = Math.max(0, Math.floor((minY - originY) / cellSize))
    const rowEnd = Math.min(height - 1, Math.floor((maxY - originY) / cellSize))
    for (let row = rowStart; row <= rowEnd; row += 1) {
      for (let col = colStart; col <= colEnd; col += 1) {
        const x = originX + (col + 0.5) * cellSize
        const y = originY + (row + 0.5) * cellSize
        if (!pointInClipperPaths(add.paths, { x, y })) continue
        const index = row * width + col
        if (add.topZ > data[index]) data[index] = add.topZ
      }
    }
  }

  return { ...baseHeightMap, data }
}

/**
 * Clip contour/polyline boundaries against `clipPaths`, preserving either the
 * parts that lie INSIDE or OUTSIDE the clip region.
 *
 * Closed subjects are fed to Clipper as open polylines with their start point
 * appended to the end. Returned paths remain open polylines unless the clipped
 * result still forms a loop, in which case `closed[i]` is true and the
 * duplicate terminal point is removed.
 */
function mergeChainedOpenPaths(paths: ClipperPath[]): ClipperPath[] {
  // Clipper's open-path difference may emit a single connected polyline as
  // multiple segments that share endpoints (typically because they branch from
  // an original polygon vertex). Stitch them back together end-to-end.
  if (paths.length <= 1) return paths.filter((p) => p.length >= 2)

  const ptsEqual = (a: ClipperPath[number], b: ClipperPath[number]) => a.X === b.X && a.Y === b.Y
  const remaining = paths.filter((p) => p.length >= 2).map((p) => [...p])
  const merged: ClipperPath[] = []
  while (remaining.length > 0) {
    let current = remaining.shift()!
    let changed = true
    while (changed) {
      changed = false
      for (let i = 0; i < remaining.length; i += 1) {
        const other = remaining[i]
        const curStart = current[0]
        const curEnd = current[current.length - 1]
        const othStart = other[0]
        const othEnd = other[other.length - 1]
        if (ptsEqual(curEnd, othStart)) {
          current = [...current, ...other.slice(1)]
        } else if (ptsEqual(curEnd, othEnd)) {
          current = [...current, ...other.slice(0, -1).reverse()]
        } else if (ptsEqual(curStart, othEnd)) {
          current = [...other, ...current.slice(1)]
        } else if (ptsEqual(curStart, othStart)) {
          current = [...other.slice().reverse(), ...current.slice(1)]
        } else {
          continue
        }
        remaining.splice(i, 1)
        changed = true
        break
      }
    }
    merged.push(current)
  }
  return merged
}

function clipContourBoundariesByRegion(
  subjectPaths: ClipperPath[],
  clipPaths: ClipperPath[],
  subjectClosed: boolean[],
  keepInside: boolean,
): { paths: ClipperPath[]; closed: boolean[] } {
  if (subjectPaths.length === 0) return { paths: [], closed: [] }
  if (clipPaths.length === 0) {
    return {
      paths: subjectPaths.map((path) => [...path]),
      closed: [...subjectClosed],
    }
  }

  const openSubjects: ClipperPath[] = []
  for (let i = 0; i < subjectPaths.length; i += 1) {
    const path = subjectPaths[i]
    if (path.length < 2) continue
    openSubjects.push(
      subjectClosed[i]
        ? [...path, { X: path[0].X, Y: path[0].Y }]
        : [...path],
    )
  }
  if (openSubjects.length === 0) return { paths: [], closed: [] }

  const clipper = new ClipperLib.Clipper()
  clipper.AddPaths(openSubjects, ClipperLib.PolyType.ptSubject, false)
  clipper.AddPaths(clipPaths, ClipperLib.PolyType.ptClip, true)
  const polytree = new ClipperLib.PolyTree()
  clipper.Execute(
    keepInside ? ClipperLib.ClipType.ctIntersection : ClipperLib.ClipType.ctDifference,
    polytree,
    ClipperLib.PolyFillType.pftNonZero,
    ClipperLib.PolyFillType.pftNonZero,
  )

  // OpenPathsFromPolyTree exists at runtime on the Clipper static, but is
  // missing from the bundled .d.ts. Cast to access it.
  const ClipperStatic = ClipperLib.Clipper as unknown as {
    OpenPathsFromPolyTree(tree: unknown): ClipperPath[]
  }
  const openPaths = ClipperStatic.OpenPathsFromPolyTree(polytree)
  const stitched = mergeChainedOpenPaths(openPaths)
  // After stitching, detect paths whose start and end coincide — those are
  // closed loops (contour wasn't actually cut by the clip region).
  const closed: boolean[] = stitched.map((p) => (
    p.length >= 3 && p[0].X === p[p.length - 1].X && p[0].Y === p[p.length - 1].Y
  ))
  const normalized = stitched.map((p, i) => (
    closed[i] ? p.slice(0, -1) : p
  ))
  return { paths: normalized, closed }
}

function clipContourBoundariesToRegion(
  closedContourPaths: ClipperPath[],
  clipPaths: ClipperPath[],
): { paths: ClipperPath[]; closed: boolean[] } {
  return clipContourBoundariesByRegion(
    closedContourPaths,
    clipPaths,
    closedContourPaths.map(() => true),
    true,
  )
}

function clipContourBoundariesAgainstRegion(
  subjectPaths: ClipperPath[],
  clipPaths: ClipperPath[],
  subjectClosed: boolean[] = subjectPaths.map(() => true),
): { paths: ClipperPath[]; closed: boolean[] } {
  return clipContourBoundariesByRegion(subjectPaths, clipPaths, subjectClosed, false)
}

/**
 * Mesh cross-section at one Z, thinned to `decimationTolerance` and charged
 * against the operation's vertex budget.
 *
 * Unlike `surfaceStepdown3d.ts`'s function of the same name there is no margin
 * to re-expand by and no deviation to report: these contours are the cut path,
 * not a keep-out, so the tolerance itself is the bound on the surface error and
 * expanding the ring would gouge on one side while leaving a ridge on the other
 * (issue #685).
 *
 * A tolerance of 0 disables thinning outright, which is what keeps a coarse or
 * box-like cross-section byte-identical: RDP has no vertex to drop there, but
 * skipping it also skips the ring rebuild.
 */
export interface WaterlineSliceWorkerSetup {
  readonly positions: Float32Array
  readonly index: Uint32Array
  readonly sliceDecimationTolerance: number
  readonly effectiveBottom: number
  readonly modelTopZ: number
  readonly sliceSampleEpsilon: number
  readonly sliceLimit: number
  readonly useWasm?: boolean
}

export interface WaterlineSliceWorkerJob {
  readonly z: number
}

export interface WaterlineSliceWorkerResult {
  readonly z: number
  readonly clampedZ: number
  readonly meshPaths: ClipperPath[]
  readonly meshPathChords?: SerializedCurveChord[]
  readonly sliceVerts: number
}

export interface WaterlineOffsetWorkerSetup {
  readonly toolOffset: number
  readonly useWasm?: boolean
}

export interface WaterlineOffsetWorkerJob {
  readonly shadow: ClipperPath[]
  readonly shadowChords?: SerializedCurveChord[]
}

export interface WaterlineOffsetWorkerResult {
  readonly contourPaths: ClipperPath[]
  readonly contourChords?: SerializedCurveChord[]
}

export interface IntersectingAddSpan {
  readonly paths: ClipperPath[]
  readonly pathChords?: SerializedCurveChord[]
  readonly bottomZ: number
  readonly topZ: number
}

export interface WaterlineBandWorkerSetup {
  readonly stepoverDistance: number
  readonly maxRingsPerBand: number
  readonly waterlineLengthEpsilon: number
  readonly intersectingAdds: readonly IntersectingAddSpan[]
  readonly toolOffset: number
  readonly projectTerminalCapsToTargetContact: boolean
  readonly useWasm?: boolean
  readonly taperedBall?: {
    readonly profile: TaperedBallProfile
    readonly radialLeave: number
  }
}

export type WaterlineBandTask =
  | {
      readonly kind: 'band'
      readonly upperZ: number
      readonly upperContourPaths: ClipperPath[]
      readonly lowerZ: number
      readonly lowerContourPaths: ClipperPath[]
      readonly lowerPath: ClipperPath
      readonly matchedUpperPaths: ClipperPath[]
      readonly bandPaths: ClipperPath[]
      readonly taskChords?: SerializedCurveChord[]
      readonly gap: number
      readonly source: 'projectedBand' | 'projectedCap'
    }
  | {
      readonly kind: 'capTerminal'
      readonly z: number
      readonly path: ClipperPath
      readonly terminalCapPaths: ClipperPath[]
      readonly clippedTerminalPaths: ClipperPath[]
      readonly taskChords?: SerializedCurveChord[]
    }

export interface WaterlineBandWorkerJob {
  readonly tasks: readonly WaterlineBandTask[]
}

export interface WaterlineEmittedBandRing {
  readonly z: number
  readonly contourPaths: ClipperPath[]
  readonly ringChords?: SerializedCurveChord[]
  readonly source: 'projectedBand' | 'projectedCap'
  readonly projectZMax: number
}

export interface WaterlineBandTaskOutput {
  readonly kind: 'band' | 'capTerminal'
  readonly rings: WaterlineEmittedBandRing[]
  readonly hitPassLimit: boolean
  readonly limitRingIndex?: number
}

export interface WaterlineBandWorkerResult {
  readonly items: WaterlineBandTaskOutput[]
}

export interface WaterlineParallelExecutionContext {
  readonly surfaceBatchPool?: SurfaceComputePoolProvider
}

/**
 * Minimum mesh triangle count for routing Waterline Clipper calls through Seam 4
 * WASM (`clipper2_kernel.wasm`).
 *
 * Clipper2 WASM matches `clipper-lib` within `<= 0.5 µm` (`surfaceWasmEquivalence.test.ts`),
 * but Clipper2's scanbeam ring order, `clean_closed_ring`, and `__int128` rounding
 * differ from Clipper1 (`clipper-lib`) on legacy `< 10,000`-tri `.camj` fixtures
 * locked by `finishSurfaceSlopeParity.test.ts`'s byte-exact G-code SHA-256 baseline,
 * whereas `>= 10,000`-tri reliefs (`53k`, `61k` `hillsWaterlineProject`) get the
 * full Waterline WASM speedup (`~139–141 ms`).
 */
const WATERLINE_WASM_MIN_TRIANGLES = 10_000

function waterlineUnion(paths: ClipperPath[], useWasm = true): ClipperPath[] {
  if (!useWasm || serializeCurveChords(paths).length > 0) return unionClipperPaths(paths)
  return unionPathsWasm(paths)
}

function waterlineUnionEvenOdd(paths: ClipperPath[], useWasm = true): ClipperPath[] {
  if (!useWasm || serializeCurveChords(paths).length > 0) return unionClipperPathsEvenOdd(paths)
  return unionPathsWasm(paths, CLIPPER_WASM_FILL_TYPE.EvenOdd)
}

function waterlineDifference(subject: ClipperPath[], clip: ClipperPath[], useWasm = true): ClipperPath[] {
  if (!useWasm || serializeCurveChords(subject).length > 0 || serializeCurveChords(clip).length > 0) {
    return differenceClipperPaths(subject, clip)
  }
  return differencePathsWasm(subject, clip)
}

function waterlineIntersect(subject: ClipperPath[], clip: ClipperPath[], useWasm = true): ClipperPath[] {
  if (!useWasm || serializeCurveChords(subject).length > 0 || serializeCurveChords(clip).length > 0) {
    return intersectClipperPaths(subject, clip)
  }
  return intersectPathsWasm(subject, clip)
}

function waterlineOffset(paths: ClipperPath[], delta: number, useWasm = true): ClipperPath[] {
  if (paths.length === 0) return []
  if (Math.abs(delta) <= 1e-9) return paths
  if (!useWasm || serializeCurveChords(paths).length > 0) return offsetClipperPaths(paths, delta)
  return offsetPolygons(
    paths,
    Math.round(delta * DEFAULT_CLIPPER_SCALE),
    CLIPPER_WASM_JOIN_TYPE.Miter,
    CLIPPER_WASM_END_TYPE.ClosedPolygon,
    2,
    0.25,
  )
}

function waterlinePointInPaths(paths: ClipperPath[], point: { x: number; y: number }, useWasm = true): boolean {
  if (!useWasm) return pointInClipperPaths(paths, point)
  return pointInPathsWasm(
    paths,
    Math.round(point.x * DEFAULT_CLIPPER_SCALE),
    Math.round(point.y * DEFAULT_CLIPPER_SCALE),
  )
}

function clipWaterlineRingsAgainstAdds(
  paths: ClipperPath[],
  z: number,
  intersectingAdds: readonly IntersectingAddSpan[],
  toolOffset: number,
  taperedBall?: { readonly profile: TaperedBallProfile; readonly radialLeave: number },
  useWasm = true,
): ClipperPath[] {
  if (intersectingAdds.length === 0) return paths
  const active = intersectingAdds.filter((add) => z >= add.bottomZ - 1e-9 && z <= add.topZ + 1e-9)
  if (active.length === 0) return paths
  let expanded: ClipperPath[]
  if (taperedBall) {
    const parts: ClipperPath[] = []
    for (const add of active) {
      const reach = taperedBallReach(taperedBall.profile, Math.max(0, add.topZ - z)) + taperedBall.radialLeave
      appendAll(parts, waterlineOffset(add.paths, reach, useWasm))
    }
    expanded = waterlineUnion(parts, useWasm)
  } else {
    expanded = waterlineOffset(waterlineUnion(active.flatMap((add) => add.paths), useWasm), toolOffset, useWasm)
  }
  if (expanded.length === 0) return paths
  return waterlineDifference(paths, expanded, useWasm)
}

function simplifySlicePolygonsWithCount(
  slicePolygons: Array<Array<[number, number]>>,
  decimationTolerance: number,
): { paths: ClipperPath[]; sliceVerts: number } {
  const paths = slicePolygons
    .filter((poly) => poly.length >= 3)
    .map((poly) => {
      const ring = poly.map(([x, y]) => ({ x, y }))
      const thinned = decimationTolerance > 0
        ? simplifyClosedRing(ring, decimationTolerance).points
        : ring
      return toClipperPath(normalizeWinding(thinned, false), DEFAULT_CLIPPER_SCALE)
    })
  let sliceVerts = 0
  for (const path of paths) sliceVerts += path.length
  return { paths, sliceVerts }
}

export function createWaterlineSliceKernelInstance(
  setup: WaterlineSliceWorkerSetup,
): ComputeKernelInstance<WaterlineSliceWorkerJob, WaterlineSliceWorkerResult> {
  const sliceIndex = getCachedModelSliceIndex({ positions: setup.positions, index: setup.index })
  const clampSliceZ = (z: number): number => (
    z >= setup.modelTopZ - setup.sliceSampleEpsilon
      ? Math.max(setup.effectiveBottom + setup.sliceSampleEpsilon, setup.modelTopZ - setup.sliceSampleEpsilon)
      : Math.min(
          setup.modelTopZ - setup.sliceSampleEpsilon,
          Math.max(setup.effectiveBottom + setup.sliceSampleEpsilon, z + setup.sliceSampleEpsilon),
        )
  )
  const useWasm = setup.useWasm ?? (Math.floor(setup.index.length / 3) >= WATERLINE_WASM_MIN_TRIANGLES)
  return {
    run(jobs) {
      if (jobs.length > 1) {
        const clampedZs: number[] = []
        for (let i = 0; i < jobs.length; i += 1) {
          const z = jobs[i].payload.z
          if (z <= setup.modelTopZ + setup.sliceSampleEpsilon) {
            clampedZs.push(clampSliceZ(z))
          }
        }
        if (clampedZs.length > 0) {
          sliceMeshAtLevelsBatch(sliceIndex, clampedZs)
        }
      }
      return jobs.map((job) => {
        const z = job.payload.z
        if (z > setup.modelTopZ + setup.sliceSampleEpsilon) {
          return {
            jobIndex: job.jobIndex,
            payload: { z, clampedZ: z, meshPaths: [], sliceVerts: 0 },
          }
        }
        const clampedZ = clampSliceZ(z)
        const polygons = sliceMeshAtZ(sliceIndex, clampedZ)
        if (polygons.length === 0) {
          return {
            jobIndex: job.jobIndex,
            payload: { z, clampedZ, meshPaths: [], sliceVerts: 0 },
          }
        }
        const { paths, sliceVerts } = simplifySlicePolygonsWithCount(polygons, setup.sliceDecimationTolerance)
        if (sliceVerts > setup.sliceLimit) {
          return {
            jobIndex: job.jobIndex,
            payload: { z, clampedZ, meshPaths: [], sliceVerts },
          }
        }
        const meshPaths = waterlineUnionEvenOdd(paths, useWasm)
        const meshPathChords = serializeCurveChords(meshPaths)
        return {
          jobIndex: job.jobIndex,
          payload: {
            z,
            clampedZ,
            meshPaths,
            ...(meshPathChords.length > 0 ? { meshPathChords } : {}),
            sliceVerts,
          },
        }
      })
    },
  }
}

export function createWaterlineOffsetKernelInstance(
  setup: WaterlineOffsetWorkerSetup,
): ComputeKernelInstance<WaterlineOffsetWorkerJob, WaterlineOffsetWorkerResult> {
  const useWasm = setup.useWasm ?? true
  return {
    run(jobs) {
      return jobs.map((job) => {
        const shadow = job.payload.shadow
        restoreCurveChords(shadow, job.payload.shadowChords)
        const contourPaths = shadow.length > 0 ? waterlineOffset(shadow, setup.toolOffset, useWasm) : []
        const contourChords = serializeCurveChords(contourPaths)
        return {
          jobIndex: job.jobIndex,
          payload: {
            contourPaths,
            ...(contourChords.length > 0 ? { contourChords } : {}),
          },
        }
      })
    },
  }
}

function collectWaterlineBandTaskContours(task: WaterlineBandTask): ClipperPath[] {
  if (task.kind === 'capTerminal') {
    return [task.path, ...task.terminalCapPaths, ...task.clippedTerminalPaths]
  }
  return [
    ...task.upperContourPaths,
    ...task.lowerContourPaths,
    task.lowerPath,
    ...task.matchedUpperPaths,
    ...task.bandPaths,
  ]
}

function evaluateWaterlineBandTask(
  task: WaterlineBandTask,
  setup: WaterlineBandWorkerSetup,
  serializeChords = false,
): WaterlineBandTaskOutput {
  const {
    stepoverDistance,
    maxRingsPerBand,
    intersectingAdds,
    toolOffset,
    projectTerminalCapsToTargetContact,
    useWasm = true,
    taperedBall,
  } = setup
  const rings: WaterlineEmittedBandRing[] = []
  const pushRing = (
    z: number,
    contourPaths: ClipperPath[],
    source: 'projectedBand' | 'projectedCap',
    projectZMax: number,
  ): void => {
    const ringChords = serializeChords ? serializeCurveChords(contourPaths) : undefined
    rings.push({
      z,
      contourPaths,
      ...(ringChords && ringChords.length > 0 ? { ringChords } : {}),
      source,
      projectZMax,
    })
  }
  if (task.kind === 'capTerminal') {
    let limitRingIndex = -1
    if (projectTerminalCapsToTargetContact) {
      pushRing(task.z, task.terminalCapPaths, 'projectedCap', task.z)
      let stoppedByCollapse = false
      for (let step = 1; step <= maxRingsPerBand; step += 1) {
        const distance = step * stepoverDistance
        if (inwardOffsetCollapsedByBounds(task.path, distance)) {
          stoppedByCollapse = true
          break
        }
        const inward = clipWaterlineRingsAgainstAdds(
          waterlineOffset([task.path], -distance, useWasm),
          task.z,
          intersectingAdds,
          toolOffset,
          taperedBall,
          useWasm,
        )
        if (inward.length === 0) {
          stoppedByCollapse = true
          break
        }
        pushRing(task.z, inward, 'projectedCap', task.z)
      }
      if (!stoppedByCollapse) limitRingIndex = rings.length - 1
    }
    if (task.clippedTerminalPaths.length > 0) {
      pushRing(task.z, task.clippedTerminalPaths, 'projectedCap', task.z)
    }
    return { kind: 'capTerminal', rings, hitPassLimit: limitRingIndex >= 0, limitRingIndex }
  }

  let stoppedByCollapse = false
  for (let step = 1; step <= maxRingsPerBand; step += 1) {
    const distance = step * stepoverDistance
    if (inwardOffsetCollapsedByBounds(task.lowerPath, distance)) {
      stoppedByCollapse = true
      break
    }
    const inward = waterlineOffset([task.lowerPath], -distance, useWasm)
    if (inward.length === 0) {
      stoppedByCollapse = true
      break
    }
    const z = task.lowerZ + (task.upperZ - task.lowerZ) * Math.max(0, Math.min(1, distance / task.gap))
    const clippedToBand = clipWaterlineRingsAgainstAdds(
      waterlineIntersect(inward, task.bandPaths, useWasm),
      z,
      intersectingAdds,
      toolOffset,
      taperedBall,
      useWasm,
    )
    if (clippedToBand.length === 0) {
      stoppedByCollapse = true
      break
    }
    pushRing(z, clippedToBand, task.source, Math.max(task.upperZ, task.lowerZ))
  }
  return { kind: 'band', rings, hitPassLimit: !stoppedByCollapse }
}

export function createWaterlineBandKernelInstance(
  setup: WaterlineBandWorkerSetup,
): ComputeKernelInstance<WaterlineBandWorkerJob, WaterlineBandWorkerResult> {
  for (let i = 0; i < setup.intersectingAdds.length; i += 1) {
    const add = setup.intersectingAdds[i]
    restoreCurveChords(add.paths, add.pathChords)
  }
  return {
    run(jobs) {
      return jobs.map((job) => ({
        jobIndex: job.jobIndex,
        payload: {
          items: job.payload.tasks.map((task) => {
            restoreCurveChords(collectWaterlineBandTaskContours(task), task.taskChords)
            return evaluateWaterlineBandTask(task, setup, true)
          }),
        },
      }))
    },
  }
}

function batchWaterlineBandJobs(tasks: readonly WaterlineBandTask[]): ComputeJob<WaterlineBandWorkerJob>[] {
  if (tasks.length === 0) return []
  const batchSize = Math.max(1, Math.ceil(tasks.length / 24))
  const jobs: ComputeJob<WaterlineBandWorkerJob>[] = []
  for (let start = 0; start < tasks.length; start += batchSize) {
    jobs.push({
      jobIndex: jobs.length,
      payload: { tasks: tasks.slice(start, start + batchSize) },
    })
  }
  return jobs
}

function chargeWaterlineSliceBudget(
  sliceVerts: number,
  budget: WaterlineSliceBudget,
  z: number,
): boolean {
  budget.spent += sliceVerts
  if (sliceVerts > budget.maxSlice) budget.maxSlice = sliceVerts
  if (!budget.exceeded && sliceVerts > budget.limit) {
    budget.exceeded = true
    budget.exceededAtZ = z
    return false
  }
  return !budget.exceeded
}

function slicePolygonsToClipperPaths(
  slicePolygons: Array<Array<[number, number]>>,
  decimationTolerance: number,
  budget: WaterlineSliceBudget,
  z: number,
  useWasm = true,
): ClipperPath[] {
  const { paths, sliceVerts } = simplifySlicePolygonsWithCount(slicePolygons, decimationTolerance)
  // Counted before the even-odd union rather than after it: the union is itself
  // a Clipper boolean over these vertices, so a slice that unions down to
  // nothing has still been paid for.
  if (!chargeWaterlineSliceBudget(sliceVerts, budget, z)) {
    return []
  }
  return waterlineUnionEvenOdd(paths, useWasm)
}

function clipperPathsToPointContoursForWaterline(paths: ClipperPath[]): Array<Array<{ x: number; y: number }>> {
  return paths
    .filter((path) => path.length >= 2)
    .map((path) => path.map((point) => ({
      x: point.X / DEFAULT_CLIPPER_SCALE,
      y: point.Y / DEFAULT_CLIPPER_SCALE,
    })))
}

export function maxContourGap(pathsA: ClipperPath[], pathsB: ClipperPath[], useWasm = true): number {
  if (pathsA.length === 0 && pathsB.length === 0) return 0

  let xorResult: ClipperPath[]
  if (useWasm) {
    xorResult = xorPathsWasm(pathsA, pathsB)
  } else {
    const clipper = new ClipperLib.Clipper()
    if (pathsA.length > 0) clipper.AddPaths(pathsA, ClipperLib.PolyType.ptSubject, true)
    if (pathsB.length > 0) clipper.AddPaths(pathsB, ClipperLib.PolyType.ptClip, true)
    const solution = new ClipperLib.Paths()
    clipper.Execute(
      ClipperLib.ClipType.ctXor,
      solution,
      ClipperLib.PolyFillType.pftNonZero,
      ClipperLib.PolyFillType.pftNonZero,
    )
    xorResult = solution as ClipperPath[]
  }

  if (xorResult.length === 0) return 0

  let maxWidth = 0
  for (const path of xorResult) {
    if (path.length < 3) continue
    const area = Math.abs(ClipperLib.Clipper.Area(path))
    const perimeter = ClipperLib.JS.PerimeterOfPath(path, true, 1)
    if (perimeter > 0) {
      const width = (2 * area) / perimeter / DEFAULT_CLIPPER_SCALE
      if (width > maxWidth) maxWidth = width
    }
  }

  return maxWidth
}

interface WaterlineLevel {
  z: number
  contourPaths: ClipperPath[]
  projectZAtPoint?: (point: { x: number; y: number }) => number
  projectZMax?: number
  source?: string
}

interface WaterlineLevelBuild {
  levels: WaterlineLevel[]
  sliceMaterialByZ: Map<number, ClipperPath[]>
}

interface WaterlineRefinementMetrics {
  insertedLevels: number
  maxObservedGap: number
  gapThreshold: number
  microStepover: number
  hitCap: boolean
  hitPassLimit: boolean
}

/**
 * State shared by the refinement's two passes (issue #698).
 *
 * The same walk runs twice: once with `dryRun` set, which prices every band and
 * cap the refinement would fill and emits nothing, and once for real at the
 * spacing that pricing chose. Pricing before emitting is the whole point — a
 * band's share must not depend on how far down the model it sits.
 *
 * Repeating the walk is safe because it is deterministic: `processTipStack`
 * branches only on sliced contours and `pathsAreRelatedForProjectedBand`, never
 * on what was emitted, `upperPathHasHigherParent` reads the caller's coarse
 * levels rather than the mutated copy, and every other piece of walk state is
 * local to one call.
 *
 * The caches make the repeat close to free, and keep the slice budget honest:
 * the projected slices are the only expensive thing the dry pass does, and
 * memoizing them means each Z is sliced exactly once across both passes, which
 * is what a single pass did.
 */
interface WaterlineRefinementPass {
  dryRun: boolean
  /** Total band/cap area the refinement would cover, in project units squared. */
  demandArea: number
  contourCache: Map<string, ClipperPath[]>
  materialCache: Map<string, ClipperPath[]>
}

/** Net area of a Clipper path set in project units, holes subtracted. */
function clipperPathsArea(paths: ClipperPath[]): number {
  let area = 0
  for (const path of paths) area += ClipperLib.Clipper.Area(path)
  return Math.abs(area) / (DEFAULT_CLIPPER_SCALE * DEFAULT_CLIPPER_SCALE)
}

/** Machinable footprint of the model, in project units squared. */
function heightMapFootprintArea(heightMap: HeightMap): number {
  let cells = 0
  for (let at = 0; at < heightMap.data.length; at += 1) {
    if (Number.isFinite(heightMap.data[at])) cells += 1
  }
  return cells * heightMap.cellSize * heightMap.cellSize
}

interface WaterlineSuppressedPath {
  z: number
  path: ClipperPath
}

function waterlineZKey(z: number): string {
  return z.toFixed(WATERLINE_ADAPTIVE_Z_KEY_DECIMALS)
}

function uniqueDescendingZLevels(zLevels: number[]): number[] {
  const unique = new Map<string, number>()
  for (const z of zLevels) {
    unique.set(waterlineZKey(z), z)
  }
  return [...unique.values()].sort((a, b) => b - a)
}

/**
 * Curvature- and slope-aware adaptive Waterline Z-march (Contract 01 §2):
 *   `dz = clamp(s_3D(h_target, r_tip, kappa_v) * sin(theta_band), dz_min, dz_max)`
 * marching between preserved anchor Z levels (`topZ`, `modelTopZ`, every
 * horizontal plateau/floor in `criticalFloorZs`, and `bottomZ`).
 */
export function buildAdaptiveWaterlineZLevels(
  stepLevels: readonly number[],
  criticalFloorZs: ReadonlySet<number>,
  effectiveBottom: number,
  modelTopZ: number,
  heightMap: HeightMap,
  tipRadius: number,
  hTarget: number,
  sFlat: number,
  steepSlopeDegrees: number,
  waterlineLengthEpsilon: number,
): number[] {
  if (stepLevels.length <= 1) return [...stepLevels]
  let topZ = Number.NEGATIVE_INFINITY
  let bottomZ = Number.POSITIVE_INFINITY
  for (const z of stepLevels) {
    if (z > topZ) topZ = z
    if (z < bottomZ) bottomZ = z
  }
  if (!Number.isFinite(topZ) || !Number.isFinite(bottomZ) || topZ <= bottomZ + waterlineLengthEpsilon) {
    return [...stepLevels]
  }

  const sMin = Math.max(2 * heightMap.cellSize, 0.06 * tipRadius)
  const sMax = Math.min(0.90 * tipRadius, 3.0 * sFlat)
  const steepAngleRad = Math.max(15 * Math.PI / 180, Math.min(89 * Math.PI / 180, steepSlopeDegrees * Math.PI / 180))
  const sinSteep = Math.sin(steepAngleRad)
  const tanSteep = Math.tan(steepAngleRad)
  const dzMin = Math.max(waterlineLengthEpsilon, sMin * sinSteep)
  const dzMax = Math.max(dzMin, sMax)
  const fallbackDz = Math.min(dzMax, Math.max(dzMin, sFlat * sinSteep))

  const curvatureField = buildSurfaceCurvatureField(heightMap, tipRadius)
  const { width, height, data } = heightMap
  const { gradX, gradY } = curvatureField
  const cellCount = width * height
  const steepZMin = new Float32Array(cellCount)
  const steepZMax = new Float32Array(cellCount)
  const steepDz = new Float32Array(cellCount)
  const boundsSpec = { sFlat, sMin, sMax }
  let steepCount = 0

  for (let row = 0; row < height; row += 1) {
    const rowOff = row * width
    for (let col = 0; col < width; col += 1) {
      const i = rowOff + col
      const zc = data[i]
      if (!Number.isFinite(zc) || Math.abs(zc) >= 1e30) continue
      const gx = gradX[i]
      const gy = gradY[i]
      const g = Math.hypot(gx, gy)
      if (g < tanSteep) continue
      const sinTheta = g / Math.sqrt(1 + g * g)
      const { kappaPerp } = directionalCurvatureAndCosSlope(curvatureField, i, gx, gy)
      const s3D = adaptiveScallopSpacing(hTarget, tipRadius, 1.0, kappaPerp, boundsSpec)
      const dzCell = Math.min(dzMax, Math.max(dzMin, s3D * sinTheta))

      let zLo = zc
      let zHi = zc
      if (col > 0) {
        const zn = data[i - 1]
        if (Number.isFinite(zn) && Math.abs(zn) < 1e30) {
          const mid = 0.5 * (zc + zn)
          if (mid < zLo) zLo = mid
          if (mid > zHi) zHi = mid
        }
      }
      if (col + 1 < width) {
        const zn = data[i + 1]
        if (Number.isFinite(zn) && Math.abs(zn) < 1e30) {
          const mid = 0.5 * (zc + zn)
          if (mid < zLo) zLo = mid
          if (mid > zHi) zHi = mid
        }
      }
      if (row > 0) {
        const zn = data[i - width]
        if (Number.isFinite(zn) && Math.abs(zn) < 1e30) {
          const mid = 0.5 * (zc + zn)
          if (mid < zLo) zLo = mid
          if (mid > zHi) zHi = mid
        }
      }
      if (row + 1 < height) {
        const zn = data[i + width]
        if (Number.isFinite(zn) && Math.abs(zn) < 1e30) {
          const mid = 0.5 * (zc + zn)
          if (mid < zLo) zLo = mid
          if (mid > zHi) zHi = mid
        }
      }

      steepZMin[steepCount] = zLo
      steepZMax[steepCount] = zHi
      steepDz[steepCount] = dzCell
      steepCount += 1
    }
  }

  const bandDzs = new Float32Array(Math.max(1, steepCount))
  const bandDzAt = (zTop: number, windowDz: number): number => {
    if (steepCount === 0) return fallbackDz
    const zBot = zTop - Math.max(waterlineLengthEpsilon, windowDz)
    let count = 0
    for (let k = 0; k < steepCount; k += 1) {
      if (steepZMax[k] >= zBot && steepZMin[k] <= zTop) {
        bandDzs[count] = steepDz[k]
        count += 1
      }
    }
    if (count === 0) return fallbackDz
    const slice = bandDzs.subarray(0, count)
    slice.sort()
    const index = count < 20 ? 0 : Math.floor(0.05 * (count - 1))
    return slice[index]
  }

  const rawAnchors: number[] = [topZ, bottomZ]
  if (modelTopZ >= bottomZ - 1e-9 && modelTopZ <= topZ + 1e-9) {
    rawAnchors.push(modelTopZ)
  }
  for (const floorZ of criticalFloorZs) {
    if (floorZ >= Math.max(effectiveBottom, bottomZ) - 1e-9 && floorZ <= topZ + 1e-9) {
      rawAnchors.push(floorZ)
    }
  }
  const anchors = uniqueDescendingZLevels(rawAnchors)
  const marched: number[] = [anchors[0]]

  for (let a = 0; a + 1 < anchors.length; a += 1) {
    const anchorHigh = anchors[a]
    const anchorLow = anchors[a + 1]
    let z = anchorHigh
    while (z > anchorLow + waterlineLengthEpsilon && marched.length < WATERLINE_PROJECTED_MAX_TOTAL_RINGS) {
      const span = z - anchorLow
      const probe = Math.min(span, Math.max(fallbackDz, sMax))
      const dz1 = bandDzAt(z, probe)
      const dz2 = bandDzAt(z - 0.5 * dz1, Math.min(0.5 * dz1, span))
      const dz = Math.min(dzMax, Math.max(dzMin, Math.min(dz1, dz2)))
      if (span <= dz * (1 + 1e-6)) {
        break
      }
      if (span < 1.5 * dz) {
        marched.push(z - 0.5 * span)
        break
      }
      z -= dz
      marched.push(z)
    }
    marched.push(anchorLow)
  }

  return uniqueDescendingZLevels(marched)
}

interface TaperedBallEnvelopeConfig {
  profile: TaperedBallProfile
  radialLeave: number
  topZ: number
  bottomZ: number
  stepoverDistance: number
  lengthEpsilon: number
  onShankClearance: () => void
}

interface TaperedBallEnvelopeEvaluator {
  getSlice(z: number): ClipperPath[]
  envelopeAt(z: number): ClipperPath[]
}

function buildEnvelopeSliceZs(
  sortedCoarseZs: number[],
  bottomZ: number,
  topZ: number,
  dzEnv: number,
): number[] {
  const unique = new Map<string, number>()
  for (const z of sortedCoarseZs) unique.set(waterlineZKey(z), z)
  if (dzEnv > 0 && topZ > bottomZ) {
    const minZ = sortedCoarseZs.length > 0 ? Math.min(bottomZ, sortedCoarseZs[sortedCoarseZs.length - 1]) : bottomZ
    const maxZ = sortedCoarseZs.length > 0 ? Math.max(topZ, sortedCoarseZs[0]) : topZ
    const steps = Math.min(48, Math.ceil((maxZ - minZ) / dzEnv))
    for (let i = 1; i < steps; i += 1) {
      const z = maxZ - ((maxZ - minZ) * i) / steps
      const key = waterlineZKey(z)
      if (!unique.has(key)) unique.set(key, z)
    }
  }
  return [...unique.values()].sort((a, b) => b - a)
}

function simplifyEnvelopePaths(paths: ClipperPath[], tolerance: number): ClipperPath[] {
  if (paths.length === 0 || tolerance <= 0) return paths
  const out: ClipperPath[] = []
  for (const path of paths) {
    if (path.length < 3) continue
    const area = ClipperLib.Clipper.Area(path)
    const pts = path.map((pt) => ({
      x: pt.X / DEFAULT_CLIPPER_SCALE,
      y: pt.Y / DEFAULT_CLIPPER_SCALE,
    }))
    const simp = simplifyClosedRing(pts, tolerance).points
    if (simp.length < 3) {
      out.push(path)
      continue
    }
    const cp = simp.map((pt) => ({
      X: Math.round(pt.x * DEFAULT_CLIPPER_SCALE),
      Y: Math.round(pt.y * DEFAULT_CLIPPER_SCALE),
    }))
    if (Math.sign(ClipperLib.Clipper.Area(cp)) !== Math.sign(area)) cp.reverse()
    out.push(cp)
  }
  return out
}

function offsetClipperPathsRound(
  paths: ClipperPath[],
  delta: number,
  arcTolerance: number,
  useWasm = true,
): ClipperPath[] {
  if (paths.length === 0) return []
  const scaledDelta = Math.round(delta * DEFAULT_CLIPPER_SCALE)
  if (scaledDelta === 0) return paths
  if (!useWasm || serializeCurveChords(paths).length > 0) {
    const offset = new ClipperLib.ClipperOffset()
    offset.ArcTolerance = arcTolerance
    offset.AddPaths(paths, ClipperLib.JoinType.jtRound, ClipperLib.EndType.etClosedPolygon)
    const solution = new ClipperLib.Paths()
    offset.Execute(solution, scaledDelta)
    return solution as ClipperPath[]
  }
  return offsetPolygons(
    paths,
    scaledDelta,
    CLIPPER_WASM_JOIN_TYPE.Round,
    CLIPPER_WASM_END_TYPE.ClosedPolygon,
    2,
    arcTolerance,
  )
}

function rawUnionClipperPaths(paths: ClipperPath[], useWasm = true): ClipperPath[] {
  if (!useWasm) {
    if (paths.length === 0) return []
    const clipper = new ClipperLib.Clipper()
    clipper.AddPaths(paths, ClipperLib.PolyType.ptSubject, true)
    const solution = new ClipperLib.Paths()
    clipper.Execute(
      ClipperLib.ClipType.ctUnion,
      solution,
      ClipperLib.PolyFillType.pftNonZero,
      ClipperLib.PolyFillType.pftNonZero,
    )
    return solution as ClipperPath[]
  }
  return waterlineUnion(paths, useWasm)
}

function createTaperedBallEnvelopeEvaluator(
  sliceAtZ: (z: number) => ClipperPath[],
  sortedCoarseZs: number[],
  budget: WaterlineSliceBudget,
  config: TaperedBallEnvelopeConfig,
  useWasm = true,
): TaperedBallEnvelopeEvaluator {
  const { profile, radialLeave, topZ, bottomZ, stepoverDistance, lengthEpsilon, onShankClearance } = config
  const cachedSlices = new Map<string, ClipperPath[]>()
  const getSlice = (z: number): ClipperPath[] => {
    const key = waterlineZKey(z)
    const cached = cachedSlices.get(key)
    if (cached !== undefined) return cached
    if (budget.exceeded) return []
    const slice = sliceAtZ(z)
    cachedSlices.set(key, slice)
    return slice
  }

  for (const z of sortedCoarseZs) {
    if (budget.exceeded) break
    getSlice(z)
  }

  const dzEnv = Math.max((topZ - bottomZ) / 48, Math.min(profile.tipRadius * 0.5, stepoverDistance))
  const envelopeZs = !budget.exceeded && budget.maxSlice < 2000
    ? buildEnvelopeSliceZs(sortedCoarseZs, bottomZ, topZ, dzEnv)
    : sortedCoarseZs

  if (!budget.exceeded && envelopeZs.length > sortedCoarseZs.length) {
    for (const z of envelopeZs) {
      if (budget.exceeded) break
      getSlice(z)
    }
  }

  const useSlabEnvelope = !budget.exceeded && (envelopeZs.length > 24 || budget.maxSlice >= 2000)
  const slabSimpTol = Math.min(profile.tipRadius * 0.1, 3.5 * lengthEpsilon)
  const roundArcTol = Math.max(0.75, 0.75 * slabSimpTol * DEFAULT_CLIPPER_SCALE)
  const slabDeltaStep = Math.max(2, Math.round(2 * lengthEpsilon * DEFAULT_CLIPPER_SCALE))
  const quantizeSlabDelta = (delta: number): { intDelta: number; delta: number } => {
    const raw = Math.ceil(delta * DEFAULT_CLIPPER_SCALE)
    const snapped = Math.ceil(raw / slabDeltaStep) * slabDeltaStep
    return { intDelta: snapped, delta: snapped / DEFAULT_CLIPPER_SCALE }
  }

  const cachedSimpSlices = new Map<string, ClipperPath[]>()
  const getSimplifiedSlice = (z: number): ClipperPath[] => {
    const key = waterlineZKey(z)
    const cached = cachedSimpSlices.get(key)
    if (cached !== undefined) return cached
    const raw = getSlice(z)
    const simp = raw.length > 0 ? simplifyEnvelopePaths(raw, slabSimpTol) : []
    cachedSimpSlices.set(key, simp)
    return simp
  }

  const hasEnvelopeSliceNear = (targetZ: number, tol: number): boolean => {
    // envelopeZs is sorted descending; binary search for nearest entry.
    let lo = 0
    let hi = envelopeZs.length - 1
    while (lo <= hi) {
      const mid = (lo + hi) >> 1
      const v = envelopeZs[mid]
      if (Math.abs(v - targetZ) <= tol) return true
      if (v > targetZ) lo = mid + 1
      else hi = mid - 1
    }
    return false
  }

  const sliceOffsetCache = new Map<string, ClipperPath[]>()
  const cachedSliceOffset = (
    z: number,
    paths: ClipperPath[],
    delta: number,
    roundArcTolOpt: number | null,
  ): ClipperPath[] => {
    if (paths.length === 0) return []
    const intDelta = Math.round(delta * DEFAULT_CLIPPER_SCALE)
    if (intDelta === 0) return paths
    const key = `${waterlineZKey(z)}:${intDelta}`
    const cached = sliceOffsetCache.get(key)
    if (cached !== undefined) return cached
    const res = roundArcTolOpt !== null
      ? offsetClipperPathsRound(paths, delta, roundArcTolOpt, useWasm)
      : offsetClipperPaths(paths, delta)
    sliceOffsetCache.set(key, res)
    return res
  }

  interface EnvelopeSlab {
    topZ: number
    botZ: number
    zs: number[]
    union: ClipperPath[]
  }
  const slabs: EnvelopeSlab[] = []
  if (useSlabEnvelope && envelopeZs.length > 0) {
    const slabCount = Math.min(16, envelopeZs.length)
    const slabSize = Math.ceil(envelopeZs.length / slabCount)
    for (let i = 0; i < envelopeZs.length; i += slabSize) {
      const zs = envelopeZs.slice(i, i + slabSize)
      const raw: ClipperPath[] = []
      for (const zU of zs) appendAll(raw, getSlice(zU))
      const union = raw.length > 0
        ? simplifyEnvelopePaths(rawUnionClipperPaths(raw, useWasm), slabSimpTol)
        : []
      slabs.push({ topZ: zs[0], botZ: zs[zs.length - 1], zs, union })
    }
  }
  const slabOffsetCache = new Map<string, ClipperPath[]>()
  const upperEnvelopeCache = new Map<string, ClipperPath[]>()

  const envelopeAt = (z: number): ClipperPath[] => {
    if (budget.exceeded) return []
    const fluteParts: ClipperPath[] = []
    const selfSlice = getSlice(z)
    if (selfSlice.length > 0) {
      if (radialLeave > 0) {
        const selfInput = useSlabEnvelope ? getSimplifiedSlice(z) : selfSlice
        const selfDelta = useSlabEnvelope ? radialLeave + slabSimpTol : radialLeave
        appendAll(fluteParts, cachedSliceOffset(z, selfInput, selfDelta, useSlabEnvelope ? roundArcTol : null))
      } else {
        appendAll(fluteParts, selfSlice)
      }
    }

    const tipFracs = budget.maxSlice < 2000 ? [0.05, 0.2, 0.5, 1.0] : [0.25, 1.0]
    for (const frac of tipFracs) {
      const zSub = z + frac * profile.tanHeight
      if (zSub > topZ + 1e-6) continue
      if (useSlabEnvelope && hasEnvelopeSliceNear(zSub, 0.25 * profile.tanHeight)) continue
      const sliceSub = useSlabEnvelope ? getSimplifiedSlice(zSub) : getSlice(zSub)
      if (sliceSub.length === 0) continue
      const offset = taperedBallReach(profile, zSub - z) + radialLeave + (useSlabEnvelope ? slabSimpTol : 0)
      appendAll(fluteParts, cachedSliceOffset(zSub, sliceSub, offset, useSlabEnvelope ? roundArcTol : null))
    }

    const aboveFluteRaw: ClipperPath[] = []
    if (useSlabEnvelope) {
      const upperKeyParts: string[] = []
      const upperSlabIndices: Array<{ idx: number; intDelta: number; delta: number }> = []
      const aboveFluteSlabs: ClipperPath[] = []

      for (let idx = 0; idx < slabs.length; idx += 1) {
        const slab = slabs[idx]
        if (slab.topZ <= z + 1e-9 || slab.union.length === 0) continue
        const minH = slab.botZ - z
        const maxH = slab.topZ - z
        if (minH > profile.cuttingLength + 1e-9) {
          appendAll(aboveFluteSlabs, slab.union)
          continue
        }
        if (slab.botZ > z + 1e-9 && maxH <= profile.cuttingLength + 1e-9) {
          const rawDelta = taperedBallReach(profile, maxH) + radialLeave + slabSimpTol
          const { intDelta, delta } = quantizeSlabDelta(rawDelta)
          upperKeyParts.push(`${idx}:${intDelta}`)
          upperSlabIndices.push({ idx, intDelta, delta })
          continue
        }
        for (const zU of slab.zs) {
          if (zU <= z + 1e-9) continue
          const h = zU - z
          const s = getSimplifiedSlice(zU)
          if (s.length === 0) continue
          if (h <= profile.cuttingLength + 1e-9) {
            appendAll(fluteParts, cachedSliceOffset(zU, s, taperedBallReach(profile, h) + radialLeave + slabSimpTol, roundArcTol))
          } else {
            appendAll(aboveFluteRaw, s)
          }
        }
      }

      if (upperSlabIndices.length > 0) {
        const upperKey = upperKeyParts.join('|')
        let cachedUpper = upperEnvelopeCache.get(upperKey)
        if (cachedUpper === undefined) {
          const upperParts: ClipperPath[] = []
          for (const item of upperSlabIndices) {
            const slabKey = `${item.idx}:${item.intDelta}`
            let offsetSlab = slabOffsetCache.get(slabKey)
            if (offsetSlab === undefined) {
              offsetSlab = offsetClipperPathsRound(slabs[item.idx].union, item.delta, roundArcTol, useWasm)
              slabOffsetCache.set(slabKey, offsetSlab)
            }
            appendAll(upperParts, offsetSlab)
          }
          cachedUpper = upperParts.length > 0 ? rawUnionClipperPaths(upperParts, useWasm) : []
          upperEnvelopeCache.set(upperKey, cachedUpper)
        }
        appendAll(fluteParts, cachedUpper)
      }

      if (aboveFluteRaw.length > 0 || aboveFluteSlabs.length > 0) {
        const fluteEnvelope = rawUnionClipperPaths(fluteParts, useWasm)
        const shankSource = rawUnionClipperPaths([...aboveFluteRaw, ...aboveFluteSlabs], useWasm)
        const shankEnvelope = offsetClipperPathsRound(
          shankSource,
          profile.outerRadius + radialLeave + slabSimpTol,
          roundArcTol,
          useWasm,
        )
        if (waterlineDifference(shankEnvelope, fluteEnvelope, useWasm).length > 0) {
          onShankClearance()
        }
        return rawUnionClipperPaths([...fluteEnvelope, ...shankEnvelope], useWasm)
      }
      return rawUnionClipperPaths(fluteParts, useWasm)
    }

    for (const zU of envelopeZs) {
      if (zU <= z + 1e-9) continue
      const h = zU - z
      const s = getSlice(zU)
      if (s.length === 0) continue
      if (h <= profile.cuttingLength + 1e-9) {
        appendAll(fluteParts, cachedSliceOffset(zU, s, taperedBallReach(profile, h) + radialLeave, null))
      } else {
        appendAll(aboveFluteRaw, s)
      }
    }

    if (aboveFluteRaw.length > 0) {
      const fluteEnvelope = waterlineUnion(fluteParts, useWasm)
      const shankEnvelope = waterlineOffset(waterlineUnion(aboveFluteRaw, useWasm), profile.outerRadius + radialLeave, useWasm)
      if (waterlineDifference(shankEnvelope, fluteEnvelope, useWasm).length > 0) {
        onShankClearance()
      }
      return waterlineUnion([...fluteEnvelope, ...shankEnvelope], useWasm)
    }
    return waterlineUnion(fluteParts, useWasm)
  }

  return { getSlice, envelopeAt }
}

function buildWaterlineLevels(
  zLevels: number[],
  sliceAtZ: (z: number) => ClipperPath[],
  toolOffset: number,
  budget: WaterlineSliceBudget,
  taperedBallConfig?: TaperedBallEnvelopeConfig,
  useWasm = true,
): WaterlineLevelBuild & { envelopeEvaluator?: TaperedBallEnvelopeEvaluator } {
  const levels: WaterlineLevel[] = []
  const sliceMaterialByZ = new Map<number, ClipperPath[]>()
  const sortedZs = uniqueDescendingZLevels(zLevels)

  if (taperedBallConfig) {
    const evaluator = createTaperedBallEnvelopeEvaluator(sliceAtZ, sortedZs, budget, taperedBallConfig, useWasm)
    for (const z of sortedZs) {
      if (budget.exceeded) break
      sliceMaterialByZ.set(z, evaluator.getSlice(z))
      levels.push({ z, contourPaths: evaluator.envelopeAt(z) })
    }
    return { levels, sliceMaterialByZ, envelopeEvaluator: evaluator }
  }

  let shadow: ClipperPath[] = []

  for (const z of sortedZs) {
    // The shadow only grows, so every level past the budget costs more than the
    // one that blew it. The caller refuses the operation outright; stopping here
    // is what keeps the refusal cheap rather than arriving after the freeze.
    if (budget.exceeded) break
    const slice = sliceAtZ(z)
    if (slice.length > 0) {
      shadow = shadow.length === 0
        ? slice
        : waterlineUnion([...shadow, ...slice], useWasm)
    }
    sliceMaterialByZ.set(z, slice)
    const contourPaths = shadow.length > 0 ? waterlineOffset(shadow, toolOffset, useWasm) : []
    levels.push({ z, contourPaths })
  }

  return { levels, sliceMaterialByZ }
}

function pointToSegmentDistance(
  point: { x: number; y: number },
  a: { x: number; y: number },
  b: { x: number; y: number },
): number {
  const vx = b.x - a.x
  const vy = b.y - a.y
  const wx = point.x - a.x
  const wy = point.y - a.y
  const lenSq = vx * vx + vy * vy
  if (lenSq <= 1e-18) return Math.hypot(point.x - a.x, point.y - a.y)
  const t = Math.max(0, Math.min(1, (wx * vx + wy * vy) / lenSq))
  return Math.hypot(point.x - (a.x + vx * t), point.y - (a.y + vy * t))
}

function distanceToClipperPathBoundary(path: ClipperPath, point: { x: number; y: number }): number {
  if (path.length === 0) return Number.POSITIVE_INFINITY
  let minDistance = Number.POSITIVE_INFINITY
  for (let i = 0; i < path.length; i += 1) {
    const current = path[i]
    const next = path[(i + 1) % path.length]
    const distance = pointToSegmentDistance(
      point,
      { x: current.X / DEFAULT_CLIPPER_SCALE, y: current.Y / DEFAULT_CLIPPER_SCALE },
      { x: next.X / DEFAULT_CLIPPER_SCALE, y: next.Y / DEFAULT_CLIPPER_SCALE },
    )
    if (distance < minDistance) minDistance = distance
  }
  return minDistance
}

function distanceToClipperPathsBoundary(paths: ClipperPath[], point: { x: number; y: number }): number {
  let minDistance = Number.POSITIVE_INFINITY
  for (const path of paths) {
    const distance = distanceToClipperPathBoundary(path, point)
    if (distance < minDistance) minDistance = distance
  }
  return minDistance
}

function projectedBandZAtPoint(
  point: { x: number; y: number },
  upper: WaterlineLevel,
  lower: WaterlineLevel,
): number {
  const distanceFromLower = distanceToClipperPathsBoundary(lower.contourPaths, point)
  const distanceFromUpper = distanceToClipperPathsBoundary(upper.contourPaths, point)
  if (!Number.isFinite(distanceFromLower) || !Number.isFinite(distanceFromUpper)) {
    return (upper.z + lower.z) / 2
  }
  const denominator = distanceFromLower + distanceFromUpper
  if (denominator <= 1e-9) return lower.z
  const t = Math.max(0, Math.min(1, distanceFromLower / denominator))
  return lower.z + (upper.z - lower.z) * t
}

function clipperPathCentroid(path: ClipperPath): { x: number; y: number } {
  let x = 0
  let y = 0
  for (const point of path) {
    x += point.X / DEFAULT_CLIPPER_SCALE
    y += point.Y / DEFAULT_CLIPPER_SCALE
  }
  const count = Math.max(1, path.length)
  return { x: x / count, y: y / count }
}

function clipperPathBounds(path: ClipperPath): { minX: number; maxX: number; minY: number; maxY: number } {
  let minX = Number.POSITIVE_INFINITY
  let maxX = Number.NEGATIVE_INFINITY
  let minY = Number.POSITIVE_INFINITY
  let maxY = Number.NEGATIVE_INFINITY
  for (const point of path) {
    if (point.X < minX) minX = point.X
    if (point.X > maxX) maxX = point.X
    if (point.Y < minY) minY = point.Y
    if (point.Y > maxY) maxY = point.Y
  }
  return { minX, maxX, minY, maxY }
}

function inwardOffsetCollapsedByBounds(path: ClipperPath, distance: number): boolean {
  if (distance <= 0 || path.length < 3) return true
  const b = clipperPathBounds(path)
  const minSpan = Math.min(b.maxX - b.minX, b.maxY - b.minY) / DEFAULT_CLIPPER_SCALE
  return minSpan <= 2 * distance + 1e-9
}

function bboxOverlapRatio(
  a: { minX: number; maxX: number; minY: number; maxY: number },
  b: { minX: number; maxX: number; minY: number; maxY: number },
): number {
  const ix1 = Math.max(a.minX, b.minX)
  const ix2 = Math.min(a.maxX, b.maxX)
  const iy1 = Math.max(a.minY, b.minY)
  const iy2 = Math.min(a.maxY, b.maxY)
  if (ix2 <= ix1 || iy2 <= iy1) return 0
  const inter = (ix2 - ix1) * (iy2 - iy1)
  const smaller = Math.min(
    (a.maxX - a.minX) * (a.maxY - a.minY),
    (b.maxX - b.minX) * (b.maxY - b.minY),
  )
  return smaller > 0 ? inter / smaller : 0
}

function pathsAreRelatedForProjectedBand(upperPath: ClipperPath, lowerPath: ClipperPath, useWasm = true): boolean {
  const upperArea = ClipperLib.Clipper.Area(upperPath)
  const lowerArea = ClipperLib.Clipper.Area(lowerPath)
  if (Math.sign(upperArea) !== Math.sign(lowerArea)) return false

  const upperCentroid = clipperPathCentroid(upperPath)
  const lowerCentroid = clipperPathCentroid(lowerPath)
  if (waterlinePointInPaths([lowerPath], upperCentroid, useWasm)) return true
  if (waterlinePointInPaths([upperPath], lowerCentroid, useWasm)) return true
  return bboxOverlapRatio(
    clipperPathBounds(upperPath),
    clipperPathBounds(lowerPath),
  ) >= WATERLINE_PROJECTED_MIN_BBOX_OVERLAP
}

function matchUpperPathsToLowerPaths(upperPaths: ClipperPath[], lowerPaths: ClipperPath[], useWasm = true): Map<number, ClipperPath[]> {
  const matches = new Map<number, ClipperPath[]>()

  for (const upperPath of upperPaths) {
    let bestLowerIndex = -1
    let bestGap = Number.POSITIVE_INFINITY
    for (let lowerIndex = 0; lowerIndex < lowerPaths.length; lowerIndex += 1) {
      const lowerPath = lowerPaths[lowerIndex]
      if (!pathsAreRelatedForProjectedBand(upperPath, lowerPath, useWasm)) continue
      const gap = maxContourGap([upperPath], [lowerPath], useWasm)
      if (gap < bestGap) {
        bestGap = gap
        bestLowerIndex = lowerIndex
      }
    }
    if (bestLowerIndex < 0) continue
    const bucket = matches.get(bestLowerIndex) ?? []
    bucket.push(upperPath)
    matches.set(bestLowerIndex, bucket)
  }

  return matches
}

function upperPathHasHigherParent(path: ClipperPath, higherLevel: WaterlineLevel | undefined, useWasm = true): boolean {
  if (!higherLevel) return false
  const pathArea = Math.abs(ClipperLib.Clipper.Area(path))
  for (const higherPath of higherLevel.contourPaths) {
    const higherArea = Math.abs(ClipperLib.Clipper.Area(higherPath))
    const smallerArea = Math.max(1, Math.min(pathArea, higherArea))
    const areaRatio = Math.max(pathArea, higherArea) / smallerArea
    if (areaRatio > WATERLINE_PROJECTED_PARENT_MAX_AREA_RATIO) continue
    if (pathsAreRelatedForProjectedBand(higherPath, path, useWasm)) return true
  }
  return false
}

function planProjectedWaterlineLevels(
  coarseBuild: WaterlineLevelBuild,
  _stepoverDistance: number,
  gapThreshold: number,
  waterlineLengthEpsilon: number,
  intersectingAdds: IntersectingAddFeature[],
  toolOffset: number,
  tipStepdownDistance: number,
  sliceProjectedAtZ: (z: number) => ClipperPath[],
  isCriticalFloorZ: (z: number) => boolean,
  projectTerminalCapsToTargetContact: boolean,
  budget: WaterlineSliceBudget,
  pass: WaterlineRefinementPass,
  taperedBall?: { profile: TaperedBallProfile; radialLeave: number; envelopeEvaluator?: TaperedBallEnvelopeEvaluator },
  useWasm = true,
): {
  coarseCopy: WaterlineLevel[]
  tasks: WaterlineBandTask[]
  maxObservedGap: number
  suppressedCoarsePaths: WaterlineSuppressedPath[]
} {
  const intersectingAddSpans: IntersectingAddSpan[] = intersectingAdds.map(({ paths, bottomZ, topZ }) => ({
    paths,
    bottomZ,
    topZ,
  }))
  const clipRingsAgainstAdds = (paths: ClipperPath[], z: number): ClipperPath[] =>
    clipWaterlineRingsAgainstAdds(paths, z, intersectingAddSpans, toolOffset, taperedBall, useWasm)
  const coarseCopy: WaterlineLevel[] = coarseBuild.levels.map((level) => ({
    ...level,
    contourPaths: [...level.contourPaths],
  }))
  const tasks: WaterlineBandTask[] = []
  let maxObservedGap = 0
  const suppressCoarsePath = (levelIndex: number, pathToSuppress: ClipperPath): void => {
    const level = coarseCopy[levelIndex]
    if (!level) return
    level.contourPaths = level.contourPaths.filter((path) => path !== pathToSuppress)
  }
  const forcedLocalTopPaths = new Set<ClipperPath>()
  const suppressedCoarsePaths: WaterlineSuppressedPath[] = []
  const processedTipPaths = new Set<ClipperPath>()

  const zCacheKey = (z: number): string => z.toFixed(WATERLINE_ADAPTIVE_Z_KEY_DECIMALS)
  const projectedContourPathsAtZ = (z: number): ClipperPath[] => {
    const key = zCacheKey(z)
    const cached = pass.contourCache.get(key)
    if (cached) return cached
    if (taperedBall?.envelopeEvaluator) {
      const envelope = taperedBall.envelopeEvaluator.envelopeAt(z)
      const contours = envelope.length === 0 ? [] : clipRingsAgainstAdds(envelope, z)
      pass.contourCache.set(key, contours)
      return contours
    }
    const slice = sliceProjectedAtZ(z)
    const contours = slice.length === 0
      ? []
      : clipRingsAgainstAdds(waterlineOffset(slice, toolOffset, useWasm), z)
    pass.contourCache.set(key, contours)
    return contours
  }
  const projectedMaterialAtZ = (z: number): ClipperPath[] => {
    const key = zCacheKey(z)
    const cached = pass.materialCache.get(key)
    if (cached) return cached
    const material = sliceProjectedAtZ(z)
    pass.materialCache.set(key, material)
    return material
  }

  const planProjectedCapTerminal = (path: ClipperPath, z: number): boolean => {
    if (budget.exceeded) return false
    const center = clipperPathCentroid(path)
    const terminalCapPaths = clipRingsAgainstAdds([path], z)
    if (!waterlinePointInPaths(terminalCapPaths, center, useWasm)) return true
    const terminalMaterial = projectedMaterialAtZ(z - waterlineLengthEpsilon)
    if (!waterlinePointInPaths(terminalMaterial, center, useWasm)) return true

    if (pass.dryRun) {
      if (projectTerminalCapsToTargetContact) pass.demandArea += clipperPathsArea(terminalCapPaths)
      return true
    }

    const centerX = Math.round(center.x * DEFAULT_CLIPPER_SCALE)
    const centerY = Math.round(center.y * DEFAULT_CLIPPER_SCALE)
    const terminalRadius = Math.max(
      2,
      Math.round(waterlineLengthEpsilon * DEFAULT_CLIPPER_SCALE),
    )
    const terminalPath: ClipperPath = [
      { X: centerX, Y: centerY - terminalRadius },
      { X: centerX + terminalRadius, Y: centerY + terminalRadius },
      { X: centerX - terminalRadius, Y: centerY + terminalRadius },
    ]
    const clippedTerminalPaths = clipRingsAgainstAdds(
      waterlineIntersect([terminalPath], [path], useWasm),
      z,
    ).filter((candidate) => candidate.length >= 3)

    tasks.push({
      kind: 'capTerminal',
      z,
      path,
      terminalCapPaths,
      clippedTerminalPaths,
    })
    return true
  }

  const planProjectedBandFill = (
    upper: WaterlineLevel,
    lower: WaterlineLevel,
    lowerPath: ClipperPath,
    matchedUpperPaths: ClipperPath[],
    source: 'projectedBand' | 'projectedCap',
    minimumGap: number,
  ): boolean => {
    if (budget.exceeded) return false
    const gap = maxContourGap(matchedUpperPaths, [lowerPath], useWasm)
    if (gap > maxObservedGap) maxObservedGap = gap
    if (gap <= minimumGap) return true

    const bandPaths = waterlineDifference([lowerPath], matchedUpperPaths, useWasm)
    if (bandPaths.length === 0) return true

    if (pass.dryRun) {
      pass.demandArea += clipperPathsArea(bandPaths)
      return true
    }

    tasks.push({
      kind: 'band',
      upperZ: upper.z,
      upperContourPaths: upper.contourPaths,
      lowerZ: lower.z,
      lowerContourPaths: lower.contourPaths,
      lowerPath,
      matchedUpperPaths,
      bandPaths,
      gap,
      source,
    })
    return true
  }

  const processTipStack = (
    basePath: ClipperPath,
    baseZ: number,
    peakZ: number,
  ): boolean => {
    type ActiveTipPath = { path: ClipperPath; z: number }
    let active: ActiveTipPath[] = [{ path: basePath, z: baseZ }]
    let currentZ = baseZ

    while (!budget.exceeded && currentZ < peakZ - waterlineLengthEpsilon) {
      const nextZ = Math.min(peakZ, currentZ + tipStepdownDistance)
      if (nextZ <= currentZ + waterlineLengthEpsilon) break
      const queryZ = nextZ >= peakZ - waterlineLengthEpsilon
        ? Math.max(currentZ + waterlineLengthEpsilon, peakZ - waterlineLengthEpsilon)
        : nextZ
      const nextContours = projectedContourPathsAtZ(queryZ)
      if (nextContours.length === 0) {
        for (const activePath of active) {
          if (!planProjectedBandFill(
            { z: nextZ, contourPaths: [] },
            { z: activePath.z, contourPaths: [activePath.path] },
            activePath.path,
            [],
            'projectedCap',
            waterlineLengthEpsilon,
          )) return false
          if (!planProjectedCapTerminal(activePath.path, nextZ)) return false
        }
        break
      }

      const nextActive: ActiveTipPath[] = []
      const claimedNextContours = new Set<ClipperPath>()
      for (const activePath of active) {
        const related = nextContours.filter((path) => (
          !claimedNextContours.has(path)
          && pathsAreRelatedForProjectedBand(path, activePath.path, useWasm)
        ))
        if (related.length === 0) {
          if (!planProjectedBandFill(
            { z: nextZ, contourPaths: [] },
            { z: activePath.z, contourPaths: [activePath.path] },
            activePath.path,
            [],
            'projectedCap',
            waterlineLengthEpsilon,
          )) return false
          if (!planProjectedCapTerminal(activePath.path, nextZ)) return false
          continue
        }
        if (!planProjectedBandFill(
          { z: nextZ, contourPaths: related },
          { z: activePath.z, contourPaths: [activePath.path] },
          activePath.path,
          related,
          'projectedCap',
          waterlineLengthEpsilon,
        )) return false
        for (const path of related) {
          claimedNextContours.add(path)
          nextActive.push({ path, z: nextZ })
        }
      }

      if (nextActive.length === 0) break
      active = nextActive
      currentZ = nextZ
    }

    if (currentZ >= peakZ - waterlineLengthEpsilon) {
      for (const activePath of active) {
        if (!planProjectedCapTerminal(activePath.path, peakZ)) return false
      }
    }

    return true
  }

  for (let i = 0; i + 1 < coarseBuild.levels.length && !budget.exceeded; i += 1) {
    const upper = coarseBuild.levels[i]
    const lower = coarseBuild.levels[i + 1]
    const higher = coarseBuild.levels[i - 1]
    if (upper.contourPaths.length === 0 || lower.contourPaths.length === 0) continue

    const matches = matchUpperPathsToLowerPaths(upper.contourPaths, lower.contourPaths, useWasm)
    const matchedLowerIndices = new Set(matches.keys())
    for (let lowerIndex = 0; lowerIndex < lower.contourPaths.length; lowerIndex += 1) {
      if (!matchedLowerIndices.has(lowerIndex)) {
        forcedLocalTopPaths.add(lower.contourPaths[lowerIndex])
      }
    }

    const upperToMatchedLower = new Map<ClipperPath, ClipperPath>()
    const upperToMatchedLowerIndex = new Map<ClipperPath, number>()
    for (const [lowerIndex, matchedUpperPaths] of matches) {
      const matchedLower = lower.contourPaths[lowerIndex]
      for (const upperPath of matchedUpperPaths) {
        upperToMatchedLower.set(upperPath, matchedLower)
        upperToMatchedLowerIndex.set(upperPath, lowerIndex)
      }
    }
    const capBaseLowerIndices = new Set<number>()
    const capBaseGroups = new Map<number, { lowerPath: ClipperPath; upperPaths: ClipperPath[]; peakZ: number }>()
    const unbasedLocalTopPaths: ClipperPath[] = []

    for (const upperPath of upper.contourPaths) {
      if (budget.exceeded) break
      if (processedTipPaths.has(upperPath)) continue
      const upperSignedArea = ClipperLib.Clipper.Area(upperPath)
      if (upperSignedArea <= 0) continue
      const matchedLowerPath = upperToMatchedLower.get(upperPath)
      const matchedLowerArea = matchedLowerPath
        ? Math.abs(ClipperLib.Clipper.Area(matchedLowerPath))
        : 0
      const isShrinkingFromLower = matchedLowerPath
        ? matchedLowerArea > upperSignedArea * 1.3
        : false
      const isLocalTop = forcedLocalTopPaths.has(upperPath)
        || (!upperPathHasHigherParent(upperPath, higher, useWasm)
          && (isShrinkingFromLower || isCriticalFloorZ(upper.z)))
      if (!isLocalTop) continue

      processedTipPaths.add(upperPath)
      const peakZ = higher ? higher.z : upper.z
      suppressCoarsePath(i, upperPath)
      suppressedCoarsePaths.push({ z: upper.z, path: upperPath })
      if (matchedLowerPath) {
        const matchedLowerIndex = upperToMatchedLowerIndex.get(upperPath)
        if (matchedLowerIndex !== undefined) {
          const group = capBaseGroups.get(matchedLowerIndex) ?? {
            lowerPath: matchedLowerPath,
            upperPaths: [],
            peakZ,
          }
          group.upperPaths.push(upperPath)
          group.peakZ = Math.max(group.peakZ, peakZ)
          capBaseGroups.set(matchedLowerIndex, group)
        }
      } else {
        unbasedLocalTopPaths.push(upperPath)
      }
    }

    for (const [lowerIndex, group] of capBaseGroups) {
      if (budget.exceeded) break
      capBaseLowerIndices.add(lowerIndex)
      if (!processTipStack(group.lowerPath, lower.z, group.peakZ)) break
    }

    for (const upperPath of unbasedLocalTopPaths) {
      if (budget.exceeded) break
      const peakZ = higher ? higher.z : upper.z
      if (!processTipStack(upperPath, upper.z, peakZ)) break
    }

    for (const [lowerIndex, matchedUpperPaths] of matches) {
      if (budget.exceeded) break
      if (capBaseLowerIndices.has(lowerIndex)) continue
      const lowerPath = lower.contourPaths[lowerIndex]
      if (!planProjectedBandFill({
        ...upper,
        contourPaths: matchedUpperPaths,
      }, {
        ...lower,
        contourPaths: [lowerPath],
      }, lowerPath, matchedUpperPaths, 'projectedBand', gapThreshold)) break
    }
  }

  if (!budget.exceeded && coarseBuild.levels.length > 0) {
    const lastIndex = coarseBuild.levels.length - 1
    const lastLevel = coarseBuild.levels[lastIndex]
    const higherForLast = coarseBuild.levels[lastIndex - 1]
    const peakZForLast = higherForLast ? higherForLast.z : lastLevel.z
    for (const path of lastLevel.contourPaths) {
      if (budget.exceeded) break
      if (processedTipPaths.has(path)) continue
      if (!forcedLocalTopPaths.has(path)) continue
      processedTipPaths.add(path)
      if (!processTipStack(path, lastLevel.z, peakZForLast)) break
    }
  }

  return { coarseCopy, tasks, maxObservedGap, suppressedCoarsePaths }
}

function foldProjectedWaterlineBandOutputs(
  coarseBuild: WaterlineLevelBuild,
  planned: {
    coarseCopy: WaterlineLevel[]
    tasks: WaterlineBandTask[]
    maxObservedGap: number
    suppressedCoarsePaths: WaterlineSuppressedPath[]
  },
  taskOutputs: readonly WaterlineBandTaskOutput[],
  stepoverDistance: number,
  gapThreshold: number,
  waterlineLengthEpsilon: number,
  budget: WaterlineSliceBudget,
): WaterlineLevelBuild & { metrics: WaterlineRefinementMetrics; suppressedCoarsePaths: WaterlineSuppressedPath[] } {
  const levels: WaterlineLevel[] = planned.coarseCopy
  let insertedLevels = 0
  let hitCap = false
  let hitPassLimit = false

  const emitLevel = (level: WaterlineLevel): boolean => {
    if (budget.exceeded) return false
    if (insertedLevels >= WATERLINE_PROJECTED_MAX_TOTAL_RINGS) {
      hitCap = true
      return false
    }
    levels.push(level)
    insertedLevels += level.contourPaths.length
    return true
  }

  for (let ti = 0; ti < planned.tasks.length && !hitCap && !budget.exceeded; ti += 1) {
    const task = planned.tasks[ti]
    const output = taskOutputs[ti]
    if (task.kind === 'capTerminal') {
      const rings = output.rings
      const limitIndex = output.limitRingIndex ?? (rings.length - 1)
      let emitted = true
      for (let ri = 0; ri < rings.length; ri += 1) {
        const ring = rings[ri]
        if (!emitLevel({
          z: ring.z,
          contourPaths: ring.contourPaths,
          projectZAtPoint: () => ring.z,
          projectZMax: ring.projectZMax,
          source: ring.source,
        })) {
          emitted = false
          break
        }
        if (output.hitPassLimit && ri === limitIndex) {
          hitPassLimit = true
        }
      }
      if (!emitted) break
    } else {
      const upperLevel: WaterlineLevel = { z: task.upperZ, contourPaths: task.upperContourPaths }
      const lowerLevel: WaterlineLevel = { z: task.lowerZ, contourPaths: task.lowerContourPaths }
      const projectZAtPoint = (point: { x: number; y: number }): number => (
        task.matchedUpperPaths.length > 0
          ? projectedBandZAtPoint(point, upperLevel, lowerLevel)
          : task.lowerZ + (task.upperZ - task.lowerZ) * Math.max(
              0,
              Math.min(1, distanceToClipperPathBoundary(task.lowerPath, point) / Math.max(task.gap, waterlineLengthEpsilon)),
            )
      )
      let allEmitted = true
      for (const ring of output.rings) {
        if (!emitLevel({
          z: ring.z,
          contourPaths: ring.contourPaths,
          projectZAtPoint,
          projectZMax: ring.projectZMax,
          source: ring.source,
        })) {
          allEmitted = false
          break
        }
      }
      if (allEmitted && output.hitPassLimit) {
        hitPassLimit = true
      }
      if (!allEmitted) break
    }
  }

  return {
    levels: levels.sort((a, b) => b.z - a.z),
    sliceMaterialByZ: coarseBuild.sliceMaterialByZ,
    metrics: {
      insertedLevels,
      maxObservedGap: planned.maxObservedGap,
      gapThreshold,
      microStepover: stepoverDistance,
      hitCap,
      hitPassLimit,
    },
    suppressedCoarsePaths: planned.suppressedCoarsePaths,
  }
}

function generateProjectedWaterlineLevels(
  coarseBuild: WaterlineLevelBuild,
  stepoverDistance: number,
  gapThreshold: number,
  maxRingsPerBand: number,
  waterlineLengthEpsilon: number,
  intersectingAdds: IntersectingAddFeature[],
  toolOffset: number,
  tipStepdownDistance: number,
  sliceProjectedAtZ: (z: number) => ClipperPath[],
  isCriticalFloorZ: (z: number) => boolean,
  projectTerminalCapsToTargetContact: boolean,
  budget: WaterlineSliceBudget,
  pass: WaterlineRefinementPass,
  taperedBall?: { profile: TaperedBallProfile; radialLeave: number; envelopeEvaluator?: TaperedBallEnvelopeEvaluator },
  useWasm = true,
): WaterlineLevelBuild & { metrics: WaterlineRefinementMetrics; suppressedCoarsePaths: WaterlineSuppressedPath[] } {
  const planned = planProjectedWaterlineLevels(
    coarseBuild,
    stepoverDistance,
    gapThreshold,
    waterlineLengthEpsilon,
    intersectingAdds,
    toolOffset,
    tipStepdownDistance,
    sliceProjectedAtZ,
    isCriticalFloorZ,
    projectTerminalCapsToTargetContact,
    budget,
    pass,
    taperedBall,
    useWasm,
  )
  const bandSetup: WaterlineBandWorkerSetup = {
    stepoverDistance,
    maxRingsPerBand,
    waterlineLengthEpsilon,
    intersectingAdds: intersectingAdds.map(({ paths, bottomZ, topZ }) => ({ paths, bottomZ, topZ })),
    toolOffset,
    projectTerminalCapsToTargetContact,
    ...(taperedBall ? { taperedBall: { profile: taperedBall.profile, radialLeave: taperedBall.radialLeave } } : {}),
    useWasm,
  }
  const outputs = planned.tasks.map((task) => evaluateWaterlineBandTask(task, bandSetup))
  return foldProjectedWaterlineBandOutputs(
    coarseBuild,
    planned,
    outputs,
    stepoverDistance,
    gapThreshold,
    waterlineLengthEpsilon,
    budget,
  )
}

async function generateProjectedWaterlineLevelsAsync(
  pool: SurfaceComputePoolProvider,
  coarseBuild: WaterlineLevelBuild,
  stepoverDistance: number,
  gapThreshold: number,
  maxRingsPerBand: number,
  waterlineLengthEpsilon: number,
  intersectingAdds: IntersectingAddFeature[],
  toolOffset: number,
  tipStepdownDistance: number,
  sliceProjectedAtZ: (z: number) => ClipperPath[],
  isCriticalFloorZ: (z: number) => boolean,
  projectTerminalCapsToTargetContact: boolean,
  budget: WaterlineSliceBudget,
  pass: WaterlineRefinementPass,
  taperedBall?: { profile: TaperedBallProfile; radialLeave: number; envelopeEvaluator?: TaperedBallEnvelopeEvaluator },
  useWasm = true,
): Promise<WaterlineLevelBuild & { metrics: WaterlineRefinementMetrics; suppressedCoarsePaths: WaterlineSuppressedPath[] }> {
  const planned = planProjectedWaterlineLevels(
    coarseBuild,
    stepoverDistance,
    gapThreshold,
    waterlineLengthEpsilon,
    intersectingAdds,
    toolOffset,
    tipStepdownDistance,
    sliceProjectedAtZ,
    isCriticalFloorZ,
    projectTerminalCapsToTargetContact,
    budget,
    pass,
    taperedBall,
    useWasm,
  )
  const bandSetup: WaterlineBandWorkerSetup = {
    stepoverDistance,
    maxRingsPerBand,
    waterlineLengthEpsilon,
    intersectingAdds: intersectingAdds.map(({ paths, bottomZ, topZ }) => {
      const pathChords = serializeCurveChords(paths)
      return {
        paths,
        ...(pathChords.length > 0 ? { pathChords } : {}),
        bottomZ,
        topZ,
      }
    }),
    toolOffset,
    projectTerminalCapsToTargetContact,
    ...(taperedBall ? { taperedBall: { profile: taperedBall.profile, radialLeave: taperedBall.radialLeave } } : {}),
    useWasm,
  }
  const serializedTasks = planned.tasks.map((task) => {
    const taskChords = serializeCurveChords(collectWaterlineBandTaskContours(task))
    return taskChords.length > 0 ? { ...task, taskChords } : task
  })
  const jobs = batchWaterlineBandJobs(serializedTasks)
  const results = await runSurfaceKernelBatch(
    pool,
    SURFACE_KERNEL_IDS.waterlineBands,
    bandSetup,
    jobs,
    createWaterlineBandKernelInstance,
  )
  const taskOutputs: WaterlineBandTaskOutput[] = []
  for (let i = 0; i < results.length; i += 1) {
    for (const item of results[i].payload.items) {
      for (let ri = 0; ri < item.rings.length; ri += 1) {
        const ring = item.rings[ri]
        restoreCurveChords(ring.contourPaths, ring.ringChords)
      }
      taskOutputs.push(item)
    }
  }
  return foldProjectedWaterlineBandOutputs(
    coarseBuild,
    planned,
    taskOutputs,
    stepoverDistance,
    gapThreshold,
    waterlineLengthEpsilon,
    budget,
  )
}

function suppressProjectedCoarsePaths(
  coarseLevels: WaterlineLevel[],
  suppressedPaths: WaterlineSuppressedPath[],
  xyTolerance: number,
  zTolerance: number,
  useWasm = true,
): WaterlineLevel[] {
  if (suppressedPaths.length === 0) return coarseLevels
  return coarseLevels.map((level) => ({
    ...level,
    contourPaths: level.contourPaths.filter((path) => !suppressedPaths.some((suppressed) => (
      Math.abs(suppressed.z - level.z) <= zTolerance
      && maxContourGap([path], [suppressed.path], useWasm) <= xyTolerance
    ))),
  }))
}

function pointDistance3DSq(a: ToolpathPoint, b: ToolpathPoint): number {
  const dx = a.x - b.x
  const dy = a.y - b.y
  const dz = a.z - b.z
  return dx * dx + dy * dy + dz * dz
}

function trimOpenContourCaps(
  paths: ClipperPath[],
  closed: boolean[],
  maxCapLength: number,
): { paths: ClipperPath[]; closed: boolean[] } {
  if (paths.length === 0) return { paths, closed }
  const maxCapLengthScaled = maxCapLength * DEFAULT_CLIPPER_SCALE
  const trimStartByDistance = (path: ClipperPath): ClipperPath => {
    if (path.length <= 2 || maxCapLengthScaled <= 0) return path
    let remaining = maxCapLengthScaled
    let startIndex = 0
    while (startIndex + 1 < path.length && remaining > 0) {
      const from = path[startIndex]
      const to = path[startIndex + 1]
      const length = Math.hypot(to.X - from.X, to.Y - from.Y)
      if (length > remaining) {
        const t = remaining / Math.max(length, 1e-9)
        return [
          {
            X: Math.round(from.X + (to.X - from.X) * t),
            Y: Math.round(from.Y + (to.Y - from.Y) * t),
          },
          ...path.slice(startIndex + 1),
        ]
      }
      remaining -= length
      startIndex += 1
    }
    return path.slice(Math.min(startIndex, path.length - 2))
  }
  const trimEndByDistance = (path: ClipperPath): ClipperPath => {
    if (path.length <= 2 || maxCapLengthScaled <= 0) return path
    const reversed = [...path].reverse()
    return trimStartByDistance(reversed).reverse()
  }
  const trimmedPaths: ClipperPath[] = []
  const trimmedClosed: boolean[] = []

  for (let i = 0; i < paths.length; i += 1) {
    let path = [...paths[i]]
    const isClosed = closed[i] ?? false
    if (!isClosed) {
      path = trimEndByDistance(trimStartByDistance(path))
    }
    if (path.length < 2) continue
    trimmedPaths.push(path)
    trimmedClosed.push(isClosed)
  }

  return { paths: trimmedPaths, closed: trimmedClosed }
}

function movesAreContiguous(a: ToolpathMove, b: ToolpathMove, epsilonSq: number): boolean {
  return a.to === b.from || pointDistance3DSq(a.to, b.from) <= epsilonSq
}

function movesAreCollinear3D(a: ToolpathMove, b: ToolpathMove, epsilon: number, epsilonSq: number): boolean {
  const ax = a.to.x - a.from.x
  const ay = a.to.y - a.from.y
  const az = a.to.z - a.from.z
  const aLenSq = ax * ax + ay * ay + az * az
  if (aLenSq <= epsilonSq) return true

  const bx = b.to.x - b.from.x
  const by = b.to.y - b.from.y
  const bz = b.to.z - b.from.z
  const bLenSq = bx * bx + by * by + bz * bz
  if (bLenSq <= epsilonSq) return true

  const dot = ax * bx + ay * by + az * bz
  if (dot < -epsilon) return false

  const crossX = ay * bz - az * by
  const crossY = az * bx - ax * bz
  const crossZ = ax * by - ay * bx
  return crossX * crossX + crossY * crossY + crossZ * crossZ <= 1e-8 * aLenSq * bLenSq
}

/**
 * Merge adjacent collinear cut moves, dropping zero-length ones.
 *
 * Exported for its own tests (issue #393): its generator emits no angles today,
 * so the angle rules below cannot be reached through `generateFinishSurfaceWaterline`
 * — but a rotary toolpath fed through here must not lose a turn.
 */
export function simplifyContiguousCutMoves(moves: ToolpathMove[]): ToolpathMove[] {
  if (moves.length < 2) return moves
  const epsilon = 1e-6
  const epsilonSq = epsilon * epsilon
  const simplified: ToolpathMove[] = []

  for (let i = 0; i < moves.length; i += 1) {
    const move = moves[i]
    const mf = move.from
    const mt = move.to
    // A zero-XYZ-length cut is dropped as nothing happening — but a move whose
    // ends differ in angle is the stock turning, which is real motion even at a
    // single point (issue #393). Absent is a value, so absent vs 0 counts.
    if (move.kind === 'cut' && mf.a === mt.a && pointDistance3DSq(mf, mt) <= epsilonSq) {
      continue
    }

    const last = simplified[simplified.length - 1]
    if (
      last
      && last.kind === 'cut'
      && move.kind === 'cut'
      // Merging rewrites `last.to` with `move.to`, which would erase the angle
      // the merged span turns through. Only angle-free cuts merge (issue #393).
      && last.from.a === undefined
      && last.to.a === undefined
      && mf.a === undefined
      && mt.a === undefined
      && last.source === move.source
      && movesAreContiguous(last, move, epsilonSq)
      && movesAreCollinear3D(last, move, epsilon, epsilonSq)
    ) {
      last.to = mt
      continue
    }

    simplified.push({
      kind: move.kind,
      from: mf.a === undefined ? { x: mf.x, y: mf.y, z: mf.z } : { ...mf },
      to: mt.a === undefined ? { x: mt.x, y: mt.y, z: mt.z } : { ...mt },
      source: move.source,
    })
  }

  return simplified
}

function densifyContour(
  contour: Array<{ x: number; y: number }>,
  maxSegmentLength: number,
  waterlineLengthEpsilon: number,
  closed: boolean,
): Array<{ x: number; y: number }> {
  if (contour.length < 2) return contour
  const densified: Array<{ x: number; y: number }> = []
  const segmentCount = closed ? contour.length : contour.length - 1
  for (let i = 0; i < segmentCount; i += 1) {
    const from = contour[i]
    const to = contour[(i + 1) % contour.length]
    densified.push(from)
    const length = Math.hypot(to.x - from.x, to.y - from.y)
    const steps = Math.max(1, Math.ceil(length / Math.max(maxSegmentLength, waterlineLengthEpsilon)))
    for (let step = 1; step < steps; step += 1) {
      const t = step / steps
      densified.push({
        x: from.x + (to.x - from.x) * t,
        y: from.y + (to.y - from.y) * t,
      })
    }
  }
  if (!closed) {
    densified.push(contour[contour.length - 1])
  }
  return densified
}

function contourPolylineLength(contour: Array<{ x: number; y: number }>, closed: boolean): number {
  if (contour.length < 2) return 0
  let length = 0
  const segmentCount = closed ? contour.length : contour.length - 1
  for (let i = 0; i < segmentCount; i += 1) {
    const from = contour[i]
    const to = contour[(i + 1) % contour.length]
    length += Math.hypot(to.x - from.x, to.y - from.y)
  }
  return length
}

function projectedContourStartPoint(
  contour: Array<{ x: number; y: number }>,
  zAtPoint: (point: { x: number; y: number }) => number,
): ToolpathPoint {
  const first = contour[0] ?? { x: 0, y: 0 }
  return { x: first.x, y: first.y, z: zAtPoint(first) }
}

export function snapClosedContourEntryToAnchor(
  contour: Array<{ x: number; y: number }>,
  anchor: { x: number; y: number } | null,
  tolerance: number,
): Array<{ x: number; y: number }> {
  if (contour.length < 3 || anchor === null || tolerance <= 0) {
    return contour
  }

  const first = contour[0]
  const distance = Math.hypot(first.x - anchor.x, first.y - anchor.y)
  if (distance <= 1e-9) {
    return contour
  }
  if (distance > tolerance) {
    return contour
  }

  return [{ x: anchor.x, y: anchor.y }, ...contour.slice(1)]
}

/**
 * A projected ring's cut moves, Z per vertex from `zAtPoint`. Where two
 * vertices straddle a cliff the straight move between them would cut across
 * it, so the ring is refined there first (issue #938): on a guitar top one
 * such move dropped 0.6" into a cavity over 0.165" and cut 0.45" into its edge.
 */
function toProjectedCutMoves(
  contour: Array<{ x: number; y: number }>,
  closed: boolean,
  zAtPoint: (point: { x: number; y: number }) => number,
  cellSize: number,
  source?: string,
  oracle?: CliffRefineOracle,
  fallbackMaxZ?: number,
  uncachedRequiredZ?: (x: number, y: number) => number,
): ToolpathMove[] {
  if (contour.length < 2) return []
  const pts = new Array<ToolpathPoint>(contour.length)
  for (let i = 0; i < contour.length; i += 1) {
    const point = contour[i]
    pts[i] = { x: point.x, y: point.y, z: zAtPoint(point) }
  }
  const lifted = refineSurfacePathAtCliffs(
    pts,
    uncachedRequiredZ ?? ((x, y) => zAtPoint({ x, y })),
    cellSize,
    closed,
    oracle,
    fallbackMaxZ,
  )
  const n = lifted.length
  if (n === 0) return []
  const moves = new Array<ToolpathMove>(closed ? n : n - 1)
  for (let i = 0; i < n - 1; i += 1) {
    moves[i] = { kind: 'cut', from: lifted[i], to: lifted[i + 1], source }
  }
  if (closed) {
    moves[n - 1] = { kind: 'cut', from: lifted[n - 1], to: lifted[0], source }
  }
  return moves
}

function splitContourByTargetMeshSafety(
  contour: XYPoint[],
  closed: boolean,
  zAtPoint: (point: XYPoint) => number,
  heightMap: HeightMap,
  tool: NormalizedTool,
  maxSegmentLength: number,
  waterlineLengthEpsilon: number,
  meshBoundaryPaths: ClipperPath[],
  meshBoundaryDistance: number,
  meshBoundaryTolerance: number,
): Array<{ contour: XYPoint[]; closed: boolean }> {
  if (contour.length < 2) return []
  const dense = densifyContour(contour, maxSegmentLength, waterlineLengthEpsilon, closed)
  if (dense.length < 2) return []

  const tolerance = Math.max(1e-5, tool.radius * 0.05)
  const isNearMeshBoundary = (point: XYPoint): boolean => {
    if (meshBoundaryPaths.length === 0) return false
    const distance = distanceToClipperPathsBoundary(meshBoundaryPaths, point)
    return Math.abs(distance - meshBoundaryDistance) <= meshBoundaryTolerance
  }
  const isSafe = (point: XYPoint): boolean => {
    const safeZ = safeToolTipZAt(point.x, point.y, heightMap, tool)
    return !Number.isFinite(safeZ) || safeZ <= zAtPoint(point) + tolerance || isNearMeshBoundary(point)
  }
  const safe = dense.map(isSafe)
  if (safe.every(Boolean)) return [{ contour, closed }]
  if (safe.every((value) => !value)) return []

  const chunks: Array<{ contour: XYPoint[]; closed: boolean }> = []
  const flush = (run: XYPoint[]): void => {
    if (run.length >= 2 && contourPolylineLength(run, false) > 1e-9) {
      chunks.push({ contour: run, closed: false })
    }
  }

  if (!closed) {
    let run: XYPoint[] = []
    for (let i = 0; i < dense.length; i += 1) {
      if (safe[i]) {
        run.push(dense[i])
      } else {
        flush(run)
        run = []
      }
    }
    flush(run)
    return chunks
  }

  const firstUnsafe = safe.findIndex((value) => !value)
  let run: XYPoint[] = []
  for (let step = 1; step <= dense.length; step += 1) {
    const idx = (firstUnsafe + step) % dense.length
    if (safe[idx]) {
      run.push(dense[idx])
    } else {
      flush(run)
      run = []
    }
  }
  flush(run)
  return chunks
}

export interface RelatedSubtractFeature {
  paths: ClipperPath[]
  bottomZ: number
  topZ: number
}

/**
 * Refuse the operation rather than emit a program built from whichever slices
 * happened to fit inside the budget (issue #685).
 */
function refuseMeshTooDense(
  budget: WaterlineSliceBudget,
  warnings: ToolpathWarning[],
): { moves: ToolpathMove[]; stepLevels: Set<number> } {
  warnings.push({
    code: 'surface3dMeshTooDense',
    params: {
      z: budget.exceededAtZ.toFixed(4),
      vertices: budget.maxSlice.toLocaleString(),
      budget: budget.limit.toLocaleString(),
    },
  })
  return { moves: [], stepLevels: new Set<number>() }
}

export function generateFinishSurfaceWaterline(
  project: Project,
  operation: Operation,
  regionFeatures: SketchFeature[],
  tool: NormalizedTool,
  stepLevels: number[],
  surface: FinishModelSurface,
  safeZ: number,
  effectiveBottom: number,
  modelTopZ: number,
  warnings: ToolpathWarning[],
  intersectingAdds: IntersectingAddFeature[] = [],
  modelSilhouettePaths: ClipperPath[] = [],
  relatedSubtracts: RelatedSubtractFeature[] = [],
  criticalFloorZs: Set<number> = new Set(),
  retainedCheck: RetainedMaterialCheck | null = null,
  stockFloor = -Infinity,
  restDomainPaths: ClipperPath[] | null = null,
): { moves: ToolpathMove[]; stepLevels: Set<number> } {
  return runFinishSurfaceWaterlinePipeline(
    project,
    operation,
    regionFeatures,
    tool,
    stepLevels,
    surface,
    safeZ,
    effectiveBottom,
    modelTopZ,
    warnings,
    intersectingAdds,
    modelSilhouettePaths,
    relatedSubtracts,
    criticalFloorZs,
    retainedCheck,
    stockFloor,
    restDomainPaths,
    undefined,
  ) as { moves: ToolpathMove[]; stepLevels: Set<number> }
}

export async function generateFinishSurfaceWaterlineAsync(
  project: Project,
  operation: Operation,
  regionFeatures: SketchFeature[],
  tool: NormalizedTool,
  stepLevels: number[],
  surface: FinishModelSurface,
  safeZ: number,
  effectiveBottom: number,
  modelTopZ: number,
  warnings: ToolpathWarning[],
  intersectingAdds: IntersectingAddFeature[] = [],
  modelSilhouettePaths: ClipperPath[] = [],
  relatedSubtracts: RelatedSubtractFeature[] = [],
  criticalFloorZs: Set<number> = new Set(),
  retainedCheck: RetainedMaterialCheck | null = null,
  stockFloor = -Infinity,
  restDomainPaths: ClipperPath[] | null = null,
  parallelContext?: WaterlineParallelExecutionContext,
): Promise<{ moves: ToolpathMove[]; stepLevels: Set<number> }> {
  if (!parallelContext?.surfaceBatchPool) {
    return generateFinishSurfaceWaterline(
      project,
      operation,
      regionFeatures,
      tool,
      stepLevels,
      surface,
      safeZ,
      effectiveBottom,
      modelTopZ,
      warnings,
      intersectingAdds,
      modelSilhouettePaths,
      relatedSubtracts,
      criticalFloorZs,
      retainedCheck,
      stockFloor,
      restDomainPaths,
    )
  }
  return await (runFinishSurfaceWaterlinePipeline(
    project,
    operation,
    regionFeatures,
    tool,
    stepLevels,
    surface,
    safeZ,
    effectiveBottom,
    modelTopZ,
    warnings,
    intersectingAdds,
    modelSilhouettePaths,
    relatedSubtracts,
    criticalFloorZs,
    retainedCheck,
    stockFloor,
    restDomainPaths,
    parallelContext,
  ) as Promise<{ moves: ToolpathMove[]; stepLevels: Set<number> }>)
}

function runFinishSurfaceWaterlinePipeline(
  project: Project,
  operation: Operation,
  regionFeatures: SketchFeature[],
  tool: NormalizedTool,
  stepLevels: number[],
  surface: FinishModelSurface,
  safeZ: number,
  effectiveBottom: number,
  modelTopZ: number,
  warnings: ToolpathWarning[],
  intersectingAdds: IntersectingAddFeature[],
  modelSilhouettePaths: ClipperPath[],
  relatedSubtracts: RelatedSubtractFeature[],
  criticalFloorZs: Set<number>,
  retainedCheck: RetainedMaterialCheck | null,
  stockFloor: number,
  restDomainPaths: ClipperPath[] | null,
  parallelContext: WaterlineParallelExecutionContext | undefined,
): { moves: ToolpathMove[]; stepLevels: Set<number> } | Promise<{ moves: ToolpathMove[]; stepLevels: Set<number> }> {
  const radialLeave = Math.max(0, operation.stockToLeaveRadial)
  const tipRadius = effectiveToolTipRadius(tool)
  const toolOffset = tool.radius + radialLeave
  const direction: CutDirection = operation.cutDirection ?? 'conventional'
  const stepoverRatio = operation.stepover ?? 0.5
  const waterlineLengthEpsilon = convertLength(WATERLINE_LENGTH_EPSILON_MM, 'mm', project.meta.units)
  const autoStepoverDistance = stepoverRatio * (2 * tipRadius)
  const scallopSpacing = finishScallopSpacing(operation, tool)
  const stepoverDistance = Math.max(
    scallopSpacing
      ?? (operation.waterlineMicroStepover && operation.waterlineMicroStepover > 0
      ? operation.waterlineMicroStepover
      : autoStepoverDistance),
    waterlineLengthEpsilon,
  )
  const refinementGapThreshold = Math.max(
    operation.waterlineRefinementThreshold && operation.waterlineRefinementThreshold > 0
      ? operation.waterlineRefinementThreshold
      : stepoverDistance,
    waterlineLengthEpsilon,
  )
  // Rings per band is a loop guard, not an allocator: the coverage budget below
  // bounds what the refinement costs, so this only has to stop an offset loop
  // that never collapses. It was a fixed 96, which reproduced #698's own bug one
  // level down — a fixed *count* at half the spacing reaches half as far, so the
  // widest bands lost coverage as Adaptive spacing got finer (14.3 % of the
  // hills fixture's flat area never cut at 0.30 mm, 14.6 % at 0.15 mm, with the
  // global budget already fixed). Expressed as a reach it cannot: a band may be
  // refined across the whole model whatever the spacing.
  const userMaxRingsPerBand = operation.waterlineMaxRingsPerBand && operation.waterlineMaxRingsPerBand > 0
    ? Math.floor(operation.waterlineMaxRingsPerBand)
    : 0
  const tipStepdownDistance = Math.max(
    operation.waterlineTipStepdown && operation.waterlineTipStepdown > 0
      ? operation.waterlineTipStepdown
      : (finishScallopWaterlineStepdown(operation, tool) ?? operation.stepdown) / 2,
    waterlineLengthEpsilon,
  )
  const adaptiveRefinementEnabled = operation.waterlineAdaptiveRefinement ?? true

  // Every target model, as one surface (issue #934).
  const stlData = surface.mesh
  const useWasm = Math.floor(stlData.index.length / 3) >= WATERLINE_WASM_MIN_TRIANGLES
  const regionMask = restDomainPaths ? null : buildRegionMask(regionFeatures)
  // Build the composite allowed area for pre-generation contour clipping.
  // The waterline rings are tool-centre paths (already offset by toolOffset
  // from the mesh surface), so both polarities dilate the region mask entries
  // by toolOffset = tool.radius + stockToLeaveRadial — exactly the
  // `resolveRegionDomainCentre` contract: the resolver supplies the clearance
  // itself and constrains the result to the model silhouette, so coverage
  // over-reach can never introduce a cut the unmasked operation would not
  // have made (see planning/REGION_FEATURE_SEMANTICS.md).
  const compositeAllowedForRegion: ClipperPath[] | null = restDomainPaths
    ? (modelSilhouettePaths.length > 0 ? waterlineIntersect(modelSilhouettePaths, restDomainPaths, useWasm) : restDomainPaths)
    : regionMask
      ? resolveRegionDomainCentre(modelSilhouettePaths, regionMask, toolOffset)
      : null
  const sliceIndex = getCachedModelSliceIndex(stlData)
  const sliceSampleEpsilon = Math.max(Math.abs(modelTopZ - effectiveBottom) * 1e-6, 1e-6)
  const sliceDecimationTolerance = convertLength(
    WATERLINE_SLICE_DECIMATION_TOLERANCE_MM,
    'mm',
    project.meta.units,
  )
  const sliceBudget: WaterlineSliceBudget = {
    limit: DEFAULT_WATERLINE_SLICE_VERTEX_BUDGET,
    spent: 0,
    maxSlice: 0,
    exceeded: false,
    exceededAtZ: 0,
  }

  const targetFeatureIds = new Set(
    operation.target.source === 'features' ? operation.target.featureIds : [],
  )
  // Intersecting add features create vertical walls inside the model envelope.
  // Their boundaries must be finished, not protected — treat them like targets
  // for the protected-footprint builder so the contour can run along their
  // walls instead of being clipped away.
  for (const add of intersectingAdds) targetFeatureIds.add(add.feature.id)

  if (operation.debugToolpath) {
    warnings.push({ code: 'debug', params: { text: `Debug: waterline mode, adaptive=${adaptiveRefinementEnabled ? 'on' : 'off'}, ` +
      `spacing=${stepoverDistance.toFixed(4)}, triggerGap=${refinementGapThreshold.toFixed(4)}, ` +
      `tipStepdown=${tipStepdownDistance.toFixed(4)}, ` +
      `maxRingsPerBand=${userMaxRingsPerBand > 0 ? userMaxRingsPerBand : 'auto'}, ` +
      `epsilon=${waterlineLengthEpsilon.toFixed(6)}, ` +
      `toolOffset=${toolOffset.toFixed(4)}` } })
    warnings.push({ code: 'debug', params: { text: `Debug: intersectingAdds=${intersectingAdds.length} ` +
      `[${intersectingAdds.map((a) => `${a.feature.name}:z=${a.bottomZ.toFixed(2)}..${a.topZ.toFixed(2)}`).join(', ')}], ` +
      `relatedSubtracts=${relatedSubtracts.length} ` +
      `[${relatedSubtracts.map((s) => `z=${s.bottomZ.toFixed(2)}..${s.topZ.toFixed(2)}`).join(', ')}]` } })
  }

  // Mesh top extracted from the slice index domain — separate from the
  // requested step-level top, which may extend above the mesh when an
  // intersecting add feature pokes higher than the model surface.
  const meshTopZ = modelTopZ

  const preSlicedMeshByKey = new Map<string, ClipperPath[]>()
  const clampWaterlineSliceZ = (z: number): number | null => {
    if (z > meshTopZ + sliceSampleEpsilon) return null
    return z >= meshTopZ - sliceSampleEpsilon
      ? Math.max(effectiveBottom + sliceSampleEpsilon, meshTopZ - sliceSampleEpsilon)
      : Math.min(meshTopZ - sliceSampleEpsilon, Math.max(effectiveBottom + sliceSampleEpsilon, z + sliceSampleEpsilon))
  }
  const sliceMeshOnlyAtZ = (z: number): ClipperPath[] => {
    if (sliceBudget.exceeded) return []
    const key = waterlineZKey(z)
    const preSliced = preSlicedMeshByKey.get(key)
    if (preSliced !== undefined) return preSliced
    const clampedZ = clampWaterlineSliceZ(z)
    if (clampedZ === null) return []
    const polygons = sliceMeshAtZ(sliceIndex, clampedZ)
    return polygons.length === 0
      ? []
      : slicePolygonsToClipperPaths(polygons, sliceDecimationTolerance, sliceBudget, clampedZ, useWasm)
  }

  const sliceAtZ = (z: number): ClipperPath[] => {
    const meshPaths = sliceMeshOnlyAtZ(z)
    // Add footprints of intersecting add features that are active at z. Their
    // vertical walls live above the mesh surface and must contribute to the
    // waterline contour so the finish pass cleans the intersection walls.
    const addPaths: ClipperPath[] = []
    for (const add of intersectingAdds) {
      if (z > add.topZ + 1e-9 || z < add.bottomZ - 1e-9) continue
      appendAll(addPaths, add.paths)
    }
    if (addPaths.length === 0) return meshPaths
    if (meshPaths.length === 0) return waterlineUnion(addPaths, useWasm)
    return waterlineUnion([...meshPaths, ...addPaths], useWasm)
  }

  // Clip envelope for waterline contours. When an intersecting add feature
  // protrudes beyond the model footprint (e.g. a wedge attached to the model
  // side), the offset contour around the (slice ∪ add) union would otherwise
  // trace the add's outer perimeter — material the 3D operation shouldn't
  // touch. We confine all generated contours to the model silhouette expanded
  // by the tool offset, mirroring how roughing's `outline` bounds its
  // clearable region. When no intersecting adds are present, leave the
  // envelope undefined to avoid unnecessary clipping.
  const contourClipEnvelope = intersectingAdds.length > 0 && modelSilhouettePaths.length > 0
    ? waterlineOffset(waterlineUnion(modelSilhouettePaths, useWasm), toolOffset + 1e-3, useWasm)
    : null

  // Containing subtracts define the pocket the model sits inside (e.g., the
  // stepped pocket in old-man-in-box.camj). At each waterline z, only the
  // subtracts whose [bottomZ, topZ] spans z represent open pocket — outside
  // those active footprints the stock material is still present at z, and a
  // waterline ring there would gouge straight through that material (the
  // "step missing" symptom).
  //
  // We can't test containment per individual subtract — in a stepped pocket
  // the inner step (smaller footprint) doesn't contain the model silhouette
  // by itself, and the model silhouette is the FULL XY projection across
  // the whole z range so it may extend wider than any single subtract.
  // Instead test the UNION of all related subtracts: if the union contains
  // the model silhouette, all the subtracts together describe the pocket
  // the model sits in. A small subtract carved INTO the model
  // (block-with-pocket topology) won't have its union cover the model
  // silhouette, so containingSubtracts stays empty and clipping is skipped.
  const allRelatedSubtractPaths = relatedSubtracts.length > 0
    ? waterlineUnion(relatedSubtracts.flatMap((sub) => sub.paths), useWasm)
    : []
  const subtractUnionContainsModel = modelSilhouettePaths.length > 0
    && allRelatedSubtractPaths.length > 0
    && pathsContainEnvelope(allRelatedSubtractPaths, modelSilhouettePaths)
  const containingSubtracts = subtractUnionContainsModel
    ? relatedSubtracts.filter((sub) => sub.paths.length > 0)
    : []
  const activeContainingSubtractMaskAtZ = (z: number): ClipperPath[] => {
    if (containingSubtracts.length === 0) return []
    const active = containingSubtracts
      .filter((sub) => z >= sub.bottomZ - 1e-9 && z <= sub.topZ + 1e-9)
      .flatMap((sub) => sub.paths)
    if (active.length === 0) return []
    return waterlineUnion(active, useWasm)
  }
  const machiningRegionAtZ = (z: number): ClipperPath[] | null => {
    const subtractMask = activeContainingSubtractMaskAtZ(z)
    if (subtractMask.length === 0) return null
    return contourClipEnvelope
      ? waterlineIntersect(subtractMask, contourClipEnvelope, useWasm)
      : subtractMask
  }

  const adaptiveZMarchActive = hasConfiguredFinishScallopHeight(operation)
    && scallopSpacing !== null
    && operation.finishScallopHeight !== undefined
    && operation.finishScallopHeight > 0
  const heightMapBbox = computeXYBounds(stlData.positions)
  const requestedCellSize = Math.min(tipRadius / 3, stepoverDistance * 0.5)
  let precomputedCellSize: number | null = null
  let precomputedHeightMap: HeightMap | null = null
  let effectiveStepLevels = stepLevels
  if (adaptiveZMarchActive && stepLevels.length > 1) {
    precomputedCellSize = chooseHeightMapCellSize(heightMapBbox, requestedCellSize, warnings)
    precomputedHeightMap = getCachedHeightMap(
      stlData as FinishSurfaceParallelCacheHost,
      stlData.positions,
      stlData.index,
      heightMapBbox,
      precomputedCellSize,
    )
    effectiveStepLevels = buildAdaptiveWaterlineZLevels(
      stepLevels,
      criticalFloorZs,
      effectiveBottom,
      modelTopZ,
      precomputedHeightMap,
      tipRadius,
      operation.finishScallopHeight!,
      scallopSpacing,
      operation.finishSlopeMin ?? DEFAULT_WATERLINE_STEEP_SLOPE_DEGREES,
      waterlineLengthEpsilon,
    )
  }

  let shankClearanceHit = false
  const taperedBallEnvelopeTopZ = Math.max(
    modelTopZ,
    intersectingAdds.reduce((m, add) => Math.max(m, add.topZ), -Infinity),
  )
  const taperedBallCoarseConfig: TaperedBallEnvelopeConfig | undefined = tool.type === 'tapered_ball_endmill' && tool.taperedBall
    ? {
        profile: tool.taperedBall,
        radialLeave,
        topZ: taperedBallEnvelopeTopZ,
        bottomZ: effectiveBottom,
        stepoverDistance,
        lengthEpsilon: waterlineLengthEpsilon,
        onShankClearance: () => { shankClearanceHit = true },
      }
    : undefined
  const mergeAddPathsForZ = (z: number, meshPaths: ClipperPath[]): ClipperPath[] => {
    const addPaths: ClipperPath[] = []
    for (const add of intersectingAdds) {
      if (z > add.topZ + 1e-9 || z < add.bottomZ - 1e-9) continue
      appendAll(addPaths, add.paths)
    }
    if (addPaths.length === 0) return meshPaths
    if (meshPaths.length === 0) return waterlineUnion(addPaths, useWasm)
    return waterlineUnion([...meshPaths, ...addPaths], useWasm)
  }

  let coarseLevelBuild!: ReturnType<typeof buildWaterlineLevels>
  let projectedInputBuild!: ReturnType<typeof buildWaterlineLevels>
  const projectedSliceAtZ = intersectingAdds.length > 0 ? sliceMeshOnlyAtZ : sliceAtZ

  const continueAfterCoarseLevels = ():
    | { moves: ToolpathMove[]; stepLevels: Set<number> }
    | Promise<{ moves: ToolpathMove[]; stepLevels: Set<number> }> => {
    if (sliceBudget.exceeded) return refuseMeshTooDense(sliceBudget, warnings)

    const heightMapCellSize = precomputedCellSize ?? chooseHeightMapCellSize(heightMapBbox, requestedCellSize, warnings)
    const baseHeightMap = precomputedHeightMap ?? getCachedHeightMap(
      stlData as FinishSurfaceParallelCacheHost,
      stlData.positions,
      stlData.index,
      heightMapBbox,
      heightMapCellSize,
    )
    const slopeMask = buildSurfaceSlopeDomain(operation, baseHeightMap,
      (x, y) => safeToolTipZAt(x, y, baseHeightMap, tool), warnings, tool)
    const slopeDomain = slopeMask === null ? null
      : intersectSurfaceSlopeDomain(compositeAllowedForRegion ?? modelSilhouettePaths, slopeMask)
    if (slopeDomain !== null && slopeDomain.length === 0) {
      if (!warnings.some((warning) => warning.code === 'finishSlopeEmpty')) warnings.push({ code: 'finishSlopeEmpty' })
      return { moves: [], stepLevels: new Set() }
    }
    const safetyHeightMap = heightMapWithIntersectingAddTops(baseHeightMap, intersectingAdds)
    const linkInSlopeDomain = slopeDomain === null ? null : createSurfaceDomainLinkCheck(slopeDomain)
    const slopeSafeLink = linkInSlopeDomain === null ? undefined : (from: ToolpathPoint, to: ToolpathPoint): boolean => {
      if (!linkInSlopeDomain(from, to)) return false
      const steps = Math.max(1, Math.ceil(Math.hypot(to.x - from.x, to.y - from.y) / (heightMapCellSize / 2)))
      for (let sample = 0; sample <= steps; sample += 1) {
        const t = sample / steps
        const required = safeToolTipZAt(from.x + (to.x - from.x) * t, from.y + (to.y - from.y) * t, safetyHeightMap, tool)
        if (from.z + (to.z - from.z) * t + waterlineLengthEpsilon < required) return false
      }
      return true
    }
    const shouldProjectToTargetContact = radialLeave <= 1e-9
      && operation.stockToLeaveAxial <= 1e-9
    const exactSupport = buildWaterlineCutterSupport(
      stlData,
      baseHeightMap,
      tool,
      waterlineLengthEpsilon,
      shouldProjectToTargetContact,
    )
    const shankTracker = tool.taperedBall ? { hit: false } : undefined
    const targetToolTipZDirect = (x: number, y: number): number => {
      if (shankTracker) shankTracker.hit = false
      const mapped = safeToolTipZAt(x, y, baseHeightMap, tool, 0, shankTracker)
      const z = exactSupport ? exactSupport.tipZAt(x, y, mapped) : mapped
      if (exactSupport?.lastTipHitShank?.() || (shankTracker?.hit && z === mapped)) {
        shankClearanceHit = true
      }
      return z
    }
    const maxRelatedSubtractFloor = relatedSubtracts.length === 0
      ? Number.NEGATIVE_INFINITY
      : relatedSubtracts.reduce((m, s) => Math.max(m, s.bottomZ), effectiveBottom)
    const waterlineBaseOracle = tool.type !== 'tapered_ball_endmill' && shouldProjectToTargetContact && intersectingAdds.length === 0
      ? buildHeightMapCliffOracle({
          heightMap: baseHeightMap,
          tool,
          axialLeave: 0,
          smooth: false,
          includeRawTopZ: false,
          support: exactSupport,
          requireFiniteContactAlongChord: true,
          constantFloorMax: maxRelatedSubtractFloor,
          endpointsDominateTipZ: true,
        })
      : undefined
    const waterlineAddSafetyOracle = tool.type !== 'tapered_ball_endmill' && shouldProjectToTargetContact && intersectingAdds.length > 0
      ? buildHeightMapCliffOracle({
          heightMap: safetyHeightMap,
          tool,
          axialLeave: stepoverDistance * 0.5,
          smooth: false,
          includeRawTopZ: false,
          support: null,
          requireFiniteContactAlongChord: false,
          endpointsDominateTipZ: true,
        })
      : undefined
    const targetToolTipZCache = new Map<number | string, number>()
    const targetToolTipZAtPoint = (point: XYPoint): number => {
      const ix = Math.round(point.x * 1e6)
      const iy = Math.round(point.y * 1e6)
      const key: number | string = ix >= -33_554_432 && ix < 33_554_432 && iy >= -33_554_432 && iy < 33_554_432
        ? (ix + 33_554_432) * 67_108_864 + (iy + 33_554_432)
        : `${point.x.toFixed(6)},${point.y.toFixed(6)}`
      const cached = targetToolTipZCache.get(key)
      if (cached !== undefined) return cached
      const z = targetToolTipZDirect(point.x, point.y)
      if (targetToolTipZCache.size < 500_000) targetToolTipZCache.set(key, z)
      return z
    }
    const surfaceZAtPoint = (point: XYPoint): number => {
      const col = Math.floor((point.x - safetyHeightMap.originX) / safetyHeightMap.cellSize)
      const row = Math.floor((point.y - safetyHeightMap.originY) / safetyHeightMap.cellSize)
      if (
        col < 0
        || col >= safetyHeightMap.width
        || row < 0
        || row >= safetyHeightMap.height
      ) return Number.NEGATIVE_INFINITY
      return safetyHeightMap.data[row * safetyHeightMap.width + col]
    }
    const refinementEnabled = adaptiveRefinementEnabled && regionFeatures.length === 0
    const refinementPass: WaterlineRefinementPass = {
      dryRun: true,
      demandArea: 0,
      contourCache: new Map<string, ClipperPath[]>(),
      materialCache: new Map<string, ClipperPath[]>(),
    }
    const refinementReach = Math.hypot(
      heightMapBbox.maxX - heightMapBbox.minX,
      heightMapBbox.maxY - heightMapBbox.minY,
    )
    const bandRingLimit = (spacing: number): number => Math.max(1, Math.min(
      WATERLINE_PROJECTED_MAX_TOTAL_RINGS,
      userMaxRingsPerBand > 0 ? userMaxRingsPerBand : Math.ceil(refinementReach / spacing),
    ))
    const criticalFloorZKeys = new Set([...criticalFloorZs].map(waterlineZKey))
    const isCriticalFloorZ = (z: number): boolean => criticalFloorZKeys.has(waterlineZKey(z))
    const buildRefinement = (
      spacing: number,
      activePass: WaterlineRefinementPass,
    ): ReturnType<typeof generateProjectedWaterlineLevels> => generateProjectedWaterlineLevels(
      projectedInputBuild,
      spacing,
      refinementGapThreshold,
      bandRingLimit(spacing),
      waterlineLengthEpsilon,
      intersectingAdds,
      toolOffset,
      tipStepdownDistance,
      projectedSliceAtZ,
      isCriticalFloorZ,
      shouldProjectToTargetContact,
      sliceBudget,
      activePass,
      tool.taperedBall
        ? {
            profile: tool.taperedBall,
            radialLeave,
            envelopeEvaluator: projectedInputBuild.envelopeEvaluator,
          }
        : undefined,
      useWasm,
    )
    const refinementFootprintArea = heightMapFootprintArea(baseHeightMap)
    const refinementBudgetArea = WATERLINE_REFINEMENT_COVERAGE * refinementFootprintArea
    let effectiveStepover = stepoverDistance
    if (refinementEnabled && refinementBudgetArea > 0) {
      buildRefinement(stepoverDistance, refinementPass)
      if (sliceBudget.exceeded) return refuseMeshTooDense(sliceBudget, warnings)
      if (refinementPass.demandArea > refinementBudgetArea) {
        effectiveStepover = stepoverDistance * (refinementPass.demandArea / refinementBudgetArea)
      }
    }

    const continueAfterProjectedBuild = (
      projectedLevelBuild: ReturnType<typeof generateProjectedWaterlineLevels> | null,
    ): { moves: ToolpathMove[]; stepLevels: Set<number> } => {
      const coarseLevelsWithSuppressedCaps = projectedLevelBuild
        ? suppressProjectedCoarsePaths(
            coarseLevelBuild.levels,
            projectedLevelBuild.suppressedCoarsePaths,
            Math.max(waterlineLengthEpsilon, stepoverDistance * 0.25),
            waterlineLengthEpsilon,
            useWasm,
          )
        : coarseLevelBuild.levels
      const refinedLevelBuild = projectedLevelBuild
        ? {
            levels: [
              ...coarseLevelsWithSuppressedCaps,
              ...projectedLevelBuild.levels.filter((level) => level.source),
            ].sort((a, b) => b.z - a.z),
            sliceMaterialByZ: coarseLevelBuild.sliceMaterialByZ,
            metrics: projectedLevelBuild.metrics,
          }
        : {
            ...coarseLevelBuild,
            metrics: {
              insertedLevels: 0,
              maxObservedGap: 0,
              gapThreshold: refinementGapThreshold,
              microStepover: stepoverDistance,
              hitCap: false,
              hitPassLimit: false,
            },
          }
      if (sliceBudget.exceeded) return refuseMeshTooDense(sliceBudget, warnings)
      const waterlineLevels = refinedLevelBuild.levels.filter((level) => level.z >= stockFloor)
      const sliceMaterialByZ = refinedLevelBuild.sliceMaterialByZ

      if (effectiveStepover > stepoverDistance * (1 + 1e-9)) {
        warnings.push({
          code: 'waterlineRefinementCoarsened',
          params: {
            requested: stepoverDistance.toFixed(4),
            effective: effectiveStepover.toFixed(4),
          },
        })
      }
      if (refinedLevelBuild.metrics.hitCap) {
        warnings.push({
          code: 'waterlineRefinementTruncated',
          params: { rings: WATERLINE_PROJECTED_MAX_TOTAL_RINGS.toLocaleString() },
        })
      }

      if (operation.debugToolpath) {
        warnings.push({ code: 'debug', params: { text: `Debug: waterline refinement demand ` +
          `${refinementPass.demandArea.toFixed(2)} (${(refinementPass.demandArea / Math.max(refinementFootprintArea, 1e-9)).toFixed(2)}x footprint) ` +
          `against a budget of ${refinementBudgetArea.toFixed(2)} ` +
          `(${WATERLINE_REFINEMENT_COVERAGE}x a ${refinementFootprintArea.toFixed(2)} footprint), ` +
          `spacing ${stepoverDistance.toFixed(4)} -> ${effectiveStepover.toFixed(4)}` } })
        warnings.push({ code: 'debug', params: { text: `Debug: waterline densest slice ${sliceBudget.maxSlice} of a ` +
          `${sliceBudget.limit} vertex budget (${sliceBudget.spent} contour vertices over the whole operation) ` +
          `at a ${sliceDecimationTolerance.toFixed(6)} decimation tolerance` } })
        const metrics = refinedLevelBuild.metrics
        warnings.push({ code: 'debug', params: { text: `Debug: adaptive waterline inserted ${metrics.insertedLevels} projected rings (${coarseLevelBuild.levels.length} coarse levels → ${waterlineLevels.length} projected levels), ` +
          `maxGap=${metrics.maxObservedGap.toFixed(4)}, threshold=${metrics.gapThreshold.toFixed(4)}, spacing=${metrics.microStepover.toFixed(4)}` } })
        if (!adaptiveRefinementEnabled) {
          warnings.push({ code: 'debug', params: { text: 'Debug: adaptive waterline skipped because adaptive refinement is disabled' } })
        }
        if (regionFeatures.length > 0) {
          warnings.push({ code: 'debug', params: { text: 'Debug: adaptive waterline skipped because region-filtered waterline clipping must not emit boundary contours' } })
        }
        if (intersectingAdds.length > 0 && metrics.insertedLevels > 0) {
          warnings.push({ code: 'debug', params: { text: 'Debug: adaptive waterline projected bands were generated from mesh slices only; add-wall contours remain coarse' } })
        }
        if (metrics.hitCap || metrics.hitPassLimit) {
          warnings.push({ code: 'debug', params: { text: `Debug: adaptive waterline stopped before all gaps were accepted (${metrics.hitCap ? 'insert cap' : 'pass limit'})` } })
        }
      }

      return emitWaterlineColumns(
        project,
        operation,
        tool,
        waterlineLevels,
        sliceMaterialByZ,
        safeZ,
        effectiveBottom,
        modelTopZ,
        stockFloor,
        toolOffset,
        tipRadius,
        stepoverDistance,
        waterlineLengthEpsilon,
        radialLeave,
        heightMapCellSize,
        safetyHeightMap,
        modelSilhouettePaths,
        compositeAllowedForRegion,
        contourClipEnvelope,
        targetFeatureIds,
        intersectingAdds,
        relatedSubtracts,
        retainedCheck,
        machiningRegionAtZ,
        sliceMeshOnlyAtZ,
        shouldProjectToTargetContact,
        targetToolTipZAtPoint,
        surfaceZAtPoint,
        waterlineBaseOracle,
        waterlineAddSafetyOracle,
        slopeDomain,
        slopeSafeLink,
        direction,
        warnings,
        () => shankClearanceHit,
        useWasm,
      )
    }

    if (refinementEnabled && parallelContext?.surfaceBatchPool) {
      return generateProjectedWaterlineLevelsAsync(
        parallelContext.surfaceBatchPool,
        projectedInputBuild,
        effectiveStepover,
        refinementGapThreshold,
        bandRingLimit(effectiveStepover),
        waterlineLengthEpsilon,
        intersectingAdds,
        toolOffset,
        tipStepdownDistance,
        projectedSliceAtZ,
        isCriticalFloorZ,
        shouldProjectToTargetContact,
        sliceBudget,
        { ...refinementPass, dryRun: false, demandArea: 0 },
        tool.taperedBall
          ? {
              profile: tool.taperedBall,
              radialLeave,
              envelopeEvaluator: projectedInputBuild.envelopeEvaluator,
            }
          : undefined,
        useWasm,
      ).then((projectedLevelBuild) => continueAfterProjectedBuild(projectedLevelBuild))
    }

    const projectedLevelBuild = refinementEnabled
      ? buildRefinement(effectiveStepover, { ...refinementPass, dryRun: false, demandArea: 0 })
      : null
    return continueAfterProjectedBuild(projectedLevelBuild)
  }

  if (parallelContext?.surfaceBatchPool) {
    const pool = parallelContext.surfaceBatchPool
    const sortedCoarseZs = uniqueDescendingZLevels(effectiveStepLevels)
    const sliceSetup: WaterlineSliceWorkerSetup = {
      positions: stlData.positions,
      index: stlData.index,
      sliceDecimationTolerance,
      effectiveBottom,
      modelTopZ,
      sliceSampleEpsilon,
      sliceLimit: sliceBudget.limit,
      useWasm,
    }
    const runSliceBatchAsync = async (): Promise<{ moves: ToolpathMove[]; stepLevels: Set<number> }> => {
      if (sortedCoarseZs.length > 0) {
        const jobs: ComputeJob<WaterlineSliceWorkerJob>[] = sortedCoarseZs.map((z, idx) => ({
          jobIndex: idx,
          payload: { z },
        }))
        const results = await runSurfaceKernelBatch(
          pool,
          SURFACE_KERNEL_IDS.waterlineSlices,
          sliceSetup,
          jobs,
          createWaterlineSliceKernelInstance,
        )
        for (let i = 0; i < results.length; i += 1) {
          const r = results[i].payload
          if (sliceBudget.exceeded) break
          if (r.z <= meshTopZ + sliceSampleEpsilon) {
            chargeWaterlineSliceBudget(r.sliceVerts, sliceBudget, r.clampedZ)
          }
          if (!sliceBudget.exceeded) {
            restoreCurveChords(r.meshPaths, r.meshPathChords)
          }
          preSlicedMeshByKey.set(waterlineZKey(r.z), sliceBudget.exceeded ? [] : r.meshPaths)
          if (sliceBudget.exceeded) break
        }
      }
      if (sliceBudget.exceeded) return refuseMeshTooDense(sliceBudget, warnings)

      if (taperedBallCoarseConfig) {
        const tb = taperedBallCoarseConfig
        const dzEnv = Math.max(
          (tb.topZ - tb.bottomZ) / 48,
          Math.min(tb.profile.tipRadius * 0.5, tb.stepoverDistance),
        )
        if (!sliceBudget.exceeded && sliceBudget.maxSlice < 2000) {
          const envelopeZs = buildEnvelopeSliceZs(sortedCoarseZs, tb.bottomZ, tb.topZ, dzEnv)
          const missingZs = envelopeZs.filter((z) => !preSlicedMeshByKey.has(waterlineZKey(z)))
          if (missingZs.length > 0) {
            const envJobs: ComputeJob<WaterlineSliceWorkerJob>[] = missingZs.map((z, idx) => ({
              jobIndex: idx,
              payload: { z },
            }))
            const envResults = await runSurfaceKernelBatch(
              pool,
              SURFACE_KERNEL_IDS.waterlineSlices,
              sliceSetup,
              envJobs,
              createWaterlineSliceKernelInstance,
            )
            for (let i = 0; i < envResults.length; i += 1) {
              const r = envResults[i].payload
              if (sliceBudget.exceeded) break
              if (r.z <= meshTopZ + sliceSampleEpsilon) {
                chargeWaterlineSliceBudget(r.sliceVerts, sliceBudget, r.clampedZ)
              }
              if (!sliceBudget.exceeded) {
                restoreCurveChords(r.meshPaths, r.meshPathChords)
              }
              preSlicedMeshByKey.set(waterlineZKey(r.z), sliceBudget.exceeded ? [] : r.meshPaths)
              if (sliceBudget.exceeded) break
            }
          }
        }
        if (sliceBudget.exceeded) return refuseMeshTooDense(sliceBudget, warnings)
        coarseLevelBuild = buildWaterlineLevels(effectiveStepLevels, sliceAtZ, toolOffset, sliceBudget, taperedBallCoarseConfig, useWasm)
        projectedInputBuild = intersectingAdds.length > 0
          ? buildWaterlineLevels(
              effectiveStepLevels,
              projectedSliceAtZ,
              toolOffset,
              sliceBudget,
              { ...taperedBallCoarseConfig, topZ: modelTopZ },
              useWasm,
            )
          : coarseLevelBuild
        return continueAfterCoarseLevels()
      }

      const buildShadowsAndOffsets = async (useAdds: boolean): Promise<WaterlineLevelBuild> => {
        const sliceMaterialByZ = new Map<number, ClipperPath[]>()
        let shadow: ClipperPath[] = []
        const shadowPerZ: ClipperPath[][] = []
        for (const z of sortedCoarseZs) {
          const meshSlice = preSlicedMeshByKey.get(waterlineZKey(z)) ?? []
          const slice = useAdds ? mergeAddPathsForZ(z, meshSlice) : meshSlice
          if (slice.length > 0) {
            shadow = shadow.length === 0 ? slice : waterlineUnion([...shadow, ...slice], useWasm)
          }
          sliceMaterialByZ.set(z, slice)
          shadowPerZ.push(shadow)
        }
        const offsetJobs: ComputeJob<WaterlineOffsetWorkerJob>[] = shadowPerZ.map((s, idx) => {
          const shadowChords = serializeCurveChords(s)
          return {
            jobIndex: idx,
            payload: {
              shadow: s,
              ...(shadowChords.length > 0 ? { shadowChords } : {}),
            },
          }
        })
        const offsetResults = await runSurfaceKernelBatch(
          pool,
          SURFACE_KERNEL_IDS.waterlineOffsets,
          { toolOffset, useWasm },
          offsetJobs,
          createWaterlineOffsetKernelInstance,
        )
        const levels: WaterlineLevel[] = sortedCoarseZs.map((z, idx) => {
          const res = offsetResults[idx].payload
          restoreCurveChords(res.contourPaths, res.contourChords)
          return {
            z,
            contourPaths: res.contourPaths,
          }
        })
        return { levels, sliceMaterialByZ }
      }

      coarseLevelBuild = await buildShadowsAndOffsets(true)
      projectedInputBuild = intersectingAdds.length > 0
        ? await buildShadowsAndOffsets(false)
        : coarseLevelBuild
      return continueAfterCoarseLevels()
    }
    return runSliceBatchAsync()
  }

  const serialCoarseZs = uniqueDescendingZLevels(effectiveStepLevels)
  const serialClampedZs: number[] = []
  for (let i = 0; i < serialCoarseZs.length; i += 1) {
    const clamped = clampWaterlineSliceZ(serialCoarseZs[i])
    if (clamped !== null) serialClampedZs.push(clamped)
  }
  if (taperedBallCoarseConfig) {
    const tb = taperedBallCoarseConfig
    const dzEnv = Math.max(
      (tb.topZ - tb.bottomZ) / 48,
      Math.min(tb.profile.tipRadius * 0.5, tb.stepoverDistance),
    )
    const envZs = buildEnvelopeSliceZs(serialCoarseZs, tb.bottomZ, tb.topZ, dzEnv)
    for (let i = 0; i < envZs.length; i += 1) {
      const clamped = clampWaterlineSliceZ(envZs[i])
      if (clamped !== null) serialClampedZs.push(clamped)
    }
  }
  if (serialClampedZs.length > 0) {
    sliceMeshAtLevelsBatch(sliceIndex, serialClampedZs)
  }

  coarseLevelBuild = buildWaterlineLevels(effectiveStepLevels, sliceAtZ, toolOffset, sliceBudget, taperedBallCoarseConfig, useWasm)
  projectedInputBuild = intersectingAdds.length > 0
    ? buildWaterlineLevels(
        effectiveStepLevels,
        projectedSliceAtZ,
        toolOffset,
        sliceBudget,
        taperedBallCoarseConfig ? { ...taperedBallCoarseConfig, topZ: modelTopZ } : undefined,
        useWasm,
      )
    : coarseLevelBuild
  return continueAfterCoarseLevels()
}

function emitWaterlineColumns(
  project: Project,
  operation: Operation,
  tool: NormalizedTool,
  waterlineLevels: WaterlineLevel[],
  sliceMaterialByZ: Map<number, ClipperPath[]>,
  safeZ: number,
  effectiveBottom: number,
  modelTopZ: number,
  stockFloor: number,
  toolOffset: number,
  tipRadius: number,
  stepoverDistance: number,
  waterlineLengthEpsilon: number,
  radialLeave: number,
  heightMapCellSize: number,
  safetyHeightMap: HeightMap,
  modelSilhouettePaths: ClipperPath[],
  compositeAllowedForRegion: ClipperPath[] | null,
  contourClipEnvelope: ClipperPath[] | null,
  targetFeatureIds: Set<string>,
  intersectingAdds: IntersectingAddFeature[],
  relatedSubtracts: RelatedSubtractFeature[],
  retainedCheck: RetainedMaterialCheck | null,
  machiningRegionAtZ: (z: number) => ClipperPath[] | null,
  sliceMeshOnlyAtZ: (z: number) => ClipperPath[],
  shouldProjectToTargetContact: boolean,
  targetToolTipZAtPoint: (point: XYPoint) => number,
  surfaceZAtPoint: (point: XYPoint) => number,
  waterlineBaseOracle: ReturnType<typeof buildHeightMapCliffOracle> | undefined,
  waterlineAddSafetyOracle: ReturnType<typeof buildHeightMapCliffOracle> | undefined,
  slopeDomain: ClipperPath[] | null,
  slopeSafeLink: ((from: ToolpathPoint, to: ToolpathPoint) => boolean) | undefined,
  direction: CutDirection,
  warnings: ToolpathWarning[],
  getShankClearanceHit: () => boolean,
  useWasm = true,
): { moves: ToolpathMove[]; stepLevels: Set<number> } {

  // Flatten waterlineLevels into individual closed-ring entries. Each level may
  // carry multiple disjoint paths (outer-wall + pocket-walls + island-walls);
  // we machine each column (cluster of rings sharing an XY locus) as a unit so
  // the tool finishes one feature before traveling to the next.
  interface RingEntry {
    z: number
    path: ClipperPath
    bbox: { minX: number; maxX: number; minY: number; maxY: number }
    projectZAtPoint?: (point: { x: number; y: number }) => number
    projectZMax?: number
    source?: string
  }
  const allRingEntries: RingEntry[] = []
  for (const level of waterlineLevels) {
    for (const path of level.contourPaths) {
      if (path.length < 3) continue
      let minX = Number.POSITIVE_INFINITY, maxX = Number.NEGATIVE_INFINITY
      let minY = Number.POSITIVE_INFINITY, maxY = Number.NEGATIVE_INFINITY
      for (const p of path) {
        if (p.X < minX) minX = p.X
        if (p.X > maxX) maxX = p.X
        if (p.Y < minY) minY = p.Y
        if (p.Y > maxY) maxY = p.Y
      }
      allRingEntries.push({
        z: level.z,
        path,
        bbox: { minX, maxX, minY, maxY },
        projectZAtPoint: level.projectZAtPoint,
        projectZMax: level.projectZMax,
        source: level.source,
      })
    }
  }

  // Cluster rings into columns by bounding-box IoU. Vertical-walled features
  // produce identical bboxes across Z (IoU=1); tapered features stay above the
  // 0.5 threshold for adjacent Z levels; an outer wall and a nested pocket
  // share no bbox area overlap proportional to their union, so they cluster
  // separately. Single-link clustering via union-find.
  const parent: number[] = allRingEntries.map((_, i) => i)
  const find = (i: number): number => {
    let root = i
    while (parent[root] !== root) root = parent[root]
    while (parent[i] !== root) {
      const next = parent[i]
      parent[i] = root
      i = next
    }
    return root
  }
  const unite = (i: number, j: number): void => {
    const ri = find(i)
    const rj = find(j)
    if (ri !== rj) parent[ri] = rj
  }
  const bboxIoU = (a: RingEntry['bbox'], b: RingEntry['bbox']): number => {
    const ix1 = Math.max(a.minX, b.minX)
    const ix2 = Math.min(a.maxX, b.maxX)
    const iy1 = Math.max(a.minY, b.minY)
    const iy2 = Math.min(a.maxY, b.maxY)
    if (ix2 <= ix1 || iy2 <= iy1) return 0
    const inter = (ix2 - ix1) * (iy2 - iy1)
    const aA = (a.maxX - a.minX) * (a.maxY - a.minY)
    const aB = (b.maxX - b.minX) * (b.maxY - b.minY)
    const denom = aA + aB - inter
    return denom > 0 ? inter / denom : 0
  }
  const CLUSTER_IOU_THRESHOLD = 0.5
  for (let i = 0; i < allRingEntries.length; i += 1) {
    for (let j = i + 1; j < allRingEntries.length; j += 1) {
      if (bboxIoU(allRingEntries[i].bbox, allRingEntries[j].bbox) >= CLUSTER_IOU_THRESHOLD) {
        unite(i, j)
      }
    }
  }
  const clusterMap = new Map<number, RingEntry[]>()
  for (let i = 0; i < allRingEntries.length; i += 1) {
    const root = find(i)
    let bucket = clusterMap.get(root)
    if (!bucket) {
      bucket = []
      clusterMap.set(root, bucket)
    }
    bucket.push(allRingEntries[i])
  }
  const uphillOrdered = isUphillFinishTool(tool)
  const clusters: RingEntry[][] = [...clusterMap.values()]
  for (const cluster of clusters) {
    const realWaterlines = cluster
      .filter((entry) => !entry.source)
      .sort((a, b) => (uphillOrdered ? a.z - b.z : b.z - a.z))
    const projectedFills = cluster
      .filter((entry) => entry.source)
      .sort((a, b) => a.z - b.z)
    cluster.splice(0, cluster.length, ...realWaterlines, ...projectedFills)
  }
  // A terminal cap can be much smaller than the surrounding rings and thus
  // form its own XY cluster. Keep every cluster with a real waterline ahead
  // of projected-only clusters so adaptive fill remains a finishing step.
  clusters.sort((a, b) => {
    const aProjectedOnly = a.every((entry) => Boolean(entry.source))
    const bProjectedOnly = b.every((entry) => Boolean(entry.source))
    const projectedDiff = Number(aProjectedOnly) - Number(bProjectedOnly)
    if (projectedDiff !== 0) return projectedDiff
    if (uphillOrdered) {
      return (a[0]?.z ?? 0) - (b[0]?.z ?? 0)
    }
    return 0
  })

  // Every ring of every level in one union: about a third of the operation on
  // LP-carved-top, and read only when a non-target add or model feature is
  // active. Built on first use, at most once (issue #926).
  let machiningEnvelopePaths: ClipperPath[] | null = null
  const machiningEnvelope = (): ClipperPath[] => {
    machiningEnvelopePaths ??= waterlineUnion(
      contourClipEnvelope
        ? waterlineIntersect(
            waterlineLevels.flatMap((level) => level.contourPaths),
            contourClipEnvelope,
            useWasm,
          )
        : waterlineLevels.flatMap((level) => level.contourPaths),
      useWasm,
    )
    return machiningEnvelopePaths
  }
  // Name the clamps that actually ate into this operation, the same way the 2D
  // generators do. Judged at the deepest level the rings reach, against the
  // silhouette they are cut from: a clamp above every ring blocks nothing.
  appendClampBlockedWarnings(
    warnings,
    clampsBlockingArea(project, modelSilhouettePaths, { z: effectiveBottom, expansion: toolOffset }),
  )

  const protectedPathsByZ = new Map<string, ClipperPath[]>()
  const protectedPathsAtZ = (z: number): ClipperPath[] => {
    const key = z.toFixed(6)
    const cached = protectedPathsByZ.get(key)
    if (cached) return cached

    const paths = buildProtectedFootprintPaths(project, {
      targetFeatureIds,
      z,
      featureExpansion: toolOffset,
      tabExpansion: tool.radius,
      clampExpansion: tool.radius,
      includeTabs: false,
      machiningEnvelopePaths: machiningEnvelope,
      // A neighbour stands in the way from its top down: only inside its own
      // span, a level below its bottom cut under it and the flutes cut up
      // into it (issue #934).
      protectBelowBottom: true,
    })
    protectedPathsByZ.set(key, paths)
    return paths
  }

  if (operation.debugToolpath) {
    warnings.push({ code: 'debug', params: { text: `Debug: ${waterlineLevels.length} waterline levels → ${allRingEntries.length} rings → ${clusters.length} columns` } })
  }

  const allMoves: ToolpathMove[] = []
  const allStepLevels = new Set<number>()
  let currentPosition: ToolpathPoint | null = null

  const depthWarning = checkMaxCutDepthWarning(tool, Math.abs(modelTopZ - effectiveBottom))
  if (depthWarning) warnings.push(depthWarning)
  const maxEntrySnapTolerance = Math.max(
    waterlineLengthEpsilon,
    Math.min(tool.radius * 0.25, convertLength(0.25, 'mm', project.meta.units)),
  )
  const entrySnapTolerance = Math.min(
    Math.max(waterlineLengthEpsilon, stepoverDistance * 0.5),
    maxEntrySnapTolerance,
  )
  const columnLinkDistance = Math.max(
    waterlineLengthEpsilon,
    Math.min(stepoverDistance * 1.5, tipRadius * 0.5),
  )

  // Intersecting-add proximity test for plunge safety. Build the union of
  // all intersecting-add footprints once, then for each ring entry test
  // whether the entry XY is close enough to the wedge wall that a same-XY
  // plunge from the previous ring would sweep the tool body through the
  // wedge material. When yes, force a retract+rapid+plunge from safeZ
  // instead of the direct plunge — `transitionToCutEntry` defaults to
  // direct plunge when distance ≤ XY_ALIGN_EPS, which is what causes the
  // wedge gouge on stacked rings along the wedge wall.
  //
  // The clearance threshold is `2 * toolRadius`: at the wedge wall the
  // tool body extends laterally by toolRadius and the wedge wall sits at
  // toolOffset (= toolRadius for radialLeave=0) from the tip, so any
  // plunge whose XY is within (toolRadius + wedge_offset) of the wedge
  // footprint risks the body sweeping wedge material. Using 2*toolRadius
  // is a safe upper bound that covers the common radialLeave=0 case.
  const intersectingAddUnion = intersectingAdds.length > 0
    ? waterlineUnion(intersectingAdds.flatMap((add) => add.paths), useWasm)
    : []
  const entryIsNearIntersectingAdd = intersectingAddUnion.length > 0
    ? (point: { x: number; y: number }): boolean => (
        distanceToClipperPathsBoundary(intersectingAddUnion, point) <= toolOffset + tool.radius + 1e-6
      )
    : (): boolean => false

  const remainingClusters: RingEntry[][] = [...clusters]

  while (remainingClusters.length > 0) {
    // Pick the column whose top ring's first vertex is nearest to current
    // position. With no current position yet, the input order is kept.
    let chosenIdx = 0
    if (currentPosition) {
      let bestDistSq = Number.POSITIVE_INFINITY
      for (let ci = 0; ci < remainingClusters.length; ci += 1) {
        const top = remainingClusters[ci][0]
        const p = top.path[0]
        const x = p.X / DEFAULT_CLIPPER_SCALE
        const y = p.Y / DEFAULT_CLIPPER_SCALE
        const dx = x - currentPosition.x
        const dy = y - currentPosition.y
        const d2 = dx * dx + dy * dy
        if (d2 < bestDistSq) {
          bestDistSq = d2
          chosenIdx = ci
        }
      }
    }
    const cluster = remainingClusters.splice(chosenIdx, 1)[0]

    // Walk this column with real waterline boundaries first, followed by
    // generated projected fill rings. Each ring's start is rotated to the
    // vertex closest to the previous ring's end so nearby column transitions
    // can reuse XY instead of retracting to safe Z.
    let previousRingHadCut = false
    for (const ringEntry of cluster) {
      let emittedRingCut = false
      const protectionQueryZ = ringEntry.z
      const protectedAtLevel = protectedPathsAtZ(protectionQueryZ)
      // Pre-generation region mask: clip the closed contour ring to keep
      // only the parts inside the composite allowed area.
      const regionClipped = compositeAllowedForRegion
        ? clipContourBoundariesToRegion([ringEntry.path], compositeAllowedForRegion)
        : { paths: [ringEntry.path], closed: [true] }
      if (regionClipped.paths.length === 0) {
        previousRingHadCut = false
        continue
      }
      const envelopeClippedRaw = contourClipEnvelope
        ? clipContourBoundariesToRegion(regionClipped.paths, contourClipEnvelope)
        : regionClipped
      const envelopeClipped = contourClipEnvelope
        ? trimOpenContourCaps(
            envelopeClippedRaw.paths,
            envelopeClippedRaw.closed,
            ringEntry.projectZAtPoint ? Math.max(toolOffset * 2, stepoverDistance * 4) : toolOffset * 2,
          )
        : envelopeClippedRaw
      if (envelopeClipped.paths.length === 0) {
        previousRingHadCut = false
        continue
      }

      // Additionally clip to the containing-subtract pocket active at this
      // ring's z. For stepped-pocket setups (old-man-in-box.camj), at z
      // below a shallower subtract's floor only the deeper subtract is
      // open; the shallower step area still has stock material at z and a
      // ring there would gouge through the step.
      const activeMachiningRegion = machiningRegionAtZ(protectionQueryZ)
      const machiningClipped = activeMachiningRegion
        ? clipContourBoundariesToRegion(envelopeClipped.paths, activeMachiningRegion)
        : envelopeClipped
      if (machiningClipped.paths.length === 0) {
        previousRingHadCut = false
        continue
      }
      const machiningClippedTrimmed = activeMachiningRegion
        ? trimOpenContourCaps(
            machiningClipped.paths,
            machiningClipped.closed,
            ringEntry.projectZAtPoint ? Math.max(toolOffset * 2, stepoverDistance * 4) : toolOffset * 2,
          )
        : machiningClipped
      if (machiningClippedTrimmed.paths.length === 0) {
        previousRingHadCut = false
        continue
      }
      // Clip the contour boundary (treated as a polyline) against protected
      // regions. Where a contour passes through an add-feature / clamp / tab,
      // the resulting OPEN polyline segments break around the protected region
      // — the tool then traces each segment with a retract between them, never
      // dipping into protected material and never chord-cutting across it.
      const protectedClipped = protectedAtLevel.length > 0
        ? clipContourBoundariesAgainstRegion(
            machiningClippedTrimmed.paths,
            protectedAtLevel,
            machiningClippedTrimmed.closed,
          )
        : machiningClippedTrimmed

      // Clip last, preserving open flags through all existing protection.
      const { paths: clippedPaths, closed: pathClosed } = slopeDomain === null ? protectedClipped
        : clipContourBoundariesByRegion(protectedClipped.paths, slopeDomain, protectedClipped.closed, true)
      if (clippedPaths.length === 0) {
        previousRingHadCut = false
        continue
      }

      const pointContours = clipperPathsToPointContoursForWaterline(clippedPaths)

      // Geometrically classify each contour as tool-inside vs tool-outside.
      // Sample a point on each contour and offset it slightly toward the
      // ring's centroid (so we land inside the ring's enclosed area), then
      // test that point against the slice material at this Z. Inside material
      // → ring is around a bump / outer wall (tool-outside). Outside material
      // → ring is inside a pocket cavity (tool-inside). Robust to whatever
      // Clipper does to ring winding through union/offset/open-difference.
      const sliceMaterial = sliceMaterialByZ.get(ringEntry.z) ?? []
      // Source ring winding (pre-clip) — still useful as a fallback hint for
      // open polylines whose post-clip signed area is ambiguous.
      const sourceClockwise = isClockwise(
        ringEntry.path.map((p) => ({ x: p.X / DEFAULT_CLIPPER_SCALE, y: p.Y / DEFAULT_CLIPPER_SCALE })),
      )
      const naturalIsClockwise = pointContours.map(() => sourceClockwise)
      const toolInsidePerContour = pointContours.map((c) => {
        if (sliceMaterial.length === 0 || c.length < 3) return false
        // Sample a grid of points across the ring's bbox; for each one that
        // sits INSIDE the ring (even-odd test on the contour itself), check
        // whether the slice has material at that point. Majority vote.
        // Centroids alone fail for an outer wall whose pocket hole happens to
        // sit at the geometric center — the centroid lands in the hole and
        // gets misclassified as a pocket.
        let minX = Number.POSITIVE_INFINITY, maxX = Number.NEGATIVE_INFINITY
        let minY = Number.POSITIVE_INFINITY, maxY = Number.NEGATIVE_INFINITY
        for (const p of c) {
          if (p.x < minX) minX = p.x
          if (p.x > maxX) maxX = p.x
          if (p.y < minY) minY = p.y
          if (p.y > maxY) maxY = p.y
        }
        const ringPath = c.map((p) => ({
          X: Math.round(p.x * DEFAULT_CLIPPER_SCALE),
          Y: Math.round(p.y * DEFAULT_CLIPPER_SCALE),
        }))
        const samples = 7
        let inMaterial = 0
        let inRing = 0
        for (let iy = 1; iy <= samples; iy += 1) {
          const ty = iy / (samples + 1)
          const sy = minY + (maxY - minY) * ty
          for (let ix = 1; ix <= samples; ix += 1) {
            const tx = ix / (samples + 1)
            const sx = minX + (maxX - minX) * tx
            if (!pointInClipperPaths([ringPath], { x: sx, y: sy })) continue
            inRing += 1
            if (pointInClipperPaths(sliceMaterial, { x: sx, y: sy })) inMaterial += 1
          }
        }
        if (inRing === 0) return false
        // Majority points inside the ring lie in material → ring encloses
        // material → tool runs OUTSIDE the material (around the bump/exterior)
        // → tool-inside = false. Majority in empty space → ring encloses a
        // cavity → tool-inside = true.
        return inMaterial * 2 < inRing
      })
      // Waterline rings carry mixed topology: outer rings around the model
      // exterior (tool outside the contour) and hole rings inside pockets
      // (tool inside the contour). The two roles require opposite windings
      // to honor the same climb/conventional setting — pass per-contour
      // topology so the helper picks the correct winding regardless of what
      // Clipper did to the ring's traversal direction during slicing /
      // offsetting / clipping.
      const directedContours = applyContourDirectionBySide(
        pointContours,
        direction,
        'tool-outside',
        pathClosed,
        naturalIsClockwise,
        toolInsidePerContour,
      )

      for (let i = 0; i < directedContours.length; i += 1) {
        let contour = directedContours[i]
        if (contour.length < 2) continue
        const isClosed = pathClosed[i] && contour.length >= 3

        if (isClosed && currentPosition) {
          contour = rotateContourToNearestEntry(contour, { x: currentPosition.x, y: currentPosition.y })
          if (slopeDomain === null && tool.type !== 'tapered_ball_endmill') {
            contour = snapClosedContourEntryToAnchor(contour, currentPosition, entrySnapTolerance)
          }
        }

        const meshBoundaryPaths = intersectingAdds.length > 0 ? sliceMeshOnlyAtZ(ringEntry.z) : []
        const meshBoundaryTolerance = Math.max(stepoverDistance * 1.5, tool.radius * 0.15, 1e-5)
        const isNearMeshBoundary = (point: XYPoint): boolean => {
          if (meshBoundaryPaths.length === 0) return false
          const distance = distanceToClipperPathsBoundary(meshBoundaryPaths, point)
          return Math.abs(distance - toolOffset) <= meshBoundaryTolerance
        }
        const projectedZAtPoint = (point: XYPoint): number =>
          Math.max(stockFloor, ringEntry.projectZAtPoint?.(point) ?? ringEntry.z)
        // A ball endmill offset horizontally by its full radius must run below
        // the original mesh-slice Z on a slope. Project zero-stock Waterline
        // rings onto the same swept-cutter contact surface used by Parallel;
        // otherwise the remaining material equals the slope-induced height
        // change across one tool radius.
        const shouldProjectRingToTargetContact = shouldProjectToTargetContact
          && (intersectingAdds.length === 0 || ringEntry.source === 'projectedCap')
        // Height-map cells can miss a surface that is exactly tangent to the
        // cutter footprint at a vertical wall. A ball cannot side-contact the
        // nominal slice below sliceZ - radius, so keep that geometric lower
        // bound as the boundary fallback.
        const ringSideFloorZ = tool.type === 'ball_endmill'
          ? ringEntry.z - tool.radius
          : tool.taperedBall
            ? ringEntry.z
            : Number.NEGATIVE_INFINITY
        const ringConstMinZ = Math.max(stockFloor, effectiveBottom, ringSideFloorZ)
        const hasRelatedSubtracts = relatedSubtracts.length > 0
        const zAtPoint = shouldProjectRingToTargetContact
          ? hasRelatedSubtracts
            ? (point: XYPoint): number => {
                const contactZ = targetToolTipZAtPoint(point)
                const projectedZ = Number.isFinite(contactZ) ? contactZ : projectedZAtPoint(point)
                const pocketFloorZ = safeSubtractBottomZAtPoint(relatedSubtracts, point)
                  ?? effectiveBottom
                const minimumZ = Math.max(stockFloor, pocketFloorZ, ringSideFloorZ)
                return Math.max(projectedZ, minimumZ)
              }
            : (point: XYPoint): number => {
                const contactZ = targetToolTipZAtPoint(point)
                const projectedZ = Number.isFinite(contactZ) ? contactZ : projectedZAtPoint(point)
                return projectedZ > ringConstMinZ ? projectedZ : ringConstMinZ
              }
          : projectedZAtPoint
        const shouldLiftForMeshSafety = !shouldProjectRingToTargetContact
          && (intersectingAdds.length > 0 || Boolean(ringEntry.projectZAtPoint))
        const liftedZAtPoint = shouldLiftForMeshSafety
          ? (point: XYPoint): number => {
              const baseZ = zAtPoint(point)
              if (
                intersectingAdds.length > 0
                && !ringEntry.projectZAtPoint
                && isNearMeshBoundary(point)
              ) return baseZ
              const safeMeshZ = intersectingAdds.length > 0
                ? safeToolTipZAt(point.x, point.y, safetyHeightMap, tool)
                : surfaceZAtPoint(point)
              if (!Number.isFinite(safeMeshZ)) return baseZ
              const intersectingAddClearance = intersectingAdds.length > 0 && !isNearMeshBoundary(point)
                ? stepoverDistance * 0.5
                : 0
              return Math.max(baseZ, safeMeshZ + intersectingAddClearance)
            }
          : zAtPoint
        if (ringEntry.projectZAtPoint) {
          if (!shouldProjectToTargetContact) {
            contour = densifyContour(contour, stepoverDistance / 2, waterlineLengthEpsilon, isClosed)
          }
          if (!isClosed && contourPolylineLength(contour, false) <= Math.max(toolOffset * 2, stepoverDistance * 2)) {
            continue
          }
        }
        const safeRuns = intersectingAdds.length > 0
          ? splitContourByTargetMeshSafety(
              contour,
              isClosed,
              zAtPoint,
              safetyHeightMap,
              tool,
              Math.max(1e-5, Math.min(stepoverDistance / 2, tipRadius / 4)),
              waterlineLengthEpsilon,
              meshBoundaryPaths,
              toolOffset,
              meshBoundaryTolerance,
            )
          : [{ contour, closed: isClosed }]
        // Nothing upstream of here knows about retained 2.5D material: a
        // containing add is excluded from `intersectingAdds` and skipped by the
        // protected-footprint builder, so a ring runs straight through a plate
        // or into a pocket wall. Break each run wherever the cutter body, at the
        // Z actually emitted, would enter retained material (issue #773) — the
        // projected Z, since a projected ring runs up to a tool radius below its
        // slice. A clear run is passed through as is.
        const emitsProjectedZ = shouldProjectToTargetContact
          || intersectingAdds.length > 0
          || Boolean(ringEntry.projectZAtPoint)
        const emittedZAtPoint = emitsProjectedZ ? liftedZAtPoint : (): number => ringEntry.z
        const check = retainedCheck
        const clearRuns = check === null
          ? safeRuns
          : safeRuns.flatMap((run) => check
            .splitPolyline(run.contour, run.closed, emittedZAtPoint, (x, y) => ({ x, y }), emittedZAtPoint)
            .map((piece) => ({ contour: piece.points, closed: piece.closed })))

        const minOpenRunLength = tool.taperedBall
          ? Math.max((tipRadius + radialLeave) * 0.5, stepoverDistance)
          : Math.max(toolOffset * 0.5, stepoverDistance)
        let canLinkFromPreviousRing = previousRingHadCut && protectedAtLevel.length === 0
        for (const safeRun of clearRuns) {
          if (safeRun.contour.length < 2) continue
          if (!safeRun.closed && contourPolylineLength(safeRun.contour, false) <= minOpenRunLength) {
            continue
          }
          if (
            shouldLiftForMeshSafety
            && ringEntry.projectZAtPoint
            && safeRun.contour.every((point) => (
              liftedZAtPoint(point) > zAtPoint(point) + waterlineLengthEpsilon
            ))
          ) {
            continue
          }
          const entry = safeRun.closed
            ? projectedContourStartPoint(safeRun.contour, liftedZAtPoint)
            : { ...safeRun.contour[0], z: liftedZAtPoint(safeRun.contour[0]) }
          // If the entry sits within the tool body's lateral reach of an
          // intersecting-add wall, force a retract first. Otherwise
          // transitionToCutEntry's same-XY shortcut would plunge straight
          // down at the wedge wall and the tool body's lateral extent sweeps
          // straight through the wedge material above the current tip z.
          // The retract path (rapid up to safeZ + lateral rapid + plunge)
          // performs the descent away from the wedge instead.
          if (
            currentPosition
            && currentPosition.z < safeZ - 1e-9
            && entryIsNearIntersectingAdd(entry)
          ) {
            currentPosition = retractToSafe(allMoves, currentPosition, safeZ)
          }
          if (currentPosition && slopeSafeLink && currentPosition.z < safeZ && !slopeSafeLink(currentPosition, entry)) {
            currentPosition = retractToSafe(allMoves, currentPosition, safeZ)
          }
          // A column link stays down and is otherwise only checked on a slope
          // mask, so a link between two runs broken around a pocket wall would
          // cut straight back through it (issue #773).
          if (
            check !== null
            && currentPosition
            && currentPosition.z < safeZ - 1e-9
            && !check.segmentIsClear(currentPosition, entry)
          ) {
            currentPosition = retractToSafe(allMoves, currentPosition, safeZ)
          }
          const moveCountBeforeTransition = allMoves.length
          currentPosition = transitionToCutEntry(
            allMoves,
            currentPosition,
            entry,
            safeZ,
            canLinkFromPreviousRing ? columnLinkDistance : 0,
            slopeSafeLink,
          )
          const transitionMove = allMoves[moveCountBeforeTransition]
          if (transitionMove?.kind === 'cut' && ringEntry.source) {
            transitionMove.source = ringEntry.source
          }
          canLinkFromPreviousRing = false
          const ringCliffOracle = shouldProjectRingToTargetContact
            ? waterlineBaseOracle
            : !ringEntry.projectZAtPoint && waterlineAddSafetyOracle
              ? waterlineAddSafetyOracle
              : undefined
          const uncachedRingRequiredZ = shouldProjectRingToTargetContact && !shouldLiftForMeshSafety
            ? (x: number, y: number): number => {
                const contactZ = targetToolTipZAtPoint({ x, y })
                const projectedZ = Number.isFinite(contactZ) ? contactZ : projectedZAtPoint({ x, y })
                if (!hasRelatedSubtracts) {
                  return projectedZ > ringConstMinZ ? projectedZ : ringConstMinZ
                }
                const pocketFloorZ = safeSubtractBottomZAtPoint(relatedSubtracts, { x, y }) ?? effectiveBottom
                return Math.max(projectedZ, stockFloor, pocketFloorZ, ringSideFloorZ)
              }
            : undefined
          const cutMovesForContour = shouldProjectToTargetContact
            || intersectingAdds.length > 0
            || ringEntry.projectZAtPoint
            ? toProjectedCutMoves(
                safeRun.contour,
                safeRun.closed,
                liftedZAtPoint,
                heightMapCellSize,
                ringEntry.source,
                ringCliffOracle,
                Math.max(stockFloor, ringEntry.projectZMax ?? ringEntry.z),
                uncachedRingRequiredZ,
              )
            : safeRun.closed
              ? toClosedCutMoves(safeRun.contour, ringEntry.z)
              : toOpenCutMoves(safeRun.contour, ringEntry.z)
          // Approximate simplification could shortcut across a slope-mask corner.
          const simplified = slopeDomain === null ? simplifyContiguousCutMoves(cutMovesForContour) : cutMovesForContour
          appendAll(allMoves, simplified)
          for (const move of simplified) {
            allStepLevels.add(move.from.z)
            allStepLevels.add(move.to.z)
          }
          currentPosition = simplified.at(-1)?.to ?? entry
          emittedRingCut = emittedRingCut || simplified.length > 0
        }
      }
      previousRingHadCut = emittedRingCut
    }
  }

  if (operation.debugToolpath) {
    warnings.push({ code: 'debug', params: { text: `Debug: waterline machining envelope ${machiningEnvelopePaths === null ? 'not built' : 'built'}` } })
  }

  const finalStepLevels = new Set<number>()
  for (const move of allMoves) {
    if (move.kind !== 'cut') continue
    finalStepLevels.add(move.from.z)
    finalStepLevels.add(move.to.z)
  }

  if (getShankClearanceHit()) {
    warnings.push({ code: 'taperedBallShankClearance' })
  }

  return {
    moves: allMoves,
    stepLevels: finalStepLevels.size > 0 ? finalStepLevels : allStepLevels,
  }
}
