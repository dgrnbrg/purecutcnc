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
import type { ComputeJob, ComputeKernelInstance } from '../computePool/protocol'
import { buildExactCutterSupport, hasCachedExactCutterSupport } from './exactCutterSupport'
import {
  queryHeightMapTopZ,
  safeToolTipZAt,
  type HeightMap,
} from './finishSurfaceParallel'
import { DEFAULT_CLIPPER_SCALE, fromClipperPath } from './geometry'
import {
  intersectClipperPaths,
  safeSubtractBottomZAtPoint,
  tabTopZAtPoint,
  unionClipperPaths,
  type buildExpandedTabFootprints,
} from './modelProtection'
import { buildRetainedMaterialCheck, type RetainedMaterial, type RetainedMaterialCheck } from './retainedMaterial'
import { finishScallopSpacing, spacingToScallopHeight } from './scallopHeight'
import {
  SURFACE_KERNEL_IDS,
  runSurfaceKernelBatch,
  type SurfaceComputePoolProvider,
} from './surfaceParallelKernels'
import type { SurfaceInProcessStockMap } from './surfaceStockMap'
import {
  buildRestDropContextKey,
  planSurfaceRest3dPeel,
  registerPrecomputedSurfaceZForCellCutZ,
  type SurfaceRest3dPeelPlan,
} from './surfaceRest3dPeel'
import type { ClipperPath, NormalizedTool } from './types'

export interface PeelRegionRasterMask {
  readonly width: number
  readonly height: number
  readonly originX: number
  readonly originY: number
  readonly cellSize: number
  /** 0 = outside, 1 = strictly inside, 2 = boundary cell */
  readonly cellClass: Uint8Array
  /** Per-row sorted X-intervals `[x0_0, x1_0, ...]` for boundary-cell exact check */
  readonly rowIntervals: readonly Float64Array[]
}

export interface SurfaceRest3DPlan {
  readonly restRegions: Point[][]
  readonly maxResidualDepth: number
  readonly peelPassCount: number
  readonly autoBlendOverlap: number
}

export interface SurfaceRest3DPlanWithPaths extends SurfaceRest3DPlan {
  readonly restClipperPaths: ClipperPath[]
  readonly peelPlan?: SurfaceRest3dPeelPlan
  readonly rasterMask?: PeelRegionRasterMask
  readonly cellCutZ?: Float64Array
  readonly cellSurfaceZ?: Float64Array
}

export type RestExpandedTabFootprint = ReturnType<typeof buildExpandedTabFootprints>[number]

export interface RestFloorConstraintContext {
  readonly stockFloor: number
  readonly effectiveBottom: number
  readonly tabFootprints: readonly RestExpandedTabFootprint[]
  readonly relatedSubtracts: readonly {
    readonly paths: ClipperPath[]
    readonly bottomZ: number
    readonly clearancePaths?: ClipperPath[]
  }[]
}

export interface RestRetainedBand {
  readonly bottomZ: number
  readonly topZ: number
  readonly paths: ClipperPath[]
}

export interface RestPlanDropSetup {
  readonly heightMap: HeightMap
  readonly positions: Float32Array
  readonly index: Uint32Array
  readonly tool: NormalizedTool
  readonly axialLeave: number
  readonly floor: RestFloorConstraintContext
  readonly retainedBands: readonly RestRetainedBand[] | null
}

export type RestPlanDropJob =
  | {
      readonly mode?: 'planDrops'
      /** Flat array of `(row, col)` pairs `[row0, col0, row1, col1, ...]` */
      readonly cellCoords: Int32Array
      /** Optional per-cell upper bound `stockZ - restMinResidual`; cells with `mapped + axialLeave >= skipAboveCutZ[i]` cannot enter `rawMask` and skip exact mesh drop. */
      readonly skipAboveCutZ?: Float32Array
    }
  | {
      readonly mode: 'liftEndpoints'
      readonly xs: Float64Array
      readonly ys: Float64Array
      readonly atLeasts: Float64Array
    }

export type RestPlanDropResult =
  | {
      readonly mode?: 'planDrops'
      readonly cutZs: Float64Array
      readonly surfaceZs: Float64Array
      readonly skippedExact?: Uint8Array
    }
  | {
      readonly mode: 'liftEndpoints'
      readonly tipZs: Float64Array
    }

export interface PlanSurfaceRest3DAsyncOptions {
  readonly surfaceBatchPool?: SurfaceComputePoolProvider
  readonly surfaceMesh?: { readonly positions: Float32Array; readonly index: Uint32Array }
  readonly axialLeave?: number
  readonly floor?: RestFloorConstraintContext
  readonly retainedBands?: readonly RestRetainedBand[] | null
  readonly contextKey?: string
  readonly signal?: AbortSignal
}

export interface AutoBlendOverlapParams {
  readonly prevTipRadius: number
  readonly detailTipRadius: number
  readonly detailMaxStepover: number
  readonly effectiveScallopHeight: number
  readonly cellSize: number
  readonly units: Units
}

export interface AutoBlendOverlapMetrics {
  readonly restMinResidual: number
  readonly wedgeWidth: number
  readonly autoBlendOverlap: number
}

export interface PlanSurfaceRest3DParams {
  readonly heightMap: HeightMap
  readonly stockMap: SurfaceInProcessStockMap
  readonly detailTool: NormalizedTool
  readonly prevToolTipRadius: number
  readonly operation: Operation
  readonly units: Units
  readonly machinableDomain: ClipperPath[]
  readonly finalCutZAt: (x: number, y: number) => number
  readonly prevOperation?: Operation
  readonly prevTool?: NormalizedTool
  readonly effectiveScallopHeight?: number
  readonly minCutZAtPoint?: (point: Point) => number
}

const MIN_RESIDUAL_MM = 0.05

export function operationEffectiveScallopHeight(
  operation: Pick<Operation, 'stepover' | 'finishScallopHeight'>,
  tool: NormalizedTool,
): number {
  if (tool.type !== 'ball_endmill' && tool.type !== 'tapered_ball_endmill') return 0
  const tipRadius = effectiveToolTipRadius(tool)
  if (!(tipRadius > 0)) return 0
  if (operation.finishScallopHeight !== undefined && operation.finishScallopHeight > 0) {
    return operation.finishScallopHeight
  }
  return spacingToScallopHeight(tipRadius, Math.max(0, operation.stepover) * tipRadius * 2) ?? 0
}

export function computeAutoBlendOverlap(params: AutoBlendOverlapParams): AutoBlendOverlapMetrics {
  const {
    prevTipRadius,
    detailTipRadius,
    detailMaxStepover,
    effectiveScallopHeight,
    cellSize,
    units,
  } = params
  const minFloor = units === 'inch' ? MIN_RESIDUAL_MM / 25.4 : MIN_RESIDUAL_MM
  const restMinResidual = Math.max(2 * Math.max(0, effectiveScallopHeight), minFloor)
  const wedgeWidth = Math.sqrt(Math.max(0, 2 * Math.max(0, prevTipRadius) * restMinResidual))
  const rawOverlap = Math.max(1.5 * detailTipRadius, 2.0 * detailMaxStepover, 0.5 * wedgeWidth)
  const minOverlap = 2.0 * cellSize
  const autoBlendOverlap = Math.min(prevTipRadius, Math.max(minOverlap, rawOverlap))
  return { restMinResidual, wedgeWidth, autoBlendOverlap }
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

function markDomainMask(
  mask: Uint8Array,
  width: number,
  height: number,
  originX: number,
  originY: number,
  cellSize: number,
  domain: ClipperPath[],
): void {
  for (let row = 0; row < height; row += 1) {
    const y = originY + (row + 0.5) * cellSize
    const intersections = rowIntersections(domain, y)
    const rowBase = row * width
    for (let index = 0; index + 1 < intersections.length; index += 2) {
      const first = Math.max(0, Math.ceil((intersections[index] - originX) / cellSize - 0.5))
      const last = Math.min(
        width - 1,
        Math.floor((intersections[index + 1] - originX) / cellSize - 0.5),
      )
      for (let col = first; col <= last; col += 1) {
        mask[rowBase + col] = 1
      }
    }
  }
}

/** 1-cell morphological opening (3x3 erosion followed by 3x3 dilation). */
function morphologicalOpen1Cell(mask: Uint8Array, width: number, height: number): Uint8Array {
  const eroded = new Uint8Array(width * height)
  for (let row = 1; row < height - 1; row += 1) {
    const rowBase = row * width
    const prevBase = rowBase - width
    const nextBase = rowBase + width
    for (let col = 1; col < width - 1; col += 1) {
      if (
        mask[prevBase + col - 1] === 1
        && mask[prevBase + col] === 1
        && mask[prevBase + col + 1] === 1
        && mask[rowBase + col - 1] === 1
        && mask[rowBase + col] === 1
        && mask[rowBase + col + 1] === 1
        && mask[nextBase + col - 1] === 1
        && mask[nextBase + col] === 1
        && mask[nextBase + col + 1] === 1
      ) {
        eroded[rowBase + col] = 1
      }
    }
  }

  const opened = new Uint8Array(width * height)
  for (let row = 1; row < height - 1; row += 1) {
    const rowBase = row * width
    const prevBase = rowBase - width
    const nextBase = rowBase + width
    for (let col = 1; col < width - 1; col += 1) {
      if (eroded[rowBase + col] === 0) continue
      opened[prevBase + col - 1] = 1
      opened[prevBase + col] = 1
      opened[prevBase + col + 1] = 1
      opened[rowBase + col - 1] = 1
      opened[rowBase + col] = 1
      opened[rowBase + col + 1] = 1
      opened[nextBase + col - 1] = 1
      opened[nextBase + col] = 1
      opened[nextBase + col + 1] = 1
    }
  }
  return opened
}

/** Exact Euclidean disk dilation by `radiusCells` in O(width * height) via 2-pass 1D EDT. */
function dilateMaskByRadiusCells(
  mask: Uint8Array,
  width: number,
  height: number,
  radiusCells: number,
): Uint8Array {
  const dilated = new Uint8Array(width * height)
  if (!(radiusCells > 0)) {
    dilated.set(mask)
    return dilated
  }

  const infDist = width + height + 1
  const colSq = new Float64Array(width * height)
  const colDist = new Float64Array(height)

  for (let col = 0; col < width; col += 1) {
    let d = infDist
    for (let row = 0; row < height; row += 1) {
      if (mask[row * width + col] === 1) d = 0
      else if (d < infDist) d += 1
      colDist[row] = d
    }
    d = infDist
    for (let row = height - 1; row >= 0; row -= 1) {
      if (d < infDist) d += 1
      const best = Math.min(colDist[row], d)
      d = best
      colSq[row * width + col] = best * best
    }
  }

  const thresholdSq = radiusCells * radiusCells + 1e-9
  const v = new Int32Array(width)
  const z = new Float64Array(width + 1)

  for (let row = 0; row < height; row += 1) {
    const rowOff = row * width
    let k = 0
    v[0] = 0
    z[0] = Number.NEGATIVE_INFINITY
    z[1] = Number.POSITIVE_INFINITY

    for (let q = 1; q < width; q += 1) {
      const fq = colSq[rowOff + q]
      let s = ((fq + q * q) - (colSq[rowOff + v[k]] + v[k] * v[k])) / (2 * (q - v[k]))
      while (s <= z[k]) {
        k -= 1
        s = ((fq + q * q) - (colSq[rowOff + v[k]] + v[k] * v[k])) / (2 * (q - v[k]))
      }
      k += 1
      v[k] = q
      z[k] = s
      z[k + 1] = Number.POSITIVE_INFINITY
    }

    k = 0
    for (let q = 0; q < width; q += 1) {
      while (z[k + 1] < q) k += 1
      const dx = q - v[k]
      const distSq = dx * dx + colSq[rowOff + v[k]]
      if (distSq <= thresholdSq) {
        dilated[rowOff + q] = 1
      }
    }
  }

  return dilated
}

function maskToClipperPaths(
  mask: Uint8Array,
  width: number,
  height: number,
  originX: number,
  originY: number,
  cellSize: number,
): ClipperPath[] {
  const rectangles: ClipperPath[] = []
  let previous = new Map<string, ClipperPath>()
  const sx = (col: number): number => Math.round((originX + col * cellSize) * DEFAULT_CLIPPER_SCALE)
  const sy = (row: number): number => Math.round((originY + row * cellSize) * DEFAULT_CLIPPER_SCALE)

  for (let row = 0; row < height; row += 1) {
    const rowBase = row * width
    const next = new Map<string, ClipperPath>()
    for (let col = 0; col < width;) {
      if (mask[rowBase + col] === 0) {
        col += 1
        continue
      }
      const start = col
      while (col < width && mask[rowBase + col] === 1) col += 1
      const key = `${start}:${col}`
      const prior = previous.get(key)
      if (prior) {
        prior[2].Y = sy(row + 1)
        prior[3].Y = sy(row + 1)
        next.set(key, prior)
      } else {
        const path: ClipperPath = [
          { X: sx(start), Y: sy(row) },
          { X: sx(col), Y: sy(row) },
          { X: sx(col), Y: sy(row + 1) },
          { X: sx(start), Y: sy(row + 1) },
        ]
        rectangles.push(path)
        next.set(key, path)
      }
    }
    previous = next
  }

  return unionClipperPaths(rectangles)
}

function pointInRowIntervals(x: number, intervals: Float64Array): boolean {
  const pairCount = intervals.length >>> 1
  if (pairCount === 0) return false
  let lo = 0
  let hi = pairCount - 1
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1
    const base = mid << 1
    if (x < intervals[base]) {
      hi = mid - 1
    } else if (x >= intervals[base + 1]) {
      lo = mid + 1
    } else {
      return true
    }
  }
  return false
}

/**
 * Build an O(1) 2-bit raster cell mask + per-row sorted X-intervals from closed
 * `regions` over `(width, height, originX, originY, cellSize)`.
 */
export function buildPeelRegionRasterMask(
  regions: readonly (readonly { readonly x: number; readonly y: number }[])[],
  width: number,
  height: number,
  originX: number,
  originY: number,
  cellSize: number,
): PeelRegionRasterMask {
  const w = Math.max(0, Math.floor(width))
  const h = Math.max(0, Math.floor(height))
  const cellClass = new Uint8Array(w * h)
  const rowIntervals: Float64Array[] = new Array<Float64Array>(h)

  if (w === 0 || h === 0 || !(cellSize > 0) || regions.length === 0) {
    const empty = new Float64Array(0)
    for (let r = 0; r < h; r += 1) rowIntervals[r] = empty
    return { width: w, height: h, originX, originY, cellSize, cellClass, rowIntervals }
  }

  // Build Y-bucketed non-horizontal edges for O(rows + E_span) scanline construction.
  const edgeAx: number[] = []
  const edgeAy: number[] = []
  const edgeBx: number[] = []
  const edgeBy: number[] = []
  const rowEdgeBuckets: number[][] = Array.from({ length: h }, () => [])

  for (const loop of regions) {
    const n = loop.length
    if (n < 3) continue
    for (let i = 0; i < n; i += 1) {
      const a = loop[i]
      const b = loop[(i + 1) % n]
      if (a.y === b.y) continue
      const yLo = a.y < b.y ? a.y : b.y
      const yHi = a.y > b.y ? a.y : b.y
      const r0 = Math.max(0, Math.floor((yLo - originY) / cellSize - 0.5))
      const r1 = Math.min(h - 1, Math.ceil((yHi - originY) / cellSize - 0.5))
      if (r0 > r1) continue
      const eIdx = edgeAx.length
      edgeAx.push(a.x)
      edgeAy.push(a.y)
      edgeBx.push(b.x)
      edgeBy.push(b.y)
      for (let r = r0; r <= r1; r += 1) {
        rowEdgeBuckets[r].push(eIdx)
      }
    }
  }

  const empty = new Float64Array(0)
  for (let row = 0; row < h; row += 1) {
    const bucket = rowEdgeBuckets[row]
    if (bucket.length === 0) {
      rowIntervals[row] = empty
      continue
    }
    const y = originY + (row + 0.5) * cellSize
    const xs: number[] = []
    for (let k = 0; k < bucket.length; k += 1) {
      const e = bucket[k]
      const ay = edgeAy[e]
      const by = edgeBy[e]
      const crosses = (ay <= y && by > y) || (by <= y && ay > y)
      if (!crosses) continue
      const t = (y - ay) / (by - ay)
      xs.push(edgeAx[e] + (edgeBx[e] - edgeAx[e]) * t)
    }
    if (xs.length < 2) {
      rowIntervals[row] = empty
      continue
    }
    xs.sort((l, r) => l - r)
    const evenCount = xs.length & ~1
    const intervals = new Float64Array(evenCount)
    for (let i = 0; i < evenCount; i += 1) {
      intervals[i] = xs[i]
    }
    rowIntervals[row] = intervals

    const rowBase = row * w
    for (let i = 0; i < evenCount; i += 2) {
      const first = Math.max(0, Math.ceil((intervals[i] - originX) / cellSize - 0.5))
      const last = Math.min(w - 1, Math.floor((intervals[i + 1] - originX) / cellSize - 0.5))
      for (let col = first; col <= last; col += 1) {
        cellClass[rowBase + col] = 1
      }
    }
  }

  // Mark every cell touched or closely grazed by any polygon edge as boundary (2).
  const markBox = (rLo: number, rHi: number, cLo: number, cHi: number): void => {
    const r0 = rLo < 0 ? 0 : rLo
    const r1 = rHi >= h ? h - 1 : rHi
    const c0 = cLo < 0 ? 0 : cLo
    const c1 = cHi >= w ? w - 1 : cHi
    for (let r = r0; r <= r1; r += 1) {
      const rowBase = r * w
      for (let c = c0; c <= c1; c += 1) {
        cellClass[rowBase + c] = 2
      }
    }
  }

  for (const loop of regions) {
    const n = loop.length
    if (n < 3) continue
    for (let i = 0; i < n; i += 1) {
      const a = loop[i]
      const b = loop[(i + 1) % n]
      const gx0 = (a.x - originX) / cellSize
      const gy0 = (a.y - originY) / cellSize
      const gx1 = (b.x - originX) / cellSize
      const gy1 = (b.y - originY) / cellSize
      if (Math.abs(a.y - b.y) <= 1e-12) {
        const minGx = gx0 < gx1 ? gx0 : gx1
        const maxGx = gx0 > gx1 ? gx0 : gx1
        markBox(Math.floor(gy0 - 0.25), Math.floor(gy0 + 0.25), Math.floor(minGx - 0.25), Math.floor(maxGx + 0.25))
      } else if (Math.abs(a.x - b.x) <= 1e-12) {
        const minGy = gy0 < gy1 ? gy0 : gy1
        const maxGy = gy0 > gy1 ? gy0 : gy1
        markBox(Math.floor(minGy - 0.25), Math.floor(maxGy + 0.25), Math.floor(gx0 - 0.25), Math.floor(gx0 + 0.25))
      } else {
        const steps = Math.max(1, Math.ceil(Math.hypot(gx1 - gx0, gy1 - gy0) * 4))
        for (let s = 0; s <= steps; s += 1) {
          const t = s / steps
          const gx = gx0 + (gx1 - gx0) * t
          const gy = gy0 + (gy1 - gy0) * t
          markBox(Math.floor(gy - 0.25), Math.floor(gy + 0.25), Math.floor(gx - 0.25), Math.floor(gx + 0.25))
        }
      }
    }
  }

  return { width: w, height: h, originX, originY, cellSize, cellClass, rowIntervals }
}

const RETAINED_BAND_Z_EPSILON = 1e-9
const UNMACHINABLE_SURFACE_EPSILON = 1e-6

function buildRestFloorPredicates(floor: RestFloorConstraintContext): {
  readonly minCutZAtPoint: (point: Point) => number
  readonly hasMachinableSurface: (point: Point, liftedSurfaceZ: number) => boolean
} {
  const tabs = floor.tabFootprints as RestExpandedTabFootprint[]
  const subtracts = floor.relatedSubtracts as Array<{
    paths: ClipperPath[]
    bottomZ: number
    clearancePaths?: ClipperPath[]
  }>
  const subtractFloorAtPoint = (point: Point): number =>
    Math.max(floor.stockFloor, safeSubtractBottomZAtPoint(subtracts, point) ?? floor.effectiveBottom)
  const minCutZAtPoint = (point: Point): number => {
    const baseFloor = subtractFloorAtPoint(point)
    const tabTop = tabTopZAtPoint(tabs, point)
    return tabTop !== null ? Math.max(baseFloor, tabTop) : baseFloor
  }
  const hasMachinableSurface = (point: Point, liftedSurfaceZ: number): boolean =>
    tabTopZAtPoint(tabs, point) !== null
    || liftedSurfaceZ >= subtractFloorAtPoint(point) - UNMACHINABLE_SURFACE_EPSILON
  return { minCutZAtPoint, hasMachinableSurface }
}

function reconstructRestRetainedCheck(
  bands: readonly RestRetainedBand[] | null | undefined,
  tool: NormalizedTool,
  axialLeave: number,
): RetainedMaterialCheck | null {
  if (!bands || bands.length === 0) return null
  const mutableBands = bands.map((band) => ({
    bottomZ: band.bottomZ,
    topZ: band.topZ,
    paths: band.paths,
  }))
  const byTop = [...mutableBands].sort((a, b) => b.topZ - a.topZ)
  const above: ClipperPath[][] = []
  let accumulated: ClipperPath[] = []
  for (const band of byTop) {
    const next: ClipperPath[] = []
    for (let i = 0; i < accumulated.length; i += 1) next.push(accumulated[i])
    for (let i = 0; i < band.paths.length; i += 1) next.push(band.paths[i])
    accumulated = unionClipperPaths(next)
    above.push(accumulated)
  }
  const material: RetainedMaterial = {
    bands: mutableBands,
    footprintAbove(z: number): ClipperPath[] {
      let count = 0
      while (count < byTop.length && byTop[count].topZ > z + RETAINED_BAND_Z_EPSILON) count += 1
      return count === 0 ? [] : above[count - 1]
    },
  }
  return buildRetainedMaterialCheck(material, tool, axialLeave)
}

export function createRestPlanDropKernelInstance(
  setup: RestPlanDropSetup,
): ComputeKernelInstance<RestPlanDropJob, RestPlanDropResult> {
  const { heightMap, positions, index, tool, axialLeave, floor, retainedBands } = setup
  const { originX, originY, cellSize } = heightMap
  const support = buildExactCutterSupport({ positions, index }, heightMap, tool)
  const floorPredicates = buildRestFloorPredicates(floor)
  const retainedCheck = reconstructRestRetainedCheck(retainedBands, tool, axialLeave)
  const minCutZWithRetained = (point: Point): number => {
    const base = floorPredicates.minCutZAtPoint(point)
    return retainedCheck ? Math.max(base, retainedCheck.requiredTipZ(point.x, point.y)) : base
  }

  let scratchCap = 0
  let batchIndices = new Int32Array(0)
  let batchXs = new Float64Array(0)
  let batchYs = new Float64Array(0)
  let batchMappeds = new Float64Array(0)

  return {
    run(jobs: readonly ComputeJob<RestPlanDropJob>[]) {
      return jobs.map((job) => {
        if (job.payload.mode === 'liftEndpoints') {
          const { xs, ys, atLeasts } = job.payload
          const count = xs.length
          let tipZs: Float64Array
          if (count === 0) {
            tipZs = new Float64Array(0)
          } else if (support?.tipZBatch) {
            const raw = support.tipZBatch(xs, ys, atLeasts).tipZs
            tipZs = new Float64Array(count)
            for (let i = 0; i < count; i += 1) {
              const v = raw[i]
              tipZs[i] = Number.isFinite(v) ? v : Number.NEGATIVE_INFINITY
            }
          } else if (support) {
            tipZs = new Float64Array(count)
            for (let i = 0; i < count; i += 1) {
              const v = support.tipZAt(xs[i], ys[i], atLeasts[i])
              tipZs[i] = Number.isFinite(v) ? v : Number.NEGATIVE_INFINITY
            }
          } else {
            tipZs = new Float64Array(count)
            for (let i = 0; i < count; i += 1) {
              const v = atLeasts[i]
              tipZs[i] = Number.isFinite(v) ? v : Number.NEGATIVE_INFINITY
            }
          }
          return {
            jobIndex: job.jobIndex,
            payload: { mode: 'liftEndpoints' as const, tipZs },
          }
        }

        const cellCoords = job.payload.cellCoords
        const skipAboveCutZ = job.payload.skipAboveCutZ
        const count = cellCoords.length >>> 1
        const cutZs = new Float64Array(count)
        cutZs.fill(Number.NEGATIVE_INFINITY)
        const surfaceZs = new Float64Array(count)
        surfaceZs.fill(Number.NEGATIVE_INFINITY)
        const skippedExact = skipAboveCutZ ? new Uint8Array(count) : undefined

        if (count > scratchCap) {
          scratchCap = Math.max(count, scratchCap * 2, 256)
          batchIndices = new Int32Array(scratchCap)
          batchXs = new Float64Array(scratchCap)
          batchYs = new Float64Array(scratchCap)
          batchMappeds = new Float64Array(scratchCap)
        }

        let activeCount = 0
        for (let i = 0; i < count; i += 1) {
          const row = cellCoords[i * 2]
          const col = cellCoords[i * 2 + 1]
          const cx = originX + (col + 0.5) * cellSize
          const cy = originY + (row + 0.5) * cellSize
          if (queryHeightMapTopZ(heightMap, cx, cy) === null) continue
          const mapped = safeToolTipZAt(cx, cy, heightMap, tool)
          if (skipAboveCutZ && skippedExact && Number.isFinite(mapped) && mapped + axialLeave >= skipAboveCutZ[i]) {
            skippedExact[i] = 1
            continue
          }
          batchIndices[activeCount] = i
          batchXs[activeCount] = cx
          batchYs[activeCount] = cy
          batchMappeds[activeCount] = mapped
          activeCount += 1
        }

        if (activeCount > 0) {
          if (support?.tipZBatch) {
            const batchRes = support.tipZBatch(
              batchXs.subarray(0, activeCount),
              batchYs.subarray(0, activeCount),
              batchMappeds.subarray(0, activeCount),
            )
            const tipZs = batchRes.tipZs
            for (let k = 0; k < activeCount; k += 1) {
              const surfaceZ = tipZs[k]
              if (!Number.isFinite(surfaceZ)) continue
              surfaceZs[batchIndices[k]] = surfaceZ
              const lifted = surfaceZ + axialLeave
              const pt = { x: batchXs[k], y: batchYs[k] }
              if (!floorPredicates.hasMachinableSurface(pt, lifted)) continue
              cutZs[batchIndices[k]] = Math.max(lifted, minCutZWithRetained(pt))
            }
          } else {
            for (let k = 0; k < activeCount; k += 1) {
              const cx = batchXs[k]
              const cy = batchYs[k]
              const mapped = batchMappeds[k]
              const surfaceZ = support ? support.tipZAt(cx, cy, mapped) : mapped
              if (!Number.isFinite(surfaceZ)) continue
              surfaceZs[batchIndices[k]] = surfaceZ
              const lifted = surfaceZ + axialLeave
              const pt = { x: cx, y: cy }
              if (!floorPredicates.hasMachinableSurface(pt, lifted)) continue
              cutZs[batchIndices[k]] = Math.max(lifted, minCutZWithRetained(pt))
            }
          }
        }

        return {
          jobIndex: job.jobIndex,
          payload: skippedExact ? { cutZs, surfaceZs, skippedExact } : { cutZs, surfaceZs },
        }
      })
    },
  }
}

function computeLocalizedMaxResidualFromRasterGrid(
  rasterMask: PeelRegionRasterMask,
  stockZ: Float32Array,
  cellCutZ: Float64Array,
  minCutZAtPoint?: (point: Point) => number,
): number {
  const { width, height, originX, originY, cellSize, cellClass, rowIntervals } = rasterMask
  let maxResidual = 0
  for (let row = 0; row < height; row += 1) {
    const y = originY + (row + 0.5) * cellSize
    const rowBase = row * width
    const intervals = rowIntervals[row]
    for (let col = 0; col < width; col += 1) {
      const idx = rowBase + col
      const cls = cellClass[idx]
      if (cls === 0) continue
      const x = originX + (col + 0.5) * cellSize
      if (cls === 2 && !pointInRowIntervals(x, intervals)) continue
      const stock = stockZ[idx]
      const rawFinal = cellCutZ[idx]
      if (!Number.isFinite(stock) || !Number.isFinite(rawFinal)) continue
      const targetFinal = minCutZAtPoint ? Math.max(rawFinal, minCutZAtPoint({ x, y })) : rawFinal
      const residual = stock - targetFinal
      if (residual > maxResidual) maxResidual = residual
    }
  }
  return maxResidual
}

interface RestRegionGeometry {
  readonly restRegions: Point[][]
  readonly restClipperPaths: ClipperPath[]
  readonly rasterMask: PeelRegionRasterMask
}

function buildRestRegionsAndMask(
  params: PlanSurfaceRest3DParams,
  rawMask: Uint8Array,
  rawCount: number,
  autoBlendOverlap: number,
): RestRegionGeometry | null {
  const { heightMap, machinableDomain } = params
  const { width, height, originX, originY, cellSize } = heightMap

  if (rawCount === 0) return null

  const opened = morphologicalOpen1Cell(rawMask, width, height)
  let openedCount = 0
  for (let i = 0; i < opened.length; i += 1) {
    if (opened[i] === 1) openedCount += 1
  }
  if (openedCount === 0) return null

  const dilated = dilateMaskByRadiusCells(opened, width, height, autoBlendOverlap / cellSize)
  const dilatedPaths = maskToClipperPaths(dilated, width, height, originX, originY, cellSize)
  const restClipperPaths = intersectClipperPaths(dilatedPaths, machinableDomain, { useClipper2Wasm: true })
    .filter((path) => path.length >= 3)
  const restRegions = restClipperPaths.map((path) => fromClipperPath(path))
  const rasterMask = buildPeelRegionRasterMask(restRegions, width, height, originX, originY, cellSize)
  return { restRegions, restClipperPaths, rasterMask }
}

function finalizeSurfaceRest3dPlan(
  params: PlanSurfaceRest3DParams,
  geometry: RestRegionGeometry | null,
  cellCutZ: Float64Array,
  maxResidualDepth: number,
  rawCount: number,
  restMinResidual: number,
  autoBlendOverlap: number,
  sFlatDetail: number,
  cellSurfaceZ?: Float64Array,
  finalCutZOverride?: (x: number, y: number) => number,
): SurfaceRest3DPlanWithPaths {
  const { stockMap, detailTool, operation, finalCutZAt, minCutZAtPoint } = params

  if (!geometry) {
    return {
      restRegions: [],
      restClipperPaths: [],
      maxResidualDepth,
      peelPassCount: 1,
      autoBlendOverlap,
      ...(cellSurfaceZ !== undefined ? { cellCutZ, cellSurfaceZ } : {}),
    }
  }

  const { restRegions, restClipperPaths, rasterMask } = geometry

  const localizedMaxResidual = restRegions.length > 0
    ? computeLocalizedMaxResidualFromRasterGrid(rasterMask, stockMap.stockZ, cellCutZ, minCutZAtPoint)
    : 0
  const resolvedMaxResidual = localizedMaxResidual > 0
    ? localizedMaxResidual
    : restRegions.length > 0 && rawCount > 0
      ? Math.max(restMinResidual, maxResidualDepth)
      : maxResidualDepth

  const peelPlan = planSurfaceRest3dPeel({
    stockMap,
    finalCutZ: finalCutZOverride ?? finalCutZAt,
    tool: detailTool,
    operation,
    spacing: Math.max(sFlatDetail, 1e-3),
    regions: restRegions,
    maxResidualDepth: localizedMaxResidual > 0 ? localizedMaxResidual : undefined,
    minCutZAtPoint,
    rasterMask,
  })

  return {
    restRegions,
    restClipperPaths,
    maxResidualDepth: peelPlan.maxResidualDepth > 0 ? peelPlan.maxResidualDepth : resolvedMaxResidual,
    peelPassCount: peelPlan.peelPassCount,
    autoBlendOverlap,
    peelPlan,
    rasterMask,
    ...(cellSurfaceZ !== undefined ? { cellCutZ, cellSurfaceZ } : {}),
  }
}

export function planSurfaceRest3d(params: PlanSurfaceRest3DParams): SurfaceRest3DPlanWithPaths {
  const {
    heightMap,
    stockMap,
    detailTool,
    prevToolTipRadius,
    operation,
    units,
    machinableDomain,
    finalCutZAt,
    prevOperation,
    prevTool,
    effectiveScallopHeight: explicitScallopHeight,
  } = params

  const { width, height, originX, originY, cellSize } = heightMap
  const rDetail = effectiveToolTipRadius(detailTool)
  const sFlatDetail = finishScallopSpacing(operation, detailTool)
    ?? Math.max(1e-3, (operation.stepover ?? 0.5) * (2 * rDetail))
  const sMaxDetail = Math.min(0.90 * rDetail, 3.0 * sFlatDetail)

  const detailScallop = operationEffectiveScallopHeight(operation, detailTool)
  const prevScallop = prevOperation && prevTool
    ? operationEffectiveScallopHeight(prevOperation, prevTool)
    : 0
  const effectiveScallopHeight = explicitScallopHeight ?? Math.max(detailScallop, prevScallop)

  const { restMinResidual, autoBlendOverlap } = computeAutoBlendOverlap({
    prevTipRadius: prevToolTipRadius,
    detailTipRadius: rDetail,
    detailMaxStepover: sMaxDetail,
    effectiveScallopHeight,
    cellSize,
    units,
  })

  if (machinableDomain.length === 0 || width <= 0 || height <= 0) {
    return {
      restRegions: [],
      restClipperPaths: [],
      maxResidualDepth: 0,
      peelPassCount: 1,
      autoBlendOverlap,
    }
  }

  const domainMask = new Uint8Array(width * height)
  markDomainMask(domainMask, width, height, originX, originY, cellSize, machinableDomain)

  const rawMask = new Uint8Array(width * height)
  const cellCutZ = new Float64Array(width * height)
  cellCutZ.fill(Number.NEGATIVE_INFINITY)
  let maxResidualDepth = 0
  let rawCount = 0

  for (let row = 0; row < height; row += 1) {
    const y = originY + (row + 0.5) * cellSize
    const rowBase = row * width
    for (let col = 0; col < width; col += 1) {
      const idx = rowBase + col
      if (domainMask[idx] === 0) continue
      const surfaceRawZ = heightMap.data[idx]
      const stockZ = stockMap.stockZ[idx]
      if (Number.isFinite(surfaceRawZ) && stockZ - surfaceRawZ <= restMinResidual) {
        continue
      }
      const x = originX + (col + 0.5) * cellSize
      const cutZ = finalCutZAt(x, y)
      if (!Number.isFinite(cutZ)) continue
      cellCutZ[idx] = cutZ
      const residual = stockZ - cutZ
      if (residual > maxResidualDepth) maxResidualDepth = residual
      if (residual > restMinResidual) {
        rawMask[idx] = 1
        rawCount += 1
      }
    }
  }

  const syncGeometry = buildRestRegionsAndMask(params, rawMask, rawCount, autoBlendOverlap)
  return finalizeSurfaceRest3dPlan(
    params,
    syncGeometry,
    cellCutZ,
    maxResidualDepth,
    rawCount,
    restMinResidual,
    autoBlendOverlap,
    sFlatDetail,
  )
}

export async function planSurfaceRest3dAsync(
  params: PlanSurfaceRest3DParams,
  options?: PlanSurfaceRest3DAsyncOptions,
): Promise<SurfaceRest3DPlanWithPaths> {
  if (options?.signal?.aborted) {
    const abortError = new Error('surface rest 3d plan aborted')
    abortError.name = 'AbortError'
    throw abortError
  }

  if (!options?.surfaceMesh) {
    return planSurfaceRest3d(params)
  }

  const {
    heightMap,
    stockMap,
    detailTool,
    prevToolTipRadius,
    operation,
    units,
    machinableDomain,
    prevOperation,
    prevTool,
    effectiveScallopHeight: explicitScallopHeight,
  } = params

  const { width, height, originX, originY, cellSize } = heightMap
  const rDetail = effectiveToolTipRadius(detailTool)
  const sFlatDetail = finishScallopSpacing(operation, detailTool)
    ?? Math.max(1e-3, (operation.stepover ?? 0.5) * (2 * rDetail))
  const sMaxDetail = Math.min(0.90 * rDetail, 3.0 * sFlatDetail)

  const detailScallop = operationEffectiveScallopHeight(operation, detailTool)
  const prevScallop = prevOperation && prevTool
    ? operationEffectiveScallopHeight(prevOperation, prevTool)
    : 0
  const effectiveScallopHeight = explicitScallopHeight ?? Math.max(detailScallop, prevScallop)

  const { restMinResidual, autoBlendOverlap } = computeAutoBlendOverlap({
    prevTipRadius: prevToolTipRadius,
    detailTipRadius: rDetail,
    detailMaxStepover: sMaxDetail,
    effectiveScallopHeight,
    cellSize,
    units,
  })

  if (machinableDomain.length === 0 || width <= 0 || height <= 0) {
    return {
      restRegions: [],
      restClipperPaths: [],
      maxResidualDepth: 0,
      peelPassCount: 1,
      autoBlendOverlap,
    }
  }

  const domainMask = new Uint8Array(width * height)
  markDomainMask(domainMask, width, height, originX, originY, cellSize, machinableDomain)

  const candidateRows: number[] = []
  const candidateCols: number[] = []
  for (let row = 0; row < height; row += 1) {
    const rowBase = row * width
    for (let col = 0; col < width; col += 1) {
      const idx = rowBase + col
      if (domainMask[idx] === 0) continue
      const surfaceRawZ = heightMap.data[idx]
      const stockZ = stockMap.stockZ[idx]
      if (Number.isFinite(surfaceRawZ) && stockZ - surfaceRawZ <= restMinResidual) {
        continue
      }
      candidateRows.push(row)
      candidateCols.push(col)
    }
  }

  const candidateCount = candidateRows.length
  const rawMask = new Uint8Array(width * height)
  const cellCutZ = new Float64Array(width * height)
  cellCutZ.fill(Number.NaN)
  const cellSurfaceZ = new Float64Array(width * height)
  cellSurfaceZ.fill(Number.NaN)
  let maxResidualDepth = 0
  let rawCount = 0

  const floor: RestFloorConstraintContext = options.floor ?? {
    stockFloor: Number.NEGATIVE_INFINITY,
    effectiveBottom: Number.NEGATIVE_INFINITY,
    tabFootprints: [],
    relatedSubtracts: [],
  }
  const dropSetup: RestPlanDropSetup | null = candidateCount > 0
    ? {
        heightMap,
        positions: options.surfaceMesh.positions,
        index: options.surfaceMesh.index,
        tool: detailTool,
        axialLeave: options.axialLeave ?? Math.max(0, operation.stockToLeaveAxial),
        floor,
        retainedBands: options.retainedBands ?? null,
      }
    : null

  let restDropContextKey: string | undefined
  if (dropSetup) {
    restDropContextKey = buildRestDropContextKey(options.contextKey, dropSetup)
    const usePyramidSkip = candidateCount >= 1024

    const batchSize = candidateCount <= 512
      ? Math.max(1, Math.ceil(candidateCount / 4))
      : Math.max(512, Math.ceil(candidateCount / 18))
    const jobs: ComputeJob<RestPlanDropJob>[] = []
    for (let start = 0; start < candidateCount; start += batchSize) {
      const end = Math.min(candidateCount, start + batchSize)
      const cellCoords = new Int32Array((end - start) * 2)
      const skipAboveCutZ = usePyramidSkip ? new Float32Array(end - start) : undefined
      for (let i = start; i < end; i += 1) {
        const r = candidateRows[i]
        const c = candidateCols[i]
        const out = (i - start) * 2
        cellCoords[out] = r
        cellCoords[out + 1] = c
        if (skipAboveCutZ) {
          skipAboveCutZ[i - start] = stockMap.stockZ[r * width + c] - restMinResidual
        }
      }
      jobs.push({
        jobIndex: jobs.length,
        payload: skipAboveCutZ ? { cellCoords, skipAboveCutZ } : { cellCoords },
      })
    }

    const results = await runSurfaceKernelBatch(
      options.surfaceBatchPool,
      SURFACE_KERNEL_IDS.restPlanDrops,
      dropSetup,
      jobs,
      createRestPlanDropKernelInstance,
      { contextKey: restDropContextKey, signal: options.signal },
    )

    for (let j = 0; j < results.length; j += 1) {
      const jobPayload = jobs[j].payload
      if (jobPayload.mode === 'liftEndpoints') continue
      const coords = jobPayload.cellCoords
      const resPayload = results[j].payload
      if (resPayload.mode === 'liftEndpoints') continue
      const cutZs = resPayload.cutZs
      const surfaceZs = resPayload.surfaceZs
      const skippedExact = resPayload.skippedExact
      for (let k = 0; k < cutZs.length; k += 1) {
        if (skippedExact && skippedExact[k] !== 0) continue
        const row = coords[k * 2]
        const col = coords[k * 2 + 1]
        const idx = row * width + col
        const cutZ = cutZs[k]
        cellCutZ[idx] = cutZ
        cellSurfaceZ[idx] = surfaceZs ? surfaceZs[k] : Number.NaN
        if (!Number.isFinite(cutZ)) continue
        const residual = stockMap.stockZ[idx] - cutZ
        if (residual > maxResidualDepth) maxResidualDepth = residual
        if (residual > restMinResidual) {
          rawMask[idx] = 1
          rawCount += 1
        }
      }
    }
  }

  const geometry = buildRestRegionsAndMask(params, rawMask, rawCount, autoBlendOverlap)
  if (geometry && geometry.restRegions.length > 0 && dropSetup) {
    const cc = geometry.rasterMask.cellClass
    const fringeRows: number[] = []
    const fringeCols: number[] = []
    for (let row = 0; row < height; row += 1) {
      const r0 = row > 0 ? row - 1 : 0
      const r1 = row + 1 < height ? row + 1 : height - 1
      const rowBase = row * width
      for (let col = 0; col < width; col += 1) {
        const idx = rowBase + col
        if (!Number.isNaN(cellCutZ[idx]) && !Number.isNaN(cellSurfaceZ[idx])) continue
        const c0 = col > 0 ? col - 1 : 0
        const c1 = col + 1 < width ? col + 1 : width - 1
        let touchesRegion = false
        for (let nr = r0; nr <= r1 && !touchesRegion; nr += 1) {
          const nBase = nr * width
          for (let nc = c0; nc <= c1; nc += 1) {
            if (cc[nBase + nc] !== 0) {
              touchesRegion = true
              break
            }
          }
        }
        if (touchesRegion) {
          fringeRows.push(row)
          fringeCols.push(col)
        }
      }
    }

    const fringeCount = fringeRows.length
    if (fringeCount > 0) {
      const inlineFringe = fringeCount < 2048
        && hasCachedExactCutterSupport(
          { positions: dropSetup.positions, index: dropSetup.index },
          heightMap,
          dropSetup.tool,
        )
      if (inlineFringe) {
        const cellCoords = new Int32Array(fringeCount * 2)
        for (let i = 0; i < fringeCount; i += 1) {
          cellCoords[i * 2] = fringeRows[i]
          cellCoords[i * 2 + 1] = fringeCols[i]
        }
        const instance = createRestPlanDropKernelInstance(dropSetup)
        try {
          const [fRes] = instance.run([{ jobIndex: 0, payload: { cellCoords } }])
          const fResPayload = fRes.payload
          if (fResPayload.mode !== 'liftEndpoints') {
            const cutZs = fResPayload.cutZs
            const surfaceZs = fResPayload.surfaceZs
            for (let k = 0; k < cutZs.length; k += 1) {
              const row = fringeRows[k]
              const col = fringeCols[k]
              const idx = row * width + col
              cellCutZ[idx] = cutZs[k]
              cellSurfaceZ[idx] = surfaceZs ? surfaceZs[k] : Number.NaN
            }
          }
        } finally {
          instance.dispose?.()
        }
      } else {
        const fringeBatchSize = Math.max(64, Math.ceil(fringeCount / 6))
        const fringeJobs: ComputeJob<RestPlanDropJob>[] = []
        for (let start = 0; start < fringeCount; start += fringeBatchSize) {
          const end = Math.min(fringeCount, start + fringeBatchSize)
          const cellCoords = new Int32Array((end - start) * 2)
          for (let i = start; i < end; i += 1) {
            const out = (i - start) * 2
            cellCoords[out] = fringeRows[i]
            cellCoords[out + 1] = fringeCols[i]
          }
          fringeJobs.push({ jobIndex: fringeJobs.length, payload: { cellCoords } })
        }
        if (fringeJobs.length === 1 && options.surfaceBatchPool) {
          fringeJobs.push({ jobIndex: 1, payload: { cellCoords: new Int32Array(0) } })
        }
        const fringeResults = await runSurfaceKernelBatch(
          options.surfaceBatchPool,
          SURFACE_KERNEL_IDS.restPlanDrops,
          dropSetup,
          fringeJobs,
          createRestPlanDropKernelInstance,
          { contextKey: restDropContextKey, signal: options.signal },
        )
        for (let j = 0; j < fringeResults.length; j += 1) {
          const fJobPayload = fringeJobs[j].payload
          if (fJobPayload.mode === 'liftEndpoints') continue
          const coords = fJobPayload.cellCoords
          const fResPayload = fringeResults[j].payload
          if (fResPayload.mode === 'liftEndpoints') continue
          const cutZs = fResPayload.cutZs
          const surfaceZs = fResPayload.surfaceZs
          for (let k = 0; k < cutZs.length; k += 1) {
            const row = coords[k * 2]
            const col = coords[k * 2 + 1]
            const idx = row * width + col
            cellCutZ[idx] = cutZs[k]
            cellSurfaceZ[idx] = surfaceZs ? surfaceZs[k] : Number.NaN
          }
        }
      }
    }
  }

  registerPrecomputedSurfaceZForCellCutZ(cellCutZ, cellSurfaceZ)

  const finalCutZForPeel = (x: number, y: number): number => {
    const col = Math.round((x - originX) / cellSize - 0.5)
    const row = Math.round((y - originY) / cellSize - 0.5)
    if (
      col >= 0 && col < width && row >= 0 && row < height
      && Math.abs(x - (originX + (col + 0.5) * cellSize)) < 1e-6
      && Math.abs(y - (originY + (row + 0.5) * cellSize)) < 1e-6
    ) {
      const pre = cellCutZ[row * width + col]
      if (!Number.isNaN(pre)) return pre
    }
    return params.finalCutZAt(x, y)
  }

  return finalizeSurfaceRest3dPlan(
    params,
    geometry,
    cellCutZ,
    maxResidualDepth,
    rawCount,
    restMinResidual,
    autoBlendOverlap,
    sFlatDetail,
    cellSurfaceZ,
    finalCutZForPeel,
  )
}
