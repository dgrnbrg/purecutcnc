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
import { createHash64, exactTypedViewSignature, formatHash64, mixFloat64Hash, mixU32Hash } from '../bufferHash'
import { appendAll } from './appendAll'
import { fingerprintHeightMap, type ExactCutterSupport } from './exactCutterSupport'
import { exactMeshBufferFingerprint } from './workerGeometryCache'
import {
  assembleScanlineIntervals,
  createRunEndpointSpatialGrid,
  scanlineIntervalsForContours,
  type HeightMap,
} from './finishSurfaceParallel'
import { packToolpathMoves6, unpackToolpathMoves6 } from './packedMoveBuffers'
import { retractToSafe, transitionToCutEntry } from './pocket'
import {
  EMPTY_SURFACE_FLOOR_CONTEXT,
  SURFACE_KERNEL_IDS,
  createSurfaceSupportAndFloor,
  formatSurfaceToolSignature,
  runSurfaceKernelBatch,
  type SurfaceComputePoolProvider,
} from './surfaceParallelKernels'
import {
  createRestPlanDropKernelInstance,
  packRestPlanDropCoords,
  pointInRowIntervals,
  type PeelRegionRasterMask,
  type RestFloorConstraintContext,
  type RestPlanDropJob,
  type RestPlanDropResult,
  type RestPlanDropSetup,
  type RestRetainedBand,
} from './surfaceRest3d'
import type { NormalizedTool, ToolpathMove, ToolpathPoint } from './types'

/**
 * Air-skip threshold for progressive 3D rest peel layers:
 * skip samples where `z_peel,k >= stockZ - 1e-4`.
 */
export const PEEL_AIR_SKIP_EPSILON = 1e-4

const PEEL_SEMI_FINISH_SPACING_MULTIPLIER = 1.5

const PEEL_STAGGER_STEPDOWN_FACTOR = 0.5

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

interface SurfaceRest3dPeelOptions {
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
  readonly rasterMask?: PeelRegionRasterMask
  readonly precomputedCellFinal?: Float64Array
  readonly precomputedCellSurfaceZ?: Float64Array
}

const cellSurfaceZByCellCutZ = new WeakMap<Float64Array, Float64Array>()

export function registerPrecomputedSurfaceZForCellCutZ(
  cellCutZ: Float64Array,
  cellSurfaceZ: Float64Array,
): void {
  cellSurfaceZByCellCutZ.set(cellCutZ, cellSurfaceZ)
}

function getPrecomputedSurfaceZForCellCutZ(
  cellCutZ: Float64Array | undefined,
): Float64Array | undefined {
  return cellCutZ ? cellSurfaceZByCellCutZ.get(cellCutZ) : undefined
}

function unpackPackedPeelRuns(
  runLengths: Int32Array,
  runCoords: Float64Array,
): SampledCutPoint[][] {
  const runCount = runLengths.length
  const out = new Array<SampledCutPoint[]>(runCount)
  let cursor = 0
  for (let r = 0; r < runCount; r += 1) {
    const len = runLengths[r]
    const run = new Array<SampledCutPoint>(len)
    for (let i = 0; i < len; i += 1) {
      const off = cursor * 4
      run[i] = {
        x: runCoords[off],
        y: runCoords[off + 1],
        z: runCoords[off + 2],
        rotX: runCoords[off + 3],
      }
      cursor += 1
    }
    out[r] = run
  }
  return out
}

function exactContoursSignature(contours: readonly (readonly PeelPoint2D[])[]): string {
  const state = createHash64(0x811c9dc5 ^ contours.length, 0x9e3779b9 ^ contours.length)
  let totalPts = 0
  for (let c = 0; c < contours.length; c += 1) {
    const loop = contours[c]
    totalPts += loop.length
    mixU32Hash(state, loop.length, c)
    for (let p = 0; p < loop.length; p += 1) {
      mixFloat64Hash(state, loop[p].x)
      mixFloat64Hash(state, loop[p].y)
    }
  }
  return `${contours.length}:${totalPts}:${formatHash64(state)}`
}

function mergePackedPassChunks(
  chunks: readonly { readonly runLengths: Int32Array; readonly runCoords: Float64Array }[],
): { runLengths: Int32Array; runCoords: Float64Array } {
  if (chunks.length === 0) {
    return { runLengths: new Int32Array(0), runCoords: new Float64Array(0) }
  }
  if (chunks.length === 1) {
    return { runLengths: chunks[0].runLengths, runCoords: chunks[0].runCoords }
  }
  let totalRuns = 0
  let totalCoords = 0
  for (let i = 0; i < chunks.length; i += 1) {
    totalRuns += chunks[i].runLengths.length
    totalCoords += chunks[i].runCoords.length
  }
  const runLengths = new Int32Array(totalRuns)
  const runCoords = new Float64Array(totalCoords)
  let rOff = 0
  let cOff = 0
  for (let i = 0; i < chunks.length; i += 1) {
    const rl = chunks[i].runLengths
    const rc = chunks[i].runCoords
    runLengths.set(rl, rOff)
    runCoords.set(rc, cOff)
    rOff += rl.length
    cOff += rc.length
  }
  return { runLengths, runCoords }
}

export function buildRestDropContextKey(
  baseContextKey: string | undefined,
  dropSetup: RestPlanDropSetup,
): string {
  const meshFp = exactMeshBufferFingerprint(dropSetup.positions, dropSetup.index)
  const hmFp = fingerprintHeightMap(dropSetup.heightMap)
  const toolSig = formatSurfaceToolSignature(dropSetup.tool)
  const extraSig = JSON.stringify({
    axialLeave: dropSetup.axialLeave,
    floor: dropSetup.floor,
    retainedBands: dropSetup.retainedBands,
  })
  return baseContextKey
    ? `${baseContextKey}|rpd:${meshFp}:${hmFp}:${toolSig}:${extraSig}`
    : `rest-plan-drops:${meshFp}:${hmFp}:${toolSig}:${extraSig}`
}

interface SurfaceRest3dPeelAsyncOptions {
  readonly surfaceBatchPool?: SurfaceComputePoolProvider
  readonly surfaceMesh?: { readonly positions: Float32Array; readonly index: Uint32Array }
  readonly heightMap?: HeightMap
  readonly support?: ExactCutterSupport | null
  readonly getSupport?: () => ExactCutterSupport | null
  readonly axialLeave?: number
  readonly floor?: RestFloorConstraintContext
  readonly retainedBands?: readonly RestRetainedBand[] | null
  readonly contextKey?: string
  readonly signal?: AbortSignal
}

export interface RestPeelScanlineSetup {
  readonly stockMapWidth: number
  readonly stockMapHeight: number
  readonly stockMapMinX: number
  readonly stockMapMinY: number
  readonly stockMapCellSize: number
  readonly stockZ: Float32Array
  readonly hmWidth: number
  readonly hmHeight: number
  readonly hmOriginX: number
  readonly hmOriginY: number
  readonly hmCellSize: number
  readonly surfaceZColStart: number
  readonly surfaceZRowStart: number
  readonly surfaceZWidth: number
  readonly surfaceZHeight: number
  readonly surfaceZWindow: Float64Array
  readonly tool: NormalizedTool
  readonly axialLeave: number
  readonly floor: RestFloorConstraintContext
  readonly retainedBands: readonly RestRetainedBand[] | null
  readonly effectiveMaxStepdown: number
  readonly sampleStep: number
  readonly cosPos: number
  readonly sinPos: number
  readonly rotatedContours: readonly (readonly PeelPoint2D[])[]
  readonly residualGrid: PeelResidualGrid | null
  readonly regions?: readonly (readonly PeelPoint2D[])[]
  readonly rasterMask?: PeelRegionRasterMask | null
  readonly convexRefineEpsilon?: number
  readonly safeZ?: number
}

interface RestPeelScanlineRowSpec {
  readonly rotY: number
  readonly xMinClip: number
  readonly xMaxClip: number
}

interface RestPeelScanlineRunJob {
  readonly mode?: 'scanlines'
  readonly passArrayIndex: number
  readonly layerIndex: number
  readonly isFinalPass: boolean
  readonly minResidual: number
  readonly rows: readonly RestPeelScanlineRowSpec[]
}

interface RestPeelLinkPassJob {
  readonly mode: 'linkPass'
  readonly passArrayIndex: number
  readonly layerIndex: number
  readonly isFinalPass: boolean
  readonly spacing: number
  readonly runLengths: Int32Array
  readonly runCoords: Float64Array
}

export type RestPeelScanlineJob =
  | RestPeelScanlineRunJob
  | RestPeelLinkPassJob

interface RestPeelScanlineRunResult {
  readonly mode?: 'scanlines'
  readonly passArrayIndex: number
  readonly runLengths: Int32Array
  readonly runCoords: Float64Array
}

interface RestPeelLinkPassResult {
  readonly mode: 'linkPass'
  readonly passArrayIndex: number
  readonly packedKinds: Uint8Array
  readonly packedCoords: Float64Array
  readonly stepLevelsArr: Float64Array
}

export type RestPeelScanlineResult =
  | RestPeelScanlineRunResult
  | RestPeelLinkPassResult

export interface SurfaceRest3dPeelLayerMoves {
  readonly layerIndex: number
  readonly isFinalPass: boolean
  readonly spacing: number
  readonly staggerOffset: number
  readonly moves: ToolpathMove[]
}

interface SurfaceRest3dPeelResult {
  readonly plan: SurfaceRest3dPeelPlan
  readonly layers: readonly SurfaceRest3dPeelLayerMoves[]
  readonly moves: ToolpathMove[]
  readonly stepLevels: Set<number>
  readonly alreadySupportLifted?: boolean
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

interface RowEdgeIndex {
  readonly minY: number
  readonly maxY: number
  readonly bucketHeight: number
  readonly bucketCount: number
  readonly edgeXi: Float64Array
  readonly edgeYi: Float64Array
  readonly edgeXj: Float64Array
  readonly edgeYj: Float64Array
  readonly buckets: readonly Int32Array[]
}

const rowEdgeIndexCache = new WeakMap<readonly (readonly PeelPoint2D[])[], RowEdgeIndex>()

function getOrBuildRowEdgeIndex(
  regions: readonly (readonly PeelPoint2D[])[],
  preferredCellSize?: number,
): RowEdgeIndex | null {
  const cached = rowEdgeIndexCache.get(regions)
  if (cached !== undefined) return cached
  const bbox = computeRegionsBBox(regions)
  if (!bbox) return null

  const spanY = bbox.maxY - bbox.minY
  const step = preferredCellSize && preferredCellSize > 0
    ? Math.max(preferredCellSize, spanY / 1024)
    : Math.max(spanY / 256, 1e-4)
  const bucketCount = Math.min(1024, Math.max(16, Math.ceil(spanY / step)))
  const bucketHeight = spanY / bucketCount

  const xis: number[] = []
  const yis: number[] = []
  const xjs: number[] = []
  const yjs: number[] = []
  const tempBuckets: number[][] = Array.from({ length: bucketCount }, () => [])

  for (const loop of regions) {
    const n = loop.length
    if (n < 3) continue
    for (let i = 0, j = n - 1; i < n; j = i, i += 1) {
      const xi = loop[i].x
      const yi = loop[i].y
      const xj = loop[j].x
      const yj = loop[j].y
      if (yi === yj) continue
      const eIdx = xis.length
      xis.push(xi)
      yis.push(yi)
      xjs.push(xj)
      yjs.push(yj)
      const yLo = yi < yj ? yi : yj
      const yHi = yi > yj ? yi : yj
      const b0 = Math.max(0, Math.floor((yLo - bbox.minY) / bucketHeight))
      const b1 = Math.min(bucketCount - 1, Math.floor((yHi - bbox.minY) / bucketHeight))
      for (let b = b0; b <= b1; b += 1) {
        tempBuckets[b].push(eIdx)
      }
    }
  }

  const built: RowEdgeIndex = {
    minY: bbox.minY,
    maxY: bbox.maxY,
    bucketHeight,
    bucketCount,
    edgeXi: Float64Array.from(xis),
    edgeYi: Float64Array.from(yis),
    edgeXj: Float64Array.from(xjs),
    edgeYj: Float64Array.from(yjs),
    buckets: tempBuckets.map((b) => Int32Array.from(b)),
  }
  rowEdgeIndexCache.set(regions, built)
  return built
}

function pointInRowEdgeIndex(x: number, y: number, index: RowEdgeIndex): boolean {
  if (y < index.minY || y > index.maxY) return false
  const b = Math.min(index.bucketCount - 1, Math.max(0, Math.floor((y - index.minY) / index.bucketHeight)))
  const bucket = index.buckets[b]
  if (bucket.length === 0) return false
  const { edgeXi, edgeYi, edgeXj, edgeYj } = index
  let inside = false
  for (let k = 0; k < bucket.length; k += 1) {
    const e = bucket[k]
    const yi = edgeYi[e]
    const yj = edgeYj[e]
    if ((yi > y) !== (yj > y)) {
      const xi = edgeXi[e]
      const xj = edgeXj[e]
      if (x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) {
        inside = !inside
      }
    }
  }
  return inside
}

function createPeelRegionContainment(
  regions: readonly (readonly PeelPoint2D[])[],
  rasterMask?: PeelRegionRasterMask,
  preferredCellSize?: number,
): (x: number, y: number) => boolean {
  const rowEdges = getOrBuildRowEdgeIndex(regions, rasterMask?.cellSize ?? preferredCellSize)
  if (!rasterMask) {
    if (!rowEdges) return () => false
    return (x, y) => pointInRowEdgeIndex(x, y, rowEdges)
  }
  const { width, height, originX, originY, cellSize, cellClass, rowIntervals } = rasterMask
  return (x, y) => {
    const col = Math.floor((x - originX) / cellSize)
    const row = Math.floor((y - originY) / cellSize)
    if (col < 0 || col >= width || row < 0 || row >= height) {
      return rowEdges ? pointInRowEdgeIndex(x, y, rowEdges) : false
    }
    const cls = cellClass[row * width + col]
    if (cls === 0) return false
    if (cls === 1) return true
    const rowCenterY = originY + (row + 0.5) * cellSize
    if (Math.abs(y - rowCenterY) <= 1e-9 || !rowEdges) {
      return pointInRowIntervals(x, rowIntervals[row])
    }
    return pointInRowEdgeIndex(x, y, rowEdges)
  }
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
  rasterMask?: PeelRegionRasterMask,
): number {
  const bbox = computeRegionsBBox(regions)
  if (!bbox) return 0

  if (rasterMask && sampleStep === undefined) {
    const { width, height, originX, originY, cellSize, cellClass, rowIntervals } = rasterMask
    const total = width * height
    const stride = total > MAX_RESIDUAL_GRID_SAMPLES
      ? Math.max(1, Math.ceil(Math.sqrt(total / MAX_RESIDUAL_GRID_SAMPLES)))
      : 1
    let maxResidual = 0
    for (let row = 0; row < height; row += stride) {
      const y = originY + (row + 0.5) * cellSize
      const rowBase = row * width
      const intervals = rowIntervals[row]
      for (let col = 0; col < width; col += stride) {
        const cls = cellClass[rowBase + col]
        if (cls === 0) continue
        const x = originX + (col + 0.5) * cellSize
        if (cls === 2 && !pointInRowIntervals(x, intervals)) continue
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
  const isInside = createPeelRegionContainment(regions, rasterMask, stockMap.cellSize)

  let maxResidual = 0
  for (let r = 0; r <= rows; r += 1) {
    const y = Math.min(bbox.maxY, bbox.minY + (r + 0.5) * (spanY / (rows + 1)))
    for (let c = 0; c <= cols; c += 1) {
      const x = Math.min(bbox.maxX, bbox.minX + (c + 0.5) * (spanX / (cols + 1)))
      if (!isInside(x, y)) continue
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
  readonly rasterMask?: PeelRegionRasterMask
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
          options.rasterMask,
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

function scanlineIntervalsWithRowEdges(
  rowEdges: RowEdgeIndex | null,
  rotatedContours: readonly (readonly PeelPoint2D[])[],
  rotY: number,
): Array<[number, number]> {
  if (!rowEdges) return scanlineIntervalsForContours(rotatedContours, rotY)
  if (rotY < rowEdges.minY || rotY > rowEdges.maxY) return []
  const b = Math.min(rowEdges.bucketCount - 1, Math.max(0, Math.floor((rotY - rowEdges.minY) / rowEdges.bucketHeight)))
  const bucket = rowEdges.buckets[b]
  if (bucket.length === 0) return []
  const { edgeXi, edgeYi, edgeXj, edgeYj } = rowEdges
  const intersections: number[] = []
  for (let k = 0; k < bucket.length; k += 1) {
    const e = bucket[k]
    const ay = edgeYi[e]
    const by = edgeYj[e]
    if (Math.abs(ay - by) <= 1e-9) continue
    if ((ay <= rotY && by > rotY) || (by <= rotY && ay > rotY)) {
      const t = (rotY - ay) / (by - ay)
      intersections.push(edgeXi[e] + (edgeXj[e] - edgeXi[e]) * t)
    }
  }
  return assembleScanlineIntervals(intersections)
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
  rasterMask?: PeelRegionRasterMask,
): void {
  if (
    rasterMask
    && rasterMask.originX === minX
    && rasterMask.originY === minY
    && rasterMask.cellSize === cellSize
  ) {
    const rw = rasterMask.width
    const rh = rasterMask.height
    const cc = rasterMask.cellClass
    for (let dr = 0; dr < gridH; dr += 1) {
      const r = rStart + dr
      if (r < 0 || r >= rh) continue
      const rOff = r * rw
      for (let dc = 0; dc < gridW; dc += 1) {
        const c = cStart + dc
        if (c < 0 || c >= rw) continue
        if (cc[rOff + c] !== 0) {
          for (let nr = Math.max(0, dr - 1); nr <= Math.min(gridH - 1, dr + 1); nr += 1) {
            const nrOff = nr * gridW
            for (let nc = Math.max(0, dc - 1); nc <= Math.min(gridW - 1, dc + 1); nc += 1) {
              mask[nrOff + nc] = 1
            }
          }
        }
      }
    }
    return
  }

  const rowEdges = getOrBuildRowEdgeIndex(regions, cellSize)
  for (let dr = 0; dr < gridH; dr += 1) {
    const y = minY + (rStart + dr + 0.5) * cellSize
    const intervals = scanlineIntervalsWithRowEdges(rowEdges, regions, y)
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
  rasterMask?: PeelRegionRasterMask,
  precomputedCellFinal?: Float64Array,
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
  markPeelRegionMask(
    regionMask,
    cStart,
    rStart,
    gridW,
    gridH,
    stockMap.minX,
    stockMap.minY,
    stockMap.cellSize,
    regions,
    rasterMask,
  )

  const hasPrecomputed =
    precomputedCellFinal !== undefined
    && precomputedCellFinal.length === stockMap.width * stockMap.height
  const cellFinal = new Float32Array(gridW * gridH)
  cellFinal.fill(Number.NaN)
  for (let dr = 0; dr < gridH; dr += 1) {
    const r = rStart + dr
    const y = stockMap.minY + (r + 0.5) * stockMap.cellSize
    const rowOff = dr * gridW
    const preRowOff = r * stockMap.width
    for (let dc = 0; dc < gridW; dc += 1) {
      if (regionMask[rowOff + dc] === 0) continue
      const c = cStart + dc
      if (hasPrecomputed) {
        const preFz = precomputedCellFinal[preRowOff + c]
        if (!Number.isNaN(preFz)) {
          cellFinal[rowOff + dc] = Number.isFinite(preFz) ? preFz : Number.NaN
          continue
        }
      }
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

function sampleStockMapRaw(
  stockZ: Float32Array,
  width: number,
  height: number,
  minX: number,
  minY: number,
  cellSize: number,
  x: number,
  y: number,
): number {
  const gx = Math.max(0, Math.min(width - 1, (x - minX) / cellSize - 0.5))
  const gy = Math.max(0, Math.min(height - 1, (y - minY) / cellSize - 0.5))
  const c0 = Math.floor(gx)
  const r0 = Math.floor(gy)
  const c1 = Math.min(width - 1, c0 + 1)
  const r1 = Math.min(height - 1, r0 + 1)
  const tx = gx - c0
  const ty = gy - r0
  const z00 = stockZ[r0 * width + c0]
  const z10 = stockZ[r0 * width + c1]
  const z01 = stockZ[r1 * width + c0]
  const z11 = stockZ[r1 * width + c1]
  return (z00 * (1 - tx) + z10 * tx) * (1 - ty) + (z01 * (1 - tx) + z11 * tx) * ty
}

function samplePeelRowIntervals(
  rotY: number,
  xMinClip: number,
  xMaxClip: number,
  rotatedRowEdges: RowEdgeIndex | null,
  rotatedContours: readonly (readonly PeelPoint2D[])[],
  sampleStep: number,
  cosPos: number,
  sinPos: number,
  residualGrid: PeelResidualGrid | null | undefined,
  stockMinX: number,
  stockMinY: number,
  stockCellSize: number,
  minResidual: number,
  isFinalPass: boolean,
  layerIndex: number,
  effectiveMaxStepdown: number,
  sampleStock: (x: number, y: number) => number,
  sampleTargetFinal: (x: number, y: number) => number,
  onPoint: (x: number, y: number, z: number, rotX: number) => void,
  onFlush: () => void,
): void {
  const intervals = scanlineIntervalsWithRowEdges(rotatedRowEdges, rotatedContours, rotY)
  for (let ii = 0; ii < intervals.length; ii += 1) {
    const rawX1 = intervals[ii][0]
    const rawX2 = intervals[ii][1]
    const x1 = rawX1 > xMinClip ? rawX1 : xMinClip
    const x2 = rawX2 < xMaxClip ? rawX2 : xMaxClip
    if (!(x2 - x1 > 1e-9)) continue
    const count = Math.min(MAX_SAMPLES_PER_INTERVAL, Math.max(2, Math.ceil((x2 - x1) / sampleStep)))
    for (let i = 0; i <= count; i += 1) {
      const rotX = x1 + ((x2 - x1) * i) / count
      const x = rotX * cosPos - rotY * sinPos
      const y = rotX * sinPos + rotY * cosPos
      if (
        !isFinalPass
        && residualGrid
        && !isPeelResidualPointActive(residualGrid, stockMinX, stockMinY, stockCellSize, minResidual, x, y)
      ) {
        onFlush()
        continue
      }
      const stock = sampleStock(x, y)
      if (!Number.isFinite(stock)) { onFlush(); continue }
      const targetFinal = sampleTargetFinal(x, y)
      if (!Number.isFinite(targetFinal)) { onFlush(); continue }
      const zOut = evalPeelSampleZ(stock, targetFinal, isFinalPass, layerIndex, effectiveMaxStepdown)
      if (zOut === null) { onFlush(); continue }
      onPoint(x, y, zOut, rotX)
    }
    onFlush()
  }
}

export function createRestPeelScanlineKernelInstance(
  setup: RestPeelScanlineSetup,
): ComputeKernelInstance<RestPeelScanlineJob, RestPeelScanlineResult> {
  const {
    stockMapWidth,
    stockMapHeight,
    stockMapMinX,
    stockMapMinY,
    stockMapCellSize,
    stockZ,
    hmWidth,
    hmHeight,
    hmOriginX,
    hmOriginY,
    hmCellSize,
    surfaceZColStart,
    surfaceZRowStart,
    surfaceZWidth,
    surfaceZHeight,
    surfaceZWindow,
    tool,
    axialLeave,
    floor,
    retainedBands,
    effectiveMaxStepdown,
    sampleStep,
    cosPos,
    sinPos,
    rotatedContours,
    residualGrid,
  } = setup

  const { floorPredicates, minCutZWithRetained } = createSurfaceSupportAndFloor({
    heightMap: {
      data: new Float32Array(0),
      width: hmWidth,
      height: hmHeight,
      originX: hmOriginX,
      originY: hmOriginY,
      cellSize: hmCellSize,
    },
    tool,
    axialLeave,
    floor,
    retainedBands,
  })
  const rotatedRowEdges = getOrBuildRowEdgeIndex(rotatedContours, stockMapCellSize)

  const readWindowCell = (col: number, row: number): number => {
    const lc = col - surfaceZColStart
    const lr = row - surfaceZRowStart
    if (lc < 0 || lc >= surfaceZWidth || lr < 0 || lr >= surfaceZHeight) {
      return Number.NEGATIVE_INFINITY
    }
    return surfaceZWindow[lr * surfaceZWidth + lc]
  }

  const readCachedSurfaceZAt = (x: number, y: number): number => {
    if (hmWidth <= 0 || hmHeight <= 0 || surfaceZWidth <= 0 || surfaceZHeight <= 0) {
      return Number.NEGATIVE_INFINITY
    }
    const gx = (x - hmOriginX) / hmCellSize - 0.5
    const gy = (y - hmOriginY) / hmCellSize - 0.5
    const nearestCol = Math.round(gx)
    const nearestRow = Math.round(gy)
    if (
      nearestCol >= 0 && nearestCol < hmWidth
      && nearestRow >= 0 && nearestRow < hmHeight
      && Math.abs(gx - nearestCol) < 1e-6
      && Math.abs(gy - nearestRow) < 1e-6
    ) {
      return readWindowCell(nearestCol, nearestRow)
    }
    const c0 = Math.max(0, Math.min(hmWidth - 1, Math.floor(gx)))
    const r0 = Math.max(0, Math.min(hmHeight - 1, Math.floor(gy)))
    const c1 = Math.min(hmWidth - 1, c0 + 1)
    const r1 = Math.min(hmHeight - 1, r0 + 1)
    const tx = Math.max(0, Math.min(1, gx - c0))
    const ty = Math.max(0, Math.min(1, gy - r0))

    const z00 = readWindowCell(c0, r0)
    const z10 = readWindowCell(c1, r0)
    const z01 = readWindowCell(c0, r1)
    const z11 = readWindowCell(c1, r1)

    let wSum = 0
    let sum = 0
    const w00 = (1 - tx) * (1 - ty)
    const w10 = tx * (1 - ty)
    const w01 = (1 - tx) * ty
    const w11 = tx * ty
    if (w00 > 1e-12 && Number.isFinite(z00)) { sum += w00 * z00; wSum += w00 }
    if (w10 > 1e-12 && Number.isFinite(z10)) { sum += w10 * z10; wSum += w10 }
    if (w01 > 1e-12 && Number.isFinite(z01)) { sum += w01 * z01; wSum += w01 }
    if (w11 > 1e-12 && Number.isFinite(z11)) { sum += w11 * z11; wSum += w11 }
    return wSum > 1e-12 ? sum / wSum : Number.NEGATIVE_INFINITY
  }

  const workerStockMap: SurfaceStockMapLike = {
    width: stockMapWidth,
    height: stockMapHeight,
    minX: stockMapMinX,
    minY: stockMapMinY,
    cellSize: stockMapCellSize,
    stockZ,
    sampleStockZ(x: number, y: number): number {
      return sampleStockMapRaw(
        stockZ,
        stockMapWidth,
        stockMapHeight,
        stockMapMinX,
        stockMapMinY,
        stockMapCellSize,
        x,
        y,
      )
    },
  }
  const workerFinalCutZ = (x: number, y: number): number => {
    const surfaceZ = readCachedSurfaceZAt(x, y)
    if (!Number.isFinite(surfaceZ)) return Number.NEGATIVE_INFINITY
    const lifted = surfaceZ + axialLeave
    const pt = { x, y }
    if (!floorPredicates.hasMachinableSurface(pt, lifted)) return Number.NEGATIVE_INFINITY
    return Math.max(lifted, minCutZWithRetained(pt))
  }
  let cachedWorkerIsInsideRegions: ((x: number, y: number) => boolean) | null = null
  const getWorkerIsInsideRegions = (): ((x: number, y: number) => boolean) => {
    if (!cachedWorkerIsInsideRegions) {
      cachedWorkerIsInsideRegions = createPeelRegionContainment(
        setup.regions ?? [],
        setup.rasterMask ?? undefined,
        stockMapCellSize,
      )
    }
    return cachedWorkerIsInsideRegions
  }

  let scanCoordScratch = new Float64Array(4096)

  return {
    run(jobs: readonly ComputeJob<RestPeelScanlineJob>[]) {
      return jobs.map((job) => {
        if (job.payload.mode === 'linkPass') {
          const { passArrayIndex, layerIndex, isFinalPass, spacing, runLengths, runCoords } = job.payload
          const resolvedRuns = unpackPackedPeelRuns(runLengths, runCoords)
          const localStepLevels = new Set<number>()
          const moves = linkCollectedRunsToPassMoves({
            collectedRuns: resolvedRuns,
            stockMap: workerStockMap,
            finalCutZ: workerFinalCutZ,
            effectiveMaxStepdown,
            convexRefineEpsilon: setup.convexRefineEpsilon ?? 1e-3,
            isInsideRegions: getWorkerIsInsideRegions(),
            spacing,
            sampleStep,
            layerIndex,
            isFinalPass,
            safeZ: setup.safeZ ?? 0,
            minCutZAtPoint: minCutZWithRetained,
            outStepLevels: localStepLevels,
          })
          const { packedKinds, packedCoords } = packToolpathMoves6(moves)
          return {
            jobIndex: job.jobIndex,
            payload: {
              mode: 'linkPass' as const,
              passArrayIndex,
              packedKinds,
              packedCoords,
              stepLevelsArr: Float64Array.from(localStepLevels),
            },
          }
        }
        const { passArrayIndex, layerIndex, isFinalPass, minResidual, rows } = job.payload
        const flushRun = (): void => {
          if (currentRunPts >= 2) runLengthsList.push(currentRunPts)
          else coordCursor = runStartCursor
          runStartCursor = coordCursor
          currentRunPts = 0
        }

        const runLengthsList: number[] = []
        let coordCursor = 0
        let runStartCursor = 0
        let currentRunPts = 0
        const pushSampleCoord = (x: number, y: number, z: number, rotX: number): void => {
          if (coordCursor + 4 > scanCoordScratch.length) {
            const next = new Float64Array(Math.max(scanCoordScratch.length * 2, coordCursor + 4096))
            next.set(scanCoordScratch.subarray(0, coordCursor), 0)
            scanCoordScratch = next
          }
          scanCoordScratch[coordCursor] = x
          scanCoordScratch[coordCursor + 1] = y
          scanCoordScratch[coordCursor + 2] = z
          scanCoordScratch[coordCursor + 3] = rotX
          coordCursor += 4
        }

        const sampleWorkerStock = (x: number, y: number): number =>
          sampleStockMapRaw(stockZ, stockMapWidth, stockMapHeight, stockMapMinX, stockMapMinY, stockMapCellSize, x, y)
        const pushSamplePoint = (x: number, y: number, z: number, rotX: number): void => {
          pushSampleCoord(x, y, z, rotX)
          currentRunPts += 1
        }
        for (let ri = 0; ri < rows.length; ri += 1) {
          const rowSpec = rows[ri]
          samplePeelRowIntervals(
            rowSpec.rotY,
            rowSpec.xMinClip,
            rowSpec.xMaxClip,
            rotatedRowEdges,
            rotatedContours,
            sampleStep,
            cosPos,
            sinPos,
            residualGrid,
            stockMapMinX,
            stockMapMinY,
            stockMapCellSize,
            minResidual,
            isFinalPass,
            layerIndex,
            effectiveMaxStepdown,
            sampleWorkerStock,
            workerFinalCutZ,
            pushSamplePoint,
            flushRun,
          )
        }

        return {
          jobIndex: job.jobIndex,
          payload: {
            passArrayIndex,
            runLengths: Int32Array.from(runLengthsList),
            runCoords: scanCoordScratch.slice(0, coordCursor),
          },
        }
      })
    },
  }
}

function linkCollectedRunsToPassMoves(options: {
  readonly collectedRuns: readonly SampledCutPoint[][]
  readonly stockMap: SurfaceStockMapLike
  readonly finalCutZ: (x: number, y: number) => number
  readonly effectiveMaxStepdown: number
  readonly convexRefineEpsilon: number
  readonly isInsideRegions: (x: number, y: number) => boolean
  readonly spacing: number
  readonly sampleStep: number
  readonly layerIndex: number
  readonly isFinalPass: boolean
  readonly safeZ: number
  readonly minCutZAtPoint?: (point: Point) => number
  readonly sourceTag?: string
  readonly outStepLevels: Set<number>
}): ToolpathMove[] {
  const {
    collectedRuns,
    stockMap,
    finalCutZ,
    effectiveMaxStepdown,
    convexRefineEpsilon,
    isInsideRegions,
    spacing,
    sampleStep,
    layerIndex,
    isFinalPass,
    safeZ,
    minCutZAtPoint,
    sourceTag,
    outStepLevels,
  } = options

  const moves: ToolpathMove[] = []
  let pos: ToolpathPoint | null = null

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
  const checkDirectLink = (from: ToolpathPoint, to: ToolpathPoint): { ok: boolean; containmentFailed: boolean } => {
    const dist = Math.hypot(to.x - from.x, to.y - from.y)
    if (dist > linkMaxDistance) return { ok: false, containmentFailed: false }
    const steps = Math.max(2, Math.ceil(dist / sampleStep))
    for (let i = 0; i <= steps; i += 1) {
      const t = i / steps
      const x = from.x + (to.x - from.x) * t
      const y = from.y + (to.y - from.y) * t
      const z = from.z + (to.z - from.z) * t
      if (!isInsideRegions(x, y)) return { ok: false, containmentFailed: true }
      const layerZ = targetZAt(x, y)
      const prevZ = prevZAt(x, y)
      if (!Number.isFinite(layerZ) || !Number.isFinite(prevZ)) return { ok: false, containmentFailed: false }
      if (z < layerZ - STEPDOWN_EPSILON) return { ok: false, containmentFailed: false }
      if (prevZ - z > effectiveMaxStepdown + STEPDOWN_EPSILON) return { ok: false, containmentFailed: false }
    }
    return { ok: true, containmentFailed: false }
  }
  const canLinkDirectly = (from: ToolpathPoint, to: ToolpathPoint): boolean => checkDirectLink(from, to).ok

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
      if (!isInsideRegions(x, y)) return null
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
      if (pt.z >= safeZ || !isInsideRegions(pt.x, pt.y)) return null
    }
    return refinedLink
  }

  if (collectedRuns.length > 0) {
    const nRuns = collectedRuns.length
    const gridCell = Math.max(linkMaxDistance, spacing * 4, 1e-4)
    const runGrid = createRunEndpointSpatialGrid(
      collectedRuns,
      (run) => run[0],
      (run) => run[run.length - 1],
      gridCell,
    )
    const { startX, startY, endX, endY, minEpX, maxEpX, minEpY, maxEpY } = runGrid

    // Coarse 16x16 AABB bucket index for O(1) exact fallback nearest-unused-run lookup.
    const COARSE_DIM = 16
    const COARSE_COUNT = COARSE_DIM * COARSE_DIM
    const spanEpX = Math.max(1e-6, maxEpX - minEpX)
    const spanEpY = Math.max(1e-6, maxEpY - minEpY)
    const invCoarseStepX = (COARSE_DIM - 1e-6) / spanEpX
    const invCoarseStepY = (COARSE_DIM - 1e-6) / spanEpY
    const bucketMinX = new Float64Array(COARSE_COUNT).fill(Infinity)
    const bucketMaxX = new Float64Array(COARSE_COUNT).fill(-Infinity)
    const bucketMinY = new Float64Array(COARSE_COUNT).fill(Infinity)
    const bucketMaxY = new Float64Array(COARSE_COUNT).fill(-Infinity)
    const bucketRuns: number[][] = Array.from({ length: COARSE_COUNT }, () => [])
    const bucketRemaining = new Int32Array(COARSE_COUNT)
    const runBucketA = new Int32Array(nRuns)
    const runBucketB = new Int32Array(nRuns)

    const coarseBucketOf = (x: number, y: number): number => {
      const cx = Math.max(0, Math.min(COARSE_DIM - 1, Math.floor((x - minEpX) * invCoarseStepX)))
      const cy = Math.max(0, Math.min(COARSE_DIM - 1, Math.floor((y - minEpY) * invCoarseStepY)))
      return cy * COARSE_DIM + cx
    }
    const expandCoarse = (b: number, x: number, y: number): void => {
      if (x < bucketMinX[b]) bucketMinX[b] = x
      if (x > bucketMaxX[b]) bucketMaxX[b] = x
      if (y < bucketMinY[b]) bucketMinY[b] = y
      if (y > bucketMaxY[b]) bucketMaxY[b] = y
    }

    for (let i = 0; i < nRuns; i += 1) {
      const bA = coarseBucketOf(startX[i], startY[i])
      const bB = coarseBucketOf(endX[i], endY[i])
      runBucketA[i] = bA
      expandCoarse(bA, startX[i], startY[i])
      bucketRuns[bA].push(i)
      bucketRemaining[bA] += 1
      if (bB !== bA) {
        runBucketB[i] = bB
        expandCoarse(bB, endX[i], endY[i])
        bucketRuns[bB].push(i)
        bucketRemaining[bB] += 1
      } else {
        expandCoarse(bA, endX[i], endY[i])
        runBucketB[i] = -1
      }
    }

    const used = new Uint8Array(nRuns)
    let firstUnusedIdx = 0
    let remainingCount = nRuns
    const maxLinkDistSq = linkMaxDistance * linkMaxDistance

    while (remainingCount > 0) {
      let chosenIdx = -1
      let chosenReverse = false
      let preLifted: SampledCutPoint[] | null = null
      let preDirect = false

      if (pos && pos.z < safeZ) {
        const currentPos = pos
        const found = runGrid.findLinkCandidate(
          currentPos.x,
          currentPos.y,
          maxLinkDistSq,
          used,
          (idx, reverse) => {
            const run = collectedRuns[idx]
            const entryPt = reverse ? run[run.length - 1] : run[0]
            const entryToolPt: ToolpathPoint = { x: entryPt.x, y: entryPt.y, z: entryPt.z }
            const directCheck = checkDirectLink(currentPos, entryToolPt)
            if (directCheck.ok) {
              preDirect = true
              return true
            }
            if (directCheck.containmentFailed) return false
            const lifted = buildLiftedPeelLink(currentPos, entryToolPt)
            if (lifted && lifted.length >= 2) {
              preLifted = lifted
              return true
            }
            return false
          },
        )
        if (found) {
          chosenIdx = found.idx
          chosenReverse = found.reverse
        }
      }

      if (chosenIdx < 0) {
        while (firstUnusedIdx < nRuns && used[firstUnusedIdx]) {
          firstUnusedIdx += 1
        }
        if (!pos) {
          chosenIdx = firstUnusedIdx
          chosenReverse = false
        } else {
          const posX = pos.x
          const posY = pos.y
          let bestDist = Infinity

          const considerRun = (idx: number): void => {
            const dStart = (startX[idx] - posX) ** 2 + (startY[idx] - posY) ** 2
            const dEnd = (endX[idx] - posX) ** 2 + (endY[idx] - posY) ** 2
            const nearest = dStart <= dEnd ? dStart : dEnd
            if (nearest < bestDist || (nearest === bestDist && (chosenIdx < 0 || idx < chosenIdx))) {
              bestDist = nearest
              chosenIdx = idx
              chosenReverse = dEnd < dStart
            }
          }

          considerRun(firstUnusedIdx)

          // Tighten bestDist using the coarse bucket containing (posX, posY) first.
          const homeBucket = coarseBucketOf(posX, posY)
          if (bucketRemaining[homeBucket] > 0) {
            const homeList = bucketRuns[homeBucket]
            for (let k = 0; k < homeList.length; k += 1) {
              const idx = homeList[k]
              if (!used[idx]) considerRun(idx)
            }
          }

          for (let b = 0; b < COARSE_COUNT; b += 1) {
            if (b === homeBucket || bucketRemaining[b] === 0) continue
            const dx = posX < bucketMinX[b] ? bucketMinX[b] - posX : (posX > bucketMaxX[b] ? posX - bucketMaxX[b] : 0)
            const dy = posY < bucketMinY[b] ? bucketMinY[b] - posY : (posY > bucketMaxY[b] ? posY - bucketMaxY[b] : 0)
            if (dx * dx + dy * dy > bestDist) continue
            const list = bucketRuns[b]
            for (let k = 0; k < list.length; k += 1) {
              const idx = list[k]
              if (!used[idx]) considerRun(idx)
            }
          }
        }
      }

      used[chosenIdx] = 1
      bucketRemaining[runBucketA[chosenIdx]] -= 1
      if (runBucketB[chosenIdx] >= 0) {
        bucketRemaining[runBucketB[chosenIdx]] -= 1
      }
      remainingCount -= 1
      const chosen = chosenReverse ? [...collectedRuns[chosenIdx]].reverse() : collectedRuns[chosenIdx]
      const refined = refineConvexRunSegments(chosen, targetZAt, convexRefineEpsilon)
      if (refined.length < 2) continue

      for (const pt of refined) {
        outStepLevels.add(pt.z)
      }

      const entry: ToolpathPoint = { x: refined[0].x, y: refined[0].y, z: refined[0].z }
      const pushLiftedLink = (lifted: readonly SampledCutPoint[]): void => {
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
      }
      if (preLifted && pos && pos.z < safeZ) {
        pushLiftedLink(preLifted)
      } else if (preDirect && pos && pos.z < safeZ) {
        pos = transitionToCutEntry(moves, pos, entry, safeZ, linkMaxDistance, canLinkDirectly)
      } else {
        if (pos && pos.z < safeZ) {
          const directCheck = checkDirectLink(pos, entry)
          if (!directCheck.ok) {
            const lifted = directCheck.containmentFailed ? null : buildLiftedPeelLink(pos, entry)
            if (lifted && lifted.length >= 2) {
              pushLiftedLink(lifted)
            } else {
              pos = retractToSafe(moves, pos, safeZ)
            }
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

function isPeelResidualPointActive(
  residualGrid: PeelResidualGrid | null | undefined,
  minX: number,
  minY: number,
  cellSize: number,
  minResidual: number,
  x: number,
  y: number,
): boolean {
  if (!residualGrid) return true
  const c = Math.floor((x - minX) / cellSize)
  const r = Math.floor((y - minY) / cellSize)
  if (c < residualGrid.cStart || c > residualGrid.cEnd || r < residualGrid.rStart || r > residualGrid.rEnd) {
    return true
  }
  return residualGrid.cellUpperResidual[(r - residualGrid.rStart) * residualGrid.gridW + (c - residualGrid.cStart)] > minResidual
}

function evalPeelSampleZ(
  stock: number,
  targetFinal: number,
  isFinalPass: boolean,
  layerIndex: number,
  effectiveMaxStepdown: number,
): number | null {
  if (isFinalPass) return targetFinal
  if (!isPeelLayerSampleActive(stock, targetFinal, layerIndex, effectiveMaxStepdown)) return null
  const zPeel = peelLayerTargetZ(stock, targetFinal, layerIndex, effectiveMaxStepdown)
  const refStock = layerIndex <= 1
    ? stock
    : peelLayerTargetZ(stock, targetFinal, layerIndex - 1, effectiveMaxStepdown)
  const skipEps = Math.min(PEEL_AIR_SKIP_EPSILON, effectiveMaxStepdown * 1e-3)
  return isPeelAirPoint(zPeel, refStock, skipEps) ? null : zPeel
}

function computePeelScanlineYRange(
  spacing: number,
  staggerOffset: number,
  rotMinY: number,
  rotMaxY: number,
  activeWindow: LayerActiveWindow | null | undefined,
): { readonly startRotY: number; readonly endRotY: number } {
  const phase = (spacing * 0.5 + staggerOffset) % spacing
  const baseStartRotY = rotMinY + phase
  const firstLineIndex = activeWindow
    ? Math.max(0, Math.floor((activeWindow.rotMinY - spacing - baseStartRotY) / spacing))
    : 0
  return {
    startRotY: baseStartRotY + firstLineIndex * spacing,
    endRotY: activeWindow ? Math.min(rotMaxY, activeWindow.rotMaxY + spacing) : rotMaxY,
  }
}

function generateSinglePassMoves(options: {
  readonly stockMap: SurfaceStockMapLike
  readonly finalCutZ: (x: number, y: number) => number
  readonly effectiveMaxStepdown: number
  readonly convexRefineEpsilon: number
  readonly regions: readonly (readonly PeelPoint2D[])[]
  readonly rotatedContours: readonly (readonly PeelPoint2D[])[]
  readonly rotatedRowEdges: RowEdgeIndex | null
  readonly isInsideRegions: (x: number, y: number) => boolean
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
    rotatedContours,
    rotatedRowEdges,
    isInsideRegions,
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

  const { startRotY, endRotY } = computePeelScanlineYRange(spacing, staggerOffset, rotMinY, rotMaxY, activeWindow)

  const collectedRuns: SampledCutPoint[][] = []
  let currentRun: SampledCutPoint[] = []
  const flushSyncRun = (): void => {
    if (currentRun.length >= 2) collectedRuns.push(currentRun)
    currentRun = []
  }
  const pushSyncPoint = (x: number, y: number, z: number, rotX: number): void => {
    currentRun.push({ x, y, z, rotX })
  }
  const sampleSyncStock = (x: number, y: number): number => stockMap.sampleStockZ(x, y)
  const sampleSyncTargetFinal = (x: number, y: number): number => {
    const rawFinal = finalCutZ(x, y)
    if (!Number.isFinite(rawFinal)) return Number.NaN
    return minCutZAtPoint ? Math.max(rawFinal, minCutZAtPoint({ x, y })) : rawFinal
  }
  const xMinClip = activeWindow ? activeWindow.rotMinX - sampleStep : Number.NEGATIVE_INFINITY
  const xMaxClip = activeWindow ? activeWindow.rotMaxX + sampleStep : Number.POSITIVE_INFINITY
  const minResidual = activeWindow?.minResidual ?? Number.NEGATIVE_INFINITY
  for (let rotY = startRotY; rotY < endRotY; rotY += spacing) {
    samplePeelRowIntervals(
      rotY,
      xMinClip,
      xMaxClip,
      rotatedRowEdges,
      rotatedContours,
      sampleStep,
      cosPos,
      sinPos,
      residualGrid,
      stockMap.minX,
      stockMap.minY,
      stockMap.cellSize,
      minResidual,
      isFinalPass,
      layerIndex,
      effectiveMaxStepdown,
      sampleSyncStock,
      sampleSyncTargetFinal,
      pushSyncPoint,
      flushSyncRun,
    )
  }

  return linkCollectedRunsToPassMoves({
    collectedRuns,
    stockMap,
    finalCutZ,
    effectiveMaxStepdown,
    convexRefineEpsilon,
    isInsideRegions,
    spacing,
    sampleStep,
    layerIndex,
    isFinalPass,
    safeZ,
    minCutZAtPoint,
    sourceTag,
    outStepLevels,
  })
}

/**
 * Vectorized WASM SIMD lift of peel move endpoints against `ExactCutterSupport`.
 */
interface DeduplicatedPeelLiftEndpoints {
  readonly endpoints: Array<{ pt: ToolpathPoint; atLeast: number }>
  readonly xs: Float64Array
  readonly ys: Float64Array
  readonly atLeasts: Float64Array
  readonly queryMap: Int32Array
}

function collectUniquePeelLiftEndpoints(
  moves: readonly ToolpathMove[],
  axialLeave: number,
): DeduplicatedPeelLiftEndpoints | null {
  const endpoints: Array<{ pt: ToolpathPoint; atLeast: number }> = []
  for (let i = 0; i < moves.length; i += 1) {
    const m = moves[i]
    if (m.kind === 'rapid') continue
    if (m.kind === 'plunge') {
      endpoints.push({ pt: m.to, atLeast: m.to.z - axialLeave })
      continue
    }
    endpoints.push({ pt: m.from, atLeast: m.from.z - axialLeave })
    endpoints.push({ pt: m.to, atLeast: m.to.z - axialLeave })
  }
  if (endpoints.length === 0) return null

  const uniqueXs: number[] = []
  const uniqueYs: number[] = []
  const uniqueAtLeasts: number[] = []
  const queryMap = new Int32Array(endpoints.length)
  let prevX = Number.NaN
  let prevY = Number.NaN
  let prevAL = Number.NaN
  for (let i = 0; i < endpoints.length; i += 1) {
    const { pt, atLeast } = endpoints[i]
    if (pt.x !== prevX || pt.y !== prevY || atLeast !== prevAL) {
      prevX = pt.x
      prevY = pt.y
      prevAL = atLeast
      uniqueXs.push(pt.x)
      uniqueYs.push(pt.y)
      uniqueAtLeasts.push(atLeast)
    }
    queryMap[i] = uniqueXs.length - 1
  }
  return {
    endpoints,
    xs: Float64Array.from(uniqueXs),
    ys: Float64Array.from(uniqueYs),
    atLeasts: Float64Array.from(uniqueAtLeasts),
    queryMap,
  }
}

function evalSupportTipZs(
  support: ExactCutterSupport | null | undefined,
  xs: Float64Array,
  ys: Float64Array,
  atLeasts: Float64Array,
): Float64Array {
  if (!support) return atLeasts
  if (support.tipZBatch) return support.tipZBatch(xs, ys, atLeasts).tipZs
  const tipZs = new Float64Array(xs.length)
  for (let i = 0; i < xs.length; i += 1) {
    tipZs[i] = support.tipZAt(xs[i], ys[i], atLeasts[i])
  }
  return tipZs
}

function applyPeelEndpointLifts(
  moves: readonly ToolpathMove[],
  collected: DeduplicatedPeelLiftEndpoints,
  tipZs: Float64Array,
  axialLeave: number,
  minCutZAtPoint: ((point: Point) => number) | undefined,
  outStepLevels: Set<number>,
): void {
  const { endpoints, queryMap } = collected
  const liftedPoints = new Set<ToolpathPoint>()
  for (let i = 0; i < endpoints.length; i += 1) {
    const pt = endpoints[i].pt
    const surfaceZ = tipZs[queryMap[i]]
    if (!Number.isFinite(surfaceZ)) continue
    let minZ = surfaceZ + axialLeave
    if (minCutZAtPoint) {
      const floorZ = minCutZAtPoint(pt)
      if (floorZ > minZ) minZ = floorZ
    }
    if (minZ > pt.z) {
      pt.z = minZ
      outStepLevels.add(minZ)
      liftedPoints.add(pt)
    }
  }
  if (liftedPoints.size === 0) return
  let liftedPrevToZ: number | null = null
  for (let i = 0; i < moves.length; i += 1) {
    const m = moves[i]
    if (m.kind === 'rapid') {
      if (liftedPrevToZ !== null && m.from.z !== liftedPrevToZ) {
        m.from.z = liftedPrevToZ
        if (m.to.z < liftedPrevToZ) {
          m.to.z = liftedPrevToZ
        }
      }
      liftedPrevToZ = null
      continue
    }
    liftedPrevToZ = liftedPoints.has(m.to) ? m.to.z : null
  }
}

function runSyncPeelWithOptionalLift(
  options: SurfaceRest3dPeelOptions,
  asyncOptions: SurfaceRest3dPeelAsyncOptions | undefined,
): SurfaceRest3dPeelResult {
  const res = generateSurfaceRest3dPeelMoves(options)
  const hasSupportProvider = asyncOptions?.support !== undefined || asyncOptions?.getSupport !== undefined
  if (hasSupportProvider && res.moves.length > 0) {
    const support = asyncOptions?.support !== undefined
      ? asyncOptions.support
      : asyncOptions?.getSupport?.()
    if (support) {
      liftPeelMovesWithSupportBatch(
        res.moves,
        support,
        asyncOptions?.axialLeave ?? 0,
        options.minCutZAtPoint,
        res.stepLevels,
      )
    }
    return { ...res, alreadySupportLifted: true }
  }
  return hasSupportProvider ? { ...res, alreadySupportLifted: true } : res
}

export function liftPeelMovesWithSupportBatch(
  moves: ToolpathMove[],
  support: ExactCutterSupport,
  axialLeave: number,
  minCutZAtPoint: ((point: Point) => number) | undefined,
  outStepLevels: Set<number>,
): void {
  const collected = collectUniquePeelLiftEndpoints(moves, axialLeave)
  if (!collected) return
  const tipZs = evalSupportTipZs(support, collected.xs, collected.ys, collected.atLeasts)
  applyPeelEndpointLifts(moves, collected, tipZs, axialLeave, minCutZAtPoint, outStepLevels)
}

/**
 * Generate progressive `v_carve_medial`-style peel moves (and optionally the final
 * full-detail pass) over `(stockMap, finalCutZ, tool, effectiveMaxStepdown, spacing, regions)`.
 *
 * When integrating with `[S2a]` (`finishSurface.ts`), pass `includeFinalPass: false`
 * to emit only the `K - 1` peel layers prior to running the full-detail finishing strategy.
 */
interface PreparedSurfaceRest3dPeel {
  readonly plan: SurfaceRest3dPeelPlan
  readonly bbox: BBox2D
  readonly includeFinalPass: boolean
  readonly cosNeg: number
  readonly sinNeg: number
  readonly cosPos: number
  readonly sinPos: number
  readonly rotatedContours: PeelPoint2D[][]
  readonly rotMinY: number
  readonly rotMaxY: number
  readonly sampleStep: number
  readonly convexRefineEpsilon: number
  readonly residualGrid: PeelResidualGrid | null
  readonly isInsideRegions: (x: number, y: number) => boolean
}

function prepareSurfaceRest3dPeel(
  options: SurfaceRest3dPeelOptions,
): { readonly plan: SurfaceRest3dPeelPlan; readonly ready: PreparedSurfaceRest3dPeel | null } {
  const plan = planSurfaceRest3dPeel(options)

  const bbox = computeRegionsBBox(options.regions)
  const includeFinalPass = options.includeFinalPass ?? true
  if (!bbox || !(options.spacing > 0) || !Number.isFinite(options.spacing)) {
    return { plan, ready: null }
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
    return { plan, ready: null }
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
    ? buildPeelResidualGrid(
        options.stockMap,
        options.finalCutZ,
        bbox,
        options.regions,
        options.rasterMask,
        options.precomputedCellFinal,
      )
    : null
  const isInsideRegions = createPeelRegionContainment(options.regions, options.rasterMask, options.stockMap.cellSize)

  return {
    plan,
    ready: {
      plan,
      bbox,
      includeFinalPass,
      cosNeg,
      sinNeg,
      cosPos,
      sinPos,
      rotatedContours,
      rotMinY,
      rotMaxY,
      sampleStep,
      convexRefineEpsilon,
      residualGrid,
      isInsideRegions,
    },
  }
}

interface PeelPassDescriptor {
  readonly layerIndex: number
  readonly isFinalPass: boolean
  readonly spacing: number
  readonly staggerOffset: number
  readonly minResidual: number
  readonly sourceTag?: string
  readonly activeWindow?: LayerActiveWindow | null
}

function buildPeelPassDescriptors(
  plan: SurfaceRest3dPeelPlan,
  options: SurfaceRest3dPeelOptions,
  includeFinalPass: boolean,
  residualGrid: PeelResidualGrid | null,
  cosNeg: number,
  sinNeg: number,
): PeelPassDescriptor[] {
  const passes: PeelPassDescriptor[] = []
  const skipEps = Math.min(PEEL_AIR_SKIP_EPSILON, plan.effectiveMaxStepdown * 1e-3)
  for (const layer of plan.layers) {
    const minResidual = layer.layerIndex * plan.effectiveMaxStepdown + skipEps
    const activeWindow = residualGrid
      ? computeLayerActiveWindow(residualGrid, options.stockMap, minResidual, cosNeg, sinNeg)
      : null
    passes.push({
      layerIndex: layer.layerIndex,
      isFinalPass: false,
      spacing: layer.spacing,
      staggerOffset: layer.staggerOffset,
      minResidual,
      sourceTag: options.operation?.debugToolpath ? `rest3dPeel:layer_${layer.layerIndex}` : undefined,
      activeWindow,
    })
  }
  if (includeFinalPass) {
    passes.push({
      layerIndex: plan.peelPassCount,
      isFinalPass: true,
      spacing: options.spacing,
      staggerOffset: 0,
      minResidual: Number.NEGATIVE_INFINITY,
      sourceTag: options.operation?.debugToolpath ? 'rest3dPeel:final' : undefined,
    })
  }
  return passes
}

export function generateSurfaceRest3dPeelMoves(
  options: SurfaceRest3dPeelOptions,
): SurfaceRest3dPeelResult {
  const stepLevels = new Set<number>()
  const { plan, ready } = prepareSurfaceRest3dPeel(options)
  if (!ready) {
    return { plan, layers: [], moves: [], stepLevels }
  }
  const {
    includeFinalPass,
    cosNeg,
    sinNeg,
    cosPos,
    sinPos,
    rotatedContours,
    rotMinY,
    rotMaxY,
    sampleStep,
    convexRefineEpsilon,
    residualGrid,
    isInsideRegions,
  } = ready
  const rotatedRowEdges = getOrBuildRowEdgeIndex(rotatedContours, options.stockMap.cellSize)
  const passes = buildPeelPassDescriptors(plan, options, includeFinalPass, residualGrid, cosNeg, sinNeg)

  const layerResults: SurfaceRest3dPeelLayerMoves[] = []
  const allMoves: ToolpathMove[] = []

  for (const pass of passes) {
    const layerMoves = generateSinglePassMoves({
      stockMap: options.stockMap,
      finalCutZ: options.finalCutZ,
      effectiveMaxStepdown: plan.effectiveMaxStepdown,
      convexRefineEpsilon,
      regions: options.regions,
      rotatedContours,
      rotatedRowEdges,
      isInsideRegions,
      rotMinY,
      rotMaxY,
      cosPos,
      sinPos,
      spacing: pass.spacing,
      staggerOffset: pass.staggerOffset,
      sampleStep,
      layerIndex: pass.layerIndex,
      isFinalPass: pass.isFinalPass,
      safeZ: options.safeZ,
      minCutZAtPoint: options.minCutZAtPoint,
      sourceTag: pass.sourceTag,
      outStepLevels: stepLevels,
      ...(pass.isFinalPass ? {} : { residualGrid, activeWindow: pass.activeWindow }),
    })
    layerResults.push({
      layerIndex: pass.layerIndex,
      isFinalPass: pass.isFinalPass,
      spacing: pass.spacing,
      staggerOffset: pass.staggerOffset,
      moves: layerMoves,
    })
    appendAll(allMoves, layerMoves)
  }

  return {
    plan,
    layers: layerResults,
    moves: allMoves,
    stepLevels,
  }
}

export async function generateSurfaceRest3dPeelMovesAsync(
  options: SurfaceRest3dPeelOptions,
  asyncOptions?: SurfaceRest3dPeelAsyncOptions,
): Promise<SurfaceRest3dPeelResult> {
  if (asyncOptions?.signal?.aborted) {
    const abortError = new Error('surface rest 3d peel aborted')
    abortError.name = 'AbortError'
    throw abortError
  }

  const floorCompatibleWithWorker = options.minCutZAtPoint === undefined || asyncOptions?.floor !== undefined
  const hasPoolAndSurface = Boolean(
    asyncOptions?.surfaceBatchPool
    && asyncOptions?.surfaceMesh
    && asyncOptions?.heightMap
    && floorCompatibleWithWorker,
  )

  if (!hasPoolAndSurface) {
    return runSyncPeelWithOptionalLift(options, asyncOptions)
  }

  const stepLevels = new Set<number>()
  const { plan, ready } = prepareSurfaceRest3dPeel(options)
  if (!ready) {
    return { plan, layers: [], moves: [], stepLevels }
  }
  const {
    bbox,
    includeFinalPass,
    cosNeg,
    sinNeg,
    cosPos,
    sinPos,
    rotatedContours,
    rotMinY,
    rotMaxY,
    sampleStep,
    convexRefineEpsilon,
    residualGrid,
    isInsideRegions,
  } = ready

  interface AsyncPassDescriptor extends PeelPassDescriptor {
    readonly rows: RestPeelScanlineRowSpec[]
  }

  const passes: AsyncPassDescriptor[] = buildPeelPassDescriptors(
    plan,
    options,
    includeFinalPass,
    residualGrid,
    cosNeg,
    sinNeg,
  ).map((pass) => {
    const rows: RestPeelScanlineRowSpec[] = []
    if (!pass.activeWindow?.empty) {
      const { startRotY, endRotY } = computePeelScanlineYRange(
        pass.spacing,
        pass.staggerOffset,
        rotMinY,
        rotMaxY,
        pass.activeWindow,
      )
      const xMinClip = pass.activeWindow ? pass.activeWindow.rotMinX - sampleStep : Number.NEGATIVE_INFINITY
      const xMaxClip = pass.activeWindow ? pass.activeWindow.rotMaxX + sampleStep : Number.POSITIVE_INFINITY
      for (let rotY = startRotY; rotY < endRotY; rotY += pass.spacing) {
        rows.push({ rotY, xMinClip, xMaxClip })
      }
    }
    return { ...pass, rows }
  })

  let totalRows = 0
  for (let p = 0; p < passes.length; p += 1) totalRows += passes[p].rows.length

  const jobs: ComputeJob<RestPeelScanlineJob>[] = []
  if (totalRows > 0) {
    const rowsPerJob = Math.max(4, Math.ceil(totalRows / 24))
    for (let p = 0; p < passes.length; p += 1) {
      const pass = passes[p]
      for (let start = 0; start < pass.rows.length; start += rowsPerJob) {
        jobs.push({
          jobIndex: jobs.length,
          payload: {
            passArrayIndex: p,
            layerIndex: pass.layerIndex,
            isFinalPass: pass.isFinalPass,
            minResidual: pass.minResidual,
            rows: pass.rows.slice(start, start + rowsPerJob),
          },
        })
      }
    }
  }

  const packedChunksByPass: Array<Array<{ readonly runLengths: Int32Array; readonly runCoords: Float64Array }>> = passes.map(() => [])
  let peelSetup: RestPeelScanlineSetup | null = null
  let peelContextKey: string | undefined
  let dropSetupForLift: RestPlanDropSetup | null = null
  let restDropContextKey: string | undefined

  if (jobs.length >= 2) {
    const surfaceMesh = asyncOptions!.surfaceMesh!
    const heightMap = asyncOptions!.heightMap!
    const resolvedFloor: RestFloorConstraintContext = asyncOptions?.floor ?? EMPTY_SURFACE_FLOOR_CONTEXT
    dropSetupForLift = {
      heightMap,
      positions: surfaceMesh.positions,
      index: surfaceMesh.index,
      tool: options.tool as NormalizedTool,
      axialLeave: asyncOptions?.axialLeave ?? 0,
      floor: resolvedFloor,
      retainedBands: asyncOptions?.retainedBands ?? null,
    }
    restDropContextKey = buildRestDropContextKey(asyncOptions?.contextKey, dropSetupForLift)

    const hmW = heightMap.width
    const hmH = heightMap.height
    const surfaceZColStart = hmW > 0
      ? Math.max(0, Math.min(hmW - 1, Math.floor((bbox.minX - heightMap.originX) / heightMap.cellSize) - 2))
      : 0
    const surfaceZColEnd = hmW > 0
      ? Math.max(surfaceZColStart, Math.min(hmW - 1, Math.ceil((bbox.maxX - heightMap.originX) / heightMap.cellSize) + 2))
      : -1
    const surfaceZRowStart = hmH > 0
      ? Math.max(0, Math.min(hmH - 1, Math.floor((bbox.minY - heightMap.originY) / heightMap.cellSize) - 2))
      : 0
    const surfaceZRowEnd = hmH > 0
      ? Math.max(surfaceZRowStart, Math.min(hmH - 1, Math.ceil((bbox.maxY - heightMap.originY) / heightMap.cellSize) + 2))
      : -1
    const surfaceZWidth = surfaceZColEnd >= surfaceZColStart ? (surfaceZColEnd - surfaceZColStart + 1) : 0
    const surfaceZHeight = surfaceZRowEnd >= surfaceZRowStart ? (surfaceZRowEnd - surfaceZRowStart + 1) : 0
    const surfaceZWindow = new Float64Array(surfaceZWidth * surfaceZHeight)
    surfaceZWindow.fill(Number.NEGATIVE_INFINITY)

    const fullSurfaceZ = options.precomputedCellSurfaceZ ?? getPrecomputedSurfaceZForCellCutZ(options.precomputedCellFinal)
    const missingRows: number[] = []
    const missingCols: number[] = []
    const cc = options.rasterMask?.cellClass
    const ccMatchesHm = Boolean(cc && cc.length === hmW * hmH)

    for (let r = surfaceZRowStart; r <= surfaceZRowEnd; r += 1) {
      const hmRowBase = r * hmW
      const winRowBase = (r - surfaceZRowStart) * surfaceZWidth
      for (let c = surfaceZColStart; c <= surfaceZColEnd; c += 1) {
        const hmIdx = hmRowBase + c
        const winIdx = winRowBase + (c - surfaceZColStart)
        if (fullSurfaceZ && hmIdx < fullSurfaceZ.length && !Number.isNaN(fullSurfaceZ[hmIdx])) {
          surfaceZWindow[winIdx] = fullSurfaceZ[hmIdx]
          continue
        }
        if (ccMatchesHm) {
          let nearRegion = false
          const nr0 = r > 1 ? r - 2 : 0
          const nr1 = r + 2 < hmH ? r + 2 : hmH - 1
          const nc0 = c > 1 ? c - 2 : 0
          const nc1 = c + 2 < hmW ? c + 2 : hmW - 1
          for (let nr = nr0; nr <= nr1 && !nearRegion; nr += 1) {
            const nBase = nr * hmW
            for (let nc = nc0; nc <= nc1; nc += 1) {
              if (cc![nBase + nc] !== 0) {
                nearRegion = true
                break
              }
            }
          }
          if (!nearRegion) continue
        }
        missingRows.push(r)
        missingCols.push(c)
      }
    }

    if (missingRows.length > 0 && asyncOptions?.surfaceBatchPool) {
      const mCount = missingRows.length
      const mBatch = Math.max(1, Math.ceil(mCount / 8))
      const fillJobs = packRestPlanDropCoords(missingRows, missingCols, mBatch)
      const fillRes = await runSurfaceKernelBatch<RestPlanDropSetup, RestPlanDropJob, RestPlanDropResult>(
        asyncOptions.surfaceBatchPool,
        SURFACE_KERNEL_IDS.restPlanDrops,
        dropSetupForLift,
        fillJobs,
        createRestPlanDropKernelInstance,
        { contextKey: restDropContextKey, signal: asyncOptions?.signal, allowSingleJob: true },
      )
      for (let j = 0; j < fillRes.length; j += 1) {
        const jp = fillJobs[j].payload
        const rp = fillRes[j].payload
        if (jp.mode === 'liftEndpoints' || rp.mode === 'liftEndpoints') continue
        for (let k = 0; k < rp.surfaceZs.length; k += 1) {
          const r = jp.cellCoords[k * 2]
          const c = jp.cellCoords[k * 2 + 1]
          surfaceZWindow[(r - surfaceZRowStart) * surfaceZWidth + (c - surfaceZColStart)] = rp.surfaceZs[k]
        }
      }
    }

    peelSetup = {
      stockMapWidth: options.stockMap.width,
      stockMapHeight: options.stockMap.height,
      stockMapMinX: options.stockMap.minX,
      stockMapMinY: options.stockMap.minY,
      stockMapCellSize: options.stockMap.cellSize,
      stockZ: options.stockMap.stockZ,
      hmWidth: hmW,
      hmHeight: hmH,
      hmOriginX: heightMap.originX,
      hmOriginY: heightMap.originY,
      hmCellSize: heightMap.cellSize,
      surfaceZColStart,
      surfaceZRowStart,
      surfaceZWidth,
      surfaceZHeight,
      surfaceZWindow,
      tool: options.tool as NormalizedTool,
      axialLeave: asyncOptions?.axialLeave ?? 0,
      floor: resolvedFloor,
      retainedBands: asyncOptions?.retainedBands ?? null,
      effectiveMaxStepdown: plan.effectiveMaxStepdown,
      sampleStep,
      cosPos,
      sinPos,
      rotatedContours,
      residualGrid,
      regions: options.regions,
      rasterMask: options.rasterMask ?? null,
      convexRefineEpsilon,
      safeZ: options.safeZ,
    }

    const meshFp = exactMeshBufferFingerprint(surfaceMesh.positions, surfaceMesh.index)
    const hmFp = fingerprintHeightMap(heightMap)
    const toolSig = formatSurfaceToolSignature(peelSetup.tool)
    const stockSig = exactTypedViewSignature(peelSetup.stockZ)
    const winSig = exactTypedViewSignature(peelSetup.surfaceZWindow)
    const contourSig = exactContoursSignature(peelSetup.rotatedContours)
    const extraSig = JSON.stringify({
      w: peelSetup.stockMapWidth,
      h: peelSetup.stockMapHeight,
      minX: peelSetup.stockMapMinX,
      minY: peelSetup.stockMapMinY,
      cs: peelSetup.stockMapCellSize,
      stockSig,
      win: [surfaceZColStart, surfaceZRowStart, surfaceZWidth, surfaceZHeight],
      winSig,
      axialLeave: peelSetup.axialLeave,
      stepdown: peelSetup.effectiveMaxStepdown,
      sampleStep: peelSetup.sampleStep,
      cosPos: peelSetup.cosPos,
      sinPos: peelSetup.sinPos,
      contourSig,
      hasResidual: Boolean(peelSetup.residualGrid),
      floor: peelSetup.floor,
      retainedBands: peelSetup.retainedBands,
    })
    peelContextKey = asyncOptions?.contextKey
      ? `${asyncOptions.contextKey}|rps:${meshFp}:${hmFp}:${toolSig}:${extraSig}`
      : `rest-peel:${meshFp}:${hmFp}:${toolSig}:${extraSig}`

    const results = await runSurfaceKernelBatch(
      asyncOptions?.surfaceBatchPool,
      SURFACE_KERNEL_IDS.restPeelScanlines,
      peelSetup,
      jobs,
      createRestPeelScanlineKernelInstance,
      { contextKey: peelContextKey, signal: asyncOptions?.signal },
    )

    for (let i = 0; i < results.length; i += 1) {
      const res = results[i].payload
      if (res.mode === 'linkPass' || res.runLengths.length === 0) continue
      packedChunksByPass[res.passArrayIndex].push({
        runLengths: res.runLengths,
        runCoords: res.runCoords,
      })
    }
  } else {
    return runSyncPeelWithOptionalLift(options, asyncOptions)
  }

  const layerResults: SurfaceRest3dPeelLayerMoves[] = []
  const allMoves: ToolpathMove[] = []

  const mergedPackedByPass: Array<{ readonly runLengths: Int32Array; readonly runCoords: Float64Array }> =
    packedChunksByPass.map((chunks) => mergePackedPassChunks(chunks))
  const nonEmptyPassIndices: number[] = []
  let totalCollectedRuns = 0
  for (let p = 0; p < passes.length; p += 1) {
    const runCnt = mergedPackedByPass[p].runLengths.length
    if (runCnt > 0) {
      nonEmptyPassIndices.push(p)
      totalCollectedRuns += runCnt
    }
  }

  const canParallelLinkPasses = Boolean(
    peelSetup
    && asyncOptions?.surfaceBatchPool
    && nonEmptyPassIndices.length >= 2
    && totalCollectedRuns >= 32
    && floorCompatibleWithWorker,
  )

  let linkedMovesByPass: Array<ToolpathMove[] | null> | null = null
  if (canParallelLinkPasses && peelSetup && asyncOptions?.surfaceBatchPool) {
    const linkJobs: ComputeJob<RestPeelScanlineJob>[] = nonEmptyPassIndices.map((passArrayIndex, jIdx) => {
      const pass = passes[passArrayIndex]
      const packedPass = mergedPackedByPass[passArrayIndex]
      return {
        jobIndex: jIdx,
        payload: {
          mode: 'linkPass' as const,
          passArrayIndex,
          layerIndex: pass.layerIndex,
          isFinalPass: pass.isFinalPass,
          spacing: pass.spacing,
          runLengths: packedPass.runLengths,
          runCoords: packedPass.runCoords,
        },
      }
    })

    const orderedLink = await runSurfaceKernelBatch<
      RestPeelScanlineSetup,
      RestPeelScanlineJob,
      RestPeelScanlineResult
    >(
      asyncOptions.surfaceBatchPool,
      SURFACE_KERNEL_IDS.restPeelScanlines,
      peelSetup,
      linkJobs,
      createRestPeelScanlineKernelInstance,
      { contextKey: peelContextKey, signal: asyncOptions?.signal },
    )

    linkedMovesByPass = passes.map(() => null)
    for (let j = 0; j < orderedLink.length; j += 1) {
      const res = orderedLink[j].payload
      if (res.mode !== 'linkPass') continue
      const pass = passes[res.passArrayIndex]
      const unpacked = unpackToolpathMoves6(res.packedKinds, res.packedCoords, pass.sourceTag)
      for (let si = 0; si < res.stepLevelsArr.length; si += 1) {
        stepLevels.add(res.stepLevelsArr[si])
      }
      linkedMovesByPass[res.passArrayIndex] = unpacked
    }
  }

  const workerMinCutZAtPoint = asyncOptions?.floor !== undefined
    ? createSurfaceSupportAndFloor({
        heightMap: asyncOptions.heightMap!,
        tool: options.tool as NormalizedTool,
        axialLeave: asyncOptions.axialLeave ?? 0,
        floor: asyncOptions.floor,
        retainedBands: asyncOptions.retainedBands ?? null,
      }).minCutZWithRetained
    : options.minCutZAtPoint

  for (let p = 0; p < passes.length; p += 1) {
    const pass = passes[p]
    const preLinked = linkedMovesByPass ? linkedMovesByPass[p] : null
    const packedPass = mergedPackedByPass[p]
    const layerMoves = preLinked
      ?? (packedPass.runLengths.length === 0
        ? []
        : linkCollectedRunsToPassMoves({
            collectedRuns: unpackPackedPeelRuns(packedPass.runLengths, packedPass.runCoords),
            stockMap: options.stockMap,
            finalCutZ: options.finalCutZ,
            effectiveMaxStepdown: plan.effectiveMaxStepdown,
            convexRefineEpsilon,
            isInsideRegions,
            spacing: pass.spacing,
            sampleStep,
            layerIndex: pass.layerIndex,
            isFinalPass: pass.isFinalPass,
            safeZ: options.safeZ,
            minCutZAtPoint: workerMinCutZAtPoint,
            sourceTag: pass.sourceTag,
            outStepLevels: stepLevels,
          }))
    layerResults.push({
      layerIndex: pass.layerIndex,
      isFinalPass: pass.isFinalPass,
      spacing: pass.spacing,
      staggerOffset: pass.staggerOffset,
      moves: layerMoves,
    })
    appendAll(allMoves, layerMoves)
  }

  if (allMoves.length > 0 && peelSetup) {
    const axialLeave = asyncOptions?.axialLeave ?? 0
    const collected = collectUniquePeelLiftEndpoints(allMoves, axialLeave)
    if (collected) {
      const { xs: xsArr, ys: ysArr, atLeasts: alArr } = collected
      const uniqueCount = xsArr.length
      let combinedTipZs: Float64Array | null = null

      // Inline fast-path when caller already holds a warm coordinator support (< 8192 unique points).
      if (uniqueCount < 8192 && asyncOptions?.support !== undefined) {
        combinedTipZs = evalSupportTipZs(asyncOptions.support, xsArr, ysArr, alArr)
      }

      // Dispatch liftEndpoints onto the already-warm surface:rest-plan-drops kernel (0 setup bytes cloned).
      if (!combinedTipZs && dropSetupForLift && asyncOptions?.surfaceBatchPool) {
        const liftBatchSize = uniqueCount <= 512
          ? Math.max(1, Math.ceil(uniqueCount / 4))
          : Math.max(128, Math.ceil(uniqueCount / 24))
        const liftJobs: ComputeJob<RestPlanDropJob>[] = []
        for (let start = 0; start < uniqueCount; start += liftBatchSize) {
          const end = Math.min(uniqueCount, start + liftBatchSize)
          liftJobs.push({
            jobIndex: liftJobs.length,
            payload: {
              mode: 'liftEndpoints',
              xs: xsArr.slice(start, end),
              ys: ysArr.slice(start, end),
              atLeasts: alArr.slice(start, end),
            },
          })
        }
        const orderedLift = await runSurfaceKernelBatch<
          RestPlanDropSetup,
          RestPlanDropJob,
          RestPlanDropResult
        >(
          asyncOptions.surfaceBatchPool,
          SURFACE_KERNEL_IDS.restPlanDrops,
          dropSetupForLift,
          liftJobs,
          createRestPlanDropKernelInstance,
          { contextKey: restDropContextKey, signal: asyncOptions?.signal, allowSingleJob: true },
        )

        combinedTipZs = new Float64Array(uniqueCount)
        let writeOffset = 0
        for (let j = 0; j < orderedLift.length; j += 1) {
          const res = orderedLift[j].payload
          if (res.mode !== 'liftEndpoints') continue
          combinedTipZs.set(res.tipZs, writeOffset)
          writeOffset += res.tipZs.length
        }
      }

      if (!combinedTipZs) {
        const fallbackSupport = asyncOptions?.support !== undefined
          ? asyncOptions.support
          : asyncOptions?.getSupport?.()
        combinedTipZs = evalSupportTipZs(fallbackSupport, xsArr, ysArr, alArr)
      }

      applyPeelEndpointLifts(allMoves, collected, combinedTipZs, axialLeave, workerMinCutZAtPoint, stepLevels)
    }
  }

  return {
    plan,
    layers: layerResults,
    moves: allMoves,
    stepLevels,
    alreadySupportLifted: true,
  }
}
