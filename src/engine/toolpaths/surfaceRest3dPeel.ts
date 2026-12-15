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
import { appendAll } from './appendAll'
import { fingerprintHeightMap, type ExactCutterSupport } from './exactCutterSupport'
import { exactMeshBufferFingerprint } from './workerGeometryCache'
import type { HeightMap } from './finishSurfaceParallel'
import { safeSubtractBottomZAtPoint, tabTopZAtPoint, unionClipperPaths } from './modelProtection'
import { retractToSafe, transitionToCutEntry } from './pocket'
import { buildRetainedMaterialCheck, type RetainedMaterial, type RetainedMaterialCheck } from './retainedMaterial'
import {
  SURFACE_KERNEL_IDS,
  runSurfaceKernelBatch,
  type SurfaceComputePoolProvider,
} from './surfaceParallelKernels'
import type {
  PeelRegionRasterMask,
  RestExpandedTabFootprint,
  RestFloorConstraintContext,
  RestPlanDropJob,
  RestPlanDropResult,
  RestPlanDropSetup,
  RestRetainedBand,
} from './surfaceRest3d'
import type { ClipperPath, NormalizedTool, ToolpathMove, ToolpathPoint } from './types'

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

function computeConvexRefineEpsilon(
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

export function getPrecomputedSurfaceZForCellCutZ(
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

function packPeelRunsToBuffers(
  runs: readonly (readonly SampledCutPoint[])[],
): { runLengths: Int32Array; runCoords: Float64Array } {
  const runLengths = new Int32Array(runs.length)
  let totalPts = 0
  for (let r = 0; r < runs.length; r += 1) {
    runLengths[r] = runs[r].length
    totalPts += runs[r].length
  }
  const runCoords = new Float64Array(totalPts * 4)
  let cursor = 0
  for (let r = 0; r < runs.length; r += 1) {
    const run = runs[r]
    for (let i = 0; i < run.length; i += 1) {
      const pt = run[i]
      const off = cursor * 4
      runCoords[off] = pt.x
      runCoords[off + 1] = pt.y
      runCoords[off + 2] = pt.z
      runCoords[off + 3] = pt.rotX
      cursor += 1
    }
  }
  return { runLengths, runCoords }
}

function exactTypedViewSignature(bytesView: ArrayBufferView): string {
  const byteLen = bytesView.byteLength
  if (byteLen === 0) return '0'
  let h1 = (0x811c9dc5 ^ byteLen) | 0
  let h2 = (0x9e3779b9 ^ byteLen) | 0
  const wordLen = byteLen >>> 2
  if ((bytesView.byteOffset & 3) === 0 && wordLen * 4 === byteLen) {
    const words = new Uint32Array(bytesView.buffer, bytesView.byteOffset, wordLen)
    for (let i = 0; i < wordLen; i += 1) {
      const w = words[i]
      h1 = Math.imul(h1 ^ w, 0x01000193)
      h2 = Math.imul(h2 ^ (w + i), 0x85ebca6b)
    }
  } else {
    const u8 = new Uint8Array(bytesView.buffer, bytesView.byteOffset, byteLen)
    for (let i = 0; i < byteLen; i += 1) {
      const b = u8[i]
      h1 = Math.imul(h1 ^ b, 0x01000193)
      h2 = Math.imul(h2 ^ (b + i), 0x85ebca6b)
    }
  }
  return `${byteLen}:${(h1 >>> 0).toString(16)}-${(h2 >>> 0).toString(16)}`
}

const PEEL_HASH_F64 = new Float64Array(1)
const PEEL_HASH_U32 = new Uint32Array(PEEL_HASH_F64.buffer)

function exactContoursSignature(contours: readonly (readonly PeelPoint2D[])[]): string {
  let h1 = (0x811c9dc5 ^ contours.length) | 0
  let h2 = (0x9e3779b9 ^ contours.length) | 0
  let totalPts = 0
  for (let c = 0; c < contours.length; c += 1) {
    const loop = contours[c]
    totalPts += loop.length
    h1 = Math.imul(h1 ^ loop.length, 0x01000193)
    h2 = Math.imul(h2 ^ (loop.length + c), 0x85ebca6b)
    for (let p = 0; p < loop.length; p += 1) {
      PEEL_HASH_F64[0] = loop[p].x
      h1 = Math.imul(h1 ^ PEEL_HASH_U32[0], 0x01000193)
      h2 = Math.imul(h2 ^ PEEL_HASH_U32[1], 0x85ebca6b)
      PEEL_HASH_F64[0] = loop[p].y
      h1 = Math.imul(h1 ^ PEEL_HASH_U32[1], 0x01000193)
      h2 = Math.imul(h2 ^ PEEL_HASH_U32[0], 0x85ebca6b)
    }
  }
  return `${contours.length}:${totalPts}:${(h1 >>> 0).toString(16)}-${(h2 >>> 0).toString(16)}`
}

function doesMinCutZMatchWorkerFloor(
  options: SurfaceRest3dPeelOptions,
  asyncOptions: SurfaceRest3dPeelAsyncOptions | undefined,
): boolean {
  if (options.minCutZAtPoint === undefined) return true
  if (asyncOptions?.floor === undefined) return false
  const bbox = computeRegionsBBox(options.regions)
  if (!bbox) return true
  const floorPreds = buildPeelFloorPredicates(asyncOptions.floor)
  const retainedCheck = reconstructPeelRetainedCheck(
    asyncOptions.retainedBands ?? null,
    options.tool as NormalizedTool,
    asyncOptions.axialLeave ?? 0,
  )
  const workerFn = (pt: Point): number => {
    const base = floorPreds.minCutZAtPoint(pt)
    return retainedCheck ? Math.max(base, retainedCheck.requiredTipZ(pt.x, pt.y)) : base
  }
  for (let ix = 0; ix <= 2; ix += 1) {
    const x = bbox.minX + ((bbox.maxX - bbox.minX) * ix) / 2
    for (let iy = 0; iy <= 2; iy += 1) {
      const y = bbox.minY + ((bbox.maxY - bbox.minY) * iy) / 2
      const pt = { x, y }
      const expected = options.minCutZAtPoint(pt)
      const actual = workerFn(pt)
      if (expected !== actual && !(Number.isFinite(expected) && Number.isFinite(actual) && Math.abs(expected - actual) <= 1e-6)) {
        return false
      }
    }
  }
  return true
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
  const tb = dropSetup.tool.taperedBall
  const toolSig = `${dropSetup.tool.type}:${dropSetup.tool.diameter}:${dropSetup.tool.radius}:${dropSetup.tool.vBitAngle ?? 'none'}:${tb ? `${tb.outerRadius},${tb.tipRadius},${tb.taperAngle},${tb.cuttingLength ?? 0}` : 'none'}`
  const extraSig = JSON.stringify({
    axialLeave: dropSetup.axialLeave,
    floor: dropSetup.floor,
    retainedBands: dropSetup.retainedBands,
  })
  return baseContextKey
    ? `${baseContextKey}|rpd:${meshFp}:${hmFp}:${toolSig}:${extraSig}`
    : `rest-plan-drops:${meshFp}:${hmFp}:${toolSig}:${extraSig}`
}

export interface SurfaceRest3dPeelAsyncOptions {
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

export interface RestPeelScanlineRowSpec {
  readonly rotY: number
  readonly xMinClip: number
  readonly xMaxClip: number
}

export interface RestPeelScanlineRunJob {
  readonly mode?: 'scanlines'
  readonly passArrayIndex: number
  readonly layerIndex: number
  readonly isFinalPass: boolean
  readonly minResidual: number
  readonly rows: readonly RestPeelScanlineRowSpec[]
}

export interface RestPeelLiftEndpointsJob {
  readonly mode: 'liftEndpoints'
  readonly xs: Float64Array
  readonly ys: Float64Array
  readonly atLeasts: Float64Array
}

export interface RestPeelLinkPassJob {
  readonly mode: 'linkPass'
  readonly passArrayIndex: number
  readonly layerIndex: number
  readonly isFinalPass: boolean
  readonly spacing: number
  readonly runLengths?: Int32Array
  readonly runCoords?: Float64Array
  readonly runs?: readonly SampledCutPoint[][]
}

export type RestPeelScanlineJob =
  | RestPeelScanlineRunJob
  | RestPeelLiftEndpointsJob
  | RestPeelLinkPassJob

export interface RestPeelScanlineRunResult {
  readonly mode?: 'scanlines'
  readonly passArrayIndex: number
  readonly runLengths: Int32Array
  readonly runCoords: Float64Array
  readonly runs?: SampledCutPoint[][]
}

export interface RestPeelLiftEndpointsResult {
  readonly mode: 'liftEndpoints'
  readonly tipZs: Float64Array
}

export interface RestPeelLinkPassResult {
  readonly mode: 'linkPass'
  readonly passArrayIndex: number
  readonly packedKinds: Uint8Array
  readonly packedCoords: Float64Array
  readonly stepLevelsArr: Float64Array
}

export type RestPeelScanlineResult =
  | RestPeelScanlineRunResult
  | RestPeelLiftEndpointsResult
  | RestPeelLinkPassResult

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
 * Air-skipping predicate: skip points where `z_peel,k >= referenceStockZ - 1e-4`.
 */
export function isPeelAirPoint(peelZ: number, referenceStockZ: number): boolean {
  if (!Number.isFinite(peelZ) || !Number.isFinite(referenceStockZ)) return true
  return peelZ >= referenceStockZ - PEEL_AIR_SKIP_EPSILON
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

  if (
    options.regions.length === 0
    || !(effectiveMaxStepdown > 1e-6)
    || !Number.isFinite(effectiveMaxStepdown)
    || !(maxResidualDepth > effectiveMaxStepdown)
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
  if (!rowEdges) return scanlineIntervalsForPeelContours(rotatedContours, rotY)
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
  targetZAt: (x: number, y: number) => number,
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
      const surfaceZ = targetZAt(px, py)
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
        const splitZ = bestViolation > convexRefineEpsilon
          ? bestSurfaceZ
          : targetZAt(a.x + (b.x - a.x) * splitT, a.y + (b.y - a.y) * splitT)
        if (Number.isFinite(splitZ)) {
          const mid: SampledCutPoint = {
            x: a.x + (b.x - a.x) * splitT,
            y: a.y + (b.y - a.y) * splitT,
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

const PEEL_RETAINED_BAND_Z_EPSILON = 1e-9
const PEEL_UNMACHINABLE_SURFACE_EPSILON = 1e-6

function buildPeelFloorPredicates(floor: RestFloorConstraintContext): {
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
    || liftedSurfaceZ >= subtractFloorAtPoint(point) - PEEL_UNMACHINABLE_SURFACE_EPSILON
  return { minCutZAtPoint, hasMachinableSurface }
}

function reconstructPeelRetainedCheck(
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
      while (count < byTop.length && byTop[count].topZ > z + PEEL_RETAINED_BAND_Z_EPSILON) count += 1
      return count === 0 ? [] : above[count - 1]
    },
  }
  return buildRetainedMaterialCheck(material, tool, axialLeave)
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

  const floorPredicates = buildPeelFloorPredicates(floor)
  const retainedCheck = reconstructPeelRetainedCheck(retainedBands, tool, axialLeave)
  const rotatedRowEdges = getOrBuildRowEdgeIndex(rotatedContours, stockMapCellSize)

  const minCutZWithRetained = (point: Point): number => {
    const base = floorPredicates.minCutZAtPoint(point)
    return retainedCheck ? Math.max(base, retainedCheck.requiredTipZ(point.x, point.y)) : base
  }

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
        if (job.payload.mode === 'liftEndpoints') {
          return {
            jobIndex: job.jobIndex,
            payload: { mode: 'liftEndpoints' as const, tipZs: new Float64Array(job.payload.atLeasts) },
          }
        }
        if (job.payload.mode === 'linkPass') {
          const { passArrayIndex, layerIndex, isFinalPass, spacing, runLengths, runCoords, runs } = job.payload
          const resolvedRuns = runLengths && runCoords
            ? unpackPackedPeelRuns(runLengths, runCoords)
            : (runs ?? [])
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
          const packedKinds = new Uint8Array(moves.length)
          const packedCoords = new Float64Array(moves.length * 6)
          for (let mi = 0; mi < moves.length; mi += 1) {
            const m = moves[mi]
            packedKinds[mi] = m.kind === 'rapid' ? 0 : m.kind === 'plunge' ? 1 : 2
            const off = mi * 6
            packedCoords[off] = m.from.x
            packedCoords[off + 1] = m.from.y
            packedCoords[off + 2] = m.from.z
            packedCoords[off + 3] = m.to.x
            packedCoords[off + 4] = m.to.y
            packedCoords[off + 5] = m.to.z
          }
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
        const isPointPossiblyActive = (x: number, y: number): boolean => {
          if (!residualGrid || isFinalPass) return true
          const c = Math.floor((x - stockMapMinX) / stockMapCellSize)
          const r = Math.floor((y - stockMapMinY) / stockMapCellSize)
          if (c < residualGrid.cStart || c > residualGrid.cEnd || r < residualGrid.rStart || r > residualGrid.rEnd) {
            return true
          }
          const idx = (r - residualGrid.rStart) * residualGrid.gridW + (c - residualGrid.cStart)
          return residualGrid.cellUpperResidual[idx] > minResidual
        }

        const runLengthsList: number[] = []
        let coordCursor = 0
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

        for (let ri = 0; ri < rows.length; ri += 1) {
          const rowSpec = rows[ri]
          const rotY = rowSpec.rotY
          const intervals = scanlineIntervalsWithRowEdges(rotatedRowEdges, rotatedContours, rotY)
          for (let ii = 0; ii < intervals.length; ii += 1) {
            const rawX1 = intervals[ii][0]
            const rawX2 = intervals[ii][1]
            const x1 = rawX1 > rowSpec.xMinClip ? rawX1 : rowSpec.xMinClip
            const x2 = rawX2 < rowSpec.xMaxClip ? rawX2 : rowSpec.xMaxClip
            if (!(x2 - x1 > 1e-9)) continue
            const count = Math.min(MAX_SAMPLES_PER_INTERVAL, Math.max(2, Math.ceil((x2 - x1) / sampleStep)))
            let runStartCursor = coordCursor
            let currentRunPts = 0

            for (let i = 0; i <= count; i += 1) {
              const rotX = x1 + ((x2 - x1) * i) / count
              const x = rotX * cosPos - rotY * sinPos
              const y = rotX * sinPos + rotY * cosPos
              if (!isPointPossiblyActive(x, y)) {
                if (currentRunPts >= 2) runLengthsList.push(currentRunPts)
                else coordCursor = runStartCursor
                runStartCursor = coordCursor
                currentRunPts = 0
                continue
              }
              const stock = sampleStockMapRaw(
                stockZ,
                stockMapWidth,
                stockMapHeight,
                stockMapMinX,
                stockMapMinY,
                stockMapCellSize,
                x,
                y,
              )
              if (!Number.isFinite(stock)) {
                if (currentRunPts >= 2) runLengthsList.push(currentRunPts)
                else coordCursor = runStartCursor
                runStartCursor = coordCursor
                currentRunPts = 0
                continue
              }
              const surfaceZ = readCachedSurfaceZAt(x, y)
              if (!Number.isFinite(surfaceZ)) {
                if (currentRunPts >= 2) runLengthsList.push(currentRunPts)
                else coordCursor = runStartCursor
                runStartCursor = coordCursor
                currentRunPts = 0
                continue
              }
              const lifted = surfaceZ + axialLeave
              const pt = { x, y }
              if (!floorPredicates.hasMachinableSurface(pt, lifted)) {
                if (currentRunPts >= 2) runLengthsList.push(currentRunPts)
                else coordCursor = runStartCursor
                runStartCursor = coordCursor
                currentRunPts = 0
                continue
              }
              const targetFinal = Math.max(lifted, minCutZWithRetained(pt))
              if (isFinalPass) {
                pushSampleCoord(x, y, targetFinal, rotX)
                currentRunPts += 1
                continue
              }
              const zPeel = peelLayerTargetZ(stock, targetFinal, layerIndex, effectiveMaxStepdown)
              const refStock = layerIndex <= 1
                ? stock
                : peelLayerTargetZ(stock, targetFinal, layerIndex - 1, effectiveMaxStepdown)
              if (isPeelAirPoint(zPeel, stock) || isPeelAirPoint(zPeel, refStock)) {
                if (currentRunPts >= 2) runLengthsList.push(currentRunPts)
                else coordCursor = runStartCursor
                runStartCursor = coordCursor
                currentRunPts = 0
                continue
              }
              pushSampleCoord(x, y, zPeel, rotX)
              currentRunPts += 1
            }
            if (currentRunPts >= 2) runLengthsList.push(currentRunPts)
            else coordCursor = runStartCursor
          }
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
    const invGridCell = 1 / gridCell

    const startX = new Float64Array(nRuns)
    const startY = new Float64Array(nRuns)
    const endX = new Float64Array(nRuns)
    const endY = new Float64Array(nRuns)
    const startGx = new Int32Array(nRuns)
    const startGy = new Int32Array(nRuns)
    const endGx = new Int32Array(nRuns)
    const endGy = new Int32Array(nRuns)

    let minEpX = Infinity
    let maxEpX = -Infinity
    let minEpY = Infinity
    let maxEpY = -Infinity
    let minGx = 0x7fffffff
    let maxGx = -0x7fffffff
    let minGy = 0x7fffffff
    let maxGy = -0x7fffffff

    for (let i = 0; i < nRuns; i += 1) {
      const run = collectedRuns[i]
      const s = run[0]
      const e = run[run.length - 1]
      startX[i] = s.x
      startY[i] = s.y
      endX[i] = e.x
      endY[i] = e.y
      if (s.x < minEpX) minEpX = s.x
      if (s.x > maxEpX) maxEpX = s.x
      if (e.x < minEpX) minEpX = e.x
      if (e.x > maxEpX) maxEpX = e.x
      if (s.y < minEpY) minEpY = s.y
      if (s.y > maxEpY) maxEpY = s.y
      if (e.y < minEpY) minEpY = e.y
      if (e.y > maxEpY) maxEpY = e.y
      const sgx = Math.floor(s.x * invGridCell)
      const sgy = Math.floor(s.y * invGridCell)
      const egx = Math.floor(e.x * invGridCell)
      const egy = Math.floor(e.y * invGridCell)
      startGx[i] = sgx
      startGy[i] = sgy
      endGx[i] = egx
      endGy[i] = egy
      if (sgx < minGx) minGx = sgx
      if (sgx > maxGx) maxGx = sgx
      if (egx < minGx) minGx = egx
      if (egx > maxGx) maxGx = egx
      if (sgy < minGy) minGy = sgy
      if (sgy > maxGy) maxGy = sgy
      if (egy < minGy) minGy = egy
      if (egy > maxGy) maxGy = egy
    }

    const gridSpanY = Math.max(4, maxGy - minGy + 5)
    const endpointGrid = new Map<number, Array<{ idx: number; reverse: boolean }>>()
    const gridKey = (gx: number, gy: number): number => (gx - minGx + 2) * gridSpanY + (gy - minGy + 2)
    const addEndpoint = (gx: number, gy: number, idx: number, reverse: boolean): void => {
      const key = gridKey(gx, gy)
      let bucket = endpointGrid.get(key)
      if (!bucket) {
        bucket = []
        endpointGrid.set(key, bucket)
      }
      bucket.push({ idx, reverse })
    }
    for (let i = 0; i < nRuns; i += 1) {
      addEndpoint(startGx[i], startGy[i], i, false)
      addEndpoint(endGx[i], endGy[i], i, true)
    }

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
    const candidates: Array<{ idx: number; reverse: boolean; distSq: number }> = []

    while (remainingCount > 0) {
      let chosenIdx = -1
      let chosenReverse = false
      let preLifted: SampledCutPoint[] | null = null
      let preDirect = false

      if (pos && pos.z < safeZ) {
        const gx = Math.floor(pos.x * invGridCell)
        const gy = Math.floor(pos.y * invGridCell)
        candidates.length = 0
        for (let dy = -1; dy <= 1; dy += 1) {
          const ky = gy + dy
          if (ky < minGy - 1 || ky > maxGy + 1) continue
          for (let dx = -1; dx <= 1; dx += 1) {
            const kx = gx + dx
            if (kx < minGx - 1 || kx > maxGx + 1) continue
            const bucket = endpointGrid.get(gridKey(kx, ky))
            if (!bucket) continue
            for (let bi = 0; bi < bucket.length; bi += 1) {
              const ep = bucket[bi]
              const idx = ep.idx
              if (used[idx]) continue
              const px = ep.reverse ? endX[idx] : startX[idx]
              const py = ep.reverse ? endY[idx] : startY[idx]
              const d2 = (px - pos.x) ** 2 + (py - pos.y) ** 2
              if (d2 <= maxLinkDistSq) {
                candidates.push({ idx, reverse: ep.reverse, distSq: d2 })
              }
            }
          }
        }
        candidates.sort((a, b) => a.distSq - b.distSq)
        for (let ci = 0; ci < candidates.length; ci += 1) {
          const cand = candidates[ci]
          const run = collectedRuns[cand.idx]
          const entryPt = cand.reverse ? run[run.length - 1] : run[0]
          const entryToolPt: ToolpathPoint = { x: entryPt.x, y: entryPt.y, z: entryPt.z }
          const directCheck = checkDirectLink(pos, entryToolPt)
          if (directCheck.ok) {
            chosenIdx = cand.idx
            chosenReverse = cand.reverse
            preDirect = true
            break
          }
          if (directCheck.containmentFailed) continue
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
        if (pos && pos.z < safeZ) {
          const directCheck = checkDirectLink(pos, entry)
          if (!directCheck.ok) {
            const lifted = directCheck.containmentFailed ? null : buildLiftedPeelLink(pos, entry)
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

  const phase = (spacing * 0.5 + staggerOffset) % spacing
  const baseStartRotY = rotMinY + phase
  const firstLineIndex = activeWindow
    ? Math.max(0, Math.floor((activeWindow.rotMinY - spacing - baseStartRotY) / spacing))
    : 0
  const startRotY = baseStartRotY + firstLineIndex * spacing
  const endRotY = activeWindow ? Math.min(rotMaxY, activeWindow.rotMaxY + spacing) : rotMaxY

  const collectedRuns: SampledCutPoint[][] = []
  for (let rotY = startRotY; rotY < endRotY; rotY += spacing) {
    const intervals = scanlineIntervalsWithRowEdges(rotatedRowEdges, rotatedContours, rotY)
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

        const zPeel = peelLayerTargetZ(stock, targetFinal, layerIndex, effectiveMaxStepdown)
        const refStock = layerIndex <= 1
          ? stock
          : peelLayerTargetZ(stock, targetFinal, layerIndex - 1, effectiveMaxStepdown)
        if (isPeelAirPoint(zPeel, stock) || isPeelAirPoint(zPeel, refStock)) {
          if (currentRun.length >= 2) collectedRuns.push(currentRun)
          currentRun = []
          continue
        }
        currentRun.push({ x, y, z: zPeel, rotX })
      }
      if (currentRun.length >= 2) collectedRuns.push(currentRun)
    }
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
export function liftPeelMovesWithSupportBatch(
  moves: ToolpathMove[],
  support: ExactCutterSupport,
  axialLeave: number,
  minCutZAtPoint: ((point: Point) => number) | undefined,
  outStepLevels: Set<number>,
): void {
  if (moves.length === 0) return

  const endpoints: Array<{ pt: ToolpathPoint; atLeast: number }> = []
  let lastX = Number.NaN
  let lastY = Number.NaN
  let lastAtLeast = Number.NaN
  const pushPoint = (pt: ToolpathPoint): void => {
    const atLeast = pt.z - axialLeave
    if (pt.x === lastX && pt.y === lastY && atLeast === lastAtLeast) {
      endpoints.push({ pt, atLeast })
      return
    }
    lastX = pt.x
    lastY = pt.y
    lastAtLeast = atLeast
    endpoints.push({ pt, atLeast })
  }

  for (let i = 0; i < moves.length; i += 1) {
    const m = moves[i]
    if (m.kind === 'rapid') continue
    if (m.kind === 'plunge') {
      pushPoint(m.to)
      continue
    }
    pushPoint(m.from)
    pushPoint(m.to)
  }

  if (endpoints.length === 0) return

  // Deduplicate consecutive identical (x, y, atLeast) queries before tipZBatch.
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

  let tipZs: Float64Array
  if (support.tipZBatch) {
    tipZs = support.tipZBatch(
      Float64Array.from(uniqueXs),
      Float64Array.from(uniqueYs),
      Float64Array.from(uniqueAtLeasts),
    ).tipZs
  } else {
    tipZs = new Float64Array(uniqueXs.length)
    for (let i = 0; i < uniqueXs.length; i += 1) {
      tipZs[i] = support.tipZAt(uniqueXs[i], uniqueYs[i], uniqueAtLeasts[i])
    }
  }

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
    }
  }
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
    rasterMask: options.rasterMask,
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
    ? buildPeelResidualGrid(
        options.stockMap,
        options.finalCutZ,
        bbox,
        options.regions,
        options.rasterMask,
        options.precomputedCellFinal,
      )
    : null
  const rotatedRowEdges = getOrBuildRowEdgeIndex(rotatedContours, options.stockMap.cellSize)
  const isInsideRegions = createPeelRegionContainment(options.regions, options.rasterMask, options.stockMap.cellSize)

  const layerResults: SurfaceRest3dPeelLayerMoves[] = []
  const allMoves: ToolpathMove[] = []

  for (const layer of plan.layers) {
    const sourceTag = options.operation?.debugToolpath
      ? `rest3dPeel:layer_${layer.layerIndex}`
      : undefined
    const minResidualForLayer = (layer.layerIndex - 1) * plan.effectiveMaxStepdown + PEEL_AIR_SKIP_EPSILON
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
      rotatedRowEdges,
      isInsideRegions,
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
      rotatedRowEdges,
      isInsideRegions,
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

export async function generateSurfaceRest3dPeelMovesAsync(
  options: SurfaceRest3dPeelOptions,
  asyncOptions?: SurfaceRest3dPeelAsyncOptions,
): Promise<SurfaceRest3dPeelResult> {
  if (asyncOptions?.signal?.aborted) {
    const abortError = new Error('surface rest 3d peel aborted')
    abortError.name = 'AbortError'
    throw abortError
  }

  const floorCompatibleWithWorker = doesMinCutZMatchWorkerFloor(options, asyncOptions)
  const hasPoolAndSurface = Boolean(
    asyncOptions?.surfaceBatchPool
    && asyncOptions?.surfaceMesh
    && asyncOptions?.heightMap
    && floorCompatibleWithWorker,
  )

  if (!hasPoolAndSurface) {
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
    rasterMask: options.rasterMask,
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

  interface PassDescriptor {
    readonly layerIndex: number
    readonly isFinalPass: boolean
    readonly spacing: number
    readonly staggerOffset: number
    readonly minResidual: number
    readonly sourceTag?: string
    readonly rows: RestPeelScanlineRowSpec[]
  }

  const passes: PassDescriptor[] = []
  for (const layer of plan.layers) {
    const minResidual = (layer.layerIndex - 1) * plan.effectiveMaxStepdown + PEEL_AIR_SKIP_EPSILON
    const activeWindow = residualGrid
      ? computeLayerActiveWindow(residualGrid, options.stockMap, minResidual, cosNeg, sinNeg)
      : null
    const rows: RestPeelScanlineRowSpec[] = []
    if (!activeWindow?.empty) {
      const phase = (layer.spacing * 0.5 + layer.staggerOffset) % layer.spacing
      const baseStartRotY = rotMinY + phase
      const firstLineIndex = activeWindow
        ? Math.max(0, Math.floor((activeWindow.rotMinY - layer.spacing - baseStartRotY) / layer.spacing))
        : 0
      const startRotY = baseStartRotY + firstLineIndex * layer.spacing
      const endRotY = activeWindow ? Math.min(rotMaxY, activeWindow.rotMaxY + layer.spacing) : rotMaxY
      const xMinClip = activeWindow ? activeWindow.rotMinX - sampleStep : Number.NEGATIVE_INFINITY
      const xMaxClip = activeWindow ? activeWindow.rotMaxX + sampleStep : Number.POSITIVE_INFINITY
      for (let rotY = startRotY; rotY < endRotY; rotY += layer.spacing) {
        rows.push({ rotY, xMinClip, xMaxClip })
      }
    }
    passes.push({
      layerIndex: layer.layerIndex,
      isFinalPass: false,
      spacing: layer.spacing,
      staggerOffset: layer.staggerOffset,
      minResidual,
      sourceTag: options.operation?.debugToolpath ? `rest3dPeel:layer_${layer.layerIndex}` : undefined,
      rows,
    })
  }

  if (includeFinalPass) {
    const finalLayerIndex = plan.peelPassCount
    const rows: RestPeelScanlineRowSpec[] = []
    const phase = (options.spacing * 0.5) % options.spacing
    for (let rotY = rotMinY + phase; rotY < rotMaxY; rotY += options.spacing) {
      rows.push({ rotY, xMinClip: Number.NEGATIVE_INFINITY, xMaxClip: Number.POSITIVE_INFINITY })
    }
    passes.push({
      layerIndex: finalLayerIndex,
      isFinalPass: true,
      spacing: options.spacing,
      staggerOffset: 0,
      minResidual: Number.NEGATIVE_INFINITY,
      sourceTag: options.operation?.debugToolpath ? 'rest3dPeel:final' : undefined,
      rows,
    })
  }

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
    const resolvedFloor: RestFloorConstraintContext = asyncOptions?.floor ?? {
      stockFloor: Number.NEGATIVE_INFINITY,
      effectiveBottom: Number.NEGATIVE_INFINITY,
      tabFootprints: [],
      relatedSubtracts: [],
    }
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
      const fillJobs: ComputeJob<RestPlanDropJob>[] = []
      for (let start = 0; start < mCount; start += mBatch) {
        const end = Math.min(mCount, start + mBatch)
        const cellCoords = new Int32Array((end - start) * 2)
        for (let i = start; i < end; i += 1) {
          cellCoords[(i - start) * 2] = missingRows[i]
          cellCoords[(i - start) * 2 + 1] = missingCols[i]
        }
        fillJobs.push({ jobIndex: fillJobs.length, payload: { cellCoords } })
      }
      if (fillJobs.length === 1) {
        fillJobs.push({ jobIndex: 1, payload: { cellCoords: new Int32Array(0) } })
      }
      const fillRes = await asyncOptions.surfaceBatchPool.runKernelBatch<RestPlanDropSetup, RestPlanDropJob, RestPlanDropResult>(
        SURFACE_KERNEL_IDS.restPlanDrops,
        dropSetupForLift,
        fillJobs,
        { contextKey: restDropContextKey, signal: asyncOptions?.signal },
      )
      if (fillRes) {
        for (let j = 0; j < fillRes.length; j += 1) {
          const jp = fillJobs[fillRes[j].jobIndex]?.payload ?? fillJobs[j].payload
          const rp = fillRes[j].payload
          if (jp.mode === 'liftEndpoints' || rp.mode === 'liftEndpoints') continue
          for (let k = 0; k < rp.surfaceZs.length; k += 1) {
            const r = jp.cellCoords[k * 2]
            const c = jp.cellCoords[k * 2 + 1]
            surfaceZWindow[(r - surfaceZRowStart) * surfaceZWidth + (c - surfaceZColStart)] = rp.surfaceZs[k]
          }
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
    const tb = peelSetup.tool.taperedBall
    const toolSig = `${peelSetup.tool.type}:${peelSetup.tool.diameter}:${peelSetup.tool.radius}:${peelSetup.tool.vBitAngle ?? 'none'}:${tb ? `${tb.outerRadius},${tb.tipRadius},${tb.taperAngle},${tb.cuttingLength ?? 0}` : 'none'}`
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
      if (res.mode === 'liftEndpoints' || res.mode === 'linkPass') continue
      if (res.runLengths && res.runCoords) {
        if (res.runLengths.length > 0) {
          packedChunksByPass[res.passArrayIndex].push({
            runLengths: res.runLengths,
            runCoords: res.runCoords,
          })
        }
      } else if (res.runs && res.runs.length > 0) {
        packedChunksByPass[res.passArrayIndex].push(packPeelRunsToBuffers(res.runs))
      }
    }
  } else {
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

    const rawLinkResults = await asyncOptions.surfaceBatchPool.runKernelBatch<
      RestPeelScanlineSetup,
      RestPeelScanlineJob,
      RestPeelScanlineResult
    >(
      SURFACE_KERNEL_IDS.restPeelScanlines,
      peelSetup,
      linkJobs,
      { contextKey: peelContextKey, signal: asyncOptions?.signal },
    )

    if (rawLinkResults !== null) {
      linkedMovesByPass = passes.map(() => null)
      const orderedLink = rawLinkResults.slice().sort((a, b) => a.jobIndex - b.jobIndex)
      for (let j = 0; j < orderedLink.length; j += 1) {
        const res = orderedLink[j].payload
        if (res.mode !== 'linkPass') continue
        const pass = passes[res.passArrayIndex]
        const sourceTag = pass.sourceTag
        const moveCount = res.packedKinds.length
        const unpacked = new Array<ToolpathMove>(moveCount)
        const coords = res.packedCoords
        for (let mi = 0; mi < moveCount; mi += 1) {
          const kCode = res.packedKinds[mi]
          const kind: ToolpathMove['kind'] = kCode === 0 ? 'rapid' : kCode === 1 ? 'plunge' : 'cut'
          const off = mi * 6
          unpacked[mi] = sourceTag
            ? {
                kind,
                from: { x: coords[off], y: coords[off + 1], z: coords[off + 2] },
                to: { x: coords[off + 3], y: coords[off + 4], z: coords[off + 5] },
                source: sourceTag,
              }
            : {
                kind,
                from: { x: coords[off], y: coords[off + 1], z: coords[off + 2] },
                to: { x: coords[off + 3], y: coords[off + 4], z: coords[off + 5] },
              }
        }
        for (let si = 0; si < res.stepLevelsArr.length; si += 1) {
          stepLevels.add(res.stepLevelsArr[si])
        }
        linkedMovesByPass[res.passArrayIndex] = unpacked
      }
    }
  }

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
            minCutZAtPoint: options.minCutZAtPoint,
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
    const endpoints: Array<{ pt: ToolpathPoint; atLeast: number }> = []
    for (let i = 0; i < allMoves.length; i += 1) {
      const m = allMoves[i]
      if (m.kind === 'rapid') continue
      if (m.kind === 'plunge') {
        const pt = m.to
        endpoints.push({ pt, atLeast: pt.z - axialLeave })
        continue
      }
      endpoints.push({ pt: m.from, atLeast: m.from.z - axialLeave })
      endpoints.push({ pt: m.to, atLeast: m.to.z - axialLeave })
    }

    if (endpoints.length > 0) {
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

      const uniqueCount = uniqueXs.length
      const xsArr = Float64Array.from(uniqueXs)
      const ysArr = Float64Array.from(uniqueYs)
      const alArr = Float64Array.from(uniqueAtLeasts)

      let combinedTipZs: Float64Array | null = null

      // Inline fast-path when caller already holds a warm coordinator support (< 8192 unique points).
      if (uniqueCount < 8192 && asyncOptions?.support !== undefined) {
        const warmSupport = asyncOptions.support
        if (warmSupport?.tipZBatch) {
          combinedTipZs = warmSupport.tipZBatch(xsArr, ysArr, alArr).tipZs
        } else if (warmSupport) {
          combinedTipZs = new Float64Array(uniqueCount)
          for (let i = 0; i < uniqueCount; i += 1) {
            combinedTipZs[i] = warmSupport.tipZAt(xsArr[i], ysArr[i], alArr[i])
          }
        } else {
          combinedTipZs = alArr
        }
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
        if (liftJobs.length === 1) {
          liftJobs.push({
            jobIndex: 1,
            payload: {
              mode: 'liftEndpoints',
              xs: new Float64Array(0),
              ys: new Float64Array(0),
              atLeasts: new Float64Array(0),
            },
          })
        }

        const rawLiftResults = await asyncOptions.surfaceBatchPool.runKernelBatch<
          RestPlanDropSetup,
          RestPlanDropJob,
          RestPlanDropResult
        >(
          SURFACE_KERNEL_IDS.restPlanDrops,
          dropSetupForLift,
          liftJobs,
          { contextKey: restDropContextKey, signal: asyncOptions?.signal },
        )

        if (rawLiftResults !== null) {
          const orderedLift = rawLiftResults.slice().sort((a, b) => a.jobIndex - b.jobIndex)
          combinedTipZs = new Float64Array(uniqueCount)
          let writeOffset = 0
          for (let j = 0; j < orderedLift.length; j += 1) {
            const res = orderedLift[j].payload
            if (res.mode !== 'liftEndpoints') continue
            combinedTipZs.set(res.tipZs, writeOffset)
            writeOffset += res.tipZs.length
          }
        }
      }

      if (!combinedTipZs) {
        const fallbackSupport = asyncOptions?.support !== undefined
          ? asyncOptions.support
          : asyncOptions?.getSupport?.()
        if (fallbackSupport?.tipZBatch) {
          combinedTipZs = fallbackSupport.tipZBatch(xsArr, ysArr, alArr).tipZs
        } else if (fallbackSupport) {
          combinedTipZs = new Float64Array(uniqueCount)
          for (let i = 0; i < uniqueCount; i += 1) {
            combinedTipZs[i] = fallbackSupport.tipZAt(xsArr[i], ysArr[i], alArr[i])
          }
        } else {
          combinedTipZs = alArr
        }
      }

      for (let i = 0; i < endpoints.length; i += 1) {
        const pt = endpoints[i].pt
        const surfaceZ = combinedTipZs[queryMap[i]]
        if (!Number.isFinite(surfaceZ)) continue
        let minZ = surfaceZ + axialLeave
        if (options.minCutZAtPoint) {
          const floorZ = options.minCutZAtPoint(pt)
          if (floorZ > minZ) minZ = floorZ
        }
        if (minZ > pt.z) {
          pt.z = minZ
          stepLevels.add(minZ)
        }
      }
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
