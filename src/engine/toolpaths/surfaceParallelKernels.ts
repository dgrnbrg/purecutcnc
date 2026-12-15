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

import type { ComputeJob, ComputeJobResult, ComputeKernelInstance } from '../computePool/protocol'
import { registerComputeKernel } from '../computePool/protocol'
import type { RetainedMaterialBand } from './retainedMaterial'
import {
  buildSurfaceFloorPredicates,
  reconstructRetainedMaterial,
  reconstructRetainedMaterialCheck,
  type ExpandedTabFootprint,
  type RelatedSubtractFloorSpan,
  type SurfaceFloorConstraintContext,
  type SurfaceFloorPredicates,
} from './surfaceFloorRetained'
import type { ClipperPath, NormalizedTool } from './types'
import {
  createConstantScallopKernelInstance,
  type ConstantScallopContourJob,
  type ConstantScallopContourResult,
  type ConstantScallopWorkerSetup,
} from './finishSurfaceConstantScallop'
import {
  createHeightMapBandKernelInstance,
  createParallelScanlineKernelInstance,
  type HeightMap,
  type HeightMapBandJob,
  type HeightMapBandResult,
  type HeightMapBandSetup,
  type ParallelScanlineWorkerJob,
  type ParallelScanlineWorkerResult,
  type ParallelScanlineWorkerSetup,
} from './finishSurfaceParallel'
import {
  createWaterlineBandKernelInstance,
  createWaterlineOffsetKernelInstance,
  createWaterlineSliceKernelInstance,
  type WaterlineBandWorkerJob,
  type WaterlineBandWorkerResult,
  type WaterlineBandWorkerSetup,
  type WaterlineOffsetWorkerJob,
  type WaterlineOffsetWorkerResult,
  type WaterlineOffsetWorkerSetup,
  type WaterlineSliceWorkerJob,
  type WaterlineSliceWorkerResult,
  type WaterlineSliceWorkerSetup,
} from './finishSurfaceWaterline'
import {
  createStepdownLevelKernelInstance,
  createStepdownSliceKernelInstance,
  type StepdownLevelWorkerJob,
  type StepdownLevelWorkerResult,
  type StepdownLevelWorkerSetup,
  type StepdownSliceWorkerJob,
  type StepdownSliceWorkerResult,
  type StepdownSliceWorkerSetup,
} from './surfaceStepdown3d'
import {
  createCleanupLevelKernelInstance,
  type CleanupLevelWorkerJob,
  type CleanupLevelWorkerResult,
  type CleanupLevelWorkerSetup,
} from './finishSurfaceCleanup'
import {
  createRoughLevelKernelInstance,
  type RoughLevelWorkerJob,
  type RoughLevelWorkerResult,
  type RoughLevelWorkerSetup,
} from './roughSurface'
import {
  createLinkedRestSweepKernelInstance,
  type LinkedRestSweepJob,
  type LinkedRestSweepResult,
  type LinkedRestSweepSetup,
} from './linkedRest'
import {
  createRestPlanDropKernelInstance,
  type RestPlanDropJob,
  type RestPlanDropResult,
  type RestPlanDropSetup,
} from './surfaceRest3d'
import {
  createRestPeelScanlineKernelInstance,
  type RestPeelScanlineJob,
  type RestPeelScanlineResult,
  type RestPeelScanlineSetup,
} from './surfaceRest3dPeel'
import {
  createStockMapBandKernelInstance,
  type StockMapBandJob,
  type StockMapBandResult,
  type StockMapBandSetup,
} from './surfaceStockMap'
import {
  createBallContactChunkKernelInstance,
  type BallContactChunkJob,
  type BallContactChunkResult,
  type BallContactChunkSetup,
} from './ballContactAnalyzer'
import {
  createChipLoadFeedKernelInstance,
  type ChipLoadFeedJob,
  type ChipLoadFeedResult,
  type ChipLoadFeedSetup,
} from './chipLoadFeed'
import {
  createLinearMoveOptimizeKernelInstance,
  type LinearMoveOptimizeJob,
  type LinearMoveOptimizeResult,
  type LinearMoveOptimizeSetup,
} from './linearMoveOptimization'

export const SURFACE_KERNEL_IDS = {
  parallelScanlines: 'surface:parallel-scanlines',
  constantScallopContours: 'surface:constant-scallop-contours',
  waterlineSlices: 'surface:waterline-slices',
  waterlineOffsets: 'surface:waterline-offsets',
  waterlineBands: 'surface:waterline-bands',
  stepdownSlices: 'surface:stepdown-slices',
  stepdownLevels: 'surface:stepdown-levels',
  cleanupLevels: 'surface:cleanup-levels',
  roughLevels: 'surface:rough-levels',
  roughLevelClear: 'surface:rough-level-clear',
  linkedRestSweep: 'surface:linked-rest-sweep',
  restPlanDrops: 'surface:rest-plan-drops',
  restPeelScanlines: 'surface:rest-peel-scanlines',
  stockMapBands: 'surface:stock-map-bands',
  ballContactChunks: 'surface:ball-contact-chunks',
  linearMoveOptimize: 'surface:linear-move-optimize',
  chipLoadFeed: 'surface:chip-load-feed',
  heightMapBands: 'surface:heightmap-bands',
} as const

export interface SurfaceComputeBatchOptions {
  readonly contextKey?: string
  readonly signal?: AbortSignal
}

export interface SurfaceComputePoolProvider {
  runKernelBatch<TSetup, TJob, TResult>(
    kernelId: string,
    setup: TSetup,
    jobs: readonly ComputeJob<TJob>[],
    options?: SurfaceComputeBatchOptions,
  ): Promise<readonly ComputeJobResult<TResult>[] | null>
}

function createAbortError(): Error {
  const err = new Error('Aborted')
  err.name = 'AbortError'
  return err
}

export async function runSurfaceKernelBatch<TSetup, TJob, TResult>(
  pool: SurfaceComputePoolProvider | undefined,
  kernelId: string,
  setup: TSetup,
  jobs: readonly ComputeJob<TJob>[],
  createSerialInstance: (setup: TSetup) => ComputeKernelInstance<TJob, TResult>,
  options?: SurfaceComputeBatchOptions,
): Promise<readonly ComputeJobResult<TResult>[]> {
  if (jobs.length === 0) return []
  if (options?.signal?.aborted) {
    throw createAbortError()
  }
  if (pool && jobs.length >= 2) {
    const remote = await pool.runKernelBatch<TSetup, TJob, TResult>(kernelId, setup, jobs, options)
    if (remote !== null) {
      let alreadyOrdered = remote.length === jobs.length
      if (alreadyOrdered) {
        for (let i = 0; i < remote.length; i += 1) {
          if (remote[i].jobIndex !== jobs[i].jobIndex) {
            alreadyOrdered = false
            break
          }
        }
      }
      if (alreadyOrdered) return remote
      const positionByJobIndex = new Map<number, number>()
      for (let i = 0; i < jobs.length; i += 1) {
        positionByJobIndex.set(jobs[i].jobIndex, i)
      }
      return remote
        .slice()
        .sort((a, b) => (positionByJobIndex.get(a.jobIndex) ?? a.jobIndex) - (positionByJobIndex.get(b.jobIndex) ?? b.jobIndex))
    }
  }
  if (options?.signal?.aborted) {
    throw createAbortError()
  }
  const instance = createSerialInstance(setup)
  try {
    return instance.run(jobs)
  } finally {
    instance.dispose?.()
  }
}

export const EMPTY_SURFACE_FLOOR_CONTEXT: SurfaceFloorConstraintContext = {
  stockFloor: Number.NEGATIVE_INFINITY,
  effectiveBottom: Number.NEGATIVE_INFINITY,
  tabFootprints: [],
  relatedSubtracts: [],
}

export function formatSurfaceToolSignature(tool: NormalizedTool): string {
  const tb = tool.taperedBall
  return `${tool.type}:${tool.diameter}:${tool.radius}:${tool.vBitAngle ?? 'none'}:${tb ? `${tb.outerRadius},${tb.tipRadius},${tb.taperAngle},${tb.cuttingLength ?? 0}` : 'none'}`
}

export function createChunkedSurfaceJobs<TItem, TJob>(
  items: readonly TItem[],
  maxBatches: number,
  makePayload: (slice: TItem[]) => TJob,
  minBatchSize = 1,
): ComputeJob<TJob>[] {
  if (items.length === 0) return []
  const batchSize = Math.max(minBatchSize, Math.ceil(items.length / maxBatches))
  const jobs: ComputeJob<TJob>[] = []
  for (let start = 0; start < items.length; start += batchSize) {
    jobs.push({
      jobIndex: jobs.length,
      payload: makePayload(items.slice(start, start + batchSize)),
    })
  }
  return jobs
}

export async function runOrderedPoolKernelBatch<TSetup, TJob, TResult>(
  pool: SurfaceComputePoolProvider,
  kernelId: string,
  setup: TSetup,
  jobs: readonly ComputeJob<TJob>[],
  options?: SurfaceComputeBatchOptions,
): Promise<readonly ComputeJobResult<TResult>[] | null> {
  const raw = await pool.runKernelBatch<TSetup, TJob, TResult>(kernelId, setup, jobs, options)
  if (raw === null) return null
  return raw.slice().sort((a, b) => a.jobIndex - b.jobIndex)
}

export {
  buildSurfaceFloorPredicates,
  reconstructRetainedMaterial,
  reconstructRetainedMaterialCheck,
  type ExpandedTabFootprint,
  type RelatedSubtractFloorSpan,
  type SurfaceFloorConstraintContext,
  type SurfaceFloorPredicates,
}

function estimateClipperPathsBytes(paths: readonly ClipperPath[] | null | undefined): number {
  if (!paths || paths.length === 0) return 0
  let total = 32
  for (let i = 0; i < paths.length; i += 1) {
    total += 32 + paths[i].length * 24
  }
  return total
}

function estimateHeightMapBytes(heightMap: HeightMap): number {
  return (
    128
    + heightMap.data.byteLength
    + (heightMap.wallCoverage?.byteLength ?? 0)
    + (heightMap.modelOnly?.byteLength ?? 0)
  )
}

function estimateMeshBytes(positions: Float32Array, index: Uint32Array): number {
  return 64 + positions.byteLength + index.byteLength
}

function estimateFloorBytes(floor: SurfaceFloorConstraintContext): number {
  let bytes = 64
  for (const tab of floor.tabFootprints) {
    bytes += 32 + estimateClipperPathsBytes(tab.paths)
  }
  for (const sub of floor.relatedSubtracts) {
    bytes += 48 + estimateClipperPathsBytes(sub.paths) + estimateClipperPathsBytes(sub.clearancePaths)
  }
  return bytes
}

function estimateRetainedBandsBytes(bands: readonly RetainedMaterialBand[] | null | undefined): number {
  if (!bands) return 0
  let bytes = 32
  for (const band of bands) {
    bytes += 48 + estimateClipperPathsBytes(band.paths)
  }
  return bytes
}

function isObjectRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

function isNumericSequence(value: unknown): value is ArrayLike<number> {
  return (ArrayBuffer.isView(value) && !(value instanceof DataView)) || Array.isArray(value)
}

function hasValidEnvelope<TResult>(
  result: ComputeJobResult<TResult>,
  expectedJob: ComputeJob<unknown>,
): result is ComputeJobResult<TResult> & { readonly payload: Record<string, unknown> } {
  return (
    isObjectRecord(result)
    && result.jobIndex === expectedJob.jobIndex
    && isObjectRecord(result.payload)
  )
}

const MIB_2 = 2 * 1024 * 1024
const MIB_4 = 4 * 1024 * 1024

interface HeightMapMeshFloorSetup {
  readonly heightMap: HeightMap
  readonly positions: Float32Array
  readonly index: Uint32Array
  readonly floor: SurfaceFloorConstraintContext
  readonly retainedBands: readonly RetainedMaterialBand[] | null
}

function estimateHeightMapMeshSetupBytes(setup: HeightMapMeshFloorSetup, extraBytes = 0): number {
  return (
    512
    + extraBytes
    + estimateHeightMapBytes(setup.heightMap)
    + estimateMeshBytes(setup.positions, setup.index)
    + estimateFloorBytes(setup.floor)
    + estimateRetainedBandsBytes(setup.retainedBands)
  )
}

function estimateHeightMapMeshWorkerBytes(setup: Pick<HeightMapMeshFloorSetup, 'heightMap' | 'positions' | 'index'>): number {
  return MIB_2 + estimateHeightMapBytes(setup.heightMap) + estimateMeshBytes(setup.positions, setup.index)
}

function registerSurfaceKernel<TSetup, TJob, TResult>(
  kernelId: string,
  create: (setup: TSetup) => ComputeKernelInstance<TJob, TResult>,
  estimateSetup: number | ((setup: TSetup) => number),
  estimatePerWorker: number | ((setup: TSetup) => number),
  validatePayload: (payload: Record<string, unknown>, expectedJob: ComputeJob<TJob>) => boolean,
  workStealing?: { readonly enabled: boolean; readonly chunkSize: number },
): void {
  registerComputeKernel<TSetup, TJob, TResult>({
    kernelId,
    ...(workStealing ? { workStealing } : {}),
    estimateSetupBytes: typeof estimateSetup === 'number' ? () => estimateSetup : estimateSetup,
    estimatePerWorkerBytes: typeof estimatePerWorker === 'number' ? () => estimatePerWorker : estimatePerWorker,
    create,
    validateResult(result, expectedJob) {
      return hasValidEnvelope(result, expectedJob) && validatePayload(result.payload, expectedJob)
    },
  })
}

export function registerAllSurfaceParallelKernels(): void {
  registerSurfaceKernel<ParallelScanlineWorkerSetup, ParallelScanlineWorkerJob, ParallelScanlineWorkerResult>(
    SURFACE_KERNEL_IDS.parallelScanlines,
    createParallelScanlineKernelInstance,
    (s) => estimateHeightMapMeshSetupBytes(s),
    estimateHeightMapMeshWorkerBytes,
    (p, job) => {
      if (!Array.isArray(p.rows) || p.rows.length !== job.payload.rows.length || typeof p.shankClearanceHit !== 'boolean') {
        return false
      }
      for (let i = 0; i < p.rows.length; i += 1) {
        const row = p.rows[i] as unknown
        if (
          !isObjectRecord(row)
          || !Array.isArray(row.runs)
          || !Array.isArray(row.runIntervalIndices)
          || !Array.isArray(row.floorSegments)
          || !Array.isArray(row.stepLevels)
        ) {
          return false
        }
      }
      return true
    },
  )

  registerSurfaceKernel<ConstantScallopWorkerSetup, ConstantScallopContourJob, ConstantScallopContourResult>(
    SURFACE_KERNEL_IDS.constantScallopContours,
    createConstantScallopKernelInstance,
    (s) => estimateHeightMapMeshSetupBytes(s, estimateClipperPathsBytes(s.domain)),
    estimateHeightMapMeshWorkerBytes,
    (p) => Array.isArray(p.pieces) && typeof p.shankClearanceHit === 'boolean',
  )

  registerSurfaceKernel<WaterlineSliceWorkerSetup, WaterlineSliceWorkerJob, WaterlineSliceWorkerResult>(
    SURFACE_KERNEL_IDS.waterlineSlices,
    createWaterlineSliceKernelInstance,
    (s) => 256 + estimateMeshBytes(s.positions, s.index),
    (s) => MIB_4 + estimateMeshBytes(s.positions, s.index) * 2,
    (p, job) =>
      p.z === job.payload.z
      && typeof p.clampedZ === 'number'
      && Number.isFinite(p.clampedZ)
      && Array.isArray(p.meshPaths)
      && typeof p.sliceVerts === 'number'
      && p.sliceVerts >= 0,
    { enabled: true, chunkSize: 4 },
  )

  registerSurfaceKernel<WaterlineOffsetWorkerSetup, WaterlineOffsetWorkerJob, WaterlineOffsetWorkerResult>(
    SURFACE_KERNEL_IDS.waterlineOffsets,
    createWaterlineOffsetKernelInstance,
    64,
    MIB_4,
    (p) => Array.isArray(p.contourPaths),
  )

  registerSurfaceKernel<WaterlineBandWorkerSetup, WaterlineBandWorkerJob, WaterlineBandWorkerResult>(
    SURFACE_KERNEL_IDS.waterlineBands,
    createWaterlineBandKernelInstance,
    (s) => s.intersectingAdds.reduce((acc, add) => acc + 48 + estimateClipperPathsBytes(add.paths), 256),
    MIB_4,
    (p, job) => Array.isArray(p.items) && p.items.length === job.payload.tasks.length,
  )

  registerSurfaceKernel<StepdownSliceWorkerSetup, StepdownSliceWorkerJob, StepdownSliceWorkerResult>(
    SURFACE_KERNEL_IDS.stepdownSlices,
    createStepdownSliceKernelInstance,
    (s) => s.models.reduce((acc, m) => acc + 128 + estimateMeshBytes(m.positions, m.index), 512),
    (s) => 8 * 1024 * 1024 + s.models.reduce((acc, m) => acc + estimateMeshBytes(m.positions, m.index), 0) * 2,
    (p, job) => {
      if (p.levelIndex !== job.payload.levelIndex || !Array.isArray(p.models)) return false
      for (let i = 0; i < p.models.length; i += 1) {
        const modelOut = p.models[i] as unknown
        if (!isObjectRecord(modelOut) || !isObjectRecord(modelOut.section) || !Array.isArray(modelOut.section.paths)) {
          return false
        }
      }
      return true
    },
    { enabled: true, chunkSize: 4 },
  )

  registerSurfaceKernel<StepdownLevelWorkerSetup, StepdownLevelWorkerJob, StepdownLevelWorkerResult>(
    SURFACE_KERNEL_IDS.stepdownLevels,
    createStepdownLevelKernelInstance,
    256,
    MIB_4,
    (p, job) => Array.isArray(p.items) && p.items.length === job.payload.items.length,
  )

  registerSurfaceKernel<CleanupLevelWorkerSetup, CleanupLevelWorkerJob, CleanupLevelWorkerResult>(
    SURFACE_KERNEL_IDS.cleanupLevels,
    createCleanupLevelKernelInstance,
    512,
    MIB_4,
    (p, job) => Array.isArray(p.plans) && p.plans.length === job.payload.items.length,
  )

  registerSurfaceKernel<RoughLevelWorkerSetup, RoughLevelWorkerJob, RoughLevelWorkerResult>(
    SURFACE_KERNEL_IDS.roughLevels,
    createRoughLevelKernelInstance,
    512,
    MIB_4,
    (p, job) => Array.isArray(p.items) && p.items.length === job.payload.items.length,
  )

  registerSurfaceKernel<RoughLevelWorkerSetup, RoughLevelWorkerJob, RoughLevelWorkerResult>(
    SURFACE_KERNEL_IDS.roughLevelClear,
    createRoughLevelKernelInstance,
    512,
    MIB_4,
    (p, job) => {
      if (!Array.isArray(p.items) || p.items.length !== job.payload.items.length) return false
      for (let i = 0; i < p.items.length; i += 1) {
        const item = p.items[i]
        if (!isObjectRecord(item)) return false
        if (item.packedKinds !== undefined || item.packedCoords !== undefined) {
          if (!isNumericSequence(item.packedKinds) || !isNumericSequence(item.packedCoords)) return false
          if (item.packedCoords.length !== item.packedKinds.length * 8) return false
        }
      }
      return true
    },
  )

  registerSurfaceKernel<LinkedRestSweepSetup, LinkedRestSweepJob, LinkedRestSweepResult>(
    SURFACE_KERNEL_IDS.linkedRestSweep,
    createLinkedRestSweepKernelInstance,
    (s) => s.priorPasses.reduce((acc, pass) => acc + 64 + pass.moves.length * 96, 256),
    (s) => s.priorPasses.reduce((acc, pass) => acc + pass.moves.length * 96, MIB_2),
    (p, job) => p.priorPassIndex === job.payload.priorPassIndex && p.z === job.payload.z && Array.isArray(p.swept),
  )

  registerSurfaceKernel<RestPlanDropSetup, RestPlanDropJob, RestPlanDropResult>(
    SURFACE_KERNEL_IDS.restPlanDrops,
    createRestPlanDropKernelInstance,
    (s) => estimateHeightMapMeshSetupBytes(s),
    estimateHeightMapMeshWorkerBytes,
    (p, job) => {
      if (job.payload.mode === 'liftEndpoints') {
        const tipZs = p.mode === 'liftEndpoints' ? p.tipZs : undefined
        return isNumericSequence(tipZs) && tipZs.length === job.payload.xs.length
      }
      const cutZs = p.mode !== 'liftEndpoints' ? p.cutZs : undefined
      return isNumericSequence(cutZs) && cutZs.length === (job.payload.cellCoords.length >>> 1)
    },
  )

  registerSurfaceKernel<RestPeelScanlineSetup, RestPeelScanlineJob, RestPeelScanlineResult>(
    SURFACE_KERNEL_IDS.restPeelScanlines,
    createRestPeelScanlineKernelInstance,
    (s) => {
      let contourBytes = 64
      for (let i = 0; i < s.rotatedContours.length; i += 1) contourBytes += 32 + s.rotatedContours[i].length * 16
      if (s.regions) {
        for (let i = 0; i < s.regions.length; i += 1) contourBytes += 32 + s.regions[i].length * 16
      }
      return (
        512
        + s.stockZ.byteLength
        + s.surfaceZWindow.byteLength
        + (s.residualGrid?.cellUpperResidual.byteLength ?? 0)
        + contourBytes
        + (s.rasterMask ? s.rasterMask.cellClass.byteLength * 2 : 0)
        + estimateFloorBytes(s.floor)
        + estimateRetainedBandsBytes(s.retainedBands)
      )
    },
    (s) => MIB_2 + s.stockZ.byteLength + s.surfaceZWindow.byteLength,
    (p, job) => {
      if (job.payload.mode === 'linkPass') {
        return (
          p.mode === 'linkPass'
          && p.passArrayIndex === job.payload.passArrayIndex
          && isNumericSequence(p.packedKinds)
          && isNumericSequence(p.packedCoords)
          && p.packedCoords.length === p.packedKinds.length * 6
          && isNumericSequence(p.stepLevelsArr)
        )
      }
      return (
        p.mode !== 'linkPass'
        && p.passArrayIndex === job.payload.passArrayIndex
        && isNumericSequence(p.runLengths)
        && isNumericSequence(p.runCoords)
        && p.runCoords.length % 4 === 0
      )
    },
  )

  registerSurfaceKernel<StockMapBandSetup, StockMapBandJob, StockMapBandResult>(
    SURFACE_KERNEL_IDS.stockMapBands,
    createStockMapBandKernelInstance,
    (s) => 256 + s.tools.length * 256,
    (s) => MIB_2 + s.width * s.fullHeight * 4,
    (p, job) => {
      const bandRows = Math.max(0, job.payload.rowEnd - job.payload.rowStart + 1)
      if (p.rowStart !== job.payload.rowStart || !isNumericSequence(p.stockZ)) return false
      return bandRows === 0 ? p.stockZ.length === 0 : p.stockZ.length > 0 && p.stockZ.length % bandRows === 0
    },
  )

  registerSurfaceKernel<BallContactChunkSetup, BallContactChunkJob, BallContactChunkResult>(
    SURFACE_KERNEL_IDS.ballContactChunks,
    createBallContactChunkKernelInstance,
    (s) => 512 + estimateHeightMapBytes(s.heightMap) + (s.priorStockMap?.byteLength ?? 0),
    (s) => MIB_2 + estimateHeightMapBytes(s.heightMap) + s.heightMap.data.byteLength * 2,
    (p, job) => {
      const moveCount = job.payload.kinds.length
      if (p.startIndex !== job.payload.startIndex) return false
      if (!isNumericSequence(p.moveContactAngles) || p.moveContactAngles.length !== moveCount) return false
      if (
        p.moveRemainingStockRatio !== undefined
        && (!isNumericSequence(p.moveRemainingStockRatio) || p.moveRemainingStockRatio.length !== moveCount)
      ) {
        return false
      }
      return isNumericSequence(p.bins) && p.bins.length === 9
        && typeof p.totalCutDistance === 'number' && Number.isFinite(p.totalCutDistance)
        && typeof p.shankLiftHit === 'boolean'
    },
  )

  registerSurfaceKernel<LinearMoveOptimizeSetup, LinearMoveOptimizeJob, LinearMoveOptimizeResult>(
    SURFACE_KERNEL_IDS.linearMoveOptimize,
    createLinearMoveOptimizeKernelInstance,
    64,
    MIB_2,
    (p, job) =>
      p.startIndex === job.payload.startIndex
      && isNumericSequence(p.keptFromIdx)
      && isNumericSequence(p.keptToIdx)
      && p.keptFromIdx.length === p.keptToIdx.length
      && p.keptFromIdx.length <= job.payload.count,
  )

  registerSurfaceKernel<ChipLoadFeedSetup, ChipLoadFeedJob, ChipLoadFeedResult>(
    SURFACE_KERNEL_IDS.chipLoadFeed,
    createChipLoadFeedKernelInstance,
    (s) => 512 + (s.heightMap ? estimateHeightMapBytes(s.heightMap) : 0) + (s.stockMap ? s.stockMap.stockZ.byteLength : 0),
    (s) => MIB_2 + (s.heightMap ? estimateHeightMapBytes(s.heightMap) : 0) + (s.stockMap ? s.stockMap.stockZ.byteLength : 0),
    (p, job) => {
      const count = job.payload.count
      if (p.startIndex !== job.payload.startIndex || p.quantized !== job.payload.quantizeInWorker) return false
      if (p.quantized) {
        return isNumericSequence(p.finalScales) && p.finalScales.length === count
          && isNumericSequence(p.moveChipLoadRatio) && p.moveChipLoadRatio.length === count
      }
      return isNumericSequence(p.rawContinuousScales) && p.rawContinuousScales.length === count
        && isNumericSequence(p.moveLengths) && p.moveLengths.length === count
    },
  )

  registerSurfaceKernel<HeightMapBandSetup, HeightMapBandJob, HeightMapBandResult>(
    SURFACE_KERNEL_IDS.heightMapBands,
    createHeightMapBandKernelInstance,
    (s) => 512 + s.positions.byteLength + s.index.byteLength,
    (s) => {
      const isSharedMesh = typeof SharedArrayBuffer === 'function'
        && s.positions.buffer instanceof SharedArrayBuffer
        && s.index.buffer instanceof SharedArrayBuffer
      return MIB_2 + (isSharedMesh ? 0 : (s.positions.byteLength + s.index.byteLength))
    },
    (p, job) =>
      p.bandMinRow === job.payload.bandMinRow
      && p.bandMaxRow === job.payload.bandMaxRow
      && typeof p.cellRise === 'number'
      && Number.isFinite(p.cellRise),
  )
}

registerAllSurfaceParallelKernels()
