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

import type { Point } from '../../types/project'
import type { ComputeJob, ComputeJobResult, ComputeKernelInstance } from '../computePool/protocol'
import { registerComputeKernel } from '../computePool/protocol'
import {
  buildExpandedTabFootprints,
  safeSubtractBottomZAtPoint,
  tabTopZAtPoint,
  unionClipperPaths,
} from './modelProtection'
import {
  buildRetainedMaterialCheck,
  type RetainedMaterial,
  type RetainedMaterialBand,
  type RetainedMaterialCheck,
} from './retainedMaterial'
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

export type ExpandedTabFootprint = ReturnType<typeof buildExpandedTabFootprints>[number]

export interface RelatedSubtractFloorSpan {
  readonly paths: ClipperPath[]
  readonly bottomZ: number
  readonly clearancePaths?: ClipperPath[]
}

export interface SurfaceFloorConstraintContext {
  readonly stockFloor: number
  readonly effectiveBottom: number
  readonly tabFootprints: readonly ExpandedTabFootprint[]
  readonly relatedSubtracts: readonly RelatedSubtractFloorSpan[]
}

const UNMACHINABLE_SURFACE_EPSILON = 1e-6

export interface SurfaceFloorPredicates {
  readonly subtractFloorAtPoint: (point: Point) => number
  readonly minCutZAtPoint: (point: Point) => number
  readonly hasMachinableSurface: (point: Point, liftedSurfaceZ: number) => boolean
}

export function buildSurfaceFloorPredicates(ctx: SurfaceFloorConstraintContext): SurfaceFloorPredicates {
  const tabs = ctx.tabFootprints as ExpandedTabFootprint[]
  const subtracts = ctx.relatedSubtracts as Array<{
    paths: ClipperPath[]
    bottomZ: number
    clearancePaths?: ClipperPath[]
  }>
  const subtractFloorAtPoint = (point: Point): number =>
    Math.max(ctx.stockFloor, safeSubtractBottomZAtPoint(subtracts, point) ?? ctx.effectiveBottom)
  const minCutZAtPoint = (point: Point): number => {
    const floor = subtractFloorAtPoint(point)
    const tabTop = tabTopZAtPoint(tabs, point)
    return tabTop !== null ? Math.max(floor, tabTop) : floor
  }
  const hasMachinableSurface = (point: Point, liftedSurfaceZ: number): boolean =>
    tabTopZAtPoint(tabs, point) !== null
    || liftedSurfaceZ >= subtractFloorAtPoint(point) - UNMACHINABLE_SURFACE_EPSILON
  return { subtractFloorAtPoint, minCutZAtPoint, hasMachinableSurface }
}

const RETAINED_BAND_Z_EPSILON = 1e-9

export function reconstructRetainedMaterial(
  bands: readonly RetainedMaterialBand[] | null | undefined,
): RetainedMaterial | null {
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
    accumulated = unionClipperPaths([...accumulated, ...band.paths])
    above.push(accumulated)
  }
  return {
    bands: mutableBands,
    footprintAbove(z: number): ClipperPath[] {
      let count = 0
      while (count < byTop.length && byTop[count].topZ > z + RETAINED_BAND_Z_EPSILON) count += 1
      return count === 0 ? [] : above[count - 1]
    },
  }
}

export function reconstructRetainedMaterialCheck(
  bands: readonly RetainedMaterialBand[] | null | undefined,
  tool: NormalizedTool,
  axialLeave: number,
): RetainedMaterialCheck | null {
  const material = reconstructRetainedMaterial(bands)
  return material ? buildRetainedMaterialCheck(material, tool, axialLeave) : null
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

export function registerAllSurfaceParallelKernels(): void {
  registerComputeKernel<ParallelScanlineWorkerSetup, ParallelScanlineWorkerJob, ParallelScanlineWorkerResult>({
    kernelId: SURFACE_KERNEL_IDS.parallelScanlines,
    estimateSetupBytes(setup) {
      return (
        512
        + estimateHeightMapBytes(setup.heightMap)
        + estimateMeshBytes(setup.positions, setup.index)
        + estimateFloorBytes(setup.floor)
        + estimateRetainedBandsBytes(setup.retainedBands)
      )
    },
    estimatePerWorkerBytes(setup) {
      return (
        2 * 1024 * 1024
        + estimateHeightMapBytes(setup.heightMap)
        + estimateMeshBytes(setup.positions, setup.index)
      )
    },
    create(setup) {
      return createParallelScanlineKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      if (!Array.isArray(p.rows) || p.rows.length !== expectedJob.payload.rows.length) return false
      if (typeof p.shankClearanceHit !== 'boolean') return false
      for (let i = 0; i < p.rows.length; i += 1) {
        const row = p.rows[i] as unknown
        if (!isObjectRecord(row)) return false
        if (
          !Array.isArray(row.runs)
          || !Array.isArray(row.runIntervalIndices)
          || !Array.isArray(row.floorSegments)
          || !Array.isArray(row.stepLevels)
        ) {
          return false
        }
      }
      return true
    },
  })

  registerComputeKernel<ConstantScallopWorkerSetup, ConstantScallopContourJob, ConstantScallopContourResult>({
    kernelId: SURFACE_KERNEL_IDS.constantScallopContours,
    estimateSetupBytes(setup) {
      return (
        512
        + estimateHeightMapBytes(setup.heightMap)
        + estimateMeshBytes(setup.positions, setup.index)
        + estimateClipperPathsBytes(setup.domain)
        + estimateFloorBytes(setup.floor)
        + estimateRetainedBandsBytes(setup.retainedBands)
      )
    },
    estimatePerWorkerBytes(setup) {
      return (
        2 * 1024 * 1024
        + estimateHeightMapBytes(setup.heightMap)
        + estimateMeshBytes(setup.positions, setup.index)
      )
    },
    create(setup) {
      return createConstantScallopKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      return Array.isArray(p.pieces) && typeof p.shankClearanceHit === 'boolean'
    },
  })

  registerComputeKernel<WaterlineSliceWorkerSetup, WaterlineSliceWorkerJob, WaterlineSliceWorkerResult>({
    kernelId: SURFACE_KERNEL_IDS.waterlineSlices,
    workStealing: { enabled: true, chunkSize: 4 },
    estimateSetupBytes(setup) {
      return 256 + estimateMeshBytes(setup.positions, setup.index)
    },
    estimatePerWorkerBytes(setup) {
      return 4 * 1024 * 1024 + estimateMeshBytes(setup.positions, setup.index) * 2
    },
    create(setup) {
      return createWaterlineSliceKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      return (
        p.z === expectedJob.payload.z
        && typeof p.clampedZ === 'number'
        && Number.isFinite(p.clampedZ)
        && Array.isArray(p.meshPaths)
        && typeof p.sliceVerts === 'number'
        && p.sliceVerts >= 0
      )
    },
  })

  registerComputeKernel<WaterlineOffsetWorkerSetup, WaterlineOffsetWorkerJob, WaterlineOffsetWorkerResult>({
    kernelId: SURFACE_KERNEL_IDS.waterlineOffsets,
    estimateSetupBytes() {
      return 64
    },
    estimatePerWorkerBytes() {
      return 4 * 1024 * 1024
    },
    create(setup) {
      return createWaterlineOffsetKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      return Array.isArray(result.payload.contourPaths)
    },
  })

  registerComputeKernel<WaterlineBandWorkerSetup, WaterlineBandWorkerJob, WaterlineBandWorkerResult>({
    kernelId: SURFACE_KERNEL_IDS.waterlineBands,
    estimateSetupBytes(setup) {
      let bytes = 256
      for (const add of setup.intersectingAdds) {
        bytes += 48 + estimateClipperPathsBytes(add.paths)
      }
      return bytes
    },
    estimatePerWorkerBytes() {
      return 4 * 1024 * 1024
    },
    create(setup) {
      return createWaterlineBandKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      return Array.isArray(p.items) && p.items.length === expectedJob.payload.tasks.length
    },
  })

  registerComputeKernel<StepdownSliceWorkerSetup, StepdownSliceWorkerJob, StepdownSliceWorkerResult>({
    kernelId: SURFACE_KERNEL_IDS.stepdownSlices,
    workStealing: { enabled: true, chunkSize: 4 },
    estimateSetupBytes(setup) {
      let bytes = 512
      for (const m of setup.models) {
        bytes += 128 + estimateMeshBytes(m.positions, m.index)
      }
      return bytes
    },
    estimatePerWorkerBytes(setup) {
      let meshBytes = 0
      for (const m of setup.models) {
        meshBytes += estimateMeshBytes(m.positions, m.index)
      }
      return 8 * 1024 * 1024 + meshBytes * 2
    },
    create(setup) {
      return createStepdownSliceKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      if (p.levelIndex !== expectedJob.payload.levelIndex || !Array.isArray(p.models)) return false
      for (let i = 0; i < p.models.length; i += 1) {
        const modelOut = p.models[i] as unknown
        if (!isObjectRecord(modelOut) || !isObjectRecord(modelOut.section) || !Array.isArray(modelOut.section.paths)) {
          return false
        }
      }
      return true
    },
  })

  registerComputeKernel<StepdownLevelWorkerSetup, StepdownLevelWorkerJob, StepdownLevelWorkerResult>({
    kernelId: SURFACE_KERNEL_IDS.stepdownLevels,
    estimateSetupBytes() {
      return 256
    },
    estimatePerWorkerBytes() {
      return 4 * 1024 * 1024
    },
    create(setup) {
      return createStepdownLevelKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      return Array.isArray(p.items) && p.items.length === expectedJob.payload.items.length
    },
  })

  registerComputeKernel<CleanupLevelWorkerSetup, CleanupLevelWorkerJob, CleanupLevelWorkerResult>({
    kernelId: SURFACE_KERNEL_IDS.cleanupLevels,
    estimateSetupBytes() {
      return 512
    },
    estimatePerWorkerBytes() {
      return 4 * 1024 * 1024
    },
    create(setup) {
      return createCleanupLevelKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      return Array.isArray(p.plans) && p.plans.length === expectedJob.payload.items.length
    },
  })

  registerComputeKernel<RoughLevelWorkerSetup, RoughLevelWorkerJob, RoughLevelWorkerResult>({
    kernelId: SURFACE_KERNEL_IDS.roughLevels,
    estimateSetupBytes() {
      return 512
    },
    estimatePerWorkerBytes() {
      return 4 * 1024 * 1024
    },
    create(setup) {
      return createRoughLevelKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      return Array.isArray(p.items) && p.items.length === expectedJob.payload.items.length
    },
  })

  registerComputeKernel<RoughLevelWorkerSetup, RoughLevelWorkerJob, RoughLevelWorkerResult>({
    kernelId: SURFACE_KERNEL_IDS.roughLevelClear,
    estimateSetupBytes() {
      return 512
    },
    estimatePerWorkerBytes() {
      return 4 * 1024 * 1024
    },
    create(setup) {
      return createRoughLevelKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      if (!Array.isArray(p.items) || p.items.length !== expectedJob.payload.items.length) return false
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
  })

  registerComputeKernel<LinkedRestSweepSetup, LinkedRestSweepJob, LinkedRestSweepResult>({
    kernelId: SURFACE_KERNEL_IDS.linkedRestSweep,
    estimateSetupBytes(setup) {
      let bytes = 256
      for (const pass of setup.priorPasses) {
        bytes += 64 + pass.moves.length * 96
      }
      return bytes
    },
    estimatePerWorkerBytes(setup) {
      let bytes = 2 * 1024 * 1024
      for (const pass of setup.priorPasses) {
        bytes += pass.moves.length * 96
      }
      return bytes
    },
    create(setup) {
      return createLinkedRestSweepKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      return (
        p.priorPassIndex === expectedJob.payload.priorPassIndex
        && p.z === expectedJob.payload.z
        && Array.isArray(p.swept)
      )
    },
  })

  registerComputeKernel<RestPlanDropSetup, RestPlanDropJob, RestPlanDropResult>({
    kernelId: SURFACE_KERNEL_IDS.restPlanDrops,
    estimateSetupBytes(setup) {
      return (
        512
        + estimateHeightMapBytes(setup.heightMap)
        + estimateMeshBytes(setup.positions, setup.index)
        + estimateFloorBytes(setup.floor)
        + estimateRetainedBandsBytes(setup.retainedBands)
      )
    },
    estimatePerWorkerBytes(setup) {
      return (
        2 * 1024 * 1024
        + estimateHeightMapBytes(setup.heightMap)
        + estimateMeshBytes(setup.positions, setup.index)
      )
    },
    create(setup) {
      return createRestPlanDropKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      if (expectedJob.payload.mode === 'liftEndpoints') {
        const tipZs = result.payload.mode === 'liftEndpoints' ? result.payload.tipZs : undefined
        return isNumericSequence(tipZs) && tipZs.length === expectedJob.payload.xs.length
      }
      const cutZs = result.payload.mode !== 'liftEndpoints' ? result.payload.cutZs : undefined
      return isNumericSequence(cutZs) && cutZs.length === (expectedJob.payload.cellCoords.length >>> 1)
    },
  })

  registerComputeKernel<RestPeelScanlineSetup, RestPeelScanlineJob, RestPeelScanlineResult>({
    kernelId: SURFACE_KERNEL_IDS.restPeelScanlines,
    estimateSetupBytes(setup) {
      let contourBytes = 64
      for (let i = 0; i < setup.rotatedContours.length; i += 1) {
        contourBytes += 32 + setup.rotatedContours[i].length * 16
      }
      if (setup.regions) {
        for (let i = 0; i < setup.regions.length; i += 1) {
          contourBytes += 32 + setup.regions[i].length * 16
        }
      }
      const maskBytes = setup.rasterMask ? setup.rasterMask.cellClass.byteLength * 2 : 0
      return (
        512
        + setup.stockZ.byteLength
        + setup.surfaceZWindow.byteLength
        + (setup.residualGrid?.cellUpperResidual.byteLength ?? 0)
        + contourBytes
        + maskBytes
        + estimateFloorBytes(setup.floor)
        + estimateRetainedBandsBytes(setup.retainedBands)
      )
    },
    estimatePerWorkerBytes(setup) {
      return (
        2 * 1024 * 1024
        + setup.stockZ.byteLength
        + setup.surfaceZWindow.byteLength
      )
    },
    create(setup) {
      return createRestPeelScanlineKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      if (expectedJob.payload.mode === 'liftEndpoints') {
        return p.mode === 'liftEndpoints' && isNumericSequence(p.tipZs) && p.tipZs.length === expectedJob.payload.xs.length
      }
      if (expectedJob.payload.mode === 'linkPass') {
        return (
          p.mode === 'linkPass'
          && p.passArrayIndex === expectedJob.payload.passArrayIndex
          && isNumericSequence(p.packedKinds)
          && isNumericSequence(p.packedCoords)
          && p.packedCoords.length === p.packedKinds.length * 6
          && isNumericSequence(p.stepLevelsArr)
        )
      }
      if (p.mode === 'liftEndpoints' || p.mode === 'linkPass') return false
      if (p.passArrayIndex !== expectedJob.payload.passArrayIndex) return false
      if (p.runLengths !== undefined || p.runCoords !== undefined) {
        return (
          isNumericSequence(p.runLengths)
          && isNumericSequence(p.runCoords)
          && p.runCoords.length % 4 === 0
        )
      }
      return Array.isArray(p.runs)
    },
  })

  registerComputeKernel<StockMapBandSetup, StockMapBandJob, StockMapBandResult>({
    kernelId: SURFACE_KERNEL_IDS.stockMapBands,
    estimateSetupBytes(setup) {
      return 256 + setup.tools.length * 256
    },
    estimatePerWorkerBytes(setup) {
      return 2 * 1024 * 1024 + setup.width * setup.fullHeight * 4
    },
    create(setup) {
      return createStockMapBandKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      const bandRows = Math.max(0, expectedJob.payload.rowEnd - expectedJob.payload.rowStart + 1)
      if (p.rowStart !== expectedJob.payload.rowStart || !isNumericSequence(p.stockZ)) return false
      return bandRows === 0 ? p.stockZ.length === 0 : p.stockZ.length > 0 && p.stockZ.length % bandRows === 0
    },
  })

  registerComputeKernel<BallContactChunkSetup, BallContactChunkJob, BallContactChunkResult>({
    kernelId: SURFACE_KERNEL_IDS.ballContactChunks,
    estimateSetupBytes(setup) {
      return (
        512
        + estimateHeightMapBytes(setup.heightMap)
        + (setup.priorStockMap?.byteLength ?? 0)
      )
    },
    estimatePerWorkerBytes(setup) {
      return (
        2 * 1024 * 1024
        + estimateHeightMapBytes(setup.heightMap)
        + setup.heightMap.data.byteLength * 2
      )
    },
    create(setup) {
      return createBallContactChunkKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      const moveCount = expectedJob.payload.kinds.length
      if (p.startIndex !== expectedJob.payload.startIndex) return false
      if (!isNumericSequence(p.moveContactAngles) || p.moveContactAngles.length !== moveCount) return false
      if (
        p.moveRemainingStockRatio !== undefined
        && (!isNumericSequence(p.moveRemainingStockRatio) || p.moveRemainingStockRatio.length !== moveCount)
      ) {
        return false
      }
      if (!isNumericSequence(p.bins) || p.bins.length !== 9) return false
      return typeof p.totalCutDistance === 'number' && Number.isFinite(p.totalCutDistance) && typeof p.shankLiftHit === 'boolean'
    },
  })

  registerComputeKernel<LinearMoveOptimizeSetup, LinearMoveOptimizeJob, LinearMoveOptimizeResult>({
    kernelId: SURFACE_KERNEL_IDS.linearMoveOptimize,
    estimateSetupBytes() {
      return 64
    },
    estimatePerWorkerBytes() {
      return 2 * 1024 * 1024
    },
    create(setup) {
      return createLinearMoveOptimizeKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      if (p.startIndex !== expectedJob.payload.startIndex) return false
      if (!isNumericSequence(p.keptFromIdx) || !isNumericSequence(p.keptToIdx)) return false
      return p.keptFromIdx.length === p.keptToIdx.length && p.keptFromIdx.length <= expectedJob.payload.count
    },
  })

  registerComputeKernel<ChipLoadFeedSetup, ChipLoadFeedJob, ChipLoadFeedResult>({
    kernelId: SURFACE_KERNEL_IDS.chipLoadFeed,
    estimateSetupBytes(setup) {
      return (
        512
        + (setup.heightMap ? estimateHeightMapBytes(setup.heightMap) : 0)
        + (setup.stockMap ? setup.stockMap.stockZ.byteLength : 0)
      )
    },
    estimatePerWorkerBytes(setup) {
      return (
        2 * 1024 * 1024
        + (setup.heightMap ? estimateHeightMapBytes(setup.heightMap) : 0)
        + (setup.stockMap ? setup.stockMap.stockZ.byteLength : 0)
      )
    },
    create(setup) {
      return createChipLoadFeedKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      const count = expectedJob.payload.count
      if (p.startIndex !== expectedJob.payload.startIndex) return false
      if (p.quantized !== expectedJob.payload.quantizeInWorker) return false
      if (p.quantized) {
        return (
          isNumericSequence(p.finalScales)
          && p.finalScales.length === count
          && isNumericSequence(p.moveChipLoadRatio)
          && p.moveChipLoadRatio.length === count
        )
      }
      return (
        isNumericSequence(p.rawContinuousScales)
        && p.rawContinuousScales.length === count
        && isNumericSequence(p.moveLengths)
        && p.moveLengths.length === count
      )
    },
  })

  registerComputeKernel<HeightMapBandSetup, HeightMapBandJob, HeightMapBandResult>({
    kernelId: SURFACE_KERNEL_IDS.heightMapBands,
    estimateSetupBytes(setup) {
      return (
        512
        + setup.positions.byteLength
        + setup.index.byteLength
        + (setup.sabData ? setup.sabData.byteLength : 0)
        + (setup.sabWallCoverage ? setup.sabWallCoverage.byteLength : 0)
        + (setup.sabModelOnly ? setup.sabModelOnly.byteLength : 0)
      )
    },
    estimatePerWorkerBytes(setup) {
      const meshBytes = setup.sabData ? 0 : (setup.positions.byteLength + setup.index.byteLength)
      return 2 * 1024 * 1024 + meshBytes
    },
    create(setup) {
      return createHeightMapBandKernelInstance(setup)
    },
    validateResult(result, expectedJob) {
      if (!hasValidEnvelope(result, expectedJob)) return false
      const p = result.payload
      if (p.bandMinRow !== expectedJob.payload.bandMinRow || p.bandMaxRow !== expectedJob.payload.bandMaxRow) {
        return false
      }
      return typeof p.cellRise === 'number' && Number.isFinite(p.cellRise)
    },
  })
}

registerAllSurfaceParallelKernels()
