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
 * Simulation worker pool host, Web-Lock parent-death lifecycle, strip
 * partitioning, and multiplexed kernel dispatch (`simulation:tiled`).
 */

import {
  createComputePool,
  planComputePool,
  type ComputeJob,
  type ComputeJobResult,
  type ComputeKernel,
  type ComputePool,
  type ComputePoolOptions,
  type ComputeWorkerSource,
} from '../computePool/pool'
import {
  collectTransferables,
  estimateSetupBytes,
  getRegisteredComputeKernel,
  registerComputeKernel,
} from '../computePool/protocol'
import { isSharedMemoryAvailable } from '../computePool/sharedMemory'
import type { ComputeSubWorkerLockManager } from '../computePool/subWorkerRunner'
import {
  createWebLockPoolHost,
  type PoolHostWorkerLike,
} from '../computePool/webLockPoolHost'
import { createHash64, mixTypedViewHash } from '../bufferHash'
import { moveIsMaterialRemoving } from './replayKernel'
import type { ReplayStripJob, ReplayStripResult, ReplayStripSetup } from './tiledReplayDispatch'
import type {
  ModelDeviationClassifyJob,
  ModelDeviationClassifyResult,
  ModelDeviationClassifySetup,
  ModelDeviationRegionsJob,
  ModelDeviationRegionsResult,
  ModelDeviationRegionsSetup,
  ModelTargetStripJob,
  ModelTargetStripResult,
  ModelTargetStripSetup,
} from './tiledVerify'
import type { SimulationGrid, SimulationReplayItem } from './types'

export const DEFAULT_REPLAY_HALO_CELLS = 1

export const TILED_REPLAY_KERNEL_ID = 'simulation:replayStrip'
export const MODEL_TARGET_STRIP_KERNEL_ID = 'simulation:modelTargetStrip'
export const MODEL_DEVIATION_CLASSIFY_KERNEL_ID = 'simulation:modelDeviationClassify'
export const MODEL_DEVIATION_REGIONS_KERNEL_ID = 'simulation:modelDeviationRegions'
export const SIMULATION_TILED_KERNEL_ID = 'simulation:tiled'

export type StripSplitAxis = 'rows' | 'cols'

export interface StripPartition {
  readonly stripIndex: number
  readonly axis: StripSplitAxis
  readonly intColStart: number
  readonly intColEnd: number
  readonly intRowStart: number
  readonly intRowEnd: number
  readonly winColStart: number
  readonly winColEnd: number
  readonly winRowStart: number
  readonly winRowEnd: number
}

type GenericComputePool = ComputePool<unknown, unknown, unknown>
type GenericComputeWorkerSource = ComputeWorkerSource<unknown, unknown, unknown>

let defaultSimulationWorkerSource: GenericComputeWorkerSource | null = null

const simulationPoolCache = new WeakMap<GenericComputeWorkerSource, Map<string, GenericComputePool>>()
const activeSimulationPools = new Set<GenericComputePool>()
const poolToSource = new WeakMap<GenericComputePool, { readonly source: GenericComputeWorkerSource; readonly key: string }>()
const poolInFlightBatches = new WeakMap<GenericComputePool, number>()
let totalInFlightBatches = 0

const fnKeyIds = new WeakMap<(...args: never[]) => unknown, number>()
let nextFnKeyId = 1

function poolOptionsCacheKey(options?: ComputePoolOptions): string {
  if (!options) return 'default'
  const fn = options.estimateSetupBytes as ((...args: never[]) => unknown) | undefined
  let es = ''
  if (fn !== undefined) {
    let id = fnKeyIds.get(fn)
    if (id === undefined) {
      id = nextFnKeyId++
      fnKeyIds.set(fn, id)
    }
    es = String(id)
  }
  const key = `${options.maxWorkers ?? ''}|${options.maxBufferBytes ?? ''}|${options.perWorkerBytes ?? ''}|${es}`
  return key === '|||' ? 'default' : key
}

export type SimulationLockManager = ComputeSubWorkerLockManager

export interface SimulationWorkerSourceOptions {
  readonly locks?: SimulationLockManager | null
  readonly parentLockName?: string
  readonly leasePingIntervalMs?: number
}

const sourceCleanupMap = new WeakMap<GenericComputeWorkerSource, () => void>()
const activeSourceCleanups = new Set<() => void>()

export type SimulationWorkerLike = PoolHostWorkerLike

/**
 * Wrap a browser `Worker` factory in a `ComputeWorkerSource` without referencing
 * global `Worker` directly inside `src/engine/simulation/`.
 *
 * Delegates Web-Lock grant awaiting, heartbeat ping fallback, and port buffering
 * to `createWebLockPoolHost()`.
 */
export function createSimulationWorkerSource(
  workerFactory: () => SimulationWorkerLike,
  availableParallelism?: number,
  options: SimulationWorkerSourceOptions = {},
): ComputeWorkerSource<unknown, unknown, unknown> {
  const cleanup = (): void => {
    host.cleanup()
    activeSourceCleanups.delete(cleanup)
  }

  const host = createWebLockPoolHost({
    locks: options.locks,
    parentLockName: options.parentLockName,
    lockNamePrefix: 'purecut-sim-parent',
    leasePingIntervalMs: options.leasePingIntervalMs,
    workerLabel: 'simulation sub-worker',
    releaseLockWhenIdle: true,
    onAllPortsClosed: () => {
      activeSourceCleanups.delete(cleanup)
    },
  })

  const source: ComputeWorkerSource<unknown, unknown, unknown> = {
    availableParallelism,
    supportsSharedMemory: isSharedMemoryAvailable(),
    create: <TSetup, TJob, TResult>() => {
      activeSourceCleanups.add(cleanup)
      return host.wrapWorker<TSetup, TJob, TResult>(workerFactory())
    },
  }

  sourceCleanupMap.set(source, cleanup)
  return source
}

export function hasInFlightSimulationPoolBatch(): boolean {
  return totalInFlightBatches > 0
}

export function releaseSimulationPoolContexts(
  source?: ComputeWorkerSource<unknown, unknown, unknown> | null,
): void {
  if (source === null) return
  const pools = source !== undefined
    ? (simulationPoolCache.get(source)?.values() ?? [])
    : activeSimulationPools
  for (const pool of pools) {
    if ((poolInFlightBatches.get(pool) ?? 0) === 0) pool.releaseContext()
  }
}

export async function disposeSimulationPools(
  source?: ComputeWorkerSource<unknown, unknown, unknown> | null,
): Promise<void> {
  if (source === null) return
  let pools: GenericComputePool[]
  if (source !== undefined) {
    const byOptions = simulationPoolCache.get(source)
    simulationPoolCache.delete(source)
    pools = byOptions ? [...byOptions.values()] : []
    byOptions?.clear()
  } else {
    pools = [...activeSimulationPools]
    activeSimulationPools.clear()
  }
  for (const pool of pools) {
    if (source !== undefined) {
      activeSimulationPools.delete(pool)
    } else {
      const entry = poolToSource.get(pool)
      if (entry) simulationPoolCache.get(entry.source)?.delete(entry.key)
    }
    try {
      await pool.dispose()
    } catch {
      // Best-effort pool disposal.
    }
  }
  if (source !== undefined) {
    sourceCleanupMap.get(source)?.()
  } else {
    for (const cleanup of [...activeSourceCleanups]) cleanup()
  }
}

export function setDefaultSimulationWorkerSource(
  source: ComputeWorkerSource<unknown, unknown, unknown> | null,
): void {
  const previous = defaultSimulationWorkerSource
  defaultSimulationWorkerSource = source
  if (previous !== null && previous !== source) {
    void disposeSimulationPools(previous)
  }
}

export function getDefaultSimulationWorkerSource(): ComputeWorkerSource<unknown, unknown, unknown> | null {
  return defaultSimulationWorkerSource
}

// ── Dominant-Axis Partitioning, Halo Wrap & Hashing Helpers ─────────────────

export function chooseStripSplitAxis(items: readonly SimulationReplayItem[]): StripSplitAxis {
  let sumAbsDx = 0
  let sumAbsDy = 0
  for (let i = 0; i < items.length; i += 1) {
    const moves = items[i].toolpath.moves
    for (let j = 0; j < moves.length; j += 1) {
      const move = moves[j]
      if (!moveIsMaterialRemoving(move)) continue
      sumAbsDx += Math.abs(move.to.x - move.from.x)
      sumAbsDy += Math.abs(move.to.y - move.from.y)
    }
  }
  return sumAbsDx >= sumAbsDy ? 'rows' : 'cols'
}

export function wrapGridIndex(index: number, count: number, periodic: boolean): number {
  if (count <= 0) return 0
  if (periodic) {
    const mod = index % count
    return mod < 0 ? mod + count : mod
  }
  return index < 0 ? 0 : index >= count ? count - 1 : index
}

export function readHaloCellHeight(
  topZ: Float32Array,
  cols: number,
  rows: number,
  col: number,
  row: number,
  wrap?: SimulationGrid['wrap'],
): number {
  const c = wrapGridIndex(col, cols, wrap?.axis === 'x')
  const r = wrapGridIndex(row, rows, wrap?.axis === 'y')
  return topZ[r * cols + c]
}

export function planStripPartitions(
  cols: number,
  rows: number,
  axis: StripSplitAxis,
  requestedStrips: number,
  haloCells: number = DEFAULT_REPLAY_HALO_CELLS,
): readonly StripPartition[] {
  const axisLen = axis === 'rows' ? rows : cols
  const stripCount = Math.max(1, Math.min(axisLen, Math.floor(requestedStrips)))
  const halo = Math.max(0, Math.floor(haloCells))
  const baseSize = Math.floor(axisLen / stripCount)
  const remainder = axisLen % stripCount
  const partitions: StripPartition[] = []
  let cursor = 0

  for (let stripIndex = 0; stripIndex < stripCount; stripIndex += 1) {
    const span = baseSize + (stripIndex < remainder ? 1 : 0)
    const intStart = cursor
    const intEnd = cursor + span - 1
    cursor += span
    const winStart = Math.max(0, intStart - halo)
    const winEnd = Math.min(axisLen - 1, intEnd + halo)
    const byRows = axis === 'rows'
    partitions.push({
      stripIndex,
      axis,
      intColStart: byRows ? 0 : intStart,
      intColEnd: byRows ? cols - 1 : intEnd,
      intRowStart: byRows ? intStart : 0,
      intRowEnd: byRows ? intEnd : rows - 1,
      winColStart: byRows ? 0 : winStart,
      winColEnd: byRows ? cols - 1 : winEnd,
      winRowStart: byRows ? winStart : 0,
      winRowEnd: byRows ? winEnd : rows - 1,
    })
  }
  return partitions
}

export function hashMixNumber(hash: number, value: number): number {
  const intVal = Number.isFinite(value) ? Math.imul(Math.floor(value * 1e6) | 0, 1) : 0x7f7f7f7f
  hash ^= intVal & 0xffff
  hash = Math.imul(hash, 0x01000193)
  hash ^= (intVal >>> 16) & 0xffff
  return Math.imul(hash, 0x01000193)
}

export function hashMixTypedArray(hash: number, view: ArrayBufferView): number {
  const state = createHash64(hashMixNumber(hash, view.byteLength), hash ^ 0x9e3779b9)
  mixTypedViewHash(state, view)
  return (state.h1 ^ state.h2) >>> 0
}

// ── Multiplexed Tiled Simulation Kernel & Batch Runner ──────────────────────

export type SimulationTiledSubKernelId =
  | typeof TILED_REPLAY_KERNEL_ID
  | typeof MODEL_TARGET_STRIP_KERNEL_ID
  | typeof MODEL_DEVIATION_CLASSIFY_KERNEL_ID
  | typeof MODEL_DEVIATION_REGIONS_KERNEL_ID

export type SimulationTiledSetup =
  | { readonly subKernelId: typeof TILED_REPLAY_KERNEL_ID; readonly subSetup: ReplayStripSetup }
  | { readonly subKernelId: typeof MODEL_TARGET_STRIP_KERNEL_ID; readonly subSetup: ModelTargetStripSetup }
  | { readonly subKernelId: typeof MODEL_DEVIATION_CLASSIFY_KERNEL_ID; readonly subSetup: ModelDeviationClassifySetup }
  | { readonly subKernelId: typeof MODEL_DEVIATION_REGIONS_KERNEL_ID; readonly subSetup: ModelDeviationRegionsSetup }

export type SimulationTiledJob =
  | ReplayStripJob
  | ModelTargetStripJob
  | ModelDeviationClassifyJob
  | ModelDeviationRegionsJob

export type SimulationTiledResult =
  | ReplayStripResult
  | ModelTargetStripResult
  | ModelDeviationClassifyResult
  | ModelDeviationRegionsResult

function resolveTiledSubKernel(
  subKernelId: SimulationTiledSubKernelId,
): ComputeKernel<SimulationTiledSetup['subSetup'], SimulationTiledJob, SimulationTiledResult> {
  const registered = getRegisteredComputeKernel(subKernelId)
  if (registered === undefined) {
    throw new Error(`simulation tiled multiplex: sub-kernel ${subKernelId} is not registered`)
  }
  return registered as unknown as ComputeKernel<
    SimulationTiledSetup['subSetup'],
    SimulationTiledJob,
    SimulationTiledResult
  >
}

function detectSubKernelFromResult(sample: unknown): SimulationTiledSubKernelId | null {
  if (!sample || typeof sample !== 'object') return null
  if ('interiorTopZ' in sample) return TILED_REPLAY_KERNEL_ID
  if ('heights' in sample) return MODEL_TARGET_STRIP_KERNEL_ID
  if ('cellClasses' in sample && 'deviation' in sample) return MODEL_DEVIATION_CLASSIFY_KERNEL_ID
  if ('stripLabels' in sample && 'components' in sample) return MODEL_DEVIATION_REGIONS_KERNEL_ID
  return null
}

function jobMatchesSubKernel(jobPayload: unknown, subId: SimulationTiledSubKernelId): boolean {
  if (!jobPayload || typeof jobPayload !== 'object') return false
  return subId === TILED_REPLAY_KERNEL_ID ? 'intRowStart' in jobPayload : 'rowStart' in jobPayload
}

export const SIMULATION_TILED_MULTIPLEX_KERNEL: ComputeKernel<
  SimulationTiledSetup,
  SimulationTiledJob,
  SimulationTiledResult
> = {
  kernelId: SIMULATION_TILED_KERNEL_ID,

  estimateSetupBytes(setup) {
    const sub = resolveTiledSubKernel(setup.subKernelId)
    return sub.estimateSetupBytes ? sub.estimateSetupBytes(setup.subSetup) : estimateSetupBytes(setup.subSetup)
  },

  estimatePerWorkerBytes(setup) {
    const sub = resolveTiledSubKernel(setup.subKernelId)
    if (sub.estimatePerWorkerBytes) return sub.estimatePerWorkerBytes(setup.subSetup)
    return sub.estimateSetupBytes ? sub.estimateSetupBytes(setup.subSetup) : estimateSetupBytes(setup.subSetup)
  },

  resultTransfer(results) {
    if (results.length === 0) return []
    const subId = detectSubKernelFromResult(results[0].payload)
    const sub = subId !== null ? getRegisteredComputeKernel(subId) : undefined
    if (sub?.resultTransfer) {
      return sub.resultTransfer(results as readonly ComputeJobResult<unknown>[])
    }
    return collectTransferables(results)
  },

  validateResult(result, expectedJob, setup?: SimulationTiledSetup) {
    if (!result || !expectedJob || result.jobIndex !== expectedJob.jobIndex) return false
    const detected = detectSubKernelFromResult(result.payload)
    const subId = setup ? setup.subKernelId : detected
    if (subId === null || detected !== subId || (!setup && !jobMatchesSubKernel(expectedJob.payload, subId))) {
      return false
    }
    const sub = resolveTiledSubKernel(subId) as unknown as {
      validateResult?(
        r: ComputeJobResult<SimulationTiledResult>,
        j: ComputeJob<SimulationTiledJob>,
        s?: SimulationTiledSetup['subSetup'],
      ): boolean
    }
    return sub.validateResult ? sub.validateResult(result, expectedJob, setup?.subSetup) : true
  },

  create(setup) {
    return resolveTiledSubKernel(setup.subKernelId).create(setup.subSetup)
  },
}

registerComputeKernel(SIMULATION_TILED_MULTIPLEX_KERNEL)

function getOrCreateSimulationPool(
  source: GenericComputeWorkerSource,
  poolOptions?: ComputePoolOptions,
): ComputePool<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult> {
  let byOptions = simulationPoolCache.get(source)
  if (byOptions === undefined) {
    byOptions = new Map<string, GenericComputePool>()
    simulationPoolCache.set(source, byOptions)
  }
  const key = poolOptionsCacheKey(poolOptions)
  let pool = byOptions.get(key)
  if (pool === undefined) {
    pool = createComputePool(
      SIMULATION_TILED_MULTIPLEX_KERNEL,
      source as ComputeWorkerSource<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult>,
      poolOptions,
    ) as GenericComputePool
    byOptions.set(key, pool)
    activeSimulationPools.add(pool)
    poolToSource.set(pool, { source, key })
  }
  return pool as ComputePool<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult>
}

export interface SimulationBatchDispatchOptions {
  readonly contextKey?: string
  readonly signal?: AbortSignal
}

export async function runSimulationTiledBatch<TJob extends SimulationTiledJob, TResult extends SimulationTiledResult>(
  source: GenericComputeWorkerSource | null,
  poolOptions: ComputePoolOptions | undefined,
  subSetup: SimulationTiledSetup,
  jobs: readonly ComputeJob<TJob>[],
  dispatchOptions: SimulationBatchDispatchOptions = {},
): Promise<readonly ComputeJobResult<TResult>[]> {
  const batchContext = {
    setup: subSetup,
    ...(dispatchOptions.contextKey !== undefined ? { contextKey: dispatchOptions.contextKey } : {}),
    ...(dispatchOptions.signal !== undefined ? { signal: dispatchOptions.signal } : {}),
  }
  if (source === null) {
    const serialPool = createComputePool(
      SIMULATION_TILED_MULTIPLEX_KERNEL,
      null,
      poolOptions,
    )
    try {
      const results = await serialPool.runBatch(jobs, batchContext)
      return results as readonly ComputeJobResult<TResult>[]
    } finally {
      await serialPool.dispose()
    }
  }
  const pool = getOrCreateSimulationPool(source, poolOptions)
  totalInFlightBatches += 1
  poolInFlightBatches.set(pool, (poolInFlightBatches.get(pool) ?? 0) + 1)
  try {
    const results = await pool.runBatch(jobs, batchContext)
    return results as readonly ComputeJobResult<TResult>[]
  } finally {
    const remaining = Math.max(0, (poolInFlightBatches.get(pool) ?? 1) - 1)
    poolInFlightBatches.set(pool, remaining)
    totalInFlightBatches = Math.max(0, totalInFlightBatches - 1)
  }
}

export function planRecommendedStripCount(
  axisLength: number,
  workerSource?: ComputeWorkerSource<unknown, unknown, unknown> | null,
): number {
  const plan = planComputePool({
    jobCount: axisLength,
    availableParallelism: workerSource?.availableParallelism ?? null,
    perWorkerBytes: 0,
  })
  return plan.workers
}

export interface TypedArraySliceable<T> {
  readonly length: number
  subarray(start?: number, end?: number): T
  slice(start?: number, end?: number): T
  set(array: T, offset?: number): void
}

export function extractWindowSlice<T extends TypedArraySliceable<T>>(
  src: T,
  fullCols: number,
  winColStart: number,
  winColEnd: number,
  winRowStart: number,
  winRowEnd: number,
  ctor: new (length: number) => T,
): T {
  const winCols = winColEnd - winColStart + 1
  const winRows = winRowEnd - winRowStart + 1
  if (winColStart === 0 && winCols === fullCols) {
    return src.slice(winRowStart * fullCols, (winRowEnd + 1) * fullCols)
  }
  const out = new ctor(winCols * winRows)
  for (let r = 0; r < winRows; r += 1) {
    const srcStart = (winRowStart + r) * fullCols + winColStart
    out.set(src.subarray(srcStart, srcStart + winCols), r * winCols)
  }
  return out
}

export function sliceInterior<T extends TypedArraySliceable<T>>(
  winBuf: T,
  winColStart: number,
  winRowStart: number,
  winStride: number,
  intColStart: number,
  intColEnd: number,
  intRowStart: number,
  intRowEnd: number,
  strideScale: number,
  ctor: new (length: number) => T,
): T {
  const intCols = intColEnd - intColStart + 1
  const intRows = intRowEnd - intRowStart + 1
  const out = new ctor(intCols * intRows * strideScale)
  if (intColStart === winColStart && intCols === winStride) {
    const srcStart = (intRowStart - winRowStart) * winStride * strideScale
    out.set(winBuf.subarray(srcStart, srcStart + intCols * intRows * strideScale))
    return out
  }
  for (let r = 0; r < intRows; r += 1) {
    const srcRow = intRowStart + r - winRowStart
    const srcOff = (srcRow * winStride + (intColStart - winColStart)) * strideScale
    out.set(winBuf.subarray(srcOff, srcOff + intCols * strideScale), r * intCols * strideScale)
  }
  return out
}
