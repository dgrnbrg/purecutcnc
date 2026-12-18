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
 * Simulation worker pool host, Web-Lock parent-death lifecycle, and
 * `createComputeMultiplexer`-backed logical sub-pool dispatch across concrete
 * simulation/Verify sub-kernels.
 */

import {
  createComputeMultiplexer,
  createComputePool,
  type ComputeJob,
  type ComputeJobResult,
  type ComputeKernel,
  type ComputeMultiplexer,
  type ComputePool,
  type ComputePoolOptions,
  type ComputeWorkerSource,
} from '../computePool/pool'
import {
  COMPUTE_POOL_BUDGET_BYTES,
  MAX_COMPUTE_POOL_WORKERS,
  getRegisteredComputeKernel,
} from '../computePool/protocol'
import { isSharedMemoryAvailable } from '../computePool/sharedMemory'
import type { ComputeSubWorkerLockManager } from '../computePool/subWorkerRunner'
import {
  createWebLockPoolHost,
  type PoolHostWorkerLike,
} from '../computePool/webLockPoolHost'

export const TILED_REPLAY_KERNEL_ID = 'simulation:replayStrip'
export const MODEL_TARGET_STRIP_KERNEL_ID = 'simulation:modelTargetStrip'
export const MODEL_DEVIATION_CLASSIFY_KERNEL_ID = 'simulation:modelDeviationClassify'
export const MODEL_DEVIATION_REGIONS_KERNEL_ID = 'simulation:modelDeviationRegions'

export type SimulationTiledSubKernelId =
  | typeof TILED_REPLAY_KERNEL_ID
  | typeof MODEL_TARGET_STRIP_KERNEL_ID
  | typeof MODEL_DEVIATION_CLASSIFY_KERNEL_ID
  | typeof MODEL_DEVIATION_REGIONS_KERNEL_ID

type GenericComputePool = ComputePool<unknown, unknown, unknown>
type GenericComputeWorkerSource = ComputeWorkerSource<unknown, unknown, unknown>

interface SimulationMuxEntry {
  readonly source: GenericComputeWorkerSource
  readonly mux: ComputeMultiplexer
  readonly pools: Map<string, GenericComputePool>
}

let defaultSimulationWorkerSource: GenericComputeWorkerSource | null = null
let defaultSimulationLanBridge: SimulationLanBatchBridge | null = null

const simulationMuxCache = new WeakMap<GenericComputeWorkerSource, SimulationMuxEntry>()
const activeMuxEntries = new Set<SimulationMuxEntry>()
const activeSimulationPools = new Set<GenericComputePool>()
const poolInFlightBatches = new WeakMap<GenericComputePool, number>()
let totalInFlightBatches = 0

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
    ? (simulationMuxCache.get(source)?.pools.values() ?? [])
    : activeSimulationPools
  for (const pool of pools) {
    if ((poolInFlightBatches.get(pool) ?? 0) === 0) pool.releaseContext()
  }
}

export async function disposeSimulationPools(
  source?: ComputeWorkerSource<unknown, unknown, unknown> | null,
): Promise<void> {
  if (source === null) return
  const entries: SimulationMuxEntry[] = []
  if (source !== undefined) {
    const entry = simulationMuxCache.get(source)
    simulationMuxCache.delete(source)
    if (entry) {
      activeMuxEntries.delete(entry)
      entries.push(entry)
    }
  } else {
    for (const entry of activeMuxEntries) {
      simulationMuxCache.delete(entry.source)
      entries.push(entry)
    }
    activeMuxEntries.clear()
  }

  for (const entry of entries) {
    for (const pool of entry.pools.values()) {
      activeSimulationPools.delete(pool)
      try {
        await pool.dispose()
      } catch {
        // Best-effort pool disposal.
      }
    }
    entry.pools.clear()
    try {
      await entry.mux.dispose()
    } catch {
      // Best-effort multiplexer disposal.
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

export interface SimulationLanBatchBridge {
  hasActivePeers(): boolean
  getRecommendedStripCount?(axisLength: number): number
  runSimulationTiledBatch<TSetup, TJob, TResult>(
    subKernelId: SimulationTiledSubKernelId,
    subSetup: TSetup,
    jobs: readonly ComputeJob<TJob>[],
    options: {
      readonly kernel: ComputeKernel<TSetup, TJob, TResult>
      readonly localPool?: ComputePool<TSetup, TJob, TResult> | null
      readonly localSource: GenericComputeWorkerSource | null
      readonly poolOptions?: ComputePoolOptions
      readonly contextKey?: string
      readonly signal?: AbortSignal
    },
  ): Promise<readonly ComputeJobResult<TResult>[] | null>
}

export function setDefaultSimulationLanBridge(bridge: SimulationLanBatchBridge | null): void {
  defaultSimulationLanBridge = bridge
}

export function getDefaultSimulationLanBridge(): SimulationLanBatchBridge | null {
  return defaultSimulationLanBridge
}

function getOrCreateSimulationSubPool<TSetup, TJob, TResult>(
  source: GenericComputeWorkerSource,
  subKernel: ComputeKernel<TSetup, TJob, TResult>,
  poolOptions?: ComputePoolOptions,
): ComputePool<TSetup, TJob, TResult> {
  let entry = simulationMuxCache.get(source)
  if (entry === undefined) {
    const mux = createComputeMultiplexer({
      maxWorkers: MAX_COMPUTE_POOL_WORKERS,
      maxBufferBytes: poolOptions?.maxBufferBytes ?? COMPUTE_POOL_BUDGET_BYTES,
      availableParallelism: () => source.availableParallelism,
      supportsSharedMemory: source.supportsSharedMemory === true,
      createPhysicalPort: (index) => source.create(index),
    })
    entry = {
      source,
      mux,
      pools: new Map<string, GenericComputePool>(),
    }
    simulationMuxCache.set(source, entry)
    activeMuxEntries.add(entry)
  }
  const key = `${subKernel.kernelId}|${poolOptions?.maxWorkers ?? ''}|${poolOptions?.maxBufferBytes ?? ''}`
  let pool = entry.pools.get(key)
  if (pool === undefined) {
    pool = createComputePool(
      subKernel,
      entry.mux.createLogicalSource(subKernel),
      poolOptions,
    ) as GenericComputePool
    entry.pools.set(key, pool)
    activeSimulationPools.add(pool)
  }
  return pool as ComputePool<TSetup, TJob, TResult>
}

export interface SimulationBatchDispatchOptions {
  readonly contextKey?: string
  readonly signal?: AbortSignal
  readonly lanBridge?: SimulationLanBatchBridge | null
}

export async function runSimulationTiledBatch<TSetup, TJob, TResult>(
  source: GenericComputeWorkerSource | null,
  poolOptions: ComputePoolOptions | undefined,
  subKernelId: SimulationTiledSubKernelId,
  subSetup: TSetup,
  jobs: readonly ComputeJob<TJob>[],
  dispatchOptions: SimulationBatchDispatchOptions = {},
): Promise<readonly ComputeJobResult<TResult>[]> {
  const subKernel = getRegisteredComputeKernel(subKernelId) as ComputeKernel<TSetup, TJob, TResult> | undefined
  if (!subKernel) {
    throw new Error(`simulation tiled batch: sub-kernel ${subKernelId} is not registered`)
  }
  const lanBridge = dispatchOptions.lanBridge !== undefined
    ? dispatchOptions.lanBridge
    : defaultSimulationLanBridge
  if (lanBridge && lanBridge.hasActivePeers() && jobs.length >= 2) {
    const localPool = source !== null ? getOrCreateSimulationSubPool(source, subKernel, poolOptions) : null
    const routed = await lanBridge.runSimulationTiledBatch<TSetup, TJob, TResult>(subKernelId, subSetup, jobs, {
      kernel: subKernel,
      localPool,
      localSource: source,
      poolOptions,
      contextKey: dispatchOptions.contextKey,
      signal: dispatchOptions.signal,
    })
    if (routed !== null) {
      return routed
    }
  }
  const batchContext = {
    setup: subSetup,
    ...(dispatchOptions.contextKey !== undefined ? { contextKey: dispatchOptions.contextKey } : {}),
    ...(dispatchOptions.signal !== undefined ? { signal: dispatchOptions.signal } : {}),
  }
  if (source === null) {
    const serialPool = createComputePool(subKernel, null, poolOptions)
    try {
      return await serialPool.runBatch(jobs, batchContext)
    } finally {
      await serialPool.dispose()
    }
  }
  const pool = getOrCreateSimulationSubPool(source, subKernel, poolOptions)
  totalInFlightBatches += 1
  poolInFlightBatches.set(pool, (poolInFlightBatches.get(pool) ?? 0) + 1)
  try {
    return await pool.runBatch(jobs, batchContext)
  } finally {
    const remaining = Math.max(0, (poolInFlightBatches.get(pool) ?? 1) - 1)
    poolInFlightBatches.set(pool, remaining)
    totalInFlightBatches = Math.max(0, totalInFlightBatches - 1)
  }
}

export interface DispatchSimulationStripKernelOptions<TSetup, TJob> {
  readonly kernelId: SimulationTiledSubKernelId
  readonly setup: TSetup
  readonly jobs: readonly ComputeJob<TJob>[]
  readonly workerSource?: GenericComputeWorkerSource | null
  readonly poolOptions?: ComputePoolOptions
  readonly contextKey?: string
  readonly signal?: AbortSignal
  readonly returnNullOnAbort?: boolean
}

export async function dispatchSimulationStripKernel<TSetup, TJob, TResult>(
  options: DispatchSimulationStripKernelOptions<TSetup, TJob>,
): Promise<readonly ComputeJobResult<TResult>[] | null> {
  if (options.signal?.aborted) {
    if (options.returnNullOnAbort) return null
    throw new DOMException('Aborted', 'AbortError')
  }
  const source = options.workerSource !== undefined ? options.workerSource : getDefaultSimulationWorkerSource()
  if (options.jobs.length <= 1 && !source) {
    const kernel = getRegisteredComputeKernel(options.kernelId) as ComputeKernel<TSetup, TJob, TResult> | undefined
    if (!kernel) {
      throw new Error(`simulation strip kernel ${options.kernelId} is not registered`)
    }
    const instance = kernel.create(options.setup)
    try {
      return instance.run(options.jobs)
    } finally {
      instance.dispose?.()
    }
  }
  try {
    return await runSimulationTiledBatch<TSetup, TJob, TResult>(
      source,
      options.poolOptions,
      options.kernelId,
      options.setup,
      options.jobs,
      {
        ...(options.contextKey !== undefined ? { contextKey: options.contextKey } : {}),
        ...(options.signal !== undefined ? { signal: options.signal } : {}),
      },
    )
  } catch (error) {
    if (options.returnNullOnAbort && options.signal?.aborted) {
      return null
    }
    throw error
  }
}
