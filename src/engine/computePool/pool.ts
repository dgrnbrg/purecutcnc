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
 * Transport-agnostic bounded multi-worker `ComputePool` (Seam 1).
 *
 * Aligns with `rotaryAnglePool.ts` invariants:
 * - Zero DOM, zero WebWorker, zero Node globals, zero `SharedArrayBuffer`.
 * - Worker count: `min(jobCount, 8, max(1, availableParallelism - 2), floor(512 MiB / perWorkerBytes))`.
 * - `maxWorkers` may lower the ceiling, never raise it above `8`.
 * - Unknown `availableParallelism` or `<= 1` worker fitting budget runs serially.
 * - Warm context retention across consecutive `runBatch()` calls under the same
 *   `contextKey` until `releaseContext()`, LRU eviction (`evicted`), or `dispose()`.
 * - Opt-in `AtomicsWorkQueue` work-stealing only for kernels/options enabling it
 *   with lightweight job descriptors (`<= 64 KiB`); otherwise static `1/W`
 *   partitioning so jobs are never broadcast `W * J` times.
 * - `AbortSignal` mid-install / mid-batch cancellation without pool degradation.
 */

import type {
  ComputeJob,
  ComputeJobResult,
  ComputeKernel,
  ComputeKernelInstance,
  ComputePoolOptions,
  ComputePoolStats,
  ComputePoolWorkerPlan,
  ComputeWorkerPort,
  ComputeWorkerReply,
  ComputeWorkerSource,
} from './protocol'
import {
  COMPUTE_POOL_BUDGET_BYTES,
  COMPUTE_POOL_PROTOCOL_VERSION,
  MAX_COMPUTE_POOL_WORKERS,
  asComputeSetupFailure,
  collectTransferables,
  computeSetupFailure,
  copyComputeSetup,
  estimateSetupByteBreakdown,
  estimateSetupBytes,
  isComputeSetupFailure,
} from './protocol'
import { AtomicsWorkQueue, isSharedMemoryAvailable, shareSetupTypedArrays } from './sharedMemory'

export {
  COMPUTE_POOL_BUDGET_BYTES,
  COMPUTE_POOL_PROTOCOL_VERSION,
  MAX_COMPUTE_POOL_WORKERS,
}
export type {
  ComputeJob,
  ComputeJobResult,
  ComputeKernel,
  ComputeKernelInstance,
  ComputePoolOptions,
  ComputePoolStats,
  ComputePoolWorkerPlan,
  ComputeWorkerPort,
  ComputeWorkerSource,
}

const MAX_WORK_STEAL_JOBS_BYTES = 64 * 1024
const MAX_TRACKED_ABORTED_BATCHES = 256
const MAX_EVICTION_RETRIES = 2
const CONTEXT_EVICTED_ERROR_NAME = 'ContextEvictedError'

export interface ComputeBatchContext<TSetup> {
  readonly setup: TSetup
  readonly contextKey?: string
  readonly signal?: AbortSignal
}

export interface ComputePool<TSetup, TJob, TResult> {
  installContext(setup: TSetup, contextKey?: string, jobCountHint?: number): Promise<void>
  runBatch(
    jobs: readonly ComputeJob<TJob>[],
    context?: ComputeBatchContext<TSetup>,
  ): Promise<readonly ComputeJobResult<TResult>[]>
  releaseContext(): void
  stats(): ComputePoolStats
  dispose(): Promise<void>
}

function createAbortError(message = 'compute pool: operation aborted'): Error {
  const error = new Error(message)
  error.name = 'AbortError'
  return error
}

function createContextEvictedError(message = 'compute pool: context evicted'): Error {
  const error = new Error(message)
  error.name = CONTEXT_EVICTED_ERROR_NAME
  return error
}

function isContextEvictedError(error: unknown): boolean {
  return error instanceof Error && error.name === CONTEXT_EVICTED_ERROR_NAME
}

/**
 * Estimate total pool memory across `workerCount` workers when shared buffers
 * are counted 1x and private per-worker buffers/scratch are counted N times.
 */
export function estimateTotalPoolBytes(input: {
  readonly workerCount: number
  readonly sharedSetupBytes: number
  readonly perWorkerBytes: number
}): number {
  const shared = Math.max(0, input.sharedSetupBytes)
  const privatePerWorker = Math.max(0, input.perWorkerBytes)
  const workers = Math.max(1, Math.floor(input.workerCount))
  return shared + workers * privatePerWorker
}

export function planComputePool(input: {
  readonly jobCount: number
  readonly availableParallelism?: number | null
  readonly perWorkerBytes: number
  readonly sharedSetupBytes?: number
  readonly maxWorkers?: number
  readonly maxBufferBytes?: number
}): ComputePoolWorkerPlan {
  const maxWorkers = Math.max(
    1,
    Math.min(MAX_COMPUTE_POOL_WORKERS, Math.floor(input.maxWorkers ?? MAX_COMPUTE_POOL_WORKERS)),
  )
  const maxBufferBytes = Math.max(0, input.maxBufferBytes ?? COMPUTE_POOL_BUDGET_BYTES)
  const sharedSetupBytes = Math.max(0, input.sharedSetupBytes ?? 0)
  const perWorkerBytes = Math.max(0, input.perWorkerBytes)
  const parallelism = input.availableParallelism
  const known = typeof parallelism === 'number' && Number.isFinite(parallelism) && parallelism >= 1
  const cores = known ? Math.max(1, Math.floor(parallelism) - 2) : 0
  const remainingBudget = Math.max(0, maxBufferBytes - sharedSetupBytes)
  const budgetWorkers = sharedSetupBytes > maxBufferBytes
    ? 1
    : perWorkerBytes > 0
      ? Math.floor(remainingBudget / perWorkerBytes)
      : (maxBufferBytes > 0 ? maxWorkers : 0)
  const jobs = Math.max(0, Math.floor(input.jobCount))
  const workers = Math.max(1, Math.min(jobs, maxWorkers, cores, budgetWorkers))
  const inflightBytes = estimateTotalPoolBytes({
    workerCount: workers,
    sharedSetupBytes,
    perWorkerBytes,
  })
  const reason: ComputePoolWorkerPlan['reason'] = workers > 1
    ? 'parallel'
    : jobs < 2
      ? 'serial-one-job'
      : !known
        ? 'serial-unknown-concurrency'
        : cores < 2
          ? 'serial-cores'
          : 'serial-budget'
  return {
    workers,
    availableParallelism: known ? Math.floor(parallelism) : null,
    perWorkerBytes,
    sharedSetupBytes,
    inflightBytes,
    budgetWorkers,
    reason,
  }
}

function observed<T>(promise: Promise<T>): Promise<T> {
  void promise.catch(() => {})
  return promise
}

interface ActiveBatch<TSetup, TJob, TResult> {
  readonly id: number
  readonly setup: TSetup
  readonly jobs: readonly ComputeJob<TJob>[]
  readonly jobsByIndex: Map<number, ComputeJob<TJob>>
  readonly collected: Map<number, ComputeJobResult<TResult>>
  readonly missing: Set<number>[]
  readonly workQueue: AtomicsWorkQueue | null
  pendingWorkers: number
  settled: boolean
  resolve: (results: readonly ComputeJobResult<TResult>[]) => void
  reject: (error: Error) => void
}

interface InstallWait {
  readonly epoch: number
  readonly pending: Set<number>
  resolve: () => void
  reject: (error: Error) => void
}

export function createComputePool<TSetup, TJob, TResult>(
  kernel: ComputeKernel<TSetup, TJob, TResult>,
  source?: ComputeWorkerSource<TSetup, TJob, TResult> | null,
  options: ComputePoolOptions = {},
): ComputePool<TSetup, TJob, TResult> {
  const maxWorkers = Math.max(
    1,
    Math.min(MAX_COMPUTE_POOL_WORKERS, Math.floor(options.maxWorkers ?? MAX_COMPUTE_POOL_WORKERS)),
  )
  const maxBufferBytes = Math.max(0, options.maxBufferBytes ?? COMPUTE_POOL_BUDGET_BYTES)

  const ports: ComputeWorkerPort<TSetup, TJob, TResult>[] = []
  const portEpochs: number[] = []
  const abortedBatchIds = new Set<number>()
  let serialKernel: ComputeKernelInstance<TJob, TResult> | null = null
  let serialContextKey: string | null = null
  let serialSetup: TSetup | null = null

  let epoch = 1
  let mode: ComputePoolStats['mode'] = 'serial'
  let fallback: ComputePoolStats['fallback'] = 'none'
  let setupBytes = 0
  let sharedSetupBytes = 0
  let inflightBytes = 0
  let batches = 0
  let rejectedReplies = 0
  let installs = 0
  let disposed = false
  let installed = false
  let installedWorkers = 0
  let installedContextKey: string | null = null
  let installedSetup: TSetup | null = null
  let installedSharedSetup: TSetup | null = null
  let serialMode = source === undefined || source === null
  let batchCounter = 0
  let active: ActiveBatch<TSetup, TJob, TResult> | null = null
  let installWait: InstallWait | null = null
  let queueTail: Promise<void> = Promise.resolve()

  const recordAbortedBatch = (batchId: number): void => {
    if (abortedBatchIds.size >= MAX_TRACKED_ABORTED_BATCHES) {
      const oldest = abortedBatchIds.values().next().value
      if (oldest !== undefined) abortedBatchIds.delete(oldest)
    }
    abortedBatchIds.add(batchId)
  }

  const shouldShareSetup = (): boolean => (
    source?.supportsSharedMemory === true
    && isSharedMemoryAvailable()
    && (kernel.kernelId.startsWith('surface:') || kernel.kernelId.startsWith('simulation:'))
  )

  const prepareWorkerSetup = (setup: TSetup): TSetup => (
    shouldShareSetup()
      ? shareSetupTypedArrays(setup, {
          immutableCache: kernel.kernelId.startsWith('surface:'),
        })
      : setup
  )

  const enqueue = <T>(fn: () => Promise<T>): Promise<T> => {
    const next = queueTail.then(fn, fn)
    queueTail = next.then(() => {}, () => {})
    return next
  }

  const measureSetupBytes = (setup: TSetup): number => {
    if (kernel.estimateSetupBytes) return kernel.estimateSetupBytes(setup)
    if (options.estimateSetupBytes) return options.estimateSetupBytes(setup)
    return estimateSetupBytes(setup)
  }

  const measureSharedSetupBytes = (setup: TSetup, breakdownSharedBytes: number): number => {
    if (kernel.estimateSharedSetupBytes) return Math.max(0, kernel.estimateSharedSetupBytes(setup))
    if (options.sharedSetupBytes !== undefined) return Math.max(0, options.sharedSetupBytes)
    return breakdownSharedBytes
  }

  const measurePerWorkerBytes = (setup: TSetup, sharedBytes: number, breakdownPrivateBytes: number): number => {
    if (options.perWorkerBytes !== undefined) return Math.max(0, options.perWorkerBytes)
    if (kernel.estimatePerWorkerBytes) return Math.max(0, kernel.estimatePerWorkerBytes(setup) - sharedBytes)
    if (options.estimateSetupBytes) return Math.max(0, options.estimateSetupBytes(setup) - sharedBytes)
    return breakdownPrivateBytes
  }

  const planForSetup = (setup: TSetup, jobCount: number): ComputePoolWorkerPlan => {
    const breakdown = estimateSetupByteBreakdown(setup)
    const sharedBytes = measureSharedSetupBytes(setup, breakdown.sharedBytes)
    const perWorkerBytes = measurePerWorkerBytes(setup, sharedBytes, breakdown.privateBytes)
    return planComputePool({
      jobCount,
      ...(source?.availableParallelism !== undefined
        ? { availableParallelism: source.availableParallelism }
        : {}),
      perWorkerBytes,
      sharedSetupBytes: sharedBytes,
      maxWorkers,
      maxBufferBytes,
    })
  }

  const cloneSetup = (setup: TSetup): TSetup => (
    kernel.copySetup ? kernel.copySetup(setup) : copyComputeSetup(setup)
  )

  const cloneJobs = (jobs: readonly ComputeJob<TJob>[]): readonly ComputeJob<TJob>[] => (
    kernel.copyJobs ? kernel.copyJobs(jobs) : copyComputeSetup(jobs)
  )

  const transferOfSetup = (setup: TSetup): ArrayBuffer[] => (
    kernel.setupTransfer ? kernel.setupTransfer(setup) : collectTransferables(setup)
  )

  const transferOfJobs = (jobs: readonly ComputeJob<TJob>[]): ArrayBuffer[] => (
    kernel.jobTransfer ? kernel.jobTransfer(jobs) : collectTransferables(jobs)
  )

  const runSerial = (
    setup: TSetup,
    contextKey: string | undefined,
    jobs: readonly ComputeJob<TJob>[],
  ): readonly ComputeJobResult<TResult>[] => {
    const needsCreate = serialKernel === null
      || (contextKey !== undefined ? serialContextKey !== contextKey : serialSetup !== setup)
    if (needsCreate) {
      serialKernel?.dispose?.()
      serialKernel = kernel.create(setup)
      serialContextKey = contextKey ?? null
      serialSetup = setup
    }
    const rawResults = serialKernel!.run(jobs)
    const byIndex = new Map<number, ComputeJobResult<TResult>>()
    for (const res of rawResults) {
      if (!Number.isInteger(res.jobIndex) || res.jobIndex < 0) {
        throw new Error(`compute pool: serial kernel returned invalid jobIndex ${res.jobIndex}`)
      }
      if (byIndex.has(res.jobIndex)) {
        throw new Error(`compute pool: serial kernel returned duplicate jobIndex ${res.jobIndex}`)
      }
      byIndex.set(res.jobIndex, res)
    }
    const ordered: ComputeJobResult<TResult>[] = []
    for (const job of jobs) {
      const res = byIndex.get(job.jobIndex)
      if (res === undefined) {
        throw new Error(`compute pool: serial kernel missed jobIndex ${job.jobIndex}`)
      }
      ordered.push(res)
    }
    return ordered
  }

  const stats = (): ComputePoolStats => ({
    mode,
    workers: ports.length,
    fallback,
    setupBytes,
    sharedSetupBytes,
    inflightBytes,
    batches,
    rejectedReplies,
    installs,
  })

  const rejectInstall = (error: Error): void => {
    const wait = installWait
    if (wait === null) return
    installWait = null
    wait.reject(error)
  }

  const rejectBatch = (error: Error): void => {
    const batch = active
    if (batch === null || batch.settled) return
    batch.settled = true
    batch.workQueue?.abort()
    active = null
    batch.reject(error)
  }

  const terminateAllPorts = (): void => {
    for (const port of ports) {
      try {
        port.terminate()
      } catch {
        // Best-effort worker teardown.
      }
    }
    ports.length = 0
    portEpochs.length = 0
  }

  const resetInstalledMetadata = (): void => {
    installed = false
    installedWorkers = 0
    installedContextKey = null
    installedSharedSetup = null
    setupBytes = 0
    sharedSetupBytes = 0
    inflightBytes = 0
  }

  const invalidateWorkerContext = (): void => {
    if (!installed && ports.length === 0) return
    const previousEpoch = epoch
    epoch += 1
    resetInstalledMetadata()
    abortedBatchIds.clear()
    portEpochs.fill(-1)
    for (const port of ports) {
      try {
        port.post({ kind: 'releaseContext', epoch: previousEpoch }, [])
      } catch {
        // Best-effort release notification to warm workers.
      }
    }
  }

  const degrade = (): void => {
    if (disposed) return
    mode = 'serial'
    fallback = 'startup'
    epoch += 1
    serialMode = true
    terminateAllPorts()
    resetInstalledMetadata()
    installedSetup = null
    abortedBatchIds.clear()
  }

  const onReply = (workerIndex: number, reply: ComputeWorkerReply<TResult>): void => {
    if (disposed) return
    switch (reply.kind) {
      case 'ready':
        return
      case 'evicted': {
        if (reply.epoch !== epoch) {
          return
        }
        epoch += 1
        resetInstalledMetadata()
        portEpochs.fill(-1)
        if (installWait !== null && installWait.epoch === reply.epoch) {
          rejectInstall(createContextEvictedError('compute pool: context evicted while installing'))
        }
        if (active !== null && !active.settled) {
          recordAbortedBatch(active.id)
          rejectBatch(createContextEvictedError('compute pool: context evicted while batch was in flight'))
        }
        return
      }
      case 'installed': {
        const wait = installWait
        if (wait === null) {
          rejectedReplies += 1
          return
        }
        if (reply.epoch !== undefined && reply.epoch !== wait.epoch) {
          rejectedReplies += 1
          return
        }
        wait.pending.delete(workerIndex)
        if (wait.pending.size === 0) {
          installWait = null
          wait.resolve()
        }
        return
      }
      case 'error': {
        if (reply.epoch >= 0 && reply.epoch !== epoch) {
          rejectedReplies += 1
          return
        }
        if (abortedBatchIds.has(reply.batchId)) {
          rejectedReplies += 1
          return
        }
        const message = `compute worker: ${reply.message}`
        if (reply.phase === 'setup') {
          if (installWait !== null) rejectInstall(computeSetupFailure(message))
          else rejectBatch(computeSetupFailure(message))
          return
        }
        const batch = active
        if (batch === null || reply.batchId !== batch.id) {
          rejectedReplies += 1
          return
        }
        rejectBatch(new Error(message))
        return
      }
      case 'result': {
        if (reply.epoch !== epoch) {
          rejectedReplies += 1
          return
        }
        if (abortedBatchIds.has(reply.batchId)) {
          rejectedReplies += 1
          return
        }
        const batch = active
        if (batch === null || batch.settled || reply.batchId !== batch.id) {
          rejectedReplies += 1
          return
        }
        if (batch.workQueue !== null) {
          for (const result of reply.results) {
            const jobIndex = result.jobIndex
            if (!Number.isInteger(jobIndex) || jobIndex < 0) {
              rejectBatch(new Error(`compute pool: worker ${workerIndex} returned invalid jobIndex ${jobIndex}`))
              return
            }
            const expectedJob = batch.jobsByIndex.get(jobIndex)
            if (expectedJob === undefined) {
              rejectBatch(new Error(`compute pool: worker ${workerIndex} returned job ${jobIndex} (out-of-range jobIndex)`))
              return
            }
            if (batch.collected.has(jobIndex)) {
              rejectBatch(new Error(`compute pool: worker ${workerIndex} returned job ${jobIndex} (duplicate result)`))
              return
            }
            if (kernel.validateResult && !kernel.validateResult(result, expectedJob, batch.setup)) {
              rejectBatch(new Error(`compute pool: invalid result for job ${jobIndex}`))
              return
            }
            batch.collected.set(jobIndex, result)
          }
          batch.pendingWorkers -= 1
          if (batch.pendingWorkers > 0) return
        } else {
          const missing = batch.missing[workerIndex]
          if (missing === undefined) {
            rejectBatch(new Error(
              `compute pool: reply arrived from worker ${workerIndex} with no assigned jobs in batch ${batch.id}`,
            ))
            return
          }
          for (const result of reply.results) {
            const jobIndex = result.jobIndex
            if (!Number.isInteger(jobIndex) || jobIndex < 0) {
              rejectBatch(new Error(`compute pool: worker ${workerIndex} returned invalid jobIndex ${jobIndex}`))
              return
            }
            if (!missing.has(jobIndex)) {
              const detail = batch.collected.has(jobIndex)
                ? ' (duplicate result)'
                : !batch.jobsByIndex.has(jobIndex)
                  ? ' (out-of-range jobIndex)'
                  : ' (not assigned to this worker)'
              rejectBatch(new Error(`compute pool: worker ${workerIndex} returned job ${jobIndex}${detail}`))
              return
            }
            const expectedJob = batch.jobsByIndex.get(jobIndex)
            if (expectedJob === undefined) {
              rejectBatch(new Error(`compute pool: unknown job ${jobIndex}`))
              return
            }
            if (kernel.validateResult && !kernel.validateResult(result, expectedJob, batch.setup)) {
              rejectBatch(new Error(`compute pool: invalid result for job ${jobIndex}`))
              return
            }
            missing.delete(jobIndex)
            batch.collected.set(jobIndex, result)
          }
          if (missing.size > 0) return
          batch.pendingWorkers -= 1
          if (batch.pendingWorkers > 0) return
        }

        // Strict jobIndex deterministic assembly matching jobs order.
        const ordered: ComputeJobResult<TResult>[] = []
        for (const job of batch.jobs) {
          const result = batch.collected.get(job.jobIndex)
          if (result === undefined) {
            rejectBatch(new Error(`compute pool: missing result for job ${job.jobIndex}`))
            return
          }
          ordered.push(result)
        }
        batch.settled = true
        active = null
        batch.resolve(ordered)
        return
      }
      default:
        return
    }
  }

  const workerFailed = (workerIndex: number, error: Error): void => {
    if (disposed) return
    try {
      void ports[workerIndex]?.terminate()
    } catch {
      // Best effort.
    }
    if (installWait !== null) {
      rejectInstall(computeSetupFailure(error))
      return
    }
    if (active !== null) {
      rejectBatch(computeSetupFailure(error))
      degrade()
      return
    }
    degrade()
  }

  const ensurePorts = (workerCount: number): void => {
    if (!source) throw computeSetupFailure('no worker source available')
    while (ports.length < workerCount) {
      const index = ports.length
      let port: ComputeWorkerPort<TSetup, TJob, TResult>
      try {
        port = source.create(index)
      } catch (error) {
        throw computeSetupFailure(error)
      }
      ports.push(port)
      portEpochs.push(-1)
      port.onReply((reply) => onReply(index, reply))
      port.onFailure((error) => workerFailed(index, error))
      if (disposed || serialMode) {
        throw computeSetupFailure('worker failed during initialization')
      }
    }
  }

  const installOnWorkers = async (
    rawSetup: TSetup,
    workerSetup: TSetup,
    contextKey: string | undefined,
    workerCount: number,
    signal?: AbortSignal,
  ): Promise<void> => {
    if (signal?.aborted) {
      throw createAbortError('compute pool: install aborted')
    }
    for (let index = 0; index < ports.length; index += 1) {
      const prevEpoch = portEpochs[index]
      if (prevEpoch >= 0) {
        portEpochs[index] = -1
        try {
          ports[index].post({ kind: 'releaseContext', epoch: prevEpoch }, [])
        } catch {
          // Best-effort prior context cleanup.
        }
      }
    }
    abortedBatchIds.clear()
    epoch += 1
    resetInstalledMetadata()
    const installEpoch = epoch
    let wait!: Promise<void>
    let abortedMidInstall = false
    const onAbort = (): void => {
      abortedMidInstall = true
      epoch += 1
      resetInstalledMetadata()
      for (let index = 0; index < ports.length; index += 1) {
        if (portEpochs[index] === installEpoch) {
          try {
            ports[index].post({ kind: 'releaseContext', epoch: installEpoch }, [])
          } catch {
            // Best-effort release on abort.
          }
        }
        portEpochs[index] = -1
      }
      rejectInstall(createAbortError('compute pool: install aborted'))
    }
    signal?.addEventListener('abort', onAbort, { once: true })
    try {
      ensurePorts(workerCount)
      const activePortIndices = Array.from({ length: workerCount }, (_, idx) => idx)
      wait = observed(new Promise<void>((resolve, reject) => {
        installWait = {
          epoch: installEpoch,
          pending: new Set(activePortIndices),
          resolve,
          reject,
        }
      }))
      for (let index = 0; index < workerCount; index += 1) {
        if (abortedMidInstall || signal?.aborted) {
          throw createAbortError('compute pool: install aborted')
        }
        if (epoch !== installEpoch) {
          throw createContextEvictedError('compute pool: context evicted while installing')
        }
        const copy = cloneSetup(workerSetup)
        ports[index].post({
          kind: 'install',
          kernelId: kernel.kernelId,
          protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
          epoch: installEpoch,
          setup: copy,
        }, transferOfSetup(copy))
        if (epoch !== installEpoch) {
          throw createContextEvictedError('compute pool: context evicted while installing')
        }
        portEpochs[index] = installEpoch
      }
    } catch (error) {
      if (
        disposed
        || abortedMidInstall
        || isContextEvictedError(error)
        || (error instanceof Error && error.name === 'AbortError')
      ) {
        signal?.removeEventListener('abort', onAbort)
        throw error
      }
      signal?.removeEventListener('abort', onAbort)
      const failure = asComputeSetupFailure(error)
      rejectInstall(failure)
      throw failure
    }

    try {
      await wait
    } finally {
      signal?.removeEventListener('abort', onAbort)
    }
    if (
      disposed
      || epoch !== installEpoch
      || portEpochs.slice(0, workerCount).some((portEpoch) => portEpoch !== installEpoch)
    ) {
      if (abortedMidInstall) {
        throw createAbortError('compute pool: install aborted')
      }
      if (epoch !== installEpoch) {
        throw createContextEvictedError('compute pool: context evicted while installing')
      }
      throw new Error('compute pool: context released while installing')
    }
    installed = true
    installedWorkers = workerCount
    installedContextKey = contextKey ?? null
    installedSetup = rawSetup
    installedSharedSetup = workerSetup
    setupBytes = measureSetupBytes(workerSetup)
    const workerPlan = planForSetup(workerSetup, workerCount)
    sharedSetupBytes = workerPlan.sharedSetupBytes
    inflightBytes = estimateTotalPoolBytes({
      workerCount,
      sharedSetupBytes: workerPlan.sharedSetupBytes,
      perWorkerBytes: workerPlan.perWorkerBytes,
    })
    installs += 1
    mode = 'parallel'
  }

  const dispatchBatch = async (
    setup: TSetup,
    jobs: readonly ComputeJob<TJob>[],
    workerCount: number,
    signal?: AbortSignal,
  ): Promise<readonly ComputeJobResult<TResult>[]> => {
    if (signal?.aborted) {
      throw createAbortError('compute pool: batch aborted')
    }
    batchCounter += 1
    const batchId = batchCounter
    const dispatchEpoch = epoch
    const workStealingRequested = options.useWorkStealing === true
      || (options.useWorkStealing !== false && kernel.workStealing?.enabled === true)
    const useWorkStealing = isSharedMemoryAvailable()
      && source?.supportsSharedMemory === true
      && workStealingRequested
      && jobs.length >= 2
      && workerCount > 1
      && estimateSetupByteBreakdown(jobs).totalBytes <= MAX_WORK_STEAL_JOBS_BYTES
    const workQueue = useWorkStealing ? AtomicsWorkQueue.create(jobs.length) : null
    const activeWorkQueue = workQueue && workQueue.isShared ? workQueue : null
    const assignments: ComputeJob<TJob>[][] = Array.from({ length: workerCount }, () => [])
    const jobsByIndex = new Map<number, ComputeJob<TJob>>()
    for (let position = 0; position < jobs.length; position += 1) {
      const job = jobs[position]
      if (!Number.isInteger(job.jobIndex) || job.jobIndex < 0) {
        throw new Error(`compute pool: invalid jobIndex ${job.jobIndex}`)
      }
      if (jobsByIndex.has(job.jobIndex)) {
        throw new Error(`compute pool: duplicate input jobIndex ${job.jobIndex}`)
      }
      jobsByIndex.set(job.jobIndex, job)
      if (activeWorkQueue === null) {
        assignments[position % workerCount].push(job)
      }
    }

    const promise = observed(new Promise<readonly ComputeJobResult<TResult>[]>((resolve, reject) => {
      active = {
        id: batchId,
        setup,
        jobs,
        jobsByIndex,
        collected: new Map(),
        missing: activeWorkQueue !== null
          ? []
          : assignments.map((chunk) => new Set(chunk.map((j) => j.jobIndex))),
        workQueue: activeWorkQueue,
        pendingWorkers: activeWorkQueue !== null
          ? workerCount
          : assignments.filter((chunk) => chunk.length > 0).length,
        settled: false,
        resolve,
        reject,
      }
    }))

    const onAbort = (): void => {
      const batch = active
      if (batch === null || batch.id !== batchId || batch.settled) return
      recordAbortedBatch(batchId)
      batch.settled = true
      batch.workQueue?.abort()
      active = null
      batch.reject(createAbortError('compute pool: batch aborted'))
    }
    signal?.addEventListener('abort', onAbort, { once: true })

    try {
      if (activeWorkQueue !== null) {
        const chunkSize = Math.max(1, Math.floor(kernel.workStealing?.chunkSize ?? 1))
        const descriptor = {
          buffer: activeWorkQueue.buffer,
          totalJobs: jobs.length,
          chunkSize,
        }
        for (let index = 0; index < workerCount; index += 1) {
          if (signal?.aborted || active === null || active.id !== batchId || active.settled) break
          const clonedJobs = cloneJobs(jobs)
          ports[index].post({
            kind: 'batch',
            epoch: dispatchEpoch,
            batchId,
            jobs: clonedJobs,
            workQueue: descriptor,
          }, transferOfJobs(clonedJobs))
        }
      } else {
        for (let index = 0; index < workerCount; index += 1) {
          if (signal?.aborted || active === null || active.id !== batchId || active.settled) break
          const chunk = assignments[index]
          if (chunk.length === 0) continue
          const clonedChunk = cloneJobs(chunk)
          ports[index].post({
            kind: 'batch',
            epoch: dispatchEpoch,
            batchId,
            jobs: clonedChunk,
          }, transferOfJobs(clonedChunk))
        }
      }
    } catch (error) {
      signal?.removeEventListener('abort', onAbort)
      if (error instanceof Error && error.name === 'AbortError') {
        throw error
      }
      const failure = asComputeSetupFailure(error)
      rejectBatch(failure)
      throw failure
    }
    if (!signal?.aborted) {
      batches += 1
    }
    try {
      return await promise
    } finally {
      signal?.removeEventListener('abort', onAbort)
    }
  }

  const matchesInstalledContext = (setup: TSetup, contextKey: string | undefined): boolean => {
    if (!installed) return false
    if (contextKey !== undefined && installedContextKey !== null) {
      return contextKey === installedContextKey
    }
    return contextKey === undefined && installedContextKey === null && installedSetup === setup
  }

  const allWorkersInstalled = (workerCount: number): boolean => {
    if (installedWorkers < workerCount || ports.length < workerCount) return false
    for (let index = 0; index < workerCount; index += 1) {
      if (portEpochs[index] !== epoch) return false
    }
    return true
  }

  return {
    installContext(setup, contextKey, jobCountHint = maxWorkers) {
      if (disposed) return Promise.reject(new Error('compute pool: disposed before installContext'))
      return enqueue(async () => {
        if (disposed) throw new Error('compute pool: disposed before installContext')
        if (serialMode || !source) {
          invalidateWorkerContext()
          installedSetup = setup
          installedSharedSetup = null
          installedContextKey = contextKey ?? null
          setupBytes = measureSetupBytes(setup)
          const serialPlan = planForSetup(setup, 1)
          sharedSetupBytes = serialPlan.sharedSetupBytes
          inflightBytes = serialPlan.inflightBytes
          mode = 'serial'
          return
        }
        const cachedMatch = matchesInstalledContext(setup, contextKey)
        const workerSetup = cachedMatch && installedSharedSetup !== null
          ? installedSharedSetup
          : (jobCountHint > 1 ? prepareWorkerSetup(setup) : setup)
        const workerPlan = planForSetup(workerSetup, jobCountHint)
        if (workerPlan.workers <= 1) {
          invalidateWorkerContext()
          installedSetup = setup
          installedSharedSetup = null
          installedContextKey = contextKey ?? null
          setupBytes = measureSetupBytes(setup)
          const serialPlan = workerSetup === setup ? workerPlan : planForSetup(setup, 1)
          sharedSetupBytes = serialPlan.sharedSetupBytes
          inflightBytes = serialPlan.inflightBytes
          mode = 'serial'
          return
        }
        if (cachedMatch && allWorkersInstalled(workerPlan.workers)) {
          return
        }
        installedSetup = setup
        installedSharedSetup = workerSetup
        for (let attempt = 0; attempt <= MAX_EVICTION_RETRIES; attempt += 1) {
          try {
            await installOnWorkers(setup, workerSetup, contextKey, workerPlan.workers)
            break
          } catch (error) {
            if (isContextEvictedError(error) && !disposed && attempt < MAX_EVICTION_RETRIES) {
              continue
            }
            if (disposed || !isComputeSetupFailure(error)) throw error
            degrade()
            installedSetup = setup
            installedSharedSetup = null
            installedContextKey = contextKey ?? null
            break
          }
        }
      })
    },

    runBatch(jobs, context) {
      if (disposed) return Promise.reject(new Error('compute pool: disposed before batch ran'))
      const signal = context?.signal
      if (signal?.aborted) {
        return Promise.reject(createAbortError('compute pool: batch aborted before queueing'))
      }
      return enqueue(async () => {
        if (disposed) throw new Error('compute pool: disposed before batch ran')
        if (signal?.aborted) {
          throw createAbortError('compute pool: batch aborted while queued')
        }
        const setup = context?.setup !== undefined ? context.setup : installedSetup
        const contextKey = context ? context.contextKey : installedContextKey ?? undefined
        if (setup === null) {
          throw new Error('compute pool: runBatch called without an installed context or setup')
        }
        if (jobs.length === 0) return []

        // Validate input job indices upfront so malformed caller inputs fail identically in serial/parallel.
        const seenInputIndices = new Set<number>()
        for (const job of jobs) {
          if (!Number.isInteger(job.jobIndex) || job.jobIndex < 0) {
            throw new Error(`compute pool: invalid jobIndex ${job.jobIndex}`)
          }
          if (seenInputIndices.has(job.jobIndex)) {
            throw new Error(`compute pool: duplicate input jobIndex ${job.jobIndex}`)
          }
          seenInputIndices.add(job.jobIndex)
        }

        if (serialMode || !source) {
          mode = 'serial'
          setupBytes = measureSetupBytes(setup)
          const serialPlan = planForSetup(setup, 1)
          sharedSetupBytes = serialPlan.sharedSetupBytes
          inflightBytes = serialPlan.inflightBytes
          return runSerial(setup, contextKey, jobs)
        }

        for (let attempt = 0; attempt <= MAX_EVICTION_RETRIES; attempt += 1) {
          if (signal?.aborted) {
            throw createAbortError('compute pool: batch aborted')
          }
          try {
            const cachedMatch = matchesInstalledContext(setup, contextKey)
            const workerSetup = cachedMatch && installedSharedSetup !== null
              ? installedSharedSetup
              : (jobs.length >= 2 ? prepareWorkerSetup(setup) : setup)
            const workerPlan = planForSetup(workerSetup, jobs.length)
            if (workerPlan.workers <= 1) {
              mode = 'serial'
              setupBytes = measureSetupBytes(setup)
              const serialPlan = workerSetup === setup ? workerPlan : planForSetup(setup, 1)
              sharedSetupBytes = serialPlan.sharedSetupBytes
              inflightBytes = serialPlan.inflightBytes
              return runSerial(setup, contextKey, jobs)
            }
            const needsInstall = !cachedMatch || !allWorkersInstalled(workerPlan.workers)
            if (needsInstall) {
              await installOnWorkers(setup, workerSetup, contextKey, workerPlan.workers, signal)
            }
            const workers = Math.min(ports.length, workerPlan.workers, jobs.length)
            if (workers <= 1) {
              mode = 'serial'
              setupBytes = measureSetupBytes(setup)
              const serialPlan = planForSetup(setup, 1)
              sharedSetupBytes = serialPlan.sharedSetupBytes
              inflightBytes = serialPlan.inflightBytes
              return runSerial(setup, contextKey, jobs)
            }
            mode = 'parallel'
            return await dispatchBatch(setup, jobs, workers, signal)
          } catch (error) {
            if (isContextEvictedError(error) && !disposed && !signal?.aborted && attempt < MAX_EVICTION_RETRIES) {
              continue
            }
            if (disposed || !isComputeSetupFailure(error)) throw error
            const priorSetup = installedSetup
            const priorContextKey = installedContextKey
            degrade()
            if (priorSetup !== null) {
              installedSetup = priorSetup
              installedSharedSetup = null
              installedContextKey = priorContextKey
            }
            setupBytes = measureSetupBytes(setup)
            const serialPlan = planForSetup(setup, 1)
            sharedSetupBytes = serialPlan.sharedSetupBytes
            inflightBytes = serialPlan.inflightBytes
            return runSerial(setup, contextKey, jobs)
          }
        }
        throw createContextEvictedError('compute pool: context evicted repeatedly')
      })
    },

    releaseContext() {
      if (disposed) return
      const previousEpoch = epoch
      epoch += 1
      resetInstalledMetadata()
      installedSetup = null
      abortedBatchIds.clear()
      portEpochs.fill(-1)
      serialKernel?.dispose?.()
      serialKernel = null
      serialContextKey = null
      serialSetup = null
      rejectBatch(new Error('compute pool: context released while a batch was in flight'))
      rejectInstall(new Error('compute pool: context released while installing'))
      for (const port of ports) {
        try {
          port.post({ kind: 'releaseContext', epoch: previousEpoch }, [])
        } catch {
          // Best-effort release notification to warm workers.
        }
      }
    },

    stats,

    async dispose() {
      if (disposed) return
      disposed = true
      epoch += 1
      resetInstalledMetadata()
      installedSetup = null
      abortedBatchIds.clear()
      portEpochs.length = 0
      serialKernel?.dispose?.()
      serialKernel = null
      serialContextKey = null
      serialSetup = null
      rejectBatch(new Error('compute pool: disposed while a batch was in flight'))
      rejectInstall(new Error('compute pool: disposed while installing'))
      for (const port of ports) {
        try {
          port.post({ kind: 'dispose' }, [])
        } catch {
          // Best-effort dispose notification.
        }
        try {
          await port.terminate()
        } catch {
          // Best-effort worker termination.
        }
      }
      ports.length = 0
    },
  }
}

export interface ComputeMultiplexerStats {
  readonly physicalWorkers: number
  readonly residentBytes: number
  readonly residentContexts: number
  readonly evictions: number
}

export interface ComputeMultiplexerOptions {
  readonly maxWorkers: number
  readonly maxBufferBytes: number
  readonly availableParallelism: () => number | undefined
  readonly supportsSharedMemory: boolean
  readonly createPhysicalPort: (index: number) => ComputeWorkerPort<unknown, unknown, unknown>
}

export interface ComputeMultiplexer {
  createLogicalSource<TSetup, TJob, TResult>(
    kernel: ComputeKernel<TSetup, TJob, TResult>,
  ): ComputeWorkerSource<TSetup, TJob, TResult>
  createAdHocPort(): ComputeWorkerPort<unknown, unknown, unknown>
  stats(): ComputeMultiplexerStats
  dispose(): Promise<void>
}

interface MuxLogicalPort {
  readonly workerIndex: number
  readonly poolEntry: MuxPoolEntry
  closed: boolean
  deliverReply(reply: ComputeWorkerReply<unknown>): void
  triggerFailure(error: Error): void
}

interface MuxPoolEntry {
  readonly kernel: ComputeKernel<unknown, unknown, unknown>
  readonly logicalPorts: Map<number, MuxLogicalPort>
  readonly localToGlobal: Map<number, number>
  activeLocalEpoch: number | null
}

interface MuxGlobalContext {
  readonly globalEpoch: number
  readonly localEpoch: number
  readonly poolEntry: MuxPoolEntry
  readonly sharedBytes: number
  readonly perWorkerBytes: number
  totalAccountedBytes: number
  readonly workers: Set<number>
  readonly installingWorkers: Set<number>
  readonly inFlightWorkers: Set<number>
}

interface MuxPhysicalSlot {
  readonly index: number
  readonly port: ComputeWorkerPort<unknown, unknown, unknown>
  readonly attachments: Set<MuxLogicalPort>
  closed: boolean
  ready: boolean
}

/**
 * Multiplex multiple logical `ComputePool` instances onto ONE shared bounded
 * pool of physical worker ports under ONE global LRU memory budget.
 */
export function createComputeMultiplexer(options: ComputeMultiplexerOptions): ComputeMultiplexer {
  const maxWorkers = Math.max(1, Math.min(MAX_COMPUTE_POOL_WORKERS, Math.floor(options.maxWorkers)))
  const maxBudgetBytes = Math.max(0, options.maxBufferBytes)

  let disposed = false
  let nextGlobalEpoch = 1
  let residentBytes = 0
  let evictions = 0

  const physicalSlots = new Map<number, MuxPhysicalSlot>()
  const globalContexts = new Map<number, MuxGlobalContext>()
  const residentContexts = new Map<number, MuxGlobalContext>()

  const touchContext = (ctx: MuxGlobalContext): void => {
    residentContexts.delete(ctx.globalEpoch)
    residentContexts.set(ctx.globalEpoch, ctx)
  }

  const releaseGlobalContext = (ctx: MuxGlobalContext, notifyEvicted: boolean): void => {
    residentContexts.delete(ctx.globalEpoch)
    residentBytes = Math.max(0, residentBytes - ctx.totalAccountedBytes)
    globalContexts.delete(ctx.globalEpoch)
    ctx.poolEntry.localToGlobal.delete(ctx.localEpoch)
    if (ctx.poolEntry.activeLocalEpoch === ctx.localEpoch) {
      ctx.poolEntry.activeLocalEpoch = null
    }
    for (const workerIndex of ctx.workers) {
      const slot = physicalSlots.get(workerIndex)
      if (slot && !slot.closed) {
        try {
          slot.port.post({ kind: 'releaseContext', epoch: ctx.globalEpoch }, [])
        } catch {
          // Best-effort cleanup.
        }
      }
      if (notifyEvicted) {
        ctx.poolEntry.logicalPorts.get(workerIndex)?.deliverReply({
          kind: 'evicted',
          epoch: ctx.localEpoch,
        })
      }
    }
    ctx.workers.clear()
    ctx.installingWorkers.clear()
    ctx.inFlightWorkers.clear()
  }

  const evictToFit = (neededBytes: number, protectedGlobalEpoch: number): void => {
    if (neededBytes <= 0 || residentBytes + neededBytes <= maxBudgetBytes) return
    for (const candidate of [...residentContexts.values()]) {
      if (residentBytes + neededBytes <= maxBudgetBytes) break
      if (candidate.globalEpoch === protectedGlobalEpoch) continue
      if (candidate.inFlightWorkers.size > 0 || candidate.installingWorkers.size > 0) continue
      evictions += 1
      releaseGlobalContext(candidate, true)
    }
  }

  const estimateSetupParts = (
    kernel: ComputeKernel<unknown, unknown, unknown>,
    setup: unknown,
  ): { readonly sharedBytes: number; readonly perWorkerBytes: number } => {
    const breakdown = estimateSetupByteBreakdown(setup)
    const sharedBytes = kernel.estimateSharedSetupBytes
      ? Math.max(0, kernel.estimateSharedSetupBytes(setup))
      : breakdown.sharedBytes
    const perWorkerBytes = kernel.estimatePerWorkerBytes
      ? Math.max(0, kernel.estimatePerWorkerBytes(setup) - sharedBytes)
      : kernel.estimateSetupBytes
        ? Math.max(0, kernel.estimateSetupBytes(setup) - sharedBytes)
        : breakdown.privateBytes
    return { sharedBytes, perWorkerBytes }
  }

  const ensurePhysicalSlot = (index: number): MuxPhysicalSlot => {
    const existing = physicalSlots.get(index)
    if (existing && !existing.closed) return existing
    if (disposed) throw new Error('compute multiplexer is disposed')
    if (index < 0 || index >= maxWorkers) {
      throw new Error(`compute multiplexer worker index ${index} exceeds cap ${maxWorkers}`)
    }

    const port = options.createPhysicalPort(index)
    const slot: MuxPhysicalSlot = {
      index,
      port,
      attachments: new Set(),
      closed: false,
      ready: false,
    }
    physicalSlots.set(index, slot)

    const failSlot = (error: Error): void => {
      if (slot.closed) return
      slot.closed = true
      physicalSlots.delete(index)
      try {
        void port.terminate()
      } catch {
        // Best-effort termination.
      }
      for (const ctx of [...globalContexts.values()]) {
        ctx.installingWorkers.delete(index)
        ctx.inFlightWorkers.delete(index)
        ctx.workers.delete(index)
      }
      for (const binding of [...slot.attachments]) {
        slot.attachments.delete(binding)
        binding.triggerFailure(error)
      }
    }

    port.onFailure(failSlot)
    port.onReply((reply) => {
      if (slot.closed) return
      if (reply.kind === 'ready') {
        slot.ready = true
        for (const binding of [...slot.attachments]) {
          binding.deliverReply(reply)
        }
        return
      }
      if (reply.kind === 'error' && reply.epoch < 0) {
        failSlot(new Error(`compute worker ${index}: ${reply.message}`))
        return
      }
      const replyEpoch = reply.epoch
      if (replyEpoch === undefined) {
        for (const binding of [...slot.attachments]) {
          binding.deliverReply(reply)
        }
        return
      }
      const ctx = globalContexts.get(replyEpoch)
      if (ctx === undefined) return
      if (reply.kind === 'installed' || (reply.kind === 'error' && reply.phase === 'setup')) {
        ctx.installingWorkers.delete(index)
      }
      if (reply.kind === 'result' || (reply.kind === 'error' && reply.phase === 'compute')) {
        ctx.inFlightWorkers.delete(index)
      }
      const binding = ctx.poolEntry.logicalPorts.get(index)
      if (binding === undefined || binding.closed) return
      binding.deliverReply({ ...reply, epoch: ctx.localEpoch } as ComputeWorkerReply<unknown>)
    })

    return slot
  }

  const createLogicalPort = <TSetup, TJob, TResult>(
    poolEntry: MuxPoolEntry,
    index: number,
  ): ComputeWorkerPort<TSetup, TJob, TResult> => {
    const slot = ensurePhysicalSlot(index)
    let replyHandler: ((reply: ComputeWorkerReply<TResult>) => void) | null = null
    let failureHandler: ((error: Error) => void) | null = null
    const bufferedReplies: ComputeWorkerReply<TResult>[] = []
    let bufferedFailure: Error | null = null

    const binding: MuxLogicalPort = {
      workerIndex: index,
      poolEntry,
      closed: false,
      deliverReply(reply) {
        if (binding.closed) return
        if (replyHandler !== null) replyHandler(reply as ComputeWorkerReply<TResult>)
        else bufferedReplies.push(reply as ComputeWorkerReply<TResult>)
      },
      triggerFailure(error) {
        if (binding.closed) return
        binding.closed = true
        slot.attachments.delete(binding)
        if (failureHandler !== null) failureHandler(error)
        else bufferedFailure = error
      },
    }

    slot.attachments.add(binding)
    poolEntry.logicalPorts.set(index, binding)
    if (slot.ready) {
      binding.deliverReply({ kind: 'ready', protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION })
    }

    const releaseEpochFromSlot = (localEpoch: number, gEpoch: number): void => {
      const ctx = globalContexts.get(gEpoch)
      if (ctx === undefined) {
        poolEntry.localToGlobal.delete(localEpoch)
        return
      }
      ctx.workers.delete(index)
      ctx.installingWorkers.delete(index)
      ctx.inFlightWorkers.delete(index)
      if (!slot.closed) {
        try {
          slot.port.post({ kind: 'releaseContext', epoch: ctx.globalEpoch }, [])
        } catch {
          // Best-effort release.
        }
      }
      if (ctx.workers.size === 0) {
        residentContexts.delete(ctx.globalEpoch)
        residentBytes = Math.max(0, residentBytes - ctx.totalAccountedBytes)
        globalContexts.delete(ctx.globalEpoch)
        poolEntry.localToGlobal.delete(localEpoch)
        if (poolEntry.activeLocalEpoch === localEpoch) {
          poolEntry.activeLocalEpoch = null
        }
      }
    }

    return {
      post(message, transfer) {
        if (binding.closed || slot.closed) {
          throw new Error(`compute worker ${index} is closed`)
        }
        switch (message.kind) {
          case 'install': {
            const localEpoch = message.epoch
            let globalEpoch = poolEntry.localToGlobal.get(localEpoch)
            let ctx = globalEpoch !== undefined ? globalContexts.get(globalEpoch) : undefined
            if (ctx === undefined) {
              if (poolEntry.activeLocalEpoch !== null && poolEntry.activeLocalEpoch !== localEpoch) {
                const prevGlobal = poolEntry.localToGlobal.get(poolEntry.activeLocalEpoch)
                const prevCtx = prevGlobal !== undefined ? globalContexts.get(prevGlobal) : undefined
                if (prevCtx !== undefined) releaseGlobalContext(prevCtx, false)
              }
              const { sharedBytes, perWorkerBytes } = estimateSetupParts(poolEntry.kernel, message.setup)
              globalEpoch = nextGlobalEpoch++
              evictToFit(sharedBytes + perWorkerBytes, globalEpoch)
              ctx = {
                globalEpoch,
                localEpoch,
                poolEntry,
                sharedBytes,
                perWorkerBytes,
                totalAccountedBytes: sharedBytes,
                workers: new Set(),
                installingWorkers: new Set(),
                inFlightWorkers: new Set(),
              }
              residentBytes += sharedBytes
              poolEntry.localToGlobal.set(localEpoch, globalEpoch)
              poolEntry.activeLocalEpoch = localEpoch
              globalContexts.set(globalEpoch, ctx)
            } else {
              evictToFit(ctx.workers.has(index) ? 0 : ctx.perWorkerBytes, ctx.globalEpoch)
            }
            if (!ctx.workers.has(index)) {
              ctx.workers.add(index)
              ctx.totalAccountedBytes += ctx.perWorkerBytes
              residentBytes += ctx.perWorkerBytes
            }
            ctx.installingWorkers.add(index)
            touchContext(ctx)
            slot.port.post({ ...message, epoch: ctx.globalEpoch }, transfer)
            return
          }
          case 'batch': {
            const globalEpoch = poolEntry.localToGlobal.get(message.epoch)
            const ctx = globalEpoch !== undefined ? globalContexts.get(globalEpoch) : undefined
            if (ctx === undefined) {
              binding.deliverReply({ kind: 'evicted', epoch: message.epoch })
              return
            }
            ctx.inFlightWorkers.add(index)
            touchContext(ctx)
            slot.port.post({ ...message, epoch: ctx.globalEpoch }, transfer)
            return
          }
          case 'releaseContext': {
            const gEpoch = poolEntry.localToGlobal.get(message.epoch)
            if (gEpoch !== undefined) releaseEpochFromSlot(message.epoch, gEpoch)
            return
          }
          case 'dispose': {
            for (const [localEpoch, gEpoch] of [...poolEntry.localToGlobal.entries()]) {
              releaseEpochFromSlot(localEpoch, gEpoch)
            }
            poolEntry.activeLocalEpoch = null
            return
          }
          case 'ping':
            slot.port.post(message, transfer)
            return
        }
      },
      onReply(handler) {
        replyHandler = handler
        while (bufferedReplies.length > 0) handler(bufferedReplies.shift()!)
      },
      onFailure(handler) {
        failureHandler = handler
        if (bufferedFailure !== null) {
          const err = bufferedFailure
          bufferedFailure = null
          handler(err)
        }
      },
      terminate() {
        if (binding.closed) return
        binding.closed = true
        slot.attachments.delete(binding)
        poolEntry.logicalPorts.delete(index)
      },
    }
  }

  return {
    createLogicalSource<TSetup, TJob, TResult>(
      kernel: ComputeKernel<TSetup, TJob, TResult>,
    ): ComputeWorkerSource<TSetup, TJob, TResult> {
      const entry: MuxPoolEntry = {
        kernel: kernel as ComputeKernel<unknown, unknown, unknown>,
        logicalPorts: new Map(),
        localToGlobal: new Map(),
        activeLocalEpoch: null,
      }
      return {
        get availableParallelism() {
          return options.availableParallelism()
        },
        supportsSharedMemory: options.supportsSharedMemory,
        create: (index) => createLogicalPort(entry, index),
      }
    },

    createAdHocPort(): ComputeWorkerPort<unknown, unknown, unknown> {
      const entry: MuxPoolEntry = {
        kernel: { kernelId: 'compute-pool:echo', create: () => ({ run: () => [] }) },
        logicalPorts: new Map(),
        localToGlobal: new Map(),
        activeLocalEpoch: null,
      }
      return createLogicalPort(entry, 0)
    },

    stats(): ComputeMultiplexerStats {
      return {
        physicalWorkers: physicalSlots.size,
        residentBytes,
        residentContexts: residentContexts.size,
        evictions,
      }
    },

    async dispose() {
      if (disposed) return
      disposed = true
      for (const slot of [...physicalSlots.values()]) {
        slot.closed = true
        try {
          slot.port.post({ kind: 'dispose' }, [])
        } catch {
          // Best-effort dispose notification.
        }
        try {
          await slot.port.terminate()
        } catch {
          // Best-effort worker termination.
        }
      }
      physicalSlots.clear()
      globalContexts.clear()
      residentContexts.clear()
      residentBytes = 0
    },
  }
}
