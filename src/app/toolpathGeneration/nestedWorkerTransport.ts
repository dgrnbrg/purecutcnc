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
 * Warm multiplexed nested sub-worker host for `toolpath.worker.ts`.
 *
 * Owns ONE shared physical pool of `<= 6` (`MAX_NESTED_COMPUTE_WORKERS`)
 * `computeSub.worker.ts` workers under ONE global `512 MiB` LRU memory
 * governor (`createComputeMultiplexer`), delegating Web-Lock lease and
 * `WorkerLike -> ComputeWorkerPort` plumbing to `createWebLockPoolHost()`.
 */

import {
  COMPUTE_POOL_BUDGET_BYTES,
  COMPUTE_POOL_PROTOCOL_VERSION,
} from '../../engine/computePool/protocol'
import type {
  ComputeKernel,
  ComputePoolOptions,
  ComputeWorkerPort,
  ComputeWorkerSource,
} from '../../engine/computePool/protocol'
import { createComputeMultiplexer, createComputePool } from '../../engine/computePool/pool'
import type { ComputeBatchContext, ComputePool } from '../../engine/computePool/pool'
import { isSharedMemoryAvailable } from '../../engine/computePool/sharedMemory'
import type { ComputeSubWorkerLockManager } from '../../engine/computePool/subWorkerRunner'
import {
  createWebLockPoolHost,
  type PoolHostWorkerLike,
} from '../../engine/computePool/webLockPoolHost'

export const MAX_NESTED_COMPUTE_WORKERS = 6

export type NestedWorkerLike = PoolHostWorkerLike
export type NestedWorkerLockManager = ComputeSubWorkerLockManager

export interface NestedWorkerTransportOptions {
  readonly availableParallelism?: number
  readonly workerFactory?: () => NestedWorkerLike
  readonly locks?: NestedWorkerLockManager | null
  readonly parentLockName?: string
  readonly leasePingIntervalMs?: number
  readonly startupTimeoutMs?: number
  readonly maxBufferBytes?: number
}

export interface NestedWorkerTransportStats {
  readonly physicalWorkers: number
  readonly residentBytes: number
  readonly residentContexts: number
  readonly evictions: number
  readonly parentLockActive: boolean
}

export interface NestedWorkerTransport {
  readonly supported: boolean
  readonly parentLockName: string
  readonly source: ComputeWorkerSource<unknown, unknown, unknown> | null
  setAvailableParallelism(value: number | undefined): void
  setActiveSignal(signal: AbortSignal | null): void
  getOrCreatePool<TSetup, TJob, TResult>(
    kernel: ComputeKernel<TSetup, TJob, TResult>,
    options?: ComputePoolOptions,
  ): ComputePool<TSetup, TJob, TResult>
  evictContext(): void
  stats(): NestedWorkerTransportStats
  probe(timeoutMs?: number): Promise<{ readonly ok: boolean; readonly detail: string }>
  dispose(): Promise<void>
}

function defaultWorkerFactory(): NestedWorkerLike {
  return new Worker(
    new URL('./computeSub.worker.ts', import.meta.url),
    { type: 'module' },
  ) as unknown as NestedWorkerLike
}

function combineSignals(
  a: AbortSignal | null,
  b: AbortSignal | undefined,
): { readonly signal?: AbortSignal; readonly cleanup: () => void } {
  if (a === null) return { signal: b, cleanup: () => {} }
  if (b === undefined) return { signal: a, cleanup: () => {} }
  const controller = new AbortController()
  const onAbort = (): void => { controller.abort() }
  if (a.aborted || b.aborted) {
    controller.abort()
    return { signal: controller.signal, cleanup: () => {} }
  }
  a.addEventListener('abort', onAbort, { once: true })
  b.addEventListener('abort', onAbort, { once: true })
  return {
    signal: controller.signal,
    cleanup: () => {
      a.removeEventListener('abort', onAbort)
      b.removeEventListener('abort', onAbort)
    },
  }
}

export function createNestedWorkerTransport(
  options: NestedWorkerTransportOptions = {},
): NestedWorkerTransport {
  const hasCustomFactory = options.workerFactory !== undefined
  const supported = hasCustomFactory || typeof Worker === 'function'
  const workerFactory = options.workerFactory ?? (typeof Worker === 'function' ? defaultWorkerFactory : null)
  const maxBudgetBytes = Math.max(0, options.maxBufferBytes ?? COMPUTE_POOL_BUDGET_BYTES)

  let parallelism = options.availableParallelism
  let activeSignal: AbortSignal | null = null
  let disposed = false

  const poolsByKernel = new Map<string, ComputePool<unknown, unknown, unknown>>()

  const host = createWebLockPoolHost({
    locks: options.locks,
    parentLockName: options.parentLockName,
    lockNamePrefix: 'purecut-parent',
    leasePingIntervalMs: options.leasePingIntervalMs,
    startupTimeoutMs: options.startupTimeoutMs ?? 30_000,
    workerLabel: 'nested compute worker',
    releaseLockWhenIdle: false,
  })

  const createPhysicalPort = (index: number): ComputeWorkerPort<unknown, unknown, unknown> => {
    if (disposed) throw new Error('nested compute worker transport is disposed')
    if (workerFactory === null) {
      throw new Error('nested compute worker transport: Worker is unavailable in this environment')
    }
    return host.wrapWorker(workerFactory(), index)
  }

  const mux = createComputeMultiplexer({
    maxWorkers: MAX_NESTED_COMPUTE_WORKERS,
    maxBufferBytes: maxBudgetBytes,
    availableParallelism: () => parallelism,
    supportsSharedMemory: isSharedMemoryAvailable(),
    createPhysicalPort,
  })

  const sharedSource: ComputeWorkerSource<unknown, unknown, unknown> | null = supported
    ? mux.createLogicalSource({ kernelId: 'compute-pool:shared', create: () => ({ run: () => [] }) })
    : null

  return {
    supported,
    get parentLockName() {
      return host.parentLockName
    },
    source: sharedSource,

    setAvailableParallelism(value) {
      parallelism = value
    },

    setActiveSignal(signal) {
      activeSignal = signal
    },

    getOrCreatePool<TSetup, TJob, TResult>(
      kernel: ComputeKernel<TSetup, TJob, TResult>,
      poolOptions?: ComputePoolOptions,
    ): ComputePool<TSetup, TJob, TResult> {
      const existing = poolsByKernel.get(kernel.kernelId)
      if (existing !== undefined) {
        return existing as ComputePool<TSetup, TJob, TResult>
      }
      const cappedMax = Math.max(
        1,
        Math.min(MAX_NESTED_COMPUTE_WORKERS, Math.floor(poolOptions?.maxWorkers ?? MAX_NESTED_COMPUTE_WORKERS)),
      )
      const logicalSource = supported ? mux.createLogicalSource(kernel) : null
      const basePool = createComputePool(kernel, logicalSource, {
        ...poolOptions,
        maxWorkers: cappedMax,
        maxBufferBytes: poolOptions?.maxBufferBytes ?? maxBudgetBytes,
      })
      const wrappedPool: ComputePool<TSetup, TJob, TResult> = {
        installContext: (setup, contextKey, jobCountHint) => basePool.installContext(setup, contextKey, jobCountHint),
        runBatch(jobs, context) {
          const merged = combineSignals(activeSignal, context?.signal)
          if (merged.signal === undefined) {
            return basePool.runBatch(jobs, context)
          }
          const nextContext = context !== undefined
            ? { ...context, signal: merged.signal }
            : ({ signal: merged.signal } as unknown as ComputeBatchContext<TSetup>)
          return basePool.runBatch(jobs, nextContext).finally(merged.cleanup)
        },
        releaseContext: () => basePool.releaseContext(),
        stats: () => basePool.stats(),
        dispose: () => basePool.dispose(),
      }
      poolsByKernel.set(kernel.kernelId, wrappedPool as ComputePool<unknown, unknown, unknown>)
      return wrappedPool
    },

    evictContext() {
      for (const pool of poolsByKernel.values()) {
        pool.releaseContext()
      }
    },

    stats(): NestedWorkerTransportStats {
      return {
        ...mux.stats(),
        parentLockActive: host.parentLockActive,
      }
    },

    async probe(timeoutMs = 15_000) {
      if (disposed) return { ok: false, detail: 'transport disposed' }
      if (!supported) return { ok: false, detail: 'Worker is unavailable' }
      let port: ComputeWorkerPort<unknown, unknown, unknown>
      try {
        port = mux.createAdHocPort()
      } catch (error) {
        return { ok: false, detail: `create failed: ${error instanceof Error ? error.message : String(error)}` }
      }
      return await new Promise<{ readonly ok: boolean; readonly detail: string }>((resolve) => {
        let settled = false
        let installSent = false
        const finish = (ok: boolean, detail: string): void => {
          if (settled) return
          settled = true
          clearTimeout(timer)
          try {
            port.post({ kind: 'releaseContext', epoch: 1 }, [])
          } catch {
            // Best effort.
          }
          void port.terminate()
          resolve({ ok, detail })
        }
        const timer = setTimeout(() => finish(false, `nested sub-worker probe timed out after ${timeoutMs}ms`), timeoutMs)
        ;(timer as unknown as { unref?: () => void }).unref?.()

        port.onFailure((error) => finish(false, error.message))
        port.onReply((reply) => {
          if (reply.kind === 'ready' && !installSent) {
            installSent = true
            try {
              port.post({
                kind: 'install',
                kernelId: 'compute-pool:echo',
                protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
                epoch: 1,
                setup: null,
              }, [])
            } catch (error) {
              finish(false, `install post failed: ${error instanceof Error ? error.message : String(error)}`)
            }
            return
          }
          if (reply.kind === 'installed') {
            try {
              port.post({
                kind: 'batch',
                epoch: 1,
                batchId: 1,
                jobs: [{ jobIndex: 0, payload: 42 }],
              }, [])
            } catch (error) {
              finish(false, `batch post failed: ${error instanceof Error ? error.message : String(error)}`)
            }
            return
          }
          if (reply.kind === 'result') {
            const first = reply.results[0]
            if (first && first.jobIndex === 0 && first.payload === 42) {
              finish(true, `protocol v${COMPUTE_POOL_PROTOCOL_VERSION}`)
            } else {
              finish(false, `unexpected probe payload: ${JSON.stringify(reply.results)}`)
            }
            return
          }
          if (reply.kind === 'error') {
            finish(false, `sub-worker error (${reply.phase}): ${reply.message}`)
          }
        })
      })
    },

    async dispose() {
      if (disposed) return
      disposed = true
      const pools = [...poolsByKernel.values()]
      poolsByKernel.clear()
      for (const pool of pools) {
        try {
          await pool.dispose()
        } catch {
          // Best-effort pool disposal.
        }
      }
      await mux.dispose()
      host.cleanup()
    },
  }
}
