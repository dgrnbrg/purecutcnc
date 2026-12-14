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
 * governor (`createComputeMultiplexer`), and awaits `navigator.locks.request`
 * grant before marking `parentLockActive = true` or sending `parentLockName`
 * on `install`.
 */

import {
  COMPUTE_LEASE_PING_INTERVAL_MS,
  COMPUTE_POOL_BUDGET_BYTES,
  COMPUTE_POOL_PROTOCOL_VERSION,
  isComputeWorkerReply,
} from '../../engine/computePool/protocol'
import type {
  ComputeKernel,
  ComputePoolOptions,
  ComputeWorkerPort,
  ComputeWorkerReply,
  ComputeWorkerRequest,
  ComputeWorkerSource,
} from '../../engine/computePool/protocol'
import { createComputeMultiplexer, createComputePool } from '../../engine/computePool/pool'
import type { ComputeBatchContext, ComputePool } from '../../engine/computePool/pool'
import { isSharedMemoryAvailable } from '../../engine/computePool/sharedMemory'

export const MAX_NESTED_COMPUTE_WORKERS = 6

export interface NestedWorkerLike {
  postMessage(message: unknown, transfer?: Transferable[]): void
  onmessage: ((event: { data: unknown }) => void) | null
  onmessageerror?: ((event: unknown) => void) | null
  onerror?: ((event: unknown) => void) | null
  terminate(): void
}

export interface NestedWorkerLockManager {
  request(name: string, callback: () => void | Promise<void>): Promise<void>
}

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
  createLogicalPool?<TSetup, TJob, TResult>(
    kernel: ComputeKernel<TSetup, TJob, TResult>,
    options?: ComputePoolOptions,
  ): ComputePool<TSetup, TJob, TResult>
  evictContext(): void
  stats(): NestedWorkerTransportStats
  probe(timeoutMs?: number): Promise<{ readonly ok: boolean; readonly detail: string }>
  dispose(): Promise<void>
}

function generateParentLockName(): string {
  const cryptoObj = typeof crypto !== 'undefined' ? crypto : undefined
  if (cryptoObj && typeof cryptoObj.randomUUID === 'function') {
    return `purecut-parent-${cryptoObj.randomUUID()}`
  }
  return `purecut-parent-${Math.random().toString(36).slice(2)}-${Date.now().toString(36)}`
}

function resolveDefaultLocks(): NestedWorkerLockManager | null {
  if (typeof navigator === 'undefined') return null
  const locks = (navigator as { locks?: unknown }).locks
  if (locks !== null && typeof locks === 'object' && typeof (locks as NestedWorkerLockManager).request === 'function') {
    return locks as NestedWorkerLockManager
  }
  return null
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
  const locks = options.locks !== undefined ? options.locks : resolveDefaultLocks()
  const leasePingIntervalMs = options.leasePingIntervalMs ?? COMPUTE_LEASE_PING_INTERVAL_MS
  const startupTimeoutMs = options.startupTimeoutMs ?? 30_000
  const maxBudgetBytes = Math.max(0, options.maxBufferBytes ?? COMPUTE_POOL_BUDGET_BYTES)

  let parallelism = options.availableParallelism
  let activeSignal: AbortSignal | null = null
  let disposed = false
  let lockCycle = 0
  let currentParentLockName = options.parentLockName ?? generateParentLockName()
  let releaseParentLock: (() => void) | null = null
  let parentLockActive = false
  let parentLockPromise: Promise<void> | null = null
  let pingTimer: ReturnType<typeof setInterval> | null = null

  const livePhysicalWorkers = new Set<{ sendPing(): void }>()
  const poolsByKernel = new Map<string, ComputePool<unknown, unknown, unknown>>()

  const stopPingLoop = (): void => {
    if (pingTimer !== null) {
      clearInterval(pingTimer)
      pingTimer = null
    }
  }

  const startPingLoop = (): void => {
    if (disposed || pingTimer !== null || livePhysicalWorkers.size === 0) return
    pingTimer = setInterval(() => {
      for (const port of livePhysicalWorkers) {
        port.sendPing()
      }
    }, leasePingIntervalMs)
    ;(pingTimer as unknown as { unref?: () => void }).unref?.()
  }

  const ensureParentLock = (): Promise<void> => {
    if (disposed || parentLockActive) return Promise.resolve()
    if (parentLockPromise !== null) return parentLockPromise
    if (locks === null) {
      startPingLoop()
      return Promise.resolve()
    }
    const nextLockName = lockCycle === 0 && options.parentLockName !== undefined
      ? options.parentLockName
      : generateParentLockName()
    lockCycle += 1
    currentParentLockName = nextLockName
    let settled = false
    let resolveGranted!: () => void
    const granted = new Promise<void>((resolve) => {
      resolveGranted = () => {
        if (settled) return
        settled = true
        resolve()
      }
    })
    parentLockPromise = (async () => {
      try {
        const lockRequest = Promise.resolve(locks.request(nextLockName, () => new Promise<void>((resolveRelease) => {
          if (disposed) {
            resolveGranted()
            resolveRelease()
            return
          }
          parentLockActive = true
          releaseParentLock = resolveRelease
          stopPingLoop()
          resolveGranted()
        })))
        void lockRequest.catch(() => {
          parentLockActive = false
          releaseParentLock = null
          startPingLoop()
          resolveGranted()
        })
        await granted
      } catch {
        parentLockActive = false
        releaseParentLock = null
        startPingLoop()
        resolveGranted()
      } finally {
        parentLockPromise = null
      }
    })()
    return parentLockPromise
  }

  const createPhysicalPort = (index: number): ComputeWorkerPort<unknown, unknown, unknown> => {
    if (disposed) throw new Error('nested compute worker transport is disposed')
    if (workerFactory === null) {
      throw new Error('nested compute worker transport: Worker is unavailable in this environment')
    }
    const worker = workerFactory()
    let replyHandler: ((reply: ComputeWorkerReply<unknown>) => void) | null = null
    let failureHandler: ((error: Error) => void) | null = null
    const bufferedReplies: ComputeWorkerReply<unknown>[] = []
    let bufferedFailure: Error | null = null
    let closed = false
    let sawReady = false
    let outboundPending = false
    let outboundChain: Promise<void> = Promise.resolve()

    let startupTimer: ReturnType<typeof setTimeout> | null = setTimeout(() => {
      shutdown(new Error(`nested compute worker ${index} did not start within ${startupTimeoutMs}ms`))
    }, startupTimeoutMs)
    ;(startupTimer as unknown as { unref?: () => void }).unref?.()

    const clearStartupTimer = (): void => {
      if (startupTimer !== null) {
        clearTimeout(startupTimer)
        startupTimer = null
      }
    }

    const pingEntry = {
      sendPing() {
        if (closed) return
        try {
          worker.postMessage({ kind: 'ping', epoch: 0 })
        } catch {
          // Best-effort heartbeat.
        }
      },
    }

    const terminateSelf = (): void => {
      if (closed) return
      closed = true
      clearStartupTimer()
      livePhysicalWorkers.delete(pingEntry)
      if (livePhysicalWorkers.size === 0) stopPingLoop()
      try {
        worker.terminate()
      } catch {
        // Best-effort termination.
      }
    }

    const shutdown = (error: Error): void => {
      if (closed) return
      terminateSelf()
      if (failureHandler !== null) failureHandler(error)
      else bufferedFailure = error
    }

    livePhysicalWorkers.add(pingEntry)
    if (locks === null) startPingLoop()
    else void ensureParentLock()

    worker.onmessage = (event: { data: unknown }) => {
      if (closed) return
      const data = event.data
      if (!isComputeWorkerReply(data)) {
        shutdown(new Error(`nested compute worker ${index} sent malformed reply`))
        return
      }
      if (!sawReady && (data.kind === 'ready' || data.kind === 'installed' || data.kind === 'error')) {
        sawReady = true
        clearStartupTimer()
      }
      if (replyHandler !== null) replyHandler(data)
      else bufferedReplies.push(data)
    }

    worker.onerror = (event: unknown) => {
      const msg = event && typeof event === 'object' && 'message' in event
        ? String((event as { message?: unknown }).message)
        : 'worker error'
      shutdown(new Error(`nested compute worker ${index}: ${msg}`))
    }

    worker.onmessageerror = () => {
      shutdown(new Error(`nested compute worker ${index}: reply deserialisation failed`))
    }

    return {
      post(message: ComputeWorkerRequest<unknown, unknown>, transfer: readonly ArrayBuffer[]): void {
        if (closed) throw new Error(`nested compute worker ${index} is closed`)
        const waitForLock = message.kind === 'install'
        const needsAsyncLock = waitForLock && !parentLockActive && locks !== null
        if (!needsAsyncLock && !outboundPending) {
          const outbound = waitForLock && parentLockActive
            ? { ...message, parentLockName: currentParentLockName }
            : message
          worker.postMessage(outbound, transfer as Transferable[])
          return
        }
        outboundPending = true
        const nextChain = outboundChain.then(async () => {
          if (waitForLock) await ensureParentLock()
          if (closed || disposed) return
          const outbound = waitForLock && parentLockActive
            ? { ...message, parentLockName: currentParentLockName }
            : message
          worker.postMessage(outbound, transfer as Transferable[])
        }).then(() => {
          if (outboundChain === nextChain) outboundPending = false
        }, (err: unknown) => {
          if (outboundChain === nextChain) outboundPending = false
          shutdown(err instanceof Error ? err : new Error(String(err)))
        })
        outboundChain = nextChain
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
        terminateSelf()
      },
    }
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
      return currentParentLockName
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

    createLogicalPool<TSetup, TJob, TResult>(
      kernel: ComputeKernel<TSetup, TJob, TResult>,
      poolOptions?: ComputePoolOptions,
    ): ComputePool<TSetup, TJob, TResult> {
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
      return {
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
    },

    evictContext() {
      for (const pool of poolsByKernel.values()) {
        pool.releaseContext()
      }
    },

    stats(): NestedWorkerTransportStats {
      return {
        ...mux.stats(),
        parentLockActive,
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
      stopPingLoop()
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
      livePhysicalWorkers.clear()
      if (releaseParentLock !== null) {
        const release = releaseParentLock
        releaseParentLock = null
        release()
      }
      parentLockActive = false
    },
  }
}
