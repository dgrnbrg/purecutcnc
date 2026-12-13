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
 * Warm nested sub-worker host for `toolpath.worker.ts`.
 *
 * Spawns ES module sub-workers via static relative
 * `new Worker(new URL('./computeSub.worker.ts', import.meta.url), { type: 'module' })`
 * directly from inside `toolpath.worker.ts`, keeps warm contexts across
 * consecutive `generate` calls on the same snapshot, evicts contexts on
 * snapshot replacement, and holds an exclusive Web Lock (`parentLockName`)
 * so `Worker.terminate()` on the parent immediately triggers `self.close()` in
 * every child sub-worker.
 */

import {
  COMPUTE_LEASE_PING_INTERVAL_MS,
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
import { createComputePool } from '../../engine/computePool/pool'
import type { ComputePool } from '../../engine/computePool/pool'
import { isSharedMemoryAvailable } from '../../engine/computePool/sharedMemory'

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
}

export interface NestedWorkerTransport {
  readonly supported: boolean
  readonly parentLockName: string
  readonly source: ComputeWorkerSource<unknown, unknown, unknown> | null
  setAvailableParallelism(value: number | undefined): void
  getOrCreatePool<TSetup, TJob, TResult>(
    kernel: ComputeKernel<TSetup, TJob, TResult>,
    options?: ComputePoolOptions,
  ): ComputePool<TSetup, TJob, TResult>
  evictContext(): void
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

interface ManagedPort {
  sendPing(): void
  terminate(): void
}

export function createNestedWorkerTransport(
  options: NestedWorkerTransportOptions = {},
): NestedWorkerTransport {
  const hasCustomFactory = options.workerFactory !== undefined
  const supported = hasCustomFactory || typeof Worker === 'function'
  const workerFactory = options.workerFactory ?? (typeof Worker === 'function' ? defaultWorkerFactory : null)
  const locks = options.locks !== undefined ? options.locks : resolveDefaultLocks()
  const parentLockName = options.parentLockName ?? generateParentLockName()
  const leasePingIntervalMs = options.leasePingIntervalMs ?? COMPUTE_LEASE_PING_INTERVAL_MS
  const startupTimeoutMs = options.startupTimeoutMs ?? 30_000

  let parallelism = options.availableParallelism
  let disposed = false
  let releaseParentLock: (() => void) | null = null
  let parentLockActive = false
  let pingTimer: ReturnType<typeof setInterval> | null = null
  const livePorts = new Set<ManagedPort>()
  const poolsByKernel = new Map<string, ComputePool<unknown, unknown, unknown>>()

  const stopPingLoop = (): void => {
    if (pingTimer !== null) {
      clearInterval(pingTimer)
      pingTimer = null
    }
  }

  const startPingLoop = (): void => {
    if (disposed || pingTimer !== null || livePorts.size === 0) return
    pingTimer = setInterval(() => {
      for (const port of livePorts) {
        port.sendPing()
      }
    }, leasePingIntervalMs)
    ;(pingTimer as unknown as { unref?: () => void }).unref?.()
  }

  const ensureParentLock = (): void => {
    if (disposed || parentLockActive) return
    if (locks === null) {
      startPingLoop()
      return
    }
    parentLockActive = true
    try {
      void Promise.resolve(locks.request(parentLockName, () => new Promise<void>((resolve) => {
        if (disposed) {
          resolve()
          return
        }
        releaseParentLock = resolve
      }))).catch(() => {
        parentLockActive = false
        releaseParentLock = null
        startPingLoop()
      })
    } catch {
      parentLockActive = false
      releaseParentLock = null
      startPingLoop()
    }
  }

  const createPort = <TSetup, TJob, TResult>(
    index: number,
  ): ComputeWorkerPort<TSetup, TJob, TResult> => {
    if (disposed) throw new Error('nested compute worker transport is disposed')
    if (workerFactory === null) {
      throw new Error('nested compute worker transport: Worker is unavailable in this environment')
    }
    ensureParentLock()
    const worker = workerFactory()
    let replyHandler: ((reply: ComputeWorkerReply<TResult>) => void) | null = null
    let failureHandler: ((error: Error) => void) | null = null
    const bufferedReplies: ComputeWorkerReply<TResult>[] = []
    let bufferedFailure: Error | null = null
    let closed = false
    let sawReady = false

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

    const managed: ManagedPort = {
      sendPing() {
        if (closed) return
        try {
          worker.postMessage({ kind: 'ping', epoch: 0 })
        } catch {
          // Best-effort heartbeat.
        }
      },
      terminate() {
        if (closed) return
        closed = true
        clearStartupTimer()
        livePorts.delete(managed)
        if (livePorts.size === 0) stopPingLoop()
        try {
          worker.terminate()
        } catch {
          // Best-effort worker termination.
        }
      },
    }

    const shutdown = (error: Error): void => {
      if (closed) return
      managed.terminate()
      if (failureHandler !== null) failureHandler(error)
      else bufferedFailure = error
    }

    livePorts.add(managed)
    if (!parentLockActive) {
      startPingLoop()
    }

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
      if (data.kind === 'error' && data.epoch < 0) {
        shutdown(new Error(`nested compute worker ${index}: ${data.message}`))
        return
      }
      if (replyHandler !== null) replyHandler(data as ComputeWorkerReply<TResult>)
      else bufferedReplies.push(data as ComputeWorkerReply<TResult>)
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
      post(message: ComputeWorkerRequest<TSetup, TJob>, transfer: readonly ArrayBuffer[]): void {
        if (closed) throw new Error(`nested compute worker ${index} is closed`)
        const outbound = message.kind === 'install' && parentLockActive
          ? { ...message, parentLockName }
          : message
        worker.postMessage(outbound, transfer as Transferable[])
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
        managed.terminate()
      },
    }
  }

  const source: ComputeWorkerSource<unknown, unknown, unknown> | null = supported
    ? {
        get availableParallelism() {
          return parallelism
        },
        supportsSharedMemory: isSharedMemoryAvailable(),
        create: (index) => createPort(index),
      }
    : null

  return {
    supported,
    parentLockName,
    source,

    setAvailableParallelism(value) {
      parallelism = value
    },

    getOrCreatePool<TSetup, TJob, TResult>(
      kernel: ComputeKernel<TSetup, TJob, TResult>,
      poolOptions?: ComputePoolOptions,
    ): ComputePool<TSetup, TJob, TResult> {
      const existing = poolsByKernel.get(kernel.kernelId)
      if (existing !== undefined) {
        return existing as ComputePool<TSetup, TJob, TResult>
      }
      const created = createComputePool(
        kernel,
        source as ComputeWorkerSource<TSetup, TJob, TResult> | null,
        poolOptions,
      )
      poolsByKernel.set(kernel.kernelId, created as ComputePool<unknown, unknown, unknown>)
      return created
    },

    evictContext() {
      for (const pool of poolsByKernel.values()) {
        pool.releaseContext()
      }
    },

    async probe(timeoutMs = 15_000) {
      if (disposed) return { ok: false, detail: 'transport disposed' }
      if (!supported) return { ok: false, detail: 'Worker is unavailable' }
      let port: ComputeWorkerPort<unknown, unknown, unknown>
      try {
        port = createPort(0)
      } catch (error) {
        return { ok: false, detail: `create failed: ${error instanceof Error ? error.message : String(error)}` }
      }
      return await new Promise<{ readonly ok: boolean; readonly detail: string }>((resolve) => {
        let settled = false
        const finish = (ok: boolean, detail: string): void => {
          if (settled) return
          settled = true
          clearTimeout(timer)
          try {
            port.post({ kind: 'dispose' }, [])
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
          if (reply.kind === 'ready') {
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
      for (const port of [...livePorts]) {
        port.terminate()
      }
      livePorts.clear()
      if (releaseParentLock !== null) {
        const release = releaseParentLock
        releaseParentLock = null
        release()
      }
      parentLockActive = false
    },
  }
}
