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
 * Nested ES module compute sub-worker spawned directly inside `toolpath.worker.ts`.
 *
 * Declares its own minimal worker scope locally rather than adding `"WebWorker"`
 * to `tsconfig` `lib`, avoiding `DOM`/`WebWorker` global collisions across
 * non-worker files.
 *
 * Multi-context residency:
 * - Holds a context table keyed by global monotonic `epoch` so multiple
 *   logical `ComputePool`s (`kernelId`s) share the same physical `<= 6`-worker
 *   pool without clobbering each other's installed setup.
 * - Clears `clearWorkerGeometryCache()` on `releaseContext` when all contexts
 *   clear and on `dispose`.
 *
 * Parent-death teardown:
 * - On browsers with `navigator.locks`, queues `locks.request(parentLockName, () => scope.close())`
 *   so hard `Stop` (`generationWorker.terminate()`) immediately releases the
 *   parent's lock and terminates every child sub-worker in < 1 ms.
 * - Where `navigator.locks` is unavailable, arms a `LEASE_TIMEOUT_MS = 4_000`
 *   inactivity timer refreshed by parent `install` / `batch` / `ping` messages.
 */

import {
  COMPUTE_LEASE_TIMEOUT_MS,
  COMPUTE_POOL_PROTOCOL_VERSION,
  collectTransferables,
  getRegisteredComputeKernel,
  isComputeWorkerRequest,
  registerComputeKernel,
} from '../../engine/computePool/protocol'
import type {
  ComputeJobResult,
  ComputeKernel,
  ComputeKernelInstance,
  ComputeWorkerReply,
} from '../../engine/computePool/protocol'
import { AtomicsWorkQueue } from '../../engine/computePool/sharedMemory'
import { initMeshSimdWasm, isMeshSimdWasmReady } from '../../engine/meshSimdWasm'
import { initClipper2Wasm, isClipper2WasmReady } from '../../engine/clipper2Wasm'
import { registerAllSimulationKernels } from '../../engine/simulation/tiledReplay'
import { registerAllSurfaceParallelKernels } from '../../engine/toolpaths/surfaceParallelKernels'
import { clearWorkerGeometryCache } from '../../engine/toolpaths/workerGeometryCache'

export interface ComputeSubWorkerScope {
  postMessage(message: unknown, transfer?: Transferable[]): void
  onmessage: ((event: MessageEvent<unknown>) => void) | null
  onmessageerror: ((event: MessageEvent<unknown>) => void) | null
  close(): void
}

export interface ComputeSubLockManager {
  request(name: string, callback: () => void | Promise<void>): Promise<void>
}

export interface AttachComputeSubWorkerOptions {
  readonly locks?: ComputeSubLockManager | null
  readonly leaseTimeoutMs?: number
}

export const COMPUTE_SUB_WORKER_ECHO_KERNEL_ID = 'compute-pool:echo'

const ECHO_KERNEL: ComputeKernel<unknown, unknown, unknown> = {
  kernelId: COMPUTE_SUB_WORKER_ECHO_KERNEL_ID,
  create() {
    return {
      run(jobs) {
        return jobs.map((job) => ({ jobIndex: job.jobIndex, payload: job.payload }))
      },
    }
  },
}

registerComputeKernel(ECHO_KERNEL)
registerAllSurfaceParallelKernels()
registerAllSimulationKernels()

function resolveDefaultLocks(): ComputeSubLockManager | null {
  if (typeof navigator === 'undefined') return null
  const locks = (navigator as { locks?: unknown }).locks
  if (locks !== null && typeof locks === 'object' && typeof (locks as ComputeSubLockManager).request === 'function') {
    return locks as ComputeSubLockManager
  }
  return null
}

interface InstalledContextEntry {
  readonly kernelId: string
  readonly factory: ComputeKernel<unknown, unknown, unknown>
  readonly kernel: ComputeKernelInstance<unknown, unknown>
}

export function attachComputeSubWorker(
  scope: ComputeSubWorkerScope,
  options: AttachComputeSubWorkerOptions = {},
): { readonly dispose: () => void } {
  const lockManager = options.locks !== undefined ? options.locks : resolveDefaultLocks()
  const leaseTimeoutMs = options.leaseTimeoutMs ?? COMPUTE_LEASE_TIMEOUT_MS

  const contexts = new Map<number, InstalledContextEntry>()
  let leaseTimer: ReturnType<typeof setTimeout> | null = null
  let closed = false
  const watchedLocks = new Set<string>()

  const post = (reply: ComputeWorkerReply, transfer: Transferable[] = []): void => {
    if (closed) return
    scope.postMessage(reply, transfer)
  }

  const clearLeaseTimer = (): void => {
    if (leaseTimer !== null) {
      clearTimeout(leaseTimer)
      leaseTimer = null
    }
  }

  const disposeContextEntry = (entry: InstalledContextEntry): void => {
    try {
      entry.kernel.dispose?.()
    } catch {
      // Best-effort kernel cleanup.
    }
  }

  const disposeAllContexts = (): void => {
    for (const entry of contexts.values()) {
      disposeContextEntry(entry)
    }
    contexts.clear()
    clearWorkerGeometryCache()
  }

  const terminateSelf = (): void => {
    if (closed) return
    closed = true
    clearLeaseTimer()
    disposeAllContexts()
    scope.close()
  }

  const armLeaseTimer = (): void => {
    clearLeaseTimer()
    if (closed) return
    leaseTimer = setTimeout(() => {
      terminateSelf()
    }, leaseTimeoutMs)
    ;(leaseTimer as unknown as { unref?: () => void }).unref?.()
  }

  const watchParentLock = (parentLockName: string | undefined): boolean => {
    if (lockManager === null || typeof parentLockName !== 'string' || parentLockName.length === 0) {
      return false
    }
    if (!watchedLocks.has(parentLockName)) {
      watchedLocks.add(parentLockName)
      clearLeaseTimer()
      try {
        void Promise.resolve(lockManager.request(parentLockName, () => {
          terminateSelf()
        })).catch(() => {
          if (!closed && watchedLocks.size > 0) {
            watchedLocks.delete(parentLockName)
            armLeaseTimer()
          }
        })
      } catch {
        watchedLocks.delete(parentLockName)
        return false
      }
    }
    return true
  }

  const reportError = (
    epoch: number,
    batchId: number,
    phase: 'setup' | 'compute',
    error: unknown,
  ): void => {
    post({
      kind: 'error',
      epoch,
      batchId,
      phase,
      message: error instanceof Error ? (error.stack ?? error.message) : String(error),
    })
  }

  const wasmInitPromises: Promise<unknown>[] = []
  if (!isMeshSimdWasmReady()) wasmInitPromises.push(initMeshSimdWasm())
  if (!isClipper2WasmReady()) wasmInitPromises.push(initClipper2Wasm())
  const readyPromise = wasmInitPromises.length > 0 ? Promise.all(wasmInitPromises) : null
  let startupReady = readyPromise === null
  let messageChain: Promise<void> = readyPromise === null
    ? Promise.resolve()
    : readyPromise.then(() => {
        startupReady = true
      })

  const handleMessage = (raw: unknown): void => {
    if (closed) return
    if (!isComputeWorkerRequest(raw)) {
      reportError(-1, -1, 'setup', new Error('compute sub-worker: unreadable request'))
      return
    }
    try {
      switch (raw.kind) {
        case 'install': {
          if (!watchParentLock(raw.parentLockName)) {
            armLeaseTimer()
          }
          if (raw.protocolVersion !== COMPUTE_POOL_PROTOCOL_VERSION) {
            throw new Error(
              `compute sub-worker: protocol version ${raw.protocolVersion} is not ${COMPUTE_POOL_PROTOCOL_VERSION}`,
            )
          }
          const nextFactory = getRegisteredComputeKernel(raw.kernelId)
          if (nextFactory === undefined) {
            throw new Error(`compute sub-worker: unknown kernel ${raw.kernelId}`)
          }
          const existing = contexts.get(raw.epoch)
          if (existing !== undefined) {
            disposeContextEntry(existing)
            contexts.delete(raw.epoch)
          }
          const kernel = nextFactory.create(raw.setup)
          contexts.set(raw.epoch, {
            kernelId: raw.kernelId,
            factory: nextFactory,
            kernel,
          })
          post({
            kind: 'installed',
            protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
            epoch: raw.epoch,
          })
          return
        }
        case 'batch': {
          if (watchedLocks.size === 0) {
            armLeaseTimer()
          }
          const ctx = contexts.get(raw.epoch)
          if (ctx === undefined) {
            reportError(
              raw.epoch,
              raw.batchId,
              'setup',
              new Error('compute sub-worker: batch arrived without matching installed context'),
            )
            return
          }
          let results: readonly ComputeJobResult<unknown>[]
          if (raw.workQueue !== undefined) {
            const queue = AtomicsWorkQueue.fromBuffer(raw.workQueue.buffer, raw.workQueue.totalJobs)
            const chunkSize = Math.max(1, Math.floor(raw.workQueue.chunkSize ?? 1))
            const stolen: ComputeJobResult<unknown>[] = []
            while (true) {
              const claimed = queue.claimChunk(chunkSize)
              if (claimed === null) break
              const chunk = raw.jobs.slice(claimed.start, claimed.end)
              if (chunk.length === 0) continue
              const chunkResults = ctx.kernel.run(chunk)
              for (let i = 0; i < chunkResults.length; i += 1) {
                stolen.push(chunkResults[i])
              }
            }
            results = stolen
          } else {
            results = ctx.kernel.run(raw.jobs)
          }
          const transfer = ctx.factory.resultTransfer
            ? ctx.factory.resultTransfer(results)
            : collectTransferables(results)
          post(
            { kind: 'result', epoch: raw.epoch, batchId: raw.batchId, results },
            transfer as Transferable[],
          )
          return
        }
        case 'ping':
          if (watchedLocks.size === 0) {
            armLeaseTimer()
          }
          return
        case 'releaseContext': {
          const entry = contexts.get(raw.epoch)
          if (entry !== undefined) {
            contexts.delete(raw.epoch)
            disposeContextEntry(entry)
          }
          if (contexts.size === 0) {
            clearWorkerGeometryCache()
          }
          return
        }
        case 'dispose':
          terminateSelf()
          return
      }
    } catch (error) {
      const phase = raw.kind === 'install' ? 'setup' : 'compute'
      const epoch = 'epoch' in raw && typeof raw.epoch === 'number' ? raw.epoch : -1
      const batchId = 'batchId' in raw && typeof raw.batchId === 'number' ? raw.batchId : -1
      reportError(epoch, batchId, phase, error)
    }
  }

  scope.onmessage = (event: MessageEvent<unknown>): void => {
    if (closed) return
    if (startupReady) {
      handleMessage(event.data)
      return
    }
    messageChain = messageChain.then(() => {
      handleMessage(event.data)
    })
  }

  scope.onmessageerror = (): void => {
    reportError(-1, -1, 'setup', new Error('compute sub-worker: failed to deserialise incoming message'))
  }

  post({ kind: 'ready', protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION })

  return {
    dispose: terminateSelf,
  }
}

declare const self: ComputeSubWorkerScope | undefined

if (typeof self !== 'undefined' && typeof self.postMessage === 'function') {
  attachComputeSubWorker(self)
}
