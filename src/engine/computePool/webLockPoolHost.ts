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
 * Shared Web-Lock parent-death lease host and `WorkerLike -> ComputeWorkerPort`
 * wrapper used by both `nestedWorkerTransport.ts` (CAM) and `simulationPoolHost.ts`.
 *
 * Awaits `navigator.locks.request` grant BEFORE marking `parentLockActive = true`
 * or posting any `install` carrying `parentLockName`, falls back to periodic
 * `ping` heartbeats when Web Locks are unavailable, and mints a fresh lock name
 * on each lock cycle.
 */

import {
  COMPUTE_LEASE_PING_INTERVAL_MS,
  isComputeWorkerReply,
} from './protocol'
import type {
  ComputeWorkerPort,
  ComputeWorkerReply,
  ComputeWorkerRequest,
} from './protocol'
import { resolveDefaultWebLocks, type ComputeSubWorkerLockManager } from './subWorkerRunner'

export interface PoolHostWorkerLike {
  postMessage(message: unknown, transfer?: Transferable[]): void
  onmessage: ((event: { data: unknown }) => void) | null
  onmessageerror?: ((event: unknown) => void) | null
  onerror?: ((event: unknown) => void) | null
  terminate(): void
}

export interface WebLockPoolHostOptions {
  readonly locks?: ComputeSubWorkerLockManager | null
  readonly parentLockName?: string
  readonly lockNamePrefix?: string
  readonly leasePingIntervalMs?: number
  readonly startupTimeoutMs?: number
  readonly workerLabel?: string
  readonly releaseLockWhenIdle?: boolean
  readonly onAllPortsClosed?: () => void
}

export interface WebLockPoolHost {
  readonly parentLockName: string
  readonly parentLockActive: boolean
  wrapWorker<TSetup = unknown, TJob = unknown, TResult = unknown>(
    worker: PoolHostWorkerLike,
    index?: number,
  ): ComputeWorkerPort<TSetup, TJob, TResult>
  releaseLockAndStopPings(): void
  cleanup(): void
}

function generateLockName(prefix: string): string {
  const cryptoObj = typeof crypto !== 'undefined' ? crypto : undefined
  if (cryptoObj && typeof cryptoObj.randomUUID === 'function') {
    return `${prefix}-${cryptoObj.randomUUID()}`
  }
  return `${prefix}-${Math.random().toString(36).slice(2)}-${Date.now().toString(36)}`
}

export function createWebLockPoolHost(options: WebLockPoolHostOptions = {}): WebLockPoolHost {
  const locks = options.locks !== undefined ? options.locks : resolveDefaultWebLocks()
  const lockNamePrefix = options.lockNamePrefix ?? 'purecut-parent'
  const leasePingIntervalMs = options.leasePingIntervalMs ?? COMPUTE_LEASE_PING_INTERVAL_MS
  const startupTimeoutMs = options.startupTimeoutMs
  const workerLabel = options.workerLabel ?? 'compute sub-worker'
  const releaseLockWhenIdle = options.releaseLockWhenIdle === true
  const onAllPortsClosed = options.onAllPortsClosed

  let lockCycle = 0
  let currentParentLockName = options.parentLockName ?? generateLockName(lockNamePrefix)
  let releaseParentLock: (() => void) | null = null
  let parentLockActive = false
  let parentLockPromise: Promise<void> | null = null
  let lockGen = 0
  let pingTimer: ReturnType<typeof setInterval> | null = null
  const livePorts = new Set<{ sendPing(): void; terminate(): void }>()

  const stopPingLoop = (): void => {
    if (pingTimer !== null) {
      clearInterval(pingTimer)
      pingTimer = null
    }
  }

  const startPingLoop = (): void => {
    if (pingTimer !== null || livePorts.size === 0) return
    pingTimer = setInterval(() => {
      for (const port of livePorts) {
        port.sendPing()
      }
    }, leasePingIntervalMs)
    ;(pingTimer as unknown as { unref?: () => void }).unref?.()
  }

  const releaseLockAndStopPings = (): void => {
    lockGen += 1
    parentLockPromise = null
    stopPingLoop()
    if (releaseParentLock !== null) {
      const release = releaseParentLock
      releaseParentLock = null
      release()
    }
    parentLockActive = false
  }

  const ensureParentLock = (): Promise<void> => {
    if (parentLockActive) return Promise.resolve()
    if (parentLockPromise !== null) return parentLockPromise
    if (locks === null) {
      startPingLoop()
      return Promise.resolve()
    }
    const nextLockName = lockCycle === 0 && options.parentLockName !== undefined
      ? options.parentLockName
      : generateLockName(lockNamePrefix)
    lockCycle += 1
    currentParentLockName = nextLockName
    const myGen = lockGen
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
          if (myGen !== lockGen || (releaseLockWhenIdle && livePorts.size === 0)) {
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
          if (myGen === lockGen) {
            parentLockActive = false
            releaseParentLock = null
            startPingLoop()
          }
          resolveGranted()
        })
        await granted
      } catch {
        if (myGen === lockGen) {
          parentLockActive = false
          releaseParentLock = null
          startPingLoop()
        }
        resolveGranted()
      } finally {
        parentLockPromise = null
      }
    })()
    return parentLockPromise
  }

  return {
    get parentLockName(): string {
      return currentParentLockName
    },
    get parentLockActive(): boolean {
      return parentLockActive
    },

    wrapWorker<TSetup = unknown, TJob = unknown, TResult = unknown>(
      worker: PoolHostWorkerLike,
      index?: number,
    ): ComputeWorkerPort<TSetup, TJob, TResult> {
      const tag = index !== undefined ? `${workerLabel} ${index}` : workerLabel
      let replyHandler: ((reply: ComputeWorkerReply<TResult>) => void) | null = null
      let failureHandler: ((error: Error) => void) | null = null
      const bufferedReplies: ComputeWorkerReply<TResult>[] = []
      let bufferedFailure: Error | null = null
      let closed = false
      let sawReady = false
      let outboundPending = false
      let outboundChain: Promise<void> = Promise.resolve()

      let startupTimer: ReturnType<typeof setTimeout> | null = startupTimeoutMs !== undefined
        ? setTimeout(() => {
            shutdown(new Error(`${tag} did not start within ${startupTimeoutMs}ms`))
          }, startupTimeoutMs)
        : null
      ;(startupTimer as unknown as { unref?: () => void } | null)?.unref?.()

      const clearStartupTimer = (): void => {
        if (startupTimer !== null) {
          clearTimeout(startupTimer)
          startupTimer = null
        }
      }

      const managed = {
        sendPing(): void {
          if (closed) return
          try {
            worker.postMessage({ kind: 'ping', epoch: 0 })
          } catch {
            // Best-effort heartbeat.
          }
        },
        terminate(): void {
          if (closed) return
          closed = true
          clearStartupTimer()
          livePorts.delete(managed)
          if (livePorts.size === 0) {
            if (releaseLockWhenIdle) {
              releaseLockAndStopPings()
            } else {
              stopPingLoop()
            }
            onAllPortsClosed?.()
          }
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
      if (locks === null) startPingLoop()
      else void ensureParentLock()

      worker.onmessage = (event: { data: unknown }) => {
        if (closed) return
        const data = event.data
        if (!isComputeWorkerReply(data)) {
          shutdown(new Error(`${tag} sent malformed reply`))
          return
        }
        if (!sawReady && (data.kind === 'ready' || data.kind === 'installed' || data.kind === 'error')) {
          sawReady = true
          clearStartupTimer()
        }
        const reply = data as ComputeWorkerReply<TResult>
        if (replyHandler !== null) replyHandler(reply)
        else bufferedReplies.push(reply)
      }

      worker.onerror = (event: unknown) => {
        const msg = event && typeof event === 'object' && 'message' in event
          ? String((event as { message?: unknown }).message)
          : `${tag} error`
        shutdown(new Error(`${tag}: ${msg}`))
      }

      worker.onmessageerror = () => {
        shutdown(new Error(`${tag}: reply deserialisation failed`))
      }

      return {
        post(message: ComputeWorkerRequest<TSetup, TJob>, transfer: readonly ArrayBuffer[]): void {
          if (closed) throw new Error(`${tag} is closed`)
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
            if (closed) return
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
          managed.terminate()
        },
      }
    },

    releaseLockAndStopPings,

    cleanup(): void {
      releaseLockAndStopPings()
      for (const port of [...livePorts]) {
        port.terminate()
      }
      livePorts.clear()
    },
  }
}
