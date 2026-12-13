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
 * Worker-side Seam 1 router bridge used inside `toolpath.worker.ts`.
 *
 * Connects `SurfaceComputePoolProvider` (`surfaceBatchPool`) to
 * `LanCostModelRouter` over both direct worker `WebSocket` peers (`ws://`) and
 * main-thread-forwarded `WebRTC` `MessagePort` bridges, falling back cleanly
 * to the local `ComputePool` (`nestedTransport`) whenever no LAN peer qualifies.
 *
 * Zero DOM, zero React, zero `localStorage`, zero `node:*` imports.
 */

import type {
  ComputeJob,
  ComputeJobResult,
  ComputeKernel,
  ComputeWorkerReply,
  ComputeWorkerRequest,
} from '../computePool/protocol'
import { estimateSetupBytes } from '../computePool/protocol'
import type { ComputePool } from '../computePool/pool'
import type { SurfaceComputePoolProvider } from '../toolpaths/surfaceParallelKernels'
import { LanCostModelRouter, type LanPeerPort, type LanPeerTelemetry } from './costModelRouter'
import { createLanWsClientPort, type LanWsPeerClient } from './wsTransport'

export interface LanEndpointDescriptor {
  readonly id: string
  readonly name: string
  readonly url: string
  readonly token: string
}

export interface LanPortLike {
  postMessage(message: unknown, transfer?: Transferable[]): void
  onmessage: ((event: { data: unknown }) => void) | null
  onmessageerror?: ((event: unknown) => void) | null
  close?: () => void
  start?: () => void
}

function createForwardedRtcPeerPort(
  peerId: string,
  label: string,
  cores: number,
  port: LanPortLike,
): LanPeerPort<unknown, unknown, unknown> {
  let replyHandler: ((reply: ComputeWorkerReply<unknown>) => void) | null = null
  let failureHandler: ((error: Error) => void) | null = null
  const bufferedReplies: ComputeWorkerReply<unknown>[] = []
  let bufferedFailure: Error | null = null
  let closed = false

  port.onmessage = (event) => {
    const data = event.data as
      | { readonly kind: 'reply'; readonly reply: ComputeWorkerReply<unknown> }
      | { readonly kind: 'failure'; readonly message: string }
      | undefined
    if (!data || typeof data.kind !== 'string') return
    if (data.kind === 'reply') {
      if (replyHandler !== null) replyHandler(data.reply)
      else bufferedReplies.push(data.reply)
    } else if (data.kind === 'failure') {
      closed = true
      const err = new Error(data.message)
      if (failureHandler !== null) failureHandler(err)
      else bufferedFailure = err
    }
  }
  port.onmessageerror = () => {
    closed = true
    const err = new Error(`lanCluster: RTC bridge port ${peerId} deserialization failed`)
    if (failureHandler !== null) failureHandler(err)
    else bufferedFailure = err
  }
  port.start?.()

  return {
    peerId,
    label,
    get connected() {
      return !closed
    },
    getTelemetry(): LanPeerTelemetry {
      return {
        peerId,
        label,
        cores: Math.max(1, cores),
        hasGpu: false,
        rttMs: 2,
        effectiveBandwidthBytesPerSec: 20 * 1024 * 1024,
        remoteThroughputFactor: Math.max(1, cores / 2),
        healthy: !closed,
        consecutiveFailures: 0,
        circuitOpenUntilMs: 0,
        meshBytesTransferred: 0,
        meshBytesSaved: 0,
        meshBlobHits: 0,
      }
    },
    post(message: ComputeWorkerRequest<unknown, unknown>, transfer: readonly ArrayBuffer[]): void {
      if (closed) throw new Error(`lanCluster: RTC bridge port ${peerId} is closed`)
      port.postMessage({ kind: 'request', message }, transfer as Transferable[])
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
      if (closed) return
      closed = true
      try {
        port.postMessage({ kind: 'terminate' })
        port.close?.()
      } catch {
        // Best-effort close.
      }
    },
  }
}

export interface LanWorkerRouterBridge {
  syncWsEndpoints(endpoints: readonly LanEndpointDescriptor[] | undefined): void
  attachRtcPort(peerId: string, label: string, cores: number, port: LanPortLike): void
  releaseRtcPort(peerId: string): void
  hasActivePeers(): boolean
  abortActiveBatches(): void
  resetInstalledContexts(): void
  createSurfacePoolProvider(
    getLocalPool: <TSetup, TJob, TResult>(
      kernel: ComputeKernel<TSetup, TJob, TResult>,
    ) => ComputePool<TSetup, TJob, TResult>,
    getKernel: <TSetup, TJob, TResult>(
      kernelId: string,
    ) => ComputeKernel<TSetup, TJob, TResult> | undefined,
    localParallelism: number | undefined,
    signal?: AbortSignal,
  ): SurfaceComputePoolProvider
  dispose(): void
}

export function createLanWorkerRouterBridge(): LanWorkerRouterBridge {
  const router = new LanCostModelRouter()
  const wsClients = new Map<string, { readonly key: string; readonly client: LanWsPeerClient }>()
  const rtcPorts = new Map<string, LanPeerPort<unknown, unknown, unknown>>()

  const syncWsEndpoints = (endpoints: readonly LanEndpointDescriptor[] | undefined): void => {
    const desired = new Map<string, LanEndpointDescriptor>()
    if (endpoints) {
      for (const ep of endpoints) {
        desired.set(ep.id, ep)
      }
    }

    for (const [id, entry] of wsClients) {
      const next = desired.get(id)
      const nextKey = next ? `${next.url}|${next.token}` : null
      if (nextKey !== entry.key) {
        router.unregisterPeer(id)
        entry.client.terminate()
        wsClients.delete(id)
      }
    }

    for (const [id, ep] of desired) {
      if (wsClients.has(id)) continue
      try {
        const client = createLanWsClientPort({
          peerId: id,
          url: ep.url,
          token: ep.token,
          label: ep.name,
        })
        wsClients.set(id, { key: `${ep.url}|${ep.token}`, client })
        router.registerPeer(client as unknown as LanPeerPort)
        void client.connect().then(() => {
          router.recordPeerRecovered(id)
        }).catch(() => {
          router.recordPeerFailure(id)
        })
      } catch {
        // Ignore invalid endpoint URLs; local execution remains unaffected.
      }
    }
  }

  const attachRtcPort = (peerId: string, label: string, cores: number, port: LanPortLike): void => {
    const prev = rtcPorts.get(peerId)
    if (prev) {
      router.unregisterPeer(peerId)
      void prev.terminate()
    }
    const wrapped = createForwardedRtcPeerPort(peerId, label, cores, port)
    rtcPorts.set(peerId, wrapped)
    router.registerPeer(wrapped)
  }

  const releaseRtcPort = (peerId: string): void => {
    const prev = rtcPorts.get(peerId)
    if (!prev) return
    router.unregisterPeer(peerId)
    void prev.terminate()
    rtcPorts.delete(peerId)
  }

  const hasActivePeers = (): boolean => wsClients.size > 0 || rtcPorts.size > 0

  return {
    syncWsEndpoints,
    attachRtcPort,
    releaseRtcPort,
    hasActivePeers,

    abortActiveBatches() {
      router.abortActiveBatches()
    },

    resetInstalledContexts() {
      router.abortActiveBatches()
      router.resetInstalledContexts()
    },

    createSurfacePoolProvider(getLocalPool, getKernel, localParallelism, signal) {
      return {
        async runKernelBatch<TSetup, TJob, TResult>(
          kernelId: string,
          setup: TSetup,
          jobs: readonly ComputeJob<TJob>[],
          batchOptions?: { readonly contextKey?: string; readonly signal?: AbortSignal },
        ): Promise<readonly ComputeJobResult<TResult>[] | null> {
          const effectiveSignal = batchOptions?.signal ?? signal
          if (effectiveSignal?.aborted) {
            const abortErr = new Error('lanCluster: batch aborted')
            abortErr.name = 'AbortError'
            throw abortErr
          }
          const kernel = getKernel<TSetup, TJob, TResult>(kernelId)
          if (!kernel) return null
          const localPool = getLocalPool(kernel)
          if (!hasActivePeers() || jobs.length < 2) {
            return await localPool.runBatch(jobs, {
              setup,
              contextKey: batchOptions?.contextKey,
            })
          }

          const setupBytes = kernel.estimateSetupBytes
            ? kernel.estimateSetupBytes(setup)
            : estimateSetupBytes(setup)
          const jobBytes = estimateSetupBytes(jobs)
          const inputBytes = setupBytes + jobBytes
          const estimatedLocalComputeMs = Math.max(60, jobs.length * 45 + inputBytes / 4096)

          const outcome = await router.executeBatch({
            kernel,
            setup,
            contextKey: batchOptions?.contextKey,
            jobs,
            localPool,
            estimatedLocalComputeMs,
            inputBytes,
            outputBytes: Math.max(1024, jobs.length * 4096),
            localCores: localParallelism ?? 2,
            signal: effectiveSignal,
          })
          return outcome.results
        },
      }
    },

    dispose() {
      router.abortActiveBatches()
      router.resetInstalledContexts()
      for (const [id, entry] of wsClients) {
        router.unregisterPeer(id)
        entry.client.terminate()
      }
      wsClients.clear()
      for (const [id, port] of rtcPorts) {
        router.unregisterPeer(id)
        void port.terminate()
      }
      rtcPorts.clear()
    },
  }
}
