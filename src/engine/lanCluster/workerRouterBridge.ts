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
 * `LanCostModelRouter` over both direct worker `WebSocket` peers (`ws://`/`wss://`)
 * and main-thread-forwarded `WebRTC` `MessagePort` bridges, falling back cleanly
 * to the local `ComputePool` (`nestedTransport`) whenever no LAN peer qualifies.
 *
 * Exposes live peer telemetry (`LanPeerTelemetrySnapshot`, `getTelemetrySnapshot`,
 * `onTelemetryChange`, `extractLanTelemetrySnapshot`) so UI status reflects real
 * WS/WebRTC connection state, cores, RTT, mesh cache hits, and errors.
 *
 * Zero DOM, zero React, zero `localStorage`, zero `node:*` imports.
 */

import type {
  ComputeJob,
  ComputeJobResult,
  ComputeKernel,
  ComputePoolOptions,
  ComputeWorkerReply,
  ComputeWorkerRequest,
  ComputeWorkerSource,
} from '../computePool/protocol'
import { estimateSetupBytes, getRegisteredComputeKernel } from '../computePool/protocol'
import type { ComputePool } from '../computePool/pool'
import type {
  SimulationLanBatchBridge,
  SimulationTiledJob,
  SimulationTiledResult,
  SimulationTiledSetup,
} from '../simulation/simulationPoolHost'
import type { SurfaceComputePoolProvider } from '../toolpaths/surfaceParallelKernels'
import {
  LanCostModelRouter,
  isLocalOnlyLanKernel,
  jobsContainSharedArrayBuffer,
  type LanPeerPort,
  type LanPeerTelemetry,
} from './costModelRouter'
import { measureLanCpuBenchmarkScore } from './protocol'
import {
  createLanWsClientPort,
  type LanWsConnectionStatus,
  type LanWsPeerClient,
} from './wsTransport'

export type LanPeerTransportKind = 'ws' | 'webrtc'
export type LanPeerStatus = 'connected' | 'connecting' | 'disconnected' | 'error'

export interface LanPeerTelemetrySnapshot {
  readonly peerId: string
  readonly label: string
  readonly transport: LanPeerTransportKind
  readonly status: LanPeerStatus
  readonly cores: number
  readonly rttMs: number
  readonly meshBlobHits: number
  readonly meshBytesSaved: number
  readonly error?: string
}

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
  onStatusOrError: () => void,
  benchmarkScore?: number,
): LanPeerPort<unknown, unknown, unknown> & { readonly getLastError: () => string | undefined } {
  let replyHandler: ((reply: ComputeWorkerReply<unknown>) => void) | null = null
  let failureHandler: ((error: Error) => void) | null = null
  const bufferedReplies: ComputeWorkerReply<unknown>[] = []
  let bufferedFailure: Error | null = null
  let closed = false
  let lastError: string | undefined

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
      lastError = data.message
      const err = new Error(data.message)
      if (failureHandler !== null) failureHandler(err)
      else bufferedFailure = err
      onStatusOrError()
    }
  }
  port.onmessageerror = () => {
    closed = true
    lastError = `lanCluster: RTC bridge port ${peerId} deserialization failed`
    const err = new Error(lastError)
    if (failureHandler !== null) failureHandler(err)
    else bufferedFailure = err
    onStatusOrError()
  }
  port.start?.()

  return {
    peerId,
    label,
    get connected() {
      return !closed
    },
    getLastError() {
      return lastError
    },
    getTelemetry(): LanPeerTelemetry {
      const localBench = Math.max(1, measureLanCpuBenchmarkScore())
      const remoteThroughputFactor =
        typeof benchmarkScore === 'number' && Number.isFinite(benchmarkScore) && benchmarkScore > 0
          ? Math.max(0.1, Math.min(32, benchmarkScore / localBench))
          : 1.0
      return {
        peerId,
        label,
        cores: Math.max(1, cores),
        hasGpu: false,
        rttMs: 2,
        effectiveBandwidthBytesPerSec: 20 * 1024 * 1024,
        remoteThroughputFactor,
        ...(benchmarkScore !== undefined ? { benchmarkScore } : {}),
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
      onStatusOrError()
    },
  }
}

export interface LanWorkerRouterBridge extends SimulationLanBatchBridge {
  syncWsEndpoints(endpoints: readonly LanEndpointDescriptor[] | undefined): void
  attachRtcPort(peerId: string, label: string, cores: number, port: LanPortLike, benchmarkScore?: number): void
  releaseRtcPort(peerId: string): void
  hasActivePeers(): boolean
  getRecommendedStripCount(axisLength: number): number
  getTelemetrySnapshot(): readonly LanPeerTelemetrySnapshot[]
  onTelemetryChange(listener: (peers: readonly LanPeerTelemetrySnapshot[]) => void): () => void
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
  runSimulationTiledBatch<TJob extends SimulationTiledJob, TResult extends SimulationTiledResult>(
    subSetup: SimulationTiledSetup,
    jobs: readonly ComputeJob<TJob>[],
    options: {
      readonly kernel?: ComputeKernel<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult>
      readonly localPool?: ComputePool<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult> | null
      readonly localSource: ComputeWorkerSource<unknown, unknown, unknown> | null
      readonly poolOptions?: ComputePoolOptions
      readonly contextKey?: string
      readonly signal?: AbortSignal
    },
  ): Promise<readonly ComputeJobResult<TResult>[] | null>
  dispose(): void
}

export function createSimulationLanRouter(): LanWorkerRouterBridge {
  return createLanWorkerRouterBridge()
}

export function extractLanTelemetrySnapshot(
  bridge: LanWorkerRouterBridge | null | undefined,
): readonly LanPeerTelemetrySnapshot[] {
  return bridge ? bridge.getTelemetrySnapshot() : []
}

function deriveCalibrationKernelId(
  kernelId: string,
  jobs: readonly ComputeJob<unknown>[],
): string {
  const firstPayload = jobs[0]?.payload
  if (firstPayload !== null && typeof firstPayload === 'object' && !Array.isArray(firstPayload)) {
    const mode = (firstPayload as { readonly mode?: unknown }).mode
    if (typeof mode === 'string' && mode.length > 0) {
      return `${kernelId}:${mode}`
    }
  }
  return kernelId
}

interface WsClientRecord {
  readonly key: string
  readonly descriptor: LanEndpointDescriptor
  readonly client: LanWsPeerClient
  status: LanWsConnectionStatus
  error?: string
}

export function createLanWorkerRouterBridge(): LanWorkerRouterBridge {
  const router = new LanCostModelRouter()
  const wsClients = new Map<string, WsClientRecord>()
  const rtcPorts = new Map<string, LanPeerPort<unknown, unknown, unknown> & { readonly getLastError: () => string | undefined }>()
  const telemetryListeners = new Set<(peers: readonly LanPeerTelemetrySnapshot[]) => void>()

  const getTelemetrySnapshot = (): readonly LanPeerTelemetrySnapshot[] => {
    const out: LanPeerTelemetrySnapshot[] = []
    for (const [id, entry] of wsClients) {
      const routerTel = router.getPeerTelemetry(id)
      const clientTel = entry.client.getTelemetry()
      const tel = routerTel ?? clientTel
      const status: LanPeerStatus = entry.client.connected
        ? 'connected'
        : entry.status
      out.push({
        peerId: id,
        label: entry.descriptor.name || entry.descriptor.url,
        transport: 'ws',
        status,
        cores: Math.max(1, tel.cores),
        rttMs: Math.round(Math.max(0, tel.rttMs) * 10) / 10,
        meshBlobHits: tel.meshBlobHits,
        meshBytesSaved: tel.meshBytesSaved,
        ...(entry.error ? { error: entry.error } : {}),
      })
    }
    for (const [id, port] of rtcPorts) {
      const tel = router.getPeerTelemetry(id) ?? port.getTelemetry()
      const lastErr = port.getLastError()
      const status: LanPeerStatus = port.connected
        ? 'connected'
        : lastErr
          ? 'error'
          : 'disconnected'
      out.push({
        peerId: id,
        label: port.label,
        transport: 'webrtc',
        status,
        cores: Math.max(1, tel.cores),
        rttMs: Math.round(Math.max(0, tel.rttMs) * 10) / 10,
        meshBlobHits: tel.meshBlobHits,
        meshBytesSaved: tel.meshBytesSaved,
        ...(lastErr ? { error: lastErr } : {}),
      })
    }
    return out
  }

  const notifyTelemetry = (): void => {
    if (telemetryListeners.size === 0) return
    const snapshot = getTelemetrySnapshot()
    for (const listener of telemetryListeners) {
      try {
        listener(snapshot)
      } catch {
        // Isolate listener failures.
      }
    }
  }

  const syncWsEndpoints = (endpoints: readonly LanEndpointDescriptor[] | undefined): void => {
    const desired = new Map<string, LanEndpointDescriptor>()
    if (endpoints) {
      for (const ep of endpoints) {
        desired.set(ep.id, ep)
      }
    }

    let changed = false
    for (const [id, entry] of wsClients) {
      const next = desired.get(id)
      const nextKey = next ? `${next.url}|${next.token}|${next.name}` : null
      if (nextKey !== entry.key) {
        router.unregisterPeer(id)
        entry.client.terminate()
        wsClients.delete(id)
        changed = true
      }
    }

    for (const [id, ep] of desired) {
      if (wsClients.has(id)) continue
      changed = true
      let record!: WsClientRecord
      try {
        const client = createLanWsClientPort({
          peerId: id,
          url: ep.url,
          token: ep.token,
          label: ep.name,
          onStatusChange(status, error) {
            if (wsClients.get(id) !== record) return
            record.status = status
            record.error = error
            notifyTelemetry()
          },
          onTelemetryChange() {
            if (wsClients.get(id) !== record) return
            notifyTelemetry()
          },
        })
        record = {
          key: `${ep.url}|${ep.token}|${ep.name}`,
          descriptor: ep,
          client,
          status: 'connecting',
        }
        wsClients.set(id, record)
        router.registerPeer(client as unknown as LanPeerPort)
        void client.connect().then(() => {
          if (wsClients.get(id) !== record) return
          record.status = 'connected'
          record.error = undefined
          router.recordPeerRecovered(id)
          notifyTelemetry()
        }).catch((err) => {
          if (wsClients.get(id) !== record) return
          record.status = 'error'
          record.error = err instanceof Error ? err.message : String(err)
          router.recordPeerFailure(id)
          notifyTelemetry()
        })
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err)
        const deadClient = createLanWsClientPort({
          peerId: id,
          url: ep.url,
          token: ep.token,
          label: ep.name,
          socketFactory: () => {
            throw new Error(msg)
          },
        })
        record = {
          key: `${ep.url}|${ep.token}|${ep.name}`,
          descriptor: ep,
          client: deadClient,
          status: 'error',
          error: msg,
        }
        wsClients.set(id, record)
      }
    }

    if (changed) notifyTelemetry()
  }

  const attachRtcPort = (
    peerId: string,
    label: string,
    cores: number,
    port: LanPortLike,
    benchmarkScore?: number,
  ): void => {
    const prev = rtcPorts.get(peerId)
    if (prev) {
      router.unregisterPeer(peerId)
      void prev.terminate()
    }
    const wrapped = createForwardedRtcPeerPort(peerId, label, cores, port, notifyTelemetry, benchmarkScore)
    rtcPorts.set(peerId, wrapped)
    router.registerPeer(wrapped)
    notifyTelemetry()
  }

  const releaseRtcPort = (peerId: string): void => {
    const prev = rtcPorts.get(peerId)
    if (!prev) return
    router.unregisterPeer(peerId)
    rtcPorts.delete(peerId)
    void prev.terminate()
    notifyTelemetry()
  }

  const hasActivePeers = (): boolean => wsClients.size > 0 || rtcPorts.size > 0

  const getRecommendedStripCount = (axisLength: number): number => {
    let healthyCores = 0
    for (const peer of router.listPeers()) {
      if (peer.healthy) healthyCores += Math.max(1, peer.cores)
    }
    const target = healthyCores > 0 ? Math.max(4, Math.min(24, healthyCores)) : 8
    return Math.max(1, Math.min(axisLength, target))
  }

  return {
    syncWsEndpoints,
    attachRtcPort,
    releaseRtcPort,
    hasActivePeers,
    getRecommendedStripCount,
    getTelemetrySnapshot,
    onTelemetryChange(listener) {
      telemetryListeners.add(listener)
      return () => {
        telemetryListeners.delete(listener)
      }
    },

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
          if (
            !hasActivePeers()
            || jobs.length < 2
            || isLocalOnlyLanKernel(kernelId)
            || jobsContainSharedArrayBuffer(jobs as readonly ComputeJob<unknown>[])
          ) {
            return await localPool.runBatch(jobs, {
              setup,
              contextKey: batchOptions?.contextKey,
            })
          }

          const calibrationKernelId = deriveCalibrationKernelId(
            kernelId,
            jobs as readonly ComputeJob<unknown>[],
          )
          const setupBytes = kernel.estimateSetupBytes
            ? kernel.estimateSetupBytes(setup)
            : estimateSetupBytes(setup)
          const jobBytes = estimateSetupBytes(jobs)
          const inputBytes = setupBytes + jobBytes
          const estimatedLocalComputeMs = router.estimateLocalComputeMs(calibrationKernelId, jobs.length)

          try {
            const outcome = await router.executeBatch({
              kernel,
              kernelId: calibrationKernelId,
              setup,
              contextKey: batchOptions?.contextKey,
              jobs,
              localPool,
              estimatedLocalComputeMs,
              inputBytes,
              jobBytes,
              outputBytes: Math.max(1024, jobs.length * 4096),
              localCores: localParallelism ?? 2,
              signal: effectiveSignal,
            })
            return outcome.results
          } finally {
            notifyTelemetry()
          }
        },
      }
    },

    async runSimulationTiledBatch<TJob extends SimulationTiledJob, TResult extends SimulationTiledResult>(
      subSetup: SimulationTiledSetup,
      jobs: readonly ComputeJob<TJob>[],
      options: {
        readonly kernel?: ComputeKernel<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult>
        readonly localPool?: ComputePool<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult> | null
        readonly localSource: ComputeWorkerSource<unknown, unknown, unknown> | null
        readonly poolOptions?: ComputePoolOptions
        readonly contextKey?: string
        readonly signal?: AbortSignal
      },
    ): Promise<readonly ComputeJobResult<TResult>[] | null> {
      if (options.signal?.aborted) {
        const abortErr = new Error('lanCluster: simulation batch aborted')
        abortErr.name = 'AbortError'
        throw abortErr
      }
      if (!hasActivePeers() || jobs.length < 2) {
        return null
      }
      const kernel = options.kernel
        ?? (getRegisteredComputeKernel('simulation:tiled') as
          | ComputeKernel<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult>
          | undefined)
      if (!kernel) {
        return null
      }

      const compositeContextKey = `${subSetup.subKernelId}::${options.contextKey ?? 'default'}`
      const setupBytes = kernel.estimateSetupBytes
        ? kernel.estimateSetupBytes(subSetup)
        : estimateSetupBytes(subSetup)
      const jobBytes = estimateSetupBytes(jobs)
      const inputBytes = setupBytes + jobBytes
      const estimatedLocalComputeMs = router.estimateLocalComputeMs(subSetup.subKernelId, jobs.length)
      const avail = options.localSource?.availableParallelism
      const localCores = typeof avail === 'number' && Number.isFinite(avail) && avail >= 1
        ? Math.max(1, Math.floor(avail) - 2)
        : 2

      try {
        const outcome = await router.executeBatch({
          kernel,
          kernelId: subSetup.subKernelId,
          setup: subSetup,
          contextKey: compositeContextKey,
          jobs: jobs as readonly ComputeJob<SimulationTiledJob>[],
          localPool: options.localPool ?? null,
          estimatedLocalComputeMs,
          inputBytes,
          jobBytes,
          outputBytes: Math.max(1024, jobs.length * 16384),
          localCores,
          signal: options.signal,
        })
        return outcome.results as readonly ComputeJobResult<TResult>[]
      } finally {
        notifyTelemetry()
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
      telemetryListeners.clear()
    },
  }
}
