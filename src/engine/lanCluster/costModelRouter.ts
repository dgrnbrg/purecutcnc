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
 * Live bandwidth/RTT cost-model router & hedged tail-straggler scheduler
 * for LAN Compute Cluster (`LanCostModelRouter`).
 *
 * Integrates directly with Seam 1 (`ComputePool` / `ComputeKernel` /
 * `ComputeWorkerPort`) rather than creating a competing pool state machine:
 * - Break-even gate: offloads only when
 *   `T_tx_in + T_remote + T_tx_out < 0.70 * T_local`.
 * - Tracks per-peer EWMA bandwidth, RTT, and throughput factor, with circuit
 *   breaker + automatic local fallback when peer bandwidth/RTT degrades or fails.
 * - Validates remote `COMPUTE_RESULT` payloads (`jobIndex` bijectivity,
 *   `kernel.validateResult`, and finite-number coordinate/scalar sanity checks)
 *   before merging, tripping the circuit breaker and hedging locally on mismatch.
 */

import type {
  ComputeJob,
  ComputeJobResult,
  ComputeKernel,
  ComputeKernelInstance,
  ComputeWorkerPort,
} from '../computePool/protocol'
import { COMPUTE_POOL_PROTOCOL_VERSION } from '../computePool/protocol'
import type { ComputePool } from '../computePool/pool'

export interface LanPeerTelemetry {
  readonly peerId: string
  readonly label: string
  readonly cores: number
  readonly hasGpu: boolean
  readonly rttMs: number
  readonly effectiveBandwidthBytesPerSec: number
  readonly remoteThroughputFactor: number
  readonly healthy: boolean
  readonly consecutiveFailures: number
  readonly circuitOpenUntilMs: number
  readonly meshBytesTransferred: number
  readonly meshBytesSaved: number
  readonly meshBlobHits: number
}

export interface LanPeerPort<TSetup = unknown, TJob = unknown, TResult = unknown>
  extends ComputeWorkerPort<TSetup, TJob, TResult> {
  readonly peerId: string
  readonly label: string
  readonly connected: boolean
  getTelemetry(): LanPeerTelemetry
  prepareInstall?(setup: TSetup): Promise<{
    readonly preparedSetup: TSetup
    readonly meshBytesTransferred: number
    readonly meshBytesSaved: number
    readonly meshBlobHits: number
  }>
}

export interface OffloadGateInput {
  readonly estimatedLocalComputeMs: number
  readonly inputBytes: number
  readonly outputBytes: number
  readonly peer: LanPeerTelemetry
  readonly nowMs?: number
  readonly minLocalComputeMs?: number
  readonly breakEvenRatio?: number
}

export interface OffloadGateDecision {
  readonly offload: boolean
  readonly reason:
    | 'offload'
    | 'peer-unhealthy'
    | 'circuit-open'
    | 'too-small-local'
    | 'break-even-not-met'
  readonly estimatedTxInMs: number
  readonly estimatedRemoteComputeMs: number
  readonly estimatedTxOutMs: number
  readonly totalRemoteMs: number
  readonly thresholdMs: number
}

export const DEFAULT_MIN_LOCAL_COMPUTE_MS = 25
export const DEFAULT_BREAK_EVEN_RATIO = 0.7
export const DEFAULT_CIRCUIT_COOLDOWN_MS = 10_000
export const DEFAULT_HEDGE_STRAGGLER_FACTOR = 1.5

export function shouldOffloadToLan(input: OffloadGateInput): OffloadGateDecision {
  const nowMs = input.nowMs ?? Date.now()
  const minLocalMs = input.minLocalComputeMs ?? DEFAULT_MIN_LOCAL_COMPUTE_MS
  const ratio = input.breakEvenRatio ?? DEFAULT_BREAK_EVEN_RATIO
  const thresholdMs = ratio * Math.max(0, input.estimatedLocalComputeMs)
  const peer = input.peer

  if (!peer.healthy || peer.effectiveBandwidthBytesPerSec <= 0) {
    return {
      offload: false,
      reason: 'peer-unhealthy',
      estimatedTxInMs: Infinity,
      estimatedRemoteComputeMs: Infinity,
      estimatedTxOutMs: Infinity,
      totalRemoteMs: Infinity,
      thresholdMs,
    }
  }

  if (nowMs < peer.circuitOpenUntilMs) {
    return {
      offload: false,
      reason: 'circuit-open',
      estimatedTxInMs: Infinity,
      estimatedRemoteComputeMs: Infinity,
      estimatedTxOutMs: Infinity,
      totalRemoteMs: Infinity,
      thresholdMs,
    }
  }

  if (input.estimatedLocalComputeMs < minLocalMs) {
    return {
      offload: false,
      reason: 'too-small-local',
      estimatedTxInMs: 0,
      estimatedRemoteComputeMs: input.estimatedLocalComputeMs,
      estimatedTxOutMs: 0,
      totalRemoteMs: input.estimatedLocalComputeMs,
      thresholdMs,
    }
  }

  const bw = peer.effectiveBandwidthBytesPerSec
  const rtt = Math.max(0, peer.rttMs)
  const throughputFactor = Math.max(0.1, peer.remoteThroughputFactor)
  const estimatedTxInMs = (Math.max(0, input.inputBytes) / bw) * 1000 + rtt * 0.5
  const estimatedRemoteComputeMs = input.estimatedLocalComputeMs / throughputFactor
  const estimatedTxOutMs = (Math.max(0, input.outputBytes) / bw) * 1000 + rtt * 0.5
  const totalRemoteMs = estimatedTxInMs + estimatedRemoteComputeMs + estimatedTxOutMs

  return {
    offload: totalRemoteMs < thresholdMs,
    reason: totalRemoteMs < thresholdMs ? 'offload' : 'break-even-not-met',
    estimatedTxInMs,
    estimatedRemoteComputeMs,
    estimatedTxOutMs,
    totalRemoteMs,
    thresholdMs,
  }
}

export interface PeerWeightPlan<TPeer extends LanPeerTelemetry> {
  readonly remotePeers: ReadonlyArray<{ readonly peer: TPeer; readonly jobCount: number }>
  readonly localJobCount: number
}

export function planCoreWeightedDistribution<TPeer extends LanPeerTelemetry>(
  totalJobs: number,
  localCores: number,
  qualifyingPeers: readonly TPeer[],
): PeerWeightPlan<TPeer> {
  if (totalJobs <= 0 || qualifyingPeers.length === 0) {
    return { remotePeers: [], localJobCount: Math.max(0, totalJobs) }
  }
  const peerWeights = qualifyingPeers.map((peer) => ({
    peer,
    weight: Math.max(1, peer.cores * Math.max(0.25, peer.remoteThroughputFactor)),
  }))
  const totalRemoteWeight = peerWeights.reduce((acc, item) => acc + item.weight, 0)
  const localWeight = Math.max(0, localCores)
  const totalWeight = totalRemoteWeight + localWeight

  if (totalWeight <= 0) {
    return { remotePeers: [], localJobCount: totalJobs }
  }

  let assignedRemote = 0
  const remotePeers: Array<{ readonly peer: TPeer; readonly jobCount: number }> = []
  for (let i = 0; i < peerWeights.length; i += 1) {
    const item = peerWeights[i]
    const raw = Math.floor((totalJobs * item.weight) / totalWeight)
    const count = Math.max(i === 0 ? 1 : 0, Math.min(totalJobs - assignedRemote, raw))
    if (count > 0) {
      remotePeers.push({ peer: item.peer, jobCount: count })
      assignedRemote += count
    }
  }
  const localJobCount = Math.max(0, totalJobs - assignedRemote)
  return { remotePeers, localJobCount }
}

const MAX_RESULT_VALIDATION_DEPTH = 48

export function assertFiniteResultPayload(
  value: unknown,
  kernelId: string,
  propertyKey = '',
  depth = 0,
): void {
  if (depth > MAX_RESULT_VALIDATION_DEPTH) {
    throw new Error(`lanCluster: remote result exceeds max validation depth (${MAX_RESULT_VALIDATION_DEPTH})`)
  }
  if (value === null || value === undefined) return
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      throw new Error(`lanCluster: remote result contains non-finite number (${value})`)
    }
    return
  }
  if (typeof value !== 'object') return

  if (value instanceof Float32Array || value instanceof Float64Array) {
    const allowNegInfSentinel = kernelId === 'surface:rest-plan-drops' && propertyKey === 'cutZs'
    for (let i = 0; i < value.length; i += 1) {
      const n = value[i]
      if (Number.isNaN(n)) {
        throw new Error(`lanCluster: remote result typed array contains NaN at index ${i}`)
      }
      if (!Number.isFinite(n) && !(allowNegInfSentinel && n === Number.NEGATIVE_INFINITY)) {
        throw new Error(`lanCluster: remote result typed array contains non-finite value at index ${i}`)
      }
    }
    return
  }
  if (ArrayBuffer.isView(value) || value instanceof ArrayBuffer) return

  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      assertFiniteResultPayload(value[i], kernelId, propertyKey, depth + 1)
    }
    return
  }

  for (const [key, prop] of Object.entries(value as Record<string, unknown>)) {
    assertFiniteResultPayload(prop, kernelId, key, depth + 1)
  }
}

export function validateRemoteComputeResults<TSetup, TJob, TResult>(
  kernel: ComputeKernel<TSetup, TJob, TResult>,
  expectedJobs: readonly ComputeJob<TJob>[],
  results: readonly ComputeJobResult<TResult>[],
  setup?: TSetup,
): void {
  if (!Array.isArray(results) || results.length !== expectedJobs.length) {
    throw new Error(
      `lanCluster: remote result count mismatch (expected ${expectedJobs.length}, got ${Array.isArray(results) ? results.length : 'non-array'})`,
    )
  }
  const expectedByIndex = new Map<number, ComputeJob<TJob>>()
  for (let i = 0; i < expectedJobs.length; i += 1) {
    expectedByIndex.set(expectedJobs[i].jobIndex, expectedJobs[i])
  }
  const seenIndices = new Set<number>()
  for (let i = 0; i < results.length; i += 1) {
    const item = results[i]
    if (
      item === null
      || typeof item !== 'object'
      || typeof item.jobIndex !== 'number'
      || !Number.isInteger(item.jobIndex)
    ) {
      throw new Error('lanCluster: malformed remote ComputeJobResult item')
    }
    const expectedJob = expectedByIndex.get(item.jobIndex)
    if (expectedJob === undefined) {
      throw new Error(`lanCluster: unassigned remote result jobIndex ${item.jobIndex}`)
    }
    if (seenIndices.has(item.jobIndex)) {
      throw new Error(`lanCluster: duplicate remote result jobIndex ${item.jobIndex}`)
    }
    seenIndices.add(item.jobIndex)

    assertFiniteResultPayload(item.payload, kernel.kernelId)
    if (kernel.validateResult) {
      const validateFn = kernel.validateResult as (
        result: ComputeJobResult<TResult>,
        expectedJob: ComputeJob<TJob>,
        setup?: TSetup,
      ) => boolean
      if (validateFn(item, expectedJob, setup) !== true) {
        throw new Error(`lanCluster: kernel ${kernel.kernelId} rejected result for jobIndex ${item.jobIndex}`)
      }
    }
  }
  if (seenIndices.size !== expectedByIndex.size) {
    throw new Error(
      `lanCluster: missing remote jobIndex results (${seenIndices.size}/${expectedByIndex.size})`,
    )
  }
}

export interface LanRoutingMetrics {
  readonly totalJobs: number
  readonly remoteDispatched: number
  readonly remoteCompleted: number
  readonly localDispatched: number
  readonly hedgedCompleted: number
  readonly meshBytesTransferred: number
  readonly meshBytesSaved: number
  readonly meshBlobHits: number
  readonly fallbackToLocal: boolean
}

export interface RunLanRoutedBatchInput<TSetup, TJob, TResult> {
  readonly kernel: ComputeKernel<TSetup, TJob, TResult>
  readonly setup: TSetup
  readonly contextKey?: string
  readonly jobs: readonly ComputeJob<TJob>[]
  readonly localPool?: ComputePool<TSetup, TJob, TResult> | null
  readonly createLocalInstance?: (setup: TSetup) => ComputeKernelInstance<TJob, TResult>
  readonly estimatedLocalComputeMs: number
  readonly inputBytes: number
  readonly outputBytes: number
  readonly localCores?: number
  readonly minLocalComputeMs?: number
  readonly minHedgeDelayMs?: number
  readonly signal?: AbortSignal
  readonly now?: () => number
}

export interface RunLanRoutedBatchResult<TResult> {
  readonly results: readonly ComputeJobResult<TResult>[]
  readonly routing: LanRoutingMetrics
}

function makeAbortError(message = 'lanCluster: batch aborted'): Error {
  const err = new Error(message)
  err.name = 'AbortError'
  return err
}

interface Waiter<T> {
  readonly resolve: (value: T) => void
  readonly reject: (err: Error) => void
  readonly cleanup: () => void
}

interface InternalPeerRecord {
  readonly port: LanPeerPort<unknown, unknown, unknown>
  cores: number
  hasGpu: boolean
  rttMs: number
  effectiveBandwidthBytesPerSec: number
  remoteThroughputFactor: number
  lastLiveCores: number
  lastLiveRemoteThroughputFactor: number
  hasMeasuredRtt: boolean
  hasMeasuredBandwidth: boolean
  hasMeasuredCompute: boolean
  healthy: boolean
  consecutiveFailures: number
  circuitOpenUntilMs: number
  installedEpoch: number
  installedKernelId: string | null
  installedContextKey: string | null
  installedSetupRef: unknown
  meshBytesTransferred: number
  meshBytesSaved: number
  meshBlobHits: number
  readonly installWaiters: Map<number, Waiter<void>>
  readonly batchWaiters: Map<string, Waiter<readonly ComputeJobResult<unknown>[]>>
}

export class LanCostModelRouter {
  private readonly peers = new Map<string, InternalPeerRecord>()
  private readonly activeBatches = new Set<AbortController>()
  private readonly options: {
    readonly circuitCooldownMs?: number
    readonly minLocalComputeMs?: number
    readonly ewmaAlpha?: number
    readonly now?: () => number
  }
  private epochCounter = 1
  private batchCounter = 1

  constructor(
    options: {
      readonly circuitCooldownMs?: number
      readonly minLocalComputeMs?: number
      readonly ewmaAlpha?: number
      readonly now?: () => number
    } = {},
  ) {
    this.options = options
  }

  private nowMs(): number {
    return this.options.now ? this.options.now() : Date.now()
  }

  private failAllWaiters(rec: InternalPeerRecord, err: Error): void {
    const installs = Array.from(rec.installWaiters.values())
    rec.installWaiters.clear()
    for (const waiter of installs) {
      waiter.cleanup()
      waiter.reject(err)
    }
    const batches = Array.from(rec.batchWaiters.values())
    rec.batchWaiters.clear()
    for (const waiter of batches) {
      waiter.cleanup()
      waiter.reject(err)
    }
  }

  abortActiveBatches(): void {
    for (const controller of this.activeBatches) {
      controller.abort(makeAbortError())
    }
  }

  resetInstalledContexts(): void {
    for (const rec of this.peers.values()) {
      rec.installedEpoch = -1
      rec.installedKernelId = null
      rec.installedContextKey = null
      rec.installedSetupRef = null
    }
  }

  registerPeer(port: LanPeerPort<unknown, unknown, unknown>): void {
    const prev = this.peers.get(port.peerId)
    if (prev) {
      this.failAllWaiters(prev, new Error(`lanCluster: peer ${port.peerId} replaced`))
    }
    const initial = port.getTelemetry()
    const rec: InternalPeerRecord = {
      port,
      cores: initial.cores,
      hasGpu: initial.hasGpu,
      rttMs: initial.rttMs,
      effectiveBandwidthBytesPerSec: initial.effectiveBandwidthBytesPerSec,
      remoteThroughputFactor: initial.remoteThroughputFactor,
      lastLiveCores: initial.cores,
      lastLiveRemoteThroughputFactor: initial.remoteThroughputFactor,
      hasMeasuredRtt: false,
      hasMeasuredBandwidth: false,
      hasMeasuredCompute: false,
      healthy: initial.healthy && port.connected,
      consecutiveFailures: 0,
      circuitOpenUntilMs: 0,
      installedEpoch: -1,
      installedKernelId: null,
      installedContextKey: null,
      installedSetupRef: null,
      meshBytesTransferred: initial.meshBytesTransferred,
      meshBytesSaved: initial.meshBytesSaved,
      meshBlobHits: initial.meshBlobHits,
      installWaiters: new Map(),
      batchWaiters: new Map(),
    }
    this.peers.set(port.peerId, rec)

    port.onReply((reply) => {
      if (this.peers.get(port.peerId) !== rec) return
      if (reply.kind === 'ready') {
        if (rec.consecutiveFailures === 0 && this.nowMs() >= rec.circuitOpenUntilMs) {
          this.recordPeerRecovered(port.peerId)
        }
        return
      }
      if (reply.kind === 'installed') {
        if (reply.epoch !== undefined) {
          const waiter = rec.installWaiters.get(reply.epoch)
          if (waiter) {
            rec.installWaiters.delete(reply.epoch)
            waiter.cleanup()
            waiter.resolve()
          }
        } else if (rec.installWaiters.size === 1) {
          const first = rec.installWaiters.entries().next().value
          if (first) {
            rec.installWaiters.delete(first[0])
            first[1].cleanup()
            first[1].resolve()
          }
        }
        return
      }
      if (reply.kind === 'result') {
        const key = `${reply.epoch}:${reply.batchId}`
        const waiter = rec.batchWaiters.get(key)
        if (waiter) {
          rec.batchWaiters.delete(key)
          waiter.cleanup()
          waiter.resolve(reply.results)
        }
        return
      }
      if (reply.kind === 'error') {
        if (reply.batchId !== undefined && reply.epoch !== undefined) {
          const key = `${reply.epoch}:${reply.batchId}`
          const bWaiter = rec.batchWaiters.get(key)
          if (bWaiter) {
            rec.batchWaiters.delete(key)
            bWaiter.cleanup()
            bWaiter.reject(new Error(reply.message))
            return
          }
        }
        if (reply.epoch !== undefined) {
          const iWaiter = rec.installWaiters.get(reply.epoch)
          if (iWaiter) {
            rec.installWaiters.delete(reply.epoch)
            iWaiter.cleanup()
            iWaiter.reject(new Error(reply.message))
          }
        }
      }
    })

    port.onFailure((err) => {
      if (this.peers.get(port.peerId) !== rec) return
      this.recordPeerFailure(port.peerId)
      this.failAllWaiters(rec, err)
    })
  }

  unregisterPeer(peerId: string): void {
    const rec = this.peers.get(peerId)
    if (!rec) return
    this.failAllWaiters(rec, new Error(`lanCluster: peer ${peerId} unregistered`))
    this.peers.delete(peerId)
  }

  private syncFromLiveTelemetry(rec: InternalPeerRecord): LanPeerTelemetry {
    const live = rec.port.getTelemetry()
    rec.cores = live.cores
    rec.hasGpu = live.hasGpu
    if (!rec.hasMeasuredRtt) {
      rec.rttMs = live.rttMs
    }
    if (!rec.hasMeasuredBandwidth) {
      rec.effectiveBandwidthBytesPerSec = live.effectiveBandwidthBytesPerSec
    }
    if (
      !rec.hasMeasuredCompute
      || live.cores !== rec.lastLiveCores
      || live.remoteThroughputFactor !== rec.lastLiveRemoteThroughputFactor
    ) {
      rec.remoteThroughputFactor = live.remoteThroughputFactor
      rec.lastLiveCores = live.cores
      rec.lastLiveRemoteThroughputFactor = live.remoteThroughputFactor
    }
    rec.meshBytesTransferred = Math.max(rec.meshBytesTransferred, live.meshBytesTransferred)
    rec.meshBytesSaved = Math.max(rec.meshBytesSaved, live.meshBytesSaved)
    rec.meshBlobHits = Math.max(rec.meshBlobHits, live.meshBlobHits)
    return live
  }

  getPeerTelemetry(peerId: string): LanPeerTelemetry | null {
    const rec = this.peers.get(peerId)
    if (!rec) return null
    this.syncFromLiveTelemetry(rec)
    return {
      peerId: rec.port.peerId,
      label: rec.port.label,
      cores: rec.cores,
      hasGpu: rec.hasGpu,
      rttMs: rec.rttMs,
      effectiveBandwidthBytesPerSec: rec.effectiveBandwidthBytesPerSec,
      remoteThroughputFactor: rec.remoteThroughputFactor,
      healthy: rec.healthy && rec.port.connected,
      consecutiveFailures: rec.consecutiveFailures,
      circuitOpenUntilMs: rec.circuitOpenUntilMs,
      meshBytesTransferred: rec.meshBytesTransferred,
      meshBytesSaved: rec.meshBytesSaved,
      meshBlobHits: rec.meshBlobHits,
    }
  }

  listPeers(): readonly LanPeerTelemetry[] {
    const out: LanPeerTelemetry[] = []
    for (const peerId of this.peers.keys()) {
      const telemetry = this.getPeerTelemetry(peerId)
      if (telemetry) out.push(telemetry)
    }
    return out
  }

  recordRttSample(peerId: string, rttMs: number): void {
    const rec = this.peers.get(peerId)
    if (!rec || !Number.isFinite(rttMs) || rttMs < 0) return
    const alpha = this.options.ewmaAlpha ?? 0.35
    rec.hasMeasuredRtt = true
    rec.rttMs = rec.rttMs > 0 ? (1 - alpha) * rec.rttMs + alpha * rttMs : rttMs
  }

  recordBandwidthSample(peerId: string, bytes: number, durationMs: number): void {
    const rec = this.peers.get(peerId)
    if (!rec || bytes <= 0 || durationMs <= 0) return
    const sampleBps = (bytes / durationMs) * 1000
    const alpha = this.options.ewmaAlpha ?? 0.35
    rec.hasMeasuredBandwidth = true
    rec.effectiveBandwidthBytesPerSec = rec.effectiveBandwidthBytesPerSec > 0
      ? (1 - alpha) * rec.effectiveBandwidthBytesPerSec + alpha * sampleBps
      : sampleBps
  }

  recordComputeSample(peerId: string, estimatedLocalMs: number, actualRemoteMs: number): void {
    const rec = this.peers.get(peerId)
    if (!rec || estimatedLocalMs <= 0 || actualRemoteMs <= 0) return
    const ratio = Math.max(0.1, Math.min(32, estimatedLocalMs / actualRemoteMs))
    const alpha = this.options.ewmaAlpha ?? 0.3
    rec.hasMeasuredCompute = true
    rec.remoteThroughputFactor = (1 - alpha) * rec.remoteThroughputFactor + alpha * ratio
  }

  recordPeerFailure(peerId: string): void {
    const rec = this.peers.get(peerId)
    if (!rec) return
    rec.consecutiveFailures += 1
    rec.healthy = false
    rec.installedEpoch = -1
    rec.installedKernelId = null
    rec.installedContextKey = null
    rec.installedSetupRef = null
    const cooldown = this.options.circuitCooldownMs ?? DEFAULT_CIRCUIT_COOLDOWN_MS
    rec.circuitOpenUntilMs = this.nowMs() + cooldown * Math.min(4, rec.consecutiveFailures)
  }

  recordPeerRecovered(peerId: string): void {
    const rec = this.peers.get(peerId)
    if (!rec) return
    this.syncFromLiveTelemetry(rec)
    rec.consecutiveFailures = 0
    rec.healthy = rec.port.connected
    rec.circuitOpenUntilMs = 0
  }

  private async runLocalSubset<TSetup, TJob, TResult>(
    input: RunLanRoutedBatchInput<TSetup, TJob, TResult>,
    subset: readonly ComputeJob<TJob>[],
  ): Promise<readonly ComputeJobResult<TResult>[]> {
    if (subset.length === 0) return []
    if (input.localPool) {
      return await input.localPool.runBatch(subset, {
        setup: input.setup,
        contextKey: input.contextKey,
      })
    }
    const factory = input.createLocalInstance ?? ((s: TSetup) => input.kernel.create(s))
    const instance = factory(input.setup)
    try {
      return instance.run(subset)
    } finally {
      instance.dispose?.()
    }
  }

  private async runLocalSubsetWithAbort<TSetup, TJob, TResult>(
    input: RunLanRoutedBatchInput<TSetup, TJob, TResult>,
    subset: readonly ComputeJob<TJob>[],
    signal: AbortSignal,
  ): Promise<readonly ComputeJobResult<TResult>[]> {
    if (signal.aborted) throw makeAbortError()
    if (subset.length === 0) return []
    let onAbort: (() => void) | null = null
    const localPromise = this.runLocalSubset(input, subset)
    void localPromise.catch(() => {})
    try {
      return await Promise.race([
        localPromise,
        new Promise<never>((_, reject) => {
          if (signal.aborted) {
            reject(makeAbortError())
            return
          }
          onAbort = () => reject(makeAbortError())
          signal.addEventListener('abort', onAbort, { once: true })
        }),
      ])
    } finally {
      if (onAbort !== null) {
        signal.removeEventListener('abort', onAbort)
        onAbort = null
      }
    }
  }

  private async runOnRemotePeer<TSetup, TJob, TResult>(
    rec: InternalPeerRecord,
    kernel: ComputeKernel<TSetup, TJob, TResult>,
    setup: TSetup,
    contextKey: string | undefined,
    jobs: readonly ComputeJob<TJob>[],
    signal: AbortSignal,
  ): Promise<{
    readonly results: readonly ComputeJobResult<TResult>[]
    readonly meshBytesTransferred: number
    readonly meshBytesSaved: number
    readonly meshBlobHits: number
  }> {
    if (signal.aborted) throw makeAbortError()
    const port = rec.port as LanPeerPort<TSetup, TJob, TResult>
    let meshBytesTransferred = 0
    let meshBytesSaved = 0
    let meshBlobHits = 0

    const needsInstall = rec.installedEpoch < 0
      || rec.installedKernelId !== kernel.kernelId
      || (contextKey !== undefined
        ? rec.installedContextKey !== contextKey || rec.installedSetupRef !== setup
        : rec.installedContextKey !== null || rec.installedSetupRef !== setup)

    if (needsInstall) {
      const installEpoch = (this.epochCounter += 1)
      let outboundSetup = setup
      if (port.prepareInstall) {
        const prepared = await port.prepareInstall(setup)
        if (signal.aborted) throw makeAbortError()
        outboundSetup = prepared.preparedSetup
        meshBytesTransferred += prepared.meshBytesTransferred
        meshBytesSaved += prepared.meshBytesSaved
        meshBlobHits += prepared.meshBlobHits
        rec.meshBytesTransferred += prepared.meshBytesTransferred
        rec.meshBytesSaved += prepared.meshBytesSaved
        rec.meshBlobHits += prepared.meshBlobHits
      }
      await new Promise<void>((resolve, reject) => {
        if (signal.aborted) {
          reject(makeAbortError())
          return
        }
        let settled = false
        const onAbort = (): void => {
          if (settled) return
          settled = true
          rec.installWaiters.delete(installEpoch)
          reject(makeAbortError())
        }
        const cleanup = (): void => {
          signal.removeEventListener('abort', onAbort)
        }
        rec.installWaiters.set(installEpoch, {
          resolve: () => {
            if (settled) return
            settled = true
            cleanup()
            resolve()
          },
          reject: (err) => {
            if (settled) return
            settled = true
            cleanup()
            reject(err)
          },
          cleanup,
        })
        signal.addEventListener('abort', onAbort, { once: true })
        try {
          port.post(
            {
              kind: 'install',
              kernelId: kernel.kernelId,
              protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
              epoch: installEpoch,
              setup: outboundSetup,
            },
            [],
          )
        } catch (err) {
          const waiter = rec.installWaiters.get(installEpoch)
          rec.installWaiters.delete(installEpoch)
          waiter?.cleanup()
          if (!settled) {
            settled = true
            reject(err instanceof Error ? err : new Error(String(err)))
          }
        }
      })
      rec.installedEpoch = installEpoch
      rec.installedKernelId = kernel.kernelId
      rec.installedContextKey = contextKey ?? null
      rec.installedSetupRef = setup
    }

    if (signal.aborted) throw makeAbortError()

    const batchId = (this.batchCounter += 1)
    const dispatchEpoch = rec.installedEpoch
    const waiterKey = `${dispatchEpoch}:${batchId}`
    const t0 = this.nowMs()
    const results = await new Promise<readonly ComputeJobResult<TResult>[]>((resolve, reject) => {
      if (signal.aborted) {
        reject(makeAbortError())
        return
      }
      let settled = false
      const onAbort = (): void => {
        if (settled) return
        settled = true
        rec.batchWaiters.delete(waiterKey)
        reject(makeAbortError())
      }
      const cleanup = (): void => {
        signal.removeEventListener('abort', onAbort)
      }
      rec.batchWaiters.set(waiterKey, {
        resolve: (rawResults) => {
          if (settled) return
          settled = true
          cleanup()
          resolve(rawResults as readonly ComputeJobResult<TResult>[])
        },
        reject: (err) => {
          if (settled) return
          settled = true
          cleanup()
          reject(err)
        },
        cleanup,
      })
      signal.addEventListener('abort', onAbort, { once: true })
      try {
        port.post(
          {
            kind: 'batch',
            epoch: dispatchEpoch,
            batchId,
            jobs,
          },
          [],
        )
      } catch (err) {
        const waiter = rec.batchWaiters.get(waiterKey)
        rec.batchWaiters.delete(waiterKey)
        waiter?.cleanup()
        if (!settled) {
          settled = true
          reject(err instanceof Error ? err : new Error(String(err)))
        }
      }
    })

    // Validate bijectivity, kernel invariants, and finite coordinates BEFORE
    // trusting the remote results or recording peer recovery.
    validateRemoteComputeResults(kernel, jobs, results, setup)

    const dt = Math.max(1, this.nowMs() - t0)
    this.recordRttSample(rec.port.peerId, Math.min(rec.rttMs > 0 ? rec.rttMs : dt, dt))
    this.recordPeerRecovered(rec.port.peerId)
    return { results, meshBytesTransferred, meshBytesSaved, meshBlobHits }
  }

  async executeBatch<TSetup, TJob, TResult>(
    input: RunLanRoutedBatchInput<TSetup, TJob, TResult>,
  ): Promise<RunLanRoutedBatchResult<TResult>> {
    if (input.signal?.aborted) {
      throw makeAbortError()
    }
    const jobs = input.jobs
    if (jobs.length === 0) {
      return {
        results: [],
        routing: {
          totalJobs: 0,
          remoteDispatched: 0,
          remoteCompleted: 0,
          localDispatched: 0,
          hedgedCompleted: 0,
          meshBytesTransferred: 0,
          meshBytesSaved: 0,
          meshBlobHits: 0,
          fallbackToLocal: false,
        },
      }
    }

    const batchAbort = new AbortController()
    this.activeBatches.add(batchAbort)
    const onExternalAbort = (): void => {
      batchAbort.abort(makeAbortError())
    }
    if (input.signal) {
      input.signal.addEventListener('abort', onExternalAbort, { once: true })
    }

    try {
      const nowMs = this.nowMs()
      const minLocalMs = input.minLocalComputeMs ?? this.options.minLocalComputeMs ?? DEFAULT_MIN_LOCAL_COMPUTE_MS
      const qualifyingPeers: LanPeerTelemetry[] = []
      for (const peerId of this.peers.keys()) {
        const telemetry = this.getPeerTelemetry(peerId)
        if (!telemetry) continue
        const gate = shouldOffloadToLan({
          estimatedLocalComputeMs: input.estimatedLocalComputeMs,
          inputBytes: input.inputBytes,
          outputBytes: input.outputBytes,
          peer: telemetry,
          nowMs,
          minLocalComputeMs: minLocalMs,
        })
        if (gate.offload) qualifyingPeers.push(telemetry)
      }

      if (qualifyingPeers.length === 0) {
        const results = await this.runLocalSubsetWithAbort(input, jobs, batchAbort.signal)
        return {
          results,
          routing: {
            totalJobs: jobs.length,
            remoteDispatched: 0,
            remoteCompleted: 0,
            localDispatched: jobs.length,
            hedgedCompleted: 0,
            meshBytesTransferred: 0,
            meshBytesSaved: 0,
            meshBlobHits: 0,
            fallbackToLocal: false,
          },
        }
      }

      const localCores = input.localCores ?? 2
      const plan = planCoreWeightedDistribution(jobs.length, localCores, qualifyingPeers)
      if (plan.remotePeers.length === 0) {
        const results = await this.runLocalSubsetWithAbort(input, jobs, batchAbort.signal)
        return {
          results,
          routing: {
            totalJobs: jobs.length,
            remoteDispatched: 0,
            remoteCompleted: 0,
            localDispatched: jobs.length,
            hedgedCompleted: 0,
            meshBytesTransferred: 0,
            meshBytesSaved: 0,
            meshBlobHits: 0,
            fallbackToLocal: false,
          },
        }
      }

      const collected = new Map<number, ComputeJobResult<TResult>>()
      const pendingRemoteIndices = new Set<number>()
      let cursor = 0
      const remoteAssignments: Array<{
        readonly rec: InternalPeerRecord
        readonly jobs: ComputeJob<TJob>[]
        readonly abortController: AbortController
        timedOutByHedge: boolean
      }> = []

      for (const entry of plan.remotePeers) {
        const rec = this.peers.get(entry.peer.peerId)
        if (!rec) continue
        const slice = jobs.slice(cursor, cursor + entry.jobCount)
        cursor += entry.jobCount
        if (slice.length > 0) {
          for (const j of slice) pendingRemoteIndices.add(j.jobIndex)
          remoteAssignments.push({
            rec,
            jobs: slice,
            abortController: new AbortController(),
            timedOutByHedge: false,
          })
        }
      }
      const localSlice = jobs.slice(cursor)

      const forwardAbort = (): void => {
        for (const assignment of remoteAssignments) {
          assignment.abortController.abort(makeAbortError())
        }
      }
      batchAbort.signal.addEventListener('abort', forwardAbort, { once: true })

      const remoteDispatched = pendingRemoteIndices.size
      let remoteCompleted = 0
      let hedgedCompleted = 0
      let meshBytesTransferred = 0
      let meshBytesSaved = 0
      let meshBlobHits = 0
      let fallbackToLocal = false

      const remotePromises = remoteAssignments.map(async (assignment) => {
        const tStart = this.nowMs()
        try {
          const res = await this.runOnRemotePeer<TSetup, TJob, TResult>(
            assignment.rec,
            input.kernel,
            input.setup,
            input.contextKey,
            assignment.jobs,
            assignment.abortController.signal,
          )
          if (batchAbort.signal.aborted || assignment.timedOutByHedge) return
          meshBytesTransferred += res.meshBytesTransferred
          meshBytesSaved += res.meshBytesSaved
          meshBlobHits += res.meshBlobHits
          const elapsed = Math.max(1, this.nowMs() - tStart)
          const shareEstMs = (input.estimatedLocalComputeMs * assignment.jobs.length) / jobs.length
          this.recordComputeSample(assignment.rec.port.peerId, shareEstMs, elapsed)
          for (const item of res.results) {
            if (!collected.has(item.jobIndex)) {
              collected.set(item.jobIndex, item)
              pendingRemoteIndices.delete(item.jobIndex)
              remoteCompleted += 1
            }
          }
        } catch {
          if (!assignment.timedOutByHedge && !batchAbort.signal.aborted) {
            this.recordPeerFailure(assignment.rec.port.peerId)
            fallbackToLocal = true
          }
        }
      })

      const localPromise = localSlice.length > 0
        ? this.runLocalSubsetWithAbort(input, localSlice, batchAbort.signal).then((localResults) => {
            for (const item of localResults) {
              if (!collected.has(item.jobIndex)) {
                collected.set(item.jobIndex, item)
              }
            }
          })
        : Promise.resolve()

      const defaultHedgeMs = Math.max(250, Math.round(input.estimatedLocalComputeMs * DEFAULT_HEDGE_STRAGGLER_FACTOR))
      const hedgeDelayMs = input.minHedgeDelayMs ?? defaultHedgeMs
      let hedgeTimer: ReturnType<typeof setTimeout> | null = null
      let wakeOnFailure!: () => void
      const anyFailureSignal = new Promise<void>((resolve) => {
        wakeOnFailure = resolve
      })
      const trackedRemotePromises = remotePromises.map(async (p, idx) => {
        await p
        if (remoteAssignments[idx].jobs.some((j) => pendingRemoteIndices.has(j.jobIndex))) {
          wakeOnFailure()
        }
      })
      const allRemoteSettled = Promise.all(trackedRemotePromises)
      let hedgeTimedOut = false
      let abortRaceListener: (() => void) | null = null

      try {
        const raceOutcome = await Promise.race([
          allRemoteSettled.then(() => 'settled' as const),
          anyFailureSignal.then(() => 'failed' as const),
          new Promise<'timeout'>((resolve) => {
            hedgeTimer = setTimeout(() => {
              hedgeTimedOut = true
              resolve('timeout')
            }, hedgeDelayMs)
          }),
          new Promise<'aborted'>((resolve) => {
            if (batchAbort.signal.aborted) {
              resolve('aborted')
              return
            }
            abortRaceListener = () => resolve('aborted')
            batchAbort.signal.addEventListener('abort', abortRaceListener, { once: true })
          }),
        ])

        if (raceOutcome === 'aborted' || batchAbort.signal.aborted) {
          forwardAbort()
          throw makeAbortError()
        }

        if (hedgeTimedOut && pendingRemoteIndices.size > 0) {
          for (const assignment of remoteAssignments) {
            if (assignment.jobs.some((j) => pendingRemoteIndices.has(j.jobIndex))) {
              assignment.timedOutByHedge = true
              this.recordPeerFailure(assignment.rec.port.peerId)
              assignment.abortController.abort(new Error('lanCluster: remote peer timed out (hedged)'))
            }
          }
          fallbackToLocal = true
        }
      } finally {
        if (hedgeTimer !== null) {
          clearTimeout(hedgeTimer)
          hedgeTimer = null
        }
        if (abortRaceListener !== null) {
          batchAbort.signal.removeEventListener('abort', abortRaceListener)
          abortRaceListener = null
        }
      }

      await localPromise
      if (batchAbort.signal.aborted) {
        throw makeAbortError()
      }

      if (pendingRemoteIndices.size > 0) {
        const missingJobs = jobs.filter((job) => !collected.has(job.jobIndex))
        if (missingJobs.length > 0) {
          const hedgedResults = await this.runLocalSubsetWithAbort(input, missingJobs, batchAbort.signal)
          for (const item of hedgedResults) {
            if (!collected.has(item.jobIndex)) {
              collected.set(item.jobIndex, item)
              pendingRemoteIndices.delete(item.jobIndex)
              hedgedCompleted += 1
            }
          }
          fallbackToLocal = true
        }
      }

      void allRemoteSettled.catch(() => {})
      batchAbort.signal.removeEventListener('abort', forwardAbort)

      const ordered: ComputeJobResult<TResult>[] = new Array(jobs.length)
      for (let i = 0; i < jobs.length; i += 1) {
        const item = collected.get(jobs[i].jobIndex)
        if (!item) {
          throw new Error(`lanCluster: missing routed result for jobIndex ${jobs[i].jobIndex}`)
        }
        ordered[i] = item
      }

      return {
        results: ordered,
        routing: {
          totalJobs: jobs.length,
          remoteDispatched,
          remoteCompleted,
          localDispatched: localSlice.length,
          hedgedCompleted,
          meshBytesTransferred,
          meshBytesSaved,
          meshBlobHits,
          fallbackToLocal,
        },
      }
    } finally {
      this.activeBatches.delete(batchAbort)
      if (input.signal) {
        input.signal.removeEventListener('abort', onExternalAbort)
      }
    }
  }
}
