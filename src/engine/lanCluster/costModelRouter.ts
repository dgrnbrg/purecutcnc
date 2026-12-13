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
 * - Hedged tail-straggler speculation ensures a disconnected or stalled remote
 *   worker never fails or stalls toolpath generation.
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
  readonly now?: () => number
}

export interface RunLanRoutedBatchResult<TResult> {
  readonly results: readonly ComputeJobResult<TResult>[]
  readonly routing: LanRoutingMetrics
}

interface InternalPeerRecord {
  readonly port: LanPeerPort<unknown, unknown, unknown>
  rttMs: number
  effectiveBandwidthBytesPerSec: number
  remoteThroughputFactor: number
  healthy: boolean
  consecutiveFailures: number
  circuitOpenUntilMs: number
  installedEpoch: number
  installedContextKey: string | null
  installedSetupRef: unknown
  meshBytesTransferred: number
  meshBytesSaved: number
  meshBlobHits: number
}

export class LanCostModelRouter {
  private readonly peers = new Map<string, InternalPeerRecord>()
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

  registerPeer(port: LanPeerPort<unknown, unknown, unknown>): void {
    const initial = port.getTelemetry()
    this.peers.set(port.peerId, {
      port,
      rttMs: initial.rttMs,
      effectiveBandwidthBytesPerSec: initial.effectiveBandwidthBytesPerSec,
      remoteThroughputFactor: initial.remoteThroughputFactor,
      healthy: initial.healthy && port.connected,
      consecutiveFailures: 0,
      circuitOpenUntilMs: 0,
      installedEpoch: -1,
      installedContextKey: null,
      installedSetupRef: null,
      meshBytesTransferred: initial.meshBytesTransferred,
      meshBytesSaved: initial.meshBytesSaved,
      meshBlobHits: initial.meshBlobHits,
    })
  }

  unregisterPeer(peerId: string): void {
    this.peers.delete(peerId)
  }

  getPeerTelemetry(peerId: string): LanPeerTelemetry | null {
    const rec = this.peers.get(peerId)
    if (!rec) return null
    const live = rec.port.getTelemetry()
    return {
      peerId: rec.port.peerId,
      label: rec.port.label,
      cores: live.cores,
      hasGpu: live.hasGpu,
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
    rec.rttMs = rec.rttMs > 0 ? (1 - alpha) * rec.rttMs + alpha * rttMs : rttMs
  }

  recordBandwidthSample(peerId: string, bytes: number, durationMs: number): void {
    const rec = this.peers.get(peerId)
    if (!rec || bytes <= 0 || durationMs <= 0) return
    const sampleBps = (bytes / durationMs) * 1000
    const alpha = this.options.ewmaAlpha ?? 0.35
    rec.effectiveBandwidthBytesPerSec = rec.effectiveBandwidthBytesPerSec > 0
      ? (1 - alpha) * rec.effectiveBandwidthBytesPerSec + alpha * sampleBps
      : sampleBps
  }

  recordComputeSample(peerId: string, estimatedLocalMs: number, actualRemoteMs: number): void {
    const rec = this.peers.get(peerId)
    if (!rec || estimatedLocalMs <= 0 || actualRemoteMs <= 0) return
    const ratio = Math.max(0.1, Math.min(32, estimatedLocalMs / actualRemoteMs))
    const alpha = this.options.ewmaAlpha ?? 0.3
    rec.remoteThroughputFactor = (1 - alpha) * rec.remoteThroughputFactor + alpha * ratio
  }

  recordPeerFailure(peerId: string): void {
    const rec = this.peers.get(peerId)
    if (!rec) return
    rec.consecutiveFailures += 1
    rec.healthy = false
    const cooldown = this.options.circuitCooldownMs ?? DEFAULT_CIRCUIT_COOLDOWN_MS
    rec.circuitOpenUntilMs = this.nowMs() + cooldown * Math.min(4, rec.consecutiveFailures)
  }

  recordPeerRecovered(peerId: string): void {
    const rec = this.peers.get(peerId)
    if (!rec) return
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

  private async runOnRemotePeer<TSetup, TJob, TResult>(
    rec: InternalPeerRecord,
    kernelId: string,
    setup: TSetup,
    contextKey: string | undefined,
    jobs: readonly ComputeJob<TJob>[],
  ): Promise<{
    readonly results: readonly ComputeJobResult<TResult>[]
    readonly meshBytesTransferred: number
    readonly meshBytesSaved: number
    readonly meshBlobHits: number
  }> {
    const port = rec.port as LanPeerPort<TSetup, TJob, TResult>
    let meshBytesTransferred = 0
    let meshBytesSaved = 0
    let meshBlobHits = 0

    const needsInstall = rec.installedEpoch < 0
      || (contextKey !== undefined ? rec.installedContextKey !== contextKey : rec.installedSetupRef !== setup)

    if (needsInstall) {
      const installEpoch = (this.epochCounter += 1)
      let outboundSetup = setup
      if (port.prepareInstall) {
        const prepared = await port.prepareInstall(setup)
        outboundSetup = prepared.preparedSetup
        meshBytesTransferred += prepared.meshBytesTransferred
        meshBytesSaved += prepared.meshBytesSaved
        meshBlobHits += prepared.meshBlobHits
        rec.meshBytesTransferred += prepared.meshBytesTransferred
        rec.meshBytesSaved += prepared.meshBytesSaved
        rec.meshBlobHits += prepared.meshBlobHits
      }
      await new Promise<void>((resolve, reject) => {
        let settled = false
        const settleErr = (err: Error): void => {
          if (settled) return
          settled = true
          reject(err)
        }
        port.onFailure(settleErr)
        port.onReply((reply) => {
          if (settled) return
          if (reply.kind === 'installed' && (reply.epoch === undefined || reply.epoch === installEpoch)) {
            settled = true
            resolve()
          } else if (reply.kind === 'error' && reply.epoch === installEpoch) {
            settled = true
            reject(new Error(reply.message))
          }
        })
        try {
          port.post(
            {
              kind: 'install',
              kernelId,
              protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
              epoch: installEpoch,
              setup: outboundSetup,
            },
            [],
          )
        } catch (err) {
          settleErr(err instanceof Error ? err : new Error(String(err)))
        }
      })
      rec.installedEpoch = installEpoch
      rec.installedContextKey = contextKey ?? null
      rec.installedSetupRef = setup
    }

    const batchId = (this.batchCounter += 1)
    const dispatchEpoch = rec.installedEpoch
    const t0 = this.nowMs()
    const results = await new Promise<readonly ComputeJobResult<TResult>[]>((resolve, reject) => {
      let settled = false
      const settleErr = (err: Error): void => {
        if (settled) return
        settled = true
        reject(err)
      }
      port.onFailure(settleErr)
      port.onReply((reply) => {
        if (settled) return
        if (reply.kind === 'result' && reply.epoch === dispatchEpoch && reply.batchId === batchId) {
          settled = true
          resolve(reply.results)
        } else if (reply.kind === 'error' && reply.epoch === dispatchEpoch && reply.batchId === batchId) {
          settled = true
          reject(new Error(reply.message))
        }
      })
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
        settleErr(err instanceof Error ? err : new Error(String(err)))
      }
    })
    const dt = Math.max(1, this.nowMs() - t0)
    this.recordRttSample(rec.port.peerId, Math.min(rec.rttMs > 0 ? rec.rttMs : dt, dt))
    this.recordPeerRecovered(rec.port.peerId)
    return { results, meshBytesTransferred, meshBytesSaved, meshBlobHits }
  }

  async executeBatch<TSetup, TJob, TResult>(
    input: RunLanRoutedBatchInput<TSetup, TJob, TResult>,
  ): Promise<RunLanRoutedBatchResult<TResult>> {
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
      const results = await this.runLocalSubset(input, jobs)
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
      const results = await this.runLocalSubset(input, jobs)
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
    }> = []

    for (const entry of plan.remotePeers) {
      const rec = this.peers.get(entry.peer.peerId)
      if (!rec) continue
      const slice = jobs.slice(cursor, cursor + entry.jobCount)
      cursor += entry.jobCount
      if (slice.length > 0) {
        for (const j of slice) pendingRemoteIndices.add(j.jobIndex)
        remoteAssignments.push({ rec, jobs: slice })
      }
    }
    const localSlice = jobs.slice(cursor)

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
          input.kernel.kernelId,
          input.setup,
          input.contextKey,
          assignment.jobs,
        )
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
        this.recordPeerFailure(assignment.rec.port.peerId)
        fallbackToLocal = true
      }
    })

    if (localSlice.length > 0) {
      const localResults = await this.runLocalSubset(input, localSlice)
      for (const item of localResults) {
        if (!collected.has(item.jobIndex)) {
          collected.set(item.jobIndex, item)
        }
      }
    }

    // Hedged straggler speculation:
    // 1. If any remote assignment fails (e.g., peer SIGKILL / socket drop),
    //    immediately wake up and hedge its uncollected jobs locally.
    // 2. Otherwise wait up to `hedgeDelayMs` (`1.5x` expected compute time)
    //    before speculatively executing remaining straggler chunks locally.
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
    await Promise.race([
      allRemoteSettled,
      anyFailureSignal,
      new Promise<void>((resolve) => {
        hedgeTimer = setTimeout(resolve, hedgeDelayMs)
        ;(hedgeTimer as unknown as { unref?: () => void }).unref?.()
      }),
    ])
    if (hedgeTimer !== null) clearTimeout(hedgeTimer)

    if (pendingRemoteIndices.size > 0) {
      const missingJobs = jobs.filter((job) => !collected.has(job.jobIndex))
      if (missingJobs.length > 0) {
        const hedgedResults = await this.runLocalSubset(input, missingJobs)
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

    // Ensure remote promises are observed so no unhandled rejection leaks.
    void allRemoteSettled.catch(() => {})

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
  }
}
