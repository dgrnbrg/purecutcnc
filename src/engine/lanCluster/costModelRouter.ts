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
import { COMPUTE_POOL_PROTOCOL_VERSION, estimateSetupBytes } from '../computePool/protocol'
import type { ComputePool } from '../computePool/pool'
import { measureLanCpuBenchmarkScore } from './protocol'

const LAN_SAFE_BATCH_JOB_BYTES = 12 * 1024 * 1024
const LAN_MAX_SINGLE_JOB_WIRE_BYTES = 24 * 1024 * 1024

function estimateJobPayloadWireBytes(payload: unknown): number {
  let bytes = estimateSetupBytes(payload)
  if (bytes === 0 && payload !== null && typeof payload === 'object' && !Array.isArray(payload)) {
    const rec = payload as Record<string, unknown>
    if (Array.isArray(rec.runs)) {
      let runPts = 0
      for (let i = 0; i < rec.runs.length; i += 1) {
        const r = rec.runs[i]
        if (Array.isArray(r)) runPts += r.length
      }
      bytes += rec.runs.length * 4 + runPts * 32
    }
  }
  return bytes + 256
}

export interface LanPeerTelemetry {
  readonly peerId: string
  readonly label: string
  readonly cores: number
  readonly hasGpu: boolean
  readonly rttMs: number
  readonly effectiveBandwidthBytesPerSec: number
  readonly remoteThroughputFactor: number
  readonly benchmarkScore?: number
  readonly healthy: boolean
  readonly consecutiveFailures: number
  readonly circuitOpenUntilMs: number
  readonly meshBytesTransferred: number
  readonly meshBytesSaved: number
  readonly meshBlobHits: number
}

export interface LanWireInputBreakdown {
  readonly inlineBytes: number
  readonly uncachedBlobBytes: number
  readonly totalBlobBytes?: number
}

export interface LanPeerPort<TSetup = unknown, TJob = unknown, TResult = unknown>
  extends ComputeWorkerPort<TSetup, TJob, TResult> {
  readonly peerId: string
  readonly label: string
  readonly connected: boolean
  getTelemetry(): LanPeerTelemetry
  estimateWireInputBytes?(setup: TSetup): Promise<number> | number
  estimateWireInputBreakdown?(setup: TSetup): Promise<LanWireInputBreakdown> | LanWireInputBreakdown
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
  readonly kernelId?: string
  readonly wireInputBytes?: number
  readonly localCores?: number
  readonly calibratedTotalSpeedup?: number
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
export const DEFAULT_COLD_HEDGE_DELAY_MS = 15_000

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
  const localCores = Math.max(1, input.localCores ?? 2)
  const perCoreFactor = Math.max(0.1, Math.min(32, peer.remoteThroughputFactor))
  const totalSpeedup = input.calibratedTotalSpeedup !== undefined
    ? Math.max(0.05, Math.min(64, input.calibratedTotalSpeedup))
    : (Math.max(1, peer.cores) / localCores) * perCoreFactor
  const effectiveInputBytes = Math.max(0, input.wireInputBytes ?? input.inputBytes)
  const estimatedTxInMs = (effectiveInputBytes / bw) * 1000 + rtt * 0.5
  const estimatedRemoteComputeMs = input.estimatedLocalComputeMs / totalSpeedup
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

/**
 * Kernels that write directly into coordinator `SharedArrayBuffer` memory (or
 * return non-finite `-Infinity` grid sentinels) and must never be dispatched
 * to remote LAN peers.
 */
const LOCAL_ONLY_LAN_KERNELS = new Set<string>(['surface:heightmap-bands'])

export function isLocalOnlyLanKernel(kernelId: string): boolean {
  const baseId = kernelId.indexOf('::') >= 0 ? kernelId.slice(0, kernelId.indexOf('::')) : kernelId
  return LOCAL_ONLY_LAN_KERNELS.has(kernelId) || LOCAL_ONLY_LAN_KERNELS.has(baseId)
}

function valueContainsSharedArrayBuffer(value: unknown, depth = 0): boolean {
  if (typeof SharedArrayBuffer !== 'function' || value === null || value === undefined || depth > 4) {
    return false
  }
  if (value instanceof SharedArrayBuffer) return true
  if (ArrayBuffer.isView(value)) {
    return value.buffer instanceof SharedArrayBuffer
  }
  if (typeof value !== 'object') return false
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      if (valueContainsSharedArrayBuffer(value[i], depth + 1)) return true
    }
    return false
  }
  for (const prop of Object.values(value as Record<string, unknown>)) {
    if (valueContainsSharedArrayBuffer(prop, depth + 1)) return true
  }
  return false
}

export function jobsContainSharedArrayBuffer(jobs: readonly ComputeJob<unknown>[]): boolean {
  if (typeof SharedArrayBuffer !== 'function') return false
  for (let i = 0; i < jobs.length; i += 1) {
    if (valueContainsSharedArrayBuffer(jobs[i].payload)) return true
  }
  return false
}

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
    const allowNegInfSentinel = kernelId === 'surface:rest-plan-drops'
      && (propertyKey === 'cutZs' || propertyKey === 'surfaceZs' || propertyKey === 'tipZs')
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
  readonly kernelId?: string
  readonly setup: TSetup
  readonly contextKey?: string
  readonly jobs: readonly ComputeJob<TJob>[]
  readonly localPool?: ComputePool<TSetup, TJob, TResult> | null
  readonly createLocalInstance?: (setup: TSetup) => ComputeKernelInstance<TJob, TResult>
  readonly estimatedLocalComputeMs: number
  readonly inputBytes: number
  readonly wireInputBytes?: number
  readonly jobBytes?: number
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

const MAX_REMOTE_CONTEXTS = 16
const MAX_SIGNATURE_DEPTH = 16
const FULL_ARRAY_HASH_LIMIT_BYTES = 64 * 1024

function fnvMixU32(hash: number, value: number): number {
  const v = value >>> 0
  hash ^= v & 0xffff
  hash = Math.imul(hash, 0x01000193)
  hash ^= (v >>> 16) & 0xffff
  return Math.imul(hash, 0x01000193) >>> 0
}

function fnvMixString(hash: number, str: string): number {
  hash = fnvMixU32(hash, str.length)
  for (let i = 0; i < str.length; i += 1) {
    hash ^= str.charCodeAt(i)
    hash = Math.imul(hash, 0x01000193) >>> 0
  }
  return hash
}

function fnvMixBytes(hash: number, bytes: Uint8Array): number {
  hash = fnvMixU32(hash, bytes.byteLength)
  if (bytes.byteLength === 0) return hash
  if (bytes.byteLength <= FULL_ARRAY_HASH_LIMIT_BYTES) {
    const wordCount = bytes.byteLength >>> 2
    if (bytes.byteOffset % 4 === 0 && wordCount > 0) {
      const words = new Uint32Array(bytes.buffer, bytes.byteOffset, wordCount)
      for (let i = 0; i < words.length; i += 1) {
        hash = fnvMixU32(hash, words[i])
      }
      for (let i = wordCount << 2; i < bytes.byteLength; i += 1) {
        hash ^= bytes[i]
        hash = Math.imul(hash, 0x01000193) >>> 0
      }
      return hash
    }
    for (let i = 0; i < bytes.byteLength; i += 1) {
      hash ^= bytes[i]
      hash = Math.imul(hash, 0x01000193) >>> 0
    }
    return hash
  }
  // Large buffer (> 64 KiB): sample 256 evenly spaced bytes plus head/tail.
  const samples = 256
  const step = Math.max(1, Math.floor(bytes.byteLength / samples))
  for (let i = 0; i < bytes.byteLength; i += step) {
    hash ^= bytes[i]
    hash = Math.imul(hash, 0x01000193) >>> 0
  }
  const tailStart = Math.max(0, bytes.byteLength - 16)
  for (let i = tailStart; i < bytes.byteLength; i += 1) {
    hash ^= bytes[i]
    hash = Math.imul(hash, 0x01000193) >>> 0
  }
  return hash
}

export function computeSetupSignature(setup: unknown): string {
  const f64Scratch = new Float64Array(1)
  const u32Scratch = new Uint32Array(f64Scratch.buffer)

  const mixValue = (hash: number, value: unknown, depth: number): number => {
    if (depth > MAX_SIGNATURE_DEPTH) return fnvMixU32(hash, 0xdead)
    if (value === null) return fnvMixU32(hash, 1)
    if (value === undefined) return fnvMixU32(hash, 2)
    if (typeof value === 'boolean') return fnvMixU32(hash, value ? 3 : 4)
    if (typeof value === 'number') {
      f64Scratch[0] = value
      hash = fnvMixU32(hash, u32Scratch[0])
      return fnvMixU32(hash, u32Scratch[1])
    }
    if (typeof value === 'string') return fnvMixString(hash, value)
    if (value instanceof ArrayBuffer) {
      hash = fnvMixU32(hash, 0xab01)
      return fnvMixBytes(hash, new Uint8Array(value))
    }
    if (ArrayBuffer.isView(value)) {
      hash = fnvMixString(hash, value.constructor.name)
      return fnvMixBytes(hash, new Uint8Array(value.buffer, value.byteOffset, value.byteLength))
    }
    if (Array.isArray(value)) {
      hash = fnvMixU32(hash, value.length)
      const limit = Math.min(value.length, 64)
      for (let i = 0; i < limit; i += 1) {
        hash = mixValue(hash, value[i], depth + 1)
      }
      if (value.length > limit) {
        hash = mixValue(hash, value[value.length - 1], depth + 1)
      }
      return hash
    }
    if (typeof value === 'object') {
      const keys = Object.keys(value as Record<string, unknown>).sort()
      hash = fnvMixU32(hash, keys.length)
      for (let i = 0; i < keys.length; i += 1) {
        const k = keys[i]
        hash = fnvMixString(hash, k)
        hash = mixValue(hash, (value as Record<string, unknown>)[k], depth + 1)
      }
      return hash
    }
    return fnvMixU32(hash, 0xbeef)
  }

  const h1 = mixValue(0x811c9dc5, setup, 0)
  const h2 = mixValue(0x9e3779b9, setup, 0)
  return `${h1.toString(16).padStart(8, '0')}-${h2.toString(16).padStart(8, '0')}`
}

interface InstalledPeerContext {
  readonly epoch: number
  readonly kernelId: string
  readonly contextKey: string | null
  readonly setupSignature: string
  readonly setupRef: unknown
}

interface PendingInstallEntry {
  readonly promise: Promise<InstalledPeerContext>
  readonly activeWaiters: Set<symbol>
  readonly abortInternal: AbortController
  readonly metrics: {
    meshBytesTransferred: number
    meshBytesSaved: number
    meshBlobHits: number
  }
  metricsClaimed: boolean
}

interface InternalPeerRecord {
  readonly port: LanPeerPort<unknown, unknown, unknown>
  cores: number
  hasGpu: boolean
  rttMs: number
  effectiveBandwidthBytesPerSec: number
  remoteThroughputFactor: number
  benchmarkScore?: number
  lastLiveCores: number
  lastLiveRemoteThroughputFactor: number
  hasMeasuredRtt: boolean
  hasMeasuredBandwidth: boolean
  hasMeasuredCompute: boolean
  healthy: boolean
  consecutiveFailures: number
  circuitOpenUntilMs: number
  readonly installedContexts: Map<string, InstalledPeerContext>
  readonly pendingInstalls: Map<string, PendingInstallEntry>
  meshBytesTransferred: number
  meshBytesSaved: number
  meshBlobHits: number
  readonly installWaiters: Map<number, Waiter<void>>
  readonly batchWaiters: Map<string, Waiter<readonly ComputeJobResult<unknown>[]>>
}

export class LanCostModelRouter {
  private readonly peers = new Map<string, InternalPeerRecord>()
  private readonly activeBatches = new Set<AbortController>()
  private readonly localMsPerUnitByKernel = new Map<string, number>()
  private readonly peerMsPerUnitByKernel = new Map<string, Map<string, number>>()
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
      rec.installedContexts.clear()
      rec.pendingInstalls.clear()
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
      benchmarkScore: initial.benchmarkScore,
      lastLiveCores: initial.cores,
      lastLiveRemoteThroughputFactor: initial.remoteThroughputFactor,
      hasMeasuredRtt: false,
      hasMeasuredBandwidth: false,
      hasMeasuredCompute: false,
      healthy: initial.healthy && port.connected,
      consecutiveFailures: 0,
      circuitOpenUntilMs: 0,
      installedContexts: new Map(),
      pendingInstalls: new Map(),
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
    this.peerMsPerUnitByKernel.delete(peerId)
  }

  private syncFromLiveTelemetry(rec: InternalPeerRecord): LanPeerTelemetry {
    const live = rec.port.getTelemetry()
    rec.cores = live.cores
    rec.hasGpu = live.hasGpu
    if (live.benchmarkScore !== undefined) {
      rec.benchmarkScore = live.benchmarkScore
    }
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
    const halfOpenReady =
      !rec.healthy && rec.circuitOpenUntilMs > 0 && this.nowMs() >= rec.circuitOpenUntilMs
    return {
      peerId: rec.port.peerId,
      label: rec.port.label,
      cores: rec.cores,
      hasGpu: rec.hasGpu,
      rttMs: rec.rttMs,
      effectiveBandwidthBytesPerSec: rec.effectiveBandwidthBytesPerSec,
      remoteThroughputFactor: rec.remoteThroughputFactor,
      ...(rec.benchmarkScore !== undefined ? { benchmarkScore: rec.benchmarkScore } : {}),
      healthy: (rec.healthy || halfOpenReady) && rec.port.connected,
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

  recordComputeSample(
    peerId: string,
    estimatedLocalMs: number,
    actualRemoteMs: number,
    localCores = 2,
  ): void {
    const rec = this.peers.get(peerId)
    if (!rec || estimatedLocalMs <= 0 || actualRemoteMs <= 0) return
    const wholeNodeRatio = estimatedLocalMs / actualRemoteMs
    const perCoreRatio = Math.max(
      0.1,
      Math.min(32, wholeNodeRatio * (Math.max(1, localCores) / Math.max(1, rec.cores))),
    )
    const alpha = this.options.ewmaAlpha ?? 0.3
    rec.hasMeasuredCompute = true
    rec.remoteThroughputFactor = (1 - alpha) * rec.remoteThroughputFactor + alpha * perCoreRatio
  }

  getLocalMsPerWorkUnit(kernelId: string): number | undefined {
    return this.localMsPerUnitByKernel.get(kernelId)
  }

  getPeerMsPerWorkUnit(peerId: string, kernelId: string): number | undefined {
    return this.peerMsPerUnitByKernel.get(peerId)?.get(kernelId)
  }

  estimateLocalComputeMs(
    kernelId: string,
    workUnits: number,
    localBenchmarkScore?: number,
  ): number {
    const units = Math.max(1, workUnits)
    const measured = this.localMsPerUnitByKernel.get(kernelId)
    if (measured !== undefined && Number.isFinite(measured) && measured > 0) {
      return Math.max(1, units * measured)
    }
    const bench = Math.max(10, localBenchmarkScore ?? measureLanCpuBenchmarkScore())
    return Math.max(10, units * (40 * (100 / bench)))
  }

  recordLocalComputeSample(kernelId: string, workUnits: number, elapsedMs: number): void {
    if (workUnits <= 0 || !Number.isFinite(elapsedMs) || elapsedMs <= 0) return
    const sample = elapsedMs / workUnits
    const alpha = this.options.ewmaAlpha ?? 0.35
    const prev = this.localMsPerUnitByKernel.get(kernelId)
    this.localMsPerUnitByKernel.set(
      kernelId,
      prev !== undefined ? (1 - alpha) * prev + alpha * sample : sample,
    )
  }

  recordPeerComputeSample(
    peerId: string,
    kernelId: string,
    workUnits: number,
    actualRemoteMs: number,
  ): void {
    if (workUnits <= 0 || !Number.isFinite(actualRemoteMs) || actualRemoteMs <= 0) return
    const sample = actualRemoteMs / workUnits
    const alpha = this.options.ewmaAlpha ?? 0.35
    let byKernel = this.peerMsPerUnitByKernel.get(peerId)
    if (byKernel === undefined) {
      byKernel = new Map<string, number>()
      this.peerMsPerUnitByKernel.set(peerId, byKernel)
    }
    const prev = byKernel.get(kernelId)
    byKernel.set(kernelId, prev !== undefined ? (1 - alpha) * prev + alpha * sample : sample)
  }

  recordPeerFailure(peerId: string): void {
    const rec = this.peers.get(peerId)
    if (!rec) return
    rec.consecutiveFailures += 1
    rec.healthy = false
    rec.installedContexts.clear()
    rec.pendingInstalls.clear()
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

  private async ensureRemoteContextInstalled<TSetup, TJob, TResult>(
    rec: InternalPeerRecord,
    kernel: ComputeKernel<TSetup, TJob, TResult>,
    setup: TSetup,
    contextKey: string | undefined,
    signal: AbortSignal,
  ): Promise<{
    readonly epoch: number
    readonly meshBytesTransferred: number
    readonly meshBytesSaved: number
    readonly meshBlobHits: number
  }> {
    if (signal.aborted) throw makeAbortError()
    const port = rec.port as LanPeerPort<TSetup, TJob, TResult>
    const lruKey = `${kernel.kernelId}::${contextKey ?? '__default__'}`
    const setupSignature = computeSetupSignature(setup)
    const existing = rec.installedContexts.get(lruKey)
    if (existing && existing.setupSignature === setupSignature) {
      rec.installedContexts.delete(lruKey)
      rec.installedContexts.set(lruKey, existing)
      return {
        epoch: existing.epoch,
        meshBytesTransferred: 0,
        meshBytesSaved: 0,
        meshBlobHits: 0,
      }
    }

    const pendingKey = `${lruKey}::${setupSignature}`
    const raceCallerSignal = <T>(promise: Promise<T>): Promise<T> => {
      if (signal.aborted) return Promise.reject(makeAbortError())
      let onAbort: (() => void) | null = null
      return Promise.race([
        promise,
        new Promise<never>((_, reject) => {
          onAbort = (): void => reject(makeAbortError())
          signal.addEventListener('abort', onAbort, { once: true })
        }),
      ]).finally(() => {
        if (onAbort !== null) {
          signal.removeEventListener('abort', onAbort)
          onAbort = null
        }
      })
    }

    let pendingEntry = rec.pendingInstalls.get(pendingKey)
    if (!pendingEntry) {
      const abortInternal = new AbortController()
      const activeWaiters = new Set<symbol>()
      const metrics = {
        meshBytesTransferred: 0,
        meshBytesSaved: 0,
        meshBlobHits: 0,
      }
      const installEpoch = (this.epochCounter += 1)

      const installPromise = (async (): Promise<InstalledPeerContext> => {
        let outboundSetup = setup
        if (port.prepareInstall) {
          const prepared = await port.prepareInstall(setup)
          if (abortInternal.signal.aborted) throw makeAbortError()
          outboundSetup = prepared.preparedSetup
          metrics.meshBytesTransferred += prepared.meshBytesTransferred
          metrics.meshBytesSaved += prepared.meshBytesSaved
          metrics.meshBlobHits += prepared.meshBlobHits
          rec.meshBytesTransferred += prepared.meshBytesTransferred
          rec.meshBytesSaved += prepared.meshBytesSaved
          rec.meshBlobHits += prepared.meshBlobHits
        }

        await new Promise<void>((resolve, reject) => {
          if (abortInternal.signal.aborted) {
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
            abortInternal.signal.removeEventListener('abort', onAbort)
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
          abortInternal.signal.addEventListener('abort', onAbort, { once: true })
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

        const previousForKey = rec.installedContexts.get(lruKey)
        if (previousForKey) {
          rec.installedContexts.delete(lruKey)
          try {
            if (port.connected) {
              port.post({ kind: 'releaseContext', epoch: previousForKey.epoch }, [])
            }
          } catch {
            // Best-effort release of overwritten context.
          }
        }

        const installedEntry: InstalledPeerContext = {
          epoch: installEpoch,
          kernelId: kernel.kernelId,
          contextKey: contextKey ?? null,
          setupSignature,
          setupRef: setup,
        }
        rec.installedContexts.set(lruKey, installedEntry)

        while (rec.installedContexts.size > MAX_REMOTE_CONTEXTS) {
          const oldestKey = rec.installedContexts.keys().next().value
          if (oldestKey === undefined) break
          const evicted = rec.installedContexts.get(oldestKey)!
          rec.installedContexts.delete(oldestKey)
          try {
            if (port.connected) {
              port.post({ kind: 'releaseContext', epoch: evicted.epoch }, [])
            }
          } catch {
            // Best-effort release of LRU-evicted context.
          }
        }

        return installedEntry
      })()

      pendingEntry = {
        promise: installPromise,
        activeWaiters,
        abortInternal,
        metrics,
        metricsClaimed: false,
      }
      rec.pendingInstalls.set(pendingKey, pendingEntry)
      void installPromise
        .finally(() => {
          if (rec.pendingInstalls.get(pendingKey) === pendingEntry) {
            rec.pendingInstalls.delete(pendingKey)
          }
        })
        .catch(() => {})
    }

    const waiterToken = Symbol('installWaiter')
    pendingEntry.activeWaiters.add(waiterToken)
    try {
      const ctx = await raceCallerSignal(pendingEntry.promise)
      if (!pendingEntry.metricsClaimed) {
        pendingEntry.metricsClaimed = true
        return {
          epoch: ctx.epoch,
          meshBytesTransferred: pendingEntry.metrics.meshBytesTransferred,
          meshBytesSaved: pendingEntry.metrics.meshBytesSaved,
          meshBlobHits: pendingEntry.metrics.meshBlobHits,
        }
      }
      return {
        epoch: ctx.epoch,
        meshBytesTransferred: 0,
        meshBytesSaved: 0,
        meshBlobHits: 0,
      }
    } catch (err) {
      pendingEntry.activeWaiters.delete(waiterToken)
      if (pendingEntry.activeWaiters.size === 0) {
        pendingEntry.abortInternal.abort(makeAbortError())
        if (rec.pendingInstalls.get(pendingKey) === pendingEntry) {
          rec.pendingInstalls.delete(pendingKey)
        }
      }
      throw err
    } finally {
      pendingEntry.activeWaiters.delete(waiterToken)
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
    readonly computeMs: number
    readonly meshBytesTransferred: number
    readonly meshBytesSaved: number
    readonly meshBlobHits: number
  }> {
    if (signal.aborted) throw makeAbortError()
    const port = rec.port as LanPeerPort<TSetup, TJob, TResult>
    const installed = await this.ensureRemoteContextInstalled(rec, kernel, setup, contextKey, signal)
    if (signal.aborted) throw makeAbortError()

    const dispatchEpoch = installed.epoch
    const subBatches: Array<readonly ComputeJob<TJob>[]> = []
    let currentSubBatch: ComputeJob<TJob>[] = []
    let currentSubBatchBytes = 0
    for (let i = 0; i < jobs.length; i += 1) {
      const job = jobs[i]
      const jobBytes = estimateJobPayloadWireBytes(job.payload)
      if (currentSubBatch.length > 0 && currentSubBatchBytes + jobBytes > LAN_SAFE_BATCH_JOB_BYTES) {
        subBatches.push(currentSubBatch)
        currentSubBatch = [job]
        currentSubBatchBytes = jobBytes
      } else {
        currentSubBatch.push(job)
        currentSubBatchBytes += jobBytes
      }
    }
    if (currentSubBatch.length > 0) {
      subBatches.push(currentSubBatch)
    }

    const t0 = this.nowMs()
    let firstSubBatchDt = 1
    const allResults: ComputeJobResult<TResult>[] = []
    for (let s = 0; s < subBatches.length; s += 1) {
      if (signal.aborted) throw makeAbortError()
      const subJobs = subBatches[s]
      const batchId = (this.batchCounter += 1)
      const waiterKey = `${dispatchEpoch}:${batchId}`
      const subT0 = this.nowMs()
      const subResults = await new Promise<readonly ComputeJobResult<TResult>[]>((resolve, reject) => {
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
              jobs: subJobs,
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
      if (s === 0) {
        firstSubBatchDt = Math.max(1, this.nowMs() - subT0)
      }
      // Validate bijectivity, kernel invariants, and finite coordinates BEFORE
      // trusting the remote results or recording peer recovery.
      validateRemoteComputeResults(kernel, subJobs, subResults, setup)
      for (let r = 0; r < subResults.length; r += 1) {
        allResults.push(subResults[r])
      }
    }

    const dt = Math.max(1, this.nowMs() - t0)
    this.recordRttSample(rec.port.peerId, Math.min(rec.rttMs > 0 ? rec.rttMs : firstSubBatchDt, firstSubBatchDt))
    this.recordPeerRecovered(rec.port.peerId)
    return {
      results: allResults,
      computeMs: dt,
      meshBytesTransferred: installed.meshBytesTransferred,
      meshBytesSaved: installed.meshBytesSaved,
      meshBlobHits: installed.meshBlobHits,
    }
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
      const kernelId = input.kernelId ?? input.kernel.kernelId
      const localCores = Math.max(1, input.localCores ?? 2)
      const localMsPerUnit = this.localMsPerUnitByKernel.get(kernelId)
      const minLocalMs = input.minLocalComputeMs ?? this.options.minLocalComputeMs ?? DEFAULT_MIN_LOCAL_COMPUTE_MS
      const qualifyingPeers: LanPeerTelemetry[] = []
      const qualifyingPeerHedgeBudgetMs = new Map<string, number>()
      const forceLocalOnly = isLocalOnlyLanKernel(input.kernel.kernelId)
        || isLocalOnlyLanKernel(kernelId)
        || jobsContainSharedArrayBuffer(jobs as readonly ComputeJob<unknown>[])
      let hasOversizedSingleJob = forceLocalOnly
      if (!hasOversizedSingleJob) {
        for (let i = 0; i < jobs.length; i += 1) {
          if (estimateJobPayloadWireBytes(jobs[i].payload) > LAN_MAX_SINGLE_JOB_WIRE_BYTES) {
            hasOversizedSingleJob = true
            break
          }
        }
      }

      for (const peerId of hasOversizedSingleJob ? [] : this.peers.keys()) {
        const telemetry = this.getPeerTelemetry(peerId)
        if (!telemetry) continue
        const rec = this.peers.get(peerId)
        const peerMsPerUnit = this.peerMsPerUnitByKernel.get(peerId)?.get(kernelId)
        const calibratedTotalSpeedup = input.localPool
          && localMsPerUnit !== undefined
          && peerMsPerUnit !== undefined
          && localMsPerUnit > 0
          && peerMsPerUnit > 0
          ? localMsPerUnit / peerMsPerUnit
          : undefined
        const perCoreFactor = Math.max(0.1, Math.min(32, telemetry.remoteThroughputFactor))
        const effectiveTotalSpeedup = calibratedTotalSpeedup !== undefined
          ? Math.max(0.05, Math.min(64, calibratedTotalSpeedup))
          : (Math.max(1, telemetry.cores) / localCores) * perCoreFactor

        let peerWireInputBytes = input.wireInputBytes ?? input.inputBytes
        let unamortizedWireInputBytes = peerWireInputBytes
        if (input.wireInputBytes === undefined) {
          if (rec?.port.estimateWireInputBreakdown) {
            try {
              const breakdown = await rec.port.estimateWireInputBreakdown(input.setup)
              if (batchAbort.signal.aborted) throw makeAbortError()
              const totalBlobBytes = breakdown.totalBlobBytes ?? breakdown.uncachedBlobBytes
              const effectiveJobBytes = input.jobBytes !== undefined
                ? Math.max(0, input.jobBytes)
                : Math.max(0, input.inputBytes - (breakdown.inlineBytes + totalBlobBytes))
              const inlineAndJobBytes = breakdown.inlineBytes + effectiveJobBytes
              unamortizedWireInputBytes = inlineAndJobBytes + breakdown.uncachedBlobBytes
              peerWireInputBytes = effectiveTotalSpeedup >= 1.5
                ? inlineAndJobBytes + Math.round(breakdown.uncachedBlobBytes / 4)
                : unamortizedWireInputBytes
            } catch (err) {
              if (batchAbort.signal.aborted || (err instanceof Error && err.name === 'AbortError')) {
                throw err
              }
            }
          } else if (rec?.port.estimateWireInputBytes) {
            try {
              const uncachedSetupBytes = await rec.port.estimateWireInputBytes(input.setup)
              if (batchAbort.signal.aborted) throw makeAbortError()
              if (input.jobBytes !== undefined) {
                const jobBytes = Math.max(0, input.jobBytes)
                unamortizedWireInputBytes = uncachedSetupBytes + jobBytes
                peerWireInputBytes = effectiveTotalSpeedup >= 1.5
                  ? jobBytes + Math.round(uncachedSetupBytes / 4)
                  : unamortizedWireInputBytes
              }
            } catch (err) {
              if (batchAbort.signal.aborted || (err instanceof Error && err.name === 'AbortError')) {
                throw err
              }
            }
          }
        }

        const gate = shouldOffloadToLan({
          estimatedLocalComputeMs: input.estimatedLocalComputeMs,
          inputBytes: input.inputBytes,
          wireInputBytes: peerWireInputBytes,
          outputBytes: input.outputBytes,
          peer: telemetry,
          kernelId,
          localCores,
          calibratedTotalSpeedup,
          nowMs,
          minLocalComputeMs: minLocalMs,
        })
        if (gate.offload) {
          qualifyingPeers.push(telemetry)
          const bw = Math.max(1, telemetry.effectiveBandwidthBytesPerSec)
          const rtt = Math.max(0, telemetry.rttMs)
          const actualTxInMs = (Math.max(0, unamortizedWireInputBytes) / bw) * 1000 + rtt * 0.5
          qualifyingPeerHedgeBudgetMs.set(
            peerId,
            actualTxInMs
              + gate.estimatedRemoteComputeMs * DEFAULT_HEDGE_STRAGGLER_FACTOR
              + gate.estimatedTxOutMs,
          )
        }
      }

      if (qualifyingPeers.length === 0) {
        const tLocal0 = this.nowMs()
        const results = await this.runLocalSubsetWithAbort(input, jobs, batchAbort.signal)
        if (input.localPool) {
          this.recordLocalComputeSample(kernelId, jobs.length, Math.max(1, this.nowMs() - tLocal0))
        }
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

      const localThroughput = localCores
      let remoteTotalThroughput = 0
      for (const peer of qualifyingPeers) {
        const peerMsPerUnit = this.peerMsPerUnitByKernel.get(peer.peerId)?.get(kernelId)
        if (
          input.localPool
          && localMsPerUnit !== undefined
          && peerMsPerUnit !== undefined
          && localMsPerUnit > 0
          && peerMsPerUnit > 0
        ) {
          remoteTotalThroughput += localThroughput * Math.max(0.05, Math.min(64, localMsPerUnit / peerMsPerUnit))
        } else {
          remoteTotalThroughput += Math.max(1, peer.cores) * Math.max(0.1, peer.remoteThroughputFactor)
        }
      }

      const asymmetricRemoteDominant = remoteTotalThroughput >= 2.5 * localThroughput
      const localShare = asymmetricRemoteDominant
        ? 0
        : localThroughput / Math.max(1, localThroughput + remoteTotalThroughput)

      const collected = new Map<number, ComputeJobResult<TResult>>()
      const dispatchedRemoteIndices = new Set<number>()
      const pendingRemoteIndices = new Set<number>()
      let remoteCompleted = 0
      let localDispatched = 0
      let hedgedCompleted = 0
      let meshBytesTransferred = 0
      let meshBytesSaved = 0
      let meshBlobHits = 0
      let fallbackToLocal = false

      const requeuedChunks: ComputeJob<TJob>[][] = []
      const pendingChunks: ComputeJob<TJob>[][] = []
      let jobCursor = 0

      if (localShare > 0) {
        const targetChunks = Math.min(
          jobs.length,
          Math.max(4, Math.min(8, qualifyingPeers.length * 2 + 2)),
        )
        const chunkSize = Math.max(1, Math.ceil(jobs.length / targetChunks))
        for (let i = 0; i < jobs.length; i += chunkSize) {
          pendingChunks.push(jobs.slice(i, i + chunkSize) as ComputeJob<TJob>[])
        }
      }

      const pullPeerChunk = (peerCores: number): ComputeJob<TJob>[] | null => {
        if (requeuedChunks.length > 0) {
          return requeuedChunks.shift()!
        }
        if (localShare > 0) {
          return pendingChunks.length > 0 ? pendingChunks.shift()! : null
        }
        if (jobCursor >= jobs.length) return null
        const waveSize = Math.max(1, Math.floor(peerCores))
        const end = Math.min(jobs.length, jobCursor + waveSize)
        const slice = jobs.slice(jobCursor, end) as ComputeJob<TJob>[]
        jobCursor = end
        return slice
      }

      const pullLocalChunk = (): ComputeJob<TJob>[] | null => {
        if (pendingChunks.length === 0) return null
        // Keep one chunk reserve if there are multiple remote peers unless queue has enough work.
        return pendingChunks.shift()!
      }

      interface InFlightAssignment {
        readonly rec: InternalPeerRecord
        readonly jobs: readonly ComputeJob<TJob>[]
        readonly abortController: AbortController
        timedOutByHedge: boolean
      }
      const inFlightAssignments = new Set<InFlightAssignment>()
      let hedgeTimedOut = false

      const forwardAbort = (): void => {
        for (const assignment of inFlightAssignments) {
          assignment.abortController.abort(makeAbortError())
        }
      }
      batchAbort.signal.addEventListener('abort', forwardAbort, { once: true })

      const runPeerWorkerLoop = (peer: LanPeerTelemetry): Promise<void> => {
        const rec = this.peers.get(peer.peerId)
        if (!rec) return Promise.resolve()

        const step = async (initialChunk: ComputeJob<TJob>[] | null): Promise<void> => {
          let chunk = initialChunk
          while (chunk !== null && !batchAbort.signal.aborted && !hedgeTimedOut) {
            for (const j of chunk) {
              dispatchedRemoteIndices.add(j.jobIndex)
              pendingRemoteIndices.add(j.jobIndex)
            }
            const assignment: InFlightAssignment = {
              rec,
              jobs: chunk,
              abortController: new AbortController(),
              timedOutByHedge: false,
            }
            inFlightAssignments.add(assignment)
            try {
              const res = await this.runOnRemotePeer<TSetup, TJob, TResult>(
                rec,
                input.kernel,
                input.setup,
                input.contextKey,
                chunk,
                assignment.abortController.signal,
              )
              inFlightAssignments.delete(assignment)
              if (batchAbort.signal.aborted || assignment.timedOutByHedge || hedgeTimedOut) return
              meshBytesTransferred += res.meshBytesTransferred
              meshBytesSaved += res.meshBytesSaved
              meshBlobHits += res.meshBlobHits
              const elapsed = Math.max(1, res.computeMs)
              this.recordPeerComputeSample(rec.port.peerId, kernelId, chunk.length, elapsed)
              const calibratedLocalMsPerUnit = this.localMsPerUnitByKernel.get(kernelId)
              if (
                calibratedLocalMsPerUnit !== undefined
                && Number.isFinite(calibratedLocalMsPerUnit)
                && calibratedLocalMsPerUnit > 0
              ) {
                const calibratedShareEstMs = calibratedLocalMsPerUnit * chunk.length
                this.recordComputeSample(rec.port.peerId, calibratedShareEstMs, elapsed, localCores)
              }
              for (const item of res.results) {
                if (!collected.has(item.jobIndex)) {
                  collected.set(item.jobIndex, item)
                  pendingRemoteIndices.delete(item.jobIndex)
                  remoteCompleted += 1
                }
              }
            } catch {
              inFlightAssignments.delete(assignment)
              if (!assignment.timedOutByHedge && !hedgeTimedOut && !batchAbort.signal.aborted) {
                this.recordPeerFailure(rec.port.peerId)
                fallbackToLocal = true
                const remainingFromChunk: ComputeJob<TJob>[] = []
                for (const j of chunk) {
                  pendingRemoteIndices.delete(j.jobIndex)
                  if (!collected.has(j.jobIndex)) {
                    remainingFromChunk.push(j)
                  }
                }
                if (remainingFromChunk.length > 0) {
                  requeuedChunks.push(remainingFromChunk)
                }
              }
              return
            }
            chunk = pullPeerChunk(peer.cores)
          }
        }

        // Pull first chunk synchronously before starting local loop so fast synchronous
        // local mock instances cannot starve remote peers of initial work.
        const firstChunk = pullPeerChunk(peer.cores)
        return step(firstChunk)
      }

      const peerPromises = qualifyingPeers.map((peer) => runPeerWorkerLoop(peer))

      const localPromise = localShare > 0
        ? (async (): Promise<void> => {
            while (!batchAbort.signal.aborted) {
              const chunk = pullLocalChunk()
              if (chunk === null) break
              localDispatched += chunk.length
              const tLocal0 = this.nowMs()
              const localResults = await this.runLocalSubsetWithAbort(input, chunk, batchAbort.signal)
              if (input.localPool) {
                this.recordLocalComputeSample(kernelId, chunk.length, Math.max(1, this.nowMs() - tLocal0))
              }
              for (const item of localResults) {
                if (!collected.has(item.jobIndex)) {
                  collected.set(item.jobIndex, item)
                }
              }
            }
          })()
        : Promise.resolve()

      const installLruKey = `${input.kernel.kernelId}::${input.contextKey ?? '__default__'}`
      const installSetupSig = computeSetupSignature(input.setup)
      const hasColdOrUncalibratedPeer = qualifyingPeers.some((peer) => {
        const rec = this.peers.get(peer.peerId)
        if (!rec) return false
        if (this.localMsPerUnitByKernel.get(kernelId) === undefined) return true
        if (this.peerMsPerUnitByKernel.get(peer.peerId)?.get(kernelId) === undefined) return true
        const installed = rec.installedContexts.get(installLruKey)
        return !installed || installed.setupSignature !== installSetupSig
      })
      let maxRemoteHedgeBudgetMs = 0
      for (const peer of qualifyingPeers) {
        const budget = qualifyingPeerHedgeBudgetMs.get(peer.peerId) ?? 0
        if (budget > maxRemoteHedgeBudgetMs) {
          maxRemoteHedgeBudgetMs = budget
        }
      }
      const defaultHedgeFloorMs = hasColdOrUncalibratedPeer ? DEFAULT_COLD_HEDGE_DELAY_MS : 250
      const defaultHedgeMs = Math.max(
        defaultHedgeFloorMs,
        Math.round(input.estimatedLocalComputeMs * DEFAULT_HEDGE_STRAGGLER_FACTOR),
        Math.round(maxRemoteHedgeBudgetMs),
      )
      const hedgeDelayMs = input.minHedgeDelayMs ?? defaultHedgeMs
      let hedgeTimer: ReturnType<typeof setTimeout> | null = null
      const allPeersSettled = Promise.all(peerPromises)
      let abortRaceListener: (() => void) | null = null

      try {
        const raceOutcome = await Promise.race([
          allPeersSettled.then(() => 'settled' as const),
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

        if (hedgeTimedOut && (pendingRemoteIndices.size > 0 || requeuedChunks.length > 0 || jobCursor < jobs.length)) {
          for (const assignment of inFlightAssignments) {
            assignment.timedOutByHedge = true
            this.recordPeerFailure(assignment.rec.port.peerId)
            assignment.abortController.abort(new Error('lanCluster: remote peer timed out (hedged)'))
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

      const missingJobs = jobs.filter((job) => !collected.has(job.jobIndex))
      if (missingJobs.length > 0) {
        const tLocal0 = this.nowMs()
        const hedgedResults = await this.runLocalSubsetWithAbort(input, missingJobs, batchAbort.signal)
        if (input.localPool) {
          this.recordLocalComputeSample(kernelId, missingJobs.length, Math.max(1, this.nowMs() - tLocal0))
        }
        for (const item of hedgedResults) {
          if (!collected.has(item.jobIndex)) {
            collected.set(item.jobIndex, item)
            pendingRemoteIndices.delete(item.jobIndex)
            hedgedCompleted += 1
          }
        }
        fallbackToLocal = true
      }

      void allPeersSettled.catch(() => {})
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
          remoteDispatched: dispatchedRemoteIndices.size,
          remoteCompleted,
          localDispatched,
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
