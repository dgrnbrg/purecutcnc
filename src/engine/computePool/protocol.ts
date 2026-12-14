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
 * Transport-agnostic wire protocol, kernel contract, and memory/transfer
 * helpers for PureCutCNC's multi-worker `ComputePool` (Seam 1).
 *
 * Zero DOM, zero WebWorker, and zero Node globals: the same contract drives
 * nested browser module workers (`computeSub.worker.ts`), Node `worker_threads`
 * (`nodeTransport.ts`), and future LAN/SAB transports.
 */

import { isSharedBuffer, isSharedBufferView } from './sharedMemory'

export const COMPUTE_POOL_PROTOCOL_VERSION = 1
export const MAX_COMPUTE_POOL_WORKERS = 8
export const COMPUTE_POOL_BUDGET_BYTES = 512 * 1024 * 1024
export const COMPUTE_LEASE_TIMEOUT_MS = 4_000
export const COMPUTE_LEASE_PING_INTERVAL_MS = 1_500

export type ComputeErrorPhase = 'setup' | 'compute'

export interface ComputeJob<TJob> {
  readonly jobIndex: number
  readonly payload: TJob
}

export interface ComputeJobResult<TResult> {
  readonly jobIndex: number
  readonly payload: TResult
}

export interface ComputeKernelInstance<TJob, TResult> {
  run(jobs: readonly ComputeJob<TJob>[]): readonly ComputeJobResult<TResult>[]
  dispose?(): void
}

export interface ComputeKernelWorkStealing {
  readonly enabled: boolean
  readonly chunkSize?: number
}

/**
 * Canonical compute kernel contract (Seam 1).
 *
 * A kernel installs a read-only `TSetup` context once per epoch and evaluates
 * independent indexed `TJob` payloads deterministically without shared mutable
 * state across workers.
 */
export interface ComputeKernel<TSetup, TJob, TResult> {
  readonly kernelId: string
  /** Opt-in work-stealing metadata; undefined/false => static 1/W partitioning (zero W*J clone). */
  readonly workStealing?: ComputeKernelWorkStealing
  create(setup: TSetup): ComputeKernelInstance<TJob, TResult>
  estimateSetupBytes?(setup: TSetup): number
  estimateSharedSetupBytes?(setup: TSetup): number
  estimatePerWorkerBytes?(setup: TSetup): number
  copySetup?(setup: TSetup): TSetup
  copyJobs?(jobs: readonly ComputeJob<TJob>[]): readonly ComputeJob<TJob>[]
  setupTransfer?(setup: TSetup): ArrayBuffer[]
  jobTransfer?(jobs: readonly ComputeJob<TJob>[]): ArrayBuffer[]
  resultTransfer?(results: readonly ComputeJobResult<TResult>[]): ArrayBuffer[]
  readonly validateResult?: (result: ComputeJobResult<TResult>, job: ComputeJob<TJob>, setup?: TSetup) => boolean
}

export interface ComputeInstallRequest<TSetup = unknown> {
  readonly kind: 'install'
  readonly kernelId: string
  readonly protocolVersion: number
  readonly epoch: number
  readonly setup: TSetup
  readonly leaseToken?: string
  readonly parentLockName?: string
}

export interface ComputeWorkQueueDescriptor {
  readonly buffer: ArrayBufferLike
  readonly totalJobs: number
  readonly chunkSize?: number
}

export interface ComputeBatchRequest<TJob = unknown> {
  readonly kind: 'batch'
  readonly epoch: number
  readonly batchId: number
  readonly jobs: readonly ComputeJob<TJob>[]
  readonly workQueue?: ComputeWorkQueueDescriptor
}

export interface ComputeReleaseContextRequest {
  readonly kind: 'releaseContext'
  readonly epoch: number
}

export interface ComputePingRequest {
  readonly kind: 'ping'
  readonly epoch: number
  readonly leaseToken?: string
}

export interface ComputeDisposeRequest {
  readonly kind: 'dispose'
}

export type ComputeWorkerRequest<TSetup = unknown, TJob = unknown> =
  | ComputeInstallRequest<TSetup>
  | ComputeBatchRequest<TJob>
  | ComputeReleaseContextRequest
  | ComputePingRequest
  | ComputeDisposeRequest

export interface ComputeReadyReply {
  readonly kind: 'ready'
  readonly protocolVersion: number
}

export interface ComputeInstalledReply {
  readonly kind: 'installed'
  readonly protocolVersion: number
  readonly epoch?: number
}

export interface ComputeResultReply<TResult = unknown> {
  readonly kind: 'result'
  readonly epoch: number
  readonly batchId: number
  readonly results: readonly ComputeJobResult<TResult>[]
}

export interface ComputeErrorReply {
  readonly kind: 'error'
  readonly epoch: number
  readonly batchId: number
  readonly phase: ComputeErrorPhase
  readonly message: string
}

export interface ComputeEvictedReply {
  readonly kind: 'evicted'
  readonly epoch: number
}

export type ComputeWorkerReply<TResult = unknown> =
  | ComputeReadyReply
  | ComputeInstalledReply
  | ComputeResultReply<TResult>
  | ComputeErrorReply
  | ComputeEvictedReply

export interface ComputeWorkerPort<TSetup = unknown, TJob = unknown, TResult = unknown> {
  post(message: ComputeWorkerRequest<TSetup, TJob>, transfer: readonly ArrayBuffer[]): void
  onReply(handler: (reply: ComputeWorkerReply<TResult>) => void): void
  onFailure(handler: (error: Error) => void): void
  terminate(): void | Promise<void>
}

export interface ComputeWorkerSource<TSetup = unknown, TJob = unknown, TResult = unknown> {
  readonly availableParallelism?: number
  readonly supportsSharedMemory?: boolean
  create(index: number): ComputeWorkerPort<TSetup, TJob, TResult>
}

export type WorkerPort<TSetup = unknown, TJob = unknown, TResult = unknown> =
  ComputeWorkerPort<TSetup, TJob, TResult>

export type WorkerPortSource<TSetup = unknown, TJob = unknown, TResult = unknown> =
  ComputeWorkerSource<TSetup, TJob, TResult>

export interface ComputePoolOptions {
  readonly maxWorkers?: number
  readonly maxBufferBytes?: number
  readonly perWorkerBytes?: number
  readonly sharedSetupBytes?: number
  readonly useWorkStealing?: boolean
  readonly estimateSetupBytes?: (setup: unknown) => number
}

export interface ComputePoolStats {
  readonly mode: 'serial' | 'parallel'
  readonly workers: number
  readonly fallback: 'none' | 'startup'
  readonly setupBytes: number
  readonly sharedSetupBytes: number
  readonly inflightBytes: number
  readonly batches: number
  readonly rejectedReplies: number
  readonly installs: number
}

export interface ComputePoolWorkerPlan {
  readonly workers: number
  readonly availableParallelism: number | null
  readonly perWorkerBytes: number
  readonly sharedSetupBytes: number
  readonly inflightBytes: number
  readonly budgetWorkers: number
  readonly reason:
    | 'parallel'
    | 'serial-unknown-concurrency'
    | 'serial-one-job'
    | 'serial-cores'
    | 'serial-budget'
}

const COMPUTE_SETUP_FAILURE_PREFIX = 'compute pool: setup failure:'

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function computeSetupFailure(error: unknown): Error {
  return new Error(`${COMPUTE_SETUP_FAILURE_PREFIX} ${errorMessage(error)}`)
}

export function isComputeSetupFailure(error: unknown): boolean {
  return error instanceof Error && error.message.startsWith(COMPUTE_SETUP_FAILURE_PREFIX)
}

export function asComputeSetupFailure(error: unknown): Error {
  return isComputeSetupFailure(error) ? error as Error : computeSetupFailure(error)
}

const KERNEL_REGISTRY_SYMBOL = Symbol.for('purecut.computePool.kernelRegistry')

function getKernelRegistry(): Map<string, ComputeKernel<unknown, unknown, unknown>> {
  const host = globalThis as Record<symbol, Map<string, ComputeKernel<unknown, unknown, unknown>> | undefined>
  let registry = host[KERNEL_REGISTRY_SYMBOL]
  if (registry === undefined) {
    registry = new Map<string, ComputeKernel<unknown, unknown, unknown>>()
    host[KERNEL_REGISTRY_SYMBOL] = registry
  }
  return registry
}

export function registerComputeKernel<TSetup, TJob, TResult>(
  kernel: ComputeKernel<TSetup, TJob, TResult>,
): void {
  getKernelRegistry().set(kernel.kernelId, kernel as ComputeKernel<unknown, unknown, unknown>)
}

export function getRegisteredComputeKernel(
  kernelId: string,
): ComputeKernel<unknown, unknown, unknown> | undefined {
  return getKernelRegistry().get(kernelId)
}

export function listRegisteredComputeKernels(): readonly string[] {
  return [...getKernelRegistry().keys()]
}

function isArrayBufferInstance(value: unknown): value is ArrayBuffer {
  return typeof ArrayBuffer !== 'undefined' && value instanceof ArrayBuffer
}

function cloneArrayBufferView(view: ArrayBufferView): ArrayBufferView {
  if (view instanceof Int8Array) return view.slice()
  if (view instanceof Uint8Array) return view.slice()
  if (view instanceof Uint8ClampedArray) return view.slice()
  if (view instanceof Int16Array) return view.slice()
  if (view instanceof Uint16Array) return view.slice()
  if (view instanceof Int32Array) return view.slice()
  if (view instanceof Uint32Array) return view.slice()
  if (view instanceof Float32Array) return view.slice()
  if (view instanceof Float64Array) return view.slice()
  if (view instanceof BigInt64Array) return view.slice()
  if (view instanceof BigUint64Array) return view.slice()
  const copy = new Uint8Array(view.byteLength)
  copy.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength))
  return new DataView(copy.buffer)
}

export interface SetupByteBreakdown {
  readonly totalBytes: number
  readonly sharedBytes: number
  readonly privateBytes: number
}

function walkSetupByteBreakdown(
  value: unknown,
  visited: Set<object>,
  seenBuffers: Set<ArrayBufferLike>,
  counts: { sharedBytes: number; privateBytes: number },
): void {
  if (value === null || typeof value !== 'object') return
  if (isSharedBuffer(value)) {
    if (seenBuffers.has(value)) return
    seenBuffers.add(value)
    counts.sharedBytes += value.byteLength
    return
  }
  if (isArrayBufferInstance(value)) {
    if (seenBuffers.has(value)) return
    seenBuffers.add(value)
    counts.privateBytes += value.byteLength
    return
  }
  if (ArrayBuffer.isView(value)) {
    if (seenBuffers.has(value.buffer)) return
    seenBuffers.add(value.buffer)
    if (isSharedBufferView(value)) {
      counts.sharedBytes += value.buffer.byteLength
    } else {
      counts.privateBytes += value.byteLength
    }
    return
  }
  if (visited.has(value)) return
  visited.add(value)

  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      walkSetupByteBreakdown(value[i], visited, seenBuffers, counts)
    }
    return
  }
  const record = value as Record<string, unknown>
  for (const key of Object.keys(record)) {
    walkSetupByteBreakdown(record[key], visited, seenBuffers, counts)
  }
}

/**
 * Measure total, shared, and private typed-array / buffer bytes reachable
 * from `setup`. Shared buffers are counted once for their backing length.
 */
export function estimateSetupByteBreakdown(setup: unknown): SetupByteBreakdown {
  const counts = { sharedBytes: 0, privateBytes: 0 }
  walkSetupByteBreakdown(setup, new Set<object>(), new Set<ArrayBufferLike>(), counts)
  return {
    totalBytes: counts.sharedBytes + counts.privateBytes,
    sharedBytes: counts.sharedBytes,
    privateBytes: counts.privateBytes,
  }
}

/**
 * Measure total unique typed-array / ArrayBuffer bytes reachable from `setup`.
 */
export function estimateSetupBytes(setup: unknown): number {
  return estimateSetupByteBreakdown(setup).totalBytes
}

function cloneSetupValue<T>(value: T, cloned: WeakMap<object, unknown>): T {
  if (value === null || typeof value !== 'object') return value
  if (isSharedBuffer(value)) {
    return value
  }
  if (isArrayBufferInstance(value)) {
    return value.slice(0) as unknown as T
  }
  if (ArrayBuffer.isView(value)) {
    if (isSharedBufferView(value)) {
      return value
    }
    return cloneArrayBufferView(value) as unknown as T
  }
  const existing = cloned.get(value)
  if (existing !== undefined) return existing as T

  if (Array.isArray(value)) {
    const out: unknown[] = new Array(value.length)
    cloned.set(value, out)
    for (let i = 0; i < value.length; i += 1) {
      out[i] = cloneSetupValue(value[i], cloned)
    }
    return out as unknown as T
  }

  const record = value as Record<string, unknown>
  const out: Record<string, unknown> = {}
  cloned.set(value, out)
  for (const key of Object.keys(record)) {
    out[key] = cloneSetupValue(record[key], cloned)
  }
  return out as T
}

/**
 * Deep-clone all `ArrayBuffer` and typed-array buffers inside `setup` so
 * transferring one worker's setup never detaches the caller's buffers or
 * sibling workers' copies.
 */
export function copyComputeSetup<TSetup>(setup: TSetup): TSetup {
  return cloneSetupValue(setup, new WeakMap<object, unknown>())
}

function collectBuffersFromValue(
  value: unknown,
  visited: Set<object>,
  buffers: Set<ArrayBuffer>,
): void {
  if (value === null || typeof value !== 'object') return
  if (isArrayBufferInstance(value)) {
    buffers.add(value)
    return
  }
  if (ArrayBuffer.isView(value)) {
    if (
      isArrayBufferInstance(value.buffer)
      && value.byteOffset === 0
      && value.byteLength === value.buffer.byteLength
    ) {
      buffers.add(value.buffer)
    }
    return
  }
  if (visited.has(value)) return
  visited.add(value)

  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      collectBuffersFromValue(value[i], visited, buffers)
    }
    return
  }
  const record = value as Record<string, unknown>
  for (const key of Object.keys(record)) {
    collectBuffersFromValue(record[key], visited, buffers)
  }
}

/**
 * Collect every full-buffer `ArrayBuffer` transferable from an arbitrary payload.
 */
export function collectTransferables(value: unknown): ArrayBuffer[] {
  const buffers = new Set<ArrayBuffer>()
  collectBuffersFromValue(value, new Set<object>(), buffers)
  return [...buffers]
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object'
}

export function isComputeWorkerRequest(value: unknown): value is ComputeWorkerRequest {
  if (!isRecord(value) || typeof value.kind !== 'string') return false
  switch (value.kind) {
    case 'install':
      return typeof value.kernelId === 'string'
        && value.kernelId.length > 0
        && typeof value.protocolVersion === 'number'
        && Number.isInteger(value.protocolVersion)
        && typeof value.epoch === 'number'
        && Number.isInteger(value.epoch)
        && 'setup' in value
        && (value.leaseToken === undefined || typeof value.leaseToken === 'string')
        && (value.parentLockName === undefined || typeof value.parentLockName === 'string')
    case 'batch':
      return typeof value.epoch === 'number'
        && Number.isInteger(value.epoch)
        && typeof value.batchId === 'number'
        && Number.isInteger(value.batchId)
        && Array.isArray(value.jobs)
        && value.jobs.every((job: unknown) => isRecord(job)
          && typeof job.jobIndex === 'number'
          && Number.isInteger(job.jobIndex)
          && job.jobIndex >= 0
          && 'payload' in job)
        && (value.workQueue === undefined
          || (isRecord(value.workQueue)
            && typeof value.workQueue.totalJobs === 'number'
            && Number.isInteger(value.workQueue.totalJobs)
            && value.workQueue.totalJobs >= 0
            && isSharedBuffer(value.workQueue.buffer)
            && (value.workQueue.chunkSize === undefined
              || (typeof value.workQueue.chunkSize === 'number'
                && Number.isInteger(value.workQueue.chunkSize)
                && value.workQueue.chunkSize >= 1))))
    case 'releaseContext':
      return typeof value.epoch === 'number' && Number.isInteger(value.epoch)
    case 'ping':
      return typeof value.epoch === 'number'
        && Number.isInteger(value.epoch)
        && (value.leaseToken === undefined || typeof value.leaseToken === 'string')
    case 'dispose':
      return true
    default:
      return false
  }
}

export function isComputeWorkerReply(value: unknown): value is ComputeWorkerReply {
  if (!isRecord(value) || typeof value.kind !== 'string') return false
  switch (value.kind) {
    case 'ready':
      return typeof value.protocolVersion === 'number' && Number.isInteger(value.protocolVersion)
    case 'installed':
      return typeof value.protocolVersion === 'number'
        && Number.isInteger(value.protocolVersion)
        && (value.epoch === undefined || (typeof value.epoch === 'number' && Number.isInteger(value.epoch)))
    case 'result':
      return typeof value.epoch === 'number'
        && Number.isInteger(value.epoch)
        && typeof value.batchId === 'number'
        && Number.isInteger(value.batchId)
        && Array.isArray(value.results)
        && value.results.every((result: unknown) => isRecord(result)
          && typeof result.jobIndex === 'number'
          && Number.isInteger(result.jobIndex)
          && 'payload' in result)
    case 'error':
      return typeof value.epoch === 'number'
        && Number.isInteger(value.epoch)
        && typeof value.batchId === 'number'
        && Number.isInteger(value.batchId)
        && (value.phase === 'setup' || value.phase === 'compute')
        && typeof value.message === 'string'
    case 'evicted':
      return typeof value.epoch === 'number' && Number.isInteger(value.epoch)
    default:
      return false
  }
}
