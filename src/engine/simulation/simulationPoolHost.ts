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
 * Simulation worker pool host, Web-Lock parent-death lifecycle, strip
 * partitioning, and multiplexed kernel dispatch (`simulation:tiled`).
 */

import {
  createComputePool,
  planComputePool,
  type ComputeJob,
  type ComputeJobResult,
  type ComputeKernel,
  type ComputePool,
  type ComputePoolOptions,
  type ComputeWorkerSource,
} from '../computePool/pool'
import {
  COMPUTE_LEASE_PING_INTERVAL_MS,
  collectTransferables,
  estimateSetupBytes,
  getRegisteredComputeKernel,
  isComputeWorkerReply,
  registerComputeKernel,
  type ComputeWorkerPort,
  type ComputeWorkerReply,
  type ComputeWorkerRequest,
} from '../computePool/protocol'
import { isSharedMemoryAvailable } from '../computePool/sharedMemory'
import { moveIsMaterialRemoving } from './replayKernel'
import type { ReplayStripJob, ReplayStripResult, ReplayStripSetup } from './tiledReplayDispatch'
import type {
  ModelDeviationClassifyJob,
  ModelDeviationClassifyResult,
  ModelDeviationClassifySetup,
  ModelDeviationRegionsJob,
  ModelDeviationRegionsResult,
  ModelDeviationRegionsSetup,
  ModelTargetStripJob,
  ModelTargetStripResult,
  ModelTargetStripSetup,
} from './tiledVerify'
import type { SimulationGrid, SimulationReplayItem } from './types'

export const DEFAULT_REPLAY_HALO_CELLS = 1

export const TILED_REPLAY_KERNEL_ID = 'simulation:replayStrip'
export const MODEL_TARGET_STRIP_KERNEL_ID = 'simulation:modelTargetStrip'
export const MODEL_DEVIATION_CLASSIFY_KERNEL_ID = 'simulation:modelDeviationClassify'
export const MODEL_DEVIATION_REGIONS_KERNEL_ID = 'simulation:modelDeviationRegions'
export const SIMULATION_TILED_KERNEL_ID = 'simulation:tiled'

export type StripSplitAxis = 'rows' | 'cols'

export interface StripPartition {
  readonly stripIndex: number
  readonly axis: StripSplitAxis
  readonly intColStart: number
  readonly intColEnd: number
  readonly intRowStart: number
  readonly intRowEnd: number
  readonly winColStart: number
  readonly winColEnd: number
  readonly winRowStart: number
  readonly winRowEnd: number
}

type GenericComputePool = ComputePool<unknown, unknown, unknown>
type GenericComputeWorkerSource = ComputeWorkerSource<unknown, unknown, unknown>

let defaultSimulationWorkerSource: GenericComputeWorkerSource | null = null
let defaultSimulationLanBridge: SimulationLanBatchBridge | null = null

const simulationPoolCache = new WeakMap<GenericComputeWorkerSource, Map<string, GenericComputePool>>()
const activeSimulationPools = new Set<GenericComputePool>()
const poolToSource = new WeakMap<GenericComputePool, { readonly source: GenericComputeWorkerSource; readonly key: string }>()
const poolInFlightBatches = new WeakMap<GenericComputePool, number>()
let totalInFlightBatches = 0

const fnKeyIds = new WeakMap<(...args: never[]) => unknown, number>()
let nextFnKeyId = 1

function getFunctionKeyId(fn: ((...args: never[]) => unknown) | undefined): string {
  if (fn === undefined) return ''
  let id = fnKeyIds.get(fn)
  if (id === undefined) {
    id = nextFnKeyId
    nextFnKeyId += 1
    fnKeyIds.set(fn, id)
  }
  return String(id)
}

function poolOptionsCacheKey(options?: ComputePoolOptions): string {
  if (!options) return 'default'
  const mw = options.maxWorkers !== undefined ? String(options.maxWorkers) : ''
  const mb = options.maxBufferBytes !== undefined ? String(options.maxBufferBytes) : ''
  const pw = options.perWorkerBytes !== undefined ? String(options.perWorkerBytes) : ''
  const es = getFunctionKeyId(options.estimateSetupBytes as ((...args: never[]) => unknown) | undefined)
  if (mw === '' && mb === '' && pw === '' && es === '') return 'default'
  return `${mw}|${mb}|${pw}|${es}`
}

export interface SimulationLockManager {
  request(name: string, callback: () => void | Promise<void>): Promise<void>
}

export interface SimulationWorkerSourceOptions {
  readonly locks?: SimulationLockManager | null
  readonly parentLockName?: string
  readonly leasePingIntervalMs?: number
}

const sourceCleanupMap = new WeakMap<GenericComputeWorkerSource, () => void>()
const activeSourceCleanups = new Set<() => void>()

function generateSimulationParentLockName(): string {
  const cryptoObj = typeof crypto !== 'undefined' ? crypto : undefined
  if (cryptoObj && typeof cryptoObj.randomUUID === 'function') {
    return `purecut-sim-parent-${cryptoObj.randomUUID()}`
  }
  return `purecut-sim-parent-${Math.random().toString(36).slice(2)}-${Date.now().toString(36)}`
}

function resolveDefaultSimulationLocks(): SimulationLockManager | null {
  if (typeof navigator === 'undefined') return null
  const locks = (navigator as { locks?: unknown }).locks
  if (locks !== null && typeof locks === 'object' && typeof (locks as SimulationLockManager).request === 'function') {
    return locks as SimulationLockManager
  }
  return null
}

export interface SimulationWorkerLike {
  postMessage(message: unknown, transfer?: Transferable[]): void
  onmessage: ((event: { data: unknown }) => void) | null
  onmessageerror?: ((event: unknown) => void) | null
  onerror?: ((event: unknown) => void) | null
  terminate(): void
}

/**
 * Wrap a browser `Worker` factory in a `ComputeWorkerSource` without referencing
 * global `Worker` directly inside `src/engine/simulation/`.
 *
 * Awaits `navigator.locks.request` grant BEFORE marking `parentLockActive = true`
 * or posting any `install` carrying `parentLockName`, and mints a fresh lock
 * name on each lock cycle.
 */
export function createSimulationWorkerSource(
  workerFactory: () => SimulationWorkerLike,
  availableParallelism?: number,
  options: SimulationWorkerSourceOptions = {},
): ComputeWorkerSource<unknown, unknown, unknown> {
  const locks = options.locks !== undefined ? options.locks : resolveDefaultSimulationLocks()
  const leasePingIntervalMs = options.leasePingIntervalMs ?? COMPUTE_LEASE_PING_INTERVAL_MS

  let lockCycle = 0
  let currentParentLockName = options.parentLockName ?? generateSimulationParentLockName()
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

  const cleanup = (): void => {
    releaseLockAndStopPings()
    for (const port of [...livePorts]) {
      port.terminate()
    }
    livePorts.clear()
    activeSourceCleanups.delete(cleanup)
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
      : generateSimulationParentLockName()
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
          if (myGen !== lockGen || livePorts.size === 0) {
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

  const source: ComputeWorkerSource<unknown, unknown, unknown> = {
    availableParallelism,
    supportsSharedMemory: isSharedMemoryAvailable(),
    create: <TSetup, TJob, TResult>(): ComputeWorkerPort<TSetup, TJob, TResult> => {
      activeSourceCleanups.add(cleanup)
      const worker = workerFactory()
      let replyHandler: ((reply: ComputeWorkerReply<TResult>) => void) | null = null
      let failureHandler: ((error: Error) => void) | null = null
      const bufferedReplies: ComputeWorkerReply<TResult>[] = []
      let bufferedFailure: Error | null = null
      let terminated = false
      let outboundPending = false
      let outboundChain: Promise<void> = Promise.resolve()

      const managed = {
        sendPing(): void {
          if (terminated) return
          try {
            worker.postMessage({ kind: 'ping', epoch: 0 })
          } catch {
            // Best-effort lease heartbeat.
          }
        },
        terminate(): void {
          if (terminated) return
          terminated = true
          livePorts.delete(managed)
          if (livePorts.size === 0) {
            releaseLockAndStopPings()
            activeSourceCleanups.delete(cleanup)
          }
          try {
            worker.terminate()
          } catch {
            // Best-effort worker termination.
          }
        },
      }

      const shutdown = (error: Error): void => {
        if (terminated) return
        managed.terminate()
        if (failureHandler !== null) failureHandler(error)
        else bufferedFailure = error
      }

      livePorts.add(managed)
      if (locks === null) startPingLoop()
      else void ensureParentLock()

      worker.onmessage = (event: { data: unknown }) => {
        if (terminated) return
        if (!isComputeWorkerReply(event.data)) {
          shutdown(new Error('simulation sub-worker sent malformed reply'))
          return
        }
        const reply = event.data as ComputeWorkerReply<TResult>
        if (replyHandler !== null) replyHandler(reply)
        else bufferedReplies.push(reply)
      }
      worker.onerror = (event) => {
        const msg = event && typeof event === 'object' && 'message' in event
          ? String((event as { message?: unknown }).message)
          : 'simulation sub-worker error'
        shutdown(new Error(msg))
      }
      worker.onmessageerror = () => {
        shutdown(new Error('simulation sub-worker message deserialisation failed'))
      }

      return {
        post(message: ComputeWorkerRequest<TSetup, TJob>, transfer: readonly ArrayBuffer[]): void {
          if (terminated) throw new Error('simulation sub-worker is terminated')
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
            if (terminated) return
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
  }

  sourceCleanupMap.set(source, cleanup)
  return source
}

export function hasInFlightSimulationPoolBatch(): boolean {
  return totalInFlightBatches > 0
}

export function releaseSimulationPoolContexts(
  source?: ComputeWorkerSource<unknown, unknown, unknown> | null,
): void {
  if (source === null) return
  if (source !== undefined) {
    const byOptions = simulationPoolCache.get(source)
    if (!byOptions) return
    for (const pool of byOptions.values()) {
      if ((poolInFlightBatches.get(pool) ?? 0) > 0) continue
      pool.releaseContext()
    }
    return
  }
  for (const pool of activeSimulationPools) {
    if ((poolInFlightBatches.get(pool) ?? 0) > 0) continue
    pool.releaseContext()
  }
}

export async function disposeSimulationPools(
  source?: ComputeWorkerSource<unknown, unknown, unknown> | null,
): Promise<void> {
  if (source === null) return
  if (source !== undefined) {
    const byOptions = simulationPoolCache.get(source)
    simulationPoolCache.delete(source)
    const pools = byOptions ? [...byOptions.values()] : []
    byOptions?.clear()
    for (const pool of pools) {
      activeSimulationPools.delete(pool)
      try {
        await pool.dispose()
      } catch {
        // Best-effort pool disposal.
      }
    }
    sourceCleanupMap.get(source)?.()
    return
  }
  const pools = [...activeSimulationPools]
  activeSimulationPools.clear()
  for (const pool of pools) {
    const entry = poolToSource.get(pool)
    if (entry) {
      simulationPoolCache.get(entry.source)?.delete(entry.key)
    }
    try {
      await pool.dispose()
    } catch {
      // Best-effort pool disposal.
    }
  }
  for (const cleanup of [...activeSourceCleanups]) {
    cleanup()
  }
}

export function setDefaultSimulationWorkerSource(
  source: ComputeWorkerSource<unknown, unknown, unknown> | null,
): void {
  const previous = defaultSimulationWorkerSource
  defaultSimulationWorkerSource = source
  if (previous !== null && previous !== source) {
    void disposeSimulationPools(previous)
  }
}

export function getDefaultSimulationWorkerSource(): ComputeWorkerSource<unknown, unknown, unknown> | null {
  return defaultSimulationWorkerSource
}

export interface SimulationLanBatchBridge {
  hasActivePeers(): boolean
  getRecommendedStripCount?(axisLength: number): number
  runSimulationTiledBatch<TJob extends SimulationTiledJob, TResult extends SimulationTiledResult>(
    subSetup: SimulationTiledSetup,
    jobs: readonly ComputeJob<TJob>[],
    options: {
      readonly kernel?: ComputeKernel<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult>
      readonly localPool?: ComputePool<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult> | null
      readonly localSource: GenericComputeWorkerSource | null
      readonly poolOptions?: ComputePoolOptions
      readonly contextKey?: string
      readonly signal?: AbortSignal
    },
  ): Promise<readonly ComputeJobResult<TResult>[] | null>
}

export function setDefaultSimulationLanBridge(bridge: SimulationLanBatchBridge | null): void {
  defaultSimulationLanBridge = bridge
}

export function getDefaultSimulationLanBridge(): SimulationLanBatchBridge | null {
  return defaultSimulationLanBridge
}

// ── Dominant-Axis Partitioning, Halo Wrap & Hashing Helpers ─────────────────

export function chooseStripSplitAxis(items: readonly SimulationReplayItem[]): StripSplitAxis {
  let sumAbsDx = 0
  let sumAbsDy = 0
  for (let i = 0; i < items.length; i += 1) {
    const moves = items[i].toolpath.moves
    for (let j = 0; j < moves.length; j += 1) {
      const move = moves[j]
      if (!moveIsMaterialRemoving(move)) continue
      sumAbsDx += Math.abs(move.to.x - move.from.x)
      sumAbsDy += Math.abs(move.to.y - move.from.y)
    }
  }
  return sumAbsDx >= sumAbsDy ? 'rows' : 'cols'
}

export function wrapGridIndex(index: number, count: number, periodic: boolean): number {
  if (count <= 0) return 0
  if (periodic) {
    const mod = index % count
    return mod < 0 ? mod + count : mod
  }
  return index < 0 ? 0 : index >= count ? count - 1 : index
}

export function readHaloCellHeight(
  topZ: Float32Array,
  cols: number,
  rows: number,
  col: number,
  row: number,
  wrap?: SimulationGrid['wrap'],
): number {
  const c = wrapGridIndex(col, cols, wrap?.axis === 'x')
  const r = wrapGridIndex(row, rows, wrap?.axis === 'y')
  return topZ[r * cols + c]
}

export function planStripPartitions(
  cols: number,
  rows: number,
  axis: StripSplitAxis,
  requestedStrips: number,
  haloCells: number = DEFAULT_REPLAY_HALO_CELLS,
): readonly StripPartition[] {
  const axisLen = axis === 'rows' ? rows : cols
  const stripCount = Math.max(1, Math.min(axisLen, Math.floor(requestedStrips)))
  const halo = Math.max(0, Math.floor(haloCells))
  const baseSize = Math.floor(axisLen / stripCount)
  const remainder = axisLen % stripCount
  const partitions: StripPartition[] = []
  let cursor = 0

  for (let stripIndex = 0; stripIndex < stripCount; stripIndex += 1) {
    const span = baseSize + (stripIndex < remainder ? 1 : 0)
    const intStart = cursor
    const intEnd = cursor + span - 1
    cursor += span

    if (axis === 'rows') {
      partitions.push({
        stripIndex,
        axis,
        intColStart: 0,
        intColEnd: cols - 1,
        intRowStart: intStart,
        intRowEnd: intEnd,
        winColStart: 0,
        winColEnd: cols - 1,
        winRowStart: Math.max(0, intStart - halo),
        winRowEnd: Math.min(rows - 1, intEnd + halo),
      })
    } else {
      partitions.push({
        stripIndex,
        axis,
        intColStart: intStart,
        intColEnd: intEnd,
        intRowStart: 0,
        intRowEnd: rows - 1,
        winColStart: Math.max(0, intStart - halo),
        winColEnd: Math.min(cols - 1, intEnd + halo),
        winRowStart: 0,
        winRowEnd: rows - 1,
      })
    }
  }
  return partitions
}

export function hashMixNumber(hash: number, value: number): number {
  const intVal = Number.isFinite(value) ? Math.imul(Math.floor(value * 1e6) | 0, 1) : 0x7f7f7f7f
  hash ^= intVal & 0xffff
  hash = Math.imul(hash, 0x01000193)
  hash ^= (intVal >>> 16) & 0xffff
  return Math.imul(hash, 0x01000193)
}

export function hashMixTypedArray(hash: number, view: ArrayBufferView): number {
  const byteLen = view.byteLength
  hash = hashMixNumber(hash, byteLen)
  const wordCount = byteLen >>> 2
  const words = new Uint32Array(view.buffer, view.byteOffset, wordCount)
  for (let i = 0; i < words.length; i += 1) {
    hash ^= words[i]
    hash = Math.imul(hash, 0x01000193)
  }
  const tailStart = wordCount << 2
  if (tailStart < byteLen) {
    const bytes = new Uint8Array(view.buffer, view.byteOffset + tailStart, byteLen - tailStart)
    for (let i = 0; i < bytes.length; i += 1) {
      hash ^= bytes[i]
      hash = Math.imul(hash, 0x01000193)
    }
  }
  return hash >>> 0
}

// ── Multiplexed Tiled Simulation Kernel & Batch Runner ──────────────────────

export type SimulationTiledSubKernelId =
  | typeof TILED_REPLAY_KERNEL_ID
  | typeof MODEL_TARGET_STRIP_KERNEL_ID
  | typeof MODEL_DEVIATION_CLASSIFY_KERNEL_ID
  | typeof MODEL_DEVIATION_REGIONS_KERNEL_ID

export type SimulationTiledSetup =
  | { readonly subKernelId: typeof TILED_REPLAY_KERNEL_ID; readonly subSetup: ReplayStripSetup }
  | { readonly subKernelId: typeof MODEL_TARGET_STRIP_KERNEL_ID; readonly subSetup: ModelTargetStripSetup }
  | { readonly subKernelId: typeof MODEL_DEVIATION_CLASSIFY_KERNEL_ID; readonly subSetup: ModelDeviationClassifySetup }
  | { readonly subKernelId: typeof MODEL_DEVIATION_REGIONS_KERNEL_ID; readonly subSetup: ModelDeviationRegionsSetup }

export type SimulationTiledJob =
  | ReplayStripJob
  | ModelTargetStripJob
  | ModelDeviationClassifyJob
  | ModelDeviationRegionsJob

export type SimulationTiledResult =
  | ReplayStripResult
  | ModelTargetStripResult
  | ModelDeviationClassifyResult
  | ModelDeviationRegionsResult

function resolveTiledSubKernel(
  subKernelId: SimulationTiledSubKernelId,
): ComputeKernel<SimulationTiledSetup['subSetup'], SimulationTiledJob, SimulationTiledResult> {
  const registered = getRegisteredComputeKernel(subKernelId)
  if (registered === undefined) {
    throw new Error(`simulation tiled multiplex: sub-kernel ${subKernelId} is not registered`)
  }
  return registered as unknown as ComputeKernel<
    SimulationTiledSetup['subSetup'],
    SimulationTiledJob,
    SimulationTiledResult
  >
}

function inferSubKernelId(
  sample: unknown,
  jobPayload: unknown,
): SimulationTiledSubKernelId | null {
  if (!sample || typeof sample !== 'object' || !jobPayload || typeof jobPayload !== 'object') return null
  if ('interiorTopZ' in sample && 'intRowStart' in jobPayload) return TILED_REPLAY_KERNEL_ID
  if ('heights' in sample && 'rowStart' in jobPayload) return MODEL_TARGET_STRIP_KERNEL_ID
  if ('cellClasses' in sample && 'rowStart' in jobPayload) return MODEL_DEVIATION_CLASSIFY_KERNEL_ID
  if ('stripLabels' in sample && 'rowStart' in jobPayload) return MODEL_DEVIATION_REGIONS_KERNEL_ID
  return null
}

function resultMatchesSubKernel(sample: unknown, subKernelId: SimulationTiledSubKernelId): boolean {
  if (!sample || typeof sample !== 'object') return false
  switch (subKernelId) {
    case TILED_REPLAY_KERNEL_ID: return 'interiorTopZ' in sample
    case MODEL_TARGET_STRIP_KERNEL_ID: return 'heights' in sample
    case MODEL_DEVIATION_CLASSIFY_KERNEL_ID: return 'cellClasses' in sample && 'deviation' in sample
    case MODEL_DEVIATION_REGIONS_KERNEL_ID: return 'stripLabels' in sample && 'components' in sample
  }
}

export const SIMULATION_TILED_MULTIPLEX_KERNEL: ComputeKernel<
  SimulationTiledSetup,
  SimulationTiledJob,
  SimulationTiledResult
> = {
  kernelId: SIMULATION_TILED_KERNEL_ID,

  estimateSetupBytes(setup) {
    const sub = resolveTiledSubKernel(setup.subKernelId)
    return sub.estimateSetupBytes ? sub.estimateSetupBytes(setup.subSetup) : estimateSetupBytes(setup.subSetup)
  },

  estimatePerWorkerBytes(setup) {
    const sub = resolveTiledSubKernel(setup.subKernelId)
    if (sub.estimatePerWorkerBytes) return sub.estimatePerWorkerBytes(setup.subSetup)
    return sub.estimateSetupBytes ? sub.estimateSetupBytes(setup.subSetup) : estimateSetupBytes(setup.subSetup)
  },

  resultTransfer(results) {
    if (results.length === 0) return []
    const sample = results[0].payload
    let subId: SimulationTiledSubKernelId | null = null
    if ('interiorTopZ' in sample) subId = TILED_REPLAY_KERNEL_ID
    else if ('heights' in sample) subId = MODEL_TARGET_STRIP_KERNEL_ID
    else if ('cellClasses' in sample) subId = MODEL_DEVIATION_CLASSIFY_KERNEL_ID
    else if ('stripLabels' in sample) subId = MODEL_DEVIATION_REGIONS_KERNEL_ID
    if (subId !== null) {
      const sub = getRegisteredComputeKernel(subId)
      if (sub?.resultTransfer) {
        return sub.resultTransfer(results as readonly ComputeJobResult<unknown>[])
      }
    }
    return collectTransferables(results)
  },

  validateResult(result, expectedJob, setup?: SimulationTiledSetup) {
    if (!result || !expectedJob || result.jobIndex !== expectedJob.jobIndex) return false
    const subId = setup ? setup.subKernelId : inferSubKernelId(result.payload, expectedJob.payload)
    if (subId === null || !resultMatchesSubKernel(result.payload, subId)) return false
    const sub = resolveTiledSubKernel(subId) as unknown as {
      validateResult?(
        r: ComputeJobResult<SimulationTiledResult>,
        j: ComputeJob<SimulationTiledJob>,
        s?: SimulationTiledSetup['subSetup'],
      ): boolean
    }
    return sub.validateResult ? sub.validateResult(result, expectedJob, setup?.subSetup) : true
  },

  create(setup) {
    const sub = resolveTiledSubKernel(setup.subKernelId)
    return sub.create(setup.subSetup)
  },
}

registerComputeKernel(SIMULATION_TILED_MULTIPLEX_KERNEL)

function getOrCreateSimulationPool(
  source: GenericComputeWorkerSource,
  poolOptions?: ComputePoolOptions,
): ComputePool<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult> {
  let byOptions = simulationPoolCache.get(source)
  if (byOptions === undefined) {
    byOptions = new Map<string, GenericComputePool>()
    simulationPoolCache.set(source, byOptions)
  }
  const key = poolOptionsCacheKey(poolOptions)
  let pool = byOptions.get(key)
  if (pool === undefined) {
    pool = createComputePool(
      SIMULATION_TILED_MULTIPLEX_KERNEL,
      source as ComputeWorkerSource<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult>,
      poolOptions,
    ) as GenericComputePool
    byOptions.set(key, pool)
    activeSimulationPools.add(pool)
    poolToSource.set(pool, { source, key })
  }
  return pool as ComputePool<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult>
}

export interface SimulationBatchDispatchOptions {
  readonly contextKey?: string
  readonly signal?: AbortSignal
  readonly lanBridge?: SimulationLanBatchBridge | null
}

export async function runSimulationTiledBatch<TJob extends SimulationTiledJob, TResult extends SimulationTiledResult>(
  source: GenericComputeWorkerSource | null,
  poolOptions: ComputePoolOptions | undefined,
  subSetup: SimulationTiledSetup,
  jobs: readonly ComputeJob<TJob>[],
  dispatchOptions: SimulationBatchDispatchOptions = {},
): Promise<readonly ComputeJobResult<TResult>[]> {
  const lanBridge = dispatchOptions.lanBridge !== undefined
    ? dispatchOptions.lanBridge
    : defaultSimulationLanBridge
  if (lanBridge && lanBridge.hasActivePeers() && jobs.length >= 2) {
    const localPool = source !== null ? getOrCreateSimulationPool(source, poolOptions) : null
    const routed = await lanBridge.runSimulationTiledBatch<TJob, TResult>(subSetup, jobs, {
      kernel: SIMULATION_TILED_MULTIPLEX_KERNEL,
      localPool,
      localSource: source,
      poolOptions,
      contextKey: dispatchOptions.contextKey,
      signal: dispatchOptions.signal,
    })
    if (routed !== null) {
      return routed
    }
  }

  const batchContext = {
    setup: subSetup,
    ...(dispatchOptions.contextKey !== undefined ? { contextKey: dispatchOptions.contextKey } : {}),
    ...(dispatchOptions.signal !== undefined ? { signal: dispatchOptions.signal } : {}),
  }
  if (source === null) {
    const serialPool = createComputePool(
      SIMULATION_TILED_MULTIPLEX_KERNEL,
      null,
      poolOptions,
    )
    try {
      const results = await serialPool.runBatch(jobs, batchContext)
      return results as readonly ComputeJobResult<TResult>[]
    } finally {
      await serialPool.dispose()
    }
  }
  const pool = getOrCreateSimulationPool(source, poolOptions)
  totalInFlightBatches += 1
  poolInFlightBatches.set(pool, (poolInFlightBatches.get(pool) ?? 0) + 1)
  try {
    const results = await pool.runBatch(jobs, batchContext)
    return results as readonly ComputeJobResult<TResult>[]
  } finally {
    const remaining = Math.max(0, (poolInFlightBatches.get(pool) ?? 1) - 1)
    poolInFlightBatches.set(pool, remaining)
    totalInFlightBatches = Math.max(0, totalInFlightBatches - 1)
  }
}

export function planRecommendedStripCount(
  axisLength: number,
  workerSource?: ComputeWorkerSource<unknown, unknown, unknown> | null,
): number {
  const plan = planComputePool({
    jobCount: axisLength,
    availableParallelism: workerSource?.availableParallelism ?? null,
    perWorkerBytes: 0,
  })
  return plan.workers
}

export interface TypedArraySliceable<T> {
  readonly length: number
  subarray(start?: number, end?: number): T
  slice(start?: number, end?: number): T
  set(array: T, offset?: number): void
}

export function extractWindowSlice<T extends TypedArraySliceable<T>>(
  src: T,
  fullCols: number,
  winColStart: number,
  winColEnd: number,
  winRowStart: number,
  winRowEnd: number,
  ctor: new (length: number) => T,
): T {
  const winCols = winColEnd - winColStart + 1
  const winRows = winRowEnd - winRowStart + 1
  if (winColStart === 0 && winCols === fullCols) {
    return src.slice(winRowStart * fullCols, (winRowEnd + 1) * fullCols)
  }
  const out = new ctor(winCols * winRows)
  for (let r = 0; r < winRows; r += 1) {
    const srcStart = (winRowStart + r) * fullCols + winColStart
    out.set(src.subarray(srcStart, srcStart + winCols), r * winCols)
  }
  return out
}

export function sliceInterior<T extends TypedArraySliceable<T>>(
  winBuf: T,
  winColStart: number,
  winRowStart: number,
  winStride: number,
  intColStart: number,
  intColEnd: number,
  intRowStart: number,
  intRowEnd: number,
  strideScale: number,
  ctor: new (length: number) => T,
): T {
  const intCols = intColEnd - intColStart + 1
  const intRows = intRowEnd - intRowStart + 1
  const out = new ctor(intCols * intRows * strideScale)
  if (intColStart === winColStart && intCols === winStride) {
    const srcStart = (intRowStart - winRowStart) * winStride * strideScale
    out.set(winBuf.subarray(srcStart, srcStart + intCols * intRows * strideScale))
    return out
  }
  for (let r = 0; r < intRows; r += 1) {
    const srcRow = intRowStart + r - winRowStart
    const srcOff = (srcRow * winStride + (intColStart - winColStart)) * strideScale
    out.set(winBuf.subarray(srcOff, srcOff + intCols * strideScale), r * intCols * strideScale)
  }
  return out
}
