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
 * Bounded `#675`-safe tile worker pool for surface compute (Contract 02 §2).
 *
 * Mirrors the `#1115` `rotaryAnglePool.ts` architecture:
 * - Zero `SharedArrayBuffer`, zero DOM/Node globals.
 * - Worker count: `min(tileCount, 8, max(1, availableParallelism - 2))`,
 *   capped by a pre-dispatch `512 MiB` typed-array memory budget.
 * - Unknown `availableParallelism` runs serially rather than guessing.
 * - Deterministic `(epoch, batchId, taskIndex)` assembly: stale epochs/batches
 *   are dropped, duplicate/unexpected task indices fail, and arrival order
 *   never reaches the output.
 * - Startup/install/send/worker-death failures degrade cleanly to serial;
 *   computation errors propagate as errors.
 */

import {
  assembleSurfaceCurvatureFieldFromTiles,
  buildSurfaceCurvatureField,
  computeCurvatureSigmaCells,
} from './surfaceCurvatureField'
import type { SurfaceCurvatureField } from './surfaceCurvatureField'
import {
  DEFAULT_SURFACE_TILE_SIZE,
  SURFACE_COMPUTE_PROTOCOL_VERSION,
  copySurfaceComputeSetup,
  createSurfaceComputeKernel,
  partitionSurfaceTiles,
  surfaceComputeSetupBytes,
  surfaceComputeSetupTransfer,
  surfaceSetupSigmaAndHalo,
} from './surfaceComputeProtocol'
import type {
  SurfaceComputeSetupPayload,
  SurfaceComputeTileJob,
  SurfaceComputeTileResult,
  SurfaceComputeWorkerReply,
  SurfaceComputeWorkerRequest,
} from './surfaceComputeProtocol'

export const MAX_SURFACE_COMPUTE_WORKERS = 8
export const SURFACE_COMPUTE_POOL_BUDGET_BYTES = 512 * 1024 * 1024

export interface SurfaceComputeWorkerPort {
  post(message: SurfaceComputeWorkerRequest, transfer: readonly ArrayBuffer[]): void
  onReply(handler: (reply: SurfaceComputeWorkerReply) => void): void
  onFailure(handler: (error: Error) => void): void
  terminate(): void | Promise<void>
}

export interface SurfaceComputeWorkerSource {
  readonly availableParallelism?: number
  create(index: number): SurfaceComputeWorkerPort
}

export interface SurfaceComputePoolOptions {
  readonly maxWorkers?: number
  readonly maxBufferBytes?: number
}

export interface SurfaceComputePoolStats {
  readonly mode: 'serial' | 'parallel'
  readonly workers: number
  readonly fallback: 'none' | 'startup'
  readonly setupBytes: number
  readonly batches: number
  readonly rejectedReplies: number
}

export interface SurfaceComputeWorkerPlan {
  readonly workers: number
  readonly availableParallelism: number | null
  readonly perWorkerBytes: number
  readonly budgetWorkers: number
  readonly reason:
    | 'parallel'
    | 'serial-unknown-concurrency'
    | 'serial-one-tile'
    | 'serial-cores'
    | 'serial-budget'
}

export interface SurfaceWorkerCharge {
  readonly setup: number
  readonly blurScratch: number
  readonly tileOutputs: number
}

export interface SurfaceComputePool {
  runBatch(jobs: readonly SurfaceComputeTileJob[]): Promise<readonly SurfaceComputeTileResult[]>
  stats(): SurfaceComputePoolStats
  dispose(): Promise<void>
}

export function planSurfaceComputePool(input: {
  readonly tileCount: number
  readonly availableParallelism?: number | null
  readonly perWorkerBytes: number
  readonly maxWorkers?: number
  readonly maxBufferBytes?: number
}): SurfaceComputeWorkerPlan {
  const maxWorkers = Math.max(
    1,
    Math.min(MAX_SURFACE_COMPUTE_WORKERS, Math.floor(input.maxWorkers ?? MAX_SURFACE_COMPUTE_WORKERS)),
  )
  const maxBufferBytes = Math.max(0, input.maxBufferBytes ?? SURFACE_COMPUTE_POOL_BUDGET_BYTES)
  const perWorkerBytes = Math.max(0, input.perWorkerBytes)
  const parallelism = input.availableParallelism
  const known = typeof parallelism === 'number' && Number.isFinite(parallelism) && parallelism >= 1
  const cores = known ? Math.max(1, Math.floor(parallelism) - 2) : 0
  const budgetWorkers = perWorkerBytes > 0 ? Math.max(1, Math.floor(maxBufferBytes / perWorkerBytes)) : 1
  const tiles = Math.max(0, Math.floor(input.tileCount))
  const workers = Math.max(1, Math.min(tiles, maxWorkers, cores, budgetWorkers))
  const reason: SurfaceComputeWorkerPlan['reason'] = workers > 1
    ? 'parallel'
    : tiles < 2
      ? 'serial-one-tile'
      : !known
        ? 'serial-unknown-concurrency'
        : cores < 2
          ? 'serial-cores'
          : 'serial-budget'
  return {
    workers,
    availableParallelism: known ? Math.floor(parallelism) : null,
    perWorkerBytes,
    budgetWorkers,
    reason,
  }
}

export function surfaceWorkerCharge(setup: SurfaceComputeSetupPayload): SurfaceWorkerCharge {
  const { halo } = surfaceSetupSigmaAndHalo(setup)
  const tileW = Math.min(setup.width, Math.max(1, setup.tileSize))
  const tileH = Math.min(setup.height, Math.max(1, setup.tileSize))
  const paddedW = Math.min(setup.width, tileW + 2 * halo)
  const paddedH = Math.min(setup.height, tileH + 2 * halo)
  return {
    setup: surfaceComputeSetupBytes(setup),
    // Two Float32 padded scratch buffers (`horiz` + `smoothPad`) live per worker.
    blurScratch: paddedW * paddedH * 4 * 2,
    // Five interior Float32 outputs (`smoothedZ`, `gradX`, `gradY`, `kappa1`, `kappa2`).
    tileOutputs: tileW * tileH * 4 * 5,
  }
}

export function estimateSurfaceWorkerBytes(setup: SurfaceComputeSetupPayload): number {
  const charge = surfaceWorkerCharge(setup)
  return charge.setup + charge.blurScratch + charge.tileOutputs
}

const SETUP_FAILURE_PREFIX = 'surface compute pool: setup failure:'

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function surfaceSetupFailure(error: unknown): Error {
  return new Error(`${SETUP_FAILURE_PREFIX} ${errorMessage(error)}`)
}

export function isSurfaceSetupFailure(error: unknown): boolean {
  return error instanceof Error && error.message.startsWith(SETUP_FAILURE_PREFIX)
}

function asSurfaceSetupFailure(error: unknown): Error {
  return isSurfaceSetupFailure(error) ? error as Error : surfaceSetupFailure(error)
}

function observed<T>(promise: Promise<T>): Promise<T> {
  void promise.catch(() => {})
  return promise
}

interface ActiveTileBatch {
  readonly id: number
  readonly jobs: readonly SurfaceComputeTileJob[]
  readonly jobsByIndex: Map<number, SurfaceComputeTileJob>
  readonly collected: Map<number, SurfaceComputeTileResult>
  readonly missing: Set<number>[]
  pendingWorkers: number
  settled: boolean
  resolve: (results: readonly SurfaceComputeTileResult[]) => void
  reject: (error: Error) => void
}

interface InstallWait {
  readonly pending: Set<number>
  resolve: () => void
  reject: (error: Error) => void
}

function isValidTileResult(
  result: SurfaceComputeTileResult,
  expectedJob: SurfaceComputeTileJob,
): boolean {
  const len = expectedJob.tileWidth * expectedJob.tileHeight
  return result.x0 === expectedJob.x0
    && result.y0 === expectedJob.y0
    && result.tileWidth === expectedJob.tileWidth
    && result.tileHeight === expectedJob.tileHeight
    && result.smoothedZ instanceof Float32Array && result.smoothedZ.length === len
    && result.gradX instanceof Float32Array && result.gradX.length === len
    && result.gradY instanceof Float32Array && result.gradY.length === len
    && result.kappa1 instanceof Float32Array && result.kappa1.length === len
    && result.kappa2 instanceof Float32Array && result.kappa2.length === len
}

export function createSurfaceComputePool(
  setup: SurfaceComputeSetupPayload,
  source: SurfaceComputeWorkerSource,
  options: SurfaceComputePoolOptions = {},
): SurfaceComputePool {
  const maxWorkers = options.maxWorkers ?? MAX_SURFACE_COMPUTE_WORKERS
  const maxBufferBytes = options.maxBufferBytes ?? SURFACE_COMPUTE_POOL_BUDGET_BYTES
  const ports: SurfaceComputeWorkerPort[] = []
  let serialKernel: ReturnType<typeof createSurfaceComputeKernel> | null = null
  const runSerial = (jobs: readonly SurfaceComputeTileJob[]): readonly SurfaceComputeTileResult[] => {
    serialKernel ??= createSurfaceComputeKernel(setup)
    return serialKernel.run(jobs)
  }

  let epoch = 1
  let mode: SurfaceComputePoolStats['mode'] = 'serial'
  let fallback: SurfaceComputePoolStats['fallback'] = 'none'
  let setupBytes = 0
  let batches = 0
  let rejectedReplies = 0
  let disposed = false
  let installed = false
  let serialMode = false
  let batchCounter = 0
  let active: ActiveTileBatch | null = null
  let installWait: InstallWait | null = null

  const stats = (): SurfaceComputePoolStats => ({
    mode,
    workers: ports.length,
    fallback,
    setupBytes,
    batches,
    rejectedReplies,
  })

  const degrade = (): void => {
    if (disposed) return
    mode = 'serial'
    fallback = 'startup'
    epoch += 1
    serialMode = true
    for (const port of ports) {
      try {
        port.terminate()
      } catch {
        // Best-effort worker teardown on fallback.
      }
    }
    ports.length = 0
    installed = false
  }

  const rejectInstall = (error: Error): void => {
    const wait = installWait
    if (wait === null) return
    installWait = null
    wait.reject(error)
  }

  const rejectBatch = (error: Error): void => {
    const batch = active
    if (batch === null || batch.settled) return
    batch.settled = true
    active = null
    batch.reject(error)
  }

  const onReply = (workerIndex: number, reply: SurfaceComputeWorkerReply): void => {
    if (disposed) return
    switch (reply.kind) {
      case 'ready':
        return
      case 'installed': {
        const wait = installWait
        if (wait !== null) {
          wait.pending.delete(workerIndex)
          if (wait.pending.size === 0) {
            installWait = null
            wait.resolve()
          }
        }
        return
      }
      case 'error': {
        if (reply.epoch !== epoch) {
          rejectedReplies += 1
          return
        }
        const message = `surface compute worker: ${reply.message}`
        if (reply.phase === 'install') {
          if (installWait !== null) rejectInstall(surfaceSetupFailure(message))
          else rejectBatch(surfaceSetupFailure(message))
          return
        }
        const batch = active
        if (batch === null || reply.batchId !== batch.id) {
          rejectedReplies += 1
          return
        }
        rejectBatch(new Error(message))
        return
      }
      case 'result': {
        if (reply.epoch !== epoch) {
          rejectedReplies += 1
          return
        }
        const batch = active
        if (batch === null || batch.settled || reply.batchId !== batch.id) {
          rejectedReplies += 1
          return
        }
        const missing = batch.missing[workerIndex]
        if (missing === undefined) {
          rejectBatch(new Error(
            `surface compute pool: reply arrived from worker ${workerIndex} with no assigned jobs in batch ${batch.id}`,
          ))
          return
        }
        for (const result of reply.results) {
          const taskIndex = result.taskIndex
          if (!Number.isInteger(taskIndex)) {
            rejectBatch(new Error(`surface compute pool: worker ${workerIndex} returned non-integer taskIndex ${taskIndex}`))
            return
          }
          if (!missing.has(taskIndex)) {
            rejectBatch(new Error(
              `surface compute pool: worker ${workerIndex} returned task ${taskIndex}`
              + (batch.collected.has(taskIndex) ? ' (duplicate result)' : ' which it was not assigned'),
            ))
            return
          }
          const job = batch.jobsByIndex.get(taskIndex)
          if (job === undefined || !isValidTileResult(result, job)) {
            rejectBatch(new Error(`surface compute pool: malformed tile result for task ${taskIndex}`))
            return
          }
          missing.delete(taskIndex)
          batch.collected.set(taskIndex, result)
        }
        if (missing.size > 0) return
        batch.pendingWorkers -= 1
        if (batch.pendingWorkers > 0) return

        // Deterministic assembly by job order, never by worker arrival order.
        const ordered: SurfaceComputeTileResult[] = []
        for (const job of batch.jobs) {
          const result = batch.collected.get(job.taskIndex)
          if (result === undefined) {
            rejectBatch(new Error(`surface compute pool: missing result for task ${job.taskIndex}`))
            return
          }
          ordered.push(result)
        }
        batch.settled = true
        active = null
        batch.resolve(ordered)
        return
      }
      default:
        return
    }
  }

  const workerFailed = (workerIndex: number, error: Error): void => {
    if (disposed) return
    void ports[workerIndex]?.terminate()
    if (installWait !== null) {
      rejectInstall(surfaceSetupFailure(error))
      return
    }
    if (active !== null) {
      rejectBatch(surfaceSetupFailure(error))
      degrade()
      return
    }
    degrade()
  }

  const install = async (workerCount: number): Promise<void> => {
    try {
      for (let index = 0; index < workerCount; index += 1) {
        let port: SurfaceComputeWorkerPort
        try {
          port = source.create(index)
        } catch (error) {
          throw surfaceSetupFailure(error)
        }
        port.onReply((reply) => onReply(index, reply))
        port.onFailure((error) => workerFailed(index, error))
        ports.push(port)
      }
      const wait = observed(new Promise<void>((resolve, reject) => {
        installWait = { pending: new Set(ports.map((_, idx) => idx)), resolve, reject }
      }))
      for (let index = 0; index < ports.length; index += 1) {
        const copy = copySurfaceComputeSetup(setup)
        ports[index].post({
          kind: 'install',
          protocolVersion: SURFACE_COMPUTE_PROTOCOL_VERSION,
          epoch,
          setup: copy,
        }, surfaceComputeSetupTransfer(copy))
      }
      await wait
    } catch (error) {
      if (disposed) throw error
      rejectInstall(asSurfaceSetupFailure(error))
      throw asSurfaceSetupFailure(error)
    }
    installed = true
    setupBytes = surfaceComputeSetupBytes(setup)
    mode = 'parallel'
  }

  const dispatch = async (
    jobs: readonly SurfaceComputeTileJob[],
    workerCount: number,
  ): Promise<readonly SurfaceComputeTileResult[]> => {
    batchCounter += 1
    const batchId = batchCounter
    const assignments: SurfaceComputeTileJob[][] = Array.from({ length: workerCount }, () => [])
    const jobsByIndex = new Map<number, SurfaceComputeTileJob>()
    jobs.forEach((job, position) => {
      assignments[position % workerCount].push(job)
      jobsByIndex.set(job.taskIndex, job)
    })
    const promise = observed(new Promise<readonly SurfaceComputeTileResult[]>((resolve, reject) => {
      active = {
        id: batchId,
        jobs,
        jobsByIndex,
        collected: new Map(),
        missing: assignments.map((chunk) => new Set(chunk.map((j) => j.taskIndex))),
        pendingWorkers: assignments.filter((chunk) => chunk.length > 0).length,
        settled: false,
        resolve,
        reject,
      }
    }))
    try {
      for (let index = 0; index < ports.length; index += 1) {
        const chunk = assignments[index]
        if (chunk.length === 0) continue
        ports[index].post({
          kind: 'batch',
          epoch,
          batchId,
          jobs: chunk,
        }, [])
      }
    } catch (error) {
      rejectBatch(asSurfaceSetupFailure(error))
      throw asSurfaceSetupFailure(error)
    }
    batches += 1
    return promise
  }

  return {
    async runBatch(jobs) {
      if (disposed) throw new Error('surface compute pool: disposed before batch ran')
      if (jobs.length === 0) return []
      if (serialMode) return runSerial(jobs)
      try {
        if (!installed) {
          const workerPlan = planSurfaceComputePool({
            tileCount: jobs.length,
            ...(source.availableParallelism !== undefined
              ? { availableParallelism: source.availableParallelism }
              : {}),
            perWorkerBytes: estimateSurfaceWorkerBytes(setup),
            maxWorkers,
            maxBufferBytes,
          })
          if (workerPlan.workers <= 1) {
            serialMode = true
            mode = 'serial'
            return runSerial(jobs)
          }
          await install(workerPlan.workers)
        }
        const workers = Math.min(ports.length, jobs.length)
        if (workers <= 0) {
          serialMode = true
          mode = 'serial'
          return runSerial(jobs)
        }
        return await dispatch(jobs, workers)
      } catch (error) {
        if (disposed || !isSurfaceSetupFailure(error)) throw error
        degrade()
        return runSerial(jobs)
      }
    },
    stats,
    async dispose() {
      if (disposed) return
      disposed = true
      epoch += 1
      rejectBatch(new Error('surface compute pool: disposed while a batch was in flight'))
      rejectInstall(new Error('surface compute pool: disposed while installing'))
      for (const port of ports) {
        try {
          port.post({ kind: 'dispose' }, [])
        } catch {
          // Best-effort dispose notification.
        }
        try {
          await port.terminate()
        } catch {
          // Best-effort worker termination.
        }
      }
      ports.length = 0
      installed = false
    },
  }
}

/**
 * Asynchronous tiled curvature field computation backed by `surfaceComputePool`.
 * Falls back transparently to synchronous `buildSurfaceCurvatureField` when
 * no worker source is supplied or serial fallback triggers.
 */
export async function buildSurfaceCurvatureFieldAsync(
  grid: { data: Float32Array; width: number; height: number; cellSize: number },
  effectiveTipRadius: number,
  source?: SurfaceComputeWorkerSource,
  options: SurfaceComputePoolOptions & { readonly tileSize?: number; readonly haloOverride?: number } = {},
): Promise<{ field: SurfaceCurvatureField; stats: SurfaceComputePoolStats }> {
  const { width, height, cellSize } = grid
  const sigmaCells = computeCurvatureSigmaCells(effectiveTipRadius, cellSize)
  if (!source || width <= 0 || height <= 0) {
    return {
      field: buildSurfaceCurvatureField(grid, effectiveTipRadius),
      stats: { mode: 'serial', workers: 0, fallback: 'none', setupBytes: 0, batches: 0, rejectedReplies: 0 },
    }
  }
  const tileSize = Math.max(1, Math.floor(options.tileSize ?? DEFAULT_SURFACE_TILE_SIZE))
  const jobs = partitionSurfaceTiles(width, height, tileSize)
  const setup: SurfaceComputeSetupPayload = {
    protocolVersion: SURFACE_COMPUTE_PROTOCOL_VERSION,
    width,
    height,
    cellSize,
    effectiveTipRadius,
    tileSize,
    ...(options.haloOverride !== undefined ? { haloOverride: options.haloOverride } : {}),
    heightData: grid.data,
  }
  const pool = createSurfaceComputePool(setup, source, options)
  try {
    const results = await pool.runBatch(jobs)
    const field = assembleSurfaceCurvatureFieldFromTiles(width, height, cellSize, sigmaCells, results)
    return { field, stats: pool.stats() }
  } finally {
    await pool.dispose()
  }
}
