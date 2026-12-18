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
 * Unit and real `worker_threads` tests for `AtomicsWorkQueue` (`claimChunk`),
 * `1x` shared `inflightBytes` budget accounting, graceful un-isolated fallback,
 * `shareSetupTypedArrays`, and non-shared WebGL staging copies.
 *
 * Run with: npx tsx src/engine/computePool/sharedMemory.test.ts
 */

import assert from 'node:assert/strict'
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads'

import type {
  ComputeJob,
  ComputeJobResult,
  ComputeKernel,
  ComputeWorkerReply,
  ComputeWorkerRequest,
  ComputeWorkerSource,
} from './protocol'
import { COMPUTE_POOL_PROTOCOL_VERSION, copyComputeSetup, registerComputeKernel } from './protocol'
import { createComputePool, estimateTotalPoolBytes, planComputePool } from './pool'
import { createNodeComputeWorkerSource } from './nodeTransport'
import {
  AtomicsWorkQueue,
  cloneToNonShared,
  isSharedArrayBufferLike,
  isSharedArrayBufferView,
  isSharedBuffer,
  isSharedBufferView,
  isSharedMemoryAvailable,
  shareSetupTypedArrays,
} from './sharedMemory'
import { copyDirtyRectToNonSharedStaging } from '../simulation/gpuMesh'

interface StealSetup {
  readonly weights: Float32Array
  readonly delayJobZeroMs: number
}

interface StealJob {
  readonly index: number
}

interface StealResult {
  readonly value: number
  readonly workerPid: number
}

const STEAL_KERNEL: ComputeKernel<StealSetup, StealJob, StealResult> = {
  kernelId: 'test:sab-work-steal',
  workStealing: { enabled: true, chunkSize: 1 },
  create(setup) {
    return {
      run(jobs) {
        return jobs.map((job) => {
          if (setup.delayJobZeroMs > 0 && job.payload.index === 0) {
            const until = performance.now() + setup.delayJobZeroMs
            while (performance.now() < until) {
              // Simulate a heavy straggler tile without yielding.
            }
          }
          const w = setup.weights[job.payload.index % setup.weights.length]
          return {
            jobIndex: job.jobIndex,
            payload: {
              value: w * (job.payload.index + 1),
              workerPid: process.pid,
            },
          }
        })
      },
    }
  },
}

registerComputeKernel(STEAL_KERNEL)

const CHUNK_STEAL_KERNEL: ComputeKernel<number, number, { readonly value: number; readonly batchLen: number }> = {
  kernelId: 'test:sab-chunk-steal',
  workStealing: { enabled: true, chunkSize: 4 },
  create(factor) {
    return {
      run(jobs) {
        return jobs.map((job) => ({
          jobIndex: job.jobIndex,
          payload: {
            value: job.payload * factor,
            batchLen: jobs.length,
          },
        }))
      },
    }
  },
}

registerComputeKernel(CHUNK_STEAL_KERNEL)

// Direct worker_threads entry for concurrent AtomicsWorkQueue stress test.
if (!isMainThread && workerData && (workerData as { kind?: string }).kind === 'atomics-stress') {
  const { buffer, totalJobs, workerId, chunkSize } = workerData as {
    buffer: SharedArrayBuffer
    totalJobs: number
    workerId: number
    chunkSize?: number
  }
  const queue = AtomicsWorkQueue.fromBuffer(buffer, totalJobs)
  const claimed: number[] = []
  const step = chunkSize ?? 1
  while (true) {
    const range = queue.claimChunk(step)
    if (range === null) break
    for (let idx = range.start; idx < range.end; idx += 1) {
      claimed.push(idx)
    }
  }
  parentPort?.postMessage({ workerId, claimed })
}

async function runTests(): Promise<void> {
  // 1. Availability & SAB-required AtomicsWorkQueue checks.
  assert.equal(isSharedMemoryAvailable(), true, 'SAB must be available in Node worker_threads host')
  assert.equal(isSharedMemoryAvailable(false), false, 'override false disables SAB')
  assert.equal(isSharedBuffer, isSharedArrayBufferLike)
  assert.equal(isSharedBufferView, isSharedArrayBufferView)

  const globalHost = globalThis as { crossOriginIsolated?: boolean }
  const prevCoi = globalHost.crossOriginIsolated
  try {
    globalHost.crossOriginIsolated = false
    assert.equal(isSharedMemoryAvailable(), false, 'global crossOriginIsolated=false must disable SAB')
    assert.throws(() => AtomicsWorkQueue.create(10), /unavailable/)
  } finally {
    if (prevCoi === undefined) delete globalHost.crossOriginIsolated
    else globalHost.crossOriginIsolated = prevCoi
  }
  assert.throws(() => AtomicsWorkQueue.create(10, { crossOriginIsolated: false }), /unavailable/)

  // 2. AtomicsWorkQueue single-process claiming (`claimChunk`) & abort propagation.
  {
    const queue = AtomicsWorkQueue.create(12, { crossOriginIsolated: true })
    assert.equal(queue.isShared, true)
    assert.equal(queue.totalJobs, 12)
    assert.deepEqual(queue.claimChunk(1), { start: 0, end: 1 })
    assert.deepEqual(queue.claimChunk(1), { start: 1, end: 2 })
    assert.deepEqual(queue.claimChunk(4), { start: 2, end: 6 })
    assert.deepEqual(queue.claimChunk(4), { start: 6, end: 10 })
    queue.abort()
    assert.equal(queue.claimChunk(1), null, 'aborted queue must immediately stop claiming')
    assert.equal(queue.claimChunk(4), null, 'aborted queue must return null for claimChunk')

    queue.reset(7)
    const chunks: Array<{ readonly start: number; readonly end: number }> = []
    while (true) {
      const next = queue.claimChunk(3)
      if (next === null) break
      chunks.push(next)
    }
    assert.deepEqual(chunks, [
      { start: 0, end: 3 },
      { start: 3, end: 6 },
      { start: 6, end: 7 },
    ])

    // Empty queue returns null cleanly.
    const emptyQueue = AtomicsWorkQueue.create(0, { crossOriginIsolated: true })
    assert.equal(emptyQueue.claimChunk(4), null)
    assert.equal(emptyQueue.claimChunk(1), null)
  }

  // 3. Concurrent multi-worker AtomicsWorkQueue claiming (`claimChunk`): zero drops, zero duplicates.
  for (const chunkSize of [1, 7] as const) {
    const totalJobs = 400
    const queue = AtomicsWorkQueue.create(totalJobs, { crossOriginIsolated: true })
    const workerCount = 4
    const results = await Promise.all(
      Array.from({ length: workerCount }, (_, workerId) => (
        new Promise<{ workerId: number; claimed: number[] }>((resolve, reject) => {
          const worker = new Worker(
            `const { workerData } = require('node:worker_threads');
             import('tsx/esm/api').then((tsx) => tsx.tsImport(workerData.selfUrl, workerData.selfUrl));`,
            {
              eval: true,
              workerData: {
                kind: 'atomics-stress',
                selfUrl: import.meta.url,
                buffer: queue.buffer,
                totalJobs,
                workerId,
                chunkSize,
              },
            },
          )
          worker.on('message', (msg) => {
            resolve(msg as { workerId: number; claimed: number[] })
          })
          worker.on('error', reject)
        })
      )),
    )

    const seen = new Set<number>()
    let totalClaimed = 0
    for (const r of results) {
      totalClaimed += r.claimed.length
      for (const idx of r.claimed) {
        assert.ok(idx >= 0 && idx < totalJobs, `out-of-range job ${idx}`)
        assert.equal(seen.has(idx), false, `duplicate claim for job ${idx}`)
        seen.add(idx)
      }
    }
    assert.equal(totalClaimed, totalJobs, `all jobs claimed across workers (chunkSize=${chunkSize})`)
    assert.equal(seen.size, totalJobs, `zero dropped jobs (chunkSize=${chunkSize})`)
  }

  // 4. 1x inflightBytes budget accounting (130 MiB mesh: 8 workers SAB vs 3 workers cloned).
  {
    const mib = 1024 * 1024
    const meshBytes = 130 * mib
    const scratchBytes = 2 * mib

    const sharedPlan = planComputePool({
      jobCount: 32,
      availableParallelism: 12,
      sharedSetupBytes: meshBytes,
      perWorkerBytes: scratchBytes,
    })
    assert.equal(sharedPlan.workers, 8, '130 MiB SAB mesh + 2 MiB scratch fits all 8 workers under 512 MiB')
    assert.equal(
      sharedPlan.inflightBytes,
      meshBytes + 8 * scratchBytes,
      'SAB setup must be counted 1x in inflightBytes',
    )
    assert.equal(
      estimateTotalPoolBytes({ workerCount: 8, sharedSetupBytes: meshBytes, perWorkerBytes: scratchBytes }),
      146 * mib,
    )

    const clonedPlan = planComputePool({
      jobCount: 32,
      availableParallelism: 12,
      sharedSetupBytes: 0,
      perWorkerBytes: meshBytes + scratchBytes,
    })
    assert.equal(clonedPlan.workers, 3, '132 MiB cloned mesh per worker only admits 3 workers under 512 MiB')
    assert.equal(clonedPlan.inflightBytes, 3 * (meshBytes + scratchBytes))
  }

  // 5. Real ComputePool + Node worker_threads dual-mode (SAB work-stealing + chunkSize vs un-isolated fallback).
  {
    const sabBuf = new SharedArrayBuffer(16)
    const sharedWeights = new Float32Array(sabBuf)
    sharedWeights.set([1.25, 2.5, 3.75, 5.0])
    const jobs: ComputeJob<StealJob>[] = Array.from({ length: 100 }, (_, i) => ({
      jobIndex: i,
      payload: { index: i },
    }))
    const serialExpected = STEAL_KERNEL.create({ weights: sharedWeights, delayJobZeroMs: 0 }).run(jobs)

    const sabSource = createNodeComputeWorkerSource<StealSetup, StealJob, StealResult>({
      availableParallelism: 8,
      kernelModules: [import.meta.url],
    })
    assert.equal(sabSource.supportsSharedMemory, true)
    const sabPool = createComputePool(STEAL_KERNEL, sabSource, { maxWorkers: 4 })
    const sabOut = await sabPool.runBatch(jobs, {
      setup: { weights: sharedWeights, delayJobZeroMs: 25 },
      contextKey: 'sab-steal-1',
    })
    assert.deepEqual(
      sabOut.map((r) => ({ jobIndex: r.jobIndex, value: r.payload.value })),
      serialExpected.map((r) => ({ jobIndex: r.jobIndex, value: r.payload.value })),
      'work-stealing must assemble deterministic canonical jobIndex order',
    )
    const sabStats = sabPool.stats()
    assert.equal(sabStats.mode, 'parallel')
    assert.equal(sabStats.workers, 4)
    assert.equal(sabStats.sharedSetupBytes, sabBuf.byteLength)
    assert.equal(sabStats.inflightBytes, sabBuf.byteLength, '1x shared bytes when privateBytes=0')
    await sabPool.dispose()

    // Chunked work stealing passes chunks > 1 into kernel.run(chunk) across worker_threads!
    const chunkSource = createNodeComputeWorkerSource<number, number, { readonly value: number; readonly batchLen: number }>({
      availableParallelism: 8,
      kernelModules: [import.meta.url],
    })
    const chunkPool = createComputePool(CHUNK_STEAL_KERNEL, chunkSource, { maxWorkers: 2 })
    const chunkJobs: ComputeJob<number>[] = Array.from({ length: 12 }, (_, i) => ({ jobIndex: i, payload: i + 1 }))
    const chunkOut = await chunkPool.runBatch(chunkJobs, { setup: 10, contextKey: 'chunk-steal-1' })
    assert.deepEqual(chunkOut.map((r) => r.payload.value), chunkJobs.map((j) => j.payload * 10))
    assert.ok(chunkOut.every((r) => r.payload.batchLen === 4), 'chunkSize=4 passes 4-job chunks into kernel.run')
    await chunkPool.dispose()

    // Mixed SAB + private setup: verify 1x + Nx accounting and dispose() reset.
    const mixedPrivate = new Float32Array(256)
    const mixedSetup: StealSetup & { readonly privateScratch: Float32Array } = {
      weights: sharedWeights,
      delayJobZeroMs: 0,
      privateScratch: mixedPrivate,
    }
    const mixedPool = createComputePool(STEAL_KERNEL, sabSource, { maxWorkers: 4 })
    await mixedPool.runBatch(jobs.slice(0, 8), {
      setup: mixedSetup,
      contextKey: 'sab-mixed-1',
    })
    const mixedStats = mixedPool.stats()
    assert.equal(mixedStats.sharedSetupBytes, sabBuf.byteLength)
    assert.equal(mixedStats.setupBytes, sabBuf.byteLength + mixedPrivate.byteLength)
    assert.equal(mixedStats.inflightBytes, sabBuf.byteLength + 4 * mixedPrivate.byteLength)
    await mixedPool.dispose()
    assert.deepEqual(
      {
        setupBytes: mixedPool.stats().setupBytes,
        sharedSetupBytes: mixedPool.stats().sharedSetupBytes,
        inflightBytes: mixedPool.stats().inflightBytes,
      },
      { setupBytes: 0, sharedSetupBytes: 0, inflightBytes: 0 },
    )

    // Forced crossOriginIsolated = false graceful fallback.
    try {
      globalHost.crossOriginIsolated = false
      const clonedWeights = cloneToNonShared(sharedWeights)
      assert.equal(isSharedArrayBufferView(clonedWeights), false)
      const fallbackSource = createNodeComputeWorkerSource<StealSetup, StealJob, StealResult>({
        availableParallelism: 8,
        kernelModules: [import.meta.url],
      })
      assert.equal(fallbackSource.supportsSharedMemory, false)
      const fallbackPool = createComputePool(STEAL_KERNEL, fallbackSource, { maxWorkers: 4 })
      const fallbackOut = await fallbackPool.runBatch(jobs, {
        setup: { weights: clonedWeights, delayJobZeroMs: 0 },
        contextKey: 'fallback-clone-1',
      })
      assert.deepEqual(
        fallbackOut.map((r) => ({ jobIndex: r.jobIndex, value: r.payload.value })),
        serialExpected.map((r) => ({ jobIndex: r.jobIndex, value: r.payload.value })),
      )
      const fbStats = fallbackPool.stats()
      assert.equal(fbStats.sharedSetupBytes, 0)
      assert.equal(fbStats.inflightBytes, 4 * clonedWeights.byteLength)
      await fallbackPool.dispose()
    } finally {
      if (prevCoi === undefined) delete globalHost.crossOriginIsolated
      else globalHost.crossOriginIsolated = prevCoi
    }
  }

  // 6. WebGL non-shared dirty-rect staging from SAB buffers.
  {
    const cols = 16
    const rows = 12
    const sabTopZ = new Float32Array(new SharedArrayBuffer(cols * rows * 4))
    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < cols; c += 1) {
        sabTopZ[r * cols + c] = r * 100 + c + 0.5
      }
    }

    const staged = copyDirtyRectToNonSharedStaging(sabTopZ, cols, rows, {
      colMin: 3,
      colMax: 7,
      rowMin: 2,
      rowMax: 5,
    })
    assert.equal(isSharedArrayBufferLike(staged.view.buffer), false, 'staging buffer must never be SharedArrayBuffer')
    assert.equal(staged.width, 5)
    assert.equal(staged.height, 4)
    assert.ok(staged.view instanceof Float32Array)
    for (let r = 0; r < staged.height; r += 1) {
      for (let c = 0; c < staged.width; c += 1) {
        const expected = (2 + r) * 100 + (3 + c) + 0.5
        assert.equal(staged.view[r * staged.width + c], expected)
      }
    }
  }

  // 7. shareSetupTypedArrays: all ArrayBufferView types, subarrays, immutableCache vs mutable Verify safety, and COI=false fallback.
  {
    const rawBuf = new ArrayBuffer(24)
    const rawF32 = new Float32Array(rawBuf)
    for (let i = 0; i < rawF32.length; i += 1) rawF32[i] = (i + 1) * 1.5
    const subF32 = rawF32.subarray(2, 5)

    const samplePayload = {
      f32: new Float32Array([1.25, -2.5]),
      f64: new Float64Array([3.125, -4.5]),
      i32: new Int32Array([-10, 20]),
      u32: new Uint32Array([100, 200]),
      i16: new Int16Array([-300, 400]),
      u16: new Uint16Array([500, 600]),
      i8: new Int8Array([-5, 6]),
      u8: new Uint8Array([7, 8]),
      u8c: new Uint8ClampedArray([0, 255]),
      bi64: new BigInt64Array([-9007199254740993n]),
      bu64: new BigUint64Array([9007199254740995n]),
      dv: new DataView(new Uint8Array([1, 2, 3, 4]).buffer),
      sub: subF32,
      heightMap: { data: new Float32Array([9, 10, 11]) },
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      index: new Uint32Array([0, 1, 2]),
      topZ: new Float32Array([1, 2, 3]),
      target: new Float32Array([4, 5, 6]),
      cellClasses: new Uint8Array([1, 2, 3]),
      deviation: new Float32Array([0.1, -0.2]),
      cellOperation: new Int32Array([0, 1]),
      allowances: new Float32Array([0.05]),
    }

    const mutableBufferKeys = [
      'topZ',
      'target',
      'cellClasses',
      'deviation',
      'cellOperation',
      'allowances',
    ]
    const wrappedA = shareSetupTypedArrays(samplePayload, { immutableCache: true, mutableBufferKeys })
    const wrappedB = shareSetupTypedArrays(samplePayload, { immutableCache: true, mutableBufferKeys })

    assert.equal(isSharedArrayBufferView(samplePayload.f32), false)
    assert.equal(isSharedArrayBufferView(samplePayload.heightMap.data), false)
    assert.equal(isSharedArrayBufferView(samplePayload.topZ), false)

    for (const view of [
      wrappedA.f32,
      wrappedA.f64,
      wrappedA.i32,
      wrappedA.u32,
      wrappedA.i16,
      wrappedA.u16,
      wrappedA.i8,
      wrappedA.u8,
      wrappedA.u8c,
      wrappedA.bi64,
      wrappedA.bu64,
      wrappedA.dv,
      wrappedA.sub,
      wrappedA.heightMap.data,
      wrappedA.positions,
      wrappedA.index,
      wrappedA.topZ,
      wrappedA.target,
      wrappedA.cellClasses,
      wrappedA.deviation,
      wrappedA.cellOperation,
      wrappedA.allowances,
    ]) {
      assert.equal(isSharedArrayBufferView(view), true)
    }
    assert.deepEqual([...wrappedA.sub], [...subF32])
    assert.deepEqual([...wrappedA.bi64], [...samplePayload.bi64])
    assert.deepEqual([...wrappedA.bu64], [...samplePayload.bu64])
    assert.equal(wrappedA.dv.getUint32(0), samplePayload.dv.getUint32(0))

    assert.equal(wrappedA.heightMap.data.buffer, wrappedB.heightMap.data.buffer)
    assert.equal(wrappedA.positions.buffer, wrappedB.positions.buffer)
    assert.equal(wrappedA.index.buffer, wrappedB.index.buffer)
    assert.notEqual(wrappedA.sub.buffer, wrappedB.sub.buffer)
    assert.notEqual(wrappedA.topZ.buffer, wrappedB.topZ.buffer)
    assert.notEqual(wrappedA.target.buffer, wrappedB.target.buffer)
    assert.notEqual(wrappedA.cellClasses.buffer, wrappedB.cellClasses.buffer)
    assert.notEqual(wrappedA.deviation.buffer, wrappedB.deviation.buffer)
    assert.notEqual(wrappedA.cellOperation.buffer, wrappedB.cellOperation.buffer)
    assert.notEqual(wrappedA.allowances.buffer, wrappedB.allowances.buffer)

    samplePayload.target[0] = 99.25
    const wrappedC = shareSetupTypedArrays(samplePayload, { immutableCache: true, mutableBufferKeys })
    assert.equal(wrappedC.target[0], 99.25)

    const uncachedA = shareSetupTypedArrays(samplePayload)
    const uncachedB = shareSetupTypedArrays(samplePayload)
    assert.notEqual(uncachedA.positions.buffer, uncachedB.positions.buffer)

    try {
      globalHost.crossOriginIsolated = false
      const passthrough = shareSetupTypedArrays(samplePayload, { immutableCache: true })
      assert.equal(passthrough, samplePayload)
      assert.equal(isSharedArrayBufferView(passthrough.positions), false)
    } finally {
      if (prevCoi === undefined) delete globalHost.crossOriginIsolated
      else globalHost.crossOriginIsolated = prevCoi
    }
  }

  // 8. Surface kernel SAB 1x vs non-SAB Nx inflightBytes check (< 0.4x).
  {
    interface MockSurfaceSetup {
      readonly heightMapData: Float32Array
      readonly positions: Float32Array
      readonly index: Uint32Array
    }
    const mockSurfaceKernel: ComputeKernel<MockSurfaceSetup, number, number> = {
      kernelId: 'surface:mock-scanlines',
      shareSetupViaSab: true,
      immutableSharedSetupCache: true,
      create() {
        return {
          run(jobs) {
            return jobs.map((j) => ({ jobIndex: j.jobIndex, payload: j.payload * 2 }))
          },
        }
      },
    }
    const rawSetup: MockSurfaceSetup = {
      heightMapData: new Float32Array(1024 * 1024),
      positions: new Float32Array(200_000 * 3),
      index: new Uint32Array(200_000 * 3),
    }
    const dummyJobs: ComputeJob<number>[] = Array.from({ length: 6 }, (_, i) => ({ jobIndex: i, payload: i }))

    const makeMockSource = (supportsSharedMemory: boolean): {
      source: ComputeWorkerSource<MockSurfaceSetup, number, number>
      receivedSharedFlags: boolean[]
    } => {
      const receivedSharedFlags: boolean[] = []
      return {
        receivedSharedFlags,
        source: {
          availableParallelism: 8,
          supportsSharedMemory,
          create() {
            let replyHandler: ((reply: ComputeWorkerReply<number>) => void) | null = null
            return {
              post(message: ComputeWorkerRequest<MockSurfaceSetup, number>) {
                if (message.kind === 'install') {
                  receivedSharedFlags.push(
                    isSharedArrayBufferView(message.setup.heightMapData),
                    isSharedArrayBufferView(message.setup.positions),
                    isSharedArrayBufferView(message.setup.index),
                  )
                  setTimeout(() => replyHandler?.({ kind: 'installed', protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION, epoch: message.epoch }), 0)
                } else if (message.kind === 'batch') {
                  const results: ComputeJobResult<number>[] = message.jobs.map((j) => ({ jobIndex: j.jobIndex, payload: j.payload * 2 }))
                  setTimeout(() => replyHandler?.({ kind: 'result', epoch: message.epoch, batchId: message.batchId, results }), 0)
                }
              },
              onReply(handler) { replyHandler = handler },
              onFailure() {},
              terminate() {},
            }
          },
        },
      }
    }

    const sabMock = makeMockSource(true)
    const sabPool = createComputePool(mockSurfaceKernel, sabMock.source, { maxWorkers: 6 })
    await sabPool.runBatch(dummyJobs, { setup: rawSetup, contextKey: 'surf-sab' })
    const sabStats = sabPool.stats()
    assert.ok(sabStats.sharedSetupBytes > 0)
    assert.ok(sabMock.receivedSharedFlags.every(Boolean))

    const nonSabMock = makeMockSource(false)
    const nonSabPool = createComputePool(mockSurfaceKernel, nonSabMock.source, { maxWorkers: 6 })
    await nonSabPool.runBatch(dummyJobs, { setup: rawSetup, contextKey: 'surf-lan' })
    const nonSabStats = nonSabPool.stats()
    assert.equal(nonSabStats.sharedSetupBytes, 0)
    assert.ok(nonSabMock.receivedSharedFlags.every((f) => !f))
    assert.ok(sabStats.inflightBytes < 0.4 * nonSabStats.inflightBytes)

    await sabPool.dispose()
    await nonSabPool.dispose()
  }

  // 9. copyComputeSetup preserves non-plain objects (Date/Map/Set) and deduplicates shared ArrayBuffer identity.
  {
    const sharedBacking = new ArrayBuffer(16)
    const viewA = new Float32Array(sharedBacking)
    const viewB = new Uint8Array(sharedBacking)
    viewA[0] = 42.5
    const createdAt = new Date(1700000000000)
    const cloned = copyComputeSetup({ createdAt, viewA, viewB })
    assert.equal(cloned.createdAt, createdAt, 'Date must be preserved by identity, not turned into {}')
    assert.notEqual(cloned.viewA.buffer, sharedBacking)
    assert.equal(cloned.viewA.buffer, cloned.viewB.buffer, 'views sharing an ArrayBuffer must share the cloned buffer')
    assert.equal(cloned.viewA[0], 42.5)
  }

  console.log('src/engine/computePool/sharedMemory.test.ts: all assertions passed')
}

if (isMainThread) {
  await runTests()
}
