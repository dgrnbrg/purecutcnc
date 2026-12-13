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
 * Unit and real `worker_threads` tests for `SharedBufferArena`,
 * `AtomicsWorkQueue`, `1x` shared `inflightBytes` budget accounting, graceful
 * un-isolated fallback, and non-shared WebGL staging copies (WS-10A).
 *
 * Run with: npx tsx src/engine/computePool/sharedMemory.test.ts
 */

import assert from 'node:assert/strict'
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads'

import type { ComputeJob, ComputeKernel } from './protocol'
import { registerComputeKernel } from './protocol'
import { createComputePool, estimateTotalPoolBytes, planComputePool } from './pool'
import { createNodeComputeWorkerSource } from './nodeTransport'
import {
  AtomicsWorkQueue,
  createSharedBufferArena,
  isSharedArrayBufferLike,
  isSharedMemoryAvailable,
  toSharedTypedArray,
} from './sharedMemory'
import {
  copyDirtyRectToNonSharedStaging,
  createHeightfieldTexture,
  gpuTestCreateSimulationGrid,
} from '../simulation/gpuMesh'
import { newProject } from '../../types/project'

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

// Direct worker_threads entry for concurrent AtomicsWorkQueue stress test.
if (!isMainThread && workerData && (workerData as { kind?: string }).kind === 'atomics-stress') {
  const { buffer, totalJobs, workerId } = workerData as {
    buffer: SharedArrayBuffer
    totalJobs: number
    workerId: number
  }
  const queue = AtomicsWorkQueue.fromBuffer(buffer, totalJobs)
  const claimed: number[] = []
  while (true) {
    const idx = queue.claimNext()
    if (idx < 0) break
    claimed.push(idx)
    queue.markCompleted(1)
  }
  parentPort?.postMessage({ workerId, claimed })
}

async function runTests(): Promise<void> {
  // 1. Availability & fallback checks.
  assert.equal(isSharedMemoryAvailable(), true, 'SAB must be available in Node worker_threads host')
  assert.equal(isSharedMemoryAvailable(false), false, 'override false disables SAB')
  const globalHost = globalThis as { crossOriginIsolated?: boolean }
  const prevCoi = globalHost.crossOriginIsolated
  try {
    globalHost.crossOriginIsolated = false
    assert.equal(isSharedMemoryAvailable(), false, 'global crossOriginIsolated=false must disable SAB')
    const fallbackArena = createSharedBufferArena(1024)
    assert.equal(fallbackArena.isShared, false)
    assert.equal(fallbackArena.backingMode, 'fallback')
    assert.equal(isSharedArrayBufferLike(fallbackArena.buffer), false)

    const fallbackQueue = AtomicsWorkQueue.create(10)
    assert.equal(fallbackQueue.isShared, false)
    assert.equal(isSharedArrayBufferLike(fallbackQueue.buffer), false)

    const nonShared = toSharedTypedArray(new Float32Array([1, 2, 3]))
    assert.equal(nonShared.shared, false)
    assert.equal(isSharedArrayBufferLike(nonShared.view.buffer), false)
  } finally {
    if (prevCoi === undefined) delete globalHost.crossOriginIsolated
    else globalHost.crossOriginIsolated = prevCoi
  }

  // 2. SharedBufferArena alignment & allocations.
  {
    const arena = createSharedBufferArena(4096)
    assert.equal(arena.isShared, true)
    assert.equal(arena.backingMode, 'shared')
    assert.equal(isSharedArrayBufferLike(arena.buffer), true)

    const u8 = arena.copyUint8([10, 20, 30])
    const f32 = arena.copyFloat32([1.5, 2.5, 3.5, 4.5])
    const f64 = arena.copyFloat64([10.25, -20.5])
    const i32 = arena.copyInt32([-1, 2, -3])

    assert.equal(f32.byteOffset % 8, 0, 'Float32Array allocation must be 8-byte aligned')
    assert.equal(f64.byteOffset % 8, 0, 'Float64Array allocation must be 8-byte aligned')
    assert.deepEqual([...u8], [10, 20, 30])
    assert.deepEqual([...f32], [1.5, 2.5, 3.5, 4.5])
    assert.deepEqual([...f64], [10.25, -20.5])
    assert.deepEqual([...i32], [-1, 2, -3])
    assert.throws(() => arena.allocUint8(5000), /out of capacity/)
  }

  // 3. AtomicsWorkQueue single-process claiming & instant abort propagation.
  {
    const queue = AtomicsWorkQueue.create(12)
    assert.equal(queue.isShared, true)
    assert.equal(queue.totalJobs, 12)
    assert.equal(queue.claimNext(), 0)
    assert.equal(queue.claimNext(), 1)
    assert.equal(queue.isAborted(), false)
    queue.abort()
    assert.equal(queue.isAborted(), true)
    assert.equal(queue.claimNext(), -1, 'aborted queue must immediately stop claiming')

    queue.reset(5)
    assert.equal(queue.isAborted(), false)
    const got: number[] = []
    while (true) {
      const next = queue.claimNext()
      if (next < 0) break
      got.push(next)
    }
    assert.deepEqual(got, [0, 1, 2, 3, 4])
  }

  // 4. Concurrent multi-worker AtomicsWorkQueue claiming: zero drops, zero duplicates.
  {
    const totalJobs = 400
    const queue = AtomicsWorkQueue.create(totalJobs)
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
    assert.equal(totalClaimed, totalJobs, 'all jobs claimed across workers')
    assert.equal(seen.size, totalJobs, 'zero dropped jobs')
    assert.equal(queue.completedCount, totalJobs)
  }

  // 5. 1x inflightBytes budget accounting (130 MiB mesh: 8 workers SAB vs 3 workers cloned).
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

  // 6. Real ComputePool + Node worker_threads dual-mode (SAB work-stealing vs un-isolated fallback).
  {
    const arena = createSharedBufferArena(1024)
    const sharedWeights = arena.copyFloat32([1.25, 2.5, 3.75, 5.0])
    const jobs: ComputeJob<StealJob>[] = Array.from({ length: 100 }, (_, i) => ({
      jobIndex: i,
      payload: { index: i },
    }))
    const serialExpected = STEAL_KERNEL.create({ weights: sharedWeights, delayJobZeroMs: 0 }).run(jobs)

    // 6a. SAB + Atomics work-stealing with heavy straggler job 0 + 99 fast jobs.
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
    assert.equal(sabStats.sharedSetupBytes, arena.capacityBytes)
    assert.equal(sabStats.inflightBytes, arena.capacityBytes, '1x shared bytes when privateBytes=0')
    await sabPool.dispose()
    const disposedSabStats = sabPool.stats()
    assert.equal(disposedSabStats.setupBytes, 0, 'dispose() must reset setupBytes to 0')
    assert.equal(disposedSabStats.sharedSetupBytes, 0, 'dispose() must reset sharedSetupBytes to 0')
    assert.equal(disposedSabStats.inflightBytes, 0, 'dispose() must reset inflightBytes to 0')
    assert.equal(disposedSabStats.workers, 0)

    // 6a-bis. Mixed SAB + private setup: verify 1x + Nx accounting, dispose() reset, and degrade() reset.
    {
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
      assert.equal(mixedStats.sharedSetupBytes, arena.capacityBytes)
      assert.equal(mixedStats.setupBytes, arena.capacityBytes + mixedPrivate.byteLength)
      assert.equal(mixedStats.inflightBytes, arena.capacityBytes + 4 * mixedPrivate.byteLength)
      await mixedPool.dispose()
      assert.deepEqual(
        {
          setupBytes: mixedPool.stats().setupBytes,
          sharedSetupBytes: mixedPool.stats().sharedSetupBytes,
          inflightBytes: mixedPool.stats().inflightBytes,
        },
        { setupBytes: 0, sharedSetupBytes: 0, inflightBytes: 0 },
      )

      // Degrade via worker failure during installContext must also clear budget counters.
      let failPortHandler: ((err: Error) => void) | null = null
      const degradeSource = {
        availableParallelism: 8,
        create() {
          return {
            post() {
              setTimeout(() => failPortHandler?.(new Error('boom during install')), 0)
            },
            onReply() {},
            onFailure(handler: (err: Error) => void) {
              failPortHandler = handler
            },
            terminate() {},
          }
        },
      }
      const degradePool = createComputePool(STEAL_KERNEL, degradeSource, { maxWorkers: 2 })
      await degradePool.installContext(mixedSetup, 'degrade-ctx', 4)
      assert.equal(degradePool.stats().fallback, 'startup')
      assert.equal(degradePool.stats().setupBytes, 0)
      assert.equal(degradePool.stats().sharedSetupBytes, 0)
      assert.equal(degradePool.stats().inflightBytes, 0)
      await degradePool.dispose()
    }

    // 6b. Forced crossOriginIsolated = false graceful fallback.
    try {
      globalHost.crossOriginIsolated = false
      const clonedWeights = toSharedTypedArray(sharedWeights)
      assert.equal(clonedWeights.shared, false)
      const fallbackSource = createNodeComputeWorkerSource<StealSetup, StealJob, StealResult>({
        availableParallelism: 8,
        kernelModules: [import.meta.url],
      })
      assert.equal(fallbackSource.supportsSharedMemory, false)
      const fallbackPool = createComputePool(STEAL_KERNEL, fallbackSource, { maxWorkers: 4 })
      const fallbackOut = await fallbackPool.runBatch(jobs, {
        setup: { weights: clonedWeights.view, delayJobZeroMs: 0 },
        contextKey: 'fallback-clone-1',
      })
      assert.deepEqual(
        fallbackOut.map((r) => ({ jobIndex: r.jobIndex, value: r.payload.value })),
        serialExpected.map((r) => ({ jobIndex: r.jobIndex, value: r.payload.value })),
      )
      const fbStats = fallbackPool.stats()
      assert.equal(fbStats.sharedSetupBytes, 0)
      assert.equal(fbStats.inflightBytes, 4 * clonedWeights.view.byteLength)
      await fallbackPool.dispose()
      assert.equal(fallbackPool.stats().setupBytes, 0)
      assert.equal(fallbackPool.stats().sharedSetupBytes, 0)
      assert.equal(fallbackPool.stats().inflightBytes, 0)
    } finally {
      if (prevCoi === undefined) delete globalHost.crossOriginIsolated
      else globalHost.crossOriginIsolated = prevCoi
    }
  }

  // 7. WebGL non-shared dirty-rect staging & DataTexture creation from SAB SimulationGrid.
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

    // RGBA edgeCrossings Uint8Array SAB staging check.
    const sabCrossings = new Uint8Array(new SharedArrayBuffer(cols * rows * 4))
    for (let i = 0; i < sabCrossings.length; i += 1) sabCrossings[i] = i & 255
    const stagedBytes = copyDirtyRectToNonSharedStaging(sabCrossings, cols, rows, {
      colMin: 1,
      colMax: 2,
      rowMin: 1,
      rowMax: 2,
    })
    assert.equal(isSharedArrayBufferLike(stagedBytes.view.buffer), false)
    assert.ok(stagedBytes.view instanceof Uint8Array)
    assert.equal(stagedBytes.view.length, 2 * 2 * 4)

    // DataTexture created from SAB SimulationGrid must hold a non-shared copy.
    const project = newProject('SAB Sim', 'mm')
    const grid = gpuTestCreateSimulationGrid(project, { targetLongAxisCells: 16 })
    const sabGridTopZ = new Float32Array(new SharedArrayBuffer(grid.topZ.byteLength))
    sabGridTopZ.set(grid.topZ)
    grid.topZ = sabGridTopZ
    const texture = createHeightfieldTexture(grid)
    const imageData = (texture.image as { data: ArrayBufferView }).data
    assert.equal(isSharedArrayBufferLike(imageData.buffer), false, 'DataTexture must hold non-shared buffer')
    texture.dispose()
  }

  console.log('src/engine/computePool/sharedMemory.test.ts: all assertions passed')
}

if (isMainThread) {
  await runTests()
}
