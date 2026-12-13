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
 * Unit and Node `worker_threads` tests for `src/engine/computePool/` (Seam 1).
 *
 * Run with: npx tsx src/engine/computePool/pool.test.ts
 */

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { isMainThread } from 'node:worker_threads'

import {
  COMPUTE_POOL_BUDGET_BYTES,
  COMPUTE_POOL_PROTOCOL_VERSION,
  MAX_COMPUTE_POOL_WORKERS,
  registerComputeKernel,
} from './protocol'
import type {
  ComputeJob,
  ComputeJobResult,
  ComputeKernel,
  ComputeWorkerPort,
  ComputeWorkerReply,
  ComputeWorkerRequest,
  ComputeWorkerSource,
} from './protocol'
import { createComputePool, planComputePool } from './pool'
import { createNodeComputeWorkerSource } from './nodeTransport'

interface ScaleAddSetup {
  readonly factor: number
  readonly weights: Float32Array
}

interface ScaleAddJob {
  readonly offset: number
  readonly length: number
}

interface ScaleAddResult {
  readonly sum: number
  readonly scaled: Float32Array
}

const SCALE_ADD_KERNEL: ComputeKernel<ScaleAddSetup, ScaleAddJob, ScaleAddResult> = {
  kernelId: 'test:scale-add',
  create(setup) {
    return {
      run(jobs) {
        return jobs.map((job) => {
          const end = Math.min(setup.weights.length, job.payload.offset + job.payload.length)
          const count = Math.max(0, end - job.payload.offset)
          const scaled = new Float32Array(count)
          let sum = 0
          for (let i = 0; i < count; i += 1) {
            const v = setup.weights[job.payload.offset + i] * setup.factor
            scaled[i] = v
            sum += v
          }
          return {
            jobIndex: job.jobIndex,
            payload: { sum, scaled },
          }
        })
      },
    }
  },
}

registerComputeKernel(SCALE_ADD_KERNEL)

interface JobBufSetup {
  readonly crashWorker0: boolean
}

interface JobBufJob {
  readonly data: Float32Array
}

const JOB_BUF_CRASH_KERNEL: ComputeKernel<JobBufSetup, JobBufJob, number> = {
  kernelId: 'test:job-buf-crash',
  create(setup) {
    return {
      run(jobs) {
        if (setup.crashWorker0 && !isMainThread && jobs.some((job) => job.jobIndex === 0)) {
          process.exit(1)
        }
        return jobs.map((job) => {
          let sum = 0
          for (let i = 0; i < job.payload.data.length; i += 1) {
            sum += job.payload.data[i]
          }
          return { jobIndex: job.jobIndex, payload: sum }
        })
      },
    }
  },
}

registerComputeKernel(JOB_BUF_CRASH_KERNEL)

type FakeMode =
  | 'normal'
  | 'reverse-workers-and-jobs'
  | 'stale-epoch'
  | 'stale-batch'
  | 'duplicate-index'
  | 'missing-index'
  | 'out-of-range-index'
  | 'unassigned-index'
  | 'create-error'
  | 'setup-error'
  | 'compute-error'
  | 'send-install-error'
  | 'send-batch-error'

class FakeComputePort implements ComputeWorkerPort<ScaleAddSetup, ScaleAddJob, ScaleAddResult> {
  private replyHandler: ((reply: ComputeWorkerReply<ScaleAddResult>) => void) | null = null
  private failureHandler: ((error: Error) => void) | null = null
  private terminated = false
  private installedEpoch = -1
  private instance: ReturnType<typeof SCALE_ADD_KERNEL.create> | null = null
  private readonly index: number
  private readonly mode: FakeMode
  private readonly workerCount: number
  private readonly allJobsCount: number
  readonly sentKinds: string[] = []

  constructor(index: number, mode: FakeMode, workerCount: number, allJobsCount: number) {
    this.index = index
    this.mode = mode
    this.workerCount = workerCount
    this.allJobsCount = allJobsCount
  }

  post(message: ComputeWorkerRequest<ScaleAddSetup, ScaleAddJob>): void {
    if (this.terminated) throw new Error(`fake worker ${this.index} terminated`)
    this.sentKinds.push(message.kind)
    if (this.mode === 'send-install-error' && message.kind === 'install') {
      throw new Error(`fake worker ${this.index} send install failed`)
    }
    if (this.mode === 'send-batch-error' && message.kind === 'batch') {
      throw new Error(`fake worker ${this.index} send batch failed`)
    }
    const delay = this.mode === 'reverse-workers-and-jobs' ? (this.workerCount - this.index) * 3 : 0
    setTimeout(() => this.handle(message), delay)
  }

  private handle(message: ComputeWorkerRequest<ScaleAddSetup, ScaleAddJob>): void {
    if (this.terminated) return
    switch (message.kind) {
      case 'install':
        if (this.mode === 'setup-error' && this.index === 0) {
          this.replyHandler?.({
            kind: 'error',
            epoch: message.epoch,
            batchId: -1,
            phase: 'setup',
            message: 'setup out of memory',
          })
          return
        }
        this.instance?.dispose?.()
        this.instance = SCALE_ADD_KERNEL.create(message.setup)
        this.installedEpoch = message.epoch
        this.replyHandler?.({
          kind: 'installed',
          protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
          epoch: message.epoch,
        })
        return
      case 'batch': {
        if (!this.instance || this.installedEpoch !== message.epoch) return
        if (this.mode === 'compute-error' && this.index === 0) {
          this.replyHandler?.({
            kind: 'error',
            epoch: message.epoch,
            batchId: message.batchId,
            phase: 'compute',
            message: 'kernel compute failure',
          })
          return
        }
        const computed = [...this.instance.run(message.jobs)]
        if (this.mode === 'reverse-workers-and-jobs') {
          computed.reverse()
        }
        if (this.mode === 'duplicate-index' && this.index === 0 && computed.length > 0) {
          this.replyHandler?.({
            kind: 'result',
            epoch: message.epoch,
            batchId: message.batchId,
            results: [computed[0], computed[0]],
          })
          return
        }
        if (this.mode === 'missing-index' && this.index === 0 && computed.length > 0) {
          this.replyHandler?.({
            kind: 'result',
            epoch: message.epoch,
            batchId: message.batchId,
            results: computed.slice(1),
          })
          // Wait no further — emulate a worker claiming completion with missing jobIndex.
          return
        }
        if (this.mode === 'out-of-range-index' && this.index === 0 && computed.length > 0) {
          this.replyHandler?.({
            kind: 'result',
            epoch: message.epoch,
            batchId: message.batchId,
            results: [{ jobIndex: this.allJobsCount + 99, payload: computed[0].payload }],
          })
          return
        }
        if (this.mode === 'unassigned-index' && this.index === 0 && computed.length > 0) {
          const otherJobIndex = computed[0].jobIndex + 1
          this.replyHandler?.({
            kind: 'result',
            epoch: message.epoch,
            batchId: message.batchId,
            results: [{ jobIndex: otherJobIndex, payload: computed[0].payload }],
          })
          return
        }
        if (this.mode === 'stale-epoch' && this.index === 0) {
          this.replyHandler?.({
            kind: 'result',
            epoch: message.epoch - 1,
            batchId: message.batchId,
            results: computed.map((r) => ({
              jobIndex: r.jobIndex,
              payload: { sum: -9999, scaled: new Float32Array(r.payload.scaled.length).fill(-9999) },
            })),
          })
        }
        if (this.mode === 'stale-batch' && this.index === 0) {
          this.replyHandler?.({
            kind: 'result',
            epoch: message.epoch,
            batchId: message.batchId - 1,
            results: computed.map((r) => ({
              jobIndex: r.jobIndex,
              payload: { sum: -8888, scaled: new Float32Array(r.payload.scaled.length).fill(-8888) },
            })),
          })
        }
        this.replyHandler?.({
          kind: 'result',
          epoch: message.epoch,
          batchId: message.batchId,
          results: computed,
        })
        return
      }
      case 'releaseContext':
        this.instance?.dispose?.()
        this.instance = null
        this.installedEpoch = -1
        return
      case 'dispose':
        this.terminated = true
        this.instance?.dispose?.()
        this.instance = null
        return
    }
  }

  onReply(handler: (reply: ComputeWorkerReply<ScaleAddResult>) => void): void {
    this.replyHandler = handler
  }

  onFailure(handler: (error: Error) => void): void {
    this.failureHandler = handler
  }

  terminate(): void {
    this.terminated = true
  }

  fail(error: Error): void {
    this.failureHandler?.(error)
  }
}

function fakeSource(mode: FakeMode, workerCount: number, allJobsCount: number, availableParallelism = 8): {
  source: ComputeWorkerSource<ScaleAddSetup, ScaleAddJob, ScaleAddResult>
  ports: FakeComputePort[]
} {
  const ports: FakeComputePort[] = []
  return {
    ports,
    source: {
      availableParallelism,
      create(index) {
        if (mode === 'create-error' && index === 1) {
          throw new Error('cannot spawn worker 1')
        }
        const port = new FakeComputePort(index, mode, workerCount, allJobsCount)
        ports.push(port)
        return port
      },
    },
  }
}

function makeFixture(): {
  setup: ScaleAddSetup
  jobs: readonly ComputeJob<ScaleAddJob>[]
} {
  const weights = new Float32Array(24)
  for (let i = 0; i < weights.length; i += 1) {
    weights[i] = i + 1.5
  }
  const jobs: ComputeJob<ScaleAddJob>[] = Array.from({ length: 8 }, (_, jobIndex) => ({
    jobIndex,
    payload: { offset: jobIndex * 3, length: 3 },
  }))
  return {
    setup: { factor: 2.25, weights },
    jobs,
  }
}

function assertResultsEqual(
  actual: readonly ComputeJobResult<ScaleAddResult>[],
  expected: readonly ComputeJobResult<ScaleAddResult>[],
  label: string,
): void {
  assert.equal(actual.length, expected.length, `${label}: length`)
  for (let i = 0; i < expected.length; i += 1) {
    assert.equal(actual[i].jobIndex, expected[i].jobIndex, `${label}[${i}]: jobIndex`)
    assert.equal(actual[i].payload.sum, expected[i].payload.sum, `${label}[${i}]: sum`)
    assert.deepEqual(actual[i].payload.scaled, expected[i].payload.scaled, `${label}[${i}]: scaled`)
  }
}

async function runTests(): Promise<void> {
  // 1. Purity check: zero DOM/Node/SAB globals in protocol.ts and pool.ts.
  for (const file of ['protocol.ts', 'pool.ts']) {
    const src = readFileSync(new URL(`./${file}`, import.meta.url), 'utf8')
    const codeOnly = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '')
    assert.ok(!codeOnly.includes('SharedArrayBuffer'), `${file} must not use SharedArrayBuffer`)
    assert.ok(!codeOnly.includes('document.createElement'), `${file} must not touch document`)
    assert.ok(!/\bwindow\b/.test(codeOnly), `${file} must not touch window`)
  }

  // 2. Worker count & 512 MiB budget governor.
  {
    const small = 1024 * 1024
    assert.equal(planComputePool({ jobCount: 16, availableParallelism: 20, perWorkerBytes: small }).workers, MAX_COMPUTE_POOL_WORKERS)
    assert.equal(planComputePool({ jobCount: 16, availableParallelism: 32, perWorkerBytes: small, maxWorkers: 32 }).workers, 8,
      'maxWorkers must never lift 8-worker ceiling')
    assert.equal(planComputePool({ jobCount: 16, availableParallelism: 32, perWorkerBytes: small, maxWorkers: 3 }).workers, 3)
    assert.equal(planComputePool({ jobCount: 16, availableParallelism: 4, perWorkerBytes: small }).workers, 2)
    assert.equal(planComputePool({ jobCount: 16, availableParallelism: 3, perWorkerBytes: small }).reason, 'serial-cores')
    assert.equal(planComputePool({ jobCount: 1, availableParallelism: 20, perWorkerBytes: small }).reason, 'serial-one-job')
    assert.equal(planComputePool({ jobCount: 16, perWorkerBytes: small }).reason, 'serial-unknown-concurrency')
    assert.equal(planComputePool({ jobCount: 16, availableParallelism: Number.NaN, perWorkerBytes: small }).reason, 'serial-unknown-concurrency')

    const large = 150 * 1024 * 1024
    const plan3 = planComputePool({ jobCount: 16, availableParallelism: 20, perWorkerBytes: large })
    assert.equal(plan3.budgetWorkers, Math.floor(COMPUTE_POOL_BUDGET_BYTES / large))
    assert.equal(plan3.workers, 3)
    const planBudgetSerial = planComputePool({ jobCount: 16, availableParallelism: 20, perWorkerBytes: 300 * 1024 * 1024 })
    assert.equal(planBudgetSerial.workers, 1)
    assert.equal(planBudgetSerial.reason, 'serial-budget')

    assert.equal(planComputePool({ jobCount: 4, availableParallelism: 8, perWorkerBytes: 0 }).workers, 4)
  }

  const { setup, jobs } = makeFixture()
  const serialExpected = SCALE_ADD_KERNEL.create(setup).run(jobs)

  // 3. Reversed arrival order + stale epoch/batch poisoning.
  for (const mode of ['reverse-workers-and-jobs', 'stale-epoch', 'stale-batch'] as const) {
    const fake = fakeSource(mode, 3, jobs.length)
    const pool = createComputePool(SCALE_ADD_KERNEL, fake.source, { maxWorkers: 3 })
    const actual = await pool.runBatch(jobs, { setup, contextKey: 'ctx-1' })
    assertResultsEqual(actual, serialExpected, mode)
    const st = pool.stats()
    assert.equal(st.mode, 'parallel')
    assert.equal(st.workers, 3)
    assert.equal(st.fallback, 'none')
    if (mode !== 'reverse-workers-and-jobs') {
      assert.ok(st.rejectedReplies > 0, `${mode} must record rejectedReplies`)
    }
    await pool.dispose()
  }

  // 4. Warm context retention across batches and releaseContext() reuse.
  {
    const fake = fakeSource('normal', 3, jobs.length)
    const pool = createComputePool(SCALE_ADD_KERNEL, fake.source, { maxWorkers: 3 })
    const batch1 = await pool.runBatch(jobs.slice(0, 4), { setup, contextKey: 'snap-1:op-1' })
    const batch2 = await pool.runBatch(jobs.slice(4, 8), { setup, contextKey: 'snap-1:op-1' })
    assertResultsEqual([...batch1, ...batch2], serialExpected, 'warm reuse')
    assert.equal(pool.stats().installs, 1, 'same contextKey reuses installed workers without re-installing')
    assert.equal(pool.stats().batches, 2)

    pool.releaseContext()
    // Wait a tick for releaseContext messages to be handled.
    await new Promise((r) => setTimeout(r, 5))
    assert.ok(fake.ports.every((p) => p.sentKinds.includes('releaseContext')), 'releaseContext notified warm workers')

    const setup2: ScaleAddSetup = { factor: 4.0, weights: setup.weights }
    const expected2 = SCALE_ADD_KERNEL.create(setup2).run(jobs)
    const batch3 = await pool.runBatch(jobs, { setup: setup2, contextKey: 'snap-2:op-1' })
    assertResultsEqual(batch3, expected2, 'after releaseContext')
    assert.equal(pool.stats().installs, 2, 'new contextKey after releaseContext installs once on warm workers')
    await pool.dispose()
  }

  // 5. Duplicate / out-of-range / unassigned / missing index rejections & compute error propagation.
  {
    for (const [mode, pattern] of [
      ['duplicate-index', /duplicate result/],
      ['out-of-range-index', /out-of-range/],
      ['unassigned-index', /not assigned/],
      ['compute-error', /kernel compute failure/],
    ] as const) {
      const fake = fakeSource(mode, 2, jobs.length)
      const pool = createComputePool(SCALE_ADD_KERNEL, fake.source, { maxWorkers: 2 })
      await assert.rejects(() => pool.runBatch(jobs, { setup }), pattern)
      await pool.dispose()
    }

    // Missing jobIndex when worker stops short: a subsequent batch/dispose rejects cleanly.
    const missingFake = fakeSource('missing-index', 2, jobs.length)
    const missingPool = createComputePool(SCALE_ADD_KERNEL, missingFake.source, { maxWorkers: 2 })
    const pendingMissing = missingPool.runBatch(jobs, { setup })
    await new Promise((r) => setTimeout(r, 15))
    await missingPool.dispose()
    await assert.rejects(() => pendingMissing, /disposed/)
  }

  // 6. Setup / transport / worker-death serial fallback with zero unhandledRejection.
  {
    const unhandled: unknown[] = []
    const onUnhandled = (reason: unknown): void => { unhandled.push(reason) }
    process.on('unhandledRejection', onUnhandled)
    try {
      for (const mode of ['create-error', 'setup-error', 'send-install-error', 'send-batch-error'] as const) {
        const fake = fakeSource(mode, 2, jobs.length)
        const pool = createComputePool(SCALE_ADD_KERNEL, fake.source, { maxWorkers: 2 })
        const recovered = await pool.runBatch(jobs, { setup })
        assertResultsEqual(recovered, serialExpected, mode)
        assert.equal(pool.stats().mode, 'serial')
        assert.equal(pool.stats().fallback, 'startup')
        await pool.dispose()
      }

      // Worker death mid-batch recovers serially.
      const deathFake = fakeSource('reverse-workers-and-jobs', 2, jobs.length)
      const deathPool = createComputePool(SCALE_ADD_KERNEL, deathFake.source, { maxWorkers: 2 })
      const inFlight = deathPool.runBatch(jobs, { setup })
      await new Promise((r) => setTimeout(r, 0))
      deathFake.ports[0].fail(new Error('worker died mid-batch'))
      const recovered = await inFlight
      assertResultsEqual(recovered, serialExpected, 'worker death recovery')
      assert.equal(deathPool.stats().fallback, 'startup')
      await deathPool.dispose()

      // Disposal during install/batch rejects cleanly without unhandledRejection.
      const disposeFake = fakeSource('reverse-workers-and-jobs', 2, jobs.length)
      const disposePool = createComputePool(SCALE_ADD_KERNEL, disposeFake.source, { maxWorkers: 2 })
      const pending = disposePool.runBatch(jobs, { setup })
      await new Promise((r) => setTimeout(r, 0))
      await disposePool.dispose()
      await assert.rejects(() => pending, /disposed/)
      await assert.rejects(() => disposePool.runBatch(jobs, { setup }), /disposed/)

      await new Promise((r) => setTimeout(r, 15))
      assert.deepEqual(unhandled, [], 'zero unhandled rejections across fallback and disposal')
    } finally {
      process.off('unhandledRejection', onUnhandled)
    }
  }

  // 7. Real Node worker_threads execution with dynamic kernelModules hook.
  {
    const originalSnapshot = setup.weights.slice()
    const nodeSource = createNodeComputeWorkerSource<ScaleAddSetup, ScaleAddJob, ScaleAddResult>({
      availableParallelism: 6,
      kernelModules: [import.meta.url],
    })
    const pool = createComputePool(SCALE_ADD_KERNEL, nodeSource, { maxWorkers: 3 })
    const first = await pool.runBatch(jobs.slice(0, 4), { setup, contextKey: 'node-ctx-1' })
    const second = await pool.runBatch(jobs.slice(4, 8), { setup, contextKey: 'node-ctx-1' })
    assertResultsEqual([...first, ...second], serialExpected, 'real node worker_threads')
    assert.deepEqual(setup.weights, originalSnapshot, 'caller TypedArray must stay untouched and non-detached')
    assert.equal(pool.stats().mode, 'parallel')
    assert.equal(pool.stats().workers, 3)
    assert.equal(pool.stats().installs, 1)
    assert.equal(pool.stats().batches, 2)

    pool.releaseContext()
    const setup2: ScaleAddSetup = { factor: 0.5, weights: setup.weights }
    const third = await pool.runBatch(jobs, { setup: setup2, contextKey: 'node-ctx-2' })
    assertResultsEqual(third, SCALE_ADD_KERNEL.create(setup2).run(jobs), 'real node worker_threads after releaseContext')
    assert.equal(pool.stats().installs, 2)
    await pool.dispose()
  }

  // 8. Regression: installContext with jobCountHint=1 must invalidate any prior parallel worker context.
  {
    const fake = fakeSource('normal', 2, jobs.length)
    const pool = createComputePool(SCALE_ADD_KERNEL, fake.source, { maxWorkers: 2 })
    const setupA: ScaleAddSetup = { factor: 2, weights: setup.weights }
    const setupB: ScaleAddSetup = { factor: 10, weights: setup.weights }
    await pool.installContext(setupA, 'ctx-a', 4)
    const first = await pool.runBatch(jobs.slice(0, 2))
    assertResultsEqual(first, SCALE_ADD_KERNEL.create(setupA).run(jobs.slice(0, 2)), 'prior parallel context')

    await pool.installContext(setupB, 'ctx-b', 1)
    const second = await pool.runBatch(jobs.slice(0, 4))
    assertResultsEqual(
      second,
      SCALE_ADD_KERNEL.create(setupB).run(jobs.slice(0, 4)),
      'subsequent installContext with serial hint must not run against stale worker context',
    )
    await pool.dispose()
  }

  // 9. Regression: jobs carrying TypedArrays must not detach caller buffers or corrupt serial crash fallback.
  {
    const nodeSource = createNodeComputeWorkerSource<JobBufSetup, JobBufJob, number>({
      availableParallelism: 6,
      kernelModules: [import.meta.url],
    })
    const pool = createComputePool(JOB_BUF_CRASH_KERNEL, nodeSource, { maxWorkers: 2 })
    const buf0 = new Float32Array([10, 20])
    const buf1 = new Float32Array([30, 40])
    const bufJobs: ComputeJob<JobBufJob>[] = [
      { jobIndex: 0, payload: { data: buf0 } },
      { jobIndex: 1, payload: { data: buf1 } },
    ]
    const recovered = await pool.runBatch(bufJobs, {
      setup: { crashWorker0: true },
      contextKey: 'job-buf-crash',
    })
    assert.equal(buf0.byteLength, 8, 'caller job buffer must stay non-detached on serial fallback')
    assert.deepEqual(recovered.map((r) => r.payload), [30, 70])
    await pool.dispose()
  }

  // 10. Regression: overlapping runBatch calls must settle (queue or reject) rather than silently hanging.
  {
    const fake = fakeSource('reverse-workers-and-jobs', 2, jobs.length)
    const pool = createComputePool(SCALE_ADD_KERNEL, fake.source, { maxWorkers: 2 })
    const p1 = pool.runBatch(jobs.slice(0, 4), { setup, contextKey: 'overlap' })
    const p2 = pool.runBatch(jobs.slice(4, 8), { setup, contextKey: 'overlap' })
    void p1.catch(() => {})
    void p2.catch(() => {})
    const settled = await Promise.race([
      Promise.allSettled([p1, p2]).then(() => true),
      new Promise<boolean>((resolve) => setTimeout(() => resolve(false), 150)),
    ])
    await pool.dispose()
    assert.equal(settled, true, 'overlapping runBatch calls must not hang indefinitely')
  }

  // 11. Regression (bug 1): warm-worker partial install mismatch across 4 -> 2 -> 4 jobs.
  {
    const fake = fakeSource('normal', 4, jobs.length, 8)
    const pool = createComputePool(SCALE_ADD_KERNEL, fake.source, { maxWorkers: 4 })
    const setup1: ScaleAddSetup = { factor: 2, weights: setup.weights }
    const setup2: ScaleAddSetup = { factor: 5, weights: setup.weights }

    const r1 = await pool.runBatch(jobs.slice(0, 4), { setup: setup1, contextKey: 'ctx-1' })
    assertResultsEqual(r1, SCALE_ADD_KERNEL.create(setup1).run(jobs.slice(0, 4)), '4-worker ctx-1')

    const r2 = await pool.runBatch(jobs.slice(0, 2), { setup: setup2, contextKey: 'ctx-2' })
    assertResultsEqual(r2, SCALE_ADD_KERNEL.create(setup2).run(jobs.slice(0, 2)), '2-worker ctx-2')

    const r3 = await pool.runBatch(jobs.slice(0, 4), { setup: setup2, contextKey: 'ctx-2' })
    assertResultsEqual(r3, SCALE_ADD_KERNEL.create(setup2).run(jobs.slice(0, 4)), '4-worker ctx-2 must re-install all 4 ports')
    assert.equal(pool.stats().mode, 'parallel')
    await pool.dispose()
  }

  // 12. Regression (bug 2): releaseContext() mid-install rejects cleanly without degrade() or serial fallback.
  {
    let releaseSlowInstall!: () => void
    let installCount = 0
    const slowPorts: Array<ComputeWorkerPort<ScaleAddSetup, ScaleAddJob, ScaleAddResult>> = []
    const slowSource: ComputeWorkerSource<ScaleAddSetup, ScaleAddJob, ScaleAddResult> = {
      availableParallelism: 6,
      create(index) {
        let replyHandler: ((reply: ComputeWorkerReply<ScaleAddResult>) => void) | null = null
        let instance: ReturnType<typeof SCALE_ADD_KERNEL.create> | null = null
        let installedEpoch = -1
        const port: ComputeWorkerPort<ScaleAddSetup, ScaleAddJob, ScaleAddResult> = {
          post(message) {
            if (message.kind === 'install') {
              installCount += 1
              instance = SCALE_ADD_KERNEL.create(message.setup)
              installedEpoch = message.epoch
              if (message.epoch === 2 && index === 0) {
                releaseSlowInstall = () => {
                  replyHandler?.({
                    kind: 'installed',
                    protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
                    epoch: message.epoch,
                  })
                }
                return
              }
              setTimeout(() => {
                replyHandler?.({
                  kind: 'installed',
                  protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
                  epoch: message.epoch,
                })
              }, 0)
            } else if (message.kind === 'batch' && instance && installedEpoch === message.epoch) {
              const results = instance.run(message.jobs)
              setTimeout(() => {
                replyHandler?.({ kind: 'result', epoch: message.epoch, batchId: message.batchId, results })
              }, 0)
            }
          },
          onReply(handler) { replyHandler = handler },
          onFailure() {},
          terminate() {},
        }
        slowPorts.push(port)
        return port
      },
    }

    const pool = createComputePool(SCALE_ADD_KERNEL, slowSource, { maxWorkers: 2 })
    const abortedInstall = pool.runBatch(jobs.slice(0, 2), { setup, contextKey: 'ctx-abort' })
    await new Promise((r) => setTimeout(r, 10))
    assert.ok(installCount >= 2, 'install reached workers')
    pool.releaseContext()
    await assert.rejects(() => abortedInstall, /context released/)
    releaseSlowInstall?.()
    assert.equal(pool.stats().fallback, 'none', 'releaseContext mid-install must not trigger startup fallback')

    const setupNext: ScaleAddSetup = { factor: 3, weights: setup.weights }
    const nextOut = await pool.runBatch(jobs.slice(0, 2), { setup: setupNext, contextKey: 'ctx-next' })
    assertResultsEqual(nextOut, SCALE_ADD_KERNEL.create(setupNext).run(jobs.slice(0, 2)), 'next context after mid-install release')
    assert.equal(pool.stats().mode, 'parallel', 'pool stays parallel after mid-install releaseContext')
    assert.equal(pool.stats().fallback, 'none')
    await pool.dispose()
  }

  // 13. Regression (bug 3): synchronous onFailure inside ensurePorts terminates port cleanly without leaking it.
  {
    let terminatedCount = 0
    const syncFailSource: ComputeWorkerSource<ScaleAddSetup, ScaleAddJob, ScaleAddResult> = {
      availableParallelism: 6,
      create() {
        return {
          post() {},
          onReply() {},
          onFailure(handler) {
            handler(new Error('immediate buffered startup failure'))
          },
          terminate() {
            terminatedCount += 1
          },
        }
      },
    }
    const pool = createComputePool(SCALE_ADD_KERNEL, syncFailSource, { maxWorkers: 2 })
    const recovered = await pool.runBatch(jobs.slice(0, 2), { setup, contextKey: 'sync-fail' })
    assertResultsEqual(recovered, serialExpected.slice(0, 2), 'sync onFailure serial fallback')
    assert.equal(pool.stats().mode, 'serial')
    assert.equal(pool.stats().fallback, 'startup')
    assert.equal(pool.stats().workers, 0, 'no leaked port in pool.stats().workers')
    assert.ok(terminatedCount >= 1, 'synchronous failure terminated the created port')
    await pool.dispose()
  }

  console.log('src/engine/computePool/pool.test.ts: all assertions passed')
}

if (isMainThread) {
  await runTests()
}
