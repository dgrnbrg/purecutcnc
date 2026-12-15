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
 * Unit tests for `nestedWorkerTransport.ts` and `computeSub.worker.ts`:
 * - Shared `<= 6`-worker multiplexing across multiple `kernelId`s + LRU eviction re-install.
 * - Web-Lock grant await before marking `parentLockActive` / posting `install`, plus
 *   fallback to ping loop when `locks.request` rejects.
 * - Lease-timeout fallback when `navigator.locks` is unavailable, refreshed by parent `ping`.
 * - `clearWorkerGeometryCache()` on `releaseContext` and `dispose`.
 * - Generation `AbortSignal` cancellation via `setActiveSignal`.
 * - Graceful serial fallback when `Worker` throws on construction.
 *
 * Run with: npx tsx src/app/toolpathGeneration/nestedWorkerTransport.test.ts
 */

import assert from 'node:assert/strict'

import { registerComputeKernel } from '../../engine/computePool/protocol'
import type { ComputeKernel } from '../../engine/computePool/protocol'
import { attachComputeSubWorkerScope } from '../../engine/computePool/subWorkerRunner'
import {
  getOrBuildCachedArtifact,
  getWorkerGeometryCacheStats,
  clearWorkerGeometryCache,
} from '../../engine/toolpaths/workerGeometryCache'
import { attachComputeSubWorker, COMPUTE_SUB_WORKER_ECHO_KERNEL_ID } from './computeSub.worker'
import type { ComputeSubLockManager, ComputeSubWorkerScope } from './computeSub.worker'
import { createNestedWorkerTransport, MAX_NESTED_COMPUTE_WORKERS } from './nestedWorkerTransport'
import type { NestedWorkerLike, NestedWorkerLockManager } from './nestedWorkerTransport'

class FakeLockManager implements NestedWorkerLockManager, ComputeSubLockManager {
  private readonly held = new Set<string>()
  private readonly waiters = new Map<string, Array<() => void>>()
  deferGrant = false
  rejectNext = false
  private pendingGrants: Array<() => void> = []

  async request(name: string, callback: () => void | Promise<void>): Promise<void> {
    if (this.rejectNext) {
      this.rejectNext = false
      throw new Error('LockManager unavailable')
    }
    if (this.deferGrant) {
      await new Promise<void>((resolve) => {
        this.pendingGrants.push(resolve)
      })
    }
    if (this.held.has(name)) {
      await new Promise<void>((resolve) => {
        const list = this.waiters.get(name) ?? []
        list.push(resolve)
        this.waiters.set(name, list)
      })
    }
    this.held.add(name)
    try {
      await callback()
    } finally {
      this.held.delete(name)
      const next = this.waiters.get(name)?.shift()
      if (next) next()
    }
  }

  releaseDeferredGrants(): void {
    this.deferGrant = false
    const pending = this.pendingGrants.splice(0)
    for (const resolve of pending) resolve()
  }

  forceReleaseLock(name: string): void {
    this.held.delete(name)
    const queue = this.waiters.get(name)
    if (!queue) return
    while (queue.length > 0) {
      queue.shift()!()
    }
  }

  isHeld(name: string): boolean {
    return this.held.has(name)
  }
}

interface FakeSubWorkerPair {
  readonly parentSide: NestedWorkerLike
  readonly childClosed: () => boolean
  readonly releaseChildCount: () => number
  readonly sentMessages: Array<{ readonly kind?: string; readonly parentLockName?: string }>
}

function createFakeSubWorker(options: {
  readonly locks: NestedWorkerLockManager | null
  readonly leaseTimeoutMs?: number
}): FakeSubWorkerPair {
  let closed = false
  let releaseContextCount = 0
  const sentMessages: Array<{ readonly kind?: string; readonly parentLockName?: string }> = []

  const parentSide: NestedWorkerLike = {
    onmessage: null,
    onmessageerror: null,
    onerror: null,
    postMessage(message) {
      if (closed) return
      const msg = message as { kind?: string; parentLockName?: string }
      sentMessages.push({ kind: msg.kind, parentLockName: msg.parentLockName })
      if (msg.kind === 'releaseContext') {
        releaseContextCount += 1
      }
      queueMicrotask(() => {
        childScope.onmessage?.({ data: message } as MessageEvent<unknown>)
      })
    },
    terminate() {
      closed = true
    },
  }

  const childScope: ComputeSubWorkerScope = {
    postMessage(message) {
      if (closed) return
      queueMicrotask(() => {
        parentSide.onmessage?.({ data: message })
      })
    },
    onmessage: null,
    onmessageerror: null,
    close() {
      closed = true
    },
  }

  attachComputeSubWorker(childScope, {
    locks: options.locks,
    ...(options.leaseTimeoutMs !== undefined ? { leaseTimeoutMs: options.leaseTimeoutMs } : {}),
  })

  return {
    parentSide,
    childClosed: () => closed,
    releaseChildCount: () => releaseContextCount,
    sentMessages,
  }
}

const DOUBLE_KERNEL: ComputeKernel<number, number, number> = {
  kernelId: 'test:double',
  create(factor) {
    return {
      run(jobs) {
        return jobs.map((job) => ({ jobIndex: job.jobIndex, payload: job.payload * factor }))
      },
    }
  },
}

const ADD_BUF_KERNEL: ComputeKernel<{ readonly data: Float32Array; readonly add: number }, number, number> = {
  kernelId: 'test:add-buf',
  create(setup) {
    return {
      run(jobs) {
        return jobs.map((j) => ({ jobIndex: j.jobIndex, payload: setup.data[0] + setup.add + j.payload }))
      },
    }
  },
}

const MUL_BUF_KERNEL: ComputeKernel<{ readonly data: Float32Array; readonly mul: number }, number, number> = {
  kernelId: 'test:mul-buf',
  create(setup) {
    return {
      run(jobs) {
        return jobs.map((j) => ({ jobIndex: j.jobIndex, payload: setup.data[0] * setup.mul + j.payload }))
      },
    }
  },
}

registerComputeKernel(DOUBLE_KERNEL)
registerComputeKernel(ADD_BUF_KERNEL)
registerComputeKernel(MUL_BUF_KERNEL)

async function runTests(): Promise<void> {
  // 1. Web-Lock parent-death teardown + deferred lock grant await before install.
  {
    const locks = new FakeLockManager()
    locks.deferGrant = true
    const pairs: FakeSubWorkerPair[] = []
    const transport = createNestedWorkerTransport({
      availableParallelism: 6,
      locks,
      parentLockName: 'purecut-parent-test-lock',
      workerFactory: () => {
        const pair = createFakeSubWorker({ locks })
        pairs.push(pair)
        return pair.parentSide
      },
    })

    const pool = transport.getOrCreatePool(DOUBLE_KERNEL, { maxWorkers: 2 })
    const jobs = [
      { jobIndex: 0, payload: 3 },
      { jobIndex: 1, payload: 7 },
    ]
    const pendingBatch = pool.runBatch(jobs, { setup: 10, contextKey: 'snap-1:op-1' })

    // While lock grant is deferred, install must NOT be posted yet and parentLockActive must be false.
    await new Promise((r) => setTimeout(r, 15))
    assert.equal(transport.stats().parentLockActive, false, 'parentLockActive stays false until lock is granted')
    assert.ok(
      pairs.every((p) => p.sentMessages.every((m) => m.kind !== 'install')),
      'install must await navigator.locks.request grant before posting',
    )

    // Grant lock -> install proceeds with parentLockName and batch completes!
    locks.releaseDeferredGrants()
    const out1 = await pendingBatch
    assert.deepEqual(out1, [
      { jobIndex: 0, payload: 30 },
      { jobIndex: 1, payload: 70 },
    ])
    assert.equal(pairs.length, 2)
    assert.equal(transport.stats().parentLockActive, true)
    assert.ok(locks.isHeld('purecut-parent-test-lock'), 'parent holds exclusive Web Lock')
    assert.ok(
      pairs.every((p) => p.sentMessages.some((m) => m.kind === 'install' && m.parentLockName === 'purecut-parent-test-lock')),
      'install carries parentLockName after lock grant',
    )
    assert.ok(pairs.every((p) => !p.childClosed()), 'warm sub-workers stay open while parent lives')

    // Second batch on same contextKey reuses warm workers without re-installing.
    const out2 = await pool.runBatch(jobs, { setup: 10, contextKey: 'snap-1:op-1' })
    assert.deepEqual(out2, out1)
    assert.equal(pool.stats().installs, 1)
    assert.equal(pool.stats().batches, 2)

    // Snapshot replacement calls evictContext(), releasing kernel context on warm workers.
    transport.evictContext()
    await new Promise((r) => setTimeout(r, 10))
    assert.ok(pairs.every((p) => p.releaseChildCount() === 1), 'evictContext sends releaseContext to warm workers')
    assert.ok(pairs.every((p) => !p.childClosed()), 'evictContext keeps warm workers alive across snapshots')

    // Simulate hard Worker.terminate() killing parent thread -> Web Lock releases -> children close!
    locks.forceReleaseLock('purecut-parent-test-lock')
    await new Promise((r) => setTimeout(r, 15))
    assert.ok(pairs.every((p) => p.childClosed()), 'Web-Lock release immediately invokes self.close() on all sub-workers')

    await transport.dispose()
  }

  // 2. locks.request rejection falls back cleanly to ping loop without parentLockName.
  {
    const locks = new FakeLockManager()
    locks.rejectNext = true
    const pairs: FakeSubWorkerPair[] = []
    const transport = createNestedWorkerTransport({
      availableParallelism: 4,
      locks,
      leasePingIntervalMs: 20,
      workerFactory: () => {
        const pair = createFakeSubWorker({ locks, leaseTimeoutMs: 80 })
        pairs.push(pair)
        return pair.parentSide
      },
    })

    const pool = transport.getOrCreatePool(DOUBLE_KERNEL, { maxWorkers: 2 })
    const out = await pool.runBatch(
      [{ jobIndex: 0, payload: 5 }, { jobIndex: 1, payload: 6 }],
      { setup: 2, contextKey: 'lock-reject-fallback' },
    )
    assert.deepEqual(out, [{ jobIndex: 0, payload: 10 }, { jobIndex: 1, payload: 12 }])
    assert.equal(transport.stats().parentLockActive, false)
    assert.ok(
      pairs.every((p) => p.sentMessages.some((m) => m.kind === 'install' && m.parentLockName === undefined)),
      'rejected locks.request omits parentLockName on install',
    )
    await new Promise((r) => setTimeout(r, 100))
    assert.ok(pairs.every((p) => !p.childClosed()), 'ping loop fallback keeps sub-workers alive after locks rejection')
    await transport.dispose()
  }

  // 3. Lease-timeout fallback when navigator.locks is absent (and ping keeps worker alive).
  {
    const pairs: FakeSubWorkerPair[] = []
    const transport = createNestedWorkerTransport({
      availableParallelism: 4,
      locks: null,
      leasePingIntervalMs: 20,
      workerFactory: () => {
        const pair = createFakeSubWorker({ locks: null, leaseTimeoutMs: 70 })
        pairs.push(pair)
        return pair.parentSide
      },
    })

    const pool = transport.getOrCreatePool(DOUBLE_KERNEL, { maxWorkers: 2 })
    const out = await pool.runBatch(
      [{ jobIndex: 0, payload: 5 }, { jobIndex: 1, payload: 6 }],
      { setup: 2, contextKey: 'lease-test' },
    )
    assert.deepEqual(out, [{ jobIndex: 0, payload: 10 }, { jobIndex: 1, payload: 12 }])
    await new Promise((r) => setTimeout(r, 110))
    assert.ok(pairs.every((p) => !p.childClosed()), 'periodic parent ping keeps sub-workers alive when Web Locks is absent')

    const orphan = createFakeSubWorker({ locks: null, leaseTimeoutMs: 45 })
    orphan.parentSide.postMessage({
      kind: 'install',
      kernelId: COMPUTE_SUB_WORKER_ECHO_KERNEL_ID,
      protocolVersion: 1,
      epoch: 1,
      setup: null,
    })
    await new Promise((r) => setTimeout(r, 15))
    assert.equal(orphan.childClosed(), false, 'sub-worker stays alive before lease timeout')
    await new Promise((r) => setTimeout(r, 60))
    assert.equal(orphan.childClosed(), true, 'orphan sub-worker closes itself after lease timeout')

    await transport.dispose()
  }

  // 4. Single shared <= 6-worker pool across multiple kernelIds + global LRU eviction re-install!
  {
    const locks = new FakeLockManager()
    let spawnedCount = 0
    const transport = createNestedWorkerTransport({
      availableParallelism: 24,
      locks,
      maxBufferBytes: 1024, // Small global budget to exercise LRU eviction across kernels.
      workerFactory: () => {
        spawnedCount += 1
        return createFakeSubWorker({ locks }).parentSide
      },
    })

    // Even requesting maxWorkers=8 across two kernels must cap at <= 6 physical workers total!
    const poolA = transport.getOrCreatePool(ADD_BUF_KERNEL, { maxWorkers: 8 })
    const poolB = transport.getOrCreatePool(MUL_BUF_KERNEL, { maxWorkers: 8 })
    const jobs8 = Array.from({ length: 8 }, (_, jobIndex) => ({ jobIndex, payload: jobIndex }))

    // Each setup has 100 bytes per worker * 6 workers = 600 bytes (<= 1024).
    const setupA = { data: new Float32Array(25).fill(10), add: 5 } // 100B per worker
    const setupB = { data: new Float32Array(25).fill(4), mul: 3 } // 100B per worker

    const outA1 = await poolA.runBatch(jobs8, { setup: setupA, contextKey: 'a-1' })
    assert.deepEqual(outA1.map((r) => r.payload), jobs8.map((j) => 15 + j.payload))
    assert.equal(spawnedCount, MAX_NESTED_COMPUTE_WORKERS, 'physical workers capped at <= 6')
    assert.equal(transport.stats().physicalWorkers, MAX_NESTED_COMPUTE_WORKERS)
    assert.equal(transport.stats().evictions, 0)

    // Installing B (600B) alongside A (600B) exceeds 1024B -> evicts A via LRU!
    const outB1 = await poolB.runBatch(jobs8, { setup: setupB, contextKey: 'b-1' })
    assert.deepEqual(outB1.map((r) => r.payload), jobs8.map((j) => 12 + j.payload))
    assert.equal(spawnedCount, MAX_NESTED_COMPUTE_WORKERS, 'second kernelId reuses same <= 6 physical workers')
    assert.equal(transport.stats().evictions, 1, 'exceeding global budget evicted LRU kernel A')

    // Wait a tick for eviction notification delivery to poolA.
    await new Promise((r) => setTimeout(r, 10))

    // Running poolA again seamlessly re-installs (and evicts B) without crashing!
    const outA2 = await poolA.runBatch(jobs8, { setup: setupA, contextKey: 'a-1' })
    assert.deepEqual(outA2, outA1)
    assert.equal(poolA.stats().installs, 2, 'evicted poolA re-installed cleanly on next batch')
    assert.equal(poolA.stats().fallback, 'none')
    assert.equal(transport.stats().evictions, 2)

    // When both fit under budget, both stay resident concurrently with zero evictions!
    const smallSetupA = { data: new Float32Array(10).fill(2), add: 1 } // 40B * 6 = 240B
    const smallSetupB = { data: new Float32Array(10).fill(3), mul: 2 } // 40B * 6 = 240B
    await poolA.runBatch(jobs8, { setup: smallSetupA, contextKey: 'a-small' })
    const evBefore = transport.stats().evictions
    await poolB.runBatch(jobs8, { setup: smallSetupB, contextKey: 'b-small' })
    await poolA.runBatch(jobs8, { setup: smallSetupA, contextKey: 'a-small' })
    assert.equal(transport.stats().evictions, evBefore, 'both kernels stay resident when combined bytes fit budget')
    assert.equal(spawnedCount, MAX_NESTED_COMPUTE_WORKERS)

    await transport.dispose()
  }

  // 5. Generation AbortSignal via transport.setActiveSignal aborts batch without degrading.
  {
    const locks = new FakeLockManager()
    const transport = createNestedWorkerTransport({
      availableParallelism: 4,
      locks,
      workerFactory: () => createFakeSubWorker({ locks }).parentSide,
    })
    const pool = transport.getOrCreatePool(DOUBLE_KERNEL, { maxWorkers: 2 })
    const ac = new AbortController()
    transport.setActiveSignal(ac.signal)
    ac.abort()
    await assert.rejects(
      () => pool.runBatch([{ jobIndex: 0, payload: 1 }, { jobIndex: 1, payload: 2 }], { setup: 3 }),
      (err: Error) => err.name === 'AbortError',
    )
    transport.setActiveSignal(null)
    const ok = await pool.runBatch([{ jobIndex: 0, payload: 1 }, { jobIndex: 1, payload: 2 }], { setup: 3 })
    assert.deepEqual(ok.map((r) => r.payload), [3, 6])
    assert.equal(pool.stats().mode, 'parallel')
    await transport.dispose()
  }

  // 6. computeSub.worker clears workerGeometryCache on releaseContext when all contexts clear.
  {
    clearWorkerGeometryCache()
    getOrBuildCachedArtifact('sub-cache-test', () => new Float32Array([1, 2, 3]))
    assert.equal(getWorkerGeometryCacheStats().entryCount, 1)

    const pair = createFakeSubWorker({ locks: null, leaseTimeoutMs: 5_000 })
    pair.parentSide.postMessage({
      kind: 'install',
      kernelId: COMPUTE_SUB_WORKER_ECHO_KERNEL_ID,
      protocolVersion: 1,
      epoch: 1,
      setup: null,
    })
    await new Promise((r) => setTimeout(r, 10))
    pair.parentSide.postMessage({ kind: 'releaseContext', epoch: 1 })
    await new Promise((r) => setTimeout(r, 10))
    assert.equal(getWorkerGeometryCacheStats().entryCount, 0, 'releaseContext clears workerGeometryCache when contexts empty')
    pair.parentSide.postMessage({ kind: 'dispose' })
    await new Promise((r) => setTimeout(r, 10))
  }

  // 7. Restricted CSP/webview: new Worker throwing degrades cleanly to serial fallback.
  {
    const transport = createNestedWorkerTransport({
      availableParallelism: 8,
      locks: null,
      workerFactory: () => {
        throw new Error('SecurityError: nested workers disallowed')
      },
    })
    const pool = transport.getOrCreatePool(DOUBLE_KERNEL, { maxWorkers: 4 })
    const out = await pool.runBatch(
      [{ jobIndex: 0, payload: 4 }, { jobIndex: 1, payload: 9 }],
      { setup: 3 },
    )
    assert.deepEqual(out, [{ jobIndex: 0, payload: 12 }, { jobIndex: 1, payload: 27 }])
    assert.equal(pool.stats().mode, 'serial')
    assert.equal(pool.stats().fallback, 'startup')
    await transport.dispose()
  }

  // 8. Probe verifies echo kernel round-trip over shared transport.
  {
    const locks = new FakeLockManager()
    const transport = createNestedWorkerTransport({
      availableParallelism: 4,
      locks,
      workerFactory: () => createFakeSubWorker({ locks }).parentSide,
    })
    const probeResult = await transport.probe()
    assert.equal(probeResult.ok, true, `probe failed: ${probeResult.detail}`)
    await transport.dispose()
  }

  // 9. Default parentLockName stays stable on first lock cycle (lockCycle === 0).
  {
    const locks = new FakeLockManager()
    const transport = createNestedWorkerTransport({
      availableParallelism: 4,
      locks,
      workerFactory: () => createFakeSubWorker({ locks }).parentSide,
    })
    const initialLockName = transport.parentLockName
    const pool = transport.getOrCreatePool(DOUBLE_KERNEL, { maxWorkers: 2 })
    const out = await pool.runBatch([{ jobIndex: 0, payload: 5 }, { jobIndex: 1, payload: 6 }], { setup: 2 })
    assert.deepEqual(out, [{ jobIndex: 0, payload: 10 }, { jobIndex: 1, payload: 12 }])
    assert.equal(
      transport.parentLockName,
      initialLockName,
      'initial parentLockName must not mutate on the first lock acquisition',
    )
    assert.equal(locks.isHeld(initialLockName), true, 'initial parentLockName must be held')
    await transport.dispose()
  }

  // 10. Rejected startupPromise in subWorkerRunner does not deadlock incoming messages.
  {
    const replies: unknown[] = []
    const scope: ComputeSubWorkerScope = {
      postMessage(message: unknown) {
        replies.push(message)
      },
      onmessage: null,
      onmessageerror: null,
      close() {},
    }
    const runner = attachComputeSubWorkerScope(scope, {
      label: 'startup-reject-test',
      locks: null,
      disableLeaseTimer: true,
      startupPromise: Promise.reject(new Error('simulated wasm startup failure')),
    })
    scope.onmessage?.({
      data: {
        kind: 'install',
        kernelId: COMPUTE_SUB_WORKER_ECHO_KERNEL_ID,
        protocolVersion: 1,
        epoch: 1,
        setup: null,
      },
    } as MessageEvent<unknown>)
    await new Promise((r) => setTimeout(r, 20))
    const installed = replies.find(
      (r) => typeof r === 'object' && r !== null && (r as { kind?: string }).kind === 'installed',
    )
    assert.ok(installed, 'sub-worker must still handle install after startupPromise rejects')
    runner.dispose()
  }

  console.log('src/app/toolpathGeneration/nestedWorkerTransport.test.ts: all assertions passed')
}

await runTests()
