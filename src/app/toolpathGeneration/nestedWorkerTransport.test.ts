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
 * - Web-Lock parent-death teardown (releasing parent lock triggers `self.close()`).
 * - Lease-timeout fallback when `navigator.locks` is unavailable, refreshed by
 *   parent `ping` / batch activity.
 * - Warm context retention across batches and `evictContext()` on snapshot replacement.
 * - Graceful serial fallback when `Worker` throws on construction.
 *
 * Run with: npx tsx src/app/toolpathGeneration/nestedWorkerTransport.test.ts
 */

import assert from 'node:assert/strict'

import { registerComputeKernel } from '../../engine/computePool/protocol'
import type { ComputeKernel } from '../../engine/computePool/protocol'
import { attachComputeSubWorker, COMPUTE_SUB_WORKER_ECHO_KERNEL_ID } from './computeSub.worker'
import type { ComputeSubLockManager, ComputeSubWorkerScope } from './computeSub.worker'
import { createNestedWorkerTransport } from './nestedWorkerTransport'
import type { NestedWorkerLike, NestedWorkerLockManager } from './nestedWorkerTransport'

class FakeLockManager implements NestedWorkerLockManager, ComputeSubLockManager {
  private readonly held = new Set<string>()
  private readonly waiters = new Map<string, Array<() => void>>()

  async request(name: string, callback: () => void | Promise<void>): Promise<void> {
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

  /** Simulate hard `Worker.terminate()` on the parent thread releasing all held locks. */
  forceReleaseLock(name: string): void {
    this.held.delete(name)
    const queue = this.waiters.get(name)
    if (!queue) return
    while (queue.length > 0) {
      const next = queue.shift()!
      next()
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
}

function createFakeSubWorker(options: {
  readonly locks: FakeLockManager | null
  readonly leaseTimeoutMs?: number
}): FakeSubWorkerPair {
  let closed = false
  let releaseContextCount = 0

  const parentSide: NestedWorkerLike = {
    onmessage: null,
    onmessageerror: null,
    onerror: null,
    postMessage(message) {
      if (closed) return
      const msg = message as { kind?: string }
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

registerComputeKernel(DOUBLE_KERNEL)

async function runTests(): Promise<void> {
  // 1. Web-Lock parent-death teardown triggers self.close() immediately on lock release.
  {
    const locks = new FakeLockManager()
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
    const out1 = await pool.runBatch(jobs, { setup: 10, contextKey: 'snap-1:op-1' })
    assert.deepEqual(out1, [
      { jobIndex: 0, payload: 30 },
      { jobIndex: 1, payload: 70 },
    ])
    assert.equal(pairs.length, 2)
    assert.ok(locks.isHeld('purecut-parent-test-lock'), 'parent holds exclusive Web Lock')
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

  // 2. Lease-timeout fallback when navigator.locks is absent (and ping keeps worker alive).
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
    // Wait past leaseTimeoutMs (70ms) while transport ping (20ms) is running -> child must stay alive.
    await new Promise((r) => setTimeout(r, 110))
    assert.ok(pairs.every((p) => !p.childClosed()), 'periodic parent ping keeps sub-workers alive when Web Locks is absent')

    // Now test standalone sub-worker whose parent goes silent (no ping) -> self.close() after leaseTimeoutMs.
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

  // 3. Restricted CSP/webview: new Worker throwing degrades cleanly to serial fallback.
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

  // 4. Probe verifies echo kernel round-trip over transport port.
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

  console.log('src/app/toolpathGeneration/nestedWorkerTransport.test.ts: all assertions passed')
}

await runTests()
