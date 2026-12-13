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
 * Bounded worker pool tests for `surfaceComputePool.ts` (`#675` / `#1115`):
 * - Pure worker-count & 512 MiB budget planning
 * - Real Node `worker_threads` T = 32 tiled curvature parity vs synchronous CPU
 * - Reversed arrival order, duplicate task refusal, stale-epoch / stale-batch
 *   poisoning rejection, compute error propagation, startup/send/death serial
 *   fallback, and mid-batch disposal safety.
 *
 * Run with: npx tsx src/engine/toolpaths/surfaceComputePool.test.ts
 */

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { Worker } from 'node:worker_threads'

import {
  buildSurfaceCurvatureField,
  computeSurfaceCurvatureTile,
} from './surfaceCurvatureField'
import type { SurfaceCurvatureField } from './surfaceCurvatureField'
import { computeOperationToolpath, computeOperationToolpathAsync } from './generateOperation'
import type { SurfaceCurvatureComputeInfo } from './generateOperation'
import { projectWithFeatures } from '../../test/projectFixtures'
import {
  defaultTool,
  newProject,
  rectProfile,
  type Operation,
  type SketchFeature,
  type Tool,
} from '../../types/project'
import type { PocketToolpathResult } from './types'
import {
  SURFACE_COMPUTE_PROTOCOL_VERSION,
  createSurfaceComputeKernel,
  isSurfaceComputeWorkerReply,
  partitionSurfaceTiles,
} from './surfaceComputeProtocol'
import type {
  SurfaceComputeKernel,
  SurfaceComputeSetupPayload,
  SurfaceComputeTileJob,
  SurfaceComputeTileResult,
  SurfaceComputeWorkerReply,
  SurfaceComputeWorkerRequest,
} from './surfaceComputeProtocol'
import {
  MAX_SURFACE_COMPUTE_WORKERS,
  SURFACE_COMPUTE_POOL_BUDGET_BYTES,
  buildSurfaceCurvatureFieldAsync,
  createSurfaceComputePool,
  estimateSurfaceWorkerBytes,
  planSurfaceComputePool,
} from './surfaceComputePool'
import type {
  SurfaceComputeWorkerPort,
  SurfaceComputeWorkerSource,
} from './surfaceComputePool'

function buildMixedSurfaceGrid(width = 96, height = 96, cellSize = 0.12): {
  data: Float32Array
  width: number
  height: number
  cellSize: number
} {
  const data = new Float32Array(width * height)
  for (let r = 0; r < height; r += 1) {
    const y = (r - height * 0.5) * cellSize
    for (let c = 0; c < width; c += 1) {
      const x = (c - width * 0.5) * cellSize
      if (r < 2 && c < 2) {
        data[r * width + c] = Number.NEGATIVE_INFINITY
        continue
      }
      const dome = 4.0 * Math.exp(-(x * x + y * y) / 12)
      const saddle = 0.04 * (x * x - y * y)
      const cliff = x > 1.2 && y > -1.5 && y < 1.5 ? 1.8 : 0
      data[r * width + c] = Math.fround(3.0 + dome + saddle + cliff)
    }
  }
  return { data, width, height, cellSize }
}

function assertFieldsIdentical(actual: SurfaceCurvatureField, expected: SurfaceCurvatureField, label: string): void {
  assert.equal(actual.width, expected.width, `${label}: width`)
  assert.equal(actual.height, expected.height, `${label}: height`)
  assert.equal(actual.cellSize, expected.cellSize, `${label}: cellSize`)
  assert.equal(actual.sigmaCells, expected.sigmaCells, `${label}: sigmaCells`)
  assert.deepEqual(actual.smoothedZ, expected.smoothedZ, `${label}: smoothedZ`)
  assert.deepEqual(actual.gradX, expected.gradX, `${label}: gradX`)
  assert.deepEqual(actual.gradY, expected.gradY, `${label}: gradY`)
  assert.deepEqual(actual.kappa1, expected.kappa1, `${label}: kappa1`)
  assert.deepEqual(actual.kappa2, expected.kappa2, `${label}: kappa2`)
  assert.deepEqual(actual.maxGradBlock, expected.maxGradBlock, `${label}: maxGradBlock`)
  assert.deepEqual(actual.maxCurvBlock, expected.maxCurvBlock, `${label}: maxCurvBlock`)
}

// ── 1. Zero SharedArrayBuffer hygiene check ────────────────────────────────

{
  for (const rel of ['surfaceComputeProtocol.ts', 'surfaceComputePool.ts']) {
    const src = readFileSync(new URL(`./${rel}`, import.meta.url), 'utf8')
    const codeOnly = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '')
    assert.ok(!codeOnly.includes('SharedArrayBuffer'), `${rel} must not use SharedArrayBuffer`)
    assert.ok(!codeOnly.includes('document.createElement'), `${rel} must not use document.createElement`)
  }
}

// ── 2. Worker planning & 512 MiB budget arithmetic ─────────────────────────

{
  const plan = planSurfaceComputePool
  const smallBytes = 1024 * 1024
  assert.equal(plan({ tileCount: 64, availableParallelism: 20, perWorkerBytes: smallBytes }).workers, MAX_SURFACE_COMPUTE_WORKERS)
  assert.equal(plan({ tileCount: 64, availableParallelism: 4, perWorkerBytes: smallBytes }).workers, 2)
  assert.equal(plan({ tileCount: 64, availableParallelism: 3, perWorkerBytes: smallBytes }).reason, 'serial-cores')
  assert.equal(plan({ tileCount: 3, availableParallelism: 20, perWorkerBytes: smallBytes }).workers, 3)
  assert.equal(plan({ tileCount: 1, availableParallelism: 20, perWorkerBytes: smallBytes }).reason, 'serial-one-tile')
  assert.equal(plan({ tileCount: 64, perWorkerBytes: smallBytes }).reason, 'serial-unknown-concurrency')
  assert.equal(plan({ tileCount: 64, availableParallelism: 32, perWorkerBytes: smallBytes, maxWorkers: 32 }).workers, 8,
    'maxWorkers may not lift 8-worker ceiling')

  const largeBytes = 150 * 1024 * 1024
  const budgeted = plan({ tileCount: 64, availableParallelism: 20, perWorkerBytes: largeBytes })
  assert.equal(budgeted.budgetWorkers, Math.floor(SURFACE_COMPUTE_POOL_BUDGET_BYTES / largeBytes))
  assert.equal(budgeted.workers, 3, '512 MiB budget caps 150 MiB/worker to 3 workers')
  assert.equal(plan({ tileCount: 64, availableParallelism: 20, perWorkerBytes: largeBytes * 4 }).reason, 'serial-budget')

  const setup: SurfaceComputeSetupPayload = {
    protocolVersion: SURFACE_COMPUTE_PROTOCOL_VERSION,
    width: 1024,
    height: 1024,
    cellSize: 0.1,
    effectiveTipRadius: 1.5,
    tileSize: 512,
    heightData: new Float32Array(1024 * 1024),
  }
  const perWorker = estimateSurfaceWorkerBytes(setup)
  assert.ok(perWorker > setup.heightData.byteLength, 'worker budget includes scratch + tile outputs')
  console.log(`worker plan: 8-worker cap, 512 MiB budget (${(perWorker / 1048576).toFixed(2)} MB/worker for 1024x1024)`)
}

// ── 3. Real Node worker_threads T = 32 parity ──────────────────────────────

function createNodeSurfaceWorkerSource(availableParallelism = 4): SurfaceComputeWorkerSource {
  const protocolUrl = new URL('./surfaceComputeProtocol.ts', import.meta.url).href
  const workerScript = `
    const { parentPort } = require('node:worker_threads');
    import('tsx/esm/api').then(async (tsx) => {
      const protocol = await tsx.tsImport(${JSON.stringify(protocolUrl)}, ${JSON.stringify(import.meta.url)});
      let kernel = null;
      const post = (reply, transfer = []) => parentPort.postMessage(reply, transfer);
      post({ kind: 'ready', protocolVersion: protocol.SURFACE_COMPUTE_PROTOCOL_VERSION });
      parentPort.on('message', (msg) => {
        if (!protocol.isSurfaceComputeWorkerRequest(msg)) {
          post({ kind: 'error', epoch: -1, batchId: -1, phase: 'compute', message: 'invalid request' });
          return;
        }
        try {
          if (msg.kind === 'install') {
            kernel = protocol.createSurfaceComputeKernel(msg.setup);
            post({ kind: 'installed', protocolVersion: protocol.SURFACE_COMPUTE_PROTOCOL_VERSION });
          } else if (msg.kind === 'batch') {
            if (!kernel) throw new Error('batch before install');
            const results = kernel.run(msg.jobs);
            post(
              { kind: 'result', epoch: msg.epoch, batchId: msg.batchId, results },
              protocol.surfaceComputeResultTransfer(results),
            );
          } else if (msg.kind === 'dispose') {
            kernel = null;
          }
        } catch (err) {
          post({
            kind: 'error',
            epoch: msg.epoch ?? -1,
            batchId: msg.batchId ?? -1,
            phase: msg.kind === 'install' ? 'install' : 'compute',
            message: err instanceof Error ? err.message : String(err),
          });
        }
      });
    }).catch((err) => {
      parentPort.postMessage({
        kind: 'error',
        epoch: -1,
        batchId: -1,
        phase: 'install',
        message: 'worker bootstrap failed: ' + String(err),
      });
    });
  `

  return {
    availableParallelism,
    create() {
      const worker = new Worker(workerScript, { eval: true })
      let replyHandler: ((reply: SurfaceComputeWorkerReply) => void) | null = null
      let failureHandler: ((error: Error) => void) | null = null
      const buffered: SurfaceComputeWorkerReply[] = []
      let bufferedErr: Error | null = null
      let terminated = false

      worker.on('message', (data: unknown) => {
        if (!isSurfaceComputeWorkerReply(data)) return
        if (replyHandler === null) buffered.push(data)
        else replyHandler(data)
      })
      worker.on('error', (error: Error) => {
        if (terminated) return
        terminated = true
        if (failureHandler === null) bufferedErr = error
        else failureHandler(error)
      })
      worker.on('exit', (code: number) => {
        if (terminated) return
        terminated = true
        const err = new Error(`worker exited with code ${code}`)
        if (failureHandler === null) bufferedErr = err
        else failureHandler(err)
      })

      return {
        post(message, transfer) {
          worker.postMessage(message, transfer as ArrayBuffer[])
        },
        onReply(handler) {
          replyHandler = handler
          while (buffered.length > 0) handler(buffered.shift()!)
        },
        onFailure(handler) {
          failureHandler = handler
          if (bufferedErr !== null) {
            const err = bufferedErr
            bufferedErr = null
            handler(err)
          }
        },
        async terminate() {
          if (terminated) return
          terminated = true
          await worker.terminate()
        },
      }
    },
  }
}

{
  const grid = buildMixedSurfaceGrid(96, 96, 0.12)
  const snapshot = grid.data.slice()
  const sync = buildSurfaceCurvatureField(grid, 2.0)

  const nodeSource = createNodeSurfaceWorkerSource(6)
  const { field, stats } = await buildSurfaceCurvatureFieldAsync(grid, 2.0, nodeSource, {
    tileSize: 32,
    maxWorkers: 3,
  })
  assert.equal(stats.mode, 'parallel')
  assert.equal(stats.workers, 3)
  assert.equal(stats.fallback, 'none')
  assert.deepEqual(grid.data, snapshot, 'caller heightData must remain untouched & non-detached')
  assertFieldsIdentical(field, sync, 'real Node worker_threads T=32')
  console.log(`real worker_threads: 3 workers across 9 tiles (T=32), bit-exact parity`)
}

// ── 4. Fake transport: reversed order, stale epoch/batch, duplicates, errors ──

type FakeMode =
  | 'reverse'
  | 'stale-epoch'
  | 'stale-batch'
  | 'duplicate'
  | 'compute-error'
  | 'install-error'
  | 'send-error'

function poisonedResults(jobs: readonly SurfaceComputeTileJob[]): SurfaceComputeTileResult[] {
  return jobs.map((job) => {
    const len = job.tileWidth * job.tileHeight
    return {
      taskIndex: job.taskIndex,
      x0: job.x0,
      y0: job.y0,
      tileWidth: job.tileWidth,
      tileHeight: job.tileHeight,
      smoothedZ: new Float32Array(len).fill(999),
      gradX: new Float32Array(len).fill(999),
      gradY: new Float32Array(len).fill(999),
      kappa1: new Float32Array(len).fill(999),
      kappa2: new Float32Array(len).fill(999),
    }
  })
}

class FakeTilePort implements SurfaceComputeWorkerPort {
  private kernel: SurfaceComputeKernel | null = null
  private replyHandler: ((reply: SurfaceComputeWorkerReply) => void) | null = null
  private failureHandler: ((error: Error) => void) | null = null
  private terminated = false
  private readonly index: number
  private readonly mode: FakeMode
  private readonly workerCount: number

  constructor(index: number, mode: FakeMode, workerCount: number) {
    this.index = index
    this.mode = mode
    this.workerCount = workerCount
  }

  post(message: SurfaceComputeWorkerRequest): void {
    if (this.terminated) return
    if (this.mode === 'send-error' && message.kind === 'batch') {
      throw new Error(`worker ${this.index} transport closed`)
    }
    const delay = this.mode === 'reverse' ? (this.workerCount - this.index) * 3 : 0
    setTimeout(() => this.handle(message), delay)
  }

  private handle(message: SurfaceComputeWorkerRequest): void {
    if (this.terminated) return
    switch (message.kind) {
      case 'install':
        if (this.mode === 'install-error') {
          this.replyHandler?.({
            kind: 'error',
            epoch: message.epoch,
            batchId: -1,
            phase: 'install',
            message: 'install out of memory',
          })
          return
        }
        this.kernel = createSurfaceComputeKernel(message.setup)
        this.replyHandler?.({ kind: 'installed', protocolVersion: SURFACE_COMPUTE_PROTOCOL_VERSION })
        return
      case 'batch': {
        if (!this.kernel) return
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
        const results = this.kernel.run(message.jobs)
        if (this.mode === 'duplicate' && this.index === 0) {
          this.replyHandler?.({ kind: 'result', epoch: message.epoch, batchId: message.batchId, results })
          this.replyHandler?.({ kind: 'result', epoch: message.epoch, batchId: message.batchId, results })
          return
        }
        if (this.mode === 'stale-epoch' && this.index === 0) {
          this.replyHandler?.({
            kind: 'result',
            epoch: message.epoch - 1,
            batchId: message.batchId,
            results: poisonedResults(message.jobs),
          })
        }
        if (this.mode === 'stale-batch' && this.index === 0) {
          this.replyHandler?.({
            kind: 'result',
            epoch: message.epoch,
            batchId: message.batchId - 1,
            results: poisonedResults(message.jobs),
          })
        }
        this.replyHandler?.({ kind: 'result', epoch: message.epoch, batchId: message.batchId, results })
        return
      }
      case 'dispose':
        this.terminated = true
        this.kernel = null
        return
    }
  }

  onReply(handler: (reply: SurfaceComputeWorkerReply) => void): void {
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

function fakeTileSource(mode: FakeMode, workerCount: number): {
  source: SurfaceComputeWorkerSource
  ports: FakeTilePort[]
} {
  const ports: FakeTilePort[] = []
  return {
    ports,
    source: {
      availableParallelism: 8,
      create(index) {
        const port = new FakeTilePort(index, mode, workerCount)
        ports.push(port)
        return port
      },
    },
  }
}

{
  const grid = buildMixedSurfaceGrid(96, 96, 0.12)
  const sync = buildSurfaceCurvatureField(grid, 2.0)
  const jobs = partitionSurfaceTiles(grid.width, grid.height, 32)
  const setup: SurfaceComputeSetupPayload = {
    protocolVersion: SURFACE_COMPUTE_PROTOCOL_VERSION,
    width: grid.width,
    height: grid.height,
    cellSize: grid.cellSize,
    effectiveTipRadius: 2.0,
    tileSize: 32,
    heightData: grid.data,
  }

  for (const mode of ['reverse', 'stale-epoch', 'stale-batch'] as const) {
    const fake = fakeTileSource(mode, 3)
    const { field, stats } = await buildSurfaceCurvatureFieldAsync(grid, 2.0, fake.source, {
      tileSize: 32,
      maxWorkers: 3,
    })
    assertFieldsIdentical(field, sync, mode)
    assert.equal(stats.workers, 3)
    assert.equal(stats.fallback, 'none')
    if (mode !== 'reverse') {
      assert.ok(stats.rejectedReplies > 0, `${mode} must reject poisoned replies`)
    }
    console.log(`pool ordering (${mode}): exact parity, rejectedReplies=${stats.rejectedReplies}`)
  }

  // Duplicate result refused.
  {
    const fake = fakeTileSource('duplicate', 2)
    const pool = createSurfaceComputePool(setup, fake.source, { maxWorkers: 2 })
    await assert.rejects(() => pool.runBatch(jobs), /duplicate result|not assigned/)
    await pool.dispose()
  }

  // Compute error propagates (never masked by serial retry).
  {
    const fake = fakeTileSource('compute-error', 2)
    const pool = createSurfaceComputePool(setup, fake.source, { maxWorkers: 2 })
    await assert.rejects(() => pool.runBatch(jobs), /kernel compute failure/)
    await pool.dispose()
  }

  // Startup / install / send-error / worker-death fallback to serial with zero unhandled rejections.
  const unhandled: unknown[] = []
  const onUnhandled = (reason: unknown): void => { unhandled.push(reason) }
  process.on('unhandledRejection', onUnhandled)
  try {
    for (const mode of ['install-error', 'send-error'] as const) {
      const fake = fakeTileSource(mode, 2)
      const { field, stats } = await buildSurfaceCurvatureFieldAsync(grid, 2.0, fake.source, {
        tileSize: 32,
        maxWorkers: 2,
      })
      assertFieldsIdentical(field, sync, mode)
      assert.equal(stats.mode, 'serial')
      assert.equal(stats.fallback, 'startup')
    }

    // Worker death mid-batch falls back to serial.
    const deathFake = fakeTileSource('reverse', 2)
    const deathPool = createSurfaceComputePool(setup, deathFake.source, { maxWorkers: 2 })
    const inFlight = deathPool.runBatch(jobs)
    await new Promise((r) => setTimeout(r, 0))
    deathFake.ports[0].fail(new Error('worker terminated unexpectedly'))
    const recovered = await inFlight
    assert.equal(recovered.length, jobs.length)
    assert.equal(deathPool.stats().fallback, 'startup')
    await deathPool.dispose()

    // Mid-install disposal rejects instead of running serial or hanging.
    const disposeInstallFake = fakeTileSource('reverse', 2)
    const disposeInstallPool = createSurfaceComputePool(setup, disposeInstallFake.source, { maxWorkers: 2 })
    const pendingInstall = disposeInstallPool.runBatch(jobs)
    await new Promise((r) => setTimeout(r, 0))
    await disposeInstallPool.dispose()
    await assert.rejects(() => pendingInstall, /disposed/)
    await assert.rejects(() => disposeInstallPool.runBatch(jobs), /disposed/)

    // Mid-batch disposal rejects instead of hanging, and post-dispose calls throw.
    const disposeFake = fakeTileSource('reverse', 2)
    const disposePool = createSurfaceComputePool(setup, disposeFake.source, { maxWorkers: 2 })
    const pending = disposePool.runBatch(jobs)
    await new Promise((r) => setTimeout(r, 8))
    await disposePool.dispose()
    await assert.rejects(() => pending, /disposed/)
    await assert.rejects(() => disposePool.runBatch(jobs), /disposed/)

    await new Promise((r) => setTimeout(r, 10))
    assert.deepEqual(unhandled, [], 'no unhandled rejections on fallback or disposal')
    console.log('pool failures & disposal: clean serial fallback and rejection settling verified')
  } finally {
    process.off('unhandledRejection', onUnhandled)
  }
}

// ── 5. ComputeOperationAsyncOptions end-to-end wiring (S4b) ─────────────────

function buildTestGridStlDataUrl(
  nx: number,
  ny: number,
  step: number,
  fn: (x: number, y: number) => number,
): string {
  const lines = ['solid s4b_wiring']
  const emitTri = (
    x0: number, y0: number, z0: number,
    x1: number, y1: number, z1: number,
    x2: number, y2: number, z2: number,
  ): void => {
    lines.push('  facet normal 0 0 0', '    outer loop')
    lines.push(`      vertex ${x0} ${y0} ${z0}`)
    lines.push(`      vertex ${x1} ${y1} ${z1}`)
    lines.push(`      vertex ${x2} ${y2} ${z2}`)
    lines.push('    endloop', '  endfacet')
  }
  for (let iy = 0; iy < ny; iy += 1) {
    const y0 = iy * step
    const y1 = (iy + 1) * step
    for (let ix = 0; ix < nx; ix += 1) {
      const x0 = ix * step
      const x1 = (ix + 1) * step
      const z00 = fn(x0, y0)
      const z10 = fn(x1, y0)
      const z01 = fn(x0, y1)
      const z11 = fn(x1, y1)
      emitTri(x0, y0, z00, x1, y0, z10, x1, y1, z11)
      emitTri(x0, y0, z00, x1, y1, z11, x0, y1, z01)
    }
  }
  lines.push('endsolid s4b_wiring')
  return `data:model/stl;base64,${Buffer.from(lines.join('\n'), 'utf8').toString('base64')}`
}

{
  // #675 purity check on wired modules: zero DOM globals or SharedArrayBuffer on sync path.
  for (const rel of ['./generateOperation.ts', './finishSurface.ts']) {
    const src = readFileSync(new URL(rel, import.meta.url), 'utf8')
    const codeOnly = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '')
    assert.ok(!codeOnly.includes('document.createElement'), `${rel} must never call document.createElement`)
    assert.ok(!codeOnly.includes('SharedArrayBuffer'), `${rel} must never use SharedArrayBuffer`)
    assert.ok(!/\bwindow\b/.test(codeOnly), `${rel} must stay DOM-free (no window)`)
  }

  // 28x28 mm relief with 1.5 mm concave grooves so 1/4" ball triggers unreached_concave_detail.
  const stlDataUrl = buildTestGridStlDataUrl(28, 28, 1.0, (x, y) => {
    if (x < 3 || x > 25 || y < 3 || y > 25) return 5.0
    const pitch = 4.0
    const local = ((x - 3) % pitch) - pitch / 2
    if (Math.abs(local) < 0.75) {
      return 5.0 - Math.sqrt(Math.max(0, 0.75 * 0.75 - local * local))
    }
    return 5.0
  })

  const project = newProject('S4bAsyncWiringTest', 'mm')
  project.stock = { ...project.stock, profile: rectProfile(0, 0, 28, 28), thickness: 5 }
  const ballTool: Tool = {
    ...defaultTool('mm', 1),
    id: 'ball-quarter-s4b',
    name: '1/4 Ball',
    type: 'ball_endmill',
    diameter: 6.35,
    cuttingLength: 15,
    defaultStepdown: 1.5,
    defaultStepover: 0.4,
    maxCutDepth: 20,
  }
  project.tools.push(ballTool)

  const modelFeature: SketchFeature = {
    id: 'model-s4b',
    name: 'Grooved Plaque',
    kind: 'stl',
    folderId: null,
    operation: 'model',
    z_top: 5,
    z_bottom: 0,
    visible: true,
    locked: false,
    stl: {
      format: 'stl',
      fileData: stlDataUrl,
      scale: 1,
      axisSwap: 'none',
      silhouettePaths: [[
        { x: 0, y: 0 },
        { x: 28, y: 0 },
        { x: 28, y: 28 },
        { x: 0, y: 28 },
      ]],
    },
    sketch: {
      profile: rectProfile(0, 0, 28, 28),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
  }

  const finishOp: Operation = {
    id: 'op-finish-s4b',
    name: 'Finish Relief',
    kind: 'finish_surface',
    pass: 'finish',
    enabled: true,
    showToolpath: true,
    debugToolpath: false,
    target: { source: 'features', featureIds: [modelFeature.id] },
    toolRef: ballTool.id,
    stepdown: 1.5,
    stepover: 0.4,
    feed: 1200,
    plungeFeed: 400,
    rpm: 16000,
    pocketPattern: 'parallel',
    pocketAngle: 0,
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
    finishWalls: true,
    finishFloor: true,
    carveDepth: 1,
    maxCarveDepth: 1,
    cutDirection: 'conventional',
    machiningOrder: 'feature_first',
    retractHeight: 2,
  }
  const fullProject = projectWithFeatures({ ...project, operations: [finishOp] }, [modelFeature])

  const syncEnv = computeOperationToolpath(fullProject, finishOp)
  assert.ok(syncEnv, 'sync computeOperationToolpath returns envelope')
  const syncResult = syncEnv.result as PocketToolpathResult
  assert.ok(syncResult.moves.length > 0)
  assert.ok(syncResult.ballContactTelemetry, 'sync result includes ballContactTelemetry')

  // Tier 3 CPU fallback through async driver.
  let tier3Info: SurfaceCurvatureComputeInfo | undefined
  const tier3Env = await computeOperationToolpathAsync(fullProject, finishOp, {
    onSurfaceCurvatureComputed: (info) => { tier3Info = info },
  })
  assert.ok(tier3Env && tier3Info)
  assert.equal(tier3Info.backend, 'cpu-fallback')
  assert.deepEqual(tier3Env.result.moves, syncResult.moves, 'async moves stay identical to sync')
  const tier3Telemetry = (tier3Env.result as PocketToolpathResult).ballContactTelemetry
  assert.ok(tier3Telemetry, 'Tier 3 async result includes ballContactTelemetry')

  // Tier 2 worker pool via fakeTileSource (T=16 so multi-tile pool runs in parallel).
  let tier2Info: SurfaceCurvatureComputeInfo | undefined
  const poolFake = fakeTileSource('reverse', 3)
  const tier2Env = await computeOperationToolpathAsync(fullProject, finishOp, {
    surfaceUseWebGL2: false,
    surfaceComputeSource: poolFake.source,
    surfacePoolOptions: { tileSize: 16, maxWorkers: 3 },
    onSurfaceCurvatureComputed: (info) => { tier2Info = info },
  })
  assert.ok(tier2Env && tier2Info)
  assert.equal(tier2Info.backend, 'pool-parallel')
  assert.equal(tier2Info.poolStats?.workers, 3)
  assertFieldsIdentical(tier2Info.field, tier3Info.field, 'Tier 2 pool vs Tier 3 CPU')
  assert.deepEqual(tier2Env.result.moves, syncResult.moves, 'Tier 2 async moves stay identical to sync')

  // Tier 1 injected shader evaluator path (and mutation proof that precomputedCurvature flows to ballContactAnalyzer).
  let tier1Info: SurfaceCurvatureComputeInfo | undefined
  const tier1Env = await computeOperationToolpathAsync(fullProject, finishOp, {
    surfaceShaderOptions: {
      tileSize: 16,
      tileEvaluator: (patch, _sigma, _radius, cellSize) => {
        const res = computeSurfaceCurvatureTile(
          {
            data: patch.paddedData,
            width: patch.pW,
            height: patch.pH,
            cellSize,
          },
          3.175,
          {
            x0: patch.localX0,
            y0: patch.localY0,
            tileWidth: patch.tile.tileWidth,
            tileHeight: patch.tile.tileHeight,
          },
          patch.halo,
        )
        return {
          ...res,
          x0: patch.tile.x0,
          y0: patch.tile.y0,
        }
      },
    },
    onSurfaceCurvatureComputed: (info) => { tier1Info = info },
  })
  assert.ok(tier1Env && tier1Info)
  assert.equal(tier1Info.backend, 'injected-evaluator')
  assert.deepEqual(tier1Env.result.moves, syncResult.moves, 'Tier 1 async moves stay identical to sync')

  // Mutation proof: passing a synthetic precomputedCurvature with extreme negative kappa2
  // must propagate through generateFinishSurfaceToolpath -> ballContactAnalyzer and trigger
  // unreached_concave_detail even if the mesh itself wouldn't trigger it.
  const injectedKappa = new Float32Array(tier3Info.field.width * tier3Info.field.height).fill(-1.5)
  const mutatedEnv = await computeOperationToolpathAsync(fullProject, finishOp, {
    precomputedCurvature: {
      ...tier3Info.field,
      kappa2: injectedKappa,
    },
  })
  assert.ok(mutatedEnv)
  const mutatedTelemetry = (mutatedEnv.result as PocketToolpathResult).ballContactTelemetry
  assert.ok(mutatedTelemetry?.advisories.some((a) => a.kind === 'unreached_concave_detail'))
  assert.ok(mutatedEnv.result.warnings.some((w) => w.code === 'finishBitFitUnreachedConcaveDetail'))
  console.log('ComputeOperationAsyncOptions S4b wiring (Tier 1/2/3 + precomputedCurvature flow): verified')
}
