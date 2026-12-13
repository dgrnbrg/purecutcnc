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
 * Multi-worker parity suite for Wave 2 Stream #28 (`surfaceParallelKernels.ts`).
 *
 * Compares synchronous `computeOperationToolpath` against:
 * 1. Real 4-thread `node:worker_threads` `ComputePool` (`availableParallelism: 6`).
 * 2. Hostile reverse-order `SurfaceComputePoolProvider` (shuffles result order).
 *
 * Run with: ./node_modules/.bin/tsx src/engine/toolpaths/surfaceMultiWorkerParity.test.ts
 */

import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import {
  defaultTool,
  newProject,
  polygonProfile,
  rectProfile,
  type Operation,
  type Project,
  type SketchFeature,
  type Tool,
} from '../../types/project'
import { normalizeProject } from '../../store/projectStore'
import { projectWithFeatures } from '../../test/projectFixtures'
import { hillsWaterlineProject } from '../../test/waterlineHillsFixture'
import { slopeTestMesh, surfaceTestProject } from '../../test/surfaceSlopeFixtures'
import { createComputePool, type ComputePool } from '../computePool/pool'
import { createNodeComputeWorkerSource, registerNodeKernelModule } from '../computePool/nodeTransport'
import {
  getRegisteredComputeKernel,
  type ComputeJob,
  type ComputeJobResult,
  type ComputeKernel,
} from '../computePool/protocol'
import './surfaceParallelKernels'
import type { SurfaceComputePoolProvider } from './surfaceParallelKernels'
import { computeOperationToolpath, computeOperationToolpathAsync, type OperationToolpathEnvelope } from './generateOperation'
import { buildParityCorpus, postParityCase } from './parityCorpus'
import { canonicalize } from './parityRecord'
import { DEFAULT_WATERLINE_SLICE_VERTEX_BUDGET } from './finishSurfaceWaterline'
import {
  clearWorkerGeometryCache,
  getWorkerGeometryCacheStats,
  resetWorkerGeometryCacheStats,
} from './workerGeometryCache'

registerNodeKernelModule(new URL('./surfaceParallelKernels.ts', import.meta.url).href)

const sha256 = (value: string): string => createHash('sha256').update(value, 'utf8').digest('hex')

interface ParitySuitePool {
  readonly provider: SurfaceComputePoolProvider
  readonly maxWorkersUsed: () => number
  readonly batchCount: () => number
  dispose(): Promise<void>
}

function createRealNodeWorkerPool(): ParitySuitePool {
  const source = createNodeComputeWorkerSource({ availableParallelism: 6 })
  const pools = new Map<string, ComputePool<unknown, unknown, unknown>>()
  let peakWorkers = 0
  let batches = 0

  return {
    provider: {
      async runKernelBatch<TSetup, TJob, TResult>(
        kernelId: string,
        setup: TSetup,
        jobs: readonly ComputeJob<TJob>[],
        options?: { readonly contextKey?: string },
      ): Promise<readonly ComputeJobResult<TResult>[] | null> {
        const kernel = getRegisteredComputeKernel(kernelId) as ComputeKernel<unknown, unknown, unknown> | undefined
        if (!kernel) return null
        let pool = pools.get(kernelId)
        if (!pool) {
          pool = createComputePool(kernel, source, { maxWorkers: 4 })
          pools.set(kernelId, pool)
        }
        const results = await pool.runBatch(
          jobs as readonly ComputeJob<unknown>[],
          { setup, contextKey: options?.contextKey },
        )
        batches += 1
        const stats = pool.stats()
        if (stats.workers > peakWorkers) peakWorkers = stats.workers
        return results as readonly ComputeJobResult<TResult>[]
      },
    },
    maxWorkersUsed: () => peakWorkers,
    batchCount: () => batches,
    async dispose() {
      for (const pool of pools.values()) {
        await pool.dispose()
      }
      pools.clear()
    },
  }
}

function createReverseOrderFakePool(): SurfaceComputePoolProvider {
  return {
    async runKernelBatch<TSetup, TJob, TResult>(
      kernelId: string,
      setup: TSetup,
      jobs: readonly ComputeJob<TJob>[],
    ): Promise<readonly ComputeJobResult<TResult>[] | null> {
      const kernel = getRegisteredComputeKernel(kernelId) as ComputeKernel<TSetup, TJob, TResult> | undefined
      if (!kernel) return null
      const instance = kernel.create(setup)
      try {
        const reversedJobs = jobs.slice().reverse()
        return instance.run(reversedJobs)
      } finally {
        instance.dispose?.()
      }
    },
  }
}

function buildSawtoothTubeBinaryStlDataUrl(pointCount: number): string {
  const triangles = pointCount * 2
  const buffer = new ArrayBuffer(84 + triangles * 50)
  const view = new DataView(buffer)
  view.setUint32(80, triangles, true)

  const bottom: Array<[number, number, number]> = []
  const top: Array<[number, number, number]> = []
  for (let i = 0; i < pointCount; i += 1) {
    const theta = (i / pointCount) * Math.PI * 2
    const r = 38 + 2 * Math.sin(7 * theta) + (i % 2 === 0 ? 0.15 : -0.15)
    bottom.push([r * 1.04 * Math.cos(theta), r * 1.04 * Math.sin(theta), 0])
    top.push([r * Math.cos(theta), r * Math.sin(theta), 3])
  }

  let offset = 84
  const writeVertex = (p: readonly [number, number, number]): void => {
    view.setFloat32(offset, p[0], true)
    view.setFloat32(offset + 4, p[1], true)
    view.setFloat32(offset + 8, p[2], true)
    offset += 12
  }
  const writeTri = (
    a: readonly [number, number, number],
    b: readonly [number, number, number],
    c: readonly [number, number, number],
  ): void => {
    offset += 12 // normal zeroed
    writeVertex(a)
    writeVertex(b)
    writeVertex(c)
    offset += 2 // attribute byte count
  }

  for (let i = 0; i < pointCount; i += 1) {
    const next = (i + 1) % pointCount
    writeTri(bottom[i], bottom[next], top[next])
    writeTri(bottom[i], top[next], top[i])
  }

  const base64 = Buffer.from(buffer).toString('base64')
  return `data:model/stl;base64,${base64}`
}

function makeRoughTrochoidalProject(): { project: Project; operationId: string } {
  const { project: base } = surfaceTestProject(
    slopeTestMesh((x, y) => {
      const d = Math.hypot(x - 10, y - 10)
      return d < 4 ? 4 : Math.max(0, 4 - (d - 4) * 0.6)
    }, 20, 20, 2),
    2,
  )
  const roughOp: Operation = {
    ...base.operations[0],
    id: 'rough-troch',
    name: 'Rough Trochoidal',
    kind: 'rough_surface',
    pass: 'rough',
    pocketPattern: 'trochoidal',
    stepdown: 1.5,
    stepover: 0.55,
    stockToLeaveRadial: 0.1,
    stockToLeaveAxial: 0.1,
    pocketFeedReduction: 'engagement',
  }
  return {
    project: normalizeProject({ ...base, operations: [roughOp] }),
    operationId: 'rough-troch',
  }
}

function makeThreeToolLinked2dProject(): { project: Project; op3Id: string } {
  const base = newProject('linked-3-tool-2d', 'mm')
  const t12: Tool = { ...defaultTool('mm', 1), id: 't12', name: '12mm Flat', type: 'flat_endmill', diameter: 12, maxCutDepth: 12 }
  const t6: Tool = { ...defaultTool('mm', 2), id: 't6', name: '6mm Flat', type: 'flat_endmill', diameter: 6, maxCutDepth: 12 }
  const t2: Tool = { ...defaultTool('mm', 3), id: 't2', name: '2mm Flat', type: 'flat_endmill', diameter: 2, maxCutDepth: 12 }

  const pocket: SketchFeature = {
    id: 'pk1',
    name: 'Pocket With Narrow Branch',
    kind: 'polygon',
    folderId: null,
    sketch: {
      profile: polygonProfile([
        { x: 4, y: 4 }, { x: 32, y: 4 }, { x: 32, y: 16 }, { x: 46, y: 16 },
        { x: 46, y: 19 }, { x: 32, y: 19 }, { x: 32, y: 34 }, { x: 4, y: 34 },
      ]),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
    operation: 'subtract',
    z_top: 8,
    z_bottom: 1,
    visible: true,
    locked: false,
  }
  const island: SketchFeature = {
    id: 'isl1',
    name: 'Island',
    kind: 'rect',
    folderId: null,
    sketch: {
      profile: rectProfile(18, 22, 4, 4),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
    operation: 'add',
    z_top: 6,
    z_bottom: 1,
    visible: true,
    locked: false,
  }

  const baseOp: Omit<Operation, 'id' | 'name' | 'toolRef' | 'chainLink'> = {
    kind: 'pocket',
    target: { source: 'features', featureIds: ['pk1'] },
    pass: 'rough',
    enabled: true,
    showToolpath: true,
    debugToolpath: false,
    stepdown: 2,
    stepover: 0.4,
    feed: 900,
    plungeFeed: 300,
    rpm: 18000,
    pocketPattern: 'offset',
    pocketAngle: 0,
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
    finishWalls: true,
    finishFloor: true,
    carveDepth: 2,
    maxCarveDepth: 2,
    cutDirection: 'conventional',
    machiningOrder: 'level_first',
  }

  const op1: Operation = { ...baseOp, id: 'rest-1', name: 'Rough 12mm', toolRef: 't12' }
  const op2: Operation = { ...baseOp, id: 'rest-2', name: 'Rest 6mm', toolRef: 't6', chainLink: { role: 'rest', rootId: 'rest-1' } }
  const op3: Operation = { ...baseOp, id: 'rest-3', name: 'Rest 2mm', toolRef: 't2', chainLink: { role: 'rest', rootId: 'rest-1' } }

  const proj = normalizeProject(projectWithFeatures({
    ...base,
    stock: { ...base.stock, shape: 'block', profile: rectProfile(0, 0, 56, 44), thickness: 8 },
    tools: [t12, t6, t2],
    operations: [op1, op2, op3],
  }, [pocket, island]))
  return { project: proj, op3Id: 'rest-3' }
}

function makeThreeToolLinked3dProject(): { project: Project; op3Id: string } {
  const steep = (x: number, y: number): number => {
    const cx = x - 14
    const cy = y - 12
    const r = Math.hypot(cx, cy)
    const wall = r < 7 ? 5 * Math.exp(-(r * r) / 14) : 0
    const groove = Math.abs(y - 12) < 2.2 && x > 4 && x < 24 ? -2.4 : 0
    return 3 + wall + groove
  }
  const { project: baseProj } = surfaceTestProject(slopeTestMesh(steep, 28, 24, 1.5), 12)
  const t12: Tool = { ...defaultTool('mm', 1), id: 't12', name: '12mm Ball', type: 'ball_endmill', diameter: 12 }
  const t6: Tool = { ...defaultTool('mm', 2), id: 't6', name: '6mm Ball', type: 'ball_endmill', diameter: 6 }
  const t2: Tool = { ...defaultTool('mm', 3), id: 't2', name: '2mm Ball', type: 'ball_endmill', diameter: 2 }

  const opTemplate = baseProj.operations[0]
  const op1: Operation = {
    ...opTemplate,
    id: 'surf-rest-1',
    name: 'Finish 12mm',
    toolRef: 't12',
    pocketPattern: 'parallel',
    stepover: 0.5,
  }
  const op2: Operation = {
    ...opTemplate,
    id: 'surf-rest-2',
    name: 'Rest 6mm',
    toolRef: 't6',
    pocketPattern: 'parallel',
    stepover: 0.5,
    chainLink: { role: 'rest', rootId: 'surf-rest-1' },
  }
  const op3: Operation = {
    ...opTemplate,
    id: 'surf-rest-3',
    name: 'Rest 2mm',
    toolRef: 't2',
    pocketPattern: 'parallel',
    stepover: 0.5,
    chainLink: { role: 'rest', rootId: 'surf-rest-1' },
  }

  return {
    project: normalizeProject({
      ...baseProj,
      tools: [t12, t6, t2],
      operations: [op1, op2, op3],
    }),
    op3Id: 'surf-rest-3',
  }
}

function makeWaterlineRefusalProject(): { project: Project; operationId: string } {
  const fileData = buildSawtoothTubeBinaryStlDataUrl(DEFAULT_WATERLINE_SLICE_VERTEX_BUDGET + 800)
  const base = newProject('waterline-refusal', 'mm')
  const tool: Tool = { ...defaultTool('mm', 1), id: 't1', name: '2mm Ball', type: 'ball_endmill', diameter: 2 }
  const model: SketchFeature = {
    id: 'dense-tube',
    name: 'Dense Tube',
    kind: 'stl',
    folderId: null,
    stl: {
      format: 'stl',
      fileData,
      scale: 1,
      axisSwap: 'none',
      silhouettePaths: [[
        { x: -46, y: -46 },
        { x: 46, y: -46 },
        { x: 46, y: 46 },
        { x: -46, y: 46 },
      ]],
    },
    sketch: {
      profile: rectProfile(-46, -46, 92, 92),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
    operation: 'model',
    z_top: 3,
    z_bottom: 0,
    visible: true,
    locked: false,
  }
  const op: Operation = {
    id: 'wl-refuse',
    name: 'Waterline Refusal',
    kind: 'finish_surface',
    target: { source: 'features', featureIds: ['dense-tube'] },
    toolRef: 't1',
    pass: 'finish',
    enabled: true,
    showToolpath: true,
    debugToolpath: false,
    stepdown: 0.6,
    stepover: 0.3,
    feed: 900,
    plungeFeed: 300,
    rpm: 18000,
    pocketPattern: 'waterline',
    pocketAngle: 0,
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
    finishWalls: true,
    finishFloor: true,
    carveDepth: 0.6,
    maxCarveDepth: 0.6,
    cutDirection: 'conventional',
    machiningOrder: 'level_first',
  }
  const project = normalizeProject(projectWithFeatures({
    ...base,
    tools: [tool],
    operations: [op],
  }, [model]))
  return { project, operationId: 'wl-refuse' }
}

async function assertFullParity(
  label: string,
  project: Project,
  operationId: string,
  realPool: SurfaceComputePoolProvider,
  reversePool: SurfaceComputePoolProvider,
  options: { readonly allowEmpty?: boolean; readonly checkEngagement?: boolean } = {},
): Promise<OperationToolpathEnvelope> {
  const operation = project.operations.find((candidate) => candidate.id === operationId)
  assert.ok(operation, `${label}: operation ${operationId} must exist`)

  const syncEnv = computeOperationToolpath(project, operation, { trace: true })
  const workerEnv = await computeOperationToolpathAsync(project, operation, {
    trace: true,
    surfaceBatchPool: realPool,
  })
  const reverseEnv = await computeOperationToolpathAsync(project, operation, {
    trace: true,
    surfaceBatchPool: reversePool,
  })

  assert.ok(syncEnv && workerEnv && reverseEnv, `${label}: all modes must return an envelope`)
  if (!options.allowEmpty) {
    assert.ok(syncEnv.result.moves.length > 0, `${label}: expected non-empty moves`)
  }

  const syncResultJson = canonicalize(syncEnv.result)
  const workerResultJson = canonicalize(workerEnv.result)
  const reverseResultJson = canonicalize(reverseEnv.result)
  assert.equal(sha256(workerResultJson), sha256(syncResultJson), `${label}: 4-thread result diverges from sync`)
  assert.equal(sha256(reverseResultJson), sha256(syncResultJson), `${label}: reverse-order result diverges from sync`)

  const syncMovesHash = sha256(canonicalize(syncEnv.result.moves))
  assert.equal(sha256(canonicalize(workerEnv.result.moves)), syncMovesHash, `${label}: worker moves mismatch`)
  assert.equal(sha256(canonicalize(reverseEnv.result.moves)), syncMovesHash, `${label}: reverse moves mismatch`)

  const syncWarnHash = sha256(canonicalize(syncEnv.result.warnings))
  assert.equal(sha256(canonicalize(workerEnv.result.warnings)), syncWarnHash, `${label}: worker warnings mismatch`)
  assert.equal(sha256(canonicalize(reverseEnv.result.warnings)), syncWarnHash, `${label}: reverse warnings mismatch`)

  const syncBoundsHash = sha256(canonicalize(syncEnv.result.bounds))
  assert.equal(sha256(canonicalize(workerEnv.result.bounds)), syncBoundsHash, `${label}: worker bounds mismatch`)
  assert.equal(sha256(canonicalize(reverseEnv.result.bounds)), syncBoundsHash, `${label}: reverse bounds mismatch`)

  const syncEng = 'engagementTelemetry' in syncEnv.result ? syncEnv.result.engagementTelemetry ?? null : null
  const workerEng = 'engagementTelemetry' in workerEnv.result ? workerEnv.result.engagementTelemetry ?? null : null
  const reverseEng = 'engagementTelemetry' in reverseEnv.result ? reverseEnv.result.engagementTelemetry ?? null : null
  const syncEngHash = sha256(canonicalize(syncEng))
  assert.equal(
    sha256(canonicalize(workerEng)),
    syncEngHash,
    `${label}: worker engagement telemetry mismatch`,
  )
  assert.equal(
    sha256(canonicalize(reverseEng)),
    syncEngHash,
    `${label}: reverse engagement telemetry mismatch`,
  )
  if (options.checkEngagement) {
    assert.ok(syncEng, `${label}: expected engagement telemetry`)
  }

  const syncGcodeHash = sha256(postParityCase(project, operation, syncEnv.result))
  const workerGcodeHash = sha256(postParityCase(project, operation, workerEnv.result))
  const reverseGcodeHash = sha256(postParityCase(project, operation, reverseEnv.result))
  assert.equal(workerGcodeHash, syncGcodeHash, `${label}: posted worker G-code SHA-256 mismatch`)
  assert.equal(reverseGcodeHash, syncGcodeHash, `${label}: posted reverse G-code SHA-256 mismatch`)

  console.log(`   ✓ ${label} (${syncEnv.result.moves.length} moves, G-code ${syncGcodeHash.slice(0, 12)})`)
  return syncEnv
}

async function main(): Promise<void> {
  console.log('\nSurface & 3D Rest Multi-Worker Parity Suite')
  const nodePool = createRealNodeWorkerPool()
  const reversePool = createReverseOrderFakePool()

  try {
    const corpus = buildParityCorpus()
    const byId = new Map(corpus.map((c) => [c.id, c]))

    // 1. Parallel Finish (real STL + tabs) & slope + clamp variant
    const parallelTabCase = byId.get('variant/3d-imported-block-test3-tabbed/op6792424')!
    await assertFullParity('finish_surface/parallel (real STL + tabs)', parallelTabCase.project, parallelTabCase.operationId, nodePool.provider, reversePool)

    const { project: cliffSlopeBase } = surfaceTestProject(
      slopeTestMesh((x, y) => (x > 18 && x < 30 ? 8 : 2 + y * 0.2), 48, 36, 1),
      4,
    )
    const cliffSlopeProj: Project = {
      ...cliffSlopeBase,
      clamps: [{ id: 'c1', name: 'clamp1', type: 'step_clamp', x: 40, y: 12, w: 6, h: 6, height: 15, visible: true }],
      operations: cliffSlopeBase.operations.map((op) => ({
        ...op,
        finishSlopeMin: 5,
        finishSlopeMax: 85,
        stepover: 0.35,
      })),
    }
    await assertFullParity('finish_surface/parallel (slope + #1301 cliff + clamp)', cliffSlopeProj, cliffSlopeProj.operations[0].id, nodePool.provider, reversePool)

    // 2. Constant Scallop (#1295 crests + adaptive scallop height)
    const constantScallopCase = byId.get('variant/3d-imported-block-test3-constant-scallop/op6792424-constant-scallop')!
    await assertFullParity('finish_surface/constant_scallop (#1295)', constantScallopCase.project, constantScallopCase.operationId, nodePool.provider, reversePool)

    // 3. Waterline (#685 critical floors + #698 adaptive refinement + #699 plateau tip fills)
    const hillsCase = hillsWaterlineProject({ spanX: 60, spanY: 45, cell: 1.5, plateauZ: 10, stepdown: 1, microStepover: 0.35 })
    await assertFullParity('finish_surface/waterline (#685/#698/#699 hills)', hillsCase.project, hillsCase.operation.id, nodePool.provider, reversePool)

    // 4. 3D Cleanup (offset with tabs + seeded_offset with engagement telemetry)
    const cleanupOffsetCase = byId.get('variant/model-in-pocket-tabbed/op6792442')!
    await assertFullParity('finish_surface_cleanup/offset (tabs)', cleanupOffsetCase.project, cleanupOffsetCase.operationId, nodePool.provider, reversePool)

    const cleanupSeededProj: Project = {
      ...cleanupOffsetCase.project,
      operations: cleanupOffsetCase.project.operations.map((op) => op.id === cleanupOffsetCase.operationId
        ? { ...op, pocketPattern: 'seeded_offset', pocketFeedReduction: 'engagement' }
        : op),
    }
    await assertFullParity('finish_surface_cleanup/seeded_offset', cleanupSeededProj, cleanupOffsetCase.operationId, nodePool.provider, reversePool, { checkEngagement: true })

    // 5. 3D Roughing (offset with tabs, parallel, trochoidal)
    const roughOffsetCase = byId.get('variant/3d-imported-block-test3-tabbed/op6792423')!
    await assertFullParity('rough_surface/offset (tabs)', roughOffsetCase.project, roughOffsetCase.operationId, nodePool.provider, reversePool)

    const roughParallelProj: Project = {
      ...roughOffsetCase.project,
      operations: roughOffsetCase.project.operations.map((op) => op.id === roughOffsetCase.operationId
        ? { ...op, pocketPattern: 'parallel' }
        : op),
    }
    await assertFullParity('rough_surface/parallel', roughParallelProj, roughOffsetCase.operationId, nodePool.provider, reversePool)

    const roughTroch = makeRoughTrochoidalProject()
    await assertFullParity('rough_surface/trochoidal', roughTroch.project, roughTroch.operationId, nodePool.provider, reversePool, { checkEngagement: true })

    // 6. 3-tool Linked Rest (2.5D & 3D)
    const linked2d = makeThreeToolLinked2dProject()
    await assertFullParity('linked_rest 2.5D (12mm -> 6mm -> 2mm)', linked2d.project, linked2d.op3Id, nodePool.provider, reversePool)

    const linked3d = makeThreeToolLinked3dProject()
    await assertFullParity('linked_rest 3D finish_surface (12mm -> 6mm -> 2mm)', linked3d.project, linked3d.op3Id, nodePool.provider, reversePool)

    // 7. Fail-closed budget refusals (0 partial moves)
    const wlRefusal = makeWaterlineRefusalProject()
    const wlRefusalSync = await assertFullParity(
      'refusal: waterline surface3dMeshTooDense (0 partial moves)',
      wlRefusal.project,
      wlRefusal.operationId,
      nodePool.provider,
      reversePool,
      { allowEmpty: true },
    )
    assert.ok(wlRefusalSync.result.warnings.some((w) => w.code === 'surface3dMeshTooDense'))
    assert.equal(wlRefusalSync.result.moves.length, 0)

    const { project: trochBase } = surfaceTestProject(
      slopeTestMesh((x, y) => (Math.hypot(x - 45, y - 45) < 10 ? 3 : 0), 90, 90, 15),
      4,
    )
    const trochRefusalProj: Project = normalizeProject({
      ...trochBase,
      operations: trochBase.operations.map((op) => ({
        ...op,
        id: 'rough-troch-refusal',
        kind: 'rough_surface',
        pass: 'rough',
        pocketPattern: 'trochoidal',
        stepdown: 1.0,
        stepover: 0.25,
        trochoidalStepover: 0.012,
      })),
    })
    const trochRefusalSync = await assertFullParity(
      'refusal: rough_surface pocketTrochoidalMoveBudget (0 partial moves)',
      trochRefusalProj,
      'rough-troch-refusal',
      nodePool.provider,
      reversePool,
      { allowEmpty: true },
    )
    assert.ok(trochRefusalSync.result.warnings.some((w) => w.code === 'pocketTrochoidalMoveBudget'))
    assert.equal(trochRefusalSync.result.moves.length, 0)

    // 8. Multi-worker proof
    assert.ok(nodePool.batchCount() >= 5, `expected multiple pooled kernel batches, got ${nodePool.batchCount()}`)
    assert.ok(nodePool.maxWorkersUsed() >= 2, `expected real parallel workers >= 2, got ${nodePool.maxWorkersUsed()}`)
    console.log(`   ✓ 4-thread pool verified: ${nodePool.batchCount()} batches, peak ${nodePool.maxWorkersUsed()} workers`)

    // 9. Worker geometry cache reuse on parameter edits
    clearWorkerGeometryCache()
    resetWorkerGeometryCacheStats()
    const cacheOp = parallelTabCase.project.operations.find((o) => o.id === parallelTabCase.operationId)!
    await computeOperationToolpathAsync(parallelTabCase.project, cacheOp, { surfaceBatchPool: reversePool })
    const afterFirst = getWorkerGeometryCacheStats()
    assert.ok(afterFirst.misses > 0, 'first run must populate workerGeometryCache')
    const editedProject: Project = {
      ...parallelTabCase.project,
      operations: parallelTabCase.project.operations.map((o) => o.id === parallelTabCase.operationId
        ? { ...o, stepover: (o.stepover ?? 0.3) * 0.9, feed: (o.feed ?? 800) + 100 }
        : o),
    }
    const editedOp = editedProject.operations.find((o) => o.id === parallelTabCase.operationId)!
    await computeOperationToolpathAsync(editedProject, editedOp, { surfaceBatchPool: reversePool })
    const afterSecond = getWorkerGeometryCacheStats()
    assert.ok(afterSecond.hits > afterFirst.hits, `expected cache hits after parameter edit, got ${afterSecond.hits} vs ${afterFirst.hits}`)
    assert.ok(afterSecond.residentBytes <= afterSecond.maxBytes, 'cache must remain bounded by 128 MiB cap')
    console.log(`   ✓ workerGeometryCache reuse verified (${afterSecond.hits} hits, ${Math.round(afterSecond.residentBytes / 1024)} KiB resident)`)
  } finally {
    await nodePool.dispose()
  }

  console.log('\nAll surfaceMultiWorkerParity checks passed!')
}

await main()
