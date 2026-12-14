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
 * Strip-tiled Verify parity tests (Plan B3).
 *
 * Run with: npx tsx src/engine/simulation/tiledVerify.test.ts
 */

import assert from 'node:assert/strict'
import { defaultOperationForTarget } from '../../store/helpers/operationDefaults'
import { projectWithFeatures } from '../../test/projectFixtures'
import {
  circleProfile,
  newProject,
  rectProfile,
  type Operation,
  type Project,
  type SketchFeature,
  type SketchProfile,
} from '../../types/project'
import { createNodeComputeWorkerSource } from '../computePool/nodeTransport'
import type { ComputeJob, ComputeJobResult, ComputeWorkerSource } from '../computePool/pool'
import type { ToolpathMove } from '../toolpaths/types'
import { runVerification } from '../../app/verify/verifyRun'
import { createSimulationGrid } from './grid'
import {
  classifyModelDeviation,
  computeModelDeviationTiled,
  modelDeviationRegions,
  verifyAgainstModel,
  type ModelCellAllowances,
  type ModelDeviationRegion,
} from './modelDeviation'
import { buildModelTargetHeightfield, buildModelTargetHeights } from './modelTarget'
import {
  MODEL_DEVIATION_CLASSIFY_KERNEL,
  MODEL_DEVIATION_CLASSIFY_KERNEL_ID,
  MODEL_DEVIATION_REGIONS_KERNEL,
  MODEL_DEVIATION_REGIONS_KERNEL_ID,
  MODEL_TARGET_STRIP_KERNEL,
  MODEL_TARGET_STRIP_KERNEL_ID,
  SIMULATION_TILED_MULTIPLEX_KERNEL,
  disposeSimulationPools,
  hasInFlightSimulationPoolBatch,
  releaseSimulationPoolContexts,
  setDefaultSimulationWorkerSource,
  tiledReplayItemsIntoGridAsync,
} from './tiledReplay'
import type { SimulationGrid, SimulationReplayItem } from './types'

const STRIP_COUNTS = [1, 2, 3, 7, 8] as const

function bytesEqual(a: ArrayBufferView | null | undefined, b: ArrayBufferView | null | undefined, label: string): void {
  if (!a && !b) return
  assert(a && b, `${label}: presence mismatch (${Boolean(a)} vs ${Boolean(b)})`)
  const bufA = Buffer.from(a.buffer, a.byteOffset, a.byteLength)
  const bufB = Buffer.from(b.buffer, b.byteOffset, b.byteLength)
  const cmp = Buffer.compare(bufA, bufB)
  if (cmp !== 0) {
    let firstDiff = -1
    const n = Math.min(bufA.length, bufB.length)
    for (let i = 0; i < n; i += 1) {
      if (bufA[i] !== bufB[i]) {
        firstDiff = i
        break
      }
    }
    assert.fail(`${label}: byte mismatch at byte ${firstDiff}`)
  }
}

function assertRegionsMatch(
  actual: readonly ModelDeviationRegion[],
  expected: readonly ModelDeviationRegion[],
  label: string,
): void {
  assert.equal(actual.length, expected.length, `${label}: region count`)
  for (let i = 0; i < expected.length; i += 1) {
    const a = actual[i]
    const e = expected[i]
    assert.equal(a.class, e.class, `${label}[${i}].class`)
    assert.equal(a.cellCount, e.cellCount, `${label}[${i}].cellCount`)
    assert(Object.is(a.area, e.area), `${label}[${i}].area`)
    assert.equal(a.operationId, e.operationId, `${label}[${i}].operationId`)
    assert(Object.is(a.maxDeviation, e.maxDeviation), `${label}[${i}].maxDeviation`)
    assert(Object.is(a.maxDeviationAt.x, e.maxDeviationAt.x), `${label}[${i}].maxDeviationAt.x`)
    assert(Object.is(a.maxDeviationAt.y, e.maxDeviationAt.y), `${label}[${i}].maxDeviationAt.y`)
    assert(Object.is(a.maxDeviationAt.simulatedZ, e.maxDeviationAt.simulatedZ), `${label}[${i}].maxDeviationAt.simulatedZ`)
    assert(Object.is(a.maxDeviationAt.targetZ, e.maxDeviationAt.targetZ), `${label}[${i}].maxDeviationAt.targetZ`)
    assert.deepEqual(a.bounds, e.bounds, `${label}[${i}].bounds`)
    assert(Math.abs(a.centroid.x - e.centroid.x) <= 1e-12, `${label}[${i}].centroid.x`)
    assert(Math.abs(a.centroid.y - e.centroid.y) <= 1e-12, `${label}[${i}].centroid.y`)
    assert(Object.is(a.zRange.min, e.zRange.min), `${label}[${i}].zRange.min`)
    assert(Object.is(a.zRange.max, e.zRange.max), `${label}[${i}].zRange.max`)
  }
}

function makeFeature(
  id: string,
  operation: 'add' | 'subtract',
  profile: SketchProfile,
  zTop: number,
  zBottom: number,
): SketchFeature {
  return {
    id,
    name: id,
    kind: 'rect',
    folderId: null,
    sketch: { profile, origin: { x: 0, y: 0 }, orientationAngle: 0, dimensions: [], constraints: [] },
    operation,
    z_top: zTop,
    z_bottom: zBottom,
    authoringFace: 'top',
    visible: true,
    locked: false,
  }
}

function buildTestBlockProject(): Project {
  const base = newProject('TiledVerify', 'mm')
  base.stock = { ...base.stock, profile: rectProfile(0, 0, 60, 40), thickness: 10 }
  const project = projectWithFeatures(base, [
    makeFeature('base', 'add', rectProfile(0, 0, 60, 40), 10, 0),
    makeFeature('pocket-rect', 'subtract', rectProfile(10, 8, 22, 18), 10, 6),
    makeFeature('pocket-round', 'subtract', circleProfile(44, 22, 7.5), 10, 4),
  ])
  const opRough: Operation = {
    ...defaultOperationForTarget(project, 'pocket', 'rough', { source: 'features', featureIds: ['pocket-rect'] }, 0),
    id: 'op-rough',
    name: 'Rough',
    stockToLeaveRadial: 0.4,
    stockToLeaveAxial: 0.4,
  }
  const opFinish: Operation = {
    ...defaultOperationForTarget(project, 'pocket', 'finish', { source: 'features', featureIds: ['pocket-rect'] }, 1),
    id: 'op-finish',
    name: 'Finish',
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
  }
  return { ...project, operations: [opRough, opFinish] }
}

async function testModelTargetHeightfieldParity(): Promise<void> {
  console.log('Testing strip-windowed buildModelTargetHeightfield parity across K = 1, 2, 3, 7, 8...')
  const project = buildTestBlockProject()
  const grid = createSimulationGrid(project, { targetLongAxisCells: 96 })
  const reference = await buildModelTargetHeights(grid, project)
  assert(reference !== null, 'reference model target rasterized')

  for (const K of STRIP_COUNTS) {
    const tiled = await buildModelTargetHeightfield(grid, project, undefined, { stripCount: K, workerSource: null })
    assert(tiled !== null, `tiled model target K=${K} non-null`)
    bytesEqual(tiled, reference, `modelTarget-K${K}`)
  }
}

async function testMultiSeamUnionFindAndDeviationParity(): Promise<void> {
  console.log('Testing multi-seam Union-Find gouge/leftover merging across 4 strip seams (K = 1, 2, 3, 7, 8)...')
  const cols = 64
  const rows = 56
  const grid: SimulationGrid = {
    originX: 0,
    originY: 0,
    cellSize: 1,
    cols,
    rows,
    stockBottomZ: 0,
    stockTopZ: 10,
    topZ: new Float32Array(cols * rows).fill(8),
  }
  const target = new Float32Array(cols * rows).fill(8)
  const allowances: ModelCellAllowances = {
    radial: new Float32Array(cols * rows),
    axial: new Float32Array(cols * rows),
  }
  const cellOperation = new Int32Array(cols * rows).fill(0)
  const operationIds = ['op-rough', 'op-finish']

  for (let row = 0; row < rows; row += 1) {
    for (let col = 50; col < cols; col += 1) {
      target[row * cols + col] = 10
      grid.topZ[row * cols + col] = 10
    }
  }

  for (let row = 4; row <= 44; row += 1) {
    const cCenter = 12 + Math.floor(row / 5)
    for (let dc = -1; dc <= 1; dc += 1) {
      const idx = row * cols + cCenter + dc
      grid.topZ[idx] = row === 28 && dc === 0 ? 4.25 : 6.0
      cellOperation[idx] = row > 20 ? 1 : 0
    }
  }

  for (let row = 6; row <= 46; row += 1) {
    const cCenter = 32 - Math.floor((row % 6) / 3)
    for (let dc = 0; dc <= 1; dc += 1) {
      const idx = row * cols + cCenter + dc
      grid.topZ[idx] = row === 36 && dc === 1 ? 9.75 : 9.1
      cellOperation[idx] = 0
    }
  }

  for (let row = 14; row <= 26; row += 1) {
    const idx = row * cols + 42
    allowances.axial[idx] = 0.6
    grid.topZ[idx] = 8.45
    cellOperation[idx] = 0
  }

  const tolerance = { lateral: 1.5, vertical: 0.05 }
  const refClass = classifyModelDeviation(grid, target, allowances, tolerance)
  const refRegionsNoGroup = modelDeviationRegions(grid, target, refClass, cellOperation, operationIds)
  const refRegionsGrouped = modelDeviationRegions(
    grid, target, refClass, cellOperation, operationIds, (id) => (id ? 2 : 0),
  )

  const gougeRegions = refRegionsNoGroup.filter((r) => r.class === 'gouge')
  assert.equal(gougeRegions.length, 1, 'continuous 4-seam gouge forms 1 connected region')
  assert.equal(gougeRegions[0].bounds.minY, 4)
  assert.equal(gougeRegions[0].bounds.maxY, 45)

  for (const K of STRIP_COUNTS) {
    const tiledNoGroup = await computeModelDeviationTiled(
      grid, target, allowances, tolerance, cellOperation, operationIds,
      undefined, undefined, { stripCount: K, workerSource: null },
    )
    bytesEqual(tiledNoGroup.classification.cellClasses, refClass.cellClasses, `dev-noGroup-classes-K${K}`)
    bytesEqual(tiledNoGroup.classification.deviation, refClass.deviation, `dev-noGroup-floats-K${K}`)
    assertRegionsMatch(tiledNoGroup.regions, refRegionsNoGroup, `dev-noGroup-regions-K${K}`)

    const tiledGrouped = await computeModelDeviationTiled(
      grid, target, allowances, tolerance, cellOperation, operationIds,
      undefined, (id) => (id ? 2 : 0), { stripCount: K, workerSource: null },
    )
    assertRegionsMatch(tiledGrouped.regions, refRegionsGrouped, `dev-grouped-regions-K${K}`)
  }

  // Deferred/empty topZ guard check
  const deferredGrid: SimulationGrid = { ...grid, topZ: new Float32Array(0) }
  assert.throws(
    () => classifyModelDeviation(deferredGrid, target, allowances, tolerance),
    /unmaterialized/,
    'classifyModelDeviation rejects unmaterialized deferred grid topZ',
  )
}

async function testEndToEndVerifyWithNodeWorkerPool(): Promise<void> {
  console.log('Testing end-to-end verifyAgainstModel parity across K = 1, 2, 3, 7, 8 & Node worker_threads...')
  const project = buildTestBlockProject()

  const roughMoves: ToolpathMove[] = []
  for (let y = 12; y <= 22; y += 2) {
    roughMoves.push({ kind: 'cut', from: { x: 14, y, z: 6.4 }, to: { x: 28, y, z: 6.4 } })
  }
  const finishMoves: ToolpathMove[] = []
  for (let y = 11.5; y <= 22.5; y += 2) {
    finishMoves.push({ kind: 'cut', from: { x: 13.5, y, z: 6.0 }, to: { x: 28.5, y, z: 6.0 } })
  }
  finishMoves.push({ kind: 'cut', from: { x: 21, y: 10, z: 4.5 }, to: { x: 21, y: 24, z: 4.5 } })

  const items: SimulationReplayItem[] = [
    {
      operationId: 'op-rough',
      operationName: 'Rough',
      toolRef: 'tool-1',
      toolType: 'flat_endmill',
      toolRadius: 2,
      vBitAngle: null,
      toolpath: { operationId: 'op-rough', moves: roughMoves, bounds: null, warnings: [] },
    },
    {
      operationId: 'op-finish',
      operationName: 'Finish',
      toolRef: 'tool-2',
      toolType: 'flat_endmill',
      toolRadius: 3,
      vBitAngle: null,
      toolpath: { operationId: 'op-finish', moves: finishMoves, bounds: null, warnings: [] },
    },
  ]

  const reference = await verifyAgainstModel({ project, items, detailCells: 80 })
  assert.equal(reference.status, 'verified')

  for (const K of STRIP_COUNTS) {
    const tiled = await verifyAgainstModel({
      project,
      items,
      detailCells: 80,
      tiled: { stripCount: K, workerSource: null },
    })
    assert.equal(tiled.status, 'verified', `tiled verify K=${K} verified`)
    bytesEqual(tiled.grid?.topZ, reference.grid?.topZ, `verify-topZ-K${K}`)
    bytesEqual(tiled.target, reference.target, `verify-target-K${K}`)
    bytesEqual(tiled.cellClasses, reference.cellClasses, `verify-classes-K${K}`)
    bytesEqual(tiled.deviation, reference.deviation, `verify-deviation-K${K}`)
    bytesEqual(tiled.cellOperation, reference.cellOperation, `verify-cellOperation-K${K}`)
    assert.deepEqual(tiled.summary, reference.summary, `verify-summary-K${K}`)
    assertRegionsMatch(tiled.regions, reference.regions, `verify-regions-K${K}`)
  }

  const kernelModuleUrl = new URL('./tiledReplay.ts', import.meta.url).href
  const baseWorkerSource = createNodeComputeWorkerSource({ kernelModules: [kernelModuleUrl] })
  let spawnCount = 0
  const nodeWorkerSource: ComputeWorkerSource<unknown, unknown, unknown> = {
    availableParallelism: baseWorkerSource.availableParallelism,
    create(index: number) {
      spawnCount += 1
      return baseWorkerSource.create(index)
    },
  }
  const workerVerify = await verifyAgainstModel({
    project,
    items,
    detailCells: 80,
    tiled: { stripCount: 7, workerSource: nodeWorkerSource },
  })
  assert.equal(workerVerify.status, 'verified')
  assert(spawnCount > 0, `Verify ran through real worker_threads ComputePool (spawnCount=${spawnCount})`)
  bytesEqual(workerVerify.grid?.topZ, reference.grid?.topZ, 'verify-worker-topZ')
  bytesEqual(workerVerify.target, reference.target, 'verify-worker-target')
  bytesEqual(workerVerify.cellClasses, reference.cellClasses, 'verify-worker-classes')
  bytesEqual(workerVerify.deviation, reference.deviation, 'verify-worker-deviation')
  assert.deepEqual(workerVerify.summary, reference.summary, 'verify-worker-summary')
  assertRegionsMatch(workerVerify.regions, reference.regions, 'verify-worker-regions')
  assert(
    spawnCount <= 8,
    `all 4 Verify stages share <= 8 warm workers (spawnCount=${spawnCount})`,
  )
  await disposeSimulationPools(nodeWorkerSource)
}

async function testWarmPoolReuseAcrossReplayAndVerify(): Promise<void> {
  console.log('Testing warm multiplexed pool reuse across Replay + multi-stage Verify + runVerification...')
  const baseProject = buildTestBlockProject()
  const project: Project = {
    ...baseProject,
    tools: [
      {
        id: 'tool-1',
        name: '4mm Flat',
        type: 'flat_endmill',
        diameter: 4,
        units: 'mm',
        vBitAngle: null,
        flutes: 2,
        material: 'carbide',
        defaultRpm: 18000,
        defaultFeed: 1500,
        defaultPlungeFeed: 400,
        defaultStepdown: 2,
        defaultStepover: 0.5,
        maxCutDepth: 20,
      },
      {
        id: 'tool-2',
        name: '6mm Flat',
        type: 'flat_endmill',
        diameter: 6,
        units: 'mm',
        vBitAngle: null,
        flutes: 2,
        material: 'carbide',
        defaultRpm: 18000,
        defaultFeed: 1500,
        defaultPlungeFeed: 400,
        defaultStepdown: 2,
        defaultStepover: 0.5,
        maxCutDepth: 20,
      },
    ],
    operations: baseProject.operations.map((op, i) => ({
      ...op,
      toolRef: i === 0 ? 'tool-1' : 'tool-2',
    })),
  }
  const items: SimulationReplayItem[] = [
    {
      operationId: 'op-rough',
      operationName: 'Rough',
      toolRef: 'tool-1',
      toolType: 'flat_endmill',
      toolRadius: 2,
      vBitAngle: null,
      toolpath: {
        operationId: 'op-rough',
        moves: [
          { kind: 'cut', from: { x: 14, y: 12, z: 6.4 }, to: { x: 28, y: 12, z: 6.4 } },
          { kind: 'cut', from: { x: 14, y: 18, z: 6.4 }, to: { x: 28, y: 18, z: 6.4 } },
        ],
        bounds: null,
        warnings: [],
      },
    },
    {
      operationId: 'op-finish',
      operationName: 'Finish',
      toolRef: 'tool-2',
      toolType: 'flat_endmill',
      toolRadius: 3,
      vBitAngle: null,
      toolpath: {
        operationId: 'op-finish',
        moves: [
          { kind: 'cut', from: { x: 13.5, y: 15, z: 6.0 }, to: { x: 28.5, y: 15, z: 6.0 } },
        ],
        bounds: null,
        warnings: [],
      },
    },
  ]

  const kernelModuleUrl = new URL('./tiledReplay.ts', import.meta.url).href
  const baseWorkerSource = createNodeComputeWorkerSource({
    availableParallelism: 10,
    kernelModules: [kernelModuleUrl],
  })
  let spawnCount = 0
  const nodeWorkerSource: ComputeWorkerSource<unknown, unknown, unknown> = {
    availableParallelism: 10,
    create(index: number) {
      spawnCount += 1
      return baseWorkerSource.create(index)
    },
  }

  setDefaultSimulationWorkerSource(nodeWorkerSource)
  try {
    const replayGrid = createSimulationGrid(project, { targetLongAxisCells: 80 })
    const replayOutcome = await tiledReplayItemsIntoGridAsync(replayGrid, items, {
      workerSource: nodeWorkerSource,
    })
    assert(replayOutcome !== null)
    const workersAfterReplay = spawnCount
    assert(workersAfterReplay > 0 && workersAfterReplay <= 8, `Replay spawned ${workersAfterReplay} <= 8 workers`)

    const verify1 = await verifyAgainstModel({
      project,
      items,
      detailCells: 80,
      tiled: { workerSource: nodeWorkerSource },
    })
    assert.equal(verify1.status, 'verified')
    assert.equal(
      spawnCount,
      workersAfterReplay,
      `Verify stages reused Replay workers without respawning (${spawnCount} vs ${workersAfterReplay})`,
    )

    releaseSimulationPoolContexts(nodeWorkerSource)
    const verify2 = await verifyAgainstModel({
      project,
      items,
      detailCells: 80,
      tiled: { workerSource: nodeWorkerSource },
    })
    assert.equal(verify2.status, 'verified')
    assert.equal(spawnCount, workersAfterReplay, 'releaseSimulationPoolContexts keeps Verify workers warm')

    const toolpaths = new Map(items.map((item) => [item.operationId, item.toolpath]))
    const setup = project.setups[0]
    const runRes = await runVerification({
      request: {
        project,
        setupId: setup.id,
        comparison: 'modelInternal',
        uptoOperationId: 'op-finish',
        detailCells: 80,
        tolerance: null,
      },
      setup,
      operations: project.operations,
      toolpaths,
      definition: null,
    }, {
      yieldNow: async () => {},
    })
    assert(runRes !== null && runRes.status === 'verified')
    assert.equal(spawnCount, workersAfterReplay, 'runVerification uses warm pool without respawning')
    assert.equal(hasInFlightSimulationPoolBatch(), false)

    await disposeSimulationPools(nodeWorkerSource)
    const verify3 = await verifyAgainstModel({
      project,
      items,
      detailCells: 80,
      tiled: { workerSource: nodeWorkerSource },
    })
    assert.equal(verify3.status, 'verified')
    assert.equal(spawnCount, workersAfterReplay * 2, 'post-dispose Verify spawns fresh workers cleanly')
  } finally {
    setDefaultSimulationWorkerSource(null)
    await disposeSimulationPools()
  }
}

async function testTiedMaxDeviationParity(): Promise<void> {
  console.log('Testing tied maxDeviation worst-location & operationId parity across K = 1, 2, 3, 5, 7, 8...')
  const cols = 16
  const rows = 16
  const grid: SimulationGrid = {
    originX: 0,
    originY: 0,
    cellSize: 1,
    cols,
    rows,
    stockBottomZ: 0,
    stockTopZ: 10,
    topZ: new Float32Array(cols * rows).fill(8),
  }
  const target = new Float32Array(cols * rows).fill(8)
  const allowances: ModelCellAllowances = {
    radial: new Float32Array(cols * rows),
    axial: new Float32Array(cols * rows),
  }
  const cellOperation = new Int32Array(cols * rows).fill(-1)
  const operationIds = ['op-A', 'op-B']

  grid.topZ[2 * cols + 2] = 7.0
  cellOperation[2 * cols + 2] = 0
  grid.topZ[2 * cols + 3] = 6.0
  cellOperation[2 * cols + 3] = 0
  grid.topZ[3 * cols + 2] = 6.0
  cellOperation[3 * cols + 2] = 1
  grid.topZ[3 * cols + 3] = 7.0
  cellOperation[3 * cols + 3] = 1

  const tolerance = { lateral: 1.5, vertical: 0.05 }
  const refClass = classifyModelDeviation(grid, target, allowances, tolerance)
  const refRegions = modelDeviationRegions(grid, target, refClass, cellOperation, operationIds)

  for (const K of [1, 2, 3, 5, 7, 8] as const) {
    const tiled = await computeModelDeviationTiled(
      grid, target, allowances, tolerance, cellOperation, operationIds,
      undefined, undefined, { stripCount: K, workerSource: null },
    )
    assertRegionsMatch(tiled.regions, refRegions, `tied-maxDeviation-K${K}`)
  }
}

function testVerifyKernelValidateResult(): void {
  console.log('Testing Verify & multiplex kernel validateResult rejection of truncated payloads...')
  type SetupValidator<S, J, R> = {
    validateResult?(result: ComputeJobResult<R>, expectedJob: ComputeJob<J>, setup?: S): boolean
  }
  const job: ComputeJob<{ stripIndex: number; rowStart: number; rowEnd: number }> = {
    jobIndex: 0,
    payload: { stripIndex: 0, rowStart: 0, rowEnd: 1 },
  }
  const muxV = SIMULATION_TILED_MULTIPLEX_KERNEL as unknown as SetupValidator<
    { subKernelId: string; subSetup: unknown },
    typeof job.payload,
    Record<string, unknown>
  >

  const targetSetup = {
    originX: 0, originY: 0, cellSize: 1, cols: 4, rows: 4, stockBottomZ: 0, meshes: [],
  }
  const targetV = MODEL_TARGET_STRIP_KERNEL as unknown as SetupValidator<typeof targetSetup, typeof job.payload, Record<string, unknown>>
  const okTarget = { jobIndex: 0, payload: { stripIndex: 0, rowStart: 0, rowEnd: 1, heights: new Float32Array(8) } }
  const badTargetOdd = { jobIndex: 0, payload: { stripIndex: 0, rowStart: 0, rowEnd: 1, heights: new Float32Array(7) } }
  const badTargetCols = { jobIndex: 0, payload: { stripIndex: 0, rowStart: 0, rowEnd: 1, heights: new Float32Array(6) } }
  assert.equal(targetV.validateResult!(okTarget, job, targetSetup), true)
  assert.equal(targetV.validateResult!(badTargetOdd, job), false)
  assert.equal(targetV.validateResult!(badTargetCols, job, targetSetup), false)
  assert.equal(muxV.validateResult!(okTarget, job, { subKernelId: MODEL_TARGET_STRIP_KERNEL_ID, subSetup: targetSetup }), true)
  assert.equal(muxV.validateResult!(badTargetCols, job, { subKernelId: MODEL_TARGET_STRIP_KERNEL_ID, subSetup: targetSetup }), false)

  const classifySetup = {
    cols: 4, rows: 4, cellSize: 1, lat: 1, vert: 0.1,
    topZ: new Float32Array(16), target: new Float32Array(16),
    radialAllowance: new Float32Array(16), axialAllowance: new Float32Array(16),
  }
  const classifyV = MODEL_DEVIATION_CLASSIFY_KERNEL as unknown as SetupValidator<typeof classifySetup, typeof job.payload, Record<string, unknown>>
  const okClassify = {
    jobIndex: 0,
    payload: { stripIndex: 0, rowStart: 0, rowEnd: 1, cellClasses: new Uint8Array(8), deviation: new Float32Array(8) },
  }
  const badClassifyTrunc = {
    jobIndex: 0,
    payload: { stripIndex: 0, rowStart: 0, rowEnd: 1, cellClasses: new Uint8Array(6), deviation: new Float32Array(6) },
  }
  const badClassifyMismatch = {
    jobIndex: 0,
    payload: { stripIndex: 0, rowStart: 0, rowEnd: 1, cellClasses: new Uint8Array(8), deviation: new Float32Array(7) },
  }
  assert.equal(classifyV.validateResult!(okClassify, job, classifySetup), true)
  assert.equal(classifyV.validateResult!(badClassifyTrunc, job, classifySetup), false)
  assert.equal(classifyV.validateResult!(badClassifyMismatch, job), false)
  assert.equal(muxV.validateResult!(badClassifyTrunc, job, { subKernelId: MODEL_DEVIATION_CLASSIFY_KERNEL_ID, subSetup: classifySetup }), false)

  const regionsSetup = {
    cols: 4, rows: 4, cellSize: 1,
    topZ: new Float32Array(16), target: new Float32Array(16),
    cellClasses: new Uint8Array(16), deviation: new Float32Array(16), cellOperation: new Int32Array(16),
  }
  const regionsV = MODEL_DEVIATION_REGIONS_KERNEL as unknown as SetupValidator<typeof regionsSetup, typeof job.payload, Record<string, unknown>>
  const okRegions = {
    jobIndex: 0,
    payload: {
      stripIndex: 0, rowStart: 0, rowEnd: 1, stripLabels: new Int32Array(8),
      components: [{
        code: 1, cellCount: 2, minCol: 0, maxCol: 1, minRow: 0, maxRow: 0, sumCol: 1, sumRow: 0,
        maxDeviation: 1, maxCell: 0, minZ: 7, maxZ: 8, votes: [], borderVotes: [],
      }],
    },
  }
  const badRegionsTrunc = {
    jobIndex: 0,
    payload: { stripIndex: 0, rowStart: 0, rowEnd: 1, stripLabels: new Int32Array(4), components: [] },
  }
  const badRegionsComp = {
    jobIndex: 0,
    payload: { stripIndex: 0, rowStart: 0, rowEnd: 1, stripLabels: new Int32Array(8), components: [{ code: 1, cellCount: 0 }] },
  }
  assert.equal(regionsV.validateResult!(okRegions, job, regionsSetup), true)
  assert.equal(regionsV.validateResult!(badRegionsTrunc, job, regionsSetup), false)
  assert.equal(regionsV.validateResult!(badRegionsComp, job, regionsSetup), false)
  assert.equal(muxV.validateResult!(okRegions, job), true)
  assert.equal(muxV.validateResult!(badRegionsTrunc, job, { subKernelId: MODEL_DEVIATION_REGIONS_KERNEL_ID, subSetup: regionsSetup }), false)
  assert.equal(muxV.validateResult!(okRegions, job, { subKernelId: MODEL_TARGET_STRIP_KERNEL_ID, subSetup: targetSetup }), false)
}

async function main(): Promise<void> {
  testVerifyKernelValidateResult()
  await testModelTargetHeightfieldParity()
  await testMultiSeamUnionFindAndDeviationParity()
  await testTiedMaxDeviationParity()
  await testEndToEndVerifyWithNodeWorkerPool()
  await testWarmPoolReuseAcrossReplayAndVerify()
  console.log('All tiled Verify tests PASSED.')
}

main().catch((error) => {
  console.error(error)
  process.exitCode = 1
})
