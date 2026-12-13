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
 * Bit-exact strip-tiled simulation replay tests (Plan B3).
 *
 * Verifies:
 * - Dominant-axis strip partitioning (`sum|dx|` vs `sum|dy|`) and bbox binning
 * - Byte-for-bit parity of `topZ`, `winners`, `edgeCrossings`, and stats vs
 *   single-thread `replayItemsIntoGrid` across K = 1, 2, 3, 7, 8 strips on:
 *   - Flat blocks (X-dominant, Y-dominant, diagonal, 1-cell tabs, seam pockets,
 *     sloped 3D cuts, flat/ball/V-bit/tapered-ball/bowl-tray/roundover/plasma)
 *   - #1049 flat round bar
 *   - Wrapped rotary `around` (including A0/A360 seam-crossing cuts)
 *   - #1016 wrapped square blank
 * - Real Node `worker_threads` `ComputePool` execution via `registerNodeKernelModule`
 * - Serial fallback when workers are unavailable or fail to spawn
 *
 * Run with: npx tsx src/engine/simulation/tiledReplay.test.ts
 */

import assert from 'node:assert/strict'
import { buildSimulationSetupInput } from '../../app/simulationSetup'
import { simulationBuildOptions } from '../../app/simulationCompute'
import { bowlTrayGeometry } from '../../bowlTrayGeometry'
import { taperedBallGeometry } from '../../taperedBallGeometry'
import {
  newProject,
  rectProfile,
  roundStock,
  type MachiningSetup,
  type Project,
} from '../../types/project'
import type { AroundFrame } from '../aroundFrame'
import { createNodeComputeWorkerSource } from '../computePool/nodeTransport'
import type { ComputeWorkerSource } from '../computePool/pool'
import type { ToolpathMove } from '../toolpaths/types'
import { createSimulationGrid } from './grid'
import { replayItemsIntoGrid } from './replay'
import {
  MODEL_DEVIATION_CLASSIFY_KERNEL,
  MODEL_DEVIATION_CLASSIFY_KERNEL_ID,
  MODEL_DEVIATION_REGIONS_KERNEL,
  MODEL_DEVIATION_REGIONS_KERNEL_ID,
  MODEL_TARGET_STRIP_KERNEL,
  MODEL_TARGET_STRIP_KERNEL_ID,
  REPLAY_STRIP_KERNEL,
  SIMULATION_TILED_MULTIPLEX_KERNEL,
  TILED_REPLAY_KERNEL_ID,
  binMovesToStrips,
  chooseStripSplitAxis,
  computeSimulationStats,
  createSimulationWorkerSource,
  disposeSimulationPools,
  hasInFlightSimulationPoolBatch,
  planStripPartitions,
  readHaloCellHeight,
  releaseSimulationPoolContexts,
  setDefaultSimulationWorkerSource,
  tiledReplayItemsIntoGridAsync,
  tiledReplayItemsIntoGridSync,
  tiledSimulateReplayItemsAsync,
  wrapGridIndex,
  type SimulationWorkerLike,
} from './tiledReplay'
import type { SimulationBuildOptions, SimulationGrid, SimulationReplayItem } from './types'

const STRIP_COUNTS = [1, 2, 3, 7, 8] as const

function bytesEqual(a: ArrayBufferView | undefined, b: ArrayBufferView | undefined, label: string): void {
  if (!a && !b) return
  assert(a && b, `${label}: presence mismatch (actual=${Boolean(a)}, expected=${Boolean(b)})`)
  const bufA = Buffer.from(a.buffer, a.byteOffset, a.byteLength)
  const bufB = Buffer.from(b.buffer, b.byteOffset, b.byteLength)
  const cmp = Buffer.compare(bufA, bufB)
  if (cmp !== 0) {
    let firstDiffByte = -1
    const len = Math.min(bufA.length, bufB.length)
    for (let i = 0; i < len; i += 1) {
      if (bufA[i] !== bufB[i]) {
        firstDiffByte = i
        break
      }
    }
    assert.fail(
      `${label}: byte mismatch at byte ${firstDiffByte} (lengths ${bufA.length} vs ${bufB.length})`,
    )
  }
}

function assertGridBitExact(actual: SimulationGrid, expected: SimulationGrid, label: string): void {
  assert.equal(actual.cols, expected.cols, `${label}: cols`)
  assert.equal(actual.rows, expected.rows, `${label}: rows`)
  assert.equal(actual.cellSize, expected.cellSize, `${label}: cellSize`)
  bytesEqual(actual.topZ, expected.topZ, `${label}: topZ`)
  bytesEqual(actual.winners, expected.winners, `${label}: winners`)
  bytesEqual(actual.edgeCrossings, expected.edgeCrossings, `${label}: edgeCrossings`)

  if (actual.moveTable && expected.moveTable) {
    assert.equal(actual.moveTable.count, expected.moveTable.count, `${label}: moveTable.count`)
  }
  const actualStats = computeSimulationStats(actual, 0)
  const expectedStats = computeSimulationStats(expected, 0)
  assert.equal(actualStats.removedCellCount, expectedStats.removedCellCount, `${label}: removedCellCount`)
  assert(Object.is(actualStats.minTopZ, expectedStats.minTopZ), `${label}: minTopZ`)
  assert(Object.is(actualStats.maxRemovedDepth, expectedStats.maxRemovedDepth), `${label}: maxRemovedDepth`)
}

function makeItem(
  id: string,
  moves: ToolpathMove[],
  overrides: Partial<SimulationReplayItem> = {},
): SimulationReplayItem {
  return {
    operationId: id,
    operationName: id,
    toolRef: `tool-${id}`,
    toolType: 'flat_endmill',
    toolRadius: 3,
    vBitAngle: null,
    toolpath: {
      operationId: id,
      moves,
      bounds: null,
      warnings: [],
    },
    ...overrides,
  }
}

function makeFlatBlockFixture(mode: 'x-dominant' | 'y-dominant' | 'diagonal'): {
  project: Project
  options: SimulationBuildOptions
  items: SimulationReplayItem[]
} {
  const project = newProject('tiled-flat-block', 'mm')
  project.stock = {
    ...project.stock,
    profile: rectProfile(0, 0, 80, 60),
    thickness: 18,
  }
  const options: SimulationBuildOptions = {
    targetLongAxisCells: 96,
  }
  const bowlTray = bowlTrayGeometry({ type: 'bowl_tray', diameter: 12, cornerRadius: 2.5, cuttingLength: 8 })!
  const taperedBall = taperedBallGeometry({ type: 'tapered_ball_endmill', diameter: 8, tipRadius: 1.5, taperAngle: 15, cuttingLength: 16 })!

  const pocketMoves: ToolpathMove[] = []
  if (mode === 'x-dominant') {
    for (let y = 10; y <= 50; y += 5) {
      // Horizontal sweeps crossing X with a 1-cell tab bridge near y = 30
      const z = Math.abs(y - 30) < 1.5 ? 14 : 8
      pocketMoves.push({ kind: 'cut', from: { x: 8, y, z }, to: { x: 72, y, z } })
    }
    // Pocket wall right along mid-row seam (y = 30)
    pocketMoves.push({ kind: 'cut', from: { x: 14, y: 29.9, z: 4 }, to: { x: 66, y: 29.9, z: 4 } })
  } else if (mode === 'y-dominant') {
    for (let x = 10; x <= 70; x += 5) {
      const z = Math.abs(x - 40) < 1.5 ? 14 : 8
      pocketMoves.push({ kind: 'cut', from: { x, y: 8, z }, to: { x, y: 52, z } })
    }
    // Pocket wall right along mid-col seam (x = 40)
    pocketMoves.push({ kind: 'cut', from: { x: 39.9, y: 12, z: 4 }, to: { x: 39.9, y: 48, z: 4 } })
  } else {
    for (let i = 0; i < 8; i += 1) {
      const offset = i * 5
      pocketMoves.push({ kind: 'cut', from: { x: 10 + offset, y: 10, z: 9 }, to: { x: 35 + offset, y: 50, z: 9 } })
      pocketMoves.push({ kind: 'cut', from: { x: 70 - offset, y: 12, z: 7 }, to: { x: 40 - offset, y: 48, z: 7 } })
    }
  }

  const slopedMoves: ToolpathMove[] = [
    { kind: 'plunge', from: { x: 18, y: 18, z: 18 }, to: { x: 18, y: 18, z: 12 } },
    { kind: 'cut', from: { x: 18, y: 18, z: 12 }, to: { x: 62, y: 44, z: 3.5 } },
    { kind: 'lead_out', from: { x: 62, y: 44, z: 3.5 }, to: { x: 66, y: 46, z: 10 } },
  ]

  const items: SimulationReplayItem[] = [
    makeItem('rough-flat', pocketMoves, { toolType: 'flat_endmill', toolRadius: 3.2 }),
    makeItem('slope-ball', slopedMoves, { toolType: 'ball_endmill', toolRadius: 2.5 }),
    makeItem('vcarve', [
      { kind: 'cut', from: { x: 12, y: 20, z: 11 }, to: { x: 68, y: 20, z: 6 } },
      { kind: 'cut', from: { x: 68, y: 20, z: 6 }, to: { x: 68, y: 42, z: 11 } },
    ], { toolType: 'v_bit', toolRadius: 4, vBitAngle: 60 }),
    makeItem('tapered', [
      { kind: 'cut', from: { x: 20, y: 14, z: 5 }, to: { x: 60, y: 46, z: 5 } },
    ], { toolType: 'tapered_ball_endmill', toolRadius: 4, taperedBall }),
    makeItem('bowl', [
      { kind: 'cut', from: { x: 24, y: 30, z: 7 }, to: { x: 56, y: 30, z: 7 } },
    ], { toolType: 'bowl_tray', toolRadius: 6, bowlTray }),
    makeItem('roundover', [
      { kind: 'cut', from: { x: 10, y: 50, z: 12 }, to: { x: 70, y: 50, z: 12 } },
    ], { toolType: 'point_roundover', toolRadius: 2.5 }),
    // Through-cut slot down to stockBottomZ = 0 with a 1-cell tab intact at x=40
    makeItem('through-tab', [
      { kind: 'cut', from: { x: 16, y: 38, z: 0 }, to: { x: 37.5, y: 38, z: 0 } },
      { kind: 'cut', from: { x: 42.5, y: 38, z: 0 }, to: { x: 64, y: 38, z: 0 } },
    ], { toolType: 'flat_endmill', toolRadius: 1.5 }),
  ]
  return { project, options, items }
}

function testDominantAxisAndPeriodicWrapHelpers(): void {
  console.log('Testing dominant-axis split selection, wrapGridIndex, and strip binning...')
  const xDominant = [makeItem('x', [{ kind: 'cut', from: { x: 0, y: 10, z: 5 }, to: { x: 60, y: 12, z: 5 } }])]
  const yDominant = [makeItem('y', [{ kind: 'cut', from: { x: 10, y: 0, z: 5 }, to: { x: 12, y: 60, z: 5 } }])]
  assert.equal(chooseStripSplitAxis(xDominant), 'rows', 'X-dominant travel splits rows (horizontal strips)')
  assert.equal(chooseStripSplitAxis(yDominant), 'cols', 'Y-dominant travel splits cols (vertical strips)')

  assert.equal(wrapGridIndex(-1, 100, true), 99, 'periodic wrap -1 -> 99')
  assert.equal(wrapGridIndex(100, 100, true), 0, 'periodic wrap 100 -> 0')
  assert.equal(wrapGridIndex(-5, 100, true), 95, 'periodic wrap -5 -> 95')
  assert.equal(wrapGridIndex(-1, 100, false), 0, 'non-periodic clamp -1 -> 0')
  assert.equal(wrapGridIndex(100, 100, false), 99, 'non-periodic clamp 100 -> 99')

  const buf = new Float32Array([10, 20, 30, 40, 50, 60])
  assert.equal(readHaloCellHeight(buf, 3, 2, -1, 0, { axis: 'x', period: 30 }), 30)
  assert.equal(readHaloCellHeight(buf, 3, 2, 0, -1, { axis: 'y', period: 20 }), 40)

  // Verify seam-crossing move bins into both wrap ends on periodic axis
  const partitions = planStripPartitions(80, 100, 'rows', 4, 1)
  const gridDesc = { originX: 0, originY: 0, cellSize: 1, cols: 80, rows: 100, stockBottomZ: 0, wrap: { axis: 'y' as const, period: 100 } }
  const seamMove: ToolpathMove = { kind: 'cut', from: { x: 10, y: 0.5, z: 12 }, to: { x: 40, y: 0.5, z: 12 } }
  const packed = binMovesToStrips(gridDesc, {
    moveCount: 1,
    coords: new Float64Array([seamMove.from.x, seamMove.from.y, seamMove.from.z, seamMove.to.x, seamMove.to.y, seamMove.to.z]),
    toolSlots: new Uint16Array([0]),
    winnerIndices: new Int32Array([-1]),
    tools: [{ toolType: 'flat_endmill', toolRadius: 4, vBitAngle: null, moveTableSlot: -1 }],
  }, partitions, 1)
  assert(packed[0].length === 1, 'seam move bins into low strip 0')
  assert(packed[3].length === 1, 'periodic wrap bins seam move into opposite strip 3')
}

function testFlatBlockParityAcrossStrips(): void {
  console.log('Testing byte-for-bit tiled replay parity on flat blocks across K = 1, 2, 3, 7, 8...')
  for (const mode of ['x-dominant', 'y-dominant', 'diagonal'] as const) {
    const { project, options, items } = makeFlatBlockFixture(mode)
    const reference = createSimulationGrid(project, options)
    replayItemsIntoGrid(reference, items)

    for (const K of STRIP_COUNTS) {
      const tiled = createSimulationGrid(project, options)
      tiledReplayItemsIntoGridSync(tiled, items, { stripCount: K })
      assertGridBitExact(tiled, reference, `flat-${mode}-K${K}`)
    }
  }

  // Plasma through-cut + non-cutting rapid skip check
  const plasmaProject = newProject('plasma', 'mm')
  plasmaProject.stock = { ...plasmaProject.stock, profile: rectProfile(0, 0, 60, 60), thickness: 6 }
  const plasmaOpts: SimulationBuildOptions = { targetLongAxisCells: 80 }
  const plasmaItems = [
    makeItem('plasma-1', [
      { kind: 'rapid', from: { x: 0, y: 0, z: 20 }, to: { x: 10, y: 30, z: 20 } },
      { kind: 'cut', from: { x: 10, y: 30, z: 0 }, to: { x: 50, y: 30, z: 0 } },
      { kind: 'cut', from: { x: 30, y: 10, z: 0 }, to: { x: 30, y: 50, z: 0 } },
    ], { toolType: 'plasma', toolRadius: 1.2 }),
  ]
  const plasmaRef = createSimulationGrid(plasmaProject, plasmaOpts)
  replayItemsIntoGrid(plasmaRef, plasmaItems)
  for (const K of STRIP_COUNTS) {
    const tiled = createSimulationGrid(plasmaProject, plasmaOpts)
    tiledReplayItemsIntoGridSync(tiled, plasmaItems, { stripCount: K })
    assertGridBitExact(tiled, plasmaRef, `plasma-K${K}`)
  }
}

function testFlatRoundBarParityAcrossStrips(): void {
  console.log('Testing byte-for-bit tiled replay parity on #1049 flat round bars across K = 1, 2, 3, 7, 8...')
  for (const axis of ['x', 'y'] as const) {
    const project = newProject(`flat-round-${axis}`, 'mm')
    project.stock = roundStock(40, 120, axis, { x: 10, y: 10 })
    const setup: MachiningSetup = {
      id: 'setup-top',
      name: 'Top',
      orientation: { axis: 'x', angleDeg: 0 },
      indexing: 'manual',
      registration: [],
      notes: '',
      operationIds: [],
    }
    project.setups = [setup]
    project.activeSetupId = setup.id
    const simInput = buildSimulationSetupInput(project, setup, new Map())
    assert(simInput && simInput.flatRoundBar, 'flat round bar setup resolved')
    const options = simulationBuildOptions(simInput, 96)
    const items = [
      makeItem('bar-cut', [
        { kind: 'cut', from: { x: 18, y: 20, z: 32 }, to: { x: 96, y: 40, z: 26 } },
        { kind: 'cut', from: { x: 25, y: 30, z: 28 }, to: { x: 85, y: 30, z: 24 } },
      ], { toolType: 'ball_endmill', toolRadius: 3 }),
    ]
    const ref = createSimulationGrid(simInput.project, options)
    replayItemsIntoGrid(ref, items)
    for (const K of STRIP_COUNTS) {
      const tiled = createSimulationGrid(simInput.project, options)
      tiledReplayItemsIntoGridSync(tiled, items, { stripCount: K })
      assertGridBitExact(tiled, ref, `flatRoundBar-${axis}-K${K}`)
    }
  }
}

function testWrappedAroundAndSquareParityAcrossStrips(): void {
  console.log('Testing byte-for-bit tiled replay parity on rotary around & #1016 square blanks across K = 1, 2, 3, 7, 8...')
  const circumference = 40
  const radius = circumference / (2 * Math.PI)

  for (const axis of ['x', 'y'] as const) {
    const across = axis === 'x' ? 'y' : 'x'
    const point = (along: number, offset: number, z: number) => axis === 'x'
      ? { x: along, y: -5 + offset, z }
      : { x: -5 + offset, y: along, z }

    const aroundProject = newProject(`around-${axis}`, 'mm')
    aroundProject.stock = {
      ...aroundProject.stock,
      thickness: radius,
      profile: axis === 'x' ? rectProfile(0, -5, 60, circumference) : rectProfile(-5, 0, circumference, 60),
    }
    const aroundOpts: SimulationBuildOptions = {
      targetLongAxisCells: 120,
      wrap: { axis: across, period: circumference },
    }
    const aroundItems = [
      makeItem('around-seam', [
        // Seam-hugging cuts near offset 0.5 and 39.5 (wrap across A0/A360)
        { kind: 'cut', from: point(12, 0.5, 2.6), to: point(46, 0.5, 2.2) },
        { kind: 'cut', from: point(14, 39.5, 2.8), to: point(48, 39.5, 2.0) },
        // Diagonal ramp across middle + seam boundary
        { kind: 'cut', from: point(8, 18, 4.5), to: point(52, 36, 1.8) },
      ], { toolType: 'flat_endmill', toolRadius: 2.2 }),
    ]
    const refAround = createSimulationGrid(aroundProject, aroundOpts)
    replayItemsIntoGrid(refAround, aroundItems)
    for (const K of STRIP_COUNTS) {
      const tiled = createSimulationGrid(aroundProject, aroundOpts)
      tiledReplayItemsIntoGridSync(tiled, aroundItems, { stripCount: K })
      assertGridBitExact(tiled, refAround, `around-${axis}-K${K}`)
    }

    // #1016 Square blank fixture
    const side = 20
    const sqCirc = Math.PI * side
    const sqFrame: AroundFrame = {
      axis,
      centre: 0,
      radius: side / 2,
      zero: 0,
      sheetStart: -sqCirc / 2,
      circumference: sqCirc,
    }
    const sqProject = newProject(`square-${axis}`, 'mm')
    sqProject.stock = {
      ...sqProject.stock,
      thickness: side / 2,
      profile: axis === 'x'
        ? rectProfile(0, -sqCirc / 2, 70, sqCirc)
        : rectProfile(-sqCirc / 2, 0, sqCirc, 70),
    }
    const sqOpts: SimulationBuildOptions = {
      targetLongAxisCells: 96,
      wrap: { axis: across, period: sqCirc },
      squareBar: { side, frame: sqFrame },
    }
    const sqPoint = (along: number, offset: number, z: number) => axis === 'x'
      ? { x: along, y: -sqCirc / 2 + offset, z }
      : { x: -sqCirc / 2 + offset, y: along, z }
    const sqItems = [
      makeItem('square-rough', [
        { kind: 'cut', from: sqPoint(10, 1.0, 9.0), to: sqPoint(55, 1.0, 7.0) },
        { kind: 'cut', from: sqPoint(12, sqCirc - 1.0, 9.2), to: sqPoint(58, sqCirc - 1.0, 7.2) },
        { kind: 'cut', from: sqPoint(15, sqCirc * 0.4, 11.0), to: sqPoint(50, sqCirc * 0.6, 6.5) },
      ], { toolType: 'ball_endmill', toolRadius: 2.0 }),
    ]
    const refSq = createSimulationGrid(sqProject, sqOpts)
    replayItemsIntoGrid(refSq, sqItems)
    for (const K of STRIP_COUNTS) {
      const tiled = createSimulationGrid(sqProject, sqOpts)
      tiledReplayItemsIntoGridSync(tiled, sqItems, { stripCount: K })
      assertGridBitExact(tiled, refSq, `square-${axis}-K${K}`)
    }
  }
}

async function testWorkerPoolParityAndFallback(): Promise<void> {
  console.log('Testing real Node worker_threads ComputePool parity and serial fallback...')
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

  const flat = makeFlatBlockFixture('x-dominant')
  const flatRef = createSimulationGrid(flat.project, flat.options)
  replayItemsIntoGrid(flatRef, flat.items)

  for (const K of [2, 3, 7, 8] as const) {
    const before = spawnCount
    const workerGrid = createSimulationGrid(flat.project, flat.options)
    const outcome = await tiledReplayItemsIntoGridAsync(workerGrid, flat.items, {
      stripCount: K,
      poolOptions: { maxWorkers: Math.min(4, K) },
      workerSource: nodeWorkerSource,
    })
    assert(outcome !== null, `async outcome non-null for K=${K}`)
    const delta = spawnCount - before
    if (K === 8) {
      assert.equal(delta, 0, `K=8 reuses warm pool from K=7 without respawning (delta=${delta})`)
    } else {
      assert(delta > 0, `K=${K} spawned worker_threads workers (delta=${delta})`)
    }
    assert.equal(outcome.stripCount, K)
    assertGridBitExact(workerGrid, flatRef, `node-worker-flat-K${K}`)

    if (K === 3) {
      const simBefore = spawnCount
      const simRes = await tiledSimulateReplayItemsAsync(flat.project, flat.items, flat.options, {
        stripCount: K,
        poolOptions: { maxWorkers: 3 },
        workerSource: nodeWorkerSource,
      })
      assert(simRes !== null)
      assert.equal(spawnCount - simBefore, 0, 'tiledSimulateReplayItemsAsync reuses warm K=3 pool')
      assertGridBitExact(simRes.grid, flatRef, `node-worker-simulate-K${K}`)
    }
  }

  // Wrapped rotary seam under worker_threads (reuses K=3 warm pool)
  const circumference = 40
  const radius = circumference / (2 * Math.PI)
  const aroundProject = newProject('around-worker', 'mm')
  aroundProject.stock = { ...aroundProject.stock, thickness: radius, profile: rectProfile(0, -5, 60, circumference) }
  const aroundOpts: SimulationBuildOptions = { targetLongAxisCells: 96, wrap: { axis: 'y', period: circumference } }
  const aroundItems = [
    makeItem('around-seam-worker', [
      { kind: 'cut', from: { x: 10, y: -4.5, z: 3 }, to: { x: 48, y: -4.5, z: 2 } },
      { kind: 'cut', from: { x: 12, y: 34.4, z: 3 }, to: { x: 50, y: 34.4, z: 2 } },
    ], { toolType: 'flat_endmill', toolRadius: 2.2 }),
  ]
  const refAround = createSimulationGrid(aroundProject, aroundOpts)
  replayItemsIntoGrid(refAround, aroundItems)
  const aroundGrid = createSimulationGrid(aroundProject, aroundOpts)
  const aroundBefore = spawnCount
  const outcomeAround = await tiledReplayItemsIntoGridAsync(aroundGrid, aroundItems, {
    stripCount: 7,
    poolOptions: { maxWorkers: 3 },
    workerSource: nodeWorkerSource,
  })
  assert(outcomeAround !== null && spawnCount - aroundBefore === 0, 'wrapped around reuses warm pool')
  assertGridBitExact(aroundGrid, refAround, 'node-worker-around-K7')
  await disposeSimulationPools(nodeWorkerSource)

  // Fallback when workerSource is null
  const nullFallbackGrid = createSimulationGrid(flat.project, flat.options)
  const outcomeNull = await tiledReplayItemsIntoGridAsync(nullFallbackGrid, flat.items, {
    stripCount: 4,
    workerSource: null,
  })
  assert(outcomeNull !== null)
  assert.equal(outcomeNull.stripCount, 4)
  assertGridBitExact(nullFallbackGrid, flatRef, 'null-worker-fallback')

  // Fallback when workerSource throws on create
  const failingSource: ComputeWorkerSource<unknown, unknown, unknown> = {
    availableParallelism: 8,
    create() {
      throw new Error('Worker unavailable in environment')
    },
  }
  const errFallbackGrid = createSimulationGrid(flat.project, flat.options)
  const outcomeErr = await tiledReplayItemsIntoGridAsync(errFallbackGrid, flat.items, {
    stripCount: 4,
    workerSource: failingSource,
  })
  assert(outcomeErr !== null)
  assert.equal(outcomeErr.stripCount, 4)
  assertGridBitExact(errFallbackGrid, flatRef, 'throwing-worker-fallback')
  await disposeSimulationPools(failingSource)
}

function testMultiplexKernelDelegation(): void {
  console.log('Testing SIMULATION_TILED_MULTIPLEX_KERNEL budget & Transferable delegation...')
  const replaySetup = {
    gridSpec: { originX: 0, originY: 0, cellSize: 1, cols: 4, rows: 4, stockBottomZ: 0, stockTopZ: 10 },
    hasEdgeCrossings: true,
    hasWinners: true,
    hasAttribution: true,
    coords: new Float64Array(12),
    toolSlots: new Uint16Array(2),
    winnerIndices: new Int32Array(2),
    itemIndices: new Int32Array(2),
    tools: [],
    moveTableData: new Float32Array(16),
  }
  assert.equal(
    SIMULATION_TILED_MULTIPLEX_KERNEL.estimateSetupBytes!({ subKernelId: TILED_REPLAY_KERNEL_ID, subSetup: replaySetup }),
    REPLAY_STRIP_KERNEL.estimateSetupBytes!(replaySetup),
  )
  assert.equal(
    SIMULATION_TILED_MULTIPLEX_KERNEL.estimatePerWorkerBytes!({ subKernelId: TILED_REPLAY_KERNEL_ID, subSetup: replaySetup }),
    REPLAY_STRIP_KERNEL.estimateSetupBytes!(replaySetup),
  )

  const targetSetup = {
    originX: 0, originY: 0, cellSize: 1, cols: 4, rows: 4, stockBottomZ: 0,
    meshes: [{ positions: new Float32Array(9), stride: 3, index: new Uint32Array(3) }],
  }
  assert.equal(
    SIMULATION_TILED_MULTIPLEX_KERNEL.estimateSetupBytes!({ subKernelId: MODEL_TARGET_STRIP_KERNEL_ID, subSetup: targetSetup }),
    MODEL_TARGET_STRIP_KERNEL.estimateSetupBytes!(targetSetup),
  )

  const classifySetup = {
    cols: 4, rows: 4, cellSize: 1, lat: 1, vert: 0.1,
    topZ: new Float32Array(16),
    target: new Float32Array(16),
    radialAllowance: new Float32Array(16),
    axialAllowance: new Float32Array(16),
    intendedCeilings: new Float32Array(16),
  }
  assert.equal(
    SIMULATION_TILED_MULTIPLEX_KERNEL.estimateSetupBytes!({ subKernelId: MODEL_DEVIATION_CLASSIFY_KERNEL_ID, subSetup: classifySetup }),
    MODEL_DEVIATION_CLASSIFY_KERNEL.estimateSetupBytes!(classifySetup),
  )

  const regionsSetup = {
    cols: 4, rows: 4, cellSize: 1,
    topZ: new Float32Array(16),
    target: new Float32Array(16),
    cellClasses: new Uint8Array(16),
    deviation: new Float32Array(16),
    cellOperation: new Int32Array(16),
  }
  assert.equal(
    SIMULATION_TILED_MULTIPLEX_KERNEL.estimateSetupBytes!({ subKernelId: MODEL_DEVIATION_REGIONS_KERNEL_ID, subSetup: regionsSetup }),
    MODEL_DEVIATION_REGIONS_KERNEL.estimateSetupBytes!(regionsSetup),
  )

  const replayRes = [{
    jobIndex: 0,
    payload: {
      stripIndex: 0, intColStart: 0, intColEnd: 1, intRowStart: 0, intRowEnd: 1,
      interiorTopZ: new Float32Array(4),
      interiorWinners: new Uint32Array(4),
    },
  }]
  assert.deepEqual(
    SIMULATION_TILED_MULTIPLEX_KERNEL.resultTransfer!(replayRes),
    REPLAY_STRIP_KERNEL.resultTransfer!(replayRes),
  )
}

async function testWarmPoolReuseLockAndConcurrentAbort(): Promise<void> {
  console.log('Testing warm pool reuse, Web-Lock/ping lifecycle, and concurrent AbortSignal safety...')
  const flat = makeFlatBlockFixture('x-dominant')
  const flatRef = createSimulationGrid(flat.project, flat.options)
  replayItemsIntoGrid(flatRef, flat.items)

  // 1. Real Node worker_threads warm pool reuse across 4 consecutive Replay calls + release + dispose.
  const kernelModuleUrl = new URL('./tiledReplay.ts', import.meta.url).href
  const baseNode = createNodeComputeWorkerSource({
    availableParallelism: 10,
    kernelModules: [kernelModuleUrl],
  })
  let nodeSpawnCount = 0
  const nodeSource: ComputeWorkerSource<unknown, unknown, unknown> = {
    availableParallelism: 10,
    create(index: number) {
      nodeSpawnCount += 1
      return baseNode.create(index)
    },
  }
  for (let i = 0; i < 4; i += 1) {
    const grid = createSimulationGrid(flat.project, flat.options)
    const outcome = await tiledReplayItemsIntoGridAsync(grid, flat.items, {
      stripCount: 8,
      poolOptions: { maxWorkers: 4 },
      workerSource: nodeSource,
    })
    assert(outcome !== null)
    assertGridBitExact(grid, flatRef, `warm-node-replay-${i}`)
  }
  assert.equal(nodeSpawnCount, 4, `expected <= 4 workers across 4 consecutive Replay runs, got ${nodeSpawnCount}`)
  assert.equal(hasInFlightSimulationPoolBatch(), false)

  releaseSimulationPoolContexts(nodeSource)
  const postReleaseGrid = createSimulationGrid(flat.project, flat.options)
  await tiledReplayItemsIntoGridAsync(postReleaseGrid, flat.items, {
    stripCount: 8,
    poolOptions: { maxWorkers: 4 },
    workerSource: nodeSource,
  })
  assert.equal(nodeSpawnCount, 4, 'releaseSimulationPoolContexts keeps workers warm (0 respawns)')

  await disposeSimulationPools(nodeSource)
  const postDisposeGrid = createSimulationGrid(flat.project, flat.options)
  await tiledReplayItemsIntoGridAsync(postDisposeGrid, flat.items, {
    stripCount: 8,
    poolOptions: { maxWorkers: 4 },
    workerSource: nodeSource,
  })
  assert.equal(nodeSpawnCount, 8, 'disposeSimulationPools tears down workers so next call respawns cleanly')

  // 2. Concurrent AbortSignal safety: aborting one call must NOT call releaseContext() or abort sibling caller.
  const controllerAbort = new AbortController()
  const controllerKeep = new AbortController()
  const gridAbort = createSimulationGrid(flat.project, flat.options)
  const gridKeep = createSimulationGrid(flat.project, flat.options)
  const pAbort = tiledReplayItemsIntoGridAsync(gridAbort, flat.items, {
    stripCount: 8,
    poolOptions: { maxWorkers: 4 },
    workerSource: nodeSource,
    signal: controllerAbort.signal,
  })
  const pKeep = tiledReplayItemsIntoGridAsync(gridKeep, flat.items, {
    stripCount: 8,
    poolOptions: { maxWorkers: 4 },
    workerSource: nodeSource,
    signal: controllerKeep.signal,
  })
  controllerAbort.abort()
  const [resAbort, resKeep] = await Promise.all([pAbort, pKeep])
  assert.equal(resAbort, null, 'aborted call ignores stale results and returns null')
  assert(resKeep !== null, 'concurrent sibling call completes without releaseContext disruption')
  assertGridBitExact(gridKeep, flatRef, 'concurrent-abort-sibling')
  assert.equal(nodeSpawnCount, 8, 'concurrent abort kept warm pool intact without respawning')
  await disposeSimulationPools()

  // 3. createSimulationWorkerSource: Web-Lock parentLockName + ping fallback + setDefaultSimulationWorkerSource cleanup.
  let lockRequests = 0
  let lockHeld = false
  let lastLockName = ''
  const installLockNames: Array<string | undefined> = []
  let factoryCalls = 0
  let terminatedCount = 0

  const makeMockWorker = (onInstall?: (msg: { parentLockName?: string }) => void, onPing?: () => void): SimulationWorkerLike => {
    factoryCalls += 1
    const worker: SimulationWorkerLike = {
      onmessage: null,
      onerror: null,
      onmessageerror: null,
      postMessage(raw: unknown) {
        const msg = raw as { kind: string; epoch?: number; batchId?: number; parentLockName?: string; jobs?: Array<{ jobIndex: number; payload: unknown }> }
        if (msg.kind === 'install') {
          onInstall?.(msg)
          setTimeout(() => {
            worker.onmessage?.({ data: { kind: 'installed', protocolVersion: 1, epoch: msg.epoch } })
          }, 0)
        } else if (msg.kind === 'batch') {
          const instance = SIMULATION_TILED_MULTIPLEX_KERNEL.create((lastSetupByWorker.get(worker) ?? {}) as never)
          const results = instance.run((msg.jobs ?? []) as never)
          setTimeout(() => {
            worker.onmessage?.({ data: { kind: 'result', epoch: msg.epoch, batchId: msg.batchId, results } })
          }, 0)
        } else if (msg.kind === 'ping') {
          onPing?.()
        }
      },
      terminate() {
        terminatedCount += 1
      },
    }
    return worker
  }
  const lastSetupByWorker = new WeakMap<SimulationWorkerLike, unknown>()
  const makeStatefulMockWorker = (onInstall?: (msg: { parentLockName?: string }) => void, onPing?: () => void): SimulationWorkerLike => {
    const w = makeMockWorker(onInstall, onPing)
    const origPost = w.postMessage.bind(w)
    w.postMessage = (raw: unknown, transfer?: Transferable[]) => {
      const msg = raw as { kind: string; setup?: unknown }
      if (msg.kind === 'install') lastSetupByWorker.set(w, msg.setup)
      origPost(raw, transfer)
    }
    return w
  }

  const lockSource = createSimulationWorkerSource(
    () => makeStatefulMockWorker((msg) => installLockNames.push(msg.parentLockName)),
    6,
    {
      locks: {
        async request(name, cb) {
          lockRequests += 1
          lastLockName = name
          lockHeld = true
          try {
            await cb()
          } finally {
            lockHeld = false
          }
        },
      },
    },
  )
  setDefaultSimulationWorkerSource(lockSource)
  for (let i = 0; i < 3; i += 1) {
    const grid = createSimulationGrid(flat.project, flat.options)
    const out = await tiledReplayItemsIntoGridAsync(grid, flat.items, { stripCount: 4 })
    assert(out !== null)
    assertGridBitExact(grid, flatRef, `lock-warm-${i}`)
  }
  assert.equal(factoryCalls, 4, `workerFactory called once per worker (expected 4, got ${factoryCalls})`)
  assert.equal(lockRequests, 1, 'one parent Web Lock held for source')
  assert.equal(lockHeld, true, 'parent Web Lock remains held while pool is warm')
  assert(lastLockName.startsWith('purecut-sim-parent-'), `unexpected lock name ${lastLockName}`)
  assert(installLockNames.length >= 4 && installLockNames.every((n) => n === lastLockName), 'install attaches parentLockName')

  // Replacing default source disposes previous source's pools and releases lock
  setDefaultSimulationWorkerSource(null)
  await new Promise((r) => setTimeout(r, 10))
  assert.equal(lockHeld, false, 'replacing default source releases parent Web Lock')
  assert.equal(terminatedCount, 4, 'all 4 workers terminated on source replacement')

  // Ping fallback when navigator.locks is unavailable
  let pingCount = 0
  const pingSource = createSimulationWorkerSource(
    () => makeStatefulMockWorker(undefined, () => { pingCount += 1 }),
    4,
    { locks: null, leasePingIntervalMs: 15 },
  )
  const pingGrid = createSimulationGrid(flat.project, flat.options)
  await tiledReplayItemsIntoGridAsync(pingGrid, flat.items, { stripCount: 2, workerSource: pingSource })
  await new Promise((r) => setTimeout(r, 55))
  assert(pingCount >= 2, `expected periodic ping fallback when locks absent (pingCount=${pingCount})`)
  await disposeSimulationPools(pingSource)
  const pingsAfterDispose = pingCount
  await new Promise((r) => setTimeout(r, 40))
  assert.equal(pingCount, pingsAfterDispose, 'ping timer stops on disposeSimulationPools')
}

async function main(): Promise<void> {
  testDominantAxisAndPeriodicWrapHelpers()
  testMultiplexKernelDelegation()
  testFlatBlockParityAcrossStrips()
  testFlatRoundBarParityAcrossStrips()
  testWrappedAroundAndSquareParityAcrossStrips()
  await testWorkerPoolParityAndFallback()
  await testWarmPoolReuseLockAndConcurrentAbort()
  console.log('All tiled simulation replay tests PASSED.')
}

main().catch((error) => {
  console.error(error)
  process.exitCode = 1
})
