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

import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  buildGeodesicDistanceField,
  extractConstantDistanceContours,
  type ConstantScallopGrid,
} from './constantScallopField'
import { computeOperationToolpath } from './generateOperation'
import { finishScallopSpacing } from './scallopHeight'
import { createSimulationGrid } from '../simulation/grid'
import { replayItemsIntoGrid } from '../simulation/replay'
import {
  MODEL_DEVIATION_UNINTENDED_LEFTOVER,
  verifyAgainstModel,
} from '../simulation/modelDeviation'
import type { SimulationReplayItem } from '../simulation/types'
import { cpuRatio, runPerfGate } from '../../test/cpuRatio'
import { mixedSlopeHeight, slopeTestMesh, surfaceTestProject } from '../../test/surfaceSlopeFixtures'
import type { ToolpathMove } from './types'

function buildCurvedScallopGrid(size: number, cellSize: number): {
  grid: ConstantScallopGrid
  localSpacing: Float32Array
  validCount: number
} {
  const len = size * size
  const cutterLocationZ = new Float64Array(len)
  const valid = new Uint8Array(len)
  const localSpacing = new Float32Array(len)
  const cx = (size - 1) * 0.5
  const cy = (size - 1) * 0.5
  const holeRadius = size * 0.14
  const outerRadius = size * 0.48
  let validCount = 0

  for (let row = 0; row < size; row += 1) {
    for (let col = 0; col < size; col += 1) {
      const idx = row * size + col
      const dx = (col - cx) * cellSize
      const dy = (row - cy) * cellSize
      const rCells = Math.hypot(col - cx, row - cy)
      if (rCells > outerRadius || (rCells < holeRadius && col > cx - 4)) {
        cutterLocationZ[idx] = NaN
        valid[idx] = 0
        localSpacing[idx] = 0.5
        continue
      }
      valid[idx] = 1
      validCount += 1
      cutterLocationZ[idx] = 4 + 2.5 * Math.sin(dx * 0.35) * Math.cos(dy * 0.35) + 0.08 * dx
      localSpacing[idx] = 0.25 + 0.55 * (0.5 + 0.5 * Math.sin(dx * 0.5 + dy * 0.3))
    }
  }

  return {
    grid: {
      width: size,
      height: size,
      originX: 0,
      originY: 0,
      cellSize,
      cutterLocationZ,
      valid,
    },
    localSpacing,
    validCount,
  }
}

function cutLengthInRegion(
  moves: readonly ToolpathMove[],
  predicate: (x: number, y: number) => boolean,
): number {
  let total = 0
  for (const move of moves) {
    if (move.kind !== 'cut') continue
    const mx = 0.5 * (move.from.x + move.to.x)
    const my = 0.5 * (move.from.y + move.to.y)
    if (!predicate(mx, my)) continue
    total += Math.hypot(move.to.x - move.from.x, move.to.y - move.from.y, move.to.z - move.from.z)
  }
  return total
}

test('2-level Dial Radix Queue matches binary DistanceHeap within 1e-9 with deterministic pops', () => {
  const { grid, localSpacing, validCount } = buildCurvedScallopGrid(110, 0.25)

  const dialStats = { pops: 0 }
  const heapStats = { pops: 0 }
  const dialField = buildGeodesicDistanceField(grid, {
    localSpacing,
    queueMode: 'dial',
    stats: dialStats,
  })
  const heapField = buildGeodesicDistanceField(grid, {
    localSpacing,
    queueMode: 'heap',
    stats: heapStats,
  })
  assert.ok(dialField && heapField)
  assert.equal(dialStats.pops, heapStats.pops)
  assert.equal(dialStats.pops, validCount)

  let maxDiff = 0
  for (let i = 0; i < grid.valid.length; i += 1) {
    if (grid.valid[i] === 0) continue
    const diff = Math.abs(dialField.distance[i] - heapField.distance[i])
    if (diff > maxDiff) maxDiff = diff
  }
  assert.ok(maxDiff < 1e-9, `expected Dial vs Heap distance diff < 1e-9, got ${maxDiff}`)

  // Uniform (physical-length) mode parity & determinism check.
  const dialUniformStats = { pops: 0 }
  const heapUniformStats = { pops: 0 }
  const dialUniform = buildGeodesicDistanceField(grid, {
    queueMode: 'dial',
    stats: dialUniformStats,
  })
  const dialUniformRepeat = buildGeodesicDistanceField(grid, {
    queueMode: 'dial',
  })
  const heapUniform = buildGeodesicDistanceField(grid, {
    queueMode: 'heap',
    stats: heapUniformStats,
  })
  assert.ok(dialUniform && dialUniformRepeat && heapUniform)
  assert.deepStrictEqual(dialUniform.distance, dialUniformRepeat.distance)
  assert.equal(dialUniformStats.pops, heapUniformStats.pops)
  let maxUniformDiff = 0
  for (let i = 0; i < grid.valid.length; i += 1) {
    if (grid.valid[i] === 0) continue
    const diff = Math.abs(dialUniform.distance[i] - heapUniform.distance[i])
    if (diff > maxUniformDiff) maxUniformDiff = diff
  }
  assert.ok(maxUniformDiff < 1e-9, `expected uniform Dial vs Heap diff < 1e-9, got ${maxUniformDiff}`)
})

test('Dial Radix Queue cpuRatio speedup and unconditional pop-count check', () => {
  const { grid, localSpacing, validCount } = buildCurvedScallopGrid(240, 0.25)

  const dialStats = { pops: 0 }
  const heapStats = { pops: 0 }
  const dialField = buildGeodesicDistanceField(grid, { localSpacing, queueMode: 'dial', stats: dialStats })
  const heapField = buildGeodesicDistanceField(grid, { localSpacing, queueMode: 'heap', stats: heapStats })
  assert.ok(dialField && heapField)
  assert.equal(dialStats.pops, validCount)
  assert.equal(heapStats.pops, validCount)

  runPerfGate('constantScallop Dial Radix Queue vs DistanceHeap', () => {
    const measurement = cpuRatio(
      { run: () => { buildGeodesicDistanceField(grid, { localSpacing, queueMode: 'dial' }) } },
      { run: () => { buildGeodesicDistanceField(grid, { localSpacing, queueMode: 'heap' }) } },
    )
    assert.ok(
      measurement.ratio < 0.85,
      `expected Dial Radix Queue to beat DistanceHeap (ratio=${measurement.ratio.toFixed(3)}, dial=${measurement.subjectMs.toFixed(2)}ms, heap=${measurement.referenceMs.toFixed(2)}ms)`,
    )
  })
})

test('curvature-weighted Constant Scallop tightens ridge, handles bowl/flat/75° wall, and passes replay + Verify', async () => {
  // Bowl (x~16) + Flat (x~33) + Convex Ridge (x~51) + 75° Wall (x>=66)
  const cy = 11.5
  const bowlFlatRidgeWall = (x: number, y: number): number => {
    const base = 6.5
    const rBowl = Math.hypot(x - 16, y - cy)
    if (rBowl < 7.5) {
      return base - 1.8 * 0.5 * (1 + Math.cos((Math.PI * rBowl) / 7.5))
    }
    const dRidge = Math.abs(x - 51)
    if (dRidge < 6.5) {
      return base + 3.0 * 0.5 * (1 + Math.cos((Math.PI * dRidge) / 6.5))
    }
    if (x >= 66) {
      return base + Math.min(8, (x - 66) * Math.tan((75 * Math.PI) / 180))
    }
    return base
  }

  const mesh = slopeTestMesh(bowlFlatRidgeWall, 84, 23, 0.25)
  const hTarget = 0.08
  const toolDiameter = 4
  const { project: adaptiveProject, operation: adaptiveOp } = surfaceTestProject(mesh, toolDiameter)
  adaptiveOp.pocketPattern = 'constant_scallop'
  adaptiveOp.finishScallopHeight = hTarget

  const { project: uniformProject, operation: uniformOp } = surfaceTestProject(mesh, toolDiameter)
  uniformOp.pocketPattern = 'constant_scallop'
  const sFlat = finishScallopSpacing(adaptiveOp, adaptiveProject.tools[0])
  assert.ok(sFlat !== null && sFlat > 0)
  uniformOp.stepover = sFlat / toolDiameter

  const adaptiveEnvelope = computeOperationToolpath(adaptiveProject, adaptiveOp)
  const uniformEnvelope = computeOperationToolpath(uniformProject, uniformOp)
  assert.ok(adaptiveEnvelope && uniformEnvelope)
  const adaptiveResult = adaptiveEnvelope.result
  const uniformResult = uniformEnvelope.result
  assert.ok(adaptiveResult.moves.length > 0)
  assert.ok(uniformResult.moves.length > 0)

  // Verify adaptive tightens on the Convex Ridge crest relative to uniform sFlat.
  const ridgePred = (x: number, y: number) => Math.abs(x - 51) <= 2.5 && y >= 4 && y <= 19
  const adaptiveRidgeLen = cutLengthInRegion(adaptiveResult.moves, ridgePred)
  const uniformRidgeLen = cutLengthInRegion(uniformResult.moves, ridgePred)

  assert.ok(
    adaptiveRidgeLen > uniformRidgeLen * 1.10,
    `expected adaptive ridge cut length (${adaptiveRidgeLen.toFixed(2)}) > 1.10x uniform (${uniformRidgeLen.toFixed(2)})`,
  )

  const replayItem: SimulationReplayItem = {
    operationId: adaptiveOp.id,
    operationName: adaptiveOp.name,
    toolRef: adaptiveProject.tools[0].id,
    toolType: adaptiveProject.tools[0].type,
    toolRadius: adaptiveProject.tools[0].diameter / 2,
    vBitAngle: null,
    toolpath: adaptiveResult,
  }

  // Direct replayItemsIntoGrid check
  const grid = createSimulationGrid(adaptiveProject, { targetLongAxisCells: 300 })
  const directReplay = replayItemsIntoGrid(grid, [replayItem])
  assert.ok(directReplay.processedMoveCount > 0)

  // Full modelDeviation.ts Verify oracle across Bowl, Flat, Convex Ridge, and 75° Wall
  const verification = await verifyAgainstModel({
    project: adaptiveProject,
    items: [replayItem],
    detailCells: 300,
  })
  assert.equal(verification.status, 'verified')
  assert.equal(verification.summary.gougeCells, 0, 'expected zero gouge cells')

  const checkRegion = (name: string, pred: (x: number, y: number) => boolean, maxAllowedDev?: number) => {
    let unintended = 0
    let maxDev = Number.NEGATIVE_INFINITY
    let cells = 0
    for (let r = 0; r < verification.grid.rows; r += 1) {
      const y = verification.grid.originY + (r + 0.5) * verification.grid.cellSize
      for (let c = 0; c < verification.grid.cols; c += 1) {
        const x = verification.grid.originX + (c + 0.5) * verification.grid.cellSize
        if (!pred(x, y)) continue
        cells += 1
        const idx = r * verification.grid.cols + c
        if (verification.deviation[idx] > maxDev) maxDev = verification.deviation[idx]
        if (verification.cellClasses[idx] === MODEL_DEVIATION_UNINTENDED_LEFTOVER) unintended += 1
      }
    }
    assert.ok(cells > 0, `expected non-empty region ${name}`)
    assert.equal(unintended, 0, `expected 0 unintended leftover cells in ${name}, got ${unintended}`)
    if (maxAllowedDev !== undefined) {
      assert.ok(maxDev <= maxAllowedDev, `expected ${name} maxDev (${maxDev.toFixed(4)}) <= ${maxAllowedDev.toFixed(4)}`)
    }
  }

  checkRegion('bowl', (x, y) => Math.hypot(x - 16, y - cy) <= 6)
  checkRegion('flat', (x, y) => x >= 26 && x <= 40 && y >= 4 && y <= 19, hTarget * 1.1)
  checkRegion('convex ridge', (x, y) => Math.abs(x - 51) <= 4 && y >= 4 && y <= 19, hTarget * 1.1)
  checkRegion('75° wall', (x, y) => x >= 66.5 && x <= 68.2 && y >= 4 && y <= 19)
})

test('legacy byte-identity when finishScallopHeight is undefined', () => {
  const mesh = slopeTestMesh(mixedSlopeHeight, 60, 24, 0.5)
  const { project: p1, operation: op1 } = surfaceTestProject(mesh, 4)
  op1.pocketPattern = 'constant_scallop'
  op1.stepover = 0.25
  op1.finishScallopHeight = undefined

  const { project: p2, operation: op2 } = surfaceTestProject(mesh, 4)
  op2.pocketPattern = 'constant_scallop'
  op2.stepover = 0.25
  delete op2.finishScallopHeight

  const r1 = computeOperationToolpath(p1, op1)
  const r2 = computeOperationToolpath(p2, op2)
  assert.ok(r1 && r2)
  assert.deepStrictEqual(r1.result.moves, r2.result.moves)
  assert.deepStrictEqual(r1.result.bounds, r2.result.bounds)
  assert.deepStrictEqual(r1.result.warnings, r2.result.warnings)

  // Also ensure extractConstantDistanceContours with legacy heap path produces finite valid contours
  const { grid } = buildCurvedScallopGrid(40, 0.5)
  const field = buildGeodesicDistanceField(grid)
  assert.ok(field)
  const contours = extractConstantDistanceContours(field, 1.0)
  assert.ok(contours.length > 0)
})
