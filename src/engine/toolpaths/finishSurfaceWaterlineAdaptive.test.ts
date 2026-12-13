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
import { computeOperationToolpath } from './generateOperation'
import { criticalWaterlineFloorZs, generateFinishSurfaceToolpath } from './finishSurface'
import { buildAdaptiveWaterlineZLevels } from './finishSurfaceWaterline'
import { buildHeightMap } from './finishSurfaceParallel'
import { finishScallopSpacing, finishScallopWaterlineStepdown } from './scallopHeight'
import { createSimulationGrid } from '../simulation/grid'
import { replayItemsIntoGrid } from '../simulation/replay'
import { verifyAgainstModel } from '../simulation/modelDeviation'
import type { SimulationReplayItem } from '../simulation/types'
import { slopeTestMesh, surfaceTestProject } from '../../test/surfaceSlopeFixtures'
import { hillsWaterlineProject } from '../../test/waterlineHillsFixture'

function medianStep(levels: readonly number[]): number {
  const diffs: number[] = []
  for (let i = 0; i + 1 < levels.length; i += 1) {
    diffs.push(levels[i] - levels[i + 1])
  }
  diffs.sort((a, b) => a - b)
  return diffs[Math.floor(diffs.length / 2)] ?? 0
}

test('adaptive Waterline Z-march adapts dz to slope and vertical curvature (convex tighter, steep/concave wider)', () => {
  const hTarget = 0.06
  const tipRadius = 2.5
  const toolDiameter = tipRadius * 2

  // 1) 78° steep planar wall: kappa_v ~ 0, sin(78°) ~ 0.978 -> dz widens vs uniform 0.5 * sFlat
  const steepWallMesh = slopeTestMesh(
    (x) => 2 + Math.min(10, Math.max(0, x - 6) * Math.tan((78 * Math.PI) / 180)),
    24,
    20,
    0.2,
  )
  const steepHm = buildHeightMap(
    steepWallMesh.positions,
    steepWallMesh.index,
    { minX: 0, maxX: 24, minY: 0, maxY: 20 },
    0.25,
  )
  const sFlat = finishScallopSpacing(
    { finishScallopHeight: hTarget } as Parameters<typeof finishScallopSpacing>[0],
    { type: 'ball_endmill', diameter: toolDiameter },
  )!
  const uniformStepdown = finishScallopWaterlineStepdown(
    { finishScallopHeight: hTarget } as Parameters<typeof finishScallopWaterlineStepdown>[0],
    { type: 'ball_endmill', diameter: toolDiameter },
  )!
  const steepInputLevels = [12, 2]
  const steepLevels = buildAdaptiveWaterlineZLevels(
    steepInputLevels,
    new Set([12, 2]),
    2,
    12,
    steepHm,
    tipRadius,
    hTarget,
    sFlat,
    30,
    0.01,
  )
  const steepMedianDz = medianStep(steepLevels)
  assert.ok(
    steepMedianDz > uniformStepdown * 1.4,
    `expected 78° planar wall adaptive dz (${steepMedianDz.toFixed(4)}) > 1.4x uniform (${uniformStepdown.toFixed(4)})`,
  )

  // 2) Tight convex curved cylindrical shoulder (R = 2.2 mm, theta ~ 35°..85°, kappa_v = +1/2.2)
  const convexWallMesh = slopeTestMesh(
    (x) => {
      const rCurve = 2.2
      if (x <= 10) return 8.2
      if (x >= 10 + rCurve) return 2.0
      const dx = x - 10
      const arc = Math.sqrt(Math.max(0, rCurve * rCurve - dx * dx))
      // Smoothly transition from 8.2 down to 6.0 on the quarter-circle, then 80° wall to 2.0
      return Math.max(2.0, 6.0 + arc)
    },
    24,
    20,
    0.15,
  )
  const convexHm = buildHeightMap(
    convexWallMesh.positions,
    convexWallMesh.index,
    { minX: 0, maxX: 24, minY: 0, maxY: 20 },
    0.2,
  )
  const convexLevels = buildAdaptiveWaterlineZLevels(
    [8.2, 6.0],
    new Set(),
    2.0,
    8.2,
    convexHm,
    tipRadius,
    hTarget,
    sFlat,
    30,
    0.01,
  )
  const convexMedianDz = medianStep(convexLevels)
  assert.ok(
    convexMedianDz < sFlat * 0.9,
    `expected tight convex curved wall dz (${convexMedianDz.toFixed(4)}) < 0.9 * sFlat (${sFlat.toFixed(4)})`,
  )

  // 3) Concave fillet wall (R = 6 mm, kappa_v < 0) widens relative to steep planar at same slope
  const concaveWallMesh = slopeTestMesh(
    (x) => {
      const rFillet = 6.0
      if (x <= 8) return 10.0
      if (x >= 8 + rFillet) return 4.0
      const dx = 8 + rFillet - x
      return 10.0 - Math.sqrt(Math.max(0, rFillet * rFillet - dx * dx))
    },
    24,
    20,
    0.2,
  )
  const concaveHm = buildHeightMap(
    concaveWallMesh.positions,
    concaveWallMesh.index,
    { minX: 0, maxX: 24, minY: 0, maxY: 20 },
    0.25,
  )
  const concaveLevels = buildAdaptiveWaterlineZLevels(
    [10.0, 4.0],
    new Set(),
    4.0,
    10.0,
    concaveHm,
    tipRadius,
    hTarget,
    sFlat,
    30,
    0.01,
  )
  const concaveMedianDz = medianStep(concaveLevels)
  assert.ok(
    concaveMedianDz > uniformStepdown * 1.15,
    `expected concave curved wall dz (${concaveMedianDz.toFixed(4)}) > 1.15x uniform (${uniformStepdown.toFixed(4)})`,
  )
})

test('adaptive Waterline curved wall passes replayItemsIntoGrid() + modelDeviation.ts Verify cleanly vs legacy', async () => {
  // Smooth curved dome flank (40°..65° slope with convex upper shoulder + concave lower fillet)
  const domeSurface = (x: number, y: number): number => {
    const r = Math.hypot(x - 16, y - 16)
    if (r <= 4.0) return 8.0
    if (r >= 11.0) return 2.0
    const u = (r - 4.0) / 7.0
    return 8.0 - 6.0 * (0.5 - 0.5 * Math.cos(Math.PI * u))
  }

  const mesh = slopeTestMesh(domeSurface, 32, 32, 0.2)
  const hTarget = 0.03
  const { project: adaptiveProject, operation: adaptiveOp } = surfaceTestProject(mesh, 4)
  adaptiveOp.pocketPattern = 'waterline'
  adaptiveOp.finishScallopHeight = hTarget
  adaptiveOp.finishWalls = true
  adaptiveOp.finishFloor = true

  const { project: legacyProject, operation: legacyOp } = surfaceTestProject(mesh, 4)
  legacyOp.pocketPattern = 'waterline'
  legacyOp.stepdown = 0.35
  legacyOp.finishWalls = true
  legacyOp.finishFloor = true

  const adaptiveEnvelope = computeOperationToolpath(adaptiveProject, adaptiveOp)
  const legacyEnvelope = computeOperationToolpath(legacyProject, legacyOp)
  assert.ok(adaptiveEnvelope && legacyEnvelope)
  const result = adaptiveEnvelope.result
  assert.ok(result.moves.length > 0)

  const replayItem: SimulationReplayItem = {
    operationId: adaptiveOp.id,
    operationName: adaptiveOp.name,
    toolRef: adaptiveProject.tools[0].id,
    toolType: adaptiveProject.tools[0].type,
    toolRadius: adaptiveProject.tools[0].diameter / 2,
    vBitAngle: null,
    toolpath: result,
  }
  const legacyReplayItem: SimulationReplayItem = {
    ...replayItem,
    operationId: legacyOp.id,
    operationName: legacyOp.name,
    toolpath: legacyEnvelope.result,
  }

  const grid = createSimulationGrid(adaptiveProject, { targetLongAxisCells: 240 })
  const directReplay = replayItemsIntoGrid(grid, [replayItem])
  assert.ok(directReplay.processedMoveCount > 0)

  const verification = await verifyAgainstModel({
    project: adaptiveProject,
    items: [replayItem],
    detailCells: 240,
  })
  const legacyVerification = await verifyAgainstModel({
    project: legacyProject,
    items: [legacyReplayItem],
    detailCells: 240,
  })
  assert.equal(verification.status, 'verified')
  assert.equal(legacyVerification.status, 'verified')

  let wallCells = 0
  let minWallDev = Number.POSITIVE_INFINITY
  let maxWallDev = Number.NEGATIVE_INFINITY
  for (let row = 0; row < verification.grid.rows; row += 1) {
    const y = verification.grid.originY + (row + 0.5) * verification.grid.cellSize
    for (let col = 0; col < verification.grid.cols; col += 1) {
      const x = verification.grid.originX + (col + 0.5) * verification.grid.cellSize
      const r = Math.hypot(x - 16, y - 16)
      if (r < 4.2 || r > 10.2) continue
      wallCells += 1
      const dev = verification.deviation[row * verification.grid.cols + col]
      if (dev < minWallDev) minWallDev = dev
      if (dev > maxWallDev) maxWallDev = dev
    }
  }
  assert.ok(wallCells > 0)
  assert.ok(minWallDev > -0.05, `expected curved wall min deviation > -0.05 mm, got ${minWallDev.toFixed(4)}`)
  assert.ok(maxWallDev <= 0.08, `expected curved wall max cusp <= 0.08 mm, got ${maxWallDev.toFixed(4)}`)
  assert.ok(
    verification.summary.gougeCells <= legacyVerification.summary.gougeCells,
    `expected adaptive gougeCells (${verification.summary.gougeCells}) <= legacy (${legacyVerification.summary.gougeCells})`,
  )
})

test('adaptive Waterline preserves criticalWaterlineFloorZs() plateau and shelf levels', () => {
  // Multi-tier horizontal shelf at z = 7.37 and top plateau at z = 11.23 above base z = 2.0
  const steppedSurface = (x: number, y: number): number => {
    if (x >= 10 && x <= 20 && y >= 8 && y <= 18) return 11.23
    if (x >= 6 && x <= 26 && y >= 5 && y <= 21) return 7.37
    return 2.0
  }

  const mesh = slopeTestMesh(steppedSurface, 32, 26, 0.5)
  const { project, operation } = surfaceTestProject(mesh, 4)
  operation.pocketPattern = 'waterline'
  operation.finishScallopHeight = 0.05

  const criticalZs = criticalWaterlineFloorZs(mesh.positions, mesh.index, 2)
  assert.ok(
    [...criticalZs].some((z) => Math.abs(z - 7.37) < 1e-4),
    `expected criticalWaterlineFloorZs to detect 7.37 shelf, got ${[...criticalZs].join(', ')}`,
  )

  const hm = buildHeightMap(mesh.positions, mesh.index, { minX: 0, maxX: 32, minY: 0, maxY: 26 }, 0.35)
  const sFlat = finishScallopSpacing(operation, project.tools[0])!
  const marched = buildAdaptiveWaterlineZLevels([11.23, 2.0], criticalZs, 2.0, 11.23, hm, 2, 0.05, sFlat, 30, 0.01)
  assert.ok(
    marched.some((z) => Math.abs(z - 7.37) < 1e-6),
    `expected buildAdaptiveWaterlineZLevels to preserve exact 7.37 anchor`,
  )

  const finishResult = generateFinishSurfaceToolpath(project, operation)
  const levels = finishResult.stepLevels
  assert.ok(
    levels.some((z) => Math.abs(z - 7.37) < 5e-3),
    `expected adaptive Waterline emitted stepLevels to include 7.37 critical floor, got ${levels.slice(0, 10).map((z) => z.toFixed(3)).join(', ')}`,
  )
  assert.ok(
    levels.some((z) => Math.abs(z - 11.23) < 5e-3),
    `expected adaptive Waterline emitted stepLevels to include 11.23 plateau top`,
  )
})

test('adaptive Waterline preserves #698 area-budget pricing and coarsening', () => {
  const { project, operation } = hillsWaterlineProject({
    spanX: 60,
    spanY: 45,
    cell: 0.5,
    toolDiameter: 3,
    stepdown: 0.5,
  })
  // Tight scallop height triggers #698 demandArea > 2x footprintArea coarsening
  operation.finishScallopHeight = 0.004

  const envelope = computeOperationToolpath(project, operation)
  assert.ok(envelope)
  assert.ok(envelope.result.moves.length > 0)
  assert.ok(
    envelope.result.warnings.some((warning) => warning.code === 'waterlineRefinementCoarsened'),
    `expected #698 waterlineRefinementCoarsened warning, got ${envelope.result.warnings.map((w) => w.code).join(', ')}`,
  )
})

test('legacy Waterline remains 100% byte-identical when finishScallopHeight is undefined', () => {
  const { project: p1, operation: op1 } = hillsWaterlineProject({
    spanX: 40,
    spanY: 30,
    cell: 0.6,
    toolDiameter: 3,
    stepdown: 0.8,
  })
  op1.finishScallopHeight = undefined

  const { project: p2, operation: op2 } = hillsWaterlineProject({
    spanX: 40,
    spanY: 30,
    cell: 0.6,
    toolDiameter: 3,
    stepdown: 0.8,
  })
  delete op2.finishScallopHeight

  const r1 = computeOperationToolpath(p1, op1)
  const r2 = computeOperationToolpath(p2, op2)
  assert.ok(r1 && r2)
  assert.deepStrictEqual(r1.result.moves, r2.result.moves)
  assert.deepStrictEqual(r1.result.bounds, r2.result.bounds)
  assert.deepStrictEqual(r1.result.warnings, r2.result.warnings)
  const f1 = generateFinishSurfaceToolpath(p1, op1)
  const f2 = generateFinishSurfaceToolpath(p2, op2)
  assert.deepStrictEqual(f1.stepLevels, f2.stepLevels)
})
