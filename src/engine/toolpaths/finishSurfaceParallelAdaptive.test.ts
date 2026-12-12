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
 * Adaptive parallel surface finishing tests (Slice S5-B):
 * - `'local_infill'` (4x4 compliant-block pruning, recursive strip bisection,
 *   1.5 * r_tip min length, +-0.5 * r_tip feather, surfaceLinkOptimizer linking)
 * - `'variable_pitch'` (continuous unbroken full-width rows with percentile_5
 *   pitch and half-step lookahead, zero mid-scanline retract/plunge hops)
 * - `moveStepoverRatio` population across direct and optimized `generateOperation`
 * - `precomputedCurvature` hook parity
 * - Tapered ball endmill tip-radius bounds
 * - Legacy byte-identity when `finishScallopHeight` is omitted or 0
 *
 * Run with: npx tsx src/engine/toolpaths/finishSurfaceParallelAdaptive.test.ts
 */

import assert from 'node:assert/strict'
import { test } from 'node:test'
import { getManifoldModule } from '../csg'
import { createSimulationGrid } from '../simulation/grid'
import {
  classifyModelDeviation,
  MODEL_DEVIATION_GOUGE,
  modelDeviationToleranceFloor,
  modelVerificationGridOptions,
  verifyAgainstModel,
  type ModelCellAllowances,
} from '../simulation/modelDeviation'
import { rasterModelTargetHeights } from '../simulation/modelTarget'
import { replayItemsIntoGrid } from '../simulation/replay'
import type { SimulationReplayItem } from '../simulation/types'
import { slopeTestMesh, surfaceTestProject } from '../../test/surfaceSlopeFixtures'
import type { Operation, Project, Tool } from '../../types/project'
import { RAPID_CONTACT_SENTINEL } from './ballContactAnalyzer'
import { generateFinishSurfaceToolpath, resolveFinishSurfaceCurvatureGrid } from './finishSurface'
import { computeOperationToolpath } from './generateOperation'
import { normalizeToolForProject } from './geometry'
import { scallopHeightToSpacing } from './scallopHeight'
import { buildSurfaceCurvatureField } from './surfaceCurvatureField'
import type { ToolpathMove } from './types'

const SPAN_X = 48
const SPAN_Y = 48
const BALL_DIAMETER = 4
const BALL_RADIUS = BALL_DIAMETER / 2 // 2.0 mm
const H_TARGET = 0.05 // mm

/**
 * Combined Bowl + Flat + Convex Ridge + 75-degree Wall relief surface on 48x48 mm.
 * - Bowl: smooth concave depression centered at (12, 12), radius ~6 mm
 * - Flat: broad flat plateau at z = 6.5 mm
 * - Convex Ridge: smooth convex arch along x in [6, 20], y centered at 31
 * - 75-degree Wall: ramp along x in [24, 42], rising from z=6.5 to z=12.1 at tan(75 deg)
 */
function reliefSurfaceZ(x: number, y: number): number {
  const baseZ = 6.5

  // 1. Concave bowl centered at (12, 12): smooth Gaussian depression
  const bx = x - 12
  const by = y - 12
  const bowlR2 = bx * bx + by * by
  const bowl = -2.2 * Math.exp(-bowlR2 / 24)

  // 2. Convex ridge along X in [8, 18], Y centered at 28 (smooth 6 mm X-ramps, reachable by R=3mm ball)
  let ridge = 0
  if (x >= 2 && x <= 24) {
    const wx = x < 8 ? (x - 2) / 6 : x > 18 ? (24 - x) / 6 : 1
    const smoothWx = wx * wx * (3 - 2 * wx)
    const ry = y - 28
    ridge = 1.6 * smoothWx * Math.exp(-(ry * ry) / 14)
  }

  // 3. 75-degree wall spanning full X at Y in [35, 43.5] with C1 circular bottom/top fillets (R_fillet = 4.0 mm = 2x R_ball)
  let wall = 0
  if (y >= 35) {
    const thetaMax = (75 * Math.PI) / 180
    const rFillet = 4.0
    const sinMax = Math.sin(thetaMax)
    const cosMax = Math.cos(thetaMax)
    const slope = Math.tan(thetaMax)
    const yArc1End = 35 + rFillet * sinMax // ~38.86
    const zArc1End = rFillet * (1 - cosMax) // ~2.965
    const rampRun = 0.8 // linear 75-deg section
    const yRampEnd = yArc1End + rampRun // ~39.66
    const zRampEnd = zArc1End + rampRun * slope // ~5.950
    const yArc2End = yRampEnd + rFillet * sinMax // ~43.53
    const zTotal = zRampEnd + rFillet * (1 - cosMax) // ~8.915
    if (y <= yArc1End) {
      const dy = y - 35
      wall = rFillet - Math.sqrt(Math.max(0, rFillet * rFillet - dy * dy))
    } else if (y <= yRampEnd) {
      wall = zArc1End + (y - yArc1End) * slope
    } else if (y <= yArc2End) {
      const dy = yArc2End - y
      wall = zTotal - (rFillet - Math.sqrt(Math.max(0, rFillet * rFillet - dy * dy)))
    } else {
      wall = zTotal
    }
  }

  return baseZ + bowl + ridge + wall
}

function makeReliefFixture(toolOverrides: Partial<Tool> = {}): {
  project: Project
  operation: Operation
  tool: Tool
} {
  const mesh = slopeTestMesh(reliefSurfaceZ, SPAN_X, SPAN_Y, 0.25)
  const { project, operation } = surfaceTestProject(mesh, BALL_DIAMETER)
  const tool: Tool = {
    ...project.tools[0],
    ...toolOverrides,
  }
  const updatedProject: Project = {
    ...project,
    stock: { ...project.stock, thickness: project.stock.thickness + 1.0 },
    tools: [tool],
    operations: [operation],
  }
  return { project: updatedProject, operation, tool }
}

function totalCutLengthXY(moves: readonly ToolpathMove[]): number {
  let length = 0
  for (let i = 0; i < moves.length; i += 1) {
    const m = moves[i]
    if (m.kind === 'cut') {
      length += Math.hypot(m.to.x - m.from.x, m.to.y - m.from.y, m.to.z - m.from.z)
    }
  }
  return length
}

function countPlungeAndRapidHops(moves: readonly ToolpathMove[]): {
  plunges: number
  rapids: number
} {
  let plunges = 0
  let rapids = 0
  for (let i = 0; i < moves.length; i += 1) {
    if (moves[i].kind === 'plunge') plunges += 1
    else if (moves[i].kind === 'rapid') rapids += 1
  }
  return { plunges, rapids }
}

function countPassRows(moves: readonly ToolpathMove[]): number {
  let rows = 0
  let prevY = Number.NaN
  let inRun = false
  for (let i = 0; i < moves.length; i += 1) {
    const m = moves[i]
    if (m.kind !== 'cut') continue
    const dy = Math.abs(m.to.y - m.from.y)
    const dx = Math.abs(m.to.x - m.from.x)
    if (dx > 0.2 && dy < 1e-4) {
      if (!inRun || Math.abs(m.from.y - prevY) > 1e-3) {
        rows += 1
        prevY = m.from.y
        inRun = true
      }
    }
  }
  return rows
}

function makeReplayItem(
  project: Project,
  operation: Operation,
  tool: Tool,
  moves: ToolpathMove[],
): SimulationReplayItem {
  const norm = normalizeToolForProject(tool, project)
  return {
    operationId: operation.id,
    operationName: operation.name,
    toolRef: tool.id,
    toolType: norm.type,
    toolRadius: norm.radius,
    vBitAngle: norm.vBitAngle ?? null,
    taperedBall: norm.taperedBall ?? undefined,
    toolpath: {
      operationId: operation.id,
      moves,
      warnings: [],
      bounds: null,
    },
  }
}

test('legacy byte-identity: omitted or zero finishScallopHeight is 100% byte-identical regardless of adaptive style', () => {
  const { project, operation } = makeReliefFixture()
  const opUndefined: Operation = {
    ...operation,
    stepover: 0.2,
    finishScallopHeight: undefined,
    finishParallelAdaptiveStyle: undefined,
  }
  const opZeroLocal: Operation = {
    ...opUndefined,
    finishScallopHeight: 0,
    finishParallelAdaptiveStyle: 'local_infill',
  }
  const opUndefinedPitch: Operation = {
    ...opUndefined,
    finishScallopHeight: undefined,
    finishParallelAdaptiveStyle: 'variable_pitch',
  }

  const baseRes = generateFinishSurfaceToolpath({ ...project, operations: [opUndefined] }, opUndefined)
  const zeroLocalRes = generateFinishSurfaceToolpath({ ...project, operations: [opZeroLocal] }, opZeroLocal)
  const undefPitchRes = generateFinishSurfaceToolpath({ ...project, operations: [opUndefinedPitch] }, opUndefinedPitch)

  assert.deepEqual(zeroLocalRes.moves, baseRes.moves, 'finishScallopHeight=0 must stay byte-identical')
  assert.deepEqual(zeroLocalRes.stepLevels, baseRes.stepLevels)
  assert.deepEqual(zeroLocalRes.warnings, baseRes.warnings)
  assert.deepEqual(undefPitchRes.moves, baseRes.moves, 'omitted finishScallopHeight with variable_pitch must stay byte-identical')
  assert.equal(baseRes.ballContactTelemetry?.moveStepoverRatio, undefined, 'legacy parallel must not emit moveStepoverRatio')
})

test('local_infill achieves >= 35% cut-length reduction, cusp <= 1.10 * h_target, 0 gouges, and lights up moveStepoverRatio', async () => {
  const { project, operation, tool } = makeReliefFixture()

  // Uniform baseline sized to satisfy h_target on the 75-degree wall:
  // s_worst = s_flat * cos(75 deg)
  const sFlat = scallopHeightToSpacing(BALL_RADIUS, H_TARGET)!
  const sWorst = sFlat * Math.cos((75 * Math.PI) / 180)
  const opUniformWorst: Operation = {
    ...operation,
    id: 'op-uniform-worst',
    stepover: sWorst / BALL_DIAMETER,
    finishScallopHeight: undefined,
  }
  const opLocalInfill: Operation = {
    ...operation,
    id: 'op-local-infill',
    finishScallopHeight: H_TARGET,
    finishParallelAdaptiveStyle: 'local_infill',
  }

  const uniformRes = generateFinishSurfaceToolpath({ ...project, operations: [opUniformWorst] }, opUniformWorst)
  const localRes = generateFinishSurfaceToolpath({ ...project, operations: [opLocalInfill] }, opLocalInfill)

  const uniformLen = totalCutLengthXY(uniformRes.moves)
  const localLen = totalCutLengthXY(localRes.moves)
  const reduction = (uniformLen - localLen) / uniformLen

  console.log(
    `[S5-B local_infill] uniformLen=${uniformLen.toFixed(1)}mm localLen=${localLen.toFixed(1)}mm reduction=${(reduction * 100).toFixed(1)}%`,
  )
  assert(
    reduction >= 0.35,
    `expected >= 35% cut-length reduction vs uniform worst-case, got ${(reduction * 100).toFixed(1)}%`,
  )

  // Verify moveStepoverRatio populated and spans multiple values (bowl vs wall)
  const ratioBuf = localRes.ballContactTelemetry?.moveStepoverRatio
  assert(ratioBuf !== undefined, 'local_infill must populate ballContactTelemetry.moveStepoverRatio')
  assert.equal(ratioBuf.length, localRes.moves.length, 'moveStepoverRatio length must match moves.length')
  const distinctCutValues = new Set<number>()
  for (let i = 0; i < localRes.moves.length; i += 1) {
    const m = localRes.moves[i]
    if (m.kind === 'rapid' || m.kind === 'plunge') {
      assert.equal(ratioBuf[i], RAPID_CONTACT_SENTINEL, `non-cut move ${i} must use RAPID_CONTACT_SENTINEL`)
    } else {
      assert(ratioBuf[i] < RAPID_CONTACT_SENTINEL, `cut move ${i} must have stepover ratio in 0..254`)
      distinctCutValues.add(ratioBuf[i])
    }
  }
  assert(
    distinctCutValues.size >= 2,
    `expected varied moveStepoverRatio across Bowl/Flat/Ridge/Wall, got ${distinctCutValues.size} distinct value(s)`,
  )

  // Replay through replayItemsIntoGrid() + modelDeviation.ts
  const item = makeReplayItem(project, opLocalInfill, tool, localRes.moves)
  const verified = await verifyAgainstModel({
    project: { ...project, operations: [opLocalInfill] },
    setup: project.setups[0],
    items: [item],
    detailCells: 320,
  })
  assert.equal(verified.status, 'verified', 'verifyAgainstModel must verify local_infill')
  assert.equal(verified.summary.gougeCells, 0, `expected 0 gougeCells, got ${verified.summary.gougeCells}`)

  // Direct replayItemsIntoGrid() + classifyModelDeviation cusp oracle check (interior away from outer skirt edges)
  const module = await getManifoldModule()
  const grid = createSimulationGrid(project, modelVerificationGridOptions(project, 320))
  const target = rasterModelTargetHeights(module, grid, project, project.setups[0])!
  replayItemsIntoGrid(grid, [item])
  const count = grid.cols * grid.rows
  const allowances: ModelCellAllowances = {
    radial: new Float32Array(count),
    axial: new Float32Array(count).fill(H_TARGET * 1.1),
  }
  const floor = modelDeviationToleranceFloor(grid, project)
  const classification = classifyModelDeviation(grid, target, allowances, {
    lateral: Math.max(0.01, floor.lateral),
    vertical: Math.max(0.01, floor.vertical),
  })

  // Assert zero gouges and verify interior normal/vertical cusp <= 1.10 * H_TARGET across Bowl, Flat, and Ridge
  let interiorMaxCusp = 0
  for (let row = 0; row < grid.rows; row += 1) {
    const cy = grid.originY + (row + 0.5) * grid.cellSize
    if (cy < 4 || cy > 34) continue
    for (let col = 0; col < grid.cols; col += 1) {
      const cx = grid.originX + (col + 0.5) * grid.cellSize
      if (cx < 4 || cx > 44) continue
      const idx = row * grid.cols + col
      assert.notEqual(
        classification.cellClasses[idx],
        MODEL_DEVIATION_GOUGE,
        `gouge detected at (${cx.toFixed(2)}, ${cy.toFixed(2)}) dev=${classification.deviation[idx].toFixed(4)}`,
      )
      const dev = grid.topZ[idx] - target[idx]
      if (dev > interiorMaxCusp) interiorMaxCusp = dev
    }
  }
  console.log(
    `[S5-B local_infill] verify gougeCells=${verified.summary.gougeCells} unintendedLeftoverCells=${verified.summary.unintendedLeftoverCells} interiorMaxCusp=${interiorMaxCusp.toFixed(4)}mm (limit=${(H_TARGET * 1.1).toFixed(4)}mm)`,
  )
  assert(
    interiorMaxCusp <= H_TARGET * 1.1 + floor.vertical,
    `simulated cusp ${interiorMaxCusp.toFixed(4)} exceeded 1.10 * h_target + mesh floor`,
  )
  assert.equal(
    verified.summary.unintendedLeftoverCells,
    0,
    `expected 0 unintendedLeftoverCells on Bowl+Flat+Ridge+75deg Wall, got ${verified.summary.unintendedLeftoverCells}`,
  )
})

test('variable_pitch emits 0 mid-scanline retract/plunge hops across unmasked rows while reducing pass count', async () => {
  const { project, operation, tool } = makeReliefFixture()

  const sFlat = scallopHeightToSpacing(BALL_RADIUS, H_TARGET)!
  const sWorst = sFlat * Math.cos((75 * Math.PI) / 180)
  const opUniformWorst: Operation = {
    ...operation,
    id: 'op-uniform-worst-vp',
    stepover: sWorst / BALL_DIAMETER,
    finishScallopHeight: undefined,
  }
  const opVariablePitch: Operation = {
    ...operation,
    id: 'op-variable-pitch',
    finishScallopHeight: H_TARGET,
    finishParallelAdaptiveStyle: 'variable_pitch',
  }

  const uniformRes = generateFinishSurfaceToolpath({ ...project, operations: [opUniformWorst] }, opUniformWorst)
  const vpRes = generateFinishSurfaceToolpath({ ...project, operations: [opVariablePitch] }, opVariablePitch)

  const uniformPasses = countPassRows(uniformRes.moves)
  const vpPasses = countPassRows(vpRes.moves)
  const hops = countPlungeAndRapidHops(vpRes.moves)

  console.log(
    `[S5-B variable_pitch] uniformPasses=${uniformPasses} vpPasses=${vpPasses} plunges=${hops.plunges} rapids=${hops.rapids}`,
  )

  assert(
    vpPasses < uniformPasses,
    `expected variable_pitch pass count (${vpPasses}) < uniform worst-case (${uniformPasses})`,
  )
  assert.equal(hops.plunges, 1, `expected strictly 1 opening plunge (0 mid-surface plunges), got ${hops.plunges}`)
  assert.equal(hops.rapids, 2, `expected strictly 2 rapids (opening positioning + final retract, 0 mid-surface rapids), got ${hops.rapids}`)
  assert.equal(vpRes.moves[0]?.kind, 'rapid', 'first move must be opening positioning rapid')
  assert.equal(vpRes.moves[vpRes.moves.length - 1]?.kind, 'rapid', 'last move must be closing retract rapid')

  const ratioBuf = vpRes.ballContactTelemetry?.moveStepoverRatio
  assert(ratioBuf !== undefined, 'variable_pitch must populate ballContactTelemetry.moveStepoverRatio')
  assert.equal(ratioBuf.length, vpRes.moves.length)

  const verified = await verifyAgainstModel({
    project: { ...project, operations: [opVariablePitch] },
    setup: project.setups[0],
    items: [makeReplayItem(project, opVariablePitch, tool, vpRes.moves)],
    detailCells: 320,
  })
  assert.equal(verified.status, 'verified')
  assert.equal(verified.summary.gougeCells, 0, `expected 0 gougeCells on variable_pitch, got ${verified.summary.gougeCells}`)
  assert.equal(
    verified.summary.unintendedLeftoverCells,
    0,
    `expected 0 unintendedLeftoverCells on variable_pitch, got ${verified.summary.unintendedLeftoverCells}`,
  )
})

test('computeOperationToolpath refreshes moveStepoverRatio after optimizeLinearMoves and honors precomputedCurvature', () => {
  const { project, operation } = makeReliefFixture()
  const opLocal: Operation = {
    ...operation,
    finishScallopHeight: H_TARGET,
    finishParallelAdaptiveStyle: 'local_infill',
  }
  const projectWithOp: Project = { ...project, operations: [opLocal] }

  const gridInput = resolveFinishSurfaceCurvatureGrid(projectWithOp, opLocal)
  assert(gridInput !== null, 'resolveFinishSurfaceCurvatureGrid must resolve parallel adaptive grid')
  const precomputedCurvature = buildSurfaceCurvatureField(gridInput.heightMap, gridInput.effectiveTipRadius)

  const directNoPre = generateFinishSurfaceToolpath(projectWithOp, opLocal)
  const directWithPre = generateFinishSurfaceToolpath(projectWithOp, opLocal, undefined, { precomputedCurvature })
  assert.deepEqual(directWithPre.moves, directNoPre.moves, 'precomputedCurvature must match synchronous curvature byte-for-byte')
  assert.deepEqual(
    directWithPre.ballContactTelemetry?.moveStepoverRatio,
    directNoPre.ballContactTelemetry?.moveStepoverRatio,
    'precomputedCurvature moveStepoverRatio must match synchronous build',
  )

  const computed = computeOperationToolpath(projectWithOp, opLocal, { precomputedCurvature })?.result
  assert(computed !== undefined, 'computeOperationToolpath must return result')
  const ratioBuf = computed.ballContactTelemetry?.moveStepoverRatio
  assert(ratioBuf !== undefined, 'computed operation must retain moveStepoverRatio after optimizeLinearMoves')
  assert.equal(ratioBuf.length, computed.moves.length, 'refreshed moveStepoverRatio must match post-optimize moves.length')
})

test('tapered_ball_endmill and rotated pocketAngle honor tipRadius bounds with zero gouges', async () => {
  const { project, operation, tool } = makeReliefFixture({
    type: 'tapered_ball_endmill',
    name: '1/4" Shank 1/16" Tapered Ball',
    diameter: 6.35,
    tipRadius: 0.79375,
    taperAngle: 5,
    cuttingLength: 16,
  })
  const opTapered: Operation = {
    ...operation,
    pocketAngle: 35,
    finishScallopHeight: 0.03,
    finishParallelAdaptiveStyle: 'local_infill',
  }
  const projectTapered: Project = { ...project, operations: [opTapered] }
  const res = generateFinishSurfaceToolpath(projectTapered, opTapered)
  assert(res.moves.length > 0, 'tapered_ball_endmill adaptive parallel must emit moves')
  assert(res.ballContactTelemetry?.moveStepoverRatio !== undefined, 'tapered_ball_endmill must populate moveStepoverRatio')
  assert.equal(res.ballContactTelemetry.moveStepoverRatio.length, res.moves.length)

  const verified = await verifyAgainstModel({
    project: projectTapered,
    setup: projectTapered.setups[0],
    items: [makeReplayItem(projectTapered, opTapered, tool, res.moves)],
    detailCells: 280,
  })
  assert.equal(verified.status, 'verified')
  assert.equal(verified.summary.gougeCells, 0, `expected 0 gougeCells on rotated tapered_ball_endmill, got ${verified.summary.gougeCells}`)
})
