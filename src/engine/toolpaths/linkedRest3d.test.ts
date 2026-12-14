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
 * Tests for 3D linked finish_surface rest chains, effectiveToolTipRadius monotonicity,
 * SurfaceRest3DPlan / autoBlendOverlap, cache invalidation, CAM Plan, and verifyAgainstModel.
 *
 * Run with: npx tsx src/engine/toolpaths/linkedRest3d.test.ts
 */

import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  defaultTool,
  newProject,
  rectProfile,
  type Operation,
  type Project,
  type SketchFeature,
  type Tool,
} from '../../types/project'
import { defaultOperationForTarget } from '../../store/helpers/operationDefaults'
import { useProjectStore } from '../../store/projectStore'
import { materializeCamPlan } from '../../store/helpers/camPlanApply'
import { projectWithFeatures } from '../../test/projectFixtures'
import { effectiveToolTipRadius } from '../../taperedBallGeometry'
import { captureCacheInputs, cacheInputsValid } from '../../app/toolpathGeneration/cacheInputs'
import { isRestSource, linkedSurfaceRestSettings, missingOperationChainPass } from '../operations/operationChains'
import { createCamPlan } from '../operations/camPlan/createCamPlan'
import { BUNDLED_DEFINITIONS } from '../gcode/definitions'
import { runPostProcessor } from '../gcode/postprocessor'
import { createComputePool, type ComputePool } from '../computePool/pool'
import { createNodeComputeWorkerSource, registerNodeKernelModule } from '../computePool/nodeTransport'
import { getRegisteredComputeKernel, type ComputeJob, type ComputeJobResult, type ComputeKernel } from '../computePool/protocol'
import { initMeshSimdWasm } from '../meshSimdWasm'
import { verifyAgainstModel } from '../simulation/modelDeviation'
import type { SimulationReplayItem } from '../simulation/types'
import { generateFinishSurfaceToolpath, generateFinishSurfaceToolpathAsync } from './finishSurface'
import { buildHeightMap } from './finishSurfaceParallel'
import { computeOperationToolpath, computeOperationToolpathAsync } from './generateOperation'
import { normalizeToolForProject } from './geometry'
import { SURFACE_KERNEL_IDS, type SurfaceComputePoolProvider } from './surfaceParallelKernels'
import { computeAutoBlendOverlap, planSurfaceRest3d } from './surfaceRest3d'
import { createSurfaceStockMap } from './surfaceStockMap'
import { clearWorkerGeometryCache, getWorkerGeometryCacheStats, resetWorkerGeometryCacheStats } from './workerGeometryCache'
import type { PocketToolpathResult, ToolpathResult } from './types'

registerNodeKernelModule(new URL('./surfaceParallelKernels.ts', import.meta.url).href)

type Vertex = readonly [number, number, number]

function pushTri(lines: string[], a: Vertex, b: Vertex, c: Vertex): void {
  lines.push('  facet normal 0 0 0', '    outer loop')
  lines.push(`      vertex ${a[0]} ${a[1]} ${a[2]}`)
  lines.push(`      vertex ${b[0]} ${b[1]} ${b[2]}`)
  lines.push(`      vertex ${c[0]} ${c[1]} ${c[2]}`)
  lines.push('    endloop', '  endfacet')
}

/**
 * Watertight manifold relief block [0..36] x [0..36]:
 * - Base slab Z = 0..10
 * - Narrow 45-deg V-groove along Y in [6..30], X in [15..21], dropping from Z=10
 *   to floor [17.2..18.8] at Z=5 so 1/4" flat & 1/4" ball cannot reach Z=5,
 *   while 1/16" 5° tapered ball can!
 */
function groovedReliefStl(): string {
  const lines: string[] = []
  const xs = [0, 15.0, 17.2, 18.8, 21.0, 36]
  const ys = [0, 6.0, 7.5, 28.5, 30.0, 36]
  const zTop = 10.0
  const zGroove = 5.0
  const zBot = 0.0

  const topZ = (ix: number, iy: number): number => {
    const insideX = ix >= 2 && ix <= 3
    const insideY = iy >= 2 && iy <= 3
    return insideX && insideY ? zGroove : zTop
  }

  // Top surface grid (outward normal +Z)
  for (let iy = 0; iy < ys.length - 1; iy += 1) {
    for (let ix = 0; ix < xs.length - 1; ix += 1) {
      const a: Vertex = [xs[ix], ys[iy], topZ(ix, iy)]
      const b: Vertex = [xs[ix + 1], ys[iy], topZ(ix + 1, iy)]
      const c: Vertex = [xs[ix + 1], ys[iy + 1], topZ(ix + 1, iy + 1)]
      const d: Vertex = [xs[ix], ys[iy + 1], topZ(ix, iy + 1)]
      pushTri(lines, a, b, c)
      pushTri(lines, a, c, d)
    }
  }

  // Bottom surface grid (same vertices at Z = zBot, outward normal -Z)
  for (let iy = 0; iy < ys.length - 1; iy += 1) {
    for (let ix = 0; ix < xs.length - 1; ix += 1) {
      const a: Vertex = [xs[ix], ys[iy], zBot]
      const b: Vertex = [xs[ix + 1], ys[iy], zBot]
      const c: Vertex = [xs[ix + 1], ys[iy + 1], zBot]
      const d: Vertex = [xs[ix], ys[iy + 1], zBot]
      pushTri(lines, a, c, b)
      pushTri(lines, a, d, c)
    }
  }

  // Side walls sharing exact grid vertices
  for (let ix = 0; ix < xs.length - 1; ix += 1) {
    // Front y = ys[0] (outward -Y)
    pushTri(lines, [xs[ix], ys[0], zBot], [xs[ix + 1], ys[0], zBot], [xs[ix + 1], ys[0], topZ(ix + 1, 0)])
    pushTri(lines, [xs[ix], ys[0], zBot], [xs[ix + 1], ys[0], topZ(ix + 1, 0)], [xs[ix], ys[0], topZ(ix, 0)])
    // Back y = ys.at(-1) (outward +Y)
    const iyBack = ys.length - 1
    pushTri(lines, [xs[ix + 1], ys[iyBack], zBot], [xs[ix], ys[iyBack], zBot], [xs[ix], ys[iyBack], topZ(ix, iyBack)])
    pushTri(lines, [xs[ix + 1], ys[iyBack], zBot], [xs[ix], ys[iyBack], topZ(ix, iyBack)], [xs[ix + 1], ys[iyBack], topZ(ix + 1, iyBack)])
  }
  for (let iy = 0; iy < ys.length - 1; iy += 1) {
    // Left x = xs[0] (outward -X)
    pushTri(lines, [xs[0], ys[iy + 1], zBot], [xs[0], ys[iy], zBot], [xs[0], ys[iy], topZ(0, iy)])
    pushTri(lines, [xs[0], ys[iy + 1], zBot], [xs[0], ys[iy], topZ(0, iy)], [xs[0], ys[iy + 1], topZ(0, iy + 1)])
    // Right x = xs.at(-1) (outward +X)
    const ixRight = xs.length - 1
    pushTri(lines, [xs[ixRight], ys[iy], zBot], [xs[ixRight], ys[iy + 1], zBot], [xs[ixRight], ys[iy + 1], topZ(ixRight, iy + 1)])
    pushTri(lines, [xs[ixRight], ys[iy], zBot], [xs[ixRight], ys[iy + 1], topZ(ixRight, iy + 1)], [xs[ixRight], ys[iy], topZ(ixRight, iy)])
  }

  const stl = ['solid grooved_relief', ...lines, 'endsolid grooved_relief'].join('\n')
  return `data:model/stl;base64,${Buffer.from(stl, 'utf8').toString('base64')}`
}

function makeReliefFixture(): {
  project: Project
  modelId: string
  flatQuarterId: string
  ballQuarterId: string
  ballEighthId: string
  ballSixteenthId: string
  taperedSixteenthId: string
} {
  const base = newProject('3D Rest Fixture', 'mm')
  const flatQuarter: Tool = {
    ...defaultTool('mm', 1),
    id: 'flat-quarter',
    name: '1/4" Flat',
    type: 'flat_endmill',
    diameter: 6.35,
    maxCutDepth: 20,
    defaultStepdown: 2.5,
    defaultStepover: 0.4,
  }
  const ballQuarter: Tool = {
    ...defaultTool('mm', 2),
    id: 'ball-quarter',
    name: '1/4" Ball',
    type: 'ball_endmill',
    diameter: 6.35,
    maxCutDepth: 20,
    defaultStepdown: 1.0,
    defaultStepover: 0.15,
  }
  const ballEighth: Tool = {
    ...defaultTool('mm', 3),
    id: 'ball-eighth',
    name: '1/8" Ball',
    type: 'ball_endmill',
    diameter: 3.175,
    maxCutDepth: 20,
    defaultStepdown: 0.8,
    defaultStepover: 0.15,
  }
  const ballSixteenth: Tool = {
    ...defaultTool('mm', 4),
    id: 'ball-sixteenth',
    name: '1/16" Ball',
    type: 'ball_endmill',
    diameter: 1.5875,
    maxCutDepth: 20,
    defaultStepdown: 0.5,
    defaultStepover: 0.15,
  }
  const taperedSixteenth: Tool = {
    ...defaultTool('mm', 5),
    id: 'tapered-sixteenth',
    name: '1/16" 5deg Tapered Ball',
    type: 'tapered_ball_endmill',
    diameter: 6.35,
    tipRadius: 0.79375,
    taperAngle: 5,
    cuttingLength: 15,
    maxCutDepth: 20,
    defaultStepdown: 1.0,
    defaultStepover: 0.15,
  }

  const meshDataUrl = groovedReliefStl()
  const modelId = 'relief-model'
  const modelFeature: SketchFeature = {
    id: modelId,
    name: 'Relief',
    kind: 'stl',
    folderId: null,
    operation: 'model',
    z_top: 10,
    z_bottom: 0,
    visible: true,
    locked: false,
    sketch: {
      profile: rectProfile(0, 0, 36, 36),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
    stl: {
      format: 'stl',
      fileData: meshDataUrl,
      scale: 1,
      axisSwap: 'none',
      silhouettePaths: [[
        { x: 0, y: 0 },
        { x: 36, y: 0 },
        { x: 36, y: 36 },
        { x: 0, y: 36 },
      ]],
    },
  }

  const project = projectWithFeatures({
    ...base,
    stock: { ...base.stock, shape: 'block', profile: rectProfile(0, 0, 36, 36), thickness: 10 },
    tools: [flatQuarter, ballQuarter, ballEighth, ballSixteenth, taperedSixteenth],
  }, [modelFeature])

  return {
    project,
    modelId,
    flatQuarterId: flatQuarter.id,
    ballQuarterId: ballQuarter.id,
    ballEighthId: ballEighth.id,
    ballSixteenthId: ballSixteenth.id,
    taperedSixteenthId: taperedSixteenth.id,
  }
}

function cutLength(result: ToolpathResult): number {
  let len = 0
  for (const move of result.moves) {
    if (move.kind !== 'cut') continue
    len += Math.hypot(move.to.x - move.from.x, move.to.y - move.from.y, move.to.z - move.from.z)
  }
  return len
}

test('operationChains admits finish_surface, linkedSurfaceRestSettings preserves child strategy/scallop/feeds, and store creates rest pass', () => {
  const { project, modelId, ballQuarterId, taperedSixteenthId } = makeReliefFixture()
  const target = { source: 'features' as const, featureIds: [modelId] }
  const rootFinish: Operation = {
    ...defaultOperationForTarget(project, 'finish_surface', 'finish', target, 0),
    id: 'op-finish-root',
    name: 'Finish Root',
    toolRef: ballQuarterId,
    pocketPattern: 'parallel',
    pocketAngle: 0,
    stockToLeaveAxial: 0.2,
    stockToLeaveRadial: 0.15,
    finishScallopHeight: 0.02,
  }
  assert.equal(isRestSource(rootFinish), true)

  useProjectStore.setState({
    project: { ...project, operations: [rootFinish] },
    history: { past: [], future: [], transactionStart: null },
  })
  const created = useProjectStore.getState().createRestOperation(rootFinish.id)
  assert.ok(created.operationId)
  useProjectStore.getState().updateOperation(created.operationId, {
    toolRef: taperedSixteenthId,
    pocketPattern: 'constant_scallop',
    finishScallopHeight: 0.008,
    stepdown: 0.4,
    feed: 950,
    stockToLeaveAxial: 0.05,
    stockToLeaveRadial: 0.05,
  })
  const after = useProjectStore.getState().project
  const restOp = after.operations.find((op) => op.id === created.operationId)!
  assert.equal(restOp.chainLink?.rootId, rootFinish.id)
  assert.equal(restOp.chainLink?.role, 'rest')
  assert.equal(restOp.pass, 'finish')

  const resolved = linkedSurfaceRestSettings(rootFinish, restOp)
  assert.equal(resolved.pocketPattern, 'constant_scallop')
  assert.equal(resolved.finishScallopHeight, 0.008)
  assert.equal(resolved.stepdown, 0.4)
  assert.equal(resolved.toolRef, taperedSixteenthId)
  assert.equal(resolved.feed, 950)
  assert.deepEqual(resolved.target, rootFinish.target)
  assert.equal(resolved.stockToLeaveAxial, 0.2)
  assert.equal(resolved.stockToLeaveRadial, 0.15)

  assert.equal(missingOperationChainPass(after.operations, new Set([restOp.id]), restOp)?.id, rootFinish.id)
  assert.equal(missingOperationChainPass(after.operations, new Set([rootFinish.id, restOp.id]), restOp), undefined)
})

test('restChainSmallerTool compares effectiveToolTipRadius so 1/4"-shank 1/16" tapered ball chains after 1/8" ball', () => {
  const { project, modelId, ballEighthId, ballSixteenthId, taperedSixteenthId } = makeReliefFixture()
  const target = { source: 'features' as const, featureIds: [modelId] }
  const eighthTool = normalizeToolForProject(project.tools.find((t) => t.id === ballEighthId)!, project)
  const taperedTool = normalizeToolForProject(project.tools.find((t) => t.id === taperedSixteenthId)!, project)

  // Mutation proof: naive tool.radius fails because shank radius 3.175 >= 1.5875.
  assert.ok(taperedTool.radius >= eighthTool.radius, 'naive shank radius check would reject this pair')
  assert.ok(effectiveToolTipRadius(taperedTool) < effectiveToolTipRadius(eighthTool), 'effective tip radius is strictly smaller')

  const rootEighth: Operation = {
    ...defaultOperationForTarget(project, 'finish_surface', 'finish', target, 0),
    id: 'root-eighth',
    name: '1/8 Ball Root',
    toolRef: ballEighthId,
    pocketPattern: 'parallel',
    finishScallopHeight: undefined,
    stepover: 0.25,
  }
  const restTapered: Operation = {
    ...rootEighth,
    id: 'rest-tapered',
    name: '1/16 Tapered Rest',
    toolRef: taperedSixteenthId,
    chainLink: { rootId: rootEighth.id, role: 'rest' },
  }
  const validProject: Project = { ...project, operations: [rootEighth, restTapered] }
  const validRes = computeOperationToolpath(validProject, restTapered)?.result
  assert.ok(validRes)
  assert.equal(validRes.warnings.some((w) => w.code === 'restChainSmallerTool'), false)
  assert.ok(validRes.moves.some((m) => m.kind === 'cut'), 'tapered ball chains after 1/8 ball and emits rest cuts')

  // Equal tip radius (1/16" ball -> 1/4"-shank 1/16" tapered ball) must fail with restChainSmallerTool.
  const rootSixteenth: Operation = { ...rootEighth, id: 'root-sixteenth', toolRef: ballSixteenthId }
  const equalTipRest: Operation = { ...restTapered, chainLink: { rootId: rootSixteenth.id, role: 'rest' } }
  const equalProject: Project = { ...project, operations: [rootSixteenth, equalTipRest] }
  const equalRes = computeOperationToolpath(equalProject, equalTipRest)?.result
  assert.equal(equalRes?.warnings[0]?.code, 'restChainSmallerTool')

  // Larger tip radius (1/16" tapered ball -> 1/8" ball) must fail with restChainSmallerTool.
  const rootTapered: Operation = { ...rootEighth, id: 'root-tapered', toolRef: taperedSixteenthId }
  const largerTipRest: Operation = { ...restTapered, toolRef: ballEighthId, chainLink: { rootId: rootTapered.id, role: 'rest' } }
  const largerProject: Project = { ...project, operations: [rootTapered, largerTipRest] }
  const largerRes = computeOperationToolpath(largerProject, largerTipRest)?.result
  assert.equal(largerRes?.warnings[0]?.code, 'restChainSmallerTool')
})

test('computeAutoBlendOverlap and planSurfaceRest3d enforce closed-form overlap, 1-cell opening, and domain clipping', () => {
  const mmMetrics = computeAutoBlendOverlap({
    prevTipRadius: 3.175,
    detailTipRadius: 0.79375,
    detailMaxStepover: 0.4,
    effectiveScallopHeight: 0.01,
    cellSize: 0.25,
    units: 'mm',
  })
  assert.ok(Math.abs(mmMetrics.restMinResidual - 0.05) < 1e-9)
  assert.ok(Math.abs(mmMetrics.wedgeWidth - Math.sqrt(2 * 3.175 * 0.05)) < 1e-9)
  assert.ok(Math.abs(mmMetrics.autoBlendOverlap - 1.5 * 0.79375) < 1e-9)

  const inchMetrics = computeAutoBlendOverlap({
    prevTipRadius: 0.125,
    detailTipRadius: 0.03125,
    detailMaxStepover: 0.015,
    effectiveScallopHeight: 0.0004,
    cellSize: 0.01,
    units: 'inch',
  })
  assert.ok(Math.abs(inchMetrics.restMinResidual - 0.05 / 25.4) < 1e-9)
  assert.ok(inchMetrics.autoBlendOverlap >= 2 * 0.01 - 1e-9 && inchMetrics.autoBlendOverlap <= 0.125 + 1e-9)

  // Verify 1-cell opening drops isolated 1-cell speck while retaining a >=3x3 patch.
  const heightMap = buildHeightMap(
    new Float32Array([0, 0, 0, 20, 0, 0, 20, 20, 0, 0, 20, 0]),
    new Uint32Array([0, 1, 2, 0, 2, 3]),
    { minX: 0, maxX: 20, minY: 0, maxY: 20 },
    0.5,
  )
  const stockMap = createSurfaceStockMap({
    width: heightMap.width,
    height: heightMap.height,
    minX: heightMap.originX,
    minY: heightMap.originY,
    cellSize: heightMap.cellSize,
    initialStockZ: 5,
  })
  // Isolated 1-cell speck at (2, 2) -> eroded away.
  stockMap.stockZ[2 * heightMap.width + 2] = 7.0
  // Real 4x4 plug at rows 20..23, cols 20..23.
  for (let r = 20; r <= 23; r += 1) {
    for (let c = 20; c <= 23; c += 1) {
      stockMap.stockZ[r * heightMap.width + c] = 7.0
    }
  }

  const base = newProject('Rest3d', 'mm')
  const tool = normalizeToolForProject({
    ...defaultTool('mm', 1),
    type: 'tapered_ball_endmill',
    diameter: 6.35,
    tipRadius: 0.79375,
    taperAngle: 5,
    cuttingLength: 10,
  }, base)
  const op: Operation = {
    ...defaultOperationForTarget(base, 'finish_surface', 'finish', { source: 'stock' }, 0),
    stepover: 0.2,
    finishScallopHeight: 0.01,
  }
  const domain = [[{ X: 0, Y: 0 }, { X: 200000, Y: 0 }, { X: 200000, Y: 200000 }, { X: 0, Y: 200000 }]]
  const plan = planSurfaceRest3d({
    heightMap,
    stockMap,
    detailTool: tool,
    prevToolTipRadius: 3.175,
    operation: op,
    units: 'mm',
    machinableDomain: domain,
    finalCutZAt: () => 5.0,
  })
  assert.equal(plan.peelPassCount, 1)
  assert.ok(Math.abs(plan.maxResidualDepth - 2.0) < 1e-4)
  assert.ok(plan.restRegions.length >= 1)
  // Isolated speck near (1, 1) must not appear in restRegions.
  const hasSpeckRegion = plan.restRegions.some((loop) => loop.some((pt) => pt.x < 3 && pt.y < 3))
  assert.equal(hasSpeckRegion, false)
})

test('end-to-end 3-tool chain (1/4 Flat Rough -> 1/4 Ball Finish -> 1/16 Tapered Ball Rest) skips flat deck and passes verifyAgainstModel', async () => {
  const { project, modelId, flatQuarterId, ballQuarterId, taperedSixteenthId } = makeReliefFixture()
  const target = { source: 'features' as const, featureIds: [modelId] }

  const rough: Operation = {
    ...defaultOperationForTarget(project, 'rough_surface', 'rough', target, 0),
    id: 'op-rough',
    name: '1/4 Flat Rough',
    toolRef: flatQuarterId,
    stepdown: 2.0,
    stepover: 0.4,
    stockToLeaveAxial: 0.3,
    stockToLeaveRadial: 0.3,
  }
  const rootFinish: Operation = {
    ...defaultOperationForTarget(project, 'finish_surface', 'finish', target, 1),
    id: 'op-finish-root',
    name: '1/4 Ball Finish',
    toolRef: ballQuarterId,
    pocketPattern: 'parallel',
    pocketAngle: 0,
    stepover: 0.12,
    finishScallopHeight: undefined,
    stockToLeaveAxial: 0,
    stockToLeaveRadial: 0,
  }
  const restFinish: Operation = {
    ...defaultOperationForTarget(project, 'finish_surface', 'finish', target, 2),
    id: 'op-finish-rest',
    name: '1/16 Tapered Rest',
    toolRef: taperedSixteenthId,
    pocketPattern: 'parallel',
    pocketAngle: 0,
    stepover: 0.15,
    finishScallopHeight: undefined,
    stockToLeaveAxial: 0,
    stockToLeaveRadial: 0,
    chainLink: { rootId: rootFinish.id, role: 'rest' },
  }
  const unchainedSmall: Operation = { ...restFinish, id: 'op-unchained', chainLink: undefined }

  const fullProject: Project = { ...project, operations: [rough, rootFinish, restFinish] }
  const roughRes = computeOperationToolpath(fullProject, rough)?.result
  const rootRes = computeOperationToolpath(fullProject, rootFinish)?.result
  const restRes = computeOperationToolpath(fullProject, restFinish)?.result
  const fullSmallRes = computeOperationToolpath({ ...project, operations: [unchainedSmall] }, unchainedSmall)?.result

  assert.ok(roughRes && rootRes && restRes && fullSmallRes)
  assert.ok(restRes.generatedRestRegions && restRes.generatedRestRegions.length > 0, 'generatedRestRegions populated for UI preview')
  assert.ok(restRes.moves.some((m) => m.kind === 'cut'), 'rest pass emits cutting moves')

  const restLen = cutLength(restRes)
  const fullLen = cutLength(fullSmallRes)
  assert.ok(restLen < fullLen * 0.5, `rest cut length (${restLen.toFixed(1)}) skips >50% of full relief (${fullLen.toFixed(1)})`)

  // Verify before rest vs after rest via verifyAgainstModel.
  const toItem = (op: Operation, toolpath: ToolpathResult): SimulationReplayItem => {
    const t = normalizeToolForProject(fullProject.tools.find((c) => c.id === op.toolRef)!, fullProject)
    return {
      operationId: op.id,
      operationName: op.name,
      toolRef: op.toolRef,
      toolType: t.type,
      toolRadius: t.radius,
      vBitAngle: t.vBitAngle,
      taperedBall: t.taperedBall ?? undefined,
      toolpath,
    }
  }

  const beforeVerify = await verifyAgainstModel({
    project: fullProject,
    setup: fullProject.setups[0],
    items: [toItem(rough, roughRes), toItem(rootFinish, rootRes)],
    detailCells: 220,
  })
  assert.equal(beforeVerify.status, 'verified')
  assert.ok(beforeVerify.summary.unintendedLeftoverCells > 0, '1/4 ball leaves unintended leftover in narrow groove')

  const afterVerify = await verifyAgainstModel({
    project: fullProject,
    setup: fullProject.setups[0],
    items: [toItem(rough, roughRes), toItem(rootFinish, rootRes), toItem(restFinish, restRes)],
    detailCells: 220,
  })
  const unchainedVerify = await verifyAgainstModel({
    project: { ...project, operations: [unchainedSmall] },
    setup: project.setups[0],
    items: [toItem(unchainedSmall, fullSmallRes)],
    detailCells: 220,
  })
  assert.equal(afterVerify.status, 'verified')
  assert.equal(unchainedVerify.status, 'verified')
  assert.equal(afterVerify.summary.gougeCells, 0, '3-tool rest chain produces zero gouges')
  assert.ok(
    afterVerify.summary.unintendedLeftoverCells <= unchainedVerify.summary.unintendedLeftoverCells,
    `3-tool rest chain matches unchained 1/16" coverage (before=${beforeVerify.summary.unintendedLeftoverCells}, after=${afterVerify.summary.unintendedLeftoverCells}, unchained=${unchainedVerify.summary.unintendedLeftoverCells})`,
  )
  assert.ok(
    afterVerify.summary.unintendedLeftoverCells < beforeVerify.summary.unintendedLeftoverCells * 0.25,
    `3-tool rest chain reduces unintended leftover by >75% (before=${beforeVerify.summary.unintendedLeftoverCells}, after=${afterVerify.summary.unintendedLeftoverCells})`,
  )

  // Also test Constant Scallop and Waterline strategies on the linked rest pass.
  for (const strategy of ['constant_scallop', 'waterline'] as const) {
    const stratOp: Operation = {
      ...restFinish,
      pocketPattern: strategy,
      stepdown: 0.5,
    }
    const stratProject: Project = { ...project, operations: [rough, rootFinish, stratOp] }
    const stratRes = computeOperationToolpath(stratProject, stratOp)?.result
    assert.ok(stratRes)
    assert.ok(stratRes.moves.some((m) => m.kind === 'cut'), `${strategy} rest pass emits cuts`)
    assert.ok(stratRes.generatedRestRegions && stratRes.generatedRestRegions.length > 0, `${strategy} populates generatedRestRegions`)
    assert.ok(cutLength(stratRes) < fullLen, `${strategy} rest skips flat area`)
  }

  // Verify postprocessor handles finish_surface rest chains cleanly.
  const def = BUNDLED_DEFINITIONS.find((d) => d.id === 'linuxcnc')!
  const rows = [rough, rootFinish, restFinish].map((op, i) => ({
    operation: op,
    tool: normalizeToolForProject(fullProject.tools.find((t) => t.id === op.toolRef)!, fullProject),
    toolpath: [roughRes, rootRes, restRes][i],
  }))
  const posted = runPostProcessor({
    project: fullProject,
    definition: def,
    operations: rows,
    options: { emitToolChanges: true, emitCoolant: false },
  })
  assert.equal(posted.stats.operationCount, 3)
  assert.ok(posted.gcode.includes(restFinish.name))

  const separateRest = runPostProcessor({
    project: fullProject,
    definition: def,
    operations: [rows[2]],
    options: { emitToolChanges: true, emitCoolant: false },
  })
  assert.equal(separateRest.stats.operationCount, 1)
  assert.ok(separateRest.gcode.includes(`1. ${rootFinish.name} [run before this file]`))
  assert.ok(separateRest.gcode.includes(`2. ${restFinish.name} [in this file]`))

  const reordered = runPostProcessor({
    project: fullProject,
    definition: def,
    operations: [rows[2], rows[1]],
    options: { emitToolChanges: true, emitCoolant: false },
  })
  assert.equal(reordered.gcode, '')
  assert.ok(reordered.warnings.some((w) => w.code === 'restChainMissingPrerequisite'))
})

test('cacheInputs tracks preceding rough_surface / surface_clean alongside operationChainPrefix', () => {
  const { project, modelId, flatQuarterId, ballQuarterId, taperedSixteenthId } = makeReliefFixture()
  const target = { source: 'features' as const, featureIds: [modelId] }
  const rough: Operation = {
    ...defaultOperationForTarget(project, 'rough_surface', 'rough', target, 0),
    id: 'op-rough',
    toolRef: flatQuarterId,
    stepdown: 2,
    stockToLeaveAxial: 0.3,
    stockToLeaveRadial: 0.3,
  }
  const rootFinish: Operation = {
    ...defaultOperationForTarget(project, 'finish_surface', 'finish', target, 1),
    id: 'op-finish-root',
    toolRef: ballQuarterId,
    pocketPattern: 'parallel',
  }
  const restFinish: Operation = {
    ...rootFinish,
    id: 'op-finish-rest',
    toolRef: taperedSixteenthId,
    chainLink: { rootId: rootFinish.id, role: 'rest' },
  }
  const baseProject: Project = { ...project, operations: [rough, rootFinish, restFinish] }
  const inputs = captureCacheInputs(baseProject, restFinish)
  assert.equal(cacheInputsValid(inputs, restFinish, baseProject), true)

  // Display-only change on rough_surface keeps cache valid.
  const displayEdited: Project = {
    ...baseProject,
    operations: [{ ...rough, showToolpath: false, name: 'Renamed Rough' }, rootFinish, restFinish],
  }
  assert.equal(cacheInputsValid(inputs, restFinish, displayEdited), true)

  // Geometry change on rough_surface (stepdown / disabled / removed) invalidates cache.
  const stepdownEdited: Project = {
    ...baseProject,
    operations: [{ ...rough, stepdown: 1.0 }, rootFinish, restFinish],
  }
  assert.equal(cacheInputsValid(inputs, restFinish, stepdownEdited), false)

  const disabledRough: Project = {
    ...baseProject,
    operations: [{ ...rough, enabled: false }, rootFinish, restFinish],
  }
  assert.equal(cacheInputsValid(inputs, restFinish, disabledRough), false)
})

test('createCamPlan proposes and materializeCamPlan validates linked finish_surface rest pass', () => {
  const { project, ballSixteenthId: _drop, ballEighthId: _drop2, ...rest } = makeReliefFixture()
  void _drop
  void _drop2
  // Keep 1/4" flat, 1/4" ball, and 1/16" 5deg tapered ball so CAM Plan selects 1/4" ball finish + 1/16" tapered ball rest.
  const planProject: Project = {
    ...project,
    tools: project.tools.filter((t) =>
      t.id === rest.flatQuarterId || t.id === rest.ballQuarterId || t.id === rest.taperedSixteenthId),
  }
  const plan = createCamPlan(planProject, [])
  const finishDraft = plan.operations.find((d) => d.operation.kind === 'finish_surface' && !d.chain)
  const restDraft = plan.operations.find((d) => d.operation.kind === 'finish_surface' && d.chain?.role === 'rest')
  assert.ok(finishDraft && restDraft, 'CAM Plan proposes linked finish_surface rest pass')
  assert.equal(restDraft.chain?.rootKey, finishDraft.key)
  assert.equal(restDraft.operation.toolRef, rest.taperedSixteenthId)

  const materialized = materializeCamPlan(planProject, plan)
  assert.equal(materialized.ok, true)
  if (!materialized.ok) return
  const materializedRest = materialized.project.operations.find((op) => op.kind === 'finish_surface' && op.chainLink?.role === 'rest')
  assert.ok(materializedRest)
  const res = computeOperationToolpath(materialized.project, materializedRest)?.result
  assert.ok(res?.moves.some((m) => m.kind === 'cut'))
})

test('generateFinishSurfaceToolpathAsync multi-pass 3D rest peel matches sync pt.z, stepLevels, and move count with 0 coordinator buildExactCutterSupport calls', async () => {
  await initMeshSimdWasm()
  const { project, modelId, ballQuarterId, ballSixteenthId, taperedSixteenthId } = makeReliefFixture()
  const target = { source: 'features' as const, featureIds: [modelId] }

  const rootFinish: Operation = {
    ...defaultOperationForTarget(project, 'finish_surface', 'finish', target, 0),
    id: 'op-root-async-peel',
    name: '1/4 Ball Root',
    toolRef: ballQuarterId,
    pocketPattern: 'parallel',
    pocketAngle: 0,
    stepover: 0.12,
    finishScallopHeight: undefined,
    stockToLeaveAxial: 0,
    stockToLeaveRadial: 0,
  }
  const restWaterlineBall: Operation = {
    ...defaultOperationForTarget(project, 'finish_surface', 'finish', target, 1),
    id: 'op-rest-wl-ball',
    name: '1/16 Ball Waterline Rest Peel',
    toolRef: ballSixteenthId,
    pocketPattern: 'waterline',
    stepdown: 0.6,
    stepover: 0.2,
    finishScallopHeight: undefined,
    stockToLeaveAxial: 0,
    stockToLeaveRadial: 0,
    debugToolpath: true,
    chainLink: { rootId: rootFinish.id, role: 'rest' },
  }
  const restParallelTapered: Operation = {
    ...restWaterlineBall,
    id: 'op-rest-par-tapered',
    name: '1/16 Tapered Parallel Rest Peel',
    toolRef: taperedSixteenthId,
    pocketPattern: 'parallel',
    stepdown: 0.6,
    stepover: 0.2,
  }

  const fullProject: Project = { ...project, operations: [rootFinish, restWaterlineBall, restParallelTapered] }
  const rootRes = computeOperationToolpath(fullProject, rootFinish)?.result
  assert.ok(rootRes)
  const normBall = normalizeToolForProject(project.tools.find((t) => t.id === ballQuarterId)!, fullProject)
  const priorPasses = [{ tool: normBall, moves: rootRes.moves }]

  const source = createNodeComputeWorkerSource({ availableParallelism: 6 })
  const pools = new Map<string, ComputePool<unknown, unknown, unknown>>()
  const provider: SurfaceComputePoolProvider = {
    async runKernelBatch<TSetup, TJob, TResult>(
      kernelId: string,
      setup: TSetup,
      jobs: readonly ComputeJob<TJob>[],
      batchOptions?: { readonly contextKey?: string; readonly signal?: AbortSignal },
    ): Promise<readonly ComputeJobResult<TResult>[] | null> {
      const kernel = getRegisteredComputeKernel(kernelId) as ComputeKernel<unknown, unknown, unknown> | undefined
      if (!kernel) return null
      let pool = pools.get(kernelId)
      if (!pool) {
        pool = createComputePool(kernel, source, { maxWorkers: 4 })
        pools.set(kernelId, pool)
      }
      return await pool.runBatch(jobs as readonly ComputeJob<unknown>[], {
        setup,
        contextKey: batchOptions?.contextKey,
        signal: batchOptions?.signal,
      }) as readonly ComputeJobResult<TResult>[]
    },
  }

  try {
    // 1. Waterline + ball_endmill rest peel: zero coordinator buildExactCutterSupport calls across the entire pipeline.
    clearWorkerGeometryCache()
    resetWorkerGeometryCacheStats()

    const asyncWl = await generateFinishSurfaceToolpathAsync(
      fullProject,
      restWaterlineBall,
      { priorPasses, previousPass: { operation: rootFinish, tool: normBall } },
      { surfaceBatchPool: provider, contextKey: 'm1-e2e-wl' },
    )
    assert.ok(asyncWl.moves.some((m) => m.kind === 'cut' && m.source?.startsWith('rest3dPeel:layer_')), 'expected peel layers on waterline rest')
    const peelPoolStats = pools.get(SURFACE_KERNEL_IDS.restPeelScanlines)?.stats()
    assert.ok(peelPoolStats && peelPoolStats.installs === 1, `expected 1 warm restPeelScanlines install, got ${peelPoolStats?.installs}`)

    // Running sync immediately after asyncWl hits heightMap & waterline slice caches, so the only
    // new workerGeometryCache miss is sync's own eager buildExactCutterSupport call (proving asyncWl made 0).
    resetWorkerGeometryCacheStats()
    const syncWl = generateFinishSurfaceToolpath(
      fullProject,
      restWaterlineBall,
      { priorPasses, previousPass: { operation: rootFinish, tool: normBall } },
    )
    const syncWlCacheStats = getWorkerGeometryCacheStats()
    assert.equal(
      syncWlCacheStats.misses,
      1,
      `expected sync waterline rest to incur the sole buildExactCutterSupport cache miss (proving async made 0), got ${syncWlCacheStats.misses}`,
    )

    assert.equal(asyncWl.moves.length, syncWl.moves.length, 'waterline rest move count mismatch')
    for (let i = 0; i < syncWl.moves.length; i += 1) {
      const a = asyncWl.moves[i]
      const s = syncWl.moves[i]
      assert.equal(a.kind, s.kind, `wl move[${i}] kind mismatch`)
      assert.equal(a.from.x, s.from.x, `wl move[${i}].from.x mismatch`)
      assert.equal(a.from.y, s.from.y, `wl move[${i}].from.y mismatch`)
      assert.equal(a.from.z, s.from.z, `wl move[${i}].from.z mismatch`)
      assert.equal(a.to.x, s.to.x, `wl move[${i}].to.x mismatch`)
      assert.equal(a.to.y, s.to.y, `wl move[${i}].to.y mismatch`)
      assert.equal(a.to.z, s.to.z, `wl move[${i}].to.z mismatch`)
    }
    assert.deepEqual(asyncWl.stepLevels, syncWl.stepLevels, 'waterline rest stepLevels mismatch')

    // 2. Parallel + tapered_ball_endmill rest peel parity.
    const syncPar = generateFinishSurfaceToolpath(
      fullProject,
      restParallelTapered,
      { priorPasses, previousPass: { operation: rootFinish, tool: normBall } },
    )
    const asyncPar = await generateFinishSurfaceToolpathAsync(
      fullProject,
      restParallelTapered,
      { priorPasses, previousPass: { operation: rootFinish, tool: normBall } },
      { surfaceBatchPool: provider, contextKey: 'm1-e2e-par' },
    )
    assert.equal(asyncPar.moves.length, syncPar.moves.length, 'parallel rest move count mismatch')
    for (let i = 0; i < syncPar.moves.length; i += 1) {
      const a = asyncPar.moves[i]
      const s = syncPar.moves[i]
      assert.equal(a.kind, s.kind, `par move[${i}] kind mismatch`)
      assert.equal(a.from.z, s.from.z, `par move[${i}].from.z mismatch`)
      assert.equal(a.to.z, s.to.z, `par move[${i}].to.z mismatch`)
    }
    assert.deepEqual(asyncPar.stepLevels, syncPar.stepLevels, 'parallel rest stepLevels mismatch')
  } finally {
    for (const pool of pools.values()) {
      await pool.dispose()
    }
  }
})

test('computeOperationToolpathAsync with shared caller contextKey isolates opRoot (12mm Ball) vs opRest (1.5mm Ball) across ballContact, stockMap, restPlanDrops, and restPeelScanlines', async () => {
  await initMeshSimdWasm()
  const base = newProject('SharedContextKeyRest3d', 'mm')
  const ball12: Tool = {
    ...defaultTool('mm', 1),
    id: 'ball-12',
    name: '12mm Ball',
    type: 'ball_endmill',
    diameter: 12,
    maxCutDepth: 25,
    defaultStepdown: 2.0,
    defaultStepover: 0.25,
  }
  const ball15: Tool = {
    ...defaultTool('mm', 2),
    id: 'ball-1_5',
    name: '1.5mm Ball',
    type: 'ball_endmill',
    diameter: 1.5,
    maxCutDepth: 25,
    defaultStepdown: 0.7,
    defaultStepover: 0.25,
  }

  // Watertight relief [0..36]x[0..36] at Z=10 with a 9mm-wide flat-bottomed groove [13.5..22.5]x[6..30] at Z=5:
  // 12mm Ball rides high on the groove walls while 1.5mm Ball peels and finishes the flat groove floor,
  // producing deadTipDistanceRatio > 0.25 (finishBitFitDeadTipRubbing).
  const lines: string[] = []
  const xs = [0, 12.0, 13.5, 22.5, 24.0, 36]
  const ys = [0, 6.0, 7.5, 28.5, 30.0, 36]
  const topZ = (ix: number, iy: number): number => (ix >= 2 && ix <= 3 && iy >= 2 && iy <= 3 ? 5.0 : 10.0)
  for (let iy = 0; iy < ys.length - 1; iy += 1) {
    for (let ix = 0; ix < xs.length - 1; ix += 1) {
      const a: Vertex = [xs[ix], ys[iy], topZ(ix, iy)]
      const b: Vertex = [xs[ix + 1], ys[iy], topZ(ix + 1, iy)]
      const c: Vertex = [xs[ix + 1], ys[iy + 1], topZ(ix + 1, iy + 1)]
      const d: Vertex = [xs[ix], ys[iy + 1], topZ(ix, iy + 1)]
      pushTri(lines, a, b, c)
      pushTri(lines, a, c, d)
      const ab: Vertex = [xs[ix], ys[iy], 0]
      const bb: Vertex = [xs[ix + 1], ys[iy], 0]
      const cb: Vertex = [xs[ix + 1], ys[iy + 1], 0]
      const db: Vertex = [xs[ix], ys[iy + 1], 0]
      pushTri(lines, ab, cb, bb)
      pushTri(lines, ab, db, cb)
    }
  }
  const meshUrl = `data:model/stl;base64,${Buffer.from(['solid canyon', ...lines, 'endsolid canyon'].join('\n'), 'utf8').toString('base64')}`
  const modelFeature: SketchFeature = {
    id: 'canyon-model',
    name: 'Canyon Relief',
    kind: 'stl',
    folderId: null,
    operation: 'model',
    z_top: 10,
    z_bottom: 0,
    visible: true,
    locked: false,
    sketch: {
      profile: rectProfile(0, 0, 36, 36),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
    stl: {
      format: 'stl',
      fileData: meshUrl,
      scale: 1,
      axisSwap: 'none',
      silhouettePaths: [[{ x: 0, y: 0 }, { x: 36, y: 0 }, { x: 36, y: 36 }, { x: 0, y: 36 }]],
    },
  }
  const projBase = projectWithFeatures({
    ...base,
    stock: { ...base.stock, shape: 'block', profile: rectProfile(0, 0, 36, 36), thickness: 10 },
    tools: [ball12, ball15],
  }, [modelFeature])
  const target = { source: 'features' as const, featureIds: ['canyon-model'] }
  const opRoot: Operation = {
    ...defaultOperationForTarget(projBase, 'finish_surface', 'finish', target, 0),
    id: 'op-root-12mm',
    name: '12mm Ball Root',
    toolRef: ball12.id,
    pocketPattern: 'parallel',
    pocketAngle: 0,
    stepover: 0.08,
    finishScallopHeight: undefined,
    stockToLeaveAxial: 0,
    stockToLeaveRadial: 0,
  }
  const opRest: Operation = {
    ...defaultOperationForTarget(projBase, 'finish_surface', 'finish', target, 1),
    id: 'op-rest-1_5mm',
    name: '1.5mm Ball Rest',
    toolRef: ball15.id,
    pocketPattern: 'parallel',
    pocketAngle: 0,
    stepdown: 0.7,
    stepover: 0.25,
    finishScallopHeight: undefined,
    stockToLeaveAxial: 0,
    stockToLeaveRadial: 0,
    chainLink: { rootId: opRoot.id, role: 'rest' },
  }
  const fullProject: Project = { ...projBase, operations: [opRoot, opRest] }

  const syncRoot = computeOperationToolpath(fullProject, opRoot)?.result as PocketToolpathResult | undefined
  const syncRest = computeOperationToolpath(fullProject, opRest)?.result as PocketToolpathResult | undefined
  assert.ok(syncRoot && syncRest)
  assert.ok(syncRoot.moves.length >= 128, `expected >= 128 root moves to exercise ballContactChunks pool, got ${syncRoot.moves.length}`)
  assert.ok(syncRest.moves.length >= 128, `expected >= 128 rest moves to exercise ballContactChunks pool, got ${syncRest.moves.length}`)
  assert.ok(syncRest.ballContactTelemetry, 'expected ballContactTelemetry on syncRest')
  assert.ok(
    syncRest.ballContactTelemetry.deadTipDistanceRatio > 0.25,
    `expected deadTipDistanceRatio > 0.25 on 1.5mm Ball rest floor, got ${syncRest.ballContactTelemetry.deadTipDistanceRatio}`,
  )
  assert.ok(
    syncRest.warnings.some((w) => w.code === 'finishBitFitDeadTipRubbing'),
    'expected finishBitFitDeadTipRubbing warning on syncRest',
  )

  const source = createNodeComputeWorkerSource({ availableParallelism: 6 })
  const pools = new Map<string, ComputePool<unknown, unknown, unknown>>()
  const kernelBatches = new Map<string, number>()
  const provider: SurfaceComputePoolProvider = {
    async runKernelBatch<TSetup, TJob, TResult>(
      kernelId: string,
      setup: TSetup,
      jobs: readonly ComputeJob<TJob>[],
      batchOptions?: { readonly contextKey?: string; readonly signal?: AbortSignal },
    ): Promise<readonly ComputeJobResult<TResult>[] | null> {
      const kernel = getRegisteredComputeKernel(kernelId) as ComputeKernel<unknown, unknown, unknown> | undefined
      if (!kernel) return null
      let pool = pools.get(kernelId)
      if (!pool) {
        pool = createComputePool(kernel, source, { maxWorkers: 4 })
        pools.set(kernelId, pool)
      }
      kernelBatches.set(kernelId, (kernelBatches.get(kernelId) ?? 0) + 1)
      return await pool.runBatch(jobs as readonly ComputeJob<unknown>[], {
        setup,
        contextKey: batchOptions?.contextKey,
        signal: batchOptions?.signal,
      }) as readonly ComputeJobResult<TResult>[]
    },
  }

  try {
    const sharedContextKey = 'shared-caller-ctx'
    const asyncRootEnv = await computeOperationToolpathAsync(fullProject, opRoot, {
      surfaceBatchPool: provider,
      contextKey: sharedContextKey,
    })
    const asyncRestEnv = await computeOperationToolpathAsync(fullProject, opRest, {
      surfaceBatchPool: provider,
      contextKey: sharedContextKey,
    })
    const asyncRoot = asyncRootEnv?.result as PocketToolpathResult | undefined
    const asyncRest = asyncRestEnv?.result as PocketToolpathResult | undefined
    assert.ok(asyncRoot && asyncRest)

    assert.ok((kernelBatches.get(SURFACE_KERNEL_IDS.ballContactChunks) ?? 0) >= 2, 'expected ballContactChunks for both opRoot and opRest')
    assert.ok((kernelBatches.get(SURFACE_KERNEL_IDS.stockMapBands) ?? 0) >= 1, 'expected stockMapBands to run on pool')
    assert.ok((kernelBatches.get(SURFACE_KERNEL_IDS.restPlanDrops) ?? 0) >= 1, 'expected restPlanDrops to run on pool')
    assert.ok((kernelBatches.get(SURFACE_KERNEL_IDS.restPeelScanlines) ?? 0) >= 1, 'expected restPeelScanlines to run on pool')
    assert.equal(
      pools.get(SURFACE_KERNEL_IDS.ballContactChunks)?.stats().installs,
      2,
      'opRest must not reuse opRoot ballContactChunks worker setup under shared caller contextKey',
    )

    assert.equal(
      asyncRest.ballContactTelemetry?.deadTipDistanceRatio,
      syncRest.ballContactTelemetry.deadTipDistanceRatio,
      'deadTipDistanceRatio must match sync execution under shared caller contextKey',
    )
    assert.deepEqual(asyncRest.warnings, syncRest.warnings, 'warnings (including finishBitFitDeadTipRubbing) must match sync execution')
    assert.deepEqual(asyncRest.moves, syncRest.moves, 'rest moves must match sync execution')
    assert.deepEqual(asyncRest.stepLevels, syncRest.stepLevels, 'rest stepLevels must match sync execution')
  } finally {
    for (const pool of pools.values()) {
      await pool.dispose()
    }
  }
})
