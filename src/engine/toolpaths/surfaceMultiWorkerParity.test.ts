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
 * Multi-worker parity suite for Milestone 3A + 3B (`surfaceParallelKernels.ts`).
 *
 * Compares synchronous `computeOperationToolpath` (and direct engine helpers)
 * against:
 * 1. Real 4-thread `node:worker_threads` `ComputePool` (`availableParallelism: 6`).
 * 2. Hostile reverse-order `SurfaceComputePoolProvider` (shuffles result order).
 *
 * Covers every pooled surface/rest/analysis kernel (`parallelScanlines`,
 * `constantScallopContours`, `waterlineSlices`/`Offsets`/`Bands`, `stepdownSlices`/
 * `Levels`, `cleanupLevels`, `roughLevels`, `linkedRestSweep`, `restPlanDrops`,
 * `restPeelScanlines`, `stockMapBands`, `ballContactChunks`), shallow roughing
 * local WASM slicing, `tapered_ball` `parallelCliffOracle`, and `linkedRest`
 * snapshot cache reuse.
 *
 * Run with: ./node_modules/.bin/tsx src/engine/toolpaths/surfaceMultiWorkerParity.test.ts
 */

import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import {
  defaultTool,
  IDENTITY_MATRIX,
  newProject,
  polygonProfile,
  rectProfile,
  type Operation,
  type Project,
  type SketchFeature,
  type Tool,
} from '../../types/project'
import { normalizeProject } from '../../store/projectStore'
import { defaultOperationForTarget } from '../../store/helpers/operationDefaults'
import { syncProjectSetups } from '../../store/helpers/setups'
import { BOTTOM_SETUP_ID, projectWithFeatures, withBottomSetup } from '../../test/projectFixtures'
import { computeMeshBounds, serializeImportedMesh } from '../importedMesh'
import { initMeshSimdWasm } from '../meshSimdWasm'
import { initClipper2Wasm } from '../clipper2Wasm'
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
import { createToolpathWorkerSnapshotCache } from '../../app/toolpathGeneration/toolpathWorkerSnapshotCache'
import './surfaceParallelKernels'
import { SURFACE_KERNEL_IDS, type SurfaceComputePoolProvider } from './surfaceParallelKernels'
import { computeOperationToolpath, computeOperationToolpathAsync, type OperationToolpathEnvelope } from './generateOperation'
import { buildParityCorpus, postParityCase } from './parityCorpus'
import { canonicalize } from './parityRecord'
import { DEFAULT_WATERLINE_SLICE_VERTEX_BUDGET } from './finishSurfaceWaterline'
import { buildHeightMap, getCachedHeightMap, type FinishSurfaceParallelCacheHost } from './finishSurfaceParallel'
import { fingerprintHeightMap } from './exactCutterSupport'
import { exactMeshBufferFingerprint } from './modelSection'
import { normalizeToolForProject } from './geometry'
import { buildSurfaceInProcessStockMap, buildSurfaceInProcessStockMapAsync } from './surfaceStockMap'
import { analyzeBallContact, analyzeBallContactAsync } from './ballContactAnalyzer'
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
  readonly maxSharedSetupBytes: () => number
  readonly batchCount: () => number
  readonly batchesForKernel: (kernelId: string) => number
  dispose(): Promise<void>
}

function createRealNodeWorkerPool(): ParitySuitePool {
  const source = createNodeComputeWorkerSource({ availableParallelism: 6 })
  const pools = new Map<string, ComputePool<unknown, unknown, unknown>>()
  const kernelBatches = new Map<string, number>()
  let peakWorkers = 0
  let peakSharedSetupBytes = 0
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
        kernelBatches.set(kernelId, (kernelBatches.get(kernelId) ?? 0) + 1)
        const stats = pool.stats()
        if (stats.workers > peakWorkers) peakWorkers = stats.workers
        if (stats.sharedSetupBytes > peakSharedSetupBytes) peakSharedSetupBytes = stats.sharedSetupBytes
        return results as readonly ComputeJobResult<TResult>[]
      },
    },
    maxWorkersUsed: () => peakWorkers,
    maxSharedSetupBytes: () => peakSharedSetupBytes,
    batchCount: () => batches,
    batchesForKernel: (kernelId: string) => kernelBatches.get(kernelId) ?? 0,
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

function makeFineRestPeelAndRoughProject(): {
  project: Project
  roughId: string
  rootFinishId: string
  restFinishId: string
} {
  // High-resolution carved canyon + pocket so HeightMap >= 64x64, candidate
  // rest cells >= 1,000 (triggers restPlanDrops), peel pass >= 2 (triggers
  // restPeelScanlines), stockMap >= 64 moves & 64x64 (triggers stockMapBands),
  // and final moves >= 128 (triggers ballContactChunks).
  const surfaceZ = (x: number, y: number): number => {
    const groove = Math.abs(y - 20) < 3.5 && x > 4 && x < 44 ? -4.5 : 0
    const ridge = Math.hypot(x - 24, y - 20) < 9 ? 3.5 : 0
    return 6 + ridge + groove
  }
  const { project: baseProj } = surfaceTestProject(slopeTestMesh(surfaceZ, 48, 40, 2), 12)
  const tFlat: Tool = {
    ...defaultTool('mm', 1),
    id: 't-rough',
    name: '10mm Flat',
    type: 'flat_endmill',
    diameter: 10,
    maxCutDepth: 25,
  }
  const tBallBig: Tool = {
    ...defaultTool('mm', 2),
    id: 't-ball-big',
    name: '10mm Ball',
    type: 'ball_endmill',
    diameter: 10,
    maxCutDepth: 25,
  }
  const tBallSmall: Tool = {
    ...defaultTool('mm', 3),
    id: 't-ball-small',
    name: '1.5mm Ball',
    type: 'ball_endmill',
    diameter: 1.5,
    maxCutDepth: 25,
  }

  const baseFinish = baseProj.operations[0]
  const opRough: Operation = {
    ...defaultOperationForTarget(baseProj, 'rough_surface', 'rough', baseFinish.target, 0),
    id: 'op-fine-rough',
    name: 'Rough 10mm',
    toolRef: 't-rough',
    pocketPattern: 'offset',
    stepdown: 3.0,
    stepover: 0.45,
    stockToLeaveRadial: 0.2,
    stockToLeaveAxial: 0.2,
  }
  const opRootFinish: Operation = {
    ...baseFinish,
    id: 'op-fine-root',
    name: 'Finish 10mm Ball',
    toolRef: 't-ball-big',
    pocketPattern: 'parallel',
    stepover: 0.35,
    finishFeedMode: 'engagement',
  }
  const opRestFinish: Operation = {
    ...baseFinish,
    id: 'op-fine-rest',
    name: 'Rest Finish 1.5mm Ball',
    toolRef: 't-ball-small',
    pocketPattern: 'parallel',
    stepover: 0.4,
    stepdown: 0.7,
    chainLink: { role: 'rest', rootId: 'op-fine-root' },
  }
  return {
    project: normalizeProject({
      ...baseProj,
      tools: [tFlat, tBallBig, tBallSmall],
      operations: [opRough, opRootFinish, opRestFinish],
    }),
    roughId: 'op-fine-rough',
    rootFinishId: 'op-fine-root',
    restFinishId: 'op-fine-rest',
  }
}

function makeShallowRoughProject(): { project: Project; operationId: string } {
  const { project: baseProj } = surfaceTestProject(
    slopeTestMesh((x, y) => 2 + 1.5 * Math.sin(x * 0.2) * Math.cos(y * 0.2), 30, 24, 2),
    6,
  )
  const roughOp: Operation = {
    ...defaultOperationForTarget(baseProj, 'rough_surface', 'rough', baseProj.operations[0].target, 0),
    id: 'shallow-rough-op',
    name: 'Shallow Rough',
    stepdown: 2.0,
    stepover: 0.45,
    pocketPattern: 'offset',
  }
  return {
    project: normalizeProject({ ...baseProj, operations: [roughOp] }),
    operationId: 'shallow-rough-op',
  }
}

function makeTaperedCliffParallelProject(): { project: Project; operationId: string } {
  const mesh = slopeTestMesh(
    (x, y) => (x < 12 ? 2 + 0.05 * y : 10 + 0.05 * y),
    24,
    20,
    0.5,
  )
  const { project: baseProj } = surfaceTestProject(mesh, 12)
  const tool: Tool = {
    ...defaultTool('mm', 1),
    id: 't-tapered-cliff',
    name: 'Tapered Cliff Ball',
    type: 'tapered_ball_endmill',
    diameter: 6,
    tipRadius: 0.8,
    taperAngle: 5,
    cuttingLength: 14,
    vBitAngle: null,
    defaultStepover: 0.25,
    defaultStepdown: 1.0,
  }
  const op: Operation = {
    ...baseProj.operations[0],
    id: 'tapered-cliff-par',
    name: 'Tapered Cliff Parallel',
    toolRef: 't-tapered-cliff',
    pocketPattern: 'parallel',
    finishScallopHeight: 0,
    stepover: 0.25,
    stepdown: 1.0,
  }
  return {
    project: normalizeProject({ ...baseProj, tools: [tool], operations: [op] }),
    operationId: 'tapered-cliff-par',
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

function buildAsymmetricBoxMesh(nx = 12, ny = 10): { positions: Float32Array; index: Uint32Array } {
  const w = 40
  const h = 30
  const positions: number[] = []
  const index: number[] = []
  const topAt = (x: number, y: number): number =>
    8 + 0.08 * x + 0.06 * y + (x > 16 && x < 24 && y > 10 && y < 20 ? 3 : 0)
  const botAt = (x: number, y: number): number =>
    1 + 0.05 * (w - x) + 0.04 * y + (x > 8 && x < 16 && y > 6 && y < 14 ? -0.8 : 0)

  const gridCols = nx + 1
  for (let r = 0; r <= ny; r += 1) {
    for (let c = 0; c <= nx; c += 1) {
      const x = (c / nx) * w
      const y = (r / ny) * h
      positions.push(x, y, topAt(x, y))
    }
  }
  const botOffset = positions.length / 3
  for (let r = 0; r <= ny; r += 1) {
    for (let c = 0; c <= nx; c += 1) {
      const x = (c / nx) * w
      const y = (r / ny) * h
      positions.push(x, y, botAt(x, y))
    }
  }
  const idxTop = (c: number, r: number): number => r * gridCols + c
  const idxBot = (c: number, r: number): number => botOffset + r * gridCols + c
  for (let r = 0; r < ny; r += 1) {
    for (let c = 0; c < nx; c += 1) {
      const t00 = idxTop(c, r)
      const t10 = idxTop(c + 1, r)
      const t11 = idxTop(c + 1, r + 1)
      const t01 = idxTop(c, r + 1)
      index.push(t00, t10, t11, t00, t11, t01)
      const b00 = idxBot(c, r)
      const b10 = idxBot(c + 1, r)
      const b11 = idxBot(c + 1, r + 1)
      const b01 = idxBot(c, r + 1)
      index.push(b00, b11, b10, b00, b01, b11)
    }
  }
  const ring: Array<[number, number]> = []
  for (let c = 0; c < nx; c += 1) ring.push([c, 0])
  for (let r = 0; r < ny; r += 1) ring.push([nx, r])
  for (let c = nx; c > 0; c -= 1) ring.push([c, ny])
  for (let r = ny; r > 0; r -= 1) ring.push([0, r])
  for (let i = 0; i < ring.length; i += 1) {
    const [c0, r0] = ring[i]
    const [c1, r1] = ring[(i + 1) % ring.length]
    const t0 = idxTop(c0, r0)
    const t1 = idxTop(c1, r1)
    const b0 = idxBot(c0, r0)
    const b1 = idxBot(c1, r1)
    index.push(t0, b0, b1, t0, b1, t1)
  }
  return { positions: new Float32Array(positions), index: new Uint32Array(index) }
}

function makeTopBottomModelProject(
  kind: Operation['kind'],
  pattern: Operation['pocketPattern'],
  isBottom: boolean,
  axis: 'x' | 'y' = 'x',
): Project {
  const base = newProject('top-bottom-parity', 'mm')
  base.meta = { ...base.meta, created: '2026-01-01T00:00:00.000Z', modified: '2026-01-01T00:00:00.000Z' }
  base.stock = { ...base.stock, profile: rectProfile(0, 0, 100, 80), thickness: 20 }
  base.origin = { name: 'Origin', x: 0, y: 80, z: 20, visible: true }
  const tool: Tool = {
    ...defaultTool('mm', 1),
    id: 't1',
    name: kind === 'finish_surface' ? 'Ball 4' : 'Flat 4',
    type: kind === 'finish_surface' ? 'ball_endmill' : 'flat_endmill',
    diameter: 4,
    maxCutDepth: 30,
  }
  base.tools = [tool]
  const mesh = buildAsymmetricBoxMesh()
  const modelFeat: SketchFeature = {
    id: 'model',
    name: 'Model',
    kind: 'stl',
    folderId: null,
    sketch: {
      profile: rectProfile(0, 0, 40, 30),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
    operation: 'model',
    z_top: 17,
    z_bottom: 3,
    authoringFace: 'top',
    visible: true,
    locked: false,
    stl: {
      format: 'stl',
      scale: 1,
      axisSwap: 'none',
      meshAssetId: 'asset',
      silhouettePaths: [[{ x: 0, y: 0 }, { x: 40, y: 0 }, { x: 40, y: 30 }, { x: 0, y: 30 }]],
    },
  }
  const withFeat = projectWithFeatures(
    { ...base, modelAssets: { asset: serializeImportedMesh({ ...mesh, bounds: computeMeshBounds(mesh.positions) }, 'stl') } },
    [modelFeat],
  )
  withFeat.features[0] = {
    ...withFeat.features[0],
    transform: { ...IDENTITY_MATRIX, e: 25, f: 20 },
  }
  const pass = kind === 'rough_surface' ? 'rough' : 'finish'
  const opBase = defaultOperationForTarget(withFeat, kind, pass, { source: 'features', featureIds: ['model'] }, 0)
  const op: Operation = {
    ...opBase,
    id: 'op1',
    toolRef: tool.id,
    pocketPattern: pattern,
    stepdown: 2.0,
    stepover: 0.4,
    finishScallopHeight: 0,
  }
  const proj = syncProjectSetups({ ...withFeat, operations: [op] })
  if (!isBottom) return normalizeProject(proj)
  return normalizeProject(withBottomSetup(proj, { axis, operationIds: ['op1'] }))
}

function makeSteepMesaTaperedProject(
  cuttingLength: number,
  cellFine: boolean,
): { project: Project; opParallelId: string; opScallopId: string } {
  const span = 24
  const baseZ = 0
  const topZ = 10
  const topHalf = 4
  const wallSlope = Math.tan((5 * Math.PI) / 180)
  const cx = span / 2
  const cy = span / 2
  const footHalf = topHalf + wallSlope * (topZ - baseZ)
  const lines: string[] = ['solid mesa']
  const pushTri = (a: [number, number, number], b: [number, number, number], c: [number, number, number]): void => {
    lines.push(
      '  facet normal 0 0 0',
      '    outer loop',
      `      vertex ${a[0]} ${a[1]} ${a[2]}`,
      `      vertex ${b[0]} ${b[1]} ${b[2]}`,
      `      vertex ${c[0]} ${c[1]} ${c[2]}`,
      '    endloop',
      '  endfacet',
    )
  }
  const pushQuad = (x0: number, y0: number, x1: number, y1: number, z: number): void => {
    pushTri([x0, y0, z], [x1, y0, z], [x1, y1, z])
    pushTri([x0, y0, z], [x1, y1, z], [x0, y1, z])
  }
  const ring = (h: number, z: number): [number, number, number][] => [
    [cx - h, cy - h, z],
    [cx + h, cy - h, z],
    [cx + h, cy + h, z],
    [cx - h, cy + h, z],
  ]
  pushQuad(0, 0, span, span, baseZ)
  pushQuad(cx - topHalf, cy - topHalf, cx + topHalf, cy + topHalf, topZ)
  const topR = ring(topHalf, topZ)
  const footR = ring(footHalf, baseZ)
  for (let k = 0; k < 4; k += 1) {
    const n = (k + 1) % 4
    pushTri(topR[k], footR[k], footR[n])
    pushTri(topR[k], footR[n], topR[n])
  }
  lines.push('endsolid mesa')
  const stlDataUrl = `data:model/stl;base64,${Buffer.from(lines.join('\n'), 'utf8').toString('base64')}`

  const tool: Tool = {
    ...defaultTool('mm', 1),
    id: 'tool-tapered',
    name: 'Tapered Ball',
    type: 'tapered_ball_endmill',
    diameter: 8,
    tipRadius: 0.8,
    taperAngle: 5,
    cuttingLength,
    vBitAngle: null,
    defaultStepover: cellFine ? 0.12 : 0.35,
    defaultStepdown: 1.0,
  }
  const modelFeature: SketchFeature = {
    id: 'model-1',
    name: 'Mesa',
    kind: 'stl',
    operation: 'model',
    visible: true,
    locked: false,
    folderId: null,
    sketch: {
      profile: rectProfile(0, 0, span, span),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      constraints: [],
      dimensions: [],
    },
    z_top: topZ,
    z_bottom: baseZ,
    authoringFace: 'top',
    stl: {
      format: 'stl',
      fileData: stlDataUrl,
      scale: 1,
      axisSwap: 'none',
      silhouettePaths: [[{ x: 0, y: 0 }, { x: span, y: 0 }, { x: span, y: span }, { x: 0, y: span }]],
    },
  }
  const base = newProject('tapered-parity', 'mm')
  const withFeatures = {
    ...projectWithFeatures(
      { ...base, stock: { ...base.stock, profile: rectProfile(0, 0, span, span), thickness: topZ }, tools: [tool] },
      [modelFeature],
    ),
    tools: [tool],
  }
  const stepover = cellFine ? 0.12 : 0.35
  const opParallel: Operation = {
    ...defaultOperationForTarget(withFeatures, 'finish_surface', 'finish', { source: 'features', featureIds: ['model-1'] }, 0),
    id: 'op-par',
    pocketPattern: 'parallel',
    finishScallopHeight: 0,
    stepover,
    stepdown: 1.0,
  }
  const opScallop: Operation = {
    ...opParallel,
    id: 'op-cs',
    pocketPattern: 'constant_scallop',
  }
  return {
    project: normalizeProject({ ...withFeatures, operations: [opParallel, opScallop] }),
    opParallelId: 'op-par',
    opScallopId: 'op-cs',
  }
}

function makeRoundedSeededRoughAndCleanupProject(): { project: Project; cleanupId: string; roughId: string } {
  const x0 = 30
  const y0 = 30
  const x1 = 50
  const y1 = 50
  const z0 = 0
  const z1 = 6
  const posArr = new Float32Array([
    x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0,
    x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1,
  ])
  const idxArr = new Uint32Array([
    0, 2, 1, 0, 3, 2,
    4, 5, 6, 4, 6, 7,
    0, 1, 5, 0, 5, 4,
    1, 2, 6, 1, 6, 5,
    2, 3, 7, 2, 7, 6,
    3, 0, 4, 3, 4, 7,
  ])
  const base = newProject('rounded-seeded-parity', 'mm')
  const tool: Tool = {
    ...defaultTool('mm', 1),
    id: 't1',
    name: 'Flat 4',
    type: 'flat_endmill',
    diameter: 4,
    maxCutDepth: 20,
  }
  base.stock = { ...base.stock, profile: rectProfile(0, 0, 80, 80), thickness: 10 }
  base.tools = [tool]
  const pocketFeat: SketchFeature = {
    id: 'pocket-1',
    name: 'Pocket',
    kind: 'rect',
    folderId: null,
    sketch: { profile: rectProfile(5, 5, 70, 70), origin: { x: 0, y: 0 }, orientationAngle: 0, dimensions: [], constraints: [] },
    operation: 'subtract',
    z_top: 10,
    z_bottom: 1,
    visible: true,
    locked: false,
  }
  const modelFeat: SketchFeature = {
    id: 'model-1',
    name: 'Box',
    kind: 'stl',
    folderId: null,
    sketch: { profile: rectProfile(x0, y0, 20, 20), origin: { x: 0, y: 0 }, orientationAngle: 0, dimensions: [], constraints: [] },
    operation: 'model',
    z_top: 6,
    z_bottom: 0,
    visible: true,
    locked: false,
    stl: {
      format: 'stl',
      scale: 1,
      axisSwap: 'none',
      meshAssetId: 'box',
      silhouettePaths: [[{ x: x0, y: y0 }, { x: x1, y: y0 }, { x: x1, y: y1 }, { x: x0, y: y1 }]],
    },
  }
  const withFeat = projectWithFeatures(
    { ...base, modelAssets: { box: serializeImportedMesh({ positions: posArr, index: idxArr, bounds: computeMeshBounds(posArr) }, 'stl') } },
    [pocketFeat, modelFeat],
  )
  const opCleanup: Operation = {
    ...defaultOperationForTarget(withFeat, 'finish_surface_cleanup', 'finish', { source: 'features', featureIds: ['model-1'] }, 0),
    id: 'op-cleanup',
    toolRef: 't1',
    pocketPattern: 'seeded_offset',
    roundOutsideCorners: true,
    stepdown: 1.5,
    stepover: 0.4,
    finishWalls: true,
    finishFloor: true,
  }
  const opRough: Operation = {
    ...defaultOperationForTarget(withFeat, 'rough_surface', 'rough', { source: 'features', featureIds: ['model-1'] }, 0),
    id: 'op-rough',
    toolRef: 't1',
    pocketPattern: 'seeded_offset',
    roundOutsideCorners: true,
    stepdown: 1.5,
    stepover: 0.4,
  }
  return {
    project: normalizeProject({ ...withFeat, operations: [opCleanup, opRough] }),
    cleanupId: 'op-cleanup',
    roughId: 'op-rough',
  }
}

function makeRoughUndercutAndNeighbourProject(): {
  project: Project
  targetUndercutOpId: string
  neighbourUndercutOpId: string
} {
  const appendBox = (
    verts: number[],
    idxs: number[],
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    z0: number,
    z1: number,
  ): void => {
    const off = verts.length / 3
    const corners = [
      [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
      [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ]
    for (const c of corners) verts.push(c[0], c[1], c[2])
    const faces = [
      [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
      [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
      [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ]
    for (const f of faces) idxs.push(off + f[0], off + f[1], off + f[2])
  }

  const v1: number[] = []
  const i1: number[] = []
  appendBox(v1, i1, 10, 10, 14, 14, 0, 4.2)
  appendBox(v1, i1, 8, 8, 16, 16, 4.2, 5.8)
  const pos1 = new Float32Array(v1)
  const idx1 = new Uint32Array(i1)

  const v2: number[] = []
  const i2: number[] = []
  appendBox(v2, i2, 22, 10, 28, 16, 0, 6)
  const pos2 = new Float32Array(v2)
  const idx2 = new Uint32Array(i2)

  const base = newProject('undercut-neighbour-parity', 'mm')
  const tool: Tool = {
    ...defaultTool('mm', 1),
    id: 't1',
    name: 'Flat 3',
    type: 'flat_endmill',
    diameter: 3,
    maxCutDepth: 20,
  }
  base.stock = { ...base.stock, profile: rectProfile(0, 0, 40, 26), thickness: 6 }
  base.tools = [tool]

  const m1: SketchFeature = {
    id: 'm-overhang',
    name: 'Overhang Pedestal',
    kind: 'stl',
    folderId: null,
    sketch: { profile: rectProfile(8, 8, 8, 8), origin: { x: 0, y: 0 }, orientationAngle: 0, dimensions: [], constraints: [] },
    operation: 'model',
    z_top: 5.8,
    z_bottom: 0,
    visible: true,
    locked: false,
    stl: {
      format: 'stl',
      scale: 1,
      axisSwap: 'none',
      meshAssetId: 'mesh-overhang',
      silhouettePaths: [[{ x: 8, y: 8 }, { x: 16, y: 8 }, { x: 16, y: 16 }, { x: 8, y: 16 }]],
    },
  }
  const m2: SketchFeature = {
    id: 'm-block',
    name: 'Adjacent Block',
    kind: 'stl',
    folderId: null,
    sketch: { profile: rectProfile(22, 10, 6, 6), origin: { x: 0, y: 0 }, orientationAngle: 0, dimensions: [], constraints: [] },
    operation: 'model',
    z_top: 6,
    z_bottom: 0,
    visible: true,
    locked: false,
    stl: {
      format: 'stl',
      scale: 1,
      axisSwap: 'none',
      meshAssetId: 'mesh-block',
      silhouettePaths: [[{ x: 22, y: 10 }, { x: 28, y: 10 }, { x: 28, y: 16 }, { x: 22, y: 16 }]],
    },
  }

  const withFeat = projectWithFeatures(
    {
      ...base,
      modelAssets: {
        'mesh-overhang': serializeImportedMesh({ positions: pos1, index: idx1, bounds: computeMeshBounds(pos1) }, 'stl'),
        'mesh-block': serializeImportedMesh({ positions: pos2, index: idx2, bounds: computeMeshBounds(pos2) }, 'stl'),
      },
    },
    [m1, m2],
  )
  const opTargetUndercut: Operation = {
    ...defaultOperationForTarget(withFeat, 'rough_surface', 'rough', { source: 'features', featureIds: ['m-overhang'] }, 0),
    id: 'op-rough-overhang',
    toolRef: 't1',
    stepdown: 2.0,
    stepover: 0.45,
    stockToLeaveRadial: 0.2,
    stockToLeaveAxial: 0.1,
  }
  const opNeighbourUndercut: Operation = {
    ...defaultOperationForTarget(withFeat, 'rough_surface', 'rough', { source: 'features', featureIds: ['m-block'] }, 0),
    id: 'op-rough-neighbour',
    toolRef: 't1',
    stepdown: 2.0,
    stepover: 0.45,
    stockToLeaveRadial: 0.2,
    stockToLeaveAxial: 0.1,
  }
  return {
    project: normalizeProject({ ...withFeat, operations: [opTargetUndercut, opNeighbourUndercut] }),
    targetUndercutOpId: 'op-rough-overhang',
    neighbourUndercutOpId: 'op-rough-neighbour',
  }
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
  await initMeshSimdWasm()
  await initClipper2Wasm()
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

    // 5. 3D Roughing (offset with tabs, parallel, trochoidal, shallow roughing local WASM slice)
    const roughOffsetCase = byId.get('variant/3d-imported-block-test3-tabbed/op6792423')!
    await assertFullParity('rough_surface/offset (tabs)', roughOffsetCase.project, roughOffsetCase.operationId, nodePool.provider, reversePool)

    const roughParallelProj: Project = {
      ...roughOffsetCase.project,
      operations: roughOffsetCase.project.operations.map((op) => op.id === roughOffsetCase.operationId
        ? { ...op, pocketPattern: 'parallel', pocketAngle: 37 }
        : op),
    }
    await assertFullParity('rough_surface/parallel (pocketAngle=37)', roughParallelProj, roughOffsetCase.operationId, nodePool.provider, reversePool)

    const roughTroch = makeRoughTrochoidalProject()
    await assertFullParity('rough_surface/trochoidal', roughTroch.project, roughTroch.operationId, nodePool.provider, reversePool, { checkEngagement: true })

    const shallowRough = makeShallowRoughProject()
    await assertFullParity('rough_surface/shallow local WASM slice', shallowRough.project, shallowRough.operationId, nodePool.provider, reversePool)
    assert.ok(
      nodePool.batchesForKernel(SURFACE_KERNEL_IDS.roughLevelClear) > 0,
      'expected roughLevelClear kernel batch to run on worker pool for shallow roughing (>= 2 levels)',
    )

    const roughUndercut = makeRoughUndercutAndNeighbourProject()
    await assertFullParity('rough_surface/undercut pedestal (Phase 2 keepOut)', roughUndercut.project, roughUndercut.targetUndercutOpId, nodePool.provider, reversePool)
    await assertFullParity('rough_surface/neighbour undercut (Phase 2 neighbourKeepOut)', roughUndercut.project, roughUndercut.neighbourUndercutOpId, nodePool.provider, reversePool)

    // 6. 3-tool Linked Rest (2.5D & 3D)
    const linked2d = makeThreeToolLinked2dProject()
    await assertFullParity('linked_rest 2.5D (12mm -> 6mm -> 2mm)', linked2d.project, linked2d.op3Id, nodePool.provider, reversePool)

    const linked3d = makeThreeToolLinked3dProject()
    await assertFullParity('linked_rest 3D finish_surface (12mm -> 6mm -> 2mm)', linked3d.project, linked3d.op3Id, nodePool.provider, reversePool)

    // 6b. Fine 3D Rest + Peel + StockMap + BallContact (exercises restPlanDrops, restPeelScanlines, stockMapBands, ballContactChunks)
    const fineRest = makeFineRestPeelAndRoughProject()
    await assertFullParity('linked_rest 3D fine peel/stock/ball-contact', fineRest.project, fineRest.restFinishId, nodePool.provider, reversePool)
    assert.ok(nodePool.batchesForKernel(SURFACE_KERNEL_IDS.restPlanDrops) > 0, 'expected restPlanDrops kernel batch to run on worker pool')
    assert.ok(nodePool.batchesForKernel(SURFACE_KERNEL_IDS.restPeelScanlines) > 0, 'expected restPeelScanlines kernel batch to run on worker pool')
    assert.ok(nodePool.batchesForKernel(SURFACE_KERNEL_IDS.stockMapBands) > 0, 'expected stockMapBands kernel batch to run on worker pool')
    assert.ok(nodePool.batchesForKernel(SURFACE_KERNEL_IDS.ballContactChunks) > 0, 'expected ballContactChunks kernel batch to run on worker pool')

    // 6c. Direct kernel parity: buildSurfaceInProcessStockMapAsync & analyzeBallContactAsync
    {
      const roughOp = fineRest.project.operations.find((o) => o.id === fineRest.roughId)!
      const roughEnv = computeOperationToolpath(fineRest.project, roughOp)!
      const finishOp = fineRest.project.operations.find((o) => o.id === fineRest.rootFinishId)!
      const finishEnv = computeOperationToolpath(fineRest.project, finishOp)!
      const roughTool = normalizeToolForProject(
        fineRest.project.tools.find((t) => t.id === roughOp.toolRef)!,
        fineRest.project,
      )
      const finishTool = normalizeToolForProject(
        fineRest.project.tools.find((t) => t.id === finishOp.toolRef)!,
        fineRest.project,
      )
      const mesh = slopeTestMesh((x, y) => 6 + (Math.hypot(x - 24, y - 20) < 9 ? 3.5 : 0), 48, 40, 2)
      const hm = buildHeightMap(mesh.positions, mesh.index, { minX: 0, maxX: 48, minY: 0, maxY: 40 }, 0.5)
      const syncStock = buildSurfaceInProcessStockMap({
        heightMap: hm,
        initialStockZ: 12,
        passes: [{ tool: roughTool, moves: roughEnv.result.moves }],
        stockFloorZ: 0,
      })
      const workerStock = await buildSurfaceInProcessStockMapAsync({
        heightMap: hm,
        initialStockZ: 12,
        passes: [{ tool: roughTool, moves: roughEnv.result.moves }],
        stockFloorZ: 0,
        surfaceBatchPool: nodePool.provider,
      })
      const reverseStock = await buildSurfaceInProcessStockMapAsync({
        heightMap: hm,
        initialStockZ: 12,
        passes: [{ tool: roughTool, moves: roughEnv.result.moves }],
        stockFloorZ: 0,
        surfaceBatchPool: reversePool,
      })
      assert.deepEqual(Array.from(workerStock.stockZ), Array.from(syncStock.stockZ), 'stockMapBands worker parity mismatch')
      assert.deepEqual(Array.from(reverseStock.stockZ), Array.from(syncStock.stockZ), 'stockMapBands reverse parity mismatch')

      const syncContact = analyzeBallContact({
        moves: finishEnv.result.moves,
        tool: finishTool,
        heightMap: hm,
        units: 'mm',
        modelTopZ: 9.5,
        effectiveBottom: 0,
        stockTopZ: 12,
        priorStockMap: syncStock.stockZ,
        isRestOperation: false,
        hasPrecedingRough: true,
        shankClearanceHit: false,
      })
      const workerContact = await analyzeBallContactAsync(
        {
          moves: finishEnv.result.moves,
          tool: finishTool,
          heightMap: hm,
          units: 'mm',
          modelTopZ: 9.5,
          effectiveBottom: 0,
          stockTopZ: 12,
          priorStockMap: syncStock.stockZ,
          isRestOperation: false,
          hasPrecedingRough: true,
          shankClearanceHit: false,
        },
        { surfaceBatchPool: nodePool.provider },
      )
      const reverseContact = await analyzeBallContactAsync(
        {
          moves: finishEnv.result.moves,
          tool: finishTool,
          heightMap: hm,
          units: 'mm',
          modelTopZ: 9.5,
          effectiveBottom: 0,
          stockTopZ: 12,
          priorStockMap: syncStock.stockZ,
          isRestOperation: false,
          hasPrecedingRough: true,
          shankClearanceHit: false,
        },
        { surfaceBatchPool: reversePool },
      )
      assert.equal(sha256(canonicalize(workerContact)), sha256(canonicalize(syncContact)), 'ballContactChunks worker parity mismatch')
      assert.equal(sha256(canonicalize(reverseContact)), sha256(canonicalize(syncContact)), 'ballContactChunks reverse parity mismatch')
      console.log('   ✓ direct kernel parity: stockMapBands + ballContactChunks exact match')
    }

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
    assert.ok(nodePool.maxSharedSetupBytes() > 0, `expected SAB sharedSetupBytes > 0, got ${nodePool.maxSharedSetupBytes()}`)
    console.log(`   ✓ 4-thread pool verified: ${nodePool.batchCount()} batches, peak ${nodePool.maxWorkersUsed()} workers, sharedSetup=${nodePool.maxSharedSetupBytes()}B`)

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

    // 10. Tapered ball endmill parity (`shankTracker` + `taperedBallShankClearance` + `parallelCliffOracle`)
    for (const [label, cuttingLength, cellFine] of [
      ['short-flute coarse (reach<8)', 2.0, false],
      ['short-flute fine (reach>=8)', 2.0, true],
    ] as const) {
      const { project: tbProj, opParallelId, opScallopId } = makeSteepMesaTaperedProject(cuttingLength, cellFine)
      const parEnv = await assertFullParity(`tapered_ball parallel [${label}]`, tbProj, opParallelId, nodePool.provider, reversePool)
      assert.ok(parEnv.result.warnings.some((w) => w.code === 'taperedBallShankClearance'), 'expected shank clearance warning on parallel')
      const csEnv = await assertFullParity(`tapered_ball constant_scallop [${label}]`, tbProj, opScallopId, nodePool.provider, reversePool)
      assert.ok(csEnv.result.warnings.some((w) => w.code === 'taperedBallShankClearance'), 'expected shank clearance warning on constant_scallop')
    }

    const taperedCliff = makeTaperedCliffParallelProject()
    await assertFullParity('tapered_ball parallelCliffOracle (vertical cliff)', taperedCliff.project, taperedCliff.operationId, nodePool.provider, reversePool)

    // 11. Bottom-face setup (`modelDataTurnedOver`) parity & Top -> Bottom -> Top cache isolation
    for (const [label, kind, pattern] of [
      ['finish_surface/parallel', 'finish_surface', 'parallel'],
      ['finish_surface/constant_scallop', 'finish_surface', 'constant_scallop'],
      ['finish_surface/waterline', 'finish_surface', 'waterline'],
      ['finish_surface_cleanup', 'finish_surface_cleanup', 'offset'],
      ['rough_surface', 'rough_surface', 'offset'],
    ] as const) {
      const botProj = makeTopBottomModelProject(kind, pattern, true, 'x')
      assert.equal(botProj.operations[0].setupId, BOTTOM_SETUP_ID)
      await assertFullParity(`Bottom(x) ${label}`, botProj, 'op1', nodePool.provider, reversePool)

      clearWorkerGeometryCache()
      resetWorkerGeometryCacheStats()
      const topProj = makeTopBottomModelProject(kind, pattern, false)
      const top1 = await computeOperationToolpathAsync(topProj, topProj.operations[0], { trace: true, surfaceBatchPool: nodePool.provider })
      const bot1 = await computeOperationToolpathAsync(botProj, botProj.operations[0], { trace: true, surfaceBatchPool: nodePool.provider })
      const top2 = await computeOperationToolpathAsync(topProj, topProj.operations[0], { trace: true, surfaceBatchPool: nodePool.provider })
      assert.ok(top1 && bot1 && top2)
      assert.notEqual(sha256(canonicalize(bot1.result)), sha256(canonicalize(top1.result)), `${label}: Bottom must differ from Top`)
      assert.equal(sha256(canonicalize(top2.result)), sha256(canonicalize(top1.result)), `${label}: Top->Bottom->Top cache poisoning`)
    }

    // 12. Regression: curve-chord `arcChordError` preservation across worker_threads boundary
    const { project: roundedProj, cleanupId, roughId } = makeRoundedSeededRoughAndCleanupProject()
    await assertFullParity('rough_surface seeded_offset + roundOutsideCorners (arcChordError)', roundedProj, roughId, nodePool.provider, reversePool)
    await assertFullParity('finish_surface_cleanup seeded_offset + roundOutsideCorners (arcChordError)', roundedProj, cleanupId, nodePool.provider, reversePool)

    // 13. Regression: exactMeshBufferFingerprint must not collide on interior Z perturbation (>4096 vertices)
    {
      const gridN = 100 // 10,201 vertices (> 4096 stride threshold)
      const positionsA: number[] = []
      const index: number[] = []
      for (let r = 0; r <= gridN; r += 1) {
        for (let c = 0; c <= gridN; c += 1) {
          positionsA.push(c * 0.5, r * 0.5, 2.0)
        }
      }
      for (let r = 0; r < gridN; r += 1) {
        for (let c = 0; c < gridN; c += 1) {
          const a = r * (gridN + 1) + c
          const b = a + 1
          const d = a + (gridN + 1)
          const e = d + 1
          index.push(a, b, e, a, e, d)
        }
      }
      const posA = new Float32Array(positionsA)
      const posB = new Float32Array(positionsA)
      const idx = new Uint32Array(index)
      const interiorV = Math.floor(gridN / 2) * (gridN + 1) + Math.floor(gridN / 2)
      const targetV = interiorV % 3 === 0 ? interiorV + 1 : interiorV
      posB[targetV * 3 + 2] += 0.5
      assert.notEqual(
        exactMeshBufferFingerprint(posB, idx),
        exactMeshBufferFingerprint(posA, idx),
        'exactMeshBufferFingerprint must detect single interior Z perturbation on >4096-vertex mesh',
      )
      clearWorkerGeometryCache()
      const hostA: FinishSurfaceParallelCacheHost = {}
      const hostB: FinishSurfaceParallelCacheHost = {}
      const bbox = { minX: 0, maxX: gridN * 0.5, minY: 0, maxY: gridN * 0.5 }
      const hmA = getCachedHeightMap(hostA, posA, idx, bbox, 0.5)
      const hmB = getCachedHeightMap(hostB, posB, idx, bbox, 0.5)
      assert.notEqual(hmB, hmA, 'getCachedHeightMap must not collide on single interior Z perturbation')
      console.log('   ✓ exactMeshBufferFingerprint detects interior Z perturbation (>4096 vertices)')
    }

    // 14. Regression: fingerprintHeightMap detects single-cell data, wallCoverage, and modelOnly mutations
    {
      const width = 32
      const height = 32
      const cells = width * height
      const makeHm = () => ({
        width,
        height,
        originX: 0,
        originY: 0,
        cellSize: 0.5,
        data: new Float32Array(cells).fill(2.0),
        wallCoverage: new Uint8Array(cells).fill(1),
        modelOnly: new Float32Array(cells).fill(1.5),
      })
      const baseHm = makeHm()
      const baseFp = fingerprintHeightMap(baseHm)
      const cellIdx = 17 * width + 13
      const diffData = makeHm()
      diffData.data[cellIdx] = 2.0001
      assert.notEqual(fingerprintHeightMap(diffData), baseFp, 'fingerprintHeightMap must detect single-cell data change')
      const diffWall = makeHm()
      diffWall.wallCoverage[cellIdx] = 3
      assert.notEqual(fingerprintHeightMap(diffWall), baseFp, 'fingerprintHeightMap must detect single-cell wallCoverage change')
      const diffModel = makeHm()
      diffModel.modelOnly[cellIdx] = 1.6
      assert.notEqual(fingerprintHeightMap(diffModel), baseFp, 'fingerprintHeightMap must detect single-cell modelOnly change')
      console.log('   ✓ fingerprintHeightMap detects single-cell data / wallCoverage / modelOnly edits')
    }

    // 15. linkedRest snapshot cache hit (opRough + opRootFinish cached -> opRestFinish skips re-gen cleanly)
    {
      const snapshotCache = createToolpathWorkerSnapshotCache()
      const roughOp = fineRest.project.operations.find((o) => o.id === fineRest.roughId)!
      const rootFinishOp = fineRest.project.operations.find((o) => o.id === fineRest.rootFinishId)!
      const restFinishOp = fineRest.project.operations.find((o) => o.id === fineRest.restFinishId)!

      const cacheHits = new Map<string, number>()
      const onComputed = (op: Operation, result: NonNullable<OperationToolpathEnvelope>['result']): void => {
        snapshotCache.set(op, result)
      }
      const trackedLookup = (op: Operation) => {
        const hit = snapshotCache.get(op)
        if (hit) {
          cacheHits.set(op.id, (cacheHits.get(op.id) ?? 0) + 1)
        }
        return hit
      }

      const roughEnv = await computeOperationToolpathAsync(fineRest.project, roughOp, {
        surfaceBatchPool: nodePool.provider,
        getCachedOperationResult: trackedLookup,
        onOperationComputed: onComputed,
      })
      assert.ok(roughEnv)
      snapshotCache.set(roughOp, roughEnv.result)

      const rootEnv = await computeOperationToolpathAsync(fineRest.project, rootFinishOp, {
        surfaceBatchPool: nodePool.provider,
        getCachedOperationResult: trackedLookup,
        onOperationComputed: onComputed,
      })
      assert.ok(rootEnv)
      snapshotCache.set(rootFinishOp, rootEnv.result)
      assert.ok((cacheHits.get(roughOp.id) ?? 0) >= 1, 'opRootFinish engagement feed must reuse cached opRough')

      const hitsBeforeRest = new Map(cacheHits)
      const restCachedEnv = await computeOperationToolpathAsync(fineRest.project, restFinishOp, {
        surfaceBatchPool: nodePool.provider,
        getCachedOperationResult: trackedLookup,
        onOperationComputed: onComputed,
      })
      assert.ok(restCachedEnv)
      assert.ok(
        (cacheHits.get(roughOp.id) ?? 0) > (hitsBeforeRest.get(roughOp.id) ?? 0),
        'opRestFinish must hit cached opRough without recomputing it',
      )
      assert.ok(
        (cacheHits.get(rootFinishOp.id) ?? 0) > (hitsBeforeRest.get(rootFinishOp.id) ?? 0),
        'opRestFinish must hit cached opRootFinish without recomputing it',
      )

      const restSyncEnv = computeOperationToolpath(fineRest.project, restFinishOp)!
      assert.equal(
        sha256(canonicalize(restCachedEnv.result)),
        sha256(canonicalize(restSyncEnv.result)),
        'cached linkedRest result must match synchronous generation bit-for-bit',
      )
      assert.equal(
        sha256(postParityCase(fineRest.project, restFinishOp, restCachedEnv.result)),
        sha256(postParityCase(fineRest.project, restFinishOp, restSyncEnv.result)),
        'cached linkedRest posted G-code must match synchronous generation bit-for-bit',
      )

      // Guard: changing machining settings invalidates cache lookup cleanly.
      const mutatedRoot: Operation = {
        ...rootFinishOp,
        stepover: (rootFinishOp.stepover ?? 0.35) + 0.05,
      }
      assert.equal(snapshotCache.get(mutatedRoot), undefined, 'settings edit must invalidate snapshot cache entry')
      console.log('   ✓ linkedRest snapshot cache hit + settings fingerprint invalidation verified')
    }
  } finally {
    await nodePool.dispose()
  }

  console.log('\nAll surfaceMultiWorkerParity checks passed!')
}

await main()
