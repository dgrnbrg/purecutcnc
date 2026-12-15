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
 * Multi-worker determinism & parity tests for `compute-accel-v5` parallel kernels:
 * 1. `optimizeLinearMovesAsync` (chunk-boundary collinear merging, zero-length
 *    rapid preservation, `arcChordError` deletion, rotary `a`, `feedScale`/`source`,
 *    and hostile out-of-order reassembly).
 * 2. `applyFinishSurfaceChipLoadFeedAsync` (both rapid-reset chunking and single
 *    contiguous fed polyline hysteresis continuity, `engagement` & `chip_load`
 *    modes, `moveChipLoadRatio`, and exact cache invalidation).
 * 3. `buildHeightMapAsync` & `getCachedHeightMapAsync` (SAB vs. non-SAB parity
 *    against `buildHeightMap`, thin-feature no-centre clip candidates straddling
 *    row bands, `wallTriangleStart`, `trackCellRise`, and exact cache invalidation).
 * 4. `ExactCutterSupport` shared `SoaMeshHandle` reuse across tools with matching
 *    `supportBucketRadius`, `hasCachedExactCutterSupport`, and exact invalidation.
 * 5. Deferred single-pass `analyzeBallContactAsync` parity in `computeOperationToolpathAsync`.
 */

import assert from 'node:assert/strict'
import { defaultTool, newProject, type Operation, type Tool } from '../../types/project'
import { initMeshSimdWasm } from '../meshSimdWasm'
import { createComputePool, type ComputePool } from '../computePool/pool'
import { createNodeComputeWorkerSource, registerNodeKernelModule } from '../computePool/nodeTransport'
import {
  getRegisteredComputeKernel,
  type ComputeJob,
  type ComputeJobResult,
  type ComputeKernel,
} from '../computePool/protocol'
import './surfaceParallelKernels'
import { SURFACE_KERNEL_IDS, type SurfaceComputePoolProvider } from './surfaceParallelKernels'
import {
  LINEAR_MOVE_OPTIMIZE_PARALLEL_THRESHOLD,
  createLinearMoveOptimizeKernelInstance,
  optimizeLinearMoves,
  optimizeLinearMovesAsync,
} from './linearMoveOptimization'
import {
  CHIP_LOAD_FEED_PARALLEL_THRESHOLD,
  applyFinishSurfaceChipLoadFeed,
  applyFinishSurfaceChipLoadFeedAsync,
  createChipLoadFeedKernelInstance,
} from './chipLoadFeed'
import {
  HEIGHTMAP_PARALLEL_MIN_CELLS,
  HEIGHTMAP_PARALLEL_MIN_TRIS,
  buildHeightMap,
  buildHeightMapAsync,
  getCachedHeightMapAsync,
  type FinishSurfaceParallelCacheHost,
} from './finishSurfaceParallel'
import {
  buildExactCutterSupport,
  hasCachedExactCutterSupport,
} from './exactCutterSupport'
import { buildSurfaceInProcessStockMap } from './surfaceStockMap'
import { normalizeToolForProject } from './geometry'
import {
  clearWorkerGeometryCache,
  getOrBuildCachedArtifact,
  getWorkerGeometryCacheStats,
  WORKER_GEOMETRY_CACHE_MAX_BYTES,
} from './workerGeometryCache'
import { computeOperationToolpath, computeOperationToolpathAsync } from './generateOperation'
import { surfaceTestProject } from '../../test/surfaceSlopeFixtures'
import type { ToolpathMove, ToolpathResult } from './types'

registerNodeKernelModule(new URL('./surfaceParallelKernels.ts', import.meta.url).href)

interface TestPoolHandle {
  readonly provider: SurfaceComputePoolProvider
  readonly kernelCounts: Map<string, number>
  dispose(): Promise<void>
}

function createTestPool(reverseResults = false): TestPoolHandle {
  const source = createNodeComputeWorkerSource({ availableParallelism: 6 })
  const pools = new Map<string, ComputePool<unknown, unknown, unknown>>()
  const kernelCounts = new Map<string, number>()

  const getPool = (kernelId: string): ComputePool<unknown, unknown, unknown> | null => {
    const existing = pools.get(kernelId)
    if (existing) return existing
    const kernel = getRegisteredComputeKernel(kernelId) as ComputeKernel<unknown, unknown, unknown> | undefined
    if (!kernel) return null
    const pool = createComputePool(kernel, source, { maxWorkers: 4 })
    pools.set(kernelId, pool)
    return pool
  }

  return {
    kernelCounts,
    provider: {
      async runKernelBatch<TSetup, TJob, TResult>(
        kernelId: string,
        setup: TSetup,
        jobs: readonly ComputeJob<TJob>[],
        options?: { readonly contextKey?: string; readonly signal?: AbortSignal },
      ): Promise<readonly ComputeJobResult<TResult>[] | null> {
        const pool = getPool(kernelId)
        if (!pool) return null
        kernelCounts.set(kernelId, (kernelCounts.get(kernelId) ?? 0) + 1)
        const results = (await pool.runBatch(jobs, {
          setup,
          contextKey: options?.contextKey,
          signal: options?.signal,
        })) as ComputeJobResult<TResult>[]
        return reverseResults ? results.slice().reverse() : results
      },
    },
    async dispose() {
      for (const pool of pools.values()) {
        await pool.dispose()
      }
      pools.clear()
    },
  }
}

function buildDenseGridMesh(
  nx: number,
  ny: number,
  spanX: number,
  spanY: number,
  heightFn: (x: number, y: number) => number,
): { positions: Float32Array; index: Uint32Array } {
  const triCount = nx * ny * 2
  const positions = new Float32Array(triCount * 9)
  const index = new Uint32Array(triCount * 3)
  const dx = spanX / nx
  const dy = spanY / ny
  let t = 0
  const pushTri = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx: number, cy: number, cz: number,
  ) => {
    const baseV = t * 3
    const baseP = t * 9
    positions[baseP] = ax
    positions[baseP + 1] = ay
    positions[baseP + 2] = az
    positions[baseP + 3] = bx
    positions[baseP + 4] = by
    positions[baseP + 5] = bz
    positions[baseP + 6] = cx
    positions[baseP + 7] = cy
    positions[baseP + 8] = cz
    index[baseV] = baseV
    index[baseV + 1] = baseV + 1
    index[baseV + 2] = baseV + 2
    t += 1
  }

  for (let iy = 0; iy < ny; iy += 1) {
    const y0 = iy * dy
    const y1 = (iy + 1) * dy
    for (let ix = 0; ix < nx; ix += 1) {
      const x0 = ix * dx
      const x1 = (ix + 1) * dx
      const z00 = heightFn(x0, y0)
      const z10 = heightFn(x1, y0)
      const z11 = heightFn(x1, y1)
      const z01 = heightFn(x0, y1)
      pushTri(x0, y0, z00, x1, y0, z10, x1, y1, z11)
      pushTri(x0, y0, z00, x1, y1, z11, x0, y1, z01)
    }
  }
  return { positions, index }
}

async function testOptimizeLinearMovesAsyncParity(pool: TestPoolHandle, hostilePool: TestPoolHandle): Promise<void> {
  const count = LINEAR_MOVE_OPTIMIZE_PARALLEL_THRESHOLD + 4096
  const moves: ToolpathMove[] = []
  let x = 0
  let y = 0
  let z = 10

  // Start with a zero-length rapid entry marker (#467)
  moves.push({ kind: 'rapid', from: { x: 0, y: 0, z: 10 }, to: { x: 0, y: 0, z: 10 } })

  for (let i = 0; i < count; i += 1) {
    if (i % 500 === 0) {
      // Zero-length cut that must be dropped
      moves.push({ kind: 'cut', from: { x, y, z }, to: { x, y, z } })
      continue
    }
    if (i % 200 === 0) {
      // Turn 90 degrees / step over Y
      const ny = y + 1
      moves.push({ kind: 'cut', from: { x, y, z }, to: { x, y: ny, z }, source: i % 400 === 0 ? 'step' : undefined })
      y = ny
      continue
    }
    if (i % 333 === 0) {
      // Helical / non-constant-Z move (must not merge)
      const nx = x + 0.5
      const nz = z === 10 ? 9.5 : 10
      moves.push({ kind: 'cut', from: { x, y, z }, to: { x: nx, y, z: nz } })
      x = nx
      z = nz
      continue
    }
    if (i % 777 === 0) {
      // Rotary move (must not merge or drop)
      moves.push({ kind: 'cut', from: { x, y, z, a: 0 }, to: { x, y, z, a: 15 } })
      continue
    }
    // Collinear X run that straddles chunk boundaries (including arcChordError & feedScale changes)
    const nx = x + 0.25
    const feedScale = Math.floor(i / 50) % 2 === 0 ? undefined : 0.75
    const arcChordError = i % 7 === 0 ? 0.002 : undefined
    moves.push({
      kind: 'cut',
      from: { x, y, z },
      to: { x: nx, y, z },
      ...(feedScale !== undefined ? { feedScale } : {}),
      ...(arcChordError !== undefined ? { arcChordError } : {}),
    })
    x = nx
  }

  const input: ToolpathResult = {
    operationId: 'op-opt-parity',
    moves,
    warnings: [],
    bounds: null,
  }

  const syncOut = optimizeLinearMoves(input)
  const asyncOut = await optimizeLinearMovesAsync(input, { surfaceBatchPool: pool.provider })
  const hostileOut = await optimizeLinearMovesAsync(input, { surfaceBatchPool: hostilePool.provider })

  assert.ok(
    (pool.kernelCounts.get(SURFACE_KERNEL_IDS.linearMoveOptimize) ?? 0) >= 1,
    'optimizeLinearMovesAsync must dispatch surface:linear-move-optimize above threshold',
  )
  assert.deepEqual(asyncOut.moves, syncOut.moves, 'async optimizeLinearMoves must match sync moves bit-for-bit')
  assert.deepEqual(asyncOut.bounds, syncOut.bounds, 'async optimizeLinearMoves must match sync bounds bit-for-bit')
  assert.deepEqual(hostileOut.moves, syncOut.moves, 'hostile out-of-order optimizeLinearMoves must match sync')
  assert.deepEqual(hostileOut.bounds, syncOut.bounds, 'hostile out-of-order bounds must match sync')

  // Edge-case regression: NaN vs undefined in feedScale & rotaryA must match JS !== semantics,
  // and gentle curves crossing chunk boundaries must match serial left-to-right collinearity exactly.
  const nanMoves: ToolpathMove[] = []
  for (let i = 0; i < LINEAR_MOVE_OPTIMIZE_PARALLEL_THRESHOLD + 64; i += 1) {
    nanMoves.push({
      kind: 'cut',
      from: { x: i, y: 0, z: 0, a: i % 2 === 0 ? Number.NaN : undefined },
      to: { x: i + 1, y: 0, z: 0, a: i % 2 === 0 ? Number.NaN : undefined },
      feedScale: i % 2 === 0 ? Number.NaN : undefined,
    })
  }
  const nanInput: ToolpathResult = { operationId: 'opt-nan', moves: nanMoves, warnings: [], bounds: null }
  const nanSync = optimizeLinearMoves(nanInput)
  const nanAsync = await optimizeLinearMovesAsync(nanInput, { surfaceBatchPool: pool.provider })
  assert.equal(nanAsync.moves.length, nanSync.moves.length, 'NaN vs undefined feedScale/rotaryA move count must match sync')

  const curveMoves: ToolpathMove[] = []
  let cx = 0
  let cy = 0
  let angle = 0
  for (let i = 0; i < LINEAR_MOVE_OPTIMIZE_PARALLEL_THRESHOLD + 64; i += 1) {
    const nx = cx + Math.cos(angle)
    const ny = cy + Math.sin(angle)
    curveMoves.push({ kind: 'cut', from: { x: cx, y: cy, z: 0 }, to: { x: nx, y: ny, z: 0 } })
    cx = nx
    cy = ny
    angle += 0.6e-9
  }
  const curveInput: ToolpathResult = { operationId: 'opt-curve', moves: curveMoves, warnings: [], bounds: null }
  const curveSync = optimizeLinearMoves(curveInput)
  const curveAsync = await optimizeLinearMovesAsync(curveInput, { surfaceBatchPool: hostilePool.provider })
  assert.equal(curveAsync.moves.length, curveSync.moves.length, 'gentle curve move count must match sync across chunk boundaries')
  assert.deepEqual(curveAsync.bounds, curveSync.bounds, 'gentle curve bounds must match sync')
  for (let i = 0; i < curveSync.moves.length; i += 1) {
    assert.equal(curveAsync.moves[i].from.x, curveSync.moves[i].from.x, `curve from.x mismatch at ${i}`)
    assert.equal(curveAsync.moves[i].to.x, curveSync.moves[i].to.x, `curve to.x mismatch at ${i}`)
  }

  console.log('  PASS: optimizeLinearMovesAsync chunk-boundary & hostile-order parity')
}

async function testChipLoadFeedAsyncParity(pool: TestPoolHandle): Promise<void> {
  const project = newProject('ChipLoadAsyncParity', 'mm')
  const toolRecord: Tool = {
    ...defaultTool('mm', 1),
    id: 'ball-6mm',
    type: 'ball_endmill',
    diameter: 6,
    flutes: 2,
    defaultChipLoad: 0.05,
    cuttingLength: 18,
  }
  const tool = normalizeToolForProject(toolRecord, project)

  const mesh = buildDenseGridMesh(40, 40, 40, 40, (x, y) => 6 + 3 * Math.sin(x * 0.15) * Math.cos(y * 0.15))
  const heightMap = buildHeightMap(mesh.positions, mesh.index, { minX: 0, maxX: 40, minY: 0, maxY: 40 }, 0.5)
  const stockMap = buildSurfaceInProcessStockMap({
    heightMap,
    initialStockZ: 10.5,
    passes: [],
  })

  const op: Operation = {
    id: 'op-clf',
    name: 'Finish Chip Load',
    kind: 'finish_surface',
    toolRef: toolRecord.id,
    target: { source: 'features', featureIds: [] },
    enabled: true,
    showToolpath: true,
    feed: 1200,
    plungeFeed: 400,
    rpm: 16000,
    stepdown: 1.0,
    stepover: 0.15,
    finishFeedMode: 'chip_load',
    targetChipLoad: 0.05,
    chipLoadAllowBoost: true,
    chipLoadMaxFeed: 3200,
    stockToLeaveAxial: 0,
    stockToLeaveRadial: 0,
  } as unknown as Operation

  // Case A: Toolpath with rapids between passes (worker-side quantization path)
  const movesWithRapids: ToolpathMove[] = []
  const totalA = CHIP_LOAD_FEED_PARALLEL_THRESHOLD + 2048
  for (let i = 0; i < totalA; i += 1) {
    const pass = Math.floor(i / 64)
    const step = i % 64
    const y = (pass % 78) * 0.5 + 0.5
    const x0 = (step / 64) * 38 + 1
    const x1 = ((step + 1) / 64) * 38 + 1
    const z0 = 6 + 3 * Math.sin(x0 * 0.15) * Math.cos(y * 0.15)
    const z1 = 6 + 3 * Math.sin(x1 * 0.15) * Math.cos(y * 0.15)
    if (step === 0) {
      movesWithRapids.push({ kind: 'rapid', from: { x: x0, y, z: 12 }, to: { x: x0, y, z: 12 } })
    } else {
      movesWithRapids.push({ kind: 'cut', from: { x: x0, y, z: z0 }, to: { x: x1, y, z: z1 } })
    }
  }

  const syncA = applyFinishSurfaceChipLoadFeed({
    moves: movesWithRapids,
    operation: op,
    tool,
    units: 'mm',
    heightMap,
    stockMap,
    nominalAp: 0.5,
    nominalStepover: 0.9,
  })
  const asyncA = await applyFinishSurfaceChipLoadFeedAsync(
    {
      moves: movesWithRapids,
      operation: op,
      tool,
      units: 'mm',
      heightMap,
      stockMap,
      nominalAp: 0.5,
      nominalStepover: 0.9,
    },
    { surfaceBatchPool: pool.provider, contextKey: 'clf-test-a' },
  )
  assert.deepEqual(asyncA.moves, syncA.moves, 'chipLoadFeedAsync (with rapids) must match sync moves bit-for-bit')
  assert.deepEqual(asyncA.moveChipLoadRatio, syncA.moveChipLoadRatio, 'chipLoadFeedAsync (with rapids) ratio must match')

  // Case B: Single unbroken contiguous fed polyline (zero rapids -> coordinator hysteresis stitch)
  const continuousMoves: ToolpathMove[] = []
  const totalB = CHIP_LOAD_FEED_PARALLEL_THRESHOLD + 2048
  for (let i = 0; i < totalB; i += 1) {
    const t0 = i / totalB
    const t1 = (i + 1) / totalB
    const x0 = 2 + 36 * t0
    const x1 = 2 + 36 * t1
    const y0 = 20 + 15 * Math.sin(t0 * 40)
    const y1 = 20 + 15 * Math.sin(t1 * 40)
    const z0 = 6 + 2.5 * Math.sin(x0 * 0.2)
    const z1 = 6 + 2.5 * Math.sin(x1 * 0.2)
    continuousMoves.push({ kind: 'cut', from: { x: x0, y: y0, z: z0 }, to: { x: x1, y: y1, z: z1 } })
  }

  const syncB = applyFinishSurfaceChipLoadFeed({
    moves: continuousMoves,
    operation: op,
    tool,
    units: 'mm',
    heightMap,
    stockMap,
    nominalAp: 0.5,
    nominalStepover: 0.9,
  })
  const asyncB = await applyFinishSurfaceChipLoadFeedAsync(
    {
      moves: continuousMoves,
      operation: op,
      tool,
      units: 'mm',
      heightMap,
      stockMap,
      nominalAp: 0.5,
      nominalStepover: 0.9,
    },
    { surfaceBatchPool: pool.provider, contextKey: 'clf-test-b' },
  )
  assert.deepEqual(asyncB.moves, syncB.moves, 'chipLoadFeedAsync (contiguous polyline) must match sync moves bit-for-bit')
  assert.deepEqual(asyncB.moveChipLoadRatio, syncB.moveChipLoadRatio, 'chipLoadFeedAsync (contiguous polyline) ratio must match')

  // Mutate stockMap in place and verify exact contextKey invalidation
  stockMap.stockZ[Math.floor(stockMap.stockZ.length / 2)] = 15.0
  const syncMut = applyFinishSurfaceChipLoadFeed({
    moves: movesWithRapids,
    operation: op,
    tool,
    units: 'mm',
    heightMap,
    stockMap,
    nominalAp: 0.5,
    nominalStepover: 0.9,
  })
  const asyncMut = await applyFinishSurfaceChipLoadFeedAsync(
    {
      moves: movesWithRapids,
      operation: op,
      tool,
      units: 'mm',
      heightMap,
      stockMap,
      nominalAp: 0.5,
      nominalStepover: 0.9,
    },
    { surfaceBatchPool: pool.provider, contextKey: 'clf-test-a' },
  )
  assert.deepEqual(asyncMut.moves, syncMut.moves, 'chipLoadFeedAsync must invalidate worker setup when stockMap mutates')

  console.log('  PASS: applyFinishSurfaceChipLoadFeedAsync rapid-reset, contiguous hysteresis & invalidation parity')
}

async function testBuildHeightMapAsyncParity(pool: TestPoolHandle): Promise<void> {
  // 160x160x2 = 51,200 triangles (>= HEIGHTMAP_PARALLEL_MIN_TRIS),
  // 360x360 = 129,600 cells (>= HEIGHTMAP_PARALLEL_MIN_CELLS).
  const nx = 160
  const ny = 160
  assert.ok(nx * ny * 2 >= HEIGHTMAP_PARALLEL_MIN_TRIS)
  const mesh = buildDenseGridMesh(nx, ny, 36, 36, (x, y) => {
    const ridge = Math.abs(x - 18.025) < 0.04 ? 14 : 0
    return 4 + 3 * Math.sin(x * 0.25) * Math.cos(y * 0.25) + ridge
  })
  const bbox = { minX: 0, maxX: 36, minY: 0, maxY: 36 }
  const cellSize = 0.1
  assert.ok((36 / cellSize) * (36 / cellSize) >= HEIGHTMAP_PARALLEL_MIN_CELLS)

  const syncHm = buildHeightMap(mesh.positions, mesh.index, bbox, cellSize, { trackCellRise: true })
  const sabHm = await buildHeightMapAsync(
    mesh.positions,
    mesh.index,
    bbox,
    cellSize,
    { trackCellRise: true },
    { surfaceBatchPool: pool.provider, contextKey: 'hm-sab-parity' },
  )
  const nonSabHm = await buildHeightMapAsync(
    mesh.positions,
    mesh.index,
    bbox,
    cellSize,
    { trackCellRise: true },
    { surfaceBatchPool: pool.provider, contextKey: 'hm-nonsab-parity', forceNonSab: true },
  )

  assert.ok(
    (pool.kernelCounts.get(SURFACE_KERNEL_IDS.heightMapBands) ?? 0) >= 2,
    'buildHeightMapAsync must dispatch surface:heightmap-bands for both SAB and non-SAB runs',
  )
  assert.equal(sabHm.width, syncHm.width)
  assert.equal(sabHm.height, syncHm.height)
  assert.equal(sabHm.cellRise, syncHm.cellRise, 'SAB heightMap cellRise must match sync')
  assert.equal(nonSabHm.cellRise, syncHm.cellRise, 'non-SAB heightMap cellRise must match sync')
  for (let i = 0; i < syncHm.data.length; i += 1) {
    assert.equal(sabHm.data[i], syncHm.data[i], `SAB heightMap mismatch at cell ${i}`)
    assert.equal(nonSabHm.data[i], syncHm.data[i], `non-SAB heightMap mismatch at cell ${i}`)
  }

  // Test wallTriangleStart parity (wallCoverage + modelOnly)
  const wallStart = Math.floor((mesh.index.length / 3) * 0.8)
  const syncWall = buildHeightMap(mesh.positions, mesh.index, bbox, cellSize, { wallTriangleStart: wallStart })
  const sabWall = await buildHeightMapAsync(
    mesh.positions,
    mesh.index,
    bbox,
    cellSize,
    { wallTriangleStart: wallStart },
    { surfaceBatchPool: pool.provider, contextKey: 'hm-wall-sab' },
  )
  const nonSabWall = await buildHeightMapAsync(
    mesh.positions,
    mesh.index,
    bbox,
    cellSize,
    { wallTriangleStart: wallStart },
    { surfaceBatchPool: pool.provider, contextKey: 'hm-wall-nonsab', forceNonSab: true },
  )
  assert.deepEqual(sabWall.wallCoverage, syncWall.wallCoverage, 'SAB wallCoverage must match sync')
  assert.deepEqual(nonSabWall.wallCoverage, syncWall.wallCoverage, 'non-SAB wallCoverage must match sync')
  for (let i = 0; i < syncWall.data.length; i += 1) {
    assert.equal(sabWall.data[i], syncWall.data[i], `SAB wall data mismatch at ${i}`)
    assert.equal(nonSabWall.data[i], syncWall.data[i], `non-SAB wall data mismatch at ${i}`)
    assert.equal(sabWall.modelOnly![i], syncWall.modelOnly![i], `SAB modelOnly mismatch at ${i}`)
    assert.equal(nonSabWall.modelOnly![i], syncWall.modelOnly![i], `non-SAB modelOnly mismatch at ${i}`)
  }

  // Test getCachedHeightMapAsync caching + exact invalidation on interior Z perturbation
  clearWorkerGeometryCache()
  const host: FinishSurfaceParallelCacheHost = {}
  const hm1 = await getCachedHeightMapAsync(host, mesh.positions, mesh.index, bbox, cellSize, {
    surfaceBatchPool: pool.provider,
    contextKey: 'hm-cache-test',
  })
  const hm2 = await getCachedHeightMapAsync(host, mesh.positions, mesh.index, bbox, cellSize, {
    surfaceBatchPool: pool.provider,
    contextKey: 'hm-cache-test',
  })
  assert.equal(hm2, hm1, 'getCachedHeightMapAsync must return cached HeightMap on warm hit')

  const mutatedPos = new Float32Array(mesh.positions)
  mutatedPos[Math.floor(mutatedPos.length / 2) - (Math.floor(mutatedPos.length / 2) % 3) + 2] += 2.5
  const hm3 = await getCachedHeightMapAsync({}, mutatedPos, mesh.index, bbox, cellSize, {
    surfaceBatchPool: pool.provider,
    contextKey: 'hm-cache-test',
  })
  assert.notEqual(hm3, hm1, 'getCachedHeightMapAsync must invalidate on interior Z perturbation')

  // Regression: repeated buildHeightMapAsync calls with identical contextKey must write to
  // their own fresh SABs (never reusing a stale SAB cached on setup).
  const hmRepeat1 = await buildHeightMapAsync(mesh.positions, mesh.index, bbox, cellSize, undefined, {
    surfaceBatchPool: pool.provider,
    contextKey: 'hm-repeat-sab',
  })
  const hmRepeat2 = await buildHeightMapAsync(mesh.positions, mesh.index, bbox, cellSize, undefined, {
    surfaceBatchPool: pool.provider,
    contextKey: 'hm-repeat-sab',
  })
  assert.notEqual(hmRepeat2.data, hmRepeat1.data)
  for (let i = 0; i < hmRepeat1.data.length; i += 1) {
    assert.equal(hmRepeat2.data[i], hmRepeat1.data[i], `repeated SAB heightmap mismatch at ${i}`)
  }

  // Regression: partial options.window crossing horizontal row-band boundaries must match sync.
  const winOpts = { window: { minRow: 45, maxRow: 315, minCol: 30, maxCol: 330 }, trackCellRise: true }
  const syncWin = buildHeightMap(mesh.positions, mesh.index, bbox, cellSize, winOpts)
  const asyncWin = await buildHeightMapAsync(mesh.positions, mesh.index, bbox, cellSize, winOpts, {
    surfaceBatchPool: pool.provider,
    contextKey: 'hm-window-parity',
  })
  assert.equal(asyncWin.cellRise, syncWin.cellRise, 'windowed cellRise must match sync')
  for (let i = 0; i < syncWin.data.length; i += 1) {
    assert.equal(asyncWin.data[i], syncWin.data[i], `windowed heightmap mismatch at ${i}`)
  }

  console.log('  PASS: buildHeightMapAsync SAB vs. non-SAB, wallCoverage & cache invalidation parity')
}

async function testSharedExactCutterSupportAndDeferredBallContact(pool: TestPoolHandle): Promise<void> {
  clearWorkerGeometryCache()
  const project = newProject('SharedSoaSupportTest', 'inch')
  const ballToolRecord: Tool = {
    ...defaultTool('inch', 1),
    id: 'ball-quarter',
    type: 'ball_endmill',
    diameter: 0.25,
    cornerRadius: 0.125,
  }
  const tbnToolRecord: Tool = {
    ...defaultTool('inch', 2),
    id: 'tbn-16th',
    type: 'tapered_ball_endmill',
    diameter: 0.25,
    tipRadius: 0.03125,
    taperAngle: 5,
    cuttingLength: 1.0,
  }
  const ballTool = normalizeToolForProject(ballToolRecord, project)
  const tbnTool = normalizeToolForProject(tbnToolRecord, project)

  // Step cliff mesh so ExactCutterSupport activates
  const mesh = buildDenseGridMesh(40, 40, 4, 4, (x, y) => (x > 1.5 && x < 2.5 && y > 1.5 && y < 2.5 ? 0.6 : 0.1))
  const hm = buildHeightMap(mesh.positions, mesh.index, { minX: 0, maxX: 4, minY: 0, maxY: 4 }, 0.05)

  assert.equal(hasCachedExactCutterSupport(mesh, hm, ballTool), false)
  const ballSupport = buildExactCutterSupport(mesh, hm, ballTool)
  assert.ok(ballSupport !== null)
  const hitsBeforeCheck = getWorkerGeometryCacheStats().hits
  assert.equal(hasCachedExactCutterSupport(mesh, hm, ballTool), true)
  assert.equal(
    getWorkerGeometryCacheStats().hits,
    hitsBeforeCheck,
    'hasCachedExactCutterSupport must not mutate cache hit stats',
  )

  const bytesAfterBall = getWorkerGeometryCacheStats().residentBytes
  const tbnSupport = buildExactCutterSupport(mesh, hm, tbnTool)
  assert.ok(tbnSupport !== null)
  assert.equal(hasCachedExactCutterSupport(mesh, hm, tbnTool), true)
  const bytesAfterTbn = getWorkerGeometryCacheStats().residentBytes

  // Sharing the WASM SoA handle means adding the second tool with identical outerRadius
  // only adds its small nearBlock/metadata overhead, not a second full SoA upload.
  assert.ok(
    bytesAfterTbn - bytesAfterBall < bytesAfterBall * 0.5,
    `expected shared SoA handle reuse (afterBall=${bytesAfterBall}, afterTbn=${bytesAfterTbn})`,
  )

  // Interleaved LRU eviction regression: evict ballSupport (initial owner) while tbnSupport
  // remains cached; residentBytes must transfer ownership to tbnSupport and the shared
  // WASM handle must remain valid for tbnSupport queries.
  const tbnBeforeEvictZ = tbnSupport.tipZAt(2.0, 2.0, 0.1)
  const fillerBytes = Math.floor(WORKER_GEOMETRY_CACHE_MAX_BYTES * 0.6)
  getOrBuildCachedArtifact('filler-a', () => ({ id: 'a' }), { estimateBytes: () => fillerBytes })
  // Touch tbnSupport to keep it MRU while ballSupport is oldest
  assert.ok(buildExactCutterSupport(mesh, hm, tbnTool) !== null)
  getOrBuildCachedArtifact('filler-b', () => ({ id: 'b' }), { estimateBytes: () => fillerBytes - bytesAfterTbn })
  // Now ballSupport (oldest) should be evicted while tbnSupport + filler-b remain resident
  assert.equal(hasCachedExactCutterSupport(mesh, hm, ballTool), false, 'ballSupport should have been evicted')
  assert.equal(hasCachedExactCutterSupport(mesh, hm, tbnTool), true, 'tbnSupport should still be resident')
  assert.equal(tbnSupport.tipZAt(2.0, 2.0, 0.1), tbnBeforeEvictZ, 'tbnSupport query must remain exact after owner eviction')
  const bytesAfterOwnerEvict = getWorkerGeometryCacheStats().residentBytes
  assert.ok(
    bytesAfterOwnerEvict >= (fillerBytes - bytesAfterTbn) + bytesAfterBall * 0.9,
    `residentBytes must retain shared handle weight after owner eviction (got ${bytesAfterOwnerEvict})`,
  )

  // Deferred single-pass ballContactTelemetry parity against synchronous computeOperationToolpath
  const { project: surfProj, operation } = surfaceTestProject(mesh, 0.25)
  surfProj.meta = { ...surfProj.meta, units: 'inch' }
  const syncEnv = computeOperationToolpath(surfProj, operation)
  const asyncEnv = await computeOperationToolpathAsync(surfProj, operation, {
    surfaceBatchPool: pool.provider,
    contextKey: 'deferred-bc-parity',
  })
  assert.ok(syncEnv !== null && asyncEnv !== null)
  assert.equal(asyncEnv.result.moves.length, syncEnv.result.moves.length)
  assert.deepEqual(asyncEnv.result.warnings, syncEnv.result.warnings)
  assert.deepEqual(
    asyncEnv.result.ballContactTelemetry?.moveContactAngles,
    syncEnv.result.ballContactTelemetry?.moveContactAngles,
    'deferred single-pass ballContactTelemetry must match sync',
  )
  assert.deepEqual(
    asyncEnv.result.ballContactTelemetry?.latitudeBins,
    syncEnv.result.ballContactTelemetry?.latitudeBins,
    'deferred single-pass latitudeBins must match sync',
  )

  console.log('  PASS: shared ExactCutterSupport SoA reuse, hasCachedExactCutterSupport & deferred ballContact parity')
}

function testFiniteKernelPayloadInvariants(): void {
  // 1. ChipLoadFeed kernel must never emit NaN/Infinity for non-fed moves (both modes)
  const clf = createChipLoadFeedKernelInstance({
    mode: 'engagement',
    tool: { type: 'ball_endmill', radius: 2, vBitAngle: null, taperedBall: null },
    apNominal: 1,
    nominalStepover: 0.5,
    slotScale: 0.25,
    maxAllowedScale: 1,
    effectiveBoostEnabled: false,
    upwardHoldDistance: 1,
  })
  const qRes = clf.run([{
    jobIndex: 0,
    payload: {
      startIndex: 0,
      count: 2,
      coords: new Float64Array([0, 0, 5, 1, 0, 5, 1, 0, 5, 2, 0, 5]),
      fedFlags: new Uint8Array([0, 1]),
      quantizeInWorker: true,
    },
  }])[0].payload
  assert.ok(qRes.finalScales && qRes.finalScales.every((v) => Number.isFinite(v)), 'quantized finalScales must be finite')
  assert.ok(qRes.finalScales[0] < 0 && qRes.finalScales[1] > 0)

  const uRes = clf.run([{
    jobIndex: 0,
    payload: {
      startIndex: 0,
      count: 2,
      coords: new Float64Array([0, 0, 5, 1, 0, 5, 1, 0, 5, 2, 0, 5]),
      fedFlags: new Uint8Array([0, 1]),
      quantizeInWorker: false,
    },
  }])[0].payload
  assert.ok(uRes.rawContinuousScales && uRes.rawContinuousScales.every((v) => Number.isFinite(v)), 'unquantized rawContinuousScales must be finite')
  assert.ok(uRes.rawContinuousScales[0] < 0 && uRes.rawContinuousScales[1] > 0)

  // 2. LinearMoveOptimize kernel must emit finite bounds (0) when all moves in chunk are dropped
  const lmo = createLinearMoveOptimizeKernelInstance({ version: 1 })
  const emptyRes = lmo.run([{
    jobIndex: 0,
    payload: {
      startIndex: 0,
      count: 2,
      coords: new Float64Array([1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6]),
      kinds: new Uint8Array([1, 1]),
      feedScales: null,
      feedScalePresent: null,
      sourceIds: null,
      rotaryA: null,
      rotaryAPresent: null,
    },
  }])[0].payload
  assert.equal(emptyRes.hasBounds, false)
  assert.equal(emptyRes.keptFromIdx.length, 0)
  for (const val of [emptyRes.minX, emptyRes.minY, emptyRes.minZ, emptyRes.maxX, emptyRes.maxY, emptyRes.maxZ]) {
    assert.ok(Number.isFinite(val), `empty-chunk bound must be finite (got ${val})`)
  }
  console.log('  PASS: finite kernel payload invariants (chipLoadFeed & linearMoveOptimize)')
}

async function main(): Promise<void> {
  await initMeshSimdWasm()
  const pool = createTestPool(false)
  const hostilePool = createTestPool(true)
  try {
    console.log('computeAccelV5Parity tests:')
    await testOptimizeLinearMovesAsyncParity(pool, hostilePool)
    await testChipLoadFeedAsyncParity(pool)
    await testBuildHeightMapAsyncParity(pool)
    await testSharedExactCutterSupportAndDeferredBallContact(pool)
    testFiniteKernelPayloadInvariants()
    console.log('All computeAccelV5Parity tests PASSED!')
  } finally {
    await pool.dispose()
    await hostilePool.dispose()
  }
}

void main().catch((err) => {
  console.error(err)
  process.exit(1)
})
