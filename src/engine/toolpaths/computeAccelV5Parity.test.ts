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
 * 1. `buildHeightMapAsync` & `getCachedHeightMapAsync` (SAB vs. non-SAB parity
 *    against `buildHeightMap`, thin-feature no-centre clip candidates straddling
 *    row bands, `wallTriangleStart`, `trackCellRise`, and exact cache invalidation).
 * 2. `ExactCutterSupport` shared `SoaMeshHandle` reuse across tools with matching
 *    `supportBucketRadius`, `hasCachedExactCutterSupport`, and exact invalidation.
 * 3. Deferred single-pass `analyzeBallContactAsync` parity in `computeOperationToolpathAsync`.
 */

import assert from 'node:assert/strict'
import { defaultTool, newProject, type Tool } from '../../types/project'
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
import { normalizeToolForProject } from './geometry'
import {
  clearWorkerGeometryCache,
  getOrBuildCachedArtifact,
  getWorkerGeometryCacheStats,
  WORKER_GEOMETRY_CACHE_MAX_BYTES,
} from './workerGeometryCache'
import { computeOperationToolpath, computeOperationToolpathAsync } from './generateOperation'
import { surfaceTestProject } from '../../test/surfaceSlopeFixtures'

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

async function main(): Promise<void> {
  await initMeshSimdWasm()
  const pool = createTestPool(false)
  try {
    console.log('computeAccelV5Parity tests:')
    await testBuildHeightMapAsyncParity(pool)
    await testSharedExactCutterSupportAndDeferredBallContact(pool)
    console.log('All computeAccelV5Parity tests PASSED!')
  } finally {
    await pool.dispose()
  }
}

void main().catch((err) => {
  console.error(err)
  process.exit(1)
})
