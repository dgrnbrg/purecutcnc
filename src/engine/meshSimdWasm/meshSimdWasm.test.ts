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
 * Dual-target WebAssembly Relaxed-SIMD / SIMD128 mesh kernel verification.
 *
 * Run with: npx tsx src/engine/meshSimdWasm/meshSimdWasm.test.ts
 */

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import {
  freeSoaMeshHandle,
  getMeshSimdMemoryStats,
  getMeshSimdTier,
  getSoaMeshHandleBytes,
  initMeshSimdWasm,
  isMeshSimdWasmReady,
  isSoaMeshHandleValid,
  queryExactCutterSupportBatchWasm,
  selectPreferredMeshSimdTier,
  setMeshSimdTierForTest,
  setRelaxedSimdValidatorForTest,
  sliceMeshBatchAtZsWasm,
  uploadSoaMeshHandle,
  validateRelaxedSimd,
  validateSimd128,
  type ExactSupportToolSpec,
  type MeshSimdTier,
} from './index'
import { clearImportedModelCaches } from '../importedMesh'
import { taperedBallGeometry } from '../../taperedBallGeometry'
import { buildExactCutterSupport } from '../toolpaths/exactCutterSupport'
import { buildHeightMap, smoothToolTipZAt } from '../toolpaths/finishSurfaceParallel'
import { buildMeshSliceIndex, sliceMeshAtLevelsBatch, sliceMeshAtZDetailed } from '../toolpaths/meshSlicing'
import type { NormalizedTool } from '../toolpaths/types'
import {
  WORKER_GEOMETRY_CACHE_MAX_BYTES,
  clearWorkerGeometryCache,
  getOrBuildCachedArtifact,
  getWorkerGeometryCacheStats,
} from '../toolpaths/workerGeometryCache'
import { cpuRatio, runPerfGate } from '../../test/cpuRatio'

const MAX_TOLERANCE_MM = 1e-6

function getActiveWasmTiers(): readonly ('relaxed' | 'simd128')[] {
  return validateRelaxedSimd() ? ['relaxed', 'simd128'] : ['simd128']
}

function getAllActiveTiers(): readonly MeshSimdTier[] {
  return [...getActiveWasmTiers(), 'ts']
}

const ball = (radius: number): NormalizedTool =>
  ({ type: 'ball_endmill', diameter: 2 * radius, radius, vBitAngle: null }) as NormalizedTool
const flat = (radius: number): NormalizedTool =>
  ({ type: 'flat_endmill', diameter: 2 * radius, radius, vBitAngle: null }) as NormalizedTool
const vBit = (radius: number, vBitAngle: number): NormalizedTool =>
  ({ type: 'v_bit', diameter: 2 * radius, radius, vBitAngle }) as NormalizedTool
const taperedBall = (
  outerRadius: number,
  tipRadius: number,
  taperAngle: number,
  cuttingLength: number,
): NormalizedTool => {
  const profile = taperedBallGeometry({ diameter: 2 * outerRadius, tipRadius, taperAngle, cuttingLength })!
  return {
    type: 'tapered_ball_endmill',
    diameter: 2 * outerRadius,
    radius: outerRadius,
    vBitAngle: null,
    cuttingLength,
    taperedBall: profile,
  } as NormalizedTool
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function makeReliefMesh(
  nx: number,
  ny: number,
  size: number,
  heightFn: (x: number, y: number) => number,
): { positions: Float32Array; index: Uint32Array } {
  const positions: number[] = []
  const index: number[] = []
  for (let r = 0; r <= ny; r += 1) {
    const y = (r / ny) * size
    for (let c = 0; c <= nx; c += 1) {
      const x = (c / nx) * size
      positions.push(x, y, heightFn(x, y))
    }
  }
  const stride = nx + 1
  for (let r = 0; r < ny; r += 1) {
    for (let c = 0; c < nx; c += 1) {
      const a = r * stride + c
      const b = a + 1
      const d = a + stride
      const e = d + 1
      index.push(a, b, e, a, e, d)
    }
  }
  return { positions: new Float32Array(positions), index: new Uint32Array(index) }
}

function makePlateauWithWall(edge: number, topZ: number, floorZ: number): { positions: Float32Array; index: Uint32Array } {
  const quads: Array<Array<[number, number, number]>> = [
    [[0, 0, topZ], [edge, 0, topZ], [edge, 6, topZ], [0, 6, topZ]],
    [[edge, 0, floorZ], [10, 0, floorZ], [10, 6, floorZ], [edge, 6, floorZ]],
    [[edge, 0, floorZ], [edge, 6, floorZ], [edge, 6, topZ], [edge, 0, topZ]],
  ]
  const positions: number[] = []
  const index: number[] = []
  for (const quad of quads) {
    const off = positions.length / 3
    for (const corner of quad) positions.push(corner[0], corner[1], corner[2])
    index.push(off, off + 1, off + 2, off, off + 2, off + 3)
  }
  return { positions: new Float32Array(positions), index: new Uint32Array(index) }
}

function makeWallRing(count: number, radius: number, closed: boolean, zMin = -2, zMax = 2): { positions: Float32Array; index: Uint32Array } {
  const positions: number[] = []
  const index: number[] = []
  const pts: Array<[number, number]> = []
  for (let i = 0; i < count; i += 1) {
    const theta = (i / count) * Math.PI * 2
    pts.push([radius * Math.cos(theta), radius * Math.sin(theta)])
  }
  const quads = closed ? pts.length : pts.length - 1
  for (let i = 0; i < quads; i += 1) {
    const a = pts[i]
    const b = pts[(i + 1) % pts.length]
    const off = positions.length / 3
    positions.push(a[0], a[1], zMin, b[0], b[1], zMin, b[0], b[1], zMax, a[0], a[1], zMax)
    index.push(off, off + 1, off + 2, off, off + 2, off + 3)
  }
  return { positions: new Float32Array(positions), index: new Uint32Array(index) }
}

test('dual WASM binaries validate, stay under 150 KB, and probe Relaxed-SIMD fallback cleanly', async () => {
  const simdBytes = readFileSync(new URL('./mesh_kernel_simd128.wasm', import.meta.url))
  const relaxedBytes = readFileSync(new URL('./mesh_kernel_relaxed.wasm', import.meta.url))
  assert.ok(simdBytes.byteLength > 1000 && simdBytes.byteLength < 153600, `simd128 size ${simdBytes.byteLength}`)
  assert.ok(relaxedBytes.byteLength > 1000 && relaxedBytes.byteLength < 153600, `relaxed size ${relaxedBytes.byteLength}`)
  assert.equal(WebAssembly.validate(simdBytes), true)
  assert.equal(validateSimd128(), true)

  const relaxedSupported = validateRelaxedSimd()
  const expectedDefaultTier: MeshSimdTier = relaxedSupported ? 'relaxed' : 'simd128'
  if (relaxedSupported) {
    assert.equal(WebAssembly.validate(relaxedBytes), true)
  } else {
    assert.equal(selectPreferredMeshSimdTier(), 'simd128')
  }

  const detectedTier = await initMeshSimdWasm()
  assert.equal(detectedTier, expectedDefaultTier)
  assert.equal(getMeshSimdTier(), expectedDefaultTier)

  // Mutation 3 / P1-1 verification: forcing validateRelaxedSimd() === false selects simd128 cleanly
  // and setMeshSimdTierForTest('relaxed') falls back to simd128 without returning null handles.
  setRelaxedSimdValidatorForTest(() => false)
  try {
    assert.equal(validateRelaxedSimd(), false)
    assert.equal(selectPreferredMeshSimdTier(), 'simd128')
    assert.equal(getMeshSimdTier(), 'simd128')
    setMeshSimdTierForTest('relaxed')
    assert.equal(getMeshSimdTier(), 'simd128')
    assert.equal(isMeshSimdWasmReady(), true)

    const mesh = makePlateauWithWall(5.09, 3, 0)
    const handle = uploadSoaMeshHandle(mesh.positions, mesh.index, { supportBucketRadius: 1 })
    assert.equal(handle.tier, 'simd128')
    assert.ok(handle.wasmPtr !== 0)
    assert.equal(isSoaMeshHandleValid(handle), true)
    const sliceRes = sliceMeshBatchAtZsWasm(handle, [1.5])
    assert.ok(sliceRes !== null && sliceRes.length === 1)
    const batchRes = queryExactCutterSupportBatchWasm(
      handle,
      new Float64Array([5.99]),
      new Float64Array([3]),
      new Float64Array([-Infinity]),
      { type: 'ball_endmill', radius: 1 },
    )
    assert.ok(batchRes !== null)
    freeSoaMeshHandle(handle)

    const map = buildHeightMap(mesh.positions, mesh.index, { minX: 0, maxX: 10, minY: 0, maxY: 6 }, 0.2)
    const support = buildExactCutterSupport(mesh, map, ball(1))!
    assert.ok(support !== null)
    const exact = 3 - 1 + Math.sqrt(1 - 0.9 * 0.9)
    assert.ok(Math.abs(support.tipZAt(5.99, 3, -Infinity) - exact) <= MAX_TOLERANCE_MM)
  } finally {
    setMeshSimdTierForTest(null)
    setRelaxedSimdValidatorForTest(null)
    clearWorkerGeometryCache()
  }
  assert.equal(getMeshSimdTier(), expectedDefaultTier)
})

test('negative-Z non-multiple-of-4 remainder buckets (1, 2, 3 remainder lanes) match TS within 1e-6 mm', () => {
  // Explicitly tests meshes with 1, 2, 3, 5, 6, 7 triangles lying strictly below Z = 0
  // near (0, 0). Uninitialized 0.0 padding on remainder lanes 1..3 would lift Z to 0.0!
  for (const triCount of [1, 2, 3, 5, 6, 7]) {
    const positions: number[] = []
    const index: number[] = []
    for (let t = 0; t < triCount; t += 1) {
      const x0 = -0.8 + t * 0.25
      const y0 = -0.8 + (t % 3) * 0.25
      const zBase = -12.5 - t * 0.35
      const off = positions.length / 3
      positions.push(
        x0, y0, zBase,
        x0 + 0.4, y0, zBase + 0.15,
        x0 + 0.2, y0 + 0.4, zBase + 0.05,
      )
      index.push(off, off + 1, off + 2)
    }
    const mesh = { positions: new Float32Array(positions), index: new Uint32Array(index) }
    const map = buildHeightMap(mesh.positions, mesh.index, { minX: -2, maxX: 3, minY: -2, maxY: 3 }, 0.2)

    const tools = [ball(1.2), flat(1.2), vBit(1.2, 60), taperedBall(1.5, 0.4, 15, 2.0)]
    for (const tool of tools) {
      setMeshSimdTierForTest('ts')
      clearWorkerGeometryCache()
      const tsSupport = buildExactCutterSupport(mesh, map, tool)!
      const queries: Array<[number, number, number]> = [
        [0, 0, Number.NEGATIVE_INFINITY],
        [-0.2, 0.1, -20],
        [0.4, -0.3, -15],
        [-0.6, -0.6, Number.NEGATIVE_INFINITY],
      ]
      const expected = queries.map(([x, y, al]) => tsSupport.tipZAt(x, y, al))
      for (const z of expected) {
        assert.ok(z < -5, `negative-Z mesh must stay strictly below Z = 0 (got ${z})`)
      }

      for (const tier of getActiveWasmTiers()) {
        setMeshSimdTierForTest(tier)
        clearWorkerGeometryCache()
        const wasmSupport = buildExactCutterSupport(mesh, map, tool)!
        for (let q = 0; q < queries.length; q += 1) {
          const [x, y, al] = queries[q]
          const got = wasmSupport.tipZAt(x, y, al)
          assert.ok(
            Math.abs(got - expected[q]) <= MAX_TOLERANCE_MM,
            `triCount=${triCount} tool=${tool.type} tier=${tier} q=${q}: got ${got} vs ts ${expected[q]}`,
          )
          assert.ok(got < -5, `triCount=${triCount} tier=${tier} must not lift to 0 (got ${got})`)
        }
      }
    }
  }
  setMeshSimdTierForTest(null)
  clearWorkerGeometryCache()
})

test('10,000-query batch parity across cliff, edge, vertex, roof-crest, and tapered-ball across all 3 tiers', () => {
  // Combine a 30-degree roof crest, steep plateau wall, and smooth ramp in negative & positive Z
  const mesh = makeReliefMesh(40, 40, 40, (x, y) => {
    const roof = 10 - Math.abs(y - 20) * Math.tan((30 * Math.PI) / 180)
    const wall = x < 12.13 ? 12 : 2
    return (x < 18 ? wall : roof) - 3.5
  })
  const map = buildHeightMap(mesh.positions, mesh.index, { minX: 0, maxX: 40, minY: 0, maxY: 40 }, 0.5)

  const rand = mulberry32(20261213)
  const count = 10_000
  const xs = new Float64Array(count)
  const ys = new Float64Array(count)
  const atLeasts = new Float64Array(count)
  for (let i = 0; i < count; i += 1) {
    const x = 1 + rand() * 38
    const y = 1 + rand() * 38
    xs[i] = x
    ys[i] = y
    atLeasts[i] = i % 5 === 0 ? Number.NEGATIVE_INFINITY : smoothToolTipZAt(x, y, map, ball(2))
  }

  const tools = [
    ball(2.0),
    flat(1.5),
    vBit(1.8, 60),
    taperedBall(2.0, 0.5, 15, 2.0), // short-flute shank shoulder exercise
  ]

  for (const tool of tools) {
    setMeshSimdTierForTest('ts')
    clearWorkerGeometryCache()
    const tsSupport = buildExactCutterSupport(mesh, map, tool)!
    const tsBatch = tsSupport.tipZBatch!(xs, ys, atLeasts)

    for (const tier of getActiveWasmTiers()) {
      setMeshSimdTierForTest(tier)
      clearWorkerGeometryCache()
      const wasmSupport = buildExactCutterSupport(mesh, map, tool)!
      const wasmBatch = wasmSupport.tipZBatch!(xs, ys, atLeasts)

      let maxDiff = 0
      let shankMismatches = 0
      for (let i = 0; i < count; i += 1) {
        const tz = tsBatch.tipZs[i]
        const wz = wasmBatch.tipZs[i]
        if (Number.isFinite(tz) || Number.isFinite(wz)) {
          const diff = Math.abs(wz - tz)
          if (diff > maxDiff) maxDiff = diff
          assert.ok(diff <= MAX_TOLERANCE_MM, `tool=${tool.type} tier=${tier} i=${i}: diff ${diff} (wz=${wz}, tz=${tz})`)
          assert.ok(wz >= tz - MAX_TOLERANCE_MM, `downward gouge detected: wz=${wz} < tz=${tz}`)
        } else {
          assert.equal(wz, tz)
        }
        if (wasmBatch.shankHits[i] !== tsBatch.shankHits[i]) shankMismatches += 1
      }
      assert.equal(shankMismatches, 0, `tool=${tool.type} tier=${tier} shank mismatches: ${shankMismatches}`)
      assert.ok(maxDiff <= MAX_TOLERANCE_MM)

      // Direct queryExactCutterSupportBatchWasm parity on first 256 cliff points
      const handle = uploadSoaMeshHandle(mesh.positions, mesh.index, { supportBucketRadius: tool.radius })
      const spec: ExactSupportToolSpec = {
        type: tool.type as ExactSupportToolSpec['type'],
        radius: tool.radius,
        vBitAngle: tool.vBitAngle,
        taperedBall: tool.taperedBall,
      }
      const negInfs = new Float64Array(256).fill(Number.NEGATIVE_INFINITY)
      const directRes = queryExactCutterSupportBatchWasm(
        handle,
        xs.subarray(0, 256),
        ys.subarray(0, 256),
        negInfs,
        spec,
      )!
      for (let i = 0; i < 256; i += 1) {
        const tsVal = tsSupport.tipZAt(xs[i], ys[i], Number.NEGATIVE_INFINITY)
        assert.ok(Math.abs(directRes.tipZs[i] - tsVal) <= MAX_TOLERANCE_MM)
      }
      freeSoaMeshHandle(handle)
    }
  }

  setMeshSimdTierForTest(null)
  clearWorkerGeometryCache()
})

test('sliceMeshBatchAtZsWasm matches single-Z TS slicing across all 3 tiers and preserves #781 classification', () => {
  // Mesh with a closed pedestal + separated island + negative-Z span + open wall
  const relief = makeReliefMesh(16, 16, 10, (x, y) => Math.sin(x * 0.5) * Math.cos(y * 0.5) * 2 - 1)
  const closedBox = (() => {
    const p: number[] = []
    const idx: number[] = []
    const addBox = (x0: number, x1: number, y0: number, y1: number, z0: number, z1: number): void => {
      const off = p.length / 3
      p.push(
        x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0,
        x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1,
      )
      const f = [
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
        [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
      ]
      for (const tri of f) idx.push(off + tri[0], off + tri[1], off + tri[2])
    }
    addBox(0, 10, 0, 10, -5, 5)
    addBox(20, 26, 20, 26, -3, 3)
    return { positions: new Float32Array(p), index: new Uint32Array(idx) }
  })()

  const zLevels = [-4.2, -2.5, -0.5, 0.0, 1.75, 4.1, 7.0]

  for (let mIdx = 0; mIdx < 2; mIdx += 1) {
    const mesh = mIdx === 0 ? closedBox : relief
    const tsIndex = buildMeshSliceIndex(mesh.positions, mesh.index)
    const tsResults = zLevels.map((z) => sliceMeshAtZDetailed(tsIndex, z))

    for (const tier of getAllActiveTiers()) {
      setMeshSimdTierForTest(tier)
      const batchIndex = getOrBuildCachedArtifact(
        `slice-parity-${mIdx}-${tier}`,
        () => buildMeshSliceIndex(mesh.positions, mesh.index),
        { freeze: false, estimateBytes: () => 1024 },
      )
      const batchResults = sliceMeshAtLevelsBatch(batchIndex, zLevels)
      assert.equal(batchResults.length, zLevels.length)

      for (let i = 0; i < zLevels.length; i += 1) {
        const expected = tsResults[i]
        const actual = batchResults[i]
        assert.equal(actual.segmentCount, expected.segmentCount, `tier=${tier} z=${zLevels[i]} segmentCount`)
        assert.equal(actual.openChainCount, expected.openChainCount, `tier=${tier} z=${zLevels[i]} openChainCount`)
        assert.equal(actual.polygons.length, expected.polygons.length, `tier=${tier} z=${zLevels[i]} poly count`)
        for (let p = 0; p < expected.polygons.length; p += 1) {
          assert.equal(actual.polygons[p].length, expected.polygons[p].length)
          for (let v = 0; v < expected.polygons[p].length; v += 1) {
            assert.ok(Math.abs(actual.polygons[p][v][0] - expected.polygons[p][v][0]) <= MAX_TOLERANCE_MM)
            assert.ok(Math.abs(actual.polygons[p][v][1] - expected.polygons[p][v][1]) <= MAX_TOLERANCE_MM)
          }
        }
      }
    }
  }

  setMeshSimdTierForTest(null)
  clearWorkerGeometryCache()
})

test('#689 10,000-edge open-ring split stitches in linear O(E) work in WASM', () => {
  const edges = 10_000
  const openMesh = makeWallRing(edges + 1, 20, false)
  const closedMesh = makeWallRing(edges, 20, true)

  for (const tier of getActiveWasmTiers()) {
    setMeshSimdTierForTest(tier)
    const openHandle = uploadSoaMeshHandle(openMesh.positions, openMesh.index)
    const closedHandle = uploadSoaMeshHandle(closedMesh.positions, closedMesh.index)

    const openRes = sliceMeshBatchAtZsWasm(openHandle, [0])![0]
    const closedRes = sliceMeshBatchAtZsWasm(closedHandle, [0])![0]
    assert.equal(openRes.segmentCount, closedRes.segmentCount)
    assert.equal(openRes.openChainCount, 1, `tier=${tier}: 10,000-edge open ring must stitch into 1 open chain`)
    assert.equal(closedRes.openChainCount, 0)
    assert.equal(closedRes.polygons.length, 1)

    // Warm up V8 Liftoff -> TurboFan tier-up before cpuRatio measurement (docs/PERF_ASSERTIONS.md)
    for (let w = 0; w < 5; w += 1) {
      sliceMeshBatchAtZsWasm(openHandle, [0])
      sliceMeshBatchAtZsWasm(closedHandle, [0])
    }

    runPerfGate(`#689 10k-edge open ring linear stitch (${tier})`, () => {
      const { ratio, subjectMs, referenceMs } = cpuRatio(
        { run: () => { sliceMeshBatchAtZsWasm(openHandle, [0]) } },
        { run: () => { sliceMeshBatchAtZsWasm(closedHandle, [0]) } },
      )
      assert.ok(
        ratio <= 2.5,
        `${tier} open/closed ratio ${ratio.toFixed(2)}x (${subjectMs.toFixed(2)}ms vs ${referenceMs.toFixed(2)}ms) exceeds 2.5x`,
      )
    })

    freeSoaMeshHandle(openHandle)
    freeSoaMeshHandle(closedHandle)
  }
  setMeshSimdTierForTest(null)
  clearWorkerGeometryCache()
})

test('workerGeometryCache 128 MiB LRU eviction and clearImportedModelCaches immediately free WASM mesh handles', () => {
  clearWorkerGeometryCache()
  setMeshSimdTierForTest('relaxed')
  const baselineBytes = getMeshSimdMemoryStats().allocatedBytes

  // Build several ExactCutterSupport artifacts and also verify explicit handle LRU eviction hook
  const mesh = makeReliefMesh(100, 100, 40, (x, y) => Math.sin(x * 0.2) + Math.cos(y * 0.2) + (x < 20 ? 5 : 0))
  const map = buildHeightMap(mesh.positions, mesh.index, { minX: 0, maxX: 40, minY: 0, maxY: 40 }, 0.4)
  const support = buildExactCutterSupport(mesh, map, ball(2))!
  assert.ok(support !== null)
  const afterSupportStats = getMeshSimdMemoryStats()
  assert.ok(afterSupportStats.allocatedBytes > baselineBytes, 'WASM handle bytes must be accounted')
  assert.ok(afterSupportStats.activeHandleCount >= 1)

  // Force LRU eviction across 128 MiB budget with a WASM handle attached via onEvict
  const handleA = uploadSoaMeshHandle(mesh.positions, mesh.index, { supportBucketRadius: 2 })
  const bytesA = getSoaMeshHandleBytes(handleA)
  assert.ok(bytesA > 0)
  assert.equal(isSoaMeshHandleValid(handleA), true)

  const chunkBytes = 50 * 1024 * 1024 // 50 MiB each: 3rd insert (150 MiB) > 128 MiB evicts first
  getOrBuildCachedArtifact(
    'wasm-lru-A',
    () => ({ handle: handleA }),
    {
      estimateBytes: () => chunkBytes,
      freeze: false,
      onEvict: (entry) => freeSoaMeshHandle(entry.handle),
    },
  )
  getOrBuildCachedArtifact('wasm-lru-B', () => ({ pad: 1 }), { estimateBytes: () => chunkBytes })
  assert.equal(isSoaMeshHandleValid(handleA), true)

  // Inserting C evicts 'exactCutterSupport' (oldest) and/or 'wasm-lru-A'
  getOrBuildCachedArtifact('wasm-lru-C', () => ({ pad: 2 }), { estimateBytes: () => chunkBytes })
  getOrBuildCachedArtifact('wasm-lru-D', () => ({ pad: 3 }), { estimateBytes: () => chunkBytes })
  assert.equal(isSoaMeshHandleValid(handleA), false, 'LRU eviction must immediately free WASM mesh handle')
  assert.equal(getSoaMeshHandleBytes(handleA), 0)
  assert.ok(getWorkerGeometryCacheStats().evictions >= 1)

  // Clearing caches frees all remaining WASM mesh handles to zero
  const meshIdx = buildMeshSliceIndex(mesh.positions, mesh.index)
  getOrBuildCachedArtifact('slice-idx-test', () => meshIdx, { freeze: false, estimateBytes: () => 1024 })
  sliceMeshAtLevelsBatch(meshIdx, [0.5, 1.5, 2.5])
  assert.ok(getMeshSimdMemoryStats().allocatedBytes > baselineBytes)

  clearImportedModelCaches()
  const finalStats = getMeshSimdMemoryStats()
  assert.equal(finalStats.allocatedBytes, baselineBytes, 'clearImportedModelCaches must free all cached WASM bytes')
  assert.equal(finalStats.activeHandleCount, 0)
  assert.equal(getWorkerGeometryCacheStats().residentBytes, 0)

  // Also verify standalone buildMeshSliceIndex handles (not cached via getOrBuildCachedArtifact)
  // are freed immediately by clearWorkerGeometryCache().
  const standaloneIdx = buildMeshSliceIndex(mesh.positions, mesh.index)
  sliceMeshAtLevelsBatch(standaloneIdx, [0.5, 1.5])
  assert.ok(getMeshSimdMemoryStats().activeHandleCount >= 1)
  clearWorkerGeometryCache()
  assert.equal(getMeshSimdMemoryStats().activeHandleCount, 0)
  assert.equal(getMeshSimdMemoryStats().allocatedBytes, baselineBytes)

  setMeshSimdTierForTest(null)
  clearWorkerGeometryCache()
})

test('oversized > 128 MiB ExactCutterSupport does not leak WASM handles and falls back accurately', () => {
  clearWorkerGeometryCache()
  setMeshSimdTierForTest('relaxed')
  const baselineBytes = getMeshSimdMemoryStats().allocatedBytes

  // First verify wide spanning triangles stay compact via wide_blocks (< 16 MiB).
  const wideTriPos: number[] = []
  const wideTriIdx: number[] = []
  for (let t = 0; t < 600; t += 1) {
    const vOff = wideTriPos.length / 3
    wideTriPos.push(-30, -30, -2, 30, 30, -2, -30, 30, -2)
    wideTriIdx.push(vOff, vOff + 1, vOff + 2)
  }
  const wideMesh = { positions: new Float32Array(wideTriPos), index: new Uint32Array(wideTriIdx) }
  const wideHandle = uploadSoaMeshHandle(wideMesh.positions, wideMesh.index, { supportBucketRadius: 1 })
  assert.ok(getSoaMeshHandleBytes(wideHandle) < 16 * 1024 * 1024, 'wide spanning triangles must stay compact')
  freeSoaMeshHandle(wideHandle)

  // Build a 120,000-triangle mesh on [-30, 30]^2 where each triangle spans ~7x7=49
  // buckets (<= 64 wide threshold) to push TriBlock4 allocation > 128 MiB for radius=1.
  const triCount = 120_000
  const pos = new Float32Array(triCount * 9)
  const idx = new Uint32Array(triCount * 3)
  for (let t = 0; t < triCount; t += 1) {
    const pOff = t * 9
    const iOff = t * 3
    if (t === 0) {
      pos[pOff] = -0.5; pos[pOff + 1] = -0.5; pos[pOff + 2] = 6
      pos[pOff + 3] = 0.5; pos[pOff + 4] = -0.5; pos[pOff + 5] = 6
      pos[pOff + 6] = 0; pos[pOff + 7] = 0.5; pos[pOff + 8] = 8
    } else {
      const gx = ((t % 350) / 350) * 56 - 29
      const gy = (Math.floor(t / 350) / 350) * 56 - 29
      const z = 1 + (t % 5) * 0.2
      pos[pOff] = gx; pos[pOff + 1] = gy; pos[pOff + 2] = z
      pos[pOff + 3] = gx + 1.4; pos[pOff + 4] = gy; pos[pOff + 5] = z + 0.3
      pos[pOff + 6] = gx; pos[pOff + 7] = gy + 1.4; pos[pOff + 8] = z + 0.5
    }
    idx[iOff] = iOff; idx[iOff + 1] = iOff + 1; idx[iOff + 2] = iOff + 2
  }
  const bigMesh = { positions: pos, index: idx }
  const probeHandle = uploadSoaMeshHandle(bigMesh.positions, bigMesh.index, { supportBucketRadius: 1 })
  const probeBytes = getSoaMeshHandleBytes(probeHandle)
  freeSoaMeshHandle(probeHandle)
  assert.ok(
    probeBytes > WORKER_GEOMETRY_CACHE_MAX_BYTES,
    `fixture must exceed 128 MiB cache cap (got ${probeBytes} bytes)`,
  )

  const map = buildHeightMap(bigMesh.positions, bigMesh.index, { minX: -30, maxX: 30, minY: -30, maxY: 30 }, 0.5)
  setMeshSimdTierForTest('ts')
  clearWorkerGeometryCache()
  const tsSupport = buildExactCutterSupport(bigMesh, map, ball(1))!
  const zTs = tsSupport.tipZAt(0, 0, Number.NEGATIVE_INFINITY)

  setMeshSimdTierForTest('relaxed')
  clearWorkerGeometryCache()
  const support = buildExactCutterSupport(bigMesh, map, ball(1))
  assert.ok(support !== null)

  // Support must still produce exact heights matching TS fallback while holding zero leaked WASM handles
  assert.equal(getMeshSimdMemoryStats().activeHandleCount, 0, 'oversized > 128 MiB support must release WASM handle before returning')
  const zAtCenter = support.tipZAt(0, 0, Number.NEGATIVE_INFINITY)
  assert.ok(Number.isFinite(zAtCenter) && Math.abs(zAtCenter - zTs) <= MAX_TOLERANCE_MM, `expected exact match to TS ${zTs}, got ${zAtCenter}`)

  clearImportedModelCaches()
  const afterClear = getMeshSimdMemoryStats()
  assert.equal(afterClear.activeHandleCount, 0, 'oversized > 128 MiB support must leave zero active WASM handles')
  assert.equal(afterClear.allocatedBytes, baselineBytes, 'oversized > 128 MiB support must leave zero leaked WASM bytes')

  setMeshSimdTierForTest(null)
  clearWorkerGeometryCache()
})

test('double-precision spatial bucket sizing matches TS across non-binary32 radii near multi-cell boundaries', () => {
  clearWorkerGeometryCache()
  // Use non-binary32 radii (1.2 and 0.9) with > 1000 triangles across a wide span so
  // bucket = max(r / 8, min(r, maxSpan / 256)) exercises multi-cell arithmetic.
  const grid = makeReliefMesh(30, 30, 72, (x, y) => (x > 36 && x < 38 ? 10 : Math.sin(x * 0.1) + Math.cos(y * 0.1)))
  // Add a sharp vertical wall triangle sitting right near a fractional bucket boundary (~50 cells out)
  const extraPos = new Float32Array(grid.positions.length + 9)
  extraPos.set(grid.positions)
  const baseV = grid.positions.length / 3
  const wallX = 1.2 * 43 + 1e-7
  extraPos.set([wallX, 20, 0, wallX, 30, 0, wallX, 25, 14], grid.positions.length)
  const extraIdx = new Uint32Array(grid.index.length + 3)
  extraIdx.set(grid.index)
  extraIdx.set([baseV, baseV + 1, baseV + 2], grid.index.length)

  const mesh = { positions: extraPos, index: extraIdx }
  const map = buildHeightMap(mesh.positions, mesh.index, { minX: 0, maxX: 72, minY: 0, maxY: 72 }, 0.4)

  for (const r of [1.2, 0.9]) {
    const tool = ball(r)
    setMeshSimdTierForTest('ts')
    clearWorkerGeometryCache()
    const tsSupport = buildExactCutterSupport(mesh, map, tool)!

    const probeXs = [wallX - r + 1e-6, wallX - r * 0.5, wallX, wallX + r * 0.5, wallX + r - 1e-6]
    const probeYs = [22, 25, 28]

    for (const tier of getActiveWasmTiers()) {
      setMeshSimdTierForTest(tier)
      clearWorkerGeometryCache()
      const wasmSupport = buildExactCutterSupport(mesh, map, tool)!
      for (const py of probeYs) {
        for (const px of probeXs) {
          const zWasm = wasmSupport.tipZAt(px, py, Number.NEGATIVE_INFINITY)
          const zTs = tsSupport.tipZAt(px, py, Number.NEGATIVE_INFINITY)
          assert.ok(
            Math.abs(zWasm - zTs) <= MAX_TOLERANCE_MM,
            `r=${r} tier=${tier} (${px}, ${py}): wasm=${zWasm} ts=${zTs}`,
          )
        }
      }
    }
  }

  setMeshSimdTierForTest(null)
  clearWorkerGeometryCache()
})

test('interleaved simd128/relaxed batch staging growth, direct Float64Array fast path, and extreme-slope hypot parity', () => {
  clearWorkerGeometryCache()
  const baselineBytes = getMeshSimdMemoryStats().allocatedBytes

  // Mesh with steep near-vertical wall triangles (large |gx, gy|) and tiny edges
  const mesh = makeReliefMesh(20, 20, 12, (x, y) => (x > 5.01 && x < 5.02 ? 15 : x > 5.02 ? 10 : Math.sin(x) + Math.cos(y)))
  const map = buildHeightMap(mesh.positions, mesh.index, { minX: 0, maxX: 12, minY: 0, maxY: 12 }, 0.3)
  const tool = taperedBall(1.5, 0.4, 15, 1.5)

  setMeshSimdTierForTest('ts')
  clearWorkerGeometryCache()
  const tsSupport = buildExactCutterSupport(mesh, map, tool)!

  setMeshSimdTierForTest('simd128')
  const hSimd = uploadSoaMeshHandle(mesh.positions, mesh.index, { supportBucketRadius: 1.5 })
  setMeshSimdTierForTest('relaxed')
  const hRelaxed = uploadSoaMeshHandle(mesh.positions, mesh.index, { supportBucketRadius: 1.5 })

  const spec: ExactSupportToolSpec = {
    type: 'tapered_ball_endmill',
    radius: 1.5,
    vBitAngle: null,
    taperedBall: tool.taperedBall,
  }

  try {
    // Grow staging sizes 16 -> 512 -> 2048 -> 32 across both WASM memory instances interleaved
    for (const count of [16, 512, 2048, 32]) {
      const xs = new Float64Array(count)
      const ys = new Float64Array(count)
      const als = new Float64Array(count).fill(Number.NEGATIVE_INFINITY)
      for (let i = 0; i < count; i += 1) {
        xs[i] = 3.5 + (i / count) * 3.5
        ys[i] = 1.0 + ((i * 17) % 100) * 0.1
      }

      setMeshSimdTierForTest('simd128')
      const simdBatch = queryExactCutterSupportBatchWasm(hSimd, xs, ys, als, spec)!
      setMeshSimdTierForTest('relaxed')
      const relaxedBatch = queryExactCutterSupportBatchWasm(hRelaxed, xs, ys, als, spec)!

      for (let i = 0; i < count; i += 1) {
        const expected = tsSupport.tipZAt(xs[i], ys[i], als[i])
        const expectedShank = tsSupport.lastTipHitShank!() ? 1 : 0
        assert.ok(Math.abs(simdBatch.tipZs[i] - expected) <= MAX_TOLERANCE_MM)
        assert.ok(Math.abs(relaxedBatch.tipZs[i] - expected) <= MAX_TOLERANCE_MM)
        assert.equal(simdBatch.shankHits[i], expectedShank)
        assert.equal(relaxedBatch.shankHits[i], expectedShank)
      }
    }

    // Exercise ExactCutterSupport.tipZBatch all-near Float64Array fast path (all -Infinity atLeast)
    setMeshSimdTierForTest('relaxed')
    clearWorkerGeometryCache()
    const wasmSupport = buildExactCutterSupport(mesh, map, vBit(1.5, 60))!
    setMeshSimdTierForTest('ts')
    clearWorkerGeometryCache()
    const tsVbitSupport = buildExactCutterSupport(mesh, map, vBit(1.5, 60))!

    const fastN = 300
    const fxs = new Float64Array(fastN)
    const fys = new Float64Array(fastN)
    const fals = new Float64Array(fastN).fill(Number.NEGATIVE_INFINITY)
    for (let i = 0; i < fastN; i += 1) {
      fxs[i] = 3.5 + (i / fastN) * 3.5
      fys[i] = 2 + (i % 10) * 0.8
    }
    setMeshSimdTierForTest('relaxed')
    const fastRes = wasmSupport.tipZBatch!(fxs, fys, fals)
    for (let i = 0; i < fastN; i += 1) {
      const exp = tsVbitSupport.tipZAt(fxs[i], fys[i], fals[i])
      assert.ok(Math.abs(fastRes.tipZs[i] - exp) <= MAX_TOLERANCE_MM)
    }
  } finally {
    setMeshSimdTierForTest('simd128')
    freeSoaMeshHandle(hSimd)
    setMeshSimdTierForTest('relaxed')
    freeSoaMeshHandle(hRelaxed)
    clearImportedModelCaches()
  }

  for (const tier of getActiveWasmTiers()) {
    setMeshSimdTierForTest(tier)
    const stats = getMeshSimdMemoryStats()
    assert.equal(stats.activeHandleCount, 0, `${tier} must have zero active handles`)
    assert.equal(stats.allocatedBytes, baselineBytes, `${tier} must release query scratch back to baselineBytes`)
  }
  setMeshSimdTierForTest(null)
  clearWorkerGeometryCache()
})

test('high-|Z| (> 2000) batch slicing uses relative Z-cull padding without float32 ULP false culling', () => {
  for (const zOffset of [2500, -2500]) {
    const z0 = zOffset - 2.0
    const z1 = zOffset + 2.0
    const ring = makeWallRing(24, 5, true, z0, z1)
    const tsIndex = buildMeshSliceIndex(ring.positions, ring.index)
    const zLevels = [z0 + 0.00015, zOffset, z1 - 0.00015]
    const expected = zLevels.map((z) => sliceMeshAtZDetailed(tsIndex, z))

    for (const tier of getActiveWasmTiers()) {
      setMeshSimdTierForTest(tier)
      const handle = uploadSoaMeshHandle(ring.positions, ring.index)
      const got = sliceMeshBatchAtZsWasm(handle, zLevels)!
      assert.equal(got.length, zLevels.length)
      for (let i = 0; i < zLevels.length; i += 1) {
        assert.equal(got[i].segmentCount, expected[i].segmentCount, `zOffset=${zOffset} tier=${tier} level=${zLevels[i]}`)
        assert.equal(got[i].polygons.length, expected[i].polygons.length, `zOffset=${zOffset} tier=${tier} poly count`)
        assert.equal(got[i].openChainCount, expected[i].openChainCount)
      }
      freeSoaMeshHandle(handle)
    }
  }
  setMeshSimdTierForTest(null)
  clearWorkerGeometryCache()
})
