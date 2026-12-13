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
import { IDENTITY_MATRIX, type Matrix2D, type ModelOrientation } from '../../types/project'
import { clearImportedModelCaches } from '../importedMesh'
import {
  importedModelCacheTransformKey,
  modelDataTurnedOver,
} from '../importedModelTransform'
import {
  WORKER_GEOMETRY_CACHE_MAX_BYTES,
  buildWorkerGeometryCacheKey,
  clearWorkerGeometryCache,
  estimateDerivedArtifactBytes,
  getCachedArtifact,
  getOrBuildCachedArtifact,
  getWorkerGeometryCacheStats,
  meshBufferFingerprint,
  resetWorkerGeometryCacheStats,
} from './workerGeometryCache'

function setupCleanCache(): void {
  clearWorkerGeometryCache()
  resetWorkerGeometryCacheStats()
}

test('hit/miss accounting and immutability freeze on consecutive derived artifacts', () => {
  setupCleanCache()
  const key = buildWorkerGeometryCacheKey({
    kind: 'heightMap',
    definitionId: 'def-1',
    stl: { scale: 1, axisSwap: 'none', orientation: null },
    transform: IDENTITY_MATRIX,
    zTop: 10,
    zBottom: 0,
    query: {
      cellSize: 0.25,
      bbox: { minX: 0, maxX: 20, minY: 0, maxY: 20 },
    },
  })

  let builds = 0
  const first = getOrBuildCachedArtifact(key, () => {
    builds += 1
    return {
      data: new Float32Array([1, 2, 3, 4]),
      width: 2,
      height: 2,
      originX: 0,
      originY: 0,
      cellSize: 0.25,
      meta: { source: 'mesh' },
    }
  })

  const second = getOrBuildCachedArtifact(key, () => {
    builds += 1
    throw new Error('must not rebuild on cache hit')
  })

  assert.equal(builds, 1)
  assert.equal(second, first)
  const stats = getWorkerGeometryCacheStats()
  assert.equal(stats.misses, 1)
  assert.equal(stats.hits, 1)
  assert.equal(stats.entryCount, 1)
  assert.ok(stats.residentBytes >= 16)

  // Immutability protection: plain wrapper objects are frozen while TypedArrays remain readable.
  assert.equal(Object.isFrozen(first), true)
  assert.equal(Object.isFrozen(first.meta), true)
  assert.throws(() => {
    (first as { width: number }).width = 99
  }, TypeError)
  assert.throws(() => {
    (first.meta as { source: string }).source = 'mutated'
  }, TypeError)
  assert.equal(first.data[2], 3)
})

test('Top vs Bottom modelDataTurnedOver setups never collide even with identical placement', () => {
  setupCleanCache()
  const baseStl = {
    format: 'stl' as const,
    scale: 1,
    axisSwap: 'none' as const,
    orientation: { rx: 15, ry: 0, rz: 90 } satisfies ModelOrientation,
  }
  const turnedStl = modelDataTurnedOver(baseStl)

  const topKey = buildWorkerGeometryCacheKey({
    kind: 'heightMap',
    definitionId: 'busto',
    stl: baseStl,
    transform: IDENTITY_MATRIX,
    zTop: 12,
    zBottom: 0,
    query: { cellSize: 0.2, bbox: { minX: 0, maxX: 10, minY: 0, maxY: 10 } },
  })
  const bottomKey = buildWorkerGeometryCacheKey({
    kind: 'heightMap',
    definitionId: 'busto',
    stl: turnedStl,
    transform: IDENTITY_MATRIX,
    zTop: 12,
    zBottom: 0,
    query: { cellSize: 0.2, bbox: { minX: 0, maxX: 10, minY: 0, maxY: 10 } },
  })

  assert.notEqual(topKey, bottomKey)
  assert.notEqual(
    importedModelCacheTransformKey(baseStl, IDENTITY_MATRIX, 12, 0),
    importedModelCacheTransformKey(turnedStl, IDENTITY_MATRIX, 12, 0),
  )

  const topMap = getOrBuildCachedArtifact(topKey, () => ({ side: 'top', data: new Float32Array([10]) }))
  const bottomMap = getOrBuildCachedArtifact(bottomKey, () => ({ side: 'bottom', data: new Float32Array([2]) }))

  assert.equal(topMap.side, 'top')
  assert.equal(bottomMap.side, 'bottom')
  assert.equal(getCachedArtifact<typeof topMap>(topKey)?.side, 'top')
  assert.equal(getCachedArtifact<typeof bottomMap>(bottomKey)?.side, 'bottom')
  const stats = getWorkerGeometryCacheStats()
  assert.equal(stats.misses, 2)
  assert.equal(stats.hits, 2)
})

test('transform, orientation, Z span, and query parameter isolation', () => {
  const baseParams = {
    kind: 'exactCutterSupport' as const,
    definitionId: 'part-a',
    stl: { scale: 1, axisSwap: 'none', orientation: { rx: 0, ry: 0, rz: 0 } },
    transform: { a: 1, b: 0, c: 0, d: 1, e: 10, f: 20 } satisfies Matrix2D,
    zTop: 15,
    zBottom: 2,
    query: {
      cellSize: 0.1,
      bbox: { minX: 0, maxX: 50, minY: 0, maxY: 50 },
      toolRadius: 1.5,
      toolType: 'ball_endmill',
      zLevel: 4.5,
      decimationTolerance: 0.01,
    },
  }

  const baseKey = buildWorkerGeometryCacheKey(baseParams)
  const variants = [
    buildWorkerGeometryCacheKey({ ...baseParams, definitionId: 'part-b' }),
    buildWorkerGeometryCacheKey({ ...baseParams, stl: { ...baseParams.stl, scale: 1.001 } }),
    buildWorkerGeometryCacheKey({ ...baseParams, stl: { ...baseParams.stl, orientation: { rx: 0, ry: 5, rz: 0 } } }),
    buildWorkerGeometryCacheKey({ ...baseParams, transform: { ...baseParams.transform, a: 1.1 } }),
    buildWorkerGeometryCacheKey({ ...baseParams, transform: { ...baseParams.transform, b: 0.2 } }),
    buildWorkerGeometryCacheKey({ ...baseParams, transform: { ...baseParams.transform, c: 0.2 } }),
    buildWorkerGeometryCacheKey({ ...baseParams, transform: { ...baseParams.transform, d: 0.9 } }),
    buildWorkerGeometryCacheKey({ ...baseParams, transform: { ...baseParams.transform, e: 10.5 } }),
    buildWorkerGeometryCacheKey({ ...baseParams, transform: { ...baseParams.transform, f: 20.5 } }),
    buildWorkerGeometryCacheKey({ ...baseParams, zTop: 15.5 }),
    buildWorkerGeometryCacheKey({ ...baseParams, zBottom: 2.5 }),
    buildWorkerGeometryCacheKey({ ...baseParams, query: { ...baseParams.query, cellSize: 0.12 } }),
    buildWorkerGeometryCacheKey({ ...baseParams, query: { ...baseParams.query, bbox: { minX: 1, maxX: 50, minY: 0, maxY: 50 } } }),
    buildWorkerGeometryCacheKey({ ...baseParams, query: { ...baseParams.query, toolRadius: 2.0 } }),
    buildWorkerGeometryCacheKey({ ...baseParams, query: { ...baseParams.query, zLevel: 5.0 } }),
    buildWorkerGeometryCacheKey({ ...baseParams, query: { ...baseParams.query, decimationTolerance: 0.02 } }),
  ]

  for (const variant of variants) {
    assert.notEqual(variant, baseKey)
  }

  // Normalized equivalent orientation (360 === 0) collapses identically.
  const eqKey = buildWorkerGeometryCacheKey({
    ...baseParams,
    stl: { ...baseParams.stl, orientation: { rx: 360, ry: 0, rz: 0 } },
  })
  assert.equal(eqKey, baseKey)

  const fpA = meshBufferFingerprint(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), new Uint32Array([0, 1, 2]))
  const fpB = meshBufferFingerprint(new Float32Array([0, 0, 0, 2, 0, 0, 0, 1, 0]), new Uint32Array([0, 1, 2]))
  assert.notEqual(fpA, fpB)
})

test('128 MiB LRU eviction order and clearImportedModelCaches reset', () => {
  setupCleanCache()
  const chunkBytes = 40 * 1024 * 1024 // 40 MiB each: 3 fit (120 MiB), 4th evicts LRU
  const makeEntry = (id: string) => getOrBuildCachedArtifact(
    `entry:${id}`,
    () => ({ id, buf: new Uint8Array(chunkBytes) }),
    { estimateBytes: () => chunkBytes },
  )

  makeEntry('A')
  makeEntry('B')
  makeEntry('C')
  assert.equal(getWorkerGeometryCacheStats().entryCount, 3)
  assert.equal(getWorkerGeometryCacheStats().residentBytes, 3 * chunkBytes)
  assert.equal(getWorkerGeometryCacheStats().evictions, 0)

  // Touch 'A' so 'B' becomes least-recently-used.
  assert.equal(getCachedArtifact<{ id: string }>('entry:A')?.id, 'A')

  // Inserting 'D' (40 MiB) pushes 120 + 40 = 160 > 128 MiB -> evicts 'B'.
  makeEntry('D')
  const statsAfterD = getWorkerGeometryCacheStats()
  assert.equal(statsAfterD.evictions, 1)
  assert.equal(statsAfterD.entryCount, 3)
  assert.ok(statsAfterD.residentBytes <= WORKER_GEOMETRY_CACHE_MAX_BYTES)
  assert.equal(getCachedArtifact('entry:B'), undefined, 'oldest untouched entry B must be evicted')
  assert.notEqual(getCachedArtifact('entry:A'), undefined, 'recently hit entry A must stay resident')
  assert.notEqual(getCachedArtifact('entry:C'), undefined, 'entry C must stay resident')
  assert.notEqual(getCachedArtifact('entry:D'), undefined, 'newly inserted entry D must stay resident')

  // Oversized (> 128 MiB) single entry is returned without blowing budget or evicting residents.
  const hugeBytes = WORKER_GEOMETRY_CACHE_MAX_BYTES + 1024
  const huge = getOrBuildCachedArtifact(
    'entry:huge',
    () => ({ id: 'huge' }),
    { estimateBytes: () => hugeBytes },
  )
  assert.equal(huge.id, 'huge')
  assert.equal(getCachedArtifact('entry:huge'), undefined)
  assert.equal(getWorkerGeometryCacheStats().residentBytes, 3 * chunkBytes)

  // Byte estimation covers nested structures.
  assert.ok(estimateDerivedArtifactBytes({ a: new Float32Array(100), b: [{ X: 1, Y: 2 }] }) >= 400)

  // clearImportedModelCaches() must free 100% of residentBytes.
  clearImportedModelCaches()
  const cleared = getWorkerGeometryCacheStats()
  assert.equal(cleared.residentBytes, 0)
  assert.equal(cleared.entryCount, 0)
})
