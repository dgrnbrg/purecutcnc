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
 * Cross-tier parity for WASM SIMD batch Z-slicing across Waterline, Cleanup
 * 32-level stepdown, Roughing, and #674/#685 slice vertex budgets.
 *
 * Run with: npx tsx src/engine/toolpaths/meshSlicingSimdParity.test.ts
 */

import assert from 'node:assert/strict'
import { test } from 'node:test'
import { defaultTool, newProject, rectProfile, type Operation, type Project, type SketchFeature } from '../../types/project'
import { normalizeProject } from '../../store/projectStore'
import { projectWithFeatures } from '../../test/projectFixtures'
import { serializeImportedMesh } from '../importedMesh'
import { setMeshSimdTierForTest, validateRelaxedSimd, type MeshSimdTier } from '../meshSimdWasm'
import type { ToolpathMove } from './types'
import type { ToolpathWarning } from './warningCodes'
import { computeOperationToolpath } from './generateOperation'
import { generateFinishSurfaceCleanupToolpath } from './finishSurfaceCleanup'
import { clearWorkerGeometryCache } from './workerGeometryCache'

function getActiveTiers(): readonly MeshSimdTier[] {
  return validateRelaxedSimd() ? ['ts', 'simd128', 'relaxed'] : ['ts', 'simd128']
}

function makeFrustumMesh(
  cx = 10,
  cy = 10,
  baseHalf = 6,
  topHalf = 3,
  bottomZ = 0,
  topZ = 8,
): { positions: Float32Array; index: Uint32Array } {
  const b0 = [cx - baseHalf, cy - baseHalf, bottomZ]
  const b1 = [cx + baseHalf, cy - baseHalf, bottomZ]
  const b2 = [cx + baseHalf, cy + baseHalf, bottomZ]
  const b3 = [cx - baseHalf, cy + baseHalf, bottomZ]
  const t0 = [cx - topHalf, cy - topHalf, topZ]
  const t1 = [cx + topHalf, cy - topHalf, topZ]
  const t2 = [cx + topHalf, cy + topHalf, topZ]
  const t3 = [cx - topHalf, cy + topHalf, topZ]
  const pts = [b0, b1, b2, b3, t0, t1, t2, t3]
  const positions = new Float32Array(pts.flat())
  const index = new Uint32Array([
    0, 2, 1, 0, 3, 2,
    4, 5, 6, 4, 6, 7,
    0, 1, 5, 0, 5, 4,
    1, 2, 6, 1, 6, 5,
    2, 3, 7, 2, 7, 6,
    3, 0, 4, 3, 4, 7,
  ])
  return { positions, index }
}

function makeDenseTubeMesh(radialSteps: number, rings: number, sawtooth = 0): { positions: Float32Array; index: Uint32Array } {
  const positions: number[] = []
  const index: number[] = []
  for (let r = 0; r <= rings; r += 1) {
    const z = (r / rings) * 8
    const rad = 6 - (r / rings) * 1.5
    for (let k = 0; k < radialSteps; k += 1) {
      const a = (k / radialSteps) * Math.PI * 2
      const jitter = sawtooth !== 0 ? ((k & 1) === 0 ? sawtooth : -sawtooth) : 0
      positions.push(10 + (rad + jitter) * Math.cos(a), 10 + (rad + jitter) * Math.sin(a), z)
    }
  }
  for (let r = 0; r < rings; r += 1) {
    const row0 = r * radialSteps
    const row1 = (r + 1) * radialSteps
    for (let k = 0; k < radialSteps; k += 1) {
      const kNext = (k + 1) % radialSteps
      index.push(row0 + k, row0 + kNext, row1 + kNext)
      index.push(row0 + k, row1 + kNext, row1 + k)
    }
  }
  return { positions: new Float32Array(positions), index: new Uint32Array(index) }
}

function makeModelProject(
  mesh: { positions: Float32Array; index: Uint32Array },
  opOverrides: Partial<Operation>,
  toolOverrides: Partial<ReturnType<typeof defaultTool>> = {},
): { project: Project; operation: Operation } {
  const base = newProject('simd-parity', 'mm')
  const tool = {
    ...defaultTool('mm', 1),
    id: 'tool-1',
    name: '3mm ball',
    type: 'ball_endmill' as const,
    diameter: 3,
    defaultStepdown: 1.0,
    defaultStepover: 0.4,
    maxCutDepth: 12,
    ...toolOverrides,
  }
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity
  for (let i = 0; i < mesh.positions.length; i += 3) {
    minX = Math.min(minX, mesh.positions[i])
    maxX = Math.max(maxX, mesh.positions[i])
    minY = Math.min(minY, mesh.positions[i + 1])
    maxY = Math.max(maxY, mesh.positions[i + 1])
    minZ = Math.min(minZ, mesh.positions[i + 2])
    maxZ = Math.max(maxZ, mesh.positions[i + 2])
  }
  const persisted = serializeImportedMesh(
    {
      positions: mesh.positions,
      index: mesh.index,
      bounds: { minX, maxX, minY, maxY, minZ, maxZ },
    },
    'stl',
  )
  const modelFeature: SketchFeature = {
    id: 'model-1',
    name: 'Model',
    kind: 'stl',
    stl: {
      format: 'stl',
      meshAssetId: 'asset-1',
      scale: 1,
      axisSwap: 'none',
    },
    folderId: null,
    sketch: {
      profile: rectProfile(minX, minY, maxX - minX, maxY - minY),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
    operation: 'model',
    z_top: maxZ,
    z_bottom: minZ,
    visible: true,
    locked: false,
  }
  const operation: Operation = {
    id: 'op-1',
    name: 'Surface Op',
    kind: 'finish_surface',
    pass: 'finish',
    setupId: base.setups[0].id,
    target: { source: 'features', featureIds: ['model-1'] },
    toolRef: tool.id,
    enabled: true,
    showToolpath: true,
    debugToolpath: false,
    pocketPattern: 'waterline',
    pocketAngle: 0,
    finishWalls: false,
    finishFloor: false,
    carveDepth: 1,
    maxCarveDepth: 1,
    machiningOrder: 'feature_first',
    stepdown: 1.0,
    stepover: 0.4,
    feed: 800,
    plungeFeed: 300,
    rpm: 18000,
    cutDirection: 'conventional',
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
    ...opOverrides,
  }
  const project = normalizeProject(
    projectWithFeatures(
      {
        ...base,
        stock: { ...base.stock, profile: rectProfile(0, 0, 30, 30), thickness: 10 },
        tools: [tool],
        modelAssets: { 'asset-1': persisted },
        operations: [operation],
      },
      [modelFeature],
    ),
  )
  return { project, operation: project.operations[0] }
}

function assertMovesEqual(
  a: { result: { moves: readonly ToolpathMove[]; warnings: readonly ToolpathWarning[] } } | null | undefined,
  b: { result: { moves: readonly ToolpathMove[]; warnings: readonly ToolpathWarning[] } } | null | undefined,
  label: string,
): void {
  if (!a || !b) {
    throw new Error(`${label}: both results must exist`)
  }
  assert.deepEqual(a.result.warnings, b.result.warnings, `${label}: warnings mismatch`)
  assert.equal(a.result.moves.length, b.result.moves.length, `${label}: move count mismatch`)
  for (let i = 0; i < a.result.moves.length; i += 1) {
    const ma: ToolpathMove = a.result.moves[i]!
    const mb: ToolpathMove = b.result.moves[i]!
    assert.equal(ma.kind, mb.kind, `${label}: move ${i} kind`)
    assert.ok(Math.abs(ma.from.x - mb.from.x) <= 1e-6, `${label}: move ${i} from.x`)
    assert.ok(Math.abs(ma.from.y - mb.from.y) <= 1e-6, `${label}: move ${i} from.y`)
    assert.ok(Math.abs(ma.from.z - mb.from.z) <= 1e-6, `${label}: move ${i} from.z`)
    assert.ok(Math.abs(ma.to.x - mb.to.x) <= 1e-6, `${label}: move ${i} to.x`)
    assert.ok(Math.abs(ma.to.y - mb.to.y) <= 1e-6, `${label}: move ${i} to.y`)
    assert.ok(Math.abs(ma.to.z - mb.to.z) <= 1e-6, `${label}: move ${i} to.z`)
  }
}

test('Waterline finish produces identical moves and step levels across active tiers', () => {
  const tiers = getActiveTiers()
  const { project, operation } = makeModelProject(makeFrustumMesh(), {
    kind: 'finish_surface',
    pocketPattern: 'waterline',
    stepdown: 0.5,
  })
  const outputs = tiers.map((tier) => {
    setMeshSimdTierForTest(tier)
    clearWorkerGeometryCache()
    return computeOperationToolpath(project, operation)
  })
  assert.ok(outputs[0]!.result.moves.length > 10, 'waterline must emit cut moves')
  for (let i = 1; i < tiers.length; i += 1) {
    assertMovesEqual(outputs[i], outputs[0], `waterline ${tiers[i]} vs ts`)
  }
  setMeshSimdTierForTest(null)
  clearWorkerGeometryCache()
})

test('Cleanup 32-level stepdown produces identical moves and wall/floor passes across active tiers', () => {
  const tiers = getActiveTiers()
  const { project, operation } = makeModelProject(
    makeFrustumMesh(),
    {
      kind: 'finish_surface_cleanup',
      pocketPattern: 'parallel',
      pocketAngle: 0,
      finishWalls: true,
      finishFloor: true,
      stepover: 0.5,
      stepdown: 0.25,
    },
    { type: 'flat_endmill', diameter: 1.5, defaultStepdown: 0.25 },
  )
  const outputs = tiers.map((tier) => {
    setMeshSimdTierForTest(tier)
    clearWorkerGeometryCache()
    return generateFinishSurfaceCleanupToolpath(project, operation)
  })
  assert.ok(outputs[0].moves.length > 10, 'cleanup must emit moves')
  for (let idx = 1; idx < tiers.length; idx += 1) {
    assert.equal(outputs[idx].moves.length, outputs[0].moves.length, `cleanup tier=${tiers[idx]} move count`)
    assert.deepEqual(outputs[idx].stepLevels, outputs[0].stepLevels, `cleanup tier=${tiers[idx]} stepLevels`)
    for (let i = 0; i < outputs[0].moves.length; i += 1) {
      const m0 = outputs[0].moves[i]
      const mi = outputs[idx].moves[i]
      assert.equal(mi.kind, m0.kind)
      assert.ok(Math.abs(mi.from.x - m0.from.x) <= 1e-6)
      assert.ok(Math.abs(mi.from.y - m0.from.y) <= 1e-6)
      assert.ok(Math.abs(mi.from.z - m0.from.z) <= 1e-6)
      assert.ok(Math.abs(mi.to.x - m0.to.x) <= 1e-6)
      assert.ok(Math.abs(mi.to.y - m0.to.y) <= 1e-6)
      assert.ok(Math.abs(mi.to.z - m0.to.z) <= 1e-6)
    }
  }
  setMeshSimdTierForTest(null)
  clearWorkerGeometryCache()
})

test('#685 Waterline slice vertex budget refusal matches identically across active tiers', () => {
  const tiers = getActiveTiers()
  // Dense sawtooth tube (> 12,000 non-collinear vertices per slice) must trigger surface3dMeshTooDense identically.
  const denseTube = makeDenseTubeMesh(13_000, 4, 0.1)
  const { project, operation } = makeModelProject(denseTube, {
    kind: 'finish_surface',
    pocketPattern: 'waterline',
    stepdown: 2.0,
  })
  const outputs = tiers.map((tier) => {
    setMeshSimdTierForTest(tier)
    clearWorkerGeometryCache()
    return computeOperationToolpath(project, operation)
  })
  for (let i = 0; i < tiers.length; i += 1) {
    const out = outputs[i]!
    assert.equal(out.result.moves.length, 0, `tier=${tiers[i]} must refuse dense slice`)
    assert.equal(out.result.warnings[0]?.code, 'surface3dMeshTooDense', `tier=${tiers[i]} warning code`)
  }
  for (let i = 1; i < tiers.length; i += 1) {
    assertMovesEqual(outputs[i], outputs[0], `#685 budget ${tiers[i]} vs ts`)
  }
  setMeshSimdTierForTest(null)
  clearWorkerGeometryCache()
})

test('Parallel scanline tipZBatch preserves tapered-ball shank clearance warnings and moves across active tiers', () => {
  const tiers = getActiveTiers()
  const mesa = makeFrustumMesh(10, 10, 4.2, 4.0, 0, 8)
  const floorPositions = new Float32Array([
    0, 0, 0,
    20, 0, 0,
    20, 20, 0,
    0, 20, 0,
  ])
  const positions = new Float32Array(mesa.positions.length + floorPositions.length)
  positions.set(mesa.positions, 0)
  positions.set(floorPositions, mesa.positions.length)
  const fBase = mesa.positions.length / 3
  const index = new Uint32Array(mesa.index.length + 6)
  index.set(mesa.index, 0)
  index.set([fBase, fBase + 1, fBase + 2, fBase, fBase + 2, fBase + 3], mesa.index.length)
  const steepWallMesh = { positions, index }
  const { project, operation } = makeModelProject(
    steepWallMesh,
    {
      kind: 'finish_surface',
      pocketPattern: 'parallel',
      pocketAngle: 0,
      stepover: 0.4,
      stepdown: 1.0,
    },
    {
      type: 'tapered_ball_endmill',
      diameter: 4,
      tipRadius: 0.5,
      taperAngle: 10,
      cuttingLength: 1.5,
    },
  )
  const outputs = tiers.map((tier) => {
    setMeshSimdTierForTest(tier)
    clearWorkerGeometryCache()
    return computeOperationToolpath(project, operation)
  })
  assert.ok(outputs[0]!.result.moves.length > 20, 'parallel tapered ball must emit cut moves')
  assert.ok(
    outputs[0]!.result.warnings.some((w) => w.code === 'taperedBallShankClearance'),
    'steep 8mm wall with 1.5mm cuttingLength must trigger taperedBallShankClearance warning',
  )
  for (let i = 1; i < tiers.length; i += 1) {
    assertMovesEqual(outputs[i], outputs[0], `parallel tapered-ball ${tiers[i]} vs ts`)
  }
  setMeshSimdTierForTest(null)
  clearWorkerGeometryCache()
})
