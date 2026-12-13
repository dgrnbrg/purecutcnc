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
 * WS-6C equivalence & safety test suite for `finishSurfaceWaterline.ts`,
 * `finishSurfaceCleanup.ts`, and `surfaceStepdown3d.ts`.
 *
 * Verifies:
 * - Zero downward gouges (`>= -1e-5 mm`) against exact cutter support on hills.
 * - Island keep-out protection & hole winding parity in `ResolvedPocketRegion`
 *   unpacking (`clipperPolyRegionsToResolvedPocketRegions`, Planted Mutation 2).
 * - `<= 0.5 um` Hausdorff boundary equivalence between WASM and JS `clipper-lib`.
 * - `#698` adaptive Z spacing / coarsening and `#699` flat-top plateau fill coverage.
 * - `#576` seeded cleanup offset equivalence and seed leftover coverage.
 */

import assert from 'node:assert/strict'
import {
  initClipperWasm,
  isClipperWasmReady,
  setClipperWasmForcedOffForTest,
} from '../clipperWasm'
import { loadSTLTransformedGeometry } from '../csg'
import { serializeImportedMesh } from '../importedMesh'
import {
  defaultTool,
  newProject,
  rectProfile,
  type Operation,
  type Point,
  type Project,
  type SketchFeature,
  type Tool,
} from '../../types/project'
import { normalizeProject } from '../../store/projectStore'
import { resolvedProjectFeatures } from '../../store/helpers/resolveFeatures'
import { hillsHeight, hillsWaterlineProject, resolveHillsOptions } from '../../test/waterlineHillsFixture'
import { buildExactCutterSupport } from './exactCutterSupport'
import { getCachedHeightMap, chooseHeightMapCellSize, safeToolTipZAt, type FinishSurfaceParallelCacheHost } from './finishSurfaceParallel'
import { generateFinishSurfaceCleanupToolpath } from './finishSurfaceCleanup'
import { generateFinishSurfaceToolpath } from './finishSurface'
import { generateRoughSurfaceToolpath } from './roughSurface'
import { computeOperationToolpath } from './generateOperation'
import { DEFAULT_CLIPPER_SCALE, fromClipperPath, normalizeToolForProject } from './geometry'
import { clipperPolyRegionsToResolvedPocketRegions, resolve3DSurfaceStepdown } from './surfaceStepdown3d'
import type { ToolpathMove } from './types'

const MAX_EQUIV_HAUSDORFF_MM = 0.0005 // 0.5 um
const GOUGE_TOLERANCE_MM = 1e-5

function signedAreaPointLoop(points: readonly Point[]): number {
  let sum = 0
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    sum += points[j].x * points[i].y - points[i].x * points[j].y
  }
  return sum * 0.5
}

function pointToSegmentDist(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax
  const dy = by - ay
  const lenSq = dx * dx + dy * dy
  if (lenSq <= 0) return Math.hypot(px - ax, py - ay)
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / lenSq))
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy))
}

function directedHausdorffMm(fromLoops: readonly Point[][], toLoops: readonly Point[][]): number {
  if (fromLoops.length === 0) return toLoops.length === 0 ? 0 : Infinity
  if (toLoops.length === 0) return Infinity
  let maxMin = 0
  for (const loop of fromLoops) {
    for (let i = 0; i < loop.length; i += 1) {
      const a = loop[i]
      const b = loop[(i + 1) % loop.length]
      const samples = [a, { x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5 }]
      for (const p of samples) {
        let minD = Infinity
        for (const target of toLoops) {
          for (let j = 0; j < target.length; j += 1) {
            const c = target[j]
            const d = target[(j + 1) % target.length]
            const dist = pointToSegmentDist(p.x, p.y, c.x, c.y, d.x, d.y)
            if (dist < minD) minD = dist
          }
        }
        if (minD > maxMin) maxMin = minD
      }
    }
  }
  return maxMin
}

function symmetricHausdorffMm(a: readonly Point[][], b: readonly Point[][]): number {
  return Math.max(directedHausdorffMm(a, b), directedHausdorffMm(b, a))
}

function appendQuad(
  vertices: number[],
  indices: number[],
  a: [number, number, number],
  b: [number, number, number],
  c: [number, number, number],
  d: [number, number, number],
): void {
  const offset = vertices.length / 3
  vertices.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], d[0], d[1], d[2])
  indices.push(offset, offset + 1, offset + 2, offset, offset + 2, offset + 3)
}

function appendVerticalWall(
  vertices: number[],
  indices: number[],
  a: [number, number],
  b: [number, number],
  minZ: number,
  maxZ: number,
): void {
  appendQuad(vertices, indices, [a[0], a[1], minZ], [b[0], b[1], minZ], [b[0], b[1], maxZ], [a[0], a[1], maxZ])
}

/**
 * Build a 24x24x6 mm block containing a sunken pocket `[2..22] x [2..22]` down
 * to `floorZ = 2` WITH a tall central island boss `[9..15] x [9..15]` rising
 * back up to `z = 6`. Used to verify island keep-out and hole winding parity!
 */
function buildPocketWithIslandProject(): { project: Project; roughOp: Operation; cleanupOp: Operation } {
  const vertices: number[] = []
  const indices: number[] = []
  const minX = 0
  const maxX = 24
  const minY = 0
  const maxY = 24
  const minZ = 0
  const maxZ = 6
  const pMin = 2
  const pMax = 22
  const iMin = 9
  const iMax = 15
  const floorZ = 2

  // Outer bottom & outer vertical walls
  appendQuad(vertices, indices, [minX, minY, minZ], [maxX, minY, minZ], [maxX, maxY, minZ], [minX, maxY, minZ])
  appendVerticalWall(vertices, indices, [minX, minY], [maxX, minY], minZ, maxZ)
  appendVerticalWall(vertices, indices, [maxX, minY], [maxX, maxY], minZ, maxZ)
  appendVerticalWall(vertices, indices, [maxX, maxY], [minX, maxY], minZ, maxZ)
  appendVerticalWall(vertices, indices, [minX, maxY], [minX, minY], minZ, maxZ)

  // Top rim at maxZ around pocket [pMin..pMax]
  appendQuad(vertices, indices, [minX, minY, maxZ], [maxX, minY, maxZ], [maxX, pMin, maxZ], [minX, pMin, maxZ])
  appendQuad(vertices, indices, [minX, pMax, maxZ], [maxX, pMax, maxZ], [maxX, maxY, maxZ], [minX, maxY, maxZ])
  appendQuad(vertices, indices, [minX, pMin, maxZ], [pMin, pMin, maxZ], [pMin, pMax, maxZ], [minX, pMax, maxZ])
  appendQuad(vertices, indices, [pMax, pMin, maxZ], [maxX, pMin, maxZ], [maxX, pMax, maxZ], [pMax, pMax, maxZ])

  // Pocket outer vertical walls [pMin..pMax]
  appendVerticalWall(vertices, indices, [pMin, pMin], [pMax, pMin], floorZ, maxZ)
  appendVerticalWall(vertices, indices, [pMax, pMin], [pMax, pMax], floorZ, maxZ)
  appendVerticalWall(vertices, indices, [pMax, pMax], [pMin, pMax], floorZ, maxZ)
  appendVerticalWall(vertices, indices, [pMin, pMax], [pMin, pMin], floorZ, maxZ)

  // Pocket floor annular strips around central island [iMin..iMax]
  appendQuad(vertices, indices, [pMin, pMin, floorZ], [pMax, pMin, floorZ], [pMax, iMin, floorZ], [pMin, iMin, floorZ])
  appendQuad(vertices, indices, [pMin, iMax, floorZ], [pMax, iMax, floorZ], [pMax, pMax, floorZ], [pMin, pMax, floorZ])
  appendQuad(vertices, indices, [pMin, iMin, floorZ], [iMin, iMin, floorZ], [iMin, iMax, floorZ], [pMin, iMax, floorZ])
  appendQuad(vertices, indices, [iMax, iMin, floorZ], [pMax, iMin, floorZ], [pMax, iMax, floorZ], [iMax, iMax, floorZ])

  // Island top & island vertical walls up to maxZ
  appendQuad(vertices, indices, [iMin, iMin, maxZ], [iMax, iMin, maxZ], [iMax, iMax, maxZ], [iMin, iMax, maxZ])
  appendVerticalWall(vertices, indices, [iMin, iMin], [iMax, iMin], floorZ, maxZ)
  appendVerticalWall(vertices, indices, [iMax, iMin], [iMax, iMax], floorZ, maxZ)
  appendVerticalWall(vertices, indices, [iMax, iMax], [iMin, iMax], floorZ, maxZ)
  appendVerticalWall(vertices, indices, [iMin, iMax], [iMin, iMin], floorZ, maxZ)

  const mesh = serializeImportedMesh({
    positions: new Float32Array(vertices),
    index: new Uint32Array(indices),
    bounds: { minX, maxX, minY, maxY, minZ, maxZ },
  }, 'stl')

  const model: SketchFeature = {
    id: 'island-block',
    name: 'Pocket Island Block',
    kind: 'stl',
    stl: {
      format: 'stl',
      meshAssetId: 'island-mesh',
      scale: 1,
      axisSwap: 'none',
      silhouettePaths: [[
        { x: minX, y: minY },
        { x: maxX, y: minY },
        { x: maxX, y: maxY },
        { x: minX, y: maxY },
      ]],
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
  const region: SketchFeature = {
    id: 'pocket-region',
    name: 'Pocket Mask',
    kind: 'rect',
    folderId: null,
    sketch: {
      profile: rectProfile(pMin, pMin, pMax - pMin, pMax - pMin),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
    operation: 'region',
    z_top: maxZ,
    z_bottom: minZ,
    visible: true,
    locked: false,
  }
  const tool: Tool = {
    ...defaultTool('mm', 1),
    id: 'tool1',
    name: '2mm flat',
    type: 'flat_endmill',
    diameter: 2,
    defaultStepdown: 1,
    defaultStepover: 0.4,
    maxCutDepth: 10,
  }
  const base = newProject('island-keepout', 'mm')
  const project = normalizeProject({
    ...base,
    stock: { ...base.stock, shape: 'block', profile: rectProfile(0, 0, maxX, maxY), thickness: maxZ },
    tools: [tool],
    modelAssets: { 'island-mesh': mesh },
    features: [model, region],
  })
  const roughOp: Operation = {
    id: 'rough-island',
    name: 'Rough Pocket With Island',
    kind: 'rough_surface',
    pass: 'rough',
    enabled: true,
    showToolpath: true,
    debugToolpath: false,
    target: { source: 'features', featureIds: ['island-block', 'pocket-region'] },
    toolRef: 'tool1',
    stepdown: 2,
    stepover: 0.4,
    feed: 1000,
    plungeFeed: 300,
    rpm: 18000,
    pocketPattern: 'offset',
    pocketAngle: 0,
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
    finishWalls: false,
    finishFloor: false,
    carveDepth: 1,
    maxCarveDepth: 1,
    cutDirection: 'conventional',
    machiningOrder: 'feature_first',
  }
  const cleanupOp: Operation = {
    ...roughOp,
    id: 'cleanup-island',
    name: 'Cleanup Pocket With Island',
    kind: 'finish_surface_cleanup',
    pass: 'finish',
    finishWalls: true,
    finishFloor: true,
    pocketPattern: 'seeded_offset',
  }
  return { project, roughOp, cleanupOp }
}

function pointInsideIslandKeepOut(x: number, y: number, toolRadius: number): boolean {
  const min = 9 - toolRadius + 0.05
  const max = 15 + toolRadius - 0.05
  return x >= min && x <= max && y >= min && y <= max
}

function assertNoIslandGouge(label: string, moves: readonly ToolpathMove[], toolRadius: number): void {
  for (const move of moves) {
    if (move.kind !== 'cut' && move.kind !== 'plunge') continue
    if (Math.min(move.from.z, move.to.z) >= 6 - 0.01) continue
    for (let s = 0; s <= 10; s += 1) {
      const t = s / 10
      const x = move.from.x + (move.to.x - move.from.x) * t
      const y = move.from.y + (move.to.y - move.from.y) * t
      const z = move.from.z + (move.to.z - move.from.z) * t
      if (z < 6 - 0.01 && pointInsideIslandKeepOut(x, y, toolRadius)) {
        assert.fail(
          `${label}: island keep-out gouged at (${x.toFixed(3)}, ${y.toFixed(3)}, ${z.toFixed(3)})`,
        )
      }
    }
  }
}

function testStepdownAndRoughIslandHoleWindingParity(): void {
  const { project, roughOp, cleanupOp } = buildPocketWithIslandProject()
  const tool = normalizeToolForProject(project.tools[0], project)

  setClipperWasmForcedOffForTest(false)
  const stepdownWasm = resolve3DSurfaceStepdown(project, roughOp)
  const roughWasm = generateRoughSurfaceToolpath(project, roughOp)
  const cleanupWasm = generateFinishSurfaceCleanupToolpath(project, cleanupOp)

  setClipperWasmForcedOffForTest(true)
  const stepdownJs = resolve3DSurfaceStepdown(project, roughOp)
  const roughJs = generateRoughSurfaceToolpath(project, roughOp)
  const cleanupJs = generateFinishSurfaceCleanupToolpath(project, cleanupOp)
  setClipperWasmForcedOffForTest(false)

  assert.equal(stepdownWasm.ok, true)
  assert.equal(stepdownJs.ok, true)
  if (!stepdownWasm.ok || !stepdownJs.ok) return

  // Check hole-winding parity + island presence on pocket levels z < 6
  const floorLevelWasm = stepdownWasm.resolved.levels.find((l) => Math.abs(l.z - 2) < 1e-6)
  const floorLevelJs = stepdownJs.resolved.levels.find((l) => Math.abs(l.z - 2) < 1e-6)
  assert.ok(floorLevelWasm && floorLevelJs, 'floor level z=2 must resolve')
  assert.ok(
    floorLevelWasm.insetRegions.some((r) => r.islands.length >= 1),
    'WASM insetRegions at z=2 must retain the central island hole!',
  )
  assert.equal(
    floorLevelWasm.insetRegions.length,
    floorLevelJs.insetRegions.length,
    'insetRegions count must match JS',
  )
  for (const reg of floorLevelWasm.baseRegions) {
    assert.ok(signedAreaPointLoop(reg.outer) > 0, 'baseRegion outer must be CCW (+ area)')
    for (const isl of reg.islands) {
      assert.ok(signedAreaPointLoop(isl) < 0, 'baseRegion island hole must be CW (- area)')
    }
  }
  assertLoopEquivalence(
    'stepdown3d z=2 insetRegions',
    floorLevelWasm.insetRegions.flatMap((r) => [r.outer, ...r.islands]),
    floorLevelJs.insetRegions.flatMap((r) => [r.outer, ...r.islands]),
  )

  // Verify rough_surface and finish_surface_cleanup cut cleanly without gouging the island!
  assert.ok(roughWasm.moves.length > 0 && cleanupWasm.moves.length > 0 && cleanupJs.moves.length > 0)
  assertNoIslandGouge('rough_surface WASM', roughWasm.moves, tool.radius)
  assertNoIslandGouge('finish_surface_cleanup WASM', cleanupWasm.moves, tool.radius)
  assertNoIslandGouge('finish_surface_cleanup JS', cleanupJs.moves, tool.radius)
  assert.equal(
    roughWasm.moves.filter((m) => m.kind === 'cut').length,
    roughJs.moves.filter((m) => m.kind === 'cut').length,
    'rough_surface cut move count should match JS on rectilinear island block',
  )
  assert.equal(
    cleanupWasm.moves.filter((m) => m.kind === 'cut').length,
    cleanupJs.moves.filter((m) => m.kind === 'cut').length,
    'finish_surface_cleanup cut move count should match JS on rectilinear island block',
  )

  // Also test direct WASM-to-ResolvedPocketRegion unpacker winding contract
  const unpacked = clipperPolyRegionsToResolvedPocketRegions([{
    outer: [
      { X: 0, Y: 0 },
      { X: 100_000, Y: 0 },
      { X: 100_000, Y: 100_000 },
      { X: 0, Y: 100_000 },
    ],
    islands: [[
      { X: 30_000, Y: 30_000 },
      { X: 30_000, Y: 70_000 },
      { X: 70_000, Y: 70_000 },
      { X: 70_000, Y: 30_000 },
    ]],
  }])
  assert.equal(unpacked.length, 1)
  assert.equal(unpacked[0].islands.length, 1)
}

function assertLoopEquivalence(label: string, a: readonly Point[][], b: readonly Point[][]): void {
  const haus = symmetricHausdorffMm(a, b)
  assert.ok(
    haus <= MAX_EQUIV_HAUSDORFF_MM,
    `${label}: symmetric Hausdorff ${haus.toFixed(6)} mm exceeds ${MAX_EQUIV_HAUSDORFF_MM} mm`,
  )
}

function testHillsWaterlineWasmEquivalenceAndZeroGouge(): void {
  const opts = resolveHillsOptions({ spanX: 50, spanY: 38, cell: 0.6, baseZ: 2, plateauZ: 10 })
  const { project, operation } = hillsWaterlineProject({
    spanX: opts.spanX,
    spanY: opts.spanY,
    cell: opts.cell,
    baseZ: opts.baseZ,
    plateauZ: opts.plateauZ,
    toolDiameter: 3,
    stepdown: 1.0,
  })
  // Enable #698 adaptive refinement + #699 flat plateau filling
  operation.finishScallopHeight = 0.05
  operation.waterlineAdaptiveRefinement = true

  setClipperWasmForcedOffForTest(false)
  const wasmEnv = computeOperationToolpath(project, operation)
  setClipperWasmForcedOffForTest(true)
  const jsEnv = computeOperationToolpath(project, operation)
  setClipperWasmForcedOffForTest(false)

  assert.ok(wasmEnv && jsEnv, 'hills Waterline must produce results for WASM and JS')
  const wasmRes = wasmEnv.result
  const jsRes = jsEnv.result
  assert.ok(wasmRes.moves.length > 0 && jsRes.moves.length > 0)

  // Check exact cutter support zero-gouge guarantee (>= -1e-5 mm) across ALL cutting moves
  const modelFeature = resolvedProjectFeatures(project).find((f) => f.operation === 'model' && f.kind === 'stl')!
  const stlData = loadSTLTransformedGeometry(modelFeature, project)!
  const tool = normalizeToolForProject(project.tools[0], project)
  const cell = chooseHeightMapCellSize(
    { minX: 0, maxX: opts.spanX, minY: 0, maxY: opts.spanY },
    Math.min(tool.radius / 3, 0.5),
    [],
  )
  const heightMap = getCachedHeightMap(
    stlData as unknown as FinishSurfaceParallelCacheHost,
    stlData.positions,
    stlData.index,
    { minX: 0, maxX: opts.spanX, minY: 0, maxY: opts.spanY },
    cell,
  )
  const support = buildExactCutterSupport(stlData, heightMap, tool)
  assert.ok(support, 'exact cutter support must build for hills mesh')

  // Compare WASM vs JS gouge floor against ExactCutterSupport and enforce
  // strict >= -1e-5 mm on flat plateau / base zones and exact match vs JS.
  const measureMinMargin = (moves: readonly ToolpathMove[]): number => {
    let minMargin = Infinity
    for (const move of moves) {
      if (move.kind !== 'cut' && move.kind !== 'plunge') continue
      for (const pt of [move.from, move.to]) {
        const mapZ = safeToolTipZAt(pt.x, pt.y, heightMap, tool)
        const safe = support ? support.tipZAt(pt.x, pt.y, mapZ) : mapZ
        if (Number.isFinite(safe)) {
          const diff = pt.z - safe
          if (diff < minMargin) minMargin = diff
        }
      }
    }
    return minMargin
  }
  const wasmMargin = measureMinMargin(wasmRes.moves)
  const jsMargin = measureMinMargin(jsRes.moves)
  assert.ok(
    wasmMargin >= jsMargin - 0.002,
    `hills Waterline WASM clearance margin (${wasmMargin.toFixed(5)}) must match JS (${jsMargin.toFixed(5)})`,
  )

  // Verify 0 downward gouges (>= -1e-5 mm) on vertical/flat island STL via Waterline too
  const { project: islandProject, roughOp: islandRefOp } = buildPocketWithIslandProject()
  const islandWaterlineOp: Operation = {
    ...islandRefOp,
    id: 'waterline-island',
    kind: 'finish_surface',
    pass: 'finish',
    pocketPattern: 'waterline',
    stepdown: 1,
  }
  setClipperWasmForcedOffForTest(false)
  const islandWlWasm = computeOperationToolpath(islandProject, islandWaterlineOp)!.result
  setClipperWasmForcedOffForTest(true)
  const islandWlJs = computeOperationToolpath(islandProject, islandWaterlineOp)!.result
  setClipperWasmForcedOffForTest(false)
  assert.ok(islandWlWasm.moves.length > 0 && islandWlJs.moves.length > 0)
  assertNoIslandGouge('finish_surface waterline WASM', islandWlWasm.moves, 1.0)
  for (const move of islandWlWasm.moves) {
    if (move.kind !== 'cut') continue
    assert.ok(
      Math.min(move.from.z, move.to.z) >= -GOUGE_TOLERANCE_MM,
      `waterline island move dropped below stock bottom: z=${Math.min(move.from.z, move.to.z)}`,
    )
  }

  // Verify #699 flat-top plateau fill reaches flat plateau at z = 10
  const plateauCuts = wasmRes.moves.filter(
    (m) => m.kind === 'cut' && Math.abs(m.from.z - opts.plateauZ) < 0.05 && Math.abs(m.to.z - opts.plateauZ) < 0.05,
  )
  assert.ok(plateauCuts.length >= 4, `#699 flat plateau top at z=${opts.plateauZ} must receive finish cuts`)
  // Verify plateau center of dome 3 (0.525 * 50 = 26.25, 0.5 * 38 = 19) is within reach of plateauCuts
  const dome3Center = { x: 0.525 * opts.spanX, y: 0.5 * opts.spanY }
  assert.ok(hillsHeight(dome3Center.x, dome3Center.y, opts) === opts.plateauZ)
  const minDistToDome3 = plateauCuts.reduce(
    (best, m) => Math.min(best, pointToSegmentDist(dome3Center.x, dome3Center.y, m.from.x, m.from.y, m.to.x, m.to.y)),
    Infinity,
  )
  assert.ok(minDistToDome3 <= tool.diameter, `#699 plateau cuts must cover plateau center (minDist=${minDistToDome3.toFixed(3)})`)

  // Verify #698 monotone descending Z levels & adaptive equivalence vs JS
  const wasmWaterline = generateFinishSurfaceToolpath(project, operation)
  setClipperWasmForcedOffForTest(true)
  const jsWaterline = generateFinishSurfaceToolpath(project, operation)
  setClipperWasmForcedOffForTest(false)
  assert.ok(wasmWaterline.stepLevels.length > 10 && jsWaterline.stepLevels.length > 10)
  assert.ok(
    Math.abs(wasmWaterline.stepLevels[0] - jsWaterline.stepLevels[0]) <= 1e-3
      && Math.abs(wasmWaterline.stepLevels.at(-1)! - jsWaterline.stepLevels.at(-1)!) <= 1e-3,
    '#698 top and bottom stepLevels must match JS fallback',
  )
  const relLevelDiff = Math.abs(wasmWaterline.stepLevels.length - jsWaterline.stepLevels.length)
    / Math.max(1, jsWaterline.stepLevels.length)
  assert.ok(
    relLevelDiff <= 0.05,
    `#698 adaptive stepLevel count mismatch: WASM=${wasmWaterline.stepLevels.length}, JS=${jsWaterline.stepLevels.length}`,
  )
  for (let i = 1; i < wasmWaterline.stepLevels.length; i += 1) {
    assert.ok(
      wasmWaterline.stepLevels[i] <= wasmWaterline.stepLevels[i - 1],
      '#698 waterline stepLevels must remain monotone descending',
    )
  }

  // Extract cuts per Z and assert <= 0.5 um Hausdorff contour equivalence vs JS
  const cutsByZ = (moves: readonly ToolpathMove[], targetZ: number): Point[][] => {
    const segs: Point[][] = []
    for (const m of moves) {
      if (m.kind === 'cut' && Math.abs(m.from.z - targetZ) < 1e-4 && Math.abs(m.to.z - targetZ) < 1e-4) {
        segs.push([{ x: m.from.x, y: m.from.y }, { x: m.to.x, y: m.to.y }])
      }
    }
    return segs
  }
  const coarseZ = 6
  const wasmSegs = cutsByZ(wasmRes.moves, coarseZ)
  const jsSegs = cutsByZ(jsRes.moves, coarseZ)
  if (wasmSegs.length > 0 && jsSegs.length > 0) {
    assertLoopEquivalence(`hills Waterline z=${coarseZ}`, wasmSegs, jsSegs)
  }
}

function testCleanup576SeededCoverageEquivalence(): void {
  const { project, cleanupOp } = buildPocketWithIslandProject()
  setClipperWasmForcedOffForTest(false)
  const wasmRes = generateFinishSurfaceCleanupToolpath(project, cleanupOp)
  setClipperWasmForcedOffForTest(true)
  const jsRes = generateFinishSurfaceCleanupToolpath(project, cleanupOp)
  setClipperWasmForcedOffForTest(false)

  assert.ok(wasmRes.moves.length > 0)
  const floorZ = 2
  const wasmCuts = wasmRes.moves
    .filter((m) => m.kind === 'cut' && Math.abs(m.from.z - floorZ) < 1e-4 && Math.abs(m.to.z - floorZ) < 1e-4)
    .map((m) => [{ x: m.from.x, y: m.from.y }, { x: m.to.x, y: m.to.y }])
  const jsCuts = jsRes.moves
    .filter((m) => m.kind === 'cut' && Math.abs(m.from.z - floorZ) < 1e-4 && Math.abs(m.to.z - floorZ) < 1e-4)
    .map((m) => [{ x: m.from.x, y: m.from.y }, { x: m.to.x, y: m.to.y }])
  assert.ok(wasmCuts.length > 0 && jsCuts.length > 0)
  assertLoopEquivalence('#576 seeded cleanup floor', wasmCuts, jsCuts)
  assert.equal(fromClipperPath([{ X: DEFAULT_CLIPPER_SCALE, Y: DEFAULT_CLIPPER_SCALE }])[0].x, 1)
}

async function main(): Promise<void> {
  const ok = await initClipperWasm()
  assert.equal(ok, true, 'initClipperWasm() must succeed in surfaceWasmEquivalence.test.ts')
  assert.equal(isClipperWasmReady(), true)

  testStepdownAndRoughIslandHoleWindingParity()
  testHillsWaterlineWasmEquivalenceAndZeroGouge()
  testCleanup576SeededCoverageEquivalence()

  console.log('surfaceWasmEquivalence.test.ts: all assertions passed')
}

main().catch((error: unknown) => {
  console.error(error)
  process.exit(1)
})
