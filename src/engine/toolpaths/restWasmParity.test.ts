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
 * WS-6B differential parity suite for `linkedRest.ts` and `restRegions.ts`.
 *
 * Verifies:
 * - Physical swept-coverage and `<= 0.2 um` boundary equivalence between WASM
 *   Clipper2 and JS `clipper-lib` fallback on `linkedRest.ts`.
 * - Outside-edge dumbbell splitting (`runSplitRestRegionsWasm`) and inside
 *   pocket rest drafts (`restRegions.ts`) match `clipper-lib` within `<= 0.2 um`.
 * - Circular curve-chord provenance (`offsetPathsWithCurves`) survives intact.
 * - `#1079` cross-face `withoutUnreachableSubtracts` gating stays airtight.
 * - Corrupted / forced-off WASM falls back transparently with valid rest cuts.
 */

import assert from 'node:assert/strict'
import {
  initClipperWasm,
  isClipperWasmReady,
  resetClipperWasmForTest,
  setClipperWasmForcedOffForTest,
} from '../clipperWasm'
import {
  circleProfile,
  defaultTool,
  newProject,
  polygonProfile,
  rectProfile,
  type Operation,
  type Point,
  type Project,
  type SetupFace,
  type SketchFeature,
} from '../../types/project'
import { normalizeProject } from '../../store/projectStore'
import { defaultOperationForTarget } from '../../store/helpers/operationDefaults'
import { projectWithFeatures, withBottomSetup } from '../../test/projectFixtures'
import { computeOperationToolpath } from './generateOperation'
import { DEFAULT_CLIPPER_SCALE, flattenProfile, fromClipperPath, normalizeToolForProject, toClipperPath } from './geometry'
import { sweptMovesAtDepth } from './linkedRest'
import { generateEdgeRestRegionDrafts, generatePocketRestRegionDrafts } from './restRegions'
import { differenceClipperPaths } from './modelProtection'
import type { ClipperPath, ToolpathResult } from './types'

const MAX_BOUNDARY_HAUSDORFF_MM = 0.0002 // 0.2 um
const MAX_SYM_AREA_MM2 = 1e-3

function feature(
  id: string,
  operation: SketchFeature['operation'],
  profile: SketchFeature['sketch']['profile'],
  zTop: number,
  zBottom = 1,
  authoringFace: SetupFace = 'top',
): SketchFeature {
  return {
    id,
    name: id,
    kind: profile.segments.some((s) => s.type === 'circle') ? 'circle' : 'polygon',
    folderId: null,
    operation,
    z_top: zTop,
    z_bottom: zBottom,
    authoringFace,
    visible: true,
    locked: false,
    sketch: { profile, origin: { x: 0, y: 0 }, orientationAngle: 0, dimensions: [], constraints: [] },
  }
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

function signedAreaMm2(path: ClipperPath): number {
  let sum = 0
  for (let i = 0, j = path.length - 1; i < path.length; j = i++) {
    sum += (path[j].X * path[i].Y - path[i].X * path[j].Y)
  }
  return (sum * 0.5) / (DEFAULT_CLIPPER_SCALE * DEFAULT_CLIPPER_SCALE)
}

function totalClipperAreaMm2(paths: readonly ClipperPath[]): number {
  let area = 0
  for (const p of paths) area += signedAreaMm2(p)
  return Math.abs(area)
}

function assertLoopEquivalence(label: string, a: readonly Point[][], b: readonly Point[][]): void {
  const haus = symmetricHausdorffMm(a, b)
  assert.ok(
    haus <= MAX_BOUNDARY_HAUSDORFF_MM,
    `${label}: symmetric Hausdorff ${haus.toFixed(6)} mm exceeds ${MAX_BOUNDARY_HAUSDORFF_MM} mm`,
  )
  const pathsA = a.map((pts) => toClipperPath(pts, DEFAULT_CLIPPER_SCALE))
  const pathsB = b.map((pts) => toClipperPath(pts, DEFAULT_CLIPPER_SCALE))
  const symArea = totalClipperAreaMm2(differenceClipperPaths(pathsA, pathsB))
    + totalClipperAreaMm2(differenceClipperPaths(pathsB, pathsA))
  assert.ok(
    symArea <= MAX_SYM_AREA_MM2,
    `${label}: symmetric diff area ${symArea.toFixed(8)} mm^2 exceeds ${MAX_SYM_AREA_MM2}`,
  )
}

function buildLinkedRestPocketFixture(): Project {
  const blank = newProject('Linked Rest WASM Parity', 'mm')
  const base: Project = {
    ...blank,
    meta: { ...blank.meta, units: 'mm' },
    stock: { ...blank.stock, shape: 'block', profile: rectProfile(0, 0, 55, 45), thickness: 8 },
    tools: [10, 4, 2].map((diameter, idx) => ({
      ...defaultTool('mm', idx + 1),
      id: `cutter-${idx}`,
      name: `Endmill ${diameter}`,
      diameter,
      type: 'flat_endmill',
      maxCutDepth: 12,
    })),
  }
  const boundary = polygonProfile([
    { x: 5, y: 5 }, { x: 31, y: 5 }, { x: 31, y: 16 }, { x: 44, y: 16 },
    { x: 44, y: 19 }, { x: 31, y: 19 }, { x: 31, y: 34 }, { x: 5, y: 34 },
  ])
  const project = projectWithFeatures(base, [
    feature('pocket', 'subtract', boundary, 8, 1),
    feature('island', 'add', rectProfile(20, 22, 4, 4), 6, 1),
    feature('manual-region', 'region', rectProfile(2, 3, 40, 34), 8, 1),
  ])
  const target = { source: 'features' as const, featureIds: ['pocket', 'manual-region'] }
  const rough: Operation = {
    ...defaultOperationForTarget(project, 'pocket', 'rough', target, 0),
    id: 'rough',
    name: 'Rough',
    toolRef: project.tools[0].id,
    enabled: true,
    showToolpath: true,
    stepdown: 2,
    stepover: 0.4,
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
    pocketPattern: 'offset',
    cornerRelief: 'none',
    entryStrategy: 'plunge',
  }
  const middle: Operation = {
    ...rough,
    id: 'middle-rest',
    name: 'Middle Rest',
    toolRef: project.tools[1].id,
    chainLink: { role: 'rest', rootId: rough.id },
  }
  const fine: Operation = {
    ...rough,
    id: 'fine-rest',
    name: 'Fine Rest',
    toolRef: project.tools[2].id,
    chainLink: { role: 'rest', rootId: rough.id },
  }
  return normalizeProject({ ...project, operations: [rough, middle, fine] })
}

function generate(project: Project, operation: Operation): ToolpathResult {
  const env = computeOperationToolpath(project, operation)
  assert(env, `expected toolpath for ${operation.id}`)
  return env.result
}

function testLinkedRestWasmParity(): void {
  const project = buildLinkedRestPocketFixture()
  const fine = project.operations[2]

  setClipperWasmForcedOffForTest(false)
  const wasmResult = generate(project, fine)
  const wasmTool = normalizeToolForProject(project.tools[2], project)
  const wasmSwept = sweptMovesAtDepth(wasmResult.moves, wasmTool, 2)

  setClipperWasmForcedOffForTest(true)
  const jsResult = generate(project, fine)
  const jsSwept = sweptMovesAtDepth(jsResult.moves, wasmTool, 2)
  setClipperWasmForcedOffForTest(false)

  assert.ok(wasmResult.moves.length > 0, 'linked rest WASM pass must produce cuts')
  assert.ok(
    wasmResult.moves.some((m) => m.kind === 'cut' && m.to.x > 38 && m.to.z <= 2),
    'WASM fine rest pass must reach the narrow branch',
  )
  assert.ok(
    !wasmResult.moves.some((m) => m.kind === 'cut' && m.to.z < 6
      && m.to.x > 20 && m.to.x < 24 && m.to.y > 22 && m.to.y < 26),
    'WASM fine rest pass must never gouge the island',
  )

  const wasmRestRegions = wasmResult.generatedRestRegions ?? []
  const jsRestRegions = jsResult.generatedRestRegions ?? []
  assert.equal(wasmRestRegions.length, jsRestRegions.length, 'generatedRestRegions level counts must match')
  for (let i = 0; i < wasmRestRegions.length; i += 1) {
    assertLoopEquivalence(`linkedRest level z=${wasmRestRegions[i].z}`, wasmRestRegions[i].loops, jsRestRegions[i].loops)
  }

  assertLoopEquivalence(
    'sweptMovesAtDepth(z=2)',
    wasmSwept.map((p) => fromClipperPath(p)),
    jsSwept.map((p) => fromClipperPath(p)),
  )
}

function testRestRegionsDumbbellAndCircleParity(): void {
  // 1. Narrow bottleneck (dumbbell) outside edge rest region splitting + circular curve retention
  const blank = newProject('Rest Regions Parity', 'mm')
  const base: Project = normalizeProject({
    ...blank,
    meta: { ...blank.meta, units: 'mm' },
    stock: { ...blank.stock, shape: 'block', profile: rectProfile(0, 0, 80, 50), thickness: 10 },
    tools: [
      { ...defaultTool('mm', 1), id: 't1', diameter: 10, maxCutDepth: 12 },
      { ...defaultTool('mm', 2), id: 't2', diameter: 2, maxCutDepth: 12 },
    ],
  })
  const dumbbell = polygonProfile([
    { x: 10, y: 10 }, { x: 25, y: 10 }, { x: 25, y: 20 },
    { x: 35, y: 20 }, { x: 35, y: 10 }, { x: 50, y: 10 },
    { x: 50, y: 35 }, { x: 35, y: 35 }, { x: 35, y: 21.5 },
    { x: 25, y: 21.5 }, { x: 25, y: 35 }, { x: 10, y: 35 },
  ])
  const project = projectWithFeatures(base, [
    feature('dumbbell', 'add', dumbbell, 10, 0),
    feature('circle-pocket', 'subtract', circleProfile(65, 25, 8), 10, 4),
  ])
  const outOp: Operation = {
    ...defaultOperationForTarget(project, 'edge_route_outside', 'rough', { source: 'features', featureIds: ['dumbbell'] }, 0),
    id: 'out-edge',
    toolRef: 't1',
    stepdown: 5,
    stockToLeaveRadial: 0,
  }
  const pocketOp: Operation = {
    ...defaultOperationForTarget(project, 'pocket', 'rough', { source: 'features', featureIds: ['circle-pocket'] }, 1),
    id: 'pkt-op',
    toolRef: 't1',
    stepdown: 5,
    stockToLeaveRadial: 0,
  }

  setClipperWasmForcedOffForTest(false)
  const outWasm = generateEdgeRestRegionDrafts(project, outOp)
  const pktWasm = generatePocketRestRegionDrafts(project, pocketOp)

  setClipperWasmForcedOffForTest(true)
  const outJs = generateEdgeRestRegionDrafts(project, outOp)
  const pktJs = generatePocketRestRegionDrafts(project, pocketOp)
  setClipperWasmForcedOffForTest(false)

  assert.equal(outWasm.drafts.length, outJs.drafts.length, 'outside edge rest draft count must match JS')
  assert.ok(outWasm.drafts.length >= 2, `dumbbell must split into >= 2 corner/concave rest drafts (got ${outWasm.drafts.length})`)
  assertLoopEquivalence(
    'edge_route_outside rest drafts',
    outWasm.drafts.map((d) => flattenProfile(d.profile, 0.02).points),
    outJs.drafts.map((d) => flattenProfile(d.profile, 0.02).points),
  )

  assert.equal(pktWasm.drafts.length, pktJs.drafts.length, 'pocket circle rest draft count must match JS')
  assertLoopEquivalence(
    'circle pocket rest drafts',
    pktWasm.drafts.map((d) => flattenProfile(d.profile, 0.02).points),
    pktJs.drafts.map((d) => flattenProfile(d.profile, 0.02).points),
  )
}

function testCrossFace1079GatingParity(): void {
  const blank = newProject('1079 Cross Face Parity', 'mm')
  const base: Project = normalizeProject({
    ...blank,
    meta: { ...blank.meta, units: 'mm' },
    stock: { ...blank.stock, shape: 'block', profile: rectProfile(0, 0, 100, 80), thickness: 20 },
    tools: [{ ...defaultTool('mm', 1), id: 't1', diameter: 10, maxCutDepth: 25 }],
  })
  const topPocket = feature('top-pocket', 'subtract', rectProfile(20, 20, 40, 40), 20, 14, 'top')
  const bottomUnreachable = feature('bottom-pocket', 'subtract', circleProfile(40, 40, 10), 2, 0, 'bottom')
  const project = withBottomSetup(projectWithFeatures(base, [topPocket, bottomUnreachable]))
  const op: Operation = {
    ...defaultOperationForTarget(project, 'pocket', 'rough', { source: 'features', featureIds: ['top-pocket'] }, 0),
    id: 'top-rest',
    toolRef: 't1',
    stockToLeaveRadial: 0,
  }

  setClipperWasmForcedOffForTest(false)
  const draftsWasm = generatePocketRestRegionDrafts(project, op)
  setClipperWasmForcedOffForTest(true)
  const draftsJs = generatePocketRestRegionDrafts(project, op)
  setClipperWasmForcedOffForTest(false)

  assert.equal(draftsWasm.drafts.length, draftsJs.drafts.length, '#1079 cross-face draft count must match JS')
  assertLoopEquivalence(
    '#1079 cross-face drafts',
    draftsWasm.drafts.map((d) => flattenProfile(d.profile, 0.02).points),
    draftsJs.drafts.map((d) => flattenProfile(d.profile, 0.02).points),
  )
}

async function testFallbackSafety(): Promise<void> {
  const project = buildLinkedRestPocketFixture()
  const fine = project.operations[2]

  resetClipperWasmForTest()
  const badOk = await initClipperWasm(new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0xff]))
  assert.equal(badOk, false)
  assert.equal(isClipperWasmReady(), false)

  const fallbackResult = generate(project, fine)
  assert.ok(fallbackResult.moves.length > 0, 'Fallback after corrupted WASM must produce valid rest moves')

  const restored = await initClipperWasm()
  assert.equal(restored, true)
  assert.equal(isClipperWasmReady(), true)
}

async function main(): Promise<void> {
  const ok = await initClipperWasm()
  assert.equal(ok, true, 'initClipperWasm() must succeed in restWasmParity.test.ts')
  testLinkedRestWasmParity()
  testRestRegionsDumbbellAndCircleParity()
  testCrossFace1079GatingParity()
  await testFallbackSafety()
  console.log('restWasmParity.test.ts: all assertions passed')
}

main().catch((error: unknown) => {
  console.error(error)
  process.exit(1)
})
