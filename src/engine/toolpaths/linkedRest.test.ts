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
import { bowlTraySurfaceOffset } from '../../bowlTrayGeometry'
import { newProject, defaultTool, polygonProfile, rectProfile } from '../../types/project'
import type { Operation, Project, SketchFeature } from '../../types/project'
import { projectWithFeatures } from '../../test/projectFixtures'
import { defaultOperationForTarget } from '../../store/helpers/operationDefaults'
import { buildSimulationSetupInput } from '../../app/simulationSetup'
import { BUNDLED_DEFINITIONS } from '../gcode/definitions'
import { runPostProcessor } from '../gcode/postprocessor'
import { cutterSurfaceZ } from '../simulation/tools'
import { computeOperationToolpath } from './generateOperation'
import { DEFAULT_CLIPPER_SCALE, normalizeToolForProject } from './geometry'
import { dedupeSweepPaths, profileRadius, treeUnionClipperPaths } from './linkedRest'
import type { ClipperPath, NormalizedTool, ToolpathResult } from './types'

function shape(id: string, operation: SketchFeature['operation'], profile: SketchFeature['sketch']['profile'], top: number): SketchFeature {
  return {
    id, name: id, kind: 'polygon', folderId: null, operation, z_top: top, z_bottom: 1, visible: true, locked: false,
    sketch: { profile, origin: { x: 0, y: 0 }, orientationAngle: 0, dimensions: [], constraints: [] },
  }
}

function fixture(endX = 44): Project {
  const blank = newProject('Cumulative Rest', 'mm')
  const base: Project = {
    ...blank,
    meta: { ...blank.meta, units: 'mm' },
    stock: { ...blank.stock, shape: 'block', profile: rectProfile(0, 0, 55, 45), thickness: 8 },
    tools: [10, 4, 2].map((diameter, index) => ({
      ...defaultTool('mm', index + 1), diameter, id: 'cutter-' + index, name: 'Cutter ' + diameter,
      type: 'flat_endmill', maxCutDepth: 12,
    })),
  }
  const boundary = polygonProfile([
    { x: 5, y: 5 }, { x: 31, y: 5 }, { x: 31, y: 16 }, { x: endX, y: 16 },
    { x: endX, y: 19 }, { x: 31, y: 19 }, { x: 31, y: 34 }, { x: 5, y: 34 },
  ])
  const project = projectWithFeatures(base, [
    shape('pocket', 'subtract', boundary, 8),
    shape('island', 'add', rectProfile(20, 22, 4, 4), 6),
    shape('manual-region', 'region', rectProfile(2, 3, 40, 34), 8),
  ])
  const target = { source: 'features' as const, featureIds: ['pocket', 'manual-region'] }
  const rough = {
    ...defaultOperationForTarget(project, 'pocket', 'rough', target, 0),
    id: 'rough', name: 'Rough', toolRef: project.tools[0].id, enabled: true, showToolpath: true,
    stepdown: 2, stepover: 0.4, stockToLeaveRadial: 0, stockToLeaveAxial: 0,
    pocketPattern: 'offset' as const, cornerRelief: 'none' as const, entryStrategy: 'plunge' as const,
  }
  const makeRest = (id: string, index: number): Operation => ({
    ...rough, id, name: id, toolRef: project.tools[index].id, chainLink: { role: 'rest', rootId: rough.id },
  })
  return { ...project, operations: [rough, makeRest('middle rest', 1), makeRest('fine rest', 2)] }
}

function generate(project: Project, operation: Operation): ToolpathResult {
  const envelope = computeOperationToolpath(project, operation)
  assert(envelope)
  return envelope.result
}

function cutsIntoBranch(path: ToolpathResult): boolean {
  return path.moves.some((move) => move.kind === 'cut' && move.to.x > 38 && move.to.z <= 2)
}

const project = fixture()
const [rough, middle, fine] = project.operations
const paths = project.operations.map((operation) => generate(project, operation))
assert(paths[0].moves.length > 0)
assert(paths[1].moves.length > 0)
assert(!cutsIntoBranch(paths[0]) && !cutsIntoBranch(paths[1]))
assert(cutsIntoBranch(paths[2]), 'the smallest cutter reaches the narrow arm')
assert(paths[2].generatedRestRegions && paths[2].generatedRestRegions.length >= 3, 'rest stock is depth dependent')
assert(paths[2].moves.filter((move) => move.kind === 'cut').every((move) => move.to.x <= 42.01), 'the cutter centre stays inside the manual Region')
assert(!paths[2].moves.some((move) => move.kind === 'cut' && move.to.z < 6
  && move.to.x > 20 && move.to.x < 24 && move.to.y > 22 && move.to.y < 26), 'the island stays intact')

const shortened = { ...project, operations: [rough, fine] }
const afterRemoval = generate(shortened, fine)
assert(cutsIntoBranch(afterRemoval))
assert.notDeepEqual(afterRemoval.generatedRestRegions, paths[2].generatedRestRegions, 'middle coverage is subtracted from the fine pass')
const noCutMiddle = { ...middle, stockToLeaveRadial: 20 }
const clearances = { ...project, operations: [rough, noCutMiddle, fine] }
assert.equal(generate(clearances, noCutMiddle).moves.length, 0)
assert(cutsIntoBranch(generate(clearances, fine)), 'a valid pass without reachable stock allows the next cutter to try')

const editedShape = fixture(37)
assert(!cutsIntoBranch(generate(editedShape, editedShape.operations[2])), 'the latest outline limits each Rest cut')

const alteredTool = { ...project, tools: project.tools.map((tool, index) => index === 1 ? { ...tool, diameter: 5 } : tool) }
assert.notDeepEqual(generate(alteredTool, fine).generatedRestRegions, paths[2].generatedRestRegions)
const missingTool = { ...project, tools: [project.tools[0], project.tools[2]] }
assert.equal(generate(missingTool, fine).warnings[0]?.code, 'restChainInvalidPass')
const invalidOrder = { ...project, operations: [middle, rough, fine] }
assert.equal(generate(invalidOrder, middle).warnings[0]?.code, 'restChainInvalidLink')
const cycle = { ...project, operations: [{ ...rough, chainLink: { rootId: fine.id, role: 'rest' as const } }, middle, fine] }
assert.equal(generate(cycle, fine).warnings[0]?.code, 'restChainInvalidLink')

const scoped = buildSimulationSetupInput(project, project.setups[0], new Map(paths.map((path) => [path.operationId, path])))
assert.deepEqual(scoped?.operations.map((operation) => operation.id), project.operations.map((operation) => operation.id))

const definition = BUNDLED_DEFINITIONS.find((definition) => definition.id === 'linuxcnc')
assert(definition)
const rows = project.operations.map((operation, index) => ({
  operation, tool: normalizeToolForProject(project.tools[index], project), toolpath: paths[index],
}))
const posted = runPostProcessor({ project, definition, operations: rows, options: { emitToolChanges: true, emitCoolant: false } })
assert.equal(posted.stats.operationCount, 3, 'all three single-tool passes reach the post')
assert(posted.gcode.indexOf(rough.name) < posted.gcode.indexOf(middle.name))
assert(posted.gcode.indexOf(middle.name) < posted.gcode.indexOf(fine.name))
const incomplete = runPostProcessor({ project, definition, operations: [rows[0], rows[2]], options: { emitToolChanges: true, emitCoolant: false } })
assert.equal(incomplete.gcode, '')
assert(incomplete.warnings.some((warning) => warning.code === 'restChainMissingPrerequisite' && warning.params?.prerequisite === middle.name))
const separately = runPostProcessor({ project, definition, operations: [rows[2]], options: { emitToolChanges: true, emitCoolant: false } })
assert.equal(separately.stats.operationCount, 1)
assert(separately.gcode.includes(`1. ${rough.name} [run before this file]`))
assert(separately.gcode.includes(`2. ${middle.name} [run before this file]`))
assert(separately.gcode.includes(`3. ${fine.name} [in this file]`))
const shopbot = BUNDLED_DEFINITIONS.find(({ id }) => id === 'shopbot')
assert(shopbot)
const sbp = runPostProcessor({ project, definition: shopbot, operations: [rows[2]], options: { emitToolChanges: false, emitCoolant: false } })
assert.equal(sbp.stats.operationCount, 1)
assert.match(sbp.gcode, /^' Linked machining sequence$/m)
assert.ok(sbp.gcode.includes(`' 1. ${rough.name} [run before this file]`))
const reordered = runPostProcessor({ project, definition, operations: [rows[2], rows[1]], options: { emitToolChanges: true, emitCoolant: false } })
assert.equal(reordered.gcode, '')
assert(reordered.warnings.some(({ code }) => code === 'restChainMissingPrerequisite'))
const invalidGeometry = runPostProcessor({
  project: missingTool, definition, operations: [{ ...rows[2], toolpath: generate(missingTool, fine) }],
  options: { emitToolChanges: true, emitCoolant: false },
})
assert.equal(invalidGeometry.gcode, '')
assert.equal(invalidGeometry.warnings[0]?.code, 'restChainInvalidPass')

for (const kind of ['edge_route_inside', 'edge_route_outside'] as const) {
  const inside = kind === 'edge_route_inside'
  const edgeBase = inside ? project : projectWithFeatures({ ...project, featureDefinitions: {} }, [
    shape('pocket', 'add', polygonProfile([
      { x: 12, y: 7 }, { x: 43, y: 7 }, { x: 43, y: 19 }, { x: 24, y: 19 },
      { x: 24, y: 22 }, { x: 43, y: 22 }, { x: 43, y: 37 }, { x: 12, y: 37 },
    ]), 8),
  ])
  const passes = inside ? [rough, middle, fine] : [rough, fine]
  const edgeProject = {
    ...edgeBase,
    operations: passes.map((pass): Operation => ({
      ...pass, kind, edgeStrategy: 'contour',
      target: inside ? pass.target : { source: 'features', featureIds: ['pocket'] },
    })),
  }
  const edgePaths = edgeProject.operations.map((operation) => generate(edgeProject, operation))
  assert(edgePaths.every((path) => path.moves.some((move) => move.kind === 'cut')), `${kind} has motion in every pass`)
  const edgeRows = edgeProject.operations.map((operation, index) => ({
    operation, tool: rows.find((row) => row.operation.id === operation.id)!.tool, toolpath: edgePaths[index],
  }))
  const entire = runPostProcessor({ project: edgeProject, definition, operations: edgeRows, options: { emitToolChanges: true, emitCoolant: false } })
  assert.equal(entire.stats.operationCount, passes.length)
  for (const row of edgeRows) {
    const single = runPostProcessor({ project: edgeProject, definition, operations: [row], options: { emitToolChanges: true, emitCoolant: false } })
    assert.equal(single.stats.operationCount, 1)
    assert.ok(single.gcode.includes(`${row.operation.name} [in this file]`))
  }
}
const trochoidal = {
  ...project,
  operations: [{ ...rough, pocketPattern: 'trochoidal' as const, trochoidalCutWidth: 12 }, middle, fine],
}
assert(generate(trochoidal, trochoidal.operations[0]).moves.length > 0)
assert(cutsIntoBranch(generate(trochoidal, fine)), 'trochoidal root coverage leaves the narrow branch for the smaller cutter')

// Exhaustive 5,000-tuple comparison of closed-form profileRadius against the 60-step bisection oracle of cutterSurfaceZ.
{
  const GRID = 1 / DEFAULT_CLIPPER_SCALE
  function oracleBisect60(tool: NormalizedTool, tipZ: number, z: number): number {
    if (tipZ > z + GRID / 10) return 0
    if (tool.type === 'flat_endmill' || tool.type === 'drill') return tool.radius
    const heightAt = (r: number) => cutterSurfaceZ(tool.type, tool.radius, tipZ, r, tool.vBitAngle)
    const outer = heightAt(tool.radius)
    if (outer === null) return 0
    if (outer <= z) return tool.radius
    let lo = 0
    let hi = tool.radius
    for (let iter = 0; iter < 60; iter += 1) {
      const mid = (lo + hi) * 0.5
      if ((heightAt(mid) ?? Infinity) <= z) lo = mid
      else hi = mid
    }
    return lo
  }

  let seed = 987654321
  const nextRand = (): number => {
    seed = (seed * 1664525 + 1013904223) >>> 0
    return seed / 4294967296
  }
  const types: Array<'flat_endmill' | 'drill' | 'ball_endmill' | 'v_bit'> = [
    'flat_endmill', 'drill', 'ball_endmill', 'v_bit',
  ]
  for (let i = 0; i < 5000; i += 1) {
    const type = types[i % types.length]
    const radius = 0.25 + nextRand() * 12
    const vBitAngle = type === 'v_bit' ? 15 + nextRand() * 135 : null
    const tipZ = -5 + nextRand() * 10
    const mode = i % 5
    const dz = mode === 0
      ? -GRID * 0.05
      : mode === 1
        ? radius * 2.0
        : mode === 2
          ? radius - GRID * 0.05
          : nextRand() * radius * 1.5
    const z = tipZ + dz
    const tool: NormalizedTool = normalizeToolForProject({
      ...defaultTool('mm', 1),
      id: `oracle-${i}`,
      name: `Oracle ${i}`,
      type,
      diameter: radius * 2,
      vBitAngle,
    }, project)
    const actual = profileRadius(tool, tipZ, z)
    assert(Number.isFinite(actual) && actual >= 0, `profileRadius must be finite & non-negative (${actual})`)
    const actualGrid = Math.floor(actual / GRID) * GRID
    const oracle = oracleBisect60(tool, tipZ, z)
    const oracleGrid = Math.floor(oracle / GRID) * GRID
    assert(
      actualGrid <= oracleGrid + 1e-12,
      `tuple ${i} (${type}): closed-form ${actualGrid} over-estimated oracle ${oracleGrid}`,
    )
    assert(
      oracleGrid - actualGrid <= GRID + 1e-12,
      `tuple ${i} (${type}): closed-form ${actualGrid} diverged from oracle ${oracleGrid} by > 1 GRID`,
    )
  }

  const vBitBoundaryAngles = [1, 179]
  for (const angle of vBitBoundaryAngles) {
    const vTool = normalizeToolForProject({
      ...defaultTool('mm', 1),
      id: `vbit-${angle}`,
      name: `V-Bit ${angle}`,
      type: 'v_bit',
      diameter: 10,
      vBitAngle: angle,
    }, project)
    for (const dz of [-GRID * 0.05, 0, 0.25, 1.5, 5.0]) {
      const tipZ = 1.0
      const actual = profileRadius(vTool, tipZ, tipZ + dz)
      const oracle = oracleBisect60(vTool, tipZ, tipZ + dz)
      const actualGrid = Math.floor(actual / GRID) * GRID
      const oracleGrid = Math.floor(oracle / GRID) * GRID
      assert(actualGrid <= oracleGrid + 1e-12, `v_bit ${angle}deg dz=${dz}: ${actualGrid} > ${oracleGrid}`)
      assert(oracleGrid - actualGrid <= GRID + 1e-12, `v_bit ${angle}deg dz=${dz}: ${actualGrid} vs ${oracleGrid}`)
    }
  }

  const bowlTool = normalizeToolForProject({
    ...defaultTool('mm', 1),
    id: 'bowl-tray-oracle',
    name: 'Bowl Tray',
    type: 'bowl_tray',
    diameter: 20,
    cornerRadius: 3,
    cuttingLength: 10,
  }, project)
  assert(bowlTool.bowlTray)
  for (const dz of [0, 0.1, 1.5, 3.0, 5.0]) {
    const tipZ = 2.0
    const z = tipZ + dz
    const actual = profileRadius(bowlTool, tipZ, z)
    const outer = tipZ + bowlTraySurfaceOffset(bowlTool.bowlTray, bowlTool.radius)
    let oracle = 0
    if (outer <= z + GRID / 10) oracle = bowlTool.radius
    else {
      let lo = 0
      let hi = bowlTool.radius
      for (let iter = 0; iter < 60; iter += 1) {
        const mid = (lo + hi) * 0.5
        if (tipZ + bowlTraySurfaceOffset(bowlTool.bowlTray, mid) <= z) lo = mid
        else hi = mid
      }
      oracle = lo
    }
    const actualGrid = Math.floor(actual / GRID) * GRID
    const oracleGrid = Math.floor(oracle / GRID) * GRID
    assert(actualGrid <= oracleGrid + 1e-12, `bowl_tray dz=${dz}: ${actualGrid} > ${oracleGrid}`)
    assert(oracleGrid - actualGrid <= GRID + 1e-12, `bowl_tray dz=${dz}: ${actualGrid} vs ${oracleGrid}`)
  }

  const taperedTool = normalizeToolForProject({
    ...defaultTool('mm', 1),
    id: 'tapered-ball-oracle',
    name: 'Tapered Ball',
    type: 'tapered_ball_endmill',
    diameter: 6,
    tipRadius: 0.5,
    taperAngle: 10,
    cuttingLength: 8,
  }, project)
  assert(taperedTool.taperedBall)
  for (const dz of [-GRID * 0.05, 0, 0.1, 1.0, 3.0, 8.0, 10.0]) {
    const tipZ = 2.0
    const z = tipZ + dz
    const actual = profileRadius(taperedTool, tipZ, z)
    const heightAt = (r: number) => cutterSurfaceZ(
      taperedTool.type, taperedTool.radius, tipZ, r, taperedTool.vBitAngle, taperedTool.taperedBall ?? undefined,
    )
    const outer = heightAt(taperedTool.radius)
    assert(outer !== null)
    let oracle = 0
    if (tipZ > z + GRID / 10) oracle = 0
    else if (outer <= z + GRID / 10) oracle = taperedTool.radius
    else {
      let lo = 0
      let hi = taperedTool.radius
      for (let iter = 0; iter < 60; iter += 1) {
        const mid = (lo + hi) * 0.5
        if ((heightAt(mid) ?? Infinity) <= z) lo = mid
        else hi = mid
      }
      oracle = lo
    }
    const actualGrid = Math.floor(actual / GRID) * GRID
    const oracleGrid = Math.floor(oracle / GRID) * GRID
    assert(
      actualGrid <= oracleGrid + 1e-12,
      `tapered_ball_endmill dz=${dz}: ${actualGrid} over-estimated oracle ${oracleGrid}`,
    )
    assert(
      oracleGrid - actualGrid <= GRID + 1e-12,
      `tapered_ball_endmill dz=${dz}: ${actualGrid} diverged from oracle ${oracleGrid} by > 1 GRID`,
    )
  }
}

// Explicit forced hash-collision test: two distinct paths forced into bucket 1 must BOTH survive.
{
  const pathA: ClipperPath = [{ X: 0, Y: 0 }, { X: 10000, Y: 0 }]
  const pathB: ClipperPath = [{ X: 0, Y: 50000 }, { X: 10000, Y: 50000 }]
  const pathADup: ClipperPath = [{ X: 0, Y: 0 }, { X: 10000, Y: 0 }]
  const deduped = dedupeSweepPaths([pathA, pathB, pathADup], () => 1)
  assert.equal(deduped.length, 2, 'forced hash collision must retain both distinct paths while dropping true duplicate')
  assert.deepEqual(deduped[0], pathA)
  assert.deepEqual(deduped[1], pathB)
}

// Balanced binary-tree union merges disjoint and overlapping squares identically.
{
  const makeSquare = (x0: number, y0: number, size: number): ClipperPath => [
    { X: x0 * DEFAULT_CLIPPER_SCALE, Y: y0 * DEFAULT_CLIPPER_SCALE },
    { X: (x0 + size) * DEFAULT_CLIPPER_SCALE, Y: y0 * DEFAULT_CLIPPER_SCALE },
    { X: (x0 + size) * DEFAULT_CLIPPER_SCALE, Y: (y0 + size) * DEFAULT_CLIPPER_SCALE },
    { X: x0 * DEFAULT_CLIPPER_SCALE, Y: (y0 + size) * DEFAULT_CLIPPER_SCALE },
  ]
  const groups = [
    [makeSquare(0, 0, 4)],
    [makeSquare(2, 0, 4)],
    [makeSquare(4, 0, 4)],
    [],
    [makeSquare(6, 0, 4)],
    [makeSquare(20, 20, 3)],
  ]
  const unioned = treeUnionClipperPaths(groups)
  assert.equal(unioned.length, 2, 'overlapping chain merges into 1 rectangle + 1 disjoint square')
  assert.equal(treeUnionClipperPaths([]).length, 0)
}

console.log('Linked Rest Machining tests passed')
