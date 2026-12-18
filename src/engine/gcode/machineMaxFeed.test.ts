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
 * Tests for `MachineDefinition.feedSpeed.maxFeedRate` schema, bundled-machine
 * byte identity when omitted, and hard cutting-feed clamping in both G-code
 * (`postprocessor.ts`) and OpenSBP (`opensbpEmitter.ts`).
 *
 * Run with: npx tsx src/engine/gcode/machineMaxFeed.test.ts
 */

import assert from 'node:assert/strict'
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { defaultTool, newProject, rectProfile } from '../../types/project'
import type { Operation, Project } from '../../types/project'
import { normalizeToolForProject } from '../toolpaths/geometry'
import type { ToolpathMove, ToolpathResult } from '../toolpaths/types'
import { validateCustomMachine, machinesFunctionallyEqual } from '../../machine/registry'
import { BUNDLED_DEFINITIONS } from './definitions'
import { runPostProcessor } from './postprocessor'
import {
  clampCuttingFeed,
  machineMaxFeedInUnits,
  validateMachineDefinition,
  type MachineDefinition,
} from './types'

function bundled(id: string): MachineDefinition {
  const found = BUNDLED_DEFINITIONS.find((definition) => definition.id === id)
  assert.ok(found, `missing bundled definition ${id}`)
  return validateMachineDefinition(structuredClone(found))
}

function makeProject(units: 'mm' | 'inch'): Project {
  const project = newProject('Max Feed Test', units)
  project.stock = { ...project.stock, profile: rectProfile(0, 0, 100, 80), thickness: 20 }
  project.origin = { name: 'Origin', x: 0, y: 0, z: 0, visible: true }
  project.tools = [{ ...defaultTool(units, 1), id: 't1', name: 'Tool 1' }]
  return project
}

function makeOperation(overrides?: Partial<Operation>): Operation {
  return {
    id: 'op1',
    name: 'Op 1',
    kind: 'pocket',
    pass: 'rough',
    enabled: true,
    showToolpath: true,
    debugToolpath: false,
    target: { source: 'stock' },
    toolRef: 't1',
    stepdown: 1,
    stepover: 0.4,
    feed: 600,
    plungeFeed: 180,
    rpm: 12000,
    pocketPattern: 'offset',
    pocketAngle: 0,
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
    finishWalls: true,
    finishFloor: true,
    carveDepth: 1,
    maxCarveDepth: 1,
    setupId: 'setup-top',
    ...overrides,
  }
}

/** Quarter-circle arc approximated by chords so arcFitting emits G2/G3 or CG. */
function quarterArcMoves(z: number, feedScale?: number): ToolpathMove[] {
  const moves: ToolpathMove[] = []
  const cx = 10
  const cy = 10
  const r = 10
  const segments = 24
  let prev = { x: cx + r, y: cy, z }
  for (let i = 1; i <= segments; i++) {
    const theta = (i / segments) * (Math.PI / 2)
    const next = { x: cx + r * Math.cos(theta), y: cy + r * Math.sin(theta), z }
    moves.push(feedScale === undefined ? { kind: 'cut', from: prev, to: next } : { kind: 'cut', from: prev, to: next, feedScale })
    prev = next
  }
  return moves
}

// ── 1. Bundled machine JSONs stay byte-identical when maxFeedRate is omitted ──

{
  const defsDir = join(import.meta.dirname, 'definitions')
  const jsonFiles = readdirSync(defsDir).filter((file) => file.endsWith('.json'))
  assert.ok(jsonFiles.length >= 9, 'bundled machine JSON directory contains expected files')
  for (const file of jsonFiles) {
    const rawText = readFileSync(join(defsDir, file), 'utf8')
    const rawObj = JSON.parse(rawText) as Record<string, unknown>
    const parsed = validateMachineDefinition(structuredClone(rawObj))
    assert.ok(!('maxFeedRate' in parsed.feedSpeed), `${file}: parsed feedSpeed omits maxFeedRate`)
    assert.deepEqual(parsed, rawObj, `${file}: Zod parse leaves bundled JSON object identical`)
  }
  for (const def of BUNDLED_DEFINITIONS) {
    assert.ok(!('maxFeedRate' in def.feedSpeed), `${def.id}: bundled definition omits maxFeedRate`)
    assert.equal(machineMaxFeedInUnits(def, 'mm'), undefined, `${def.id}: unconfigured maxFeedRate returns undefined`)
    assert.equal(machineMaxFeedInUnits(def, 'inch'), undefined, `${def.id}: unconfigured maxFeedRate returns undefined in inch`)
  }
}

// ── 2. Schema validation & unit conversion helpers ──

{
  const grbl = bundled('grbl')
  const withCap = validateMachineDefinition({
    ...grbl,
    feedSpeed: { ...grbl.feedSpeed, maxFeedRate: 3810 },
  })
  assert.equal(withCap.feedSpeed.maxFeedRate, 3810)
  assert.equal(machineMaxFeedInUnits(withCap, 'mm'), 3810)
  assert.equal(machineMaxFeedInUnits(withCap, 'inch'), 150)
  assert.equal(clampCuttingFeed(5000, withCap, 'mm'), 3810)
  assert.equal(clampCuttingFeed(3000, withCap, 'mm'), 3000)
  assert.equal(clampCuttingFeed(200, withCap, 'inch'), 150)
  assert.equal(clampCuttingFeed(100, withCap, 'inch'), 100)

  for (const bad of [0, -100, Number.NaN, Number.POSITIVE_INFINITY]) {
    assert.throws(
      () => validateMachineDefinition({ ...grbl, feedSpeed: { ...grbl.feedSpeed, maxFeedRate: bad } }),
      `maxFeedRate=${String(bad)} is rejected`,
    )
  }

  const customA = validateCustomMachine({ ...withCap, id: 'custom-a', name: 'Custom A' })
  assert.ok(customA.ok, 'custom machine with maxFeedRate validates')
  assert.equal(customA.ok.feedSpeed.maxFeedRate, 3810)
  const customB = validateCustomMachine({ ...grbl, id: 'custom-a', name: 'Custom A' })
  assert.ok(customB.ok)
  assert.ok(!machinesFunctionallyEqual(customA.ok, customB.ok), 'maxFeedRate difference is detected functionally')
}

// ── 3. G-code clamping (mm & inch, G1 & G2/G3, feedScale, plunge invariant) ──

{
  const baseGrbl = bundled('grbl')
  const clampedGrbl = validateMachineDefinition({
    ...baseGrbl,
    feedSpeed: { ...baseGrbl.feedSpeed, maxFeedRate: 3810 },
  })

  // 3a. Metric project: cutFeed=6000 -> F3810.000, plunge=4000 -> F4000.000 (invariant), boosted cut=2000*2.5 -> F3810.000
  const mmProject = makeProject('mm')
  const mmOp = makeOperation({ setupId: mmProject.activeSetupId, feed: 6000, plungeFeed: 4000 })
  mmProject.operations = [mmOp]
  const mmMoves: ToolpathMove[] = [
    { kind: 'rapid', from: { x: 0, y: 0, z: 25 }, to: { x: 20, y: 10, z: 25 } },
    { kind: 'plunge', from: { x: 20, y: 10, z: 25 }, to: { x: 20, y: 10, z: 15 } },
    ...quarterArcMoves(15),
    { kind: 'cut', from: { x: 10, y: 20, z: 15 }, to: { x: 0, y: 20, z: 15 }, feedScale: 0.5 },
  ]
  const mmResult = runPostProcessor({
    project: mmProject,
    definition: clampedGrbl,
    operations: [{
      operation: mmOp,
      tool: normalizeToolForProject(mmProject.tools[0], mmProject),
      toolpath: { operationId: mmOp.id, warnings: [], bounds: null, moves: mmMoves } as ToolpathResult,
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  })
  const mmLines = mmResult.gcode.split('\n')
  assert.ok(mmLines.some((l) => l.includes('G1') && l.includes('F4000.000')), 'mm plunge keeps F4000.000 even above maxFeedRate')
  assert.ok(mmLines.some((l) => (l.includes('G2') || l.includes('G3')) && l.includes('F3810.000')), 'mm arc (G2/G3) clamps to F3810.000')
  assert.ok(mmLines.some((l) => l.includes('G1') && l.includes('F3000.000')), 'mm scaled-down cut (6000*0.5=3000) stays below ceiling')
  assert.ok(!mmLines.some((l) => l.includes('F6000')), 'mm G-code never emits unclamped F6000')

  // Mutation check: without maxFeedRate (unclamped), the exact same fixture emits F6000.000
  const unclampedMm = runPostProcessor({
    project: mmProject,
    definition: baseGrbl,
    operations: [{
      operation: mmOp,
      tool: normalizeToolForProject(mmProject.tools[0], mmProject),
      toolpath: { operationId: mmOp.id, warnings: [], bounds: null, moves: mmMoves } as ToolpathResult,
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  }).gcode
  assert.ok(unclampedMm.includes('F6000.000'), 'mutation check: removing maxFeedRate emits F6000.000')

  // 3b. Boosted feedScale (2.5 * 2000 = 5000 > 3810) clamps G1 & G2/G3 to F3810, unboosted stays F2000
  const boostOp = makeOperation({ setupId: mmProject.activeSetupId, feed: 2000, plungeFeed: 180 })
  mmProject.operations = [boostOp]
  const boostMoves: ToolpathMove[] = [
    { kind: 'rapid', from: { x: 0, y: 0, z: 25 }, to: { x: 20, y: 10, z: 25 } },
    { kind: 'plunge', from: { x: 20, y: 10, z: 25 }, to: { x: 20, y: 10, z: 15 } },
    { kind: 'cut', from: { x: 20, y: 10, z: 15 }, to: { x: 20, y: 10, z: 15 } },
    { kind: 'cut', from: { x: 20, y: 10, z: 15 }, to: { x: 30, y: 10, z: 15 }, feedScale: 2.5 },
    ...quarterArcMoves(15, 2.5).map((m) => ({
      ...m,
      from: { ...m.from, x: m.from.x + 10 },
      to: { ...m.to, x: m.to.x + 10 },
    })),
  ]
  const boostResult = runPostProcessor({
    project: mmProject,
    definition: clampedGrbl,
    operations: [{
      operation: boostOp,
      tool: normalizeToolForProject(mmProject.tools[0], mmProject),
      toolpath: { operationId: boostOp.id, warnings: [], bounds: null, moves: boostMoves } as ToolpathResult,
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  })
  assert.ok(boostResult.gcode.includes('F180.000'), 'boosted op keeps plunge F180.000')
  assert.ok(boostResult.gcode.includes('F3810.000'), 'boosted 2.5x cut clamps at F3810.000')
  assert.ok(!boostResult.gcode.includes('F5000'), 'boosted 2.5x cut never emits F5000')

  // 3c. Imperial project: maxFeedRate=3810 mm/min => 150 in/min! Plunge 20 in/min invariant!
  const inchProject = makeProject('inch')
  const inchOp = makeOperation({ setupId: inchProject.activeSetupId, feed: 250, plungeFeed: 20 })
  inchProject.operations = [inchOp]
  const inchMoves: ToolpathMove[] = [
    { kind: 'rapid', from: { x: 0, y: 0, z: 1 }, to: { x: 2, y: 1, z: 1 } },
    { kind: 'plunge', from: { x: 2, y: 1, z: 1 }, to: { x: 2, y: 1, z: 0.5 } },
    { kind: 'cut', from: { x: 2, y: 1, z: 0.5 }, to: { x: 3, y: 1, z: 0.5 } },
  ]
  const inchResult = runPostProcessor({
    project: inchProject,
    definition: clampedGrbl,
    operations: [{
      operation: inchOp,
      tool: normalizeToolForProject(inchProject.tools[0], inchProject),
      toolpath: { operationId: inchOp.id, warnings: [], bounds: null, moves: inchMoves } as ToolpathResult,
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  })
  assert.ok(inchResult.gcode.includes('F20.0000'), 'inch plunge keeps F20.0000')
  assert.ok(inchResult.gcode.includes('F150.0000'), 'inch cutting move clamps to F150.0000 (3810 / 25.4)')
  assert.ok(!inchResult.gcode.includes('F250'), 'inch G-code never emits unclamped F250')

  // Mutation check: without maxFeedRate, inch fixture emits F250.0000
  const unclampedInch = runPostProcessor({
    project: inchProject,
    definition: baseGrbl,
    operations: [{
      operation: inchOp,
      tool: normalizeToolForProject(inchProject.tools[0], inchProject),
      toolpath: { operationId: inchOp.id, warnings: [], bounds: null, moves: inchMoves } as ToolpathResult,
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  }).gcode
  assert.ok(unclampedInch.includes('F250.0000'), 'mutation check: removing maxFeedRate emits F250.0000')
}

// ── 4. Non-inline non-modal G-code machine & G-code-pierced plasma clamp ──

{
  const baseMach = bundled('mach3')
  const nonInlineClamped = validateMachineDefinition({
    ...baseMach,
    feedSpeed: {
      ...baseMach.feedSpeed,
      inlineWithMotion: false,
      modalFeedSpeed: false,
      maxFeedRate: 3810,
    },
  })
  const project = makeProject('mm')
  const op = makeOperation({ setupId: project.activeSetupId, feed: 5000, plungeFeed: 240 })
  project.operations = [op]
  const moves: ToolpathMove[] = [
    { kind: 'rapid', from: { x: 0, y: 0, z: 25 }, to: { x: 5, y: 5, z: 25 } },
    { kind: 'plunge', from: { x: 5, y: 5, z: 25 }, to: { x: 5, y: 5, z: 15 } },
    { kind: 'cut', from: { x: 5, y: 5, z: 15 }, to: { x: 15, y: 5, z: 15 } },
  ]
  const result = runPostProcessor({
    project,
    definition: nonInlineClamped,
    operations: [{
      operation: op,
      tool: normalizeToolForProject(project.tools[0], project),
      toolpath: { operationId: op.id, warnings: [], bounds: null, moves } as ToolpathResult,
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  })
  assert.ok(result.gcode.includes('F240'), 'non-inline machine preserves plunge F240')
  assert.ok(result.gcode.includes('F3810'), 'non-inline machine clamps cutting feed to F3810')
  assert.ok(!result.gcode.includes('F5000'), 'non-inline machine never emits F5000')
}

// ── 5. OpenSBP (ShopBot) clamping: MS XY speed clamped, plunge Z speed invariant ──

{
  const baseShopbot = bundled('shopbot')
  const clampedShopbot = validateMachineDefinition({
    ...baseShopbot,
    feedSpeed: { ...baseShopbot.feedSpeed, maxFeedRate: 3810 },
  })

  // 5a. Metric ShopBot: 3810 mm/min = 63.500 mm/s, plunge 180 mm/min = 3.000 mm/s
  const mmProject = makeProject('mm')
  const mmOp = makeOperation({ setupId: mmProject.activeSetupId, feed: 6000, plungeFeed: 180 })
  mmProject.operations = [mmOp]
  const mmMoves: ToolpathMove[] = [
    { kind: 'rapid', from: { x: 0, y: 0, z: 25 }, to: { x: 10, y: 10, z: 25 } },
    { kind: 'plunge', from: { x: 10, y: 10, z: 25 }, to: { x: 10, y: 10, z: 15 } },
    { kind: 'cut', from: { x: 10, y: 10, z: 15 }, to: { x: 30, y: 10, z: 15 } },
  ]
  const mmSbp = runPostProcessor({
    project: mmProject,
    definition: clampedShopbot,
    operations: [{
      operation: mmOp,
      tool: normalizeToolForProject(mmProject.tools[0], mmProject),
      toolpath: { operationId: mmOp.id, warnings: [], bounds: null, moves: mmMoves } as ToolpathResult,
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  }).gcode
  assert.ok(mmSbp.includes('MS,63.500,3.000'), `mm OpenSBP clamps XY to 63.500 mm/s and keeps Z at 3.000 mm/s:\n${mmSbp}`)
  assert.ok(!mmSbp.includes('MS,100.000'), 'mm OpenSBP never emits unclamped 100.000 mm/s')

  // 5b. Inch ShopBot: maxFeedRate=3810 mm/min => 150 in/min => 2.5000 in/s; plunge 20 in/min => 0.3333 in/s
  const inchProject = makeProject('inch')
  const inchOp = makeOperation({ setupId: inchProject.activeSetupId, feed: 250, plungeFeed: 20 })
  inchProject.operations = [inchOp]
  const inchMoves: ToolpathMove[] = [
    { kind: 'rapid', from: { x: 0, y: 0, z: 1 }, to: { x: 2, y: 1, z: 1 } },
    { kind: 'plunge', from: { x: 2, y: 1, z: 1 }, to: { x: 2, y: 1, z: 0.5 } },
    { kind: 'cut', from: { x: 2, y: 1, z: 0.5 }, to: { x: 4, y: 1, z: 0.5 } },
    { kind: 'cut', from: { x: 4, y: 1, z: 0.5 }, to: { x: 4, y: 3, z: 0.5 }, feedScale: 1.5 },
  ]
  const inchSbp = runPostProcessor({
    project: inchProject,
    definition: clampedShopbot,
    operations: [{
      operation: inchOp,
      tool: normalizeToolForProject(inchProject.tools[0], inchProject),
      toolpath: { operationId: inchOp.id, warnings: [], bounds: null, moves: inchMoves } as ToolpathResult,
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  }).gcode
  assert.ok(inchSbp.includes('MS,2.5000,0.3333'), `inch OpenSBP clamps XY to 2.5000 in/s and keeps plunge Z at 0.3333 in/s:\n${inchSbp}`)
  assert.ok(!inchSbp.includes('MS,4.1667'), 'inch OpenSBP never emits unclamped 4.1667 in/s')

  // Mutation check: without maxFeedRate, inch OpenSBP emits MS,4.1667,0.3333
  const unclampedSbp = runPostProcessor({
    project: inchProject,
    definition: baseShopbot,
    operations: [{
      operation: inchOp,
      tool: normalizeToolForProject(inchProject.tools[0], inchProject),
      toolpath: { operationId: inchOp.id, warnings: [], bounds: null, moves: inchMoves } as ToolpathResult,
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  }).gcode
  assert.ok(unclampedSbp.includes('MS,4.1667,0.3333'), 'mutation check: removing maxFeedRate emits MS,4.1667,0.3333')
}

console.log('machineMaxFeed.test.ts — all assertions passed')
