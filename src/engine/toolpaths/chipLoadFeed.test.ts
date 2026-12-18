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
import { fitArcsInMachineMoves } from '../gcode/arcFitting'
import { BUNDLED_DEFINITIONS } from '../gcode/definitions'
import { runPostProcessor } from '../gcode/postprocessor'
import { machineMaxFeedInUnits, validateMachineDefinition, type MachineDefinition } from '../gcode/types'
import { defaultOperationForTarget } from '../../store/helpers/operationDefaults'
import { taperedBallGeometry } from '../../taperedBallGeometry'
import { cpuRatio, runPerfGate } from '../../test/cpuRatio'
import { projectWithFeatures } from '../../test/projectFixtures'
import { defaultTool, newProject, rectProfile, type Operation, type Project, type SketchFeature, type Tool } from '../../types/project'
import { RAPID_CONTACT_SENTINEL } from './ballContactAnalyzer'
import {
  applyFinishSurfaceChipLoadFeed,
  axialOverloadScale,
  effectiveChipContactRadius,
  radialChipThinningFactor,
  resolveChipLoadBaseFeed,
} from './chipLoadFeed'
import { DiscreteFeedRungQuantizer, discreteFeedRungs } from './engagement'
import { effectiveFeed } from './feed'
import { generateFinishSurfaceToolpath } from './finishSurface'
import type { HeightMap } from './finishSurfaceParallel'
import { computeOperationToolpath } from './generateOperation'
import { normalizeToolForProject } from './geometry'
import { createSurfaceStockMap } from './surfaceStockMap'
import type { NormalizedTool, PocketToolpathResult, ToolpathMove } from './types'

function approx(a: number, b: number, eps = 1e-6): boolean {
  return Math.abs(a - b) <= eps
}

function makeFinishOp(overrides: Partial<Operation> = {}): Operation {
  const project = newProject('ChipLoad Test', 'mm')
  const base = defaultOperationForTarget(project, 'finish_surface', 'finish', { source: 'stock' }, 0)
  return {
    ...base,
    stepover: 0.3,
    stepdown: 0.5,
    feed: 1800,
    plungeFeed: 400,
    rpm: 18000,
    ...overrides,
  }
}

function makeBallTool(diameter = 6.35, flutes = 2, defaultChipLoad?: number): NormalizedTool & { defaultChipLoad?: number } {
  const project = newProject('Tool', 'mm')
  const tool = {
    ...defaultTool('mm', 1),
    id: 'ball-1',
    type: 'ball_endmill' as const,
    diameter,
    flutes,
    ...(defaultChipLoad !== undefined ? { defaultChipLoad } : {}),
  }
  const normalized = normalizeToolForProject(tool, project)
  return {
    ...normalized,
    ...(defaultChipLoad !== undefined ? { defaultChipLoad } : {}),
  }
}

function makeTaperedBallTool(): NormalizedTool {
  const project = newProject('Tapered', 'mm')
  // 1/4" (6.35 mm) shank, 1/16" (1.5875 mm) tip -> r_tip = 0.79375 mm, beta = 5 deg
  const tool = {
    ...defaultTool('mm', 1),
    id: 'tapered-1',
    type: 'tapered_ball_endmill' as const,
    diameter: 6.35,
    tipRadius: 0.79375,
    taperAngle: 5,
    cuttingLength: 25.4,
    flutes: 2,
  }
  const normalized = normalizeToolForProject(tool, project)
  assert.ok(normalized.taperedBall, 'tapered ball profile must normalize')
  return normalized
}

function makeMachine(maxFeedRate?: number): Pick<MachineDefinition, 'feedSpeed'> {
  return {
    feedSpeed: {
      feedCommand: 'F',
      rpmCommand: 'S',
      spindleOnCW: 'M3',
      spindleOnCCW: 'M4',
      spindleOff: 'M5',
      inlineWithMotion: true,
      modalFeedSpeed: true,
      ...(maxFeedRate !== undefined ? { maxFeedRate } : {}),
    },
  }
}

function cutMove(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, extra: Partial<ToolpathMove> = {}): ToolpathMove {
  return {
    kind: 'cut',
    from: { x: x0, y: y0, z: z0 },
    to: { x: x1, y: y1, z: z1 },
    ...extra,
  }
}

// ── 1. DiscreteFeedRungQuantizer (#498/#591 extension up to 2.5x) ──

{
  const rungs = discreteFeedRungs({ minScale: 0.25, maxScale: 2.5 })
  assert.equal(rungs[0], 2.5, 'top rung must be 2.5x')
  assert.equal(rungs[rungs.length - 1], 0.25, 'bottom rung must be slotScale')
  for (let i = 1; i < rungs.length; i += 1) {
    assert.ok(rungs[i] < rungs[i - 1], 'rungs must be strictly descending')
  }

  const quantizer = new DiscreteFeedRungQuantizer({
    minScale: 0.25,
    maxScale: 2.5,
    upwardHoldDistance: 0.75, // 3 * 0.25 mm cellSize
  })
  // Start boosted at 2.0x
  assert.equal(quantizer.step(2.0, 0.25), 2.0)
  // Immediate drop to conservative rung (0.40) <= 0.5x on roughing plug entry
  const dropped = quantizer.step(0.5, 0.25)
  assert.ok(approx(dropped, 0.4, 1e-9), `must drop immediately on entry to <= 0.5 rung (0.40), got ${dropped}`)
  // Brief 2-cell recovery (< 3 * cellSize = 0.75) must stay held at 0.40
  assert.ok(approx(quantizer.step(2.1, 0.25), 0.4, 1e-9), 'must hold for cell 1')
  assert.ok(approx(quantizer.step(2.1, 0.25), 0.4, 1e-9), 'must hold for cell 2')
  assert.ok(approx(quantizer.step(2.1, 0.25), 0.4, 1e-9), 'must hold for cell 3 (3 * cellSize elapsed after this)')
  // Fourth cell after >= 3 * cellSize rises back to 2.0 (2.1 clears 2.0 + margin)
  assert.equal(quantizer.step(2.1, 0.25), 2.0, 'must rise after >= 3 * cellSize qualifying travel')
  console.log('DiscreteFeedRungQuantizer tests: PASSED')
}

// ── 2. Validation & Base Feed (F_base = targetChipLoad * flutes * rpm; refuse with finishChipLoadInvalid) ──

{
  const ball = makeBallTool(6.35, 2)
  const moves = [cutMove(0, 0, 0, 1, 0, 0)]

  // Missing targetChipLoad and no defaultChipLoad -> refuse
  const missingRes = applyFinishSurfaceChipLoadFeed({
    moves,
    operation: makeFinishOp({ finishFeedMode: 'chip_load', targetChipLoad: undefined }),
    tool: ball,
    units: 'mm',
  })
  assert.equal(missingRes.valid, false)
  assert.equal(missingRes.moves.length, 0)
  assert.deepEqual(missingRes.warnings, [{ code: 'finishChipLoadInvalid' }])

  // Non-positive targetChipLoad must refuse even when tool.defaultChipLoad is valid (never invent feeds)
  const zeroOpRes = applyFinishSurfaceChipLoadFeed({
    moves,
    operation: makeFinishOp({ finishFeedMode: 'chip_load', targetChipLoad: 0 }),
    tool: makeBallTool(6.35, 2, 0.05),
    units: 'mm',
  })
  assert.equal(zeroOpRes.valid, false)
  assert.deepEqual(zeroOpRes.warnings, [{ code: 'finishChipLoadInvalid' }])

  // Invalid flutes / rpm -> refuse
  const badRpm = resolveChipLoadBaseFeed(makeFinishOp({ targetChipLoad: 0.05, rpm: 0 }), ball)
  assert.equal(badRpm.valid, false)
  const badFlutes = resolveChipLoadBaseFeed(makeFinishOp({ targetChipLoad: 0.05, rpm: 18000 }), { flutes: 0 })
  assert.equal(badFlutes.valid, false)

  // Valid F_base = 0.05 * 2 * 18000 = 1800
  const validBase = resolveChipLoadBaseFeed(makeFinishOp({ targetChipLoad: 0.05, rpm: 18000 }), ball)
  assert.equal(validBase.valid, true)
  assert.ok(approx(validBase.baseFeed, 1800))

  // Falls back to tool.defaultChipLoad when operation.targetChipLoad is undefined
  const defaultBase = resolveChipLoadBaseFeed(
    makeFinishOp({ targetChipLoad: undefined, rpm: 12000 }),
    makeBallTool(6.35, 3, 0.04),
  )
  assert.equal(defaultBase.valid, true)
  assert.ok(approx(defaultBase.baseFeed, 0.04 * 3 * 12000))
  console.log('Chip-load validation & F_base tests: PASSED')
}

// ── 3. Spherical & Tapered-Ball Physics Oracle (Contract 01 §4) ──

{
  // Independent formula oracle for ball endmill at theta = 0 and theta = 60 deg
  const ball = makeBallTool(6.35, 2)
  const rTip = 3.175
  const ap = 0.25
  // theta = 0 -> cosTheta = 1, h_chip = ap = 0.25, cosTop = 1 - 0.25/3.175
  const cosTopFlat = 1 - ap / rTip
  const oracleBallFlat = rTip * Math.sqrt(1 - cosTopFlat * cosTopFlat)
  assert.ok(approx(effectiveChipContactRadius(ball, 1, ap), oracleBallFlat, 1e-9))

  // theta = 60 deg -> cosTheta = 0.5
  const cosTop60 = Math.max(0, 0.5 - ap / rTip)
  const oracleBall60 = rTip * Math.sqrt(1 - cosTop60 * cosTop60)
  assert.ok(approx(effectiveChipContactRadius(ball, 0.5, ap), oracleBall60, 1e-9))

  // Tapered ball: verify both spherical (h_chip <= h_tan) and cone flank (h_chip > h_tan)
  const tapered = makeTaperedBallTool()
  const tb = taperedBallGeometry({
    type: 'tapered_ball_endmill',
    diameter: 6.35,
    tipRadius: 0.79375,
    taperAngle: 5,
    cuttingLength: 25.4,
  })!
  // Steep wall cos(60) = 0.5, ap = 0.5 -> h_chip = 0.79375*0.5 + 0.5 = 0.896875 > h_tan (~0.7246)
  const hChipCone = tb.tipRadius * (1 - 0.5) + 0.5
  assert.ok(hChipCone > tb.tanHeight)
  const oracleCone = Math.min(tb.fluteTopRadius, tb.tanRadius + (hChipCone - tb.tanHeight) * Math.tan((5 * Math.PI) / 180))
  assert.ok(approx(effectiveChipContactRadius(tapered, 0.5, 0.5), oracleCone, 1e-9))

  // CTF_radial oracle: capped at 2.5, 1.0 when disabled or ae >= r_eff_chip
  assert.equal(radialChipThinningFactor(0.2, 1.0, false), 1.0)
  assert.equal(radialChipThinningFactor(1.2, 1.0, true), 1.0)
  assert.equal(radialChipThinningFactor(0.01, 2.0, true), 2.5)
  const ratio = 0.25 / 1.5
  const oracleCtf = 1 / Math.sqrt(ratio * (2 - ratio))
  assert.ok(approx(radialChipThinningFactor(0.25, 1.5, true), oracleCtf, 1e-9))

  // Overload guard: 4x ap -> sqrt(1/4) = 0.5
  assert.ok(approx(axialOverloadScale(2.0, 0.5, 0.25), 0.5, 1e-9))
  assert.ok(approx(axialOverloadScale(100, 0.5, 0.25), 0.25, 1e-9))
  console.log('Contact physics & CTF_radial oracle tests: PASSED')
}

// ── 4. Unconfigured Machine Max-Feed Lock (feedScale <= 1.0 + chipLoadBoostNeedsMaxFeed) ──

{
  const ball = makeBallTool(6.35, 2)
  const moves = [
    cutMove(0, 0, 0, 1, 0, 0),
    cutMove(1, 0, 0, 2, 0, 0),
  ]
  const res = applyFinishSurfaceChipLoadFeed({
    moves,
    operation: makeFinishOp({
      finishFeedMode: 'chip_load',
      targetChipLoad: 0.05,
      rpm: 18000,
      stepover: 0.1, // tiny stepover -> would boost to 2.5x if allowed
      chipLoadAllowBoost: true,
      chipLoadMaxFeed: undefined,
    }),
    tool: ball,
    units: 'mm',
    machine: makeMachine(undefined), // maxFeedRate unconfigured
    nominalAp: 0.5,
  })
  assert.equal(res.valid, true)
  assert.ok(res.warnings.some((w) => w.code === 'chipLoadBoostNeedsMaxFeed'), 'must emit chipLoadBoostNeedsMaxFeed')
  for (const m of res.moves) {
    assert.ok((m.feedScale ?? 1) <= 1.0, `feedScale must be <= 1.0 when machine max feed is unconfigured, got ${m.feedScale}`)
  }

  // When chipLoadAllowBoost is explicitly false, no chipLoadBoostNeedsMaxFeed warning
  const noBoostRes = applyFinishSurfaceChipLoadFeed({
    moves,
    operation: makeFinishOp({
      finishFeedMode: 'chip_load',
      targetChipLoad: 0.05,
      rpm: 18000,
      stepover: 0.1,
      chipLoadAllowBoost: false,
      chipLoadMaxFeed: undefined,
    }),
    tool: ball,
    units: 'mm',
    machine: makeMachine(undefined),
    nominalAp: 0.5,
  })
  assert.equal(noBoostRes.warnings.length, 0, 'no warning when boost is disabled')
  console.log('Unconfigured machine max-feed lock tests: PASSED')
}

// ── 5. Machine maxFeedRate = 3810 mm/min clamp in mm and inch (+ plunge invariant) ──

{
  const machine = makeMachine(3810) // 3810 mm/min = 150 in/min
  assert.ok(approx(machineMaxFeedInUnits(machine, 'inch')!, 150, 1e-6))

  // mm project: F_base = 0.0705556 * 2 * 18000 ≈ 2540 mm/min, maxScale = 3810 / 2540 = 1.5
  const ballMm = makeBallTool(6.35, 2)
  const movesMm: ToolpathMove[] = [
    { kind: 'rapid', from: { x: 0, y: 0, z: 10 }, to: { x: 0, y: 0, z: 5 } },
    { kind: 'plunge', from: { x: 0, y: 0, z: 5 }, to: { x: 0, y: 0, z: 0 } },
    cutMove(0, 0, 0, 2, 0, 0),
    cutMove(2, 0, 0, 4, 0, 0),
  ]
  const resMm = applyFinishSurfaceChipLoadFeed({
    moves: movesMm,
    operation: makeFinishOp({
      finishFeedMode: 'chip_load',
      targetChipLoad: 2540 / (2 * 18000),
      rpm: 18000,
      plungeFeed: 400,
      stepover: 0.1, // tiny stepover -> radial CTF wants 2.5x, ceiling locks at 1.5x (3810)
      chipLoadAllowBoost: true,
    }),
    tool: ballMm,
    units: 'mm',
    machine,
    nominalAp: 0.5,
  })
  assert.equal(resMm.warnings.length, 0)
  assert.equal(resMm.moves[0].feedScale, undefined, 'rapid must not carry feedScale')
  assert.equal(resMm.moves[1].feedScale, undefined, 'plunge must not carry feedScale')
  assert.equal(effectiveFeed('plunge', resMm.moves[1].feedScale, resMm.baseFeed, 400), 400)
  for (const m of resMm.moves.slice(2)) {
    const f = effectiveFeed('cut', m.feedScale, resMm.baseFeed, 400)
    assert.ok(f <= 3810 + 1e-9, `mm cut feed ${f} exceeded machine max 3810`)
    assert.ok(f > resMm.baseFeed, `expected boosted feed > ${resMm.baseFeed}, got ${f}`)
  }

  // inch project: F_base = 100 in/min, machine max = 150 in/min (3810 / 25.4)
  const projectIn = newProject('Inch', 'inch')
  const toolIn = normalizeToolForProject({
    ...defaultTool('inch', 1),
    id: 'ball-in',
    type: 'ball_endmill',
    diameter: 0.25,
    flutes: 2,
  }, projectIn)
  const opIn = {
    ...defaultOperationForTarget(projectIn, 'finish_surface', 'finish', { source: 'stock' }, 0),
    finishFeedMode: 'chip_load' as const,
    targetChipLoad: 100 / (2 * 18000),
    rpm: 18000,
    plungeFeed: 20,
    stepover: 0.004,
    stepdown: 0.02,
    chipLoadAllowBoost: true,
  }
  const resIn = applyFinishSurfaceChipLoadFeed({
    moves: movesMm,
    operation: opIn,
    tool: toolIn,
    units: 'inch',
    machine,
    nominalAp: 0.02,
  })
  assert.ok(approx(resIn.effectiveMaxFeed, 150, 1e-6))
  for (const m of resIn.moves.slice(2)) {
    const f = effectiveFeed('cut', m.feedScale, resIn.baseFeed, 20)
    assert.ok(f <= 150 + 1e-9, `inch cut feed ${f} exceeded 150 in/min`)
    assert.ok(approx(f, 150, 1e-6), `expected inch cut feed clamped to 150 in/min, got ${f}`)
  }

  // Operation chipLoadMaxFeed tighter than machine maxFeedRate wins; effectiveFeed maxCutFeed clamps cuts while keeping plunge invariant
  const tightRes = applyFinishSurfaceChipLoadFeed({
    moves: movesMm,
    operation: makeFinishOp({
      finishFeedMode: 'chip_load',
      targetChipLoad: 2540 / (2 * 18000),
      rpm: 18000,
      plungeFeed: 400,
      stepover: 0.1,
      chipLoadAllowBoost: true,
      chipLoadMaxFeed: 3000, // tighter than 3810 machine limit
    }),
    tool: ballMm,
    units: 'mm',
    machine,
    nominalAp: 0.5,
  })
  assert.ok(approx(tightRes.effectiveMaxFeed, 3000, 1e-6))
  for (const m of tightRes.moves.slice(2)) {
    const f = effectiveFeed('cut', m.feedScale, tightRes.baseFeed, 400)
    assert.ok(f <= 3000 + 1e-9, `operation chipLoadMaxFeed 3000 exceeded: ${f}`)
  }
  assert.equal(effectiveFeed('cut', 2.0, 2540, 400, 3810), 3810)
  assert.equal(effectiveFeed('plunge', 2.0, 2540, 400, 3810), 400)

  // When F_base > machineMaxFeed, even unboosted cuts clamp below 1.0
  const overBaseRes = applyFinishSurfaceChipLoadFeed({
    moves: movesMm,
    operation: makeFinishOp({
      finishFeedMode: 'chip_load',
      targetChipLoad: 5000 / (2 * 18000),
      rpm: 18000,
      plungeFeed: 400,
      stepover: 2.0,
      chipLoadAllowBoost: false,
    }),
    tool: ballMm,
    units: 'mm',
    machine,
    nominalAp: 0.5,
  })
  for (const m of overBaseRes.moves.slice(2)) {
    const f = effectiveFeed('cut', m.feedScale, overBaseRes.baseFeed, 400)
    assert.ok(f <= 3810 + 1e-9, `F_base > maxFeedRate must clamp to 3810, got ${f}`)
  }
  console.log('Machine maxFeedRate = 3810 mm/min clamp (mm & inch) tests: PASSED')
}

// ── 6. 4x Roughing/Rest-Plug Immediate Drop + >= 3 * cellSize Hysteresis + moveChipLoadRatio ──

{
  // Stock map: 40 x 4 cells at cellSize = 0.25 mm (X = 0..10 mm).
  // Nominal stockZ = 0.5 mm (ap_nominal = 0.5 mm at Z = 0).
  // Plug at X in [2.5, 4.0) has stockZ = 2.0 mm (ap_local = 2.0 mm = 4 * ap_nominal).
  const cellSize = 0.25
  const stockMap = createSurfaceStockMap({
    width: 40,
    height: 4,
    minX: 0,
    minY: 0,
    cellSize,
    initialStockZ: 0.5,
  })
  for (let row = 0; row < stockMap.height; row += 1) {
    for (let col = 10; col < 16; col += 1) {
      stockMap.stockZ[row * stockMap.width + col] = 2.0
    }
  }

  // 40 moves of 0.25 mm each along Y = 0.5, Z = 0
  const moves: ToolpathMove[] = [
    { kind: 'rapid', from: { x: 0, y: 0.5, z: 5 }, to: { x: 0, y: 0.5, z: 2 } },
    { kind: 'plunge', from: { x: 0, y: 0.5, z: 2 }, to: { x: 0, y: 0.5, z: 0 } },
  ]
  for (let s = 0; s < 36; s += 1) {
    moves.push(cutMove(s * 0.25, 0.5, 0, (s + 1) * 0.25, 0.5, 0))
  }

  const ball = makeBallTool(6.35, 2)
  const machine = makeMachine(6000)

  // Test both boosted (chipLoadAllowBoost: true) and downward-only (chipLoadAllowBoost: false)
  for (const allowBoost of [true, false] as const) {
    const label = allowBoost ? 'chip_load(boost)' : 'chip_load(no-boost)'
    const res = applyFinishSurfaceChipLoadFeed({
      moves,
      operation: makeFinishOp({
        finishFeedMode: 'chip_load',
        targetChipLoad: 0.05,
        rpm: 18000,
        stepover: 0.15,
        chipLoadAllowBoost: allowBoost,
      }),
      tool: ball,
      units: 'mm',
      machine,
      stockMap,
      nominalAp: 0.5,
      cellSize,
    })

    const ratio = res.moveChipLoadRatio!
    assert.ok(ratio instanceof Uint8Array && ratio.length === moves.length)
    assert.equal(ratio[0], RAPID_CONTACT_SENTINEL, 'rapid must have sentinel 255')
    assert.equal(ratio[1], RAPID_CONTACT_SENTINEL, 'plunge must have sentinel 255')

    // Moves before plug: cut index 2..10 (X ending <= 2.25)
    const prePlugScale = res.moves[2].feedScale ?? 1
    if (allowBoost) {
      assert.ok(prePlugScale > 1.0, `${label} pre-plug should boost > 1.0, got ${prePlugScale}`)
    } else {
      assert.equal(prePlugScale, 1.0, `${label} must never boost > 1.0`)
    }

    // Move entering plug: s = 9 ends at X = 2.5 (col 10, stockZ = 2.0), move index = 2 + 9 = 11
    // Find first move whose midpoint or endpoint samples the 2.0 mm plug
    const firstPlugIdx = res.moves.findIndex((m, idx) => idx >= 2 && m.to.x >= 2.75)
    const entryScale = res.moves[firstPlugIdx].feedScale ?? 1
    assert.ok(entryScale <= 0.5 + 1e-6, `${label}: 4x plug entry must drop feedScale immediately to <= 0.5, got ${entryScale}`)
    assert.ok(ratio[firstPlugIdx] < ratio[2], `${label}: moveChipLoadRatio must reflect plug slowdown`)

    // Exiting plug: first move after plug entry whose midpoint and endpoint are both back at nominal stock (<= 0.51)
    const exitIdx = res.moves.findIndex((m, idx) =>
      idx > firstPlugIdx
      && stockMap.sampleStockZ(0.5 * (m.from.x + m.to.x), 0.5 * (m.from.y + m.to.y)) <= 0.51
      && stockMap.sampleStockZ(m.to.x, m.to.y) <= 0.51,
    )
    assert.ok(exitIdx > firstPlugIdx, 'must find exit move back in nominal stock')
    assert.ok((res.moves[exitIdx].feedScale ?? 1) <= 0.5 + 1e-6, `${label}: exit move 0 must hold reduced feed`)
    assert.ok((res.moves[exitIdx + 1].feedScale ?? 1) <= 0.5 + 1e-6, `${label}: exit move 1 must hold reduced feed`)
    assert.ok((res.moves[exitIdx + 2].feedScale ?? 1) <= 0.5 + 1e-6, `${label}: exit move 2 must hold reduced feed`)
    // After >= 3 * cellSize (0.75 mm) recovery, feed rises back up
    const recoveredScale = res.moves[exitIdx + 3].feedScale ?? 1
    assert.ok(recoveredScale > entryScale, `${label}: must recover after >= 3 * cellSize (${recoveredScale} vs ${entryScale})`)
  }
  console.log('4x plug immediate drop, >= 3*cellSize hysteresis & moveChipLoadRatio tests: PASSED')
}

// ── 7. arcFitting G2/G3 Survival & arcChordError Preservation ──

{
  // Circular Waterline loop of 48 chords at Z = -2, radius 10 mm, with heightMap slope
  // and uniform stockMap depth so discrete rungs keep all circle chords on one rung.
  const radius = 10
  const segments = 48
  const circleMoves: ToolpathMove[] = []
  for (let i = 0; i < segments; i += 1) {
    const a0 = (i / segments) * 2 * Math.PI
    const a1 = ((i + 1) / segments) * 2 * Math.PI
    circleMoves.push({
      kind: 'cut',
      from: { x: radius * Math.cos(a0), y: radius * Math.sin(a0), z: -2 },
      to: { x: radius * Math.cos(a1), y: radius * Math.sin(a1), z: -2 },
      arcChordError: 0.002,
      source: 'waterline_contour',
    })
  }

  // HeightMap representing a symmetric conical frustum (constant slope along circle)
  const hmCell = 0.5
  const hmWidth = 60
  const hmHeight = 60
  const hmData = new Float32Array(hmWidth * hmHeight)
  for (let r = 0; r < hmHeight; r += 1) {
    const y = -15 + (r + 0.5) * hmCell
    for (let c = 0; c < hmWidth; c += 1) {
      const x = -15 + (c + 0.5) * hmCell
      hmData[r * hmWidth + c] = 5 - 0.5 * Math.hypot(x, y)
    }
  }
  const heightMap: HeightMap = {
    data: hmData,
    width: hmWidth,
    height: hmHeight,
    originX: -15,
    originY: -15,
    cellSize: hmCell,
  }

  const res = applyFinishSurfaceChipLoadFeed({
    moves: circleMoves,
    operation: makeFinishOp({
      finishFeedMode: 'chip_load',
      targetChipLoad: 0.04,
      rpm: 18000,
      stepover: 0.2,
      arcFittingEnabled: true,
      chipLoadAllowBoost: true,
    }),
    tool: makeBallTool(6.35, 2),
    units: 'mm',
    machine: makeMachine(5000),
    heightMap,
    nominalAp: 0.3,
  })

  // Every chord must preserve arcChordError and stay on one rung so fitArcs produces G2/G3 arcs
  const uniqueScales = new Set(res.moves.map((m) => m.feedScale ?? 1))
  assert.equal(uniqueScales.size, 1, `circular arc must share one discrete feedScale, got ${[...uniqueScales]}`)
  for (const m of res.moves) {
    assert.equal(m.arcChordError, 0.002, 'arcChordError must be preserved verbatim')
  }
  const fitted = fitArcsInMachineMoves(res.moves, 0.02, 90)
  assert.ok(fitted.some((d) => d.kind === 'arc'), 'arcFitting must emit G2/G3 arcs after rung quantization')
  console.log('arcFitting G2/G3 survival & arcChordError preservation tests: PASSED')
}

// ── 8. Legacy 'fixed' / undefined Byte-Identity ──

{
  const ball = makeBallTool(6.35, 2)
  const moves = [
    { kind: 'rapid' as const, from: { x: 0, y: 0, z: 5 }, to: { x: 0, y: 0, z: 2 } },
    { kind: 'plunge' as const, from: { x: 0, y: 0, z: 2 }, to: { x: 0, y: 0, z: 0 } },
    cutMove(0, 0, 0, 5, 0, 0),
    cutMove(5, 0, 0, 10, 0, 0),
  ]
  for (const mode of [undefined, 'fixed'] as const) {
    const res = applyFinishSurfaceChipLoadFeed({
      moves,
      operation: makeFinishOp({ finishFeedMode: mode }),
      tool: ball,
      units: 'mm',
      machine: makeMachine(3810),
    })
    assert.equal(res.applied, false)
    assert.equal(res.warnings.length, 0)
    assert.equal(res.moves, moves, 'legacy fixed/undefined must return original moves array untouched')
  }
  console.log('Legacy fixed/undefined byte-identity tests: PASSED')
}

// ── 9. O(1) Fast Pass Verification & Performance Gate ──

{
  const stockMap = createSurfaceStockMap({
    width: 100,
    height: 100,
    minX: 0,
    minY: 0,
    cellSize: 0.5,
    initialStockZ: 0.5,
  })
  const makeManyMoves = (count: number): ToolpathMove[] => {
    const arr: ToolpathMove[] = []
    for (let i = 0; i < count; i += 1) {
      const x0 = (i % 90) * 0.5
      const y0 = Math.floor(i / 90) * 0.5
      arr.push(cutMove(x0, y0, 0, x0 + 0.5, y0, 0))
    }
    return arr
  }

  const moves20k = makeManyMoves(20_000)
  const moves2k = makeManyMoves(2_000)
  const op = makeFinishOp({
    finishFeedMode: 'chip_load',
    targetChipLoad: 0.05,
    rpm: 18000,
    stepover: 0.2,
    chipLoadAllowBoost: true,
  })
  const tool = makeBallTool(6.35, 2)
  const machine = makeMachine(5000)

  // Deterministic unconditional check: output sizes & sentinel invariants
  const out20k = applyFinishSurfaceChipLoadFeed({
    moves: moves20k,
    operation: op,
    tool,
    units: 'mm',
    machine,
    stockMap,
    nominalAp: 0.5,
  })
  assert.equal(out20k.moves.length, 20_000)
  assert.equal(out20k.moveChipLoadRatio?.length, 20_000)

  runPerfGate('O(1) chip-load feed pass linearity (20k vs 10 x 2k)', () => {
    // Warm JIT
    applyFinishSurfaceChipLoadFeed({ moves: moves2k, operation: op, tool, units: 'mm', machine, stockMap, nominalAp: 0.5 })
    applyFinishSurfaceChipLoadFeed({ moves: moves20k, operation: op, tool, units: 'mm', machine, stockMap, nominalAp: 0.5 })
    const { ratio, subjectMs, referenceMs } = cpuRatio(
      {
        run: () => {
          applyFinishSurfaceChipLoadFeed({ moves: moves20k, operation: op, tool, units: 'mm', machine, stockMap, nominalAp: 0.5 })
        },
      },
      {
        run: () => {
          for (let r = 0; r < 10; r += 1) {
            applyFinishSurfaceChipLoadFeed({ moves: moves2k, operation: op, tool, units: 'mm', machine, stockMap, nominalAp: 0.5 })
          }
        },
      },
    )
    console.log(`  perf: 20k=${subjectMs.toFixed(2)}ms vs 10x2k=${referenceMs.toFixed(2)}ms (ratio=${ratio.toFixed(2)}x)`)
    assert.ok(ratio < 1.8, `expected O(1) linear scaling ratio < 1.8, got ${ratio.toFixed(2)}`)
  })
  console.log('O(1) fast-pass verification: PASSED')
}

// ── 10. End-to-End computeOperationToolpath() + Postprocessor / OpenSBP Integration ──

{
  function buildGridMeshStlDataUrl(
    nx: number,
    ny: number,
    step: number,
    zAt: (x: number, y: number) => number,
  ): string {
    const cols = nx + 1
    const rows = ny + 1
    const positions = new Float32Array(cols * rows * 3)
    for (let iy = 0; iy < rows; iy += 1) {
      const y = iy * step
      for (let ix = 0; ix < cols; ix += 1) {
        const x = ix * step
        const v = (iy * cols + ix) * 3
        positions[v] = x
        positions[v + 1] = y
        positions[v + 2] = zAt(x, y)
      }
    }
    const lines = ['solid chipload_e2e']
    const emitTri = (a: number, b: number, c: number) => {
      const ia = a * 3
      const ib = b * 3
      const ic = c * 3
      lines.push('  facet normal 0 0 0', '    outer loop')
      lines.push(`      vertex ${positions[ia]} ${positions[ia + 1]} ${positions[ia + 2]}`)
      lines.push(`      vertex ${positions[ib]} ${positions[ib + 1]} ${positions[ib + 2]}`)
      lines.push(`      vertex ${positions[ic]} ${positions[ic + 1]} ${positions[ic + 2]}`)
      lines.push('    endloop', '  endfacet')
    }
    for (let iy = 0; iy < ny; iy += 1) {
      for (let ix = 0; ix < nx; ix += 1) {
        const a = iy * cols + ix
        const b = a + 1
        const c = (iy + 1) * cols + ix
        const d = c + 1
        emitTri(a, b, d)
        emitTri(a, d, c)
      }
    }
    lines.push('endsolid chipload_e2e')
    return `data:model/stl;base64,${Buffer.from(lines.join('\n'), 'utf8').toString('base64')}`
  }

  function bundledMachine(id: string, maxFeedRate?: number): MachineDefinition {
    const base = BUNDLED_DEFINITIONS.find((d) => d.id === id)
    assert.ok(base, `missing bundled machine ${id}`)
    const copy = structuredClone(base)
    if (maxFeedRate !== undefined) {
      copy.feedSpeed = { ...copy.feedSpeed, maxFeedRate }
    }
    return validateMachineDefinition(copy)
  }

  function makeStlFeature(id: string, width: number, height: number, zTop: number, stlDataUrl: string): SketchFeature {
    return {
      id,
      name: 'Relief Model',
      kind: 'stl',
      folderId: null,
      operation: 'model',
      z_top: zTop,
      z_bottom: 0,
      visible: true,
      locked: false,
      stl: {
        format: 'stl',
        fileData: stlDataUrl,
        scale: 1,
        axisSwap: 'none',
        silhouettePaths: [[
          { x: 0, y: 0 },
          { x: width, y: 0 },
          { x: width, y: height },
          { x: 0, y: height },
        ]],
      },
      sketch: {
        profile: rectProfile(0, 0, width, height),
        origin: { x: 0, y: 0 },
        orientationAngle: 0,
        dimensions: [],
        constraints: [],
      },
    }
  }

  // 10a. Legacy 'fixed' / undefined byte-identity & unconfigured machine lock
  const grblUnlimited = bundledMachine('grbl', undefined)
  const grblLimited = bundledMachine('grbl', 3810)
  const shopbotLimited = bundledMachine('shopbot', 3810)

  const mmSize = 24
  // Relief with plateau Z=9.5 and a 6 mm narrow central groove at Z=7.5 (unroughable by Ø12 mm flat)
  const mmStl = buildGridMeshStlDataUrl(24, 24, 1.0, (x, y) => {
    return x >= 9 && x <= 15 && y >= 9 && y <= 15 ? 7.5 : 9.5
  })
  const mmModel = makeStlFeature('model-mm', mmSize, mmSize, 10, mmStl)
  const mmBase = newProject('E2E ChipLoad MM', 'mm')
  mmBase.meta = {
    ...mmBase.meta,
    maxTravelZ: 30,
    machineDefinitions: [grblUnlimited],
    selectedMachineId: grblUnlimited.id,
  }
  mmBase.stock = { ...mmBase.stock, profile: rectProfile(0, 0, mmSize, mmSize), thickness: 10 }
  const roughFlatTool: Tool = {
    ...defaultTool('mm', 1),
    id: 'flat-rough-12',
    name: '12mm Flat Rough',
    type: 'flat_endmill',
    diameter: 12,
    flutes: 2,
    defaultStepdown: 5,
    defaultStepover: 0.4,
    maxCutDepth: 20,
  }
  const finishBallTool: Tool = {
    ...defaultTool('mm', 2),
    id: 'ball-finish-6',
    name: '1/4 Ball Finish',
    type: 'ball_endmill',
    diameter: 6.35,
    flutes: 2,
    cuttingLength: 20,
    defaultStepdown: 1.0,
    defaultStepover: 0.15,
    maxCutDepth: 20,
  }
  mmBase.tools.push(roughFlatTool, finishBallTool)

  const roughOp: Operation = {
    ...defaultOperationForTarget(mmBase, 'rough_surface', 'rough', { source: 'features', featureIds: [mmModel.id] }, 0),
    id: 'op-rough-mm',
    toolRef: roughFlatTool.id,
    stepdown: 5.0,
    stepover: 0.4,
    feed: 2000,
    plungeFeed: 500,
    rpm: 18000,
    stockToLeaveRadial: 0.5,
    stockToLeaveAxial: 0.5,
  }
  const baseFinishOp: Operation = {
    ...defaultOperationForTarget(mmBase, 'finish_surface', 'finish', { source: 'features', featureIds: [mmModel.id] }, 1),
    id: 'op-finish-mm',
    toolRef: finishBallTool.id,
    pocketPattern: 'parallel',
    pocketAngle: 0,
    stepdown: 1.0,
    stepover: 0.08, // light stepover -> radial CTF boost when allowed
    feed: 1800,
    plungeFeed: 400,
    rpm: 18000,
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
  }

  // Clamp at left edge forces applyClampWarnings + optimizeLinearMoves to alter move count
  const mmClampsProject = projectWithFeatures(
    {
      ...mmBase,
      clamps: [{
        id: 'clamp-edge',
        name: 'Edge Clamp',
        type: 'step_clamp',
        x: 1,
        y: 1,
        w: 3,
        h: 22,
        height: 18,
        visible: true,
      }],
      operations: [roughOp, baseFinishOp],
    },
    [mmModel],
  )

  const omittedEnv = computeOperationToolpath(mmClampsProject, baseFinishOp)!
  const fixedOp: Operation = { ...baseFinishOp, finishFeedMode: 'fixed' }
  const fixedEnv = computeOperationToolpath({ ...mmClampsProject, operations: [roughOp, fixedOp] }, fixedOp)!
  assert.deepEqual(fixedEnv.result.moves, omittedEnv.result.moves, "'fixed' and omitted finishFeedMode must be byte-identical")
  assert.deepEqual(fixedEnv.result.warnings, omittedEnv.result.warnings)
  assert.equal(fixedEnv.result.ballContactTelemetry?.moveChipLoadRatio, undefined)
  for (const m of fixedEnv.result.moves) {
    assert.equal(m.feedScale, undefined, 'legacy fixed finish must not set feedScale')
  }

  // 10b. Unconfigured machine maxFeedRate -> feedScale <= 1.0 + chipLoadBoostNeedsMaxFeed
  const chipLoadOpMm: Operation = {
    ...baseFinishOp,
    finishFeedMode: 'chip_load',
    targetChipLoad: 2540 / (2 * 18000), // F_base = 2540 mm/min
    chipLoadAllowBoost: true,
  }
  const unlimitedProject = {
    ...mmClampsProject,
    operations: [roughOp, chipLoadOpMm],
  }
  const unlimitedEnv = computeOperationToolpath(unlimitedProject, chipLoadOpMm)!
  assert.ok(
    unlimitedEnv.result.warnings.some((w) => w.code === 'chipLoadBoostNeedsMaxFeed'),
    'unconfigured machine must emit chipLoadBoostNeedsMaxFeed',
  )
  for (const m of unlimitedEnv.result.moves) {
    assert.ok((m.feedScale ?? 1) <= 1.0, `unconfigured machine feedScale must be <= 1.0, got ${m.feedScale}`)
  }

  // 10c. Machine maxFeedRate = 3810 mm/min + 4x roughing-plug drop + moveChipLoadRatio post-optimizer sync + G-code/OpenSBP
  const limitedProject: Project = {
    ...unlimitedProject,
    meta: {
      ...unlimitedProject.meta,
      machineDefinitions: [grblLimited],
      selectedMachineId: grblLimited.id,
    },
  }
  const directUnopt = generateFinishSurfaceToolpath(limitedProject, chipLoadOpMm)
  const limitedEnv = computeOperationToolpath(limitedProject, chipLoadOpMm)!
  assert.notEqual(
    limitedEnv.result.moves.length,
    directUnopt.moves.length,
    'clamp/optimizer sync test requires move count to change after generateFinishSurfaceToolpath',
  )
  assert.ok(
    !limitedEnv.result.warnings.some((w) => w.code === 'chipLoadBoostNeedsMaxFeed'),
    'configured machine maxFeedRate must clear chipLoadBoostNeedsMaxFeed',
  )
  const telemetryLimited = (limitedEnv.result as PocketToolpathResult).ballContactTelemetry
  assert.ok(telemetryLimited?.moveChipLoadRatio instanceof Uint8Array)
  const moveChipLoadRatio = telemetryLimited.moveChipLoadRatio
  assert.equal(
    moveChipLoadRatio.length,
    limitedEnv.result.moves.length,
    'moveChipLoadRatio length must match post-optimizer moves length',
  )
  for (let i = 0; i < limitedEnv.result.moves.length; i += 1) {
    const m = limitedEnv.result.moves[i]
    const ratioByte: number = moveChipLoadRatio[i]
    if (m.kind === 'rapid' || m.kind === 'plunge') {
      assert.equal(ratioByte, RAPID_CONTACT_SENTINEL, `rapid/plunge move ${i} must stay 255 sentinel`)
    } else {
      assert.ok(ratioByte < RAPID_CONTACT_SENTINEL, `cut move ${i} must have valid chip-load ratio`)
    }
  }

  const boostedCuts = limitedEnv.result.moves.filter(
    (m) => m.kind === 'cut' && (m.feedScale ?? 1) > 1.0 + 1e-6,
  )
  assert.ok(boostedCuts.length > 0, 'light stepover on roughed plateau must produce boosted moves (> 1.0)')
  for (const m of limitedEnv.result.moves) {
    if (m.kind === 'cut' || m.kind === 'lead_in' || m.kind === 'lead_out') {
      const f = effectiveFeed(m.kind, m.feedScale, 2540, 400)
      assert.ok(f <= 3810 + 1e-6, `mm cut feed ${f} exceeded machine max 3810`)
    }
  }

  // 4x roughing plug inside x in [9, 15], y in [9, 15] where Ø12 rough couldn't enter (ap_local >= 2.5 mm vs 0.5 mm nominal)
  const plugCuts = limitedEnv.result.moves.filter((m) => {
    if (m.kind !== 'cut') return false
    const mx = 0.5 * (m.from.x + m.to.x)
    const my = 0.5 * (m.from.y + m.to.y)
    return mx >= 10 && mx <= 14 && my >= 10 && my <= 14
  })
  assert.ok(plugCuts.length > 0, 'expected cuts inside unroughed plug')
  assert.ok(
    plugCuts.some((m) => (m.feedScale ?? 1) <= 0.5 + 1e-6),
    `4x roughing plug must drop feedScale immediately to <= 0.5 (min=${Math.min(...plugCuts.map((m) => m.feedScale ?? 1))})`,
  )

  // Postprocessor G-code (GRBL) & OpenSBP (ShopBot) check: cutting F / MS never exceeds maxFeedRate, plunge invariant
  const mmGcode = runPostProcessor({
    project: limitedProject,
    definition: grblLimited,
    operations: [{
      operation: chipLoadOpMm,
      tool: normalizeToolForProject(finishBallTool, limitedProject),
      toolpath: limitedEnv.result,
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  }).gcode
  let sawBoostedF = false
  for (const line of mmGcode.split('\n')) {
    const fMatch = /\bF([0-9]+(?:\.[0-9]+)?)/.exec(line)
    if (!fMatch) continue
    const fVal = Number(fMatch[1])
    if (line.includes('Z') && !line.includes('X') && !line.includes('Y')) continue
    assert.ok(fVal <= 3810.001, `GRBL mm emitted F${fVal} exceeding maxFeedRate 3810: ${line}`)
    if (fVal > 2540.001) sawBoostedF = true
  }
  assert.ok(sawBoostedF, 'GRBL mm G-code must emit boosted F > 2540 clamped <= 3810')
  assert.ok(mmGcode.includes('F400.000'), 'GRBL mm plunge keeps F400.000')

  const mmSbp = runPostProcessor({
    project: limitedProject,
    definition: shopbotLimited,
    operations: [{
      operation: chipLoadOpMm,
      tool: normalizeToolForProject(finishBallTool, limitedProject),
      toolpath: limitedEnv.result,
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  }).gcode
  for (const line of mmSbp.split('\n')) {
    const msMatch = /^MS,([0-9.]+),([0-9.]+)/.exec(line)
    if (!msMatch) continue
    assert.ok(Number(msMatch[1]) <= 63.501, `ShopBot mm emitted XY speed ${msMatch[1]} > 63.500 mm/s: ${line}`)
  }

  // 10d. Imperial (inch) end-to-end: maxFeedRate = 3810 mm/min => 150 in/min (2.5 in/s)
  const inSize = 1.0
  const inStl = buildGridMeshStlDataUrl(16, 16, inSize / 16, (x, y) => {
    const r = Math.hypot(x - 0.5, y - 0.5)
    return Math.max(0.2, 0.38 - 0.15 * r)
  })
  const inModel = makeStlFeature('model-in', inSize, inSize, 0.4, inStl)
  const inProjectBase = newProject('E2E ChipLoad IN', 'inch')
  inProjectBase.meta = {
    ...inProjectBase.meta,
    maxTravelZ: 1.5,
    machineDefinitions: [grblLimited],
    selectedMachineId: grblLimited.id,
  }
  inProjectBase.stock = { ...inProjectBase.stock, profile: rectProfile(0, 0, inSize, inSize), thickness: 0.4 }
  const inBallTool: Tool = {
    ...defaultTool('inch', 1),
    id: 'ball-in-quarter',
    name: '1/4 Ball',
    type: 'ball_endmill',
    diameter: 0.25,
    flutes: 2,
    cuttingLength: 0.8,
    defaultStepdown: 0.04,
    defaultStepover: 0.05,
    maxCutDepth: 1.0,
  }
  inProjectBase.tools.push(inBallTool)
  const inFinishOp: Operation = {
    ...defaultOperationForTarget(inProjectBase, 'finish_surface', 'finish', { source: 'features', featureIds: [inModel.id] }, 0),
    id: 'op-finish-in',
    toolRef: inBallTool.id,
    pocketPattern: 'parallel',
    pocketAngle: 0,
    stepdown: 0.04,
    stepover: 0.04,
    feed: 100,
    plungeFeed: 20,
    rpm: 18000,
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
    finishFeedMode: 'chip_load',
    targetChipLoad: 100 / (2 * 18000), // F_base = 100 in/min
    chipLoadAllowBoost: true,
  }
  const inProject = projectWithFeatures({ ...inProjectBase, operations: [inFinishOp] }, [inModel])
  const inEnv = computeOperationToolpath(inProject, inFinishOp)!
  assert.ok(inEnv.result.moves.some((m) => m.kind === 'cut' && (m.feedScale ?? 1) > 1.0 + 1e-6))
  for (const m of inEnv.result.moves) {
    if (m.kind === 'cut' || m.kind === 'lead_in' || m.kind === 'lead_out') {
      assert.ok(effectiveFeed(m.kind, m.feedScale, 100, 20) <= 150 + 1e-6)
    }
  }
  const inGcode = runPostProcessor({
    project: inProject,
    definition: grblLimited,
    operations: [{
      operation: inFinishOp,
      tool: normalizeToolForProject(inBallTool, inProject),
      toolpath: inEnv.result,
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  }).gcode
  assert.ok(inGcode.includes('F150.0000'), 'inch GRBL clamps boosted cut to F150.0000')
  assert.ok(inGcode.includes('F20.0000'), 'inch GRBL plunge keeps F20.0000')
  const inSbp = runPostProcessor({
    project: inProject,
    definition: shopbotLimited,
    operations: [{
      operation: inFinishOp,
      tool: normalizeToolForProject(inBallTool, inProject),
      toolpath: inEnv.result,
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  }).gcode
  assert.ok(inSbp.includes('MS,2.5000,'), 'inch ShopBot clamps XY speed to 2.5000 in/s (150 in/min)')

  // 10e. Waterline G2/G3 arcFitting survival end-to-end through computeOperationToolpath + runPostProcessor
  const coneSize = 24
  const coneStl = buildGridMeshStlDataUrl(24, 24, 1.0, (x, y) => {
    const r = Math.hypot(x - 12, y - 12)
    return Math.max(2, 10 - 0.6 * r)
  })
  const coneModel = makeStlFeature('model-cone', coneSize, coneSize, 10, coneStl)
  const coneBase = newProject('E2E Waterline Arc', 'mm')
  coneBase.meta = {
    ...coneBase.meta,
    maxTravelZ: 30,
    machineDefinitions: [grblLimited],
    selectedMachineId: grblLimited.id,
  }
  coneBase.stock = { ...coneBase.stock, profile: rectProfile(0, 0, coneSize, coneSize), thickness: 10 }
  coneBase.tools.push(finishBallTool)
  const waterlineOp: Operation = {
    ...defaultOperationForTarget(coneBase, 'finish_surface', 'finish', { source: 'features', featureIds: [coneModel.id] }, 0),
    id: 'op-waterline-chipload',
    toolRef: finishBallTool.id,
    pocketPattern: 'waterline',
    stepdown: 1.5,
    stepover: 0.08,
    feed: 2540,
    plungeFeed: 400,
    rpm: 18000,
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
    finishFeedMode: 'chip_load',
    targetChipLoad: 2540 / (2 * 18000),
    chipLoadAllowBoost: true,
    arcFittingEnabled: true,
  }
  const coneProject = projectWithFeatures({ ...coneBase, operations: [waterlineOp] }, [coneModel])
  const wlEnv = computeOperationToolpath(coneProject, waterlineOp)!
  const wlGcode = runPostProcessor({
    project: coneProject,
    definition: grblLimited,
    operations: [{
      operation: waterlineOp,
      tool: normalizeToolForProject(finishBallTool, coneProject),
      toolpath: wlEnv.result,
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  }).gcode
  assert.ok(
    wlGcode.split('\n').some((l) => l.includes('G2') || l.includes('G3')),
    'Waterline chip_load with arcFittingEnabled must still emit G2/G3 arcs',
  )
  for (const line of wlGcode.split('\n')) {
    const fMatch = /\bF([0-9]+(?:\.[0-9]+)?)/.exec(line)
    if (!fMatch) continue
    assert.ok(Number(fMatch[1]) <= 3810.001, `Waterline arc/cut F${fMatch[1]} exceeded 3810: ${line}`)
  }

  // 10f. Unchained 'chip_load' with chipLoadAllowBoost: false (downward-only, <= 1.0, 4x roughing plug drop + moveChipLoadRatio)
  const noBoostOpMm: Operation = {
    ...baseFinishOp,
    id: 'op-finish-no-boost',
    finishFeedMode: 'chip_load',
    targetChipLoad: baseFinishOp.feed / (2 * baseFinishOp.rpm),
    chipLoadAllowBoost: false,
  }
  const noBoostProject: Project = {
    ...limitedProject,
    operations: [roughOp, noBoostOpMm],
  }
  const noBoostEnv = computeOperationToolpath(noBoostProject, noBoostOpMm)!
  for (const m of noBoostEnv.result.moves) {
    assert.ok((m.feedScale ?? 1) <= 1.0 + 1e-9, `chipLoadAllowBoost: false must never boost > 1.0, got ${m.feedScale}`)
  }
  const noBoostPlugCuts = noBoostEnv.result.moves.filter((m) => {
    if (m.kind !== 'cut') return false
    const mx = 0.5 * (m.from.x + m.to.x)
    const my = 0.5 * (m.from.y + m.to.y)
    return mx >= 10 && mx <= 14 && my >= 10 && my <= 14
  })
  assert.ok(
    noBoostPlugCuts.some((m) => (m.feedScale ?? 1) <= 0.5 + 1e-6),
    'chipLoadAllowBoost: false must drop feedScale on 4x roughing plug',
  )
  assert.equal(
    (noBoostEnv.result as PocketToolpathResult).ballContactTelemetry?.moveChipLoadRatio?.length,
    noBoostEnv.result.moves.length,
  )

  // 10g. Chained rest finish_surface with finishFeedMode: 'chip_load' reads S2 restStockMap
  const detailBallTool: Tool = {
    ...defaultTool('mm', 3),
    id: 'ball-rest-2',
    name: '2mm Rest Ball',
    type: 'ball_endmill',
    diameter: 2.0,
    flutes: 2,
    cuttingLength: 15,
    defaultStepdown: 0.4,
    defaultStepover: 0.25,
    maxCutDepth: 20,
  }
  const rootFinishForRest: Operation = {
    ...baseFinishOp,
    id: 'op-root-for-rest',
    toolRef: roughFlatTool.id, // large Ø12 flat root leaves corners for Ø2 rest ball
  }
  const restChipLoadOp: Operation = {
    ...baseFinishOp,
    id: 'op-rest-chipload',
    toolRef: detailBallTool.id,
    chainLink: { rootId: rootFinishForRest.id, role: 'rest' },
    finishFeedMode: 'chip_load',
    targetChipLoad: 2540 / (2 * 18000),
    chipLoadAllowBoost: true,
    stepdown: 0.4,
    stepover: 0.1,
  }
  const restProject: Project = {
    ...limitedProject,
    tools: [...limitedProject.tools, detailBallTool],
    operations: [rootFinishForRest, restChipLoadOp],
  }
  const restEnv = computeOperationToolpath(restProject, restChipLoadOp)!
  assert.ok(restEnv.result.moves.length > 0, 'rest chip_load finish must produce moves')
  const restTelemetry = (restEnv.result as PocketToolpathResult).ballContactTelemetry
  assert.equal(restTelemetry?.moveChipLoadRatio?.length, restEnv.result.moves.length)
  assert.equal(restTelemetry?.moveRemainingStockRatio?.length, restEnv.result.moves.length)
  for (const m of restEnv.result.moves) {
    if (m.kind === 'cut' || m.kind === 'lead_in' || m.kind === 'lead_out') {
      assert.ok(effectiveFeed(m.kind, m.feedScale, 2540, 400) <= 3810 + 1e-6)
    }
  }
  console.log('End-to-end computeOperationToolpath + postprocessor/OpenSBP integration: PASSED')
}

// ── 11. Roughing-Terrace Envelope vs Deep Unroughed Plug & Semi-Finish ──

{
  const tapered = makeTaperedBallTool() // r_tip = 0.79375 mm, 5 deg taper
  const machine = makeMachine(3810)
  const moves = [
    cutMove(0, 0, 5, 1, 0, 4.2),
    cutMove(1, 0, 4.2, 2, 0, 3.4),
  ]
  const baseOp = makeFinishOp({
    finishFeedMode: 'chip_load',
    targetChipLoad: 600 / (2 * 18000),
    rpm: 18000,
    stepover: 0.12,
    chipLoadAllowBoost: true,
  })
  const nominalSpacing = 0.12 * (2 * tapered.taperedBall!.tipRadius) // ~0.1905 mm

  // Sloped cut (45 deg -> cosTheta = 0.707) after planar Z-roughing (stepdown = 3.175 mm, leave = 0.508 mm)
  // Terrace riser apLocal = 3.5 mm (within leave + stepdown = 3.683 mm) with light stepover must NOT throttle
  const slopedTerraceRes = applyFinishSurfaceChipLoadFeed({
    moves,
    operation: baseOp,
    tool: tapered,
    units: 'mm',
    machine,
    precedingStockToLeaveAxial: 0.508,
    precedingRoughStepdown: 3.175,
    nominalStepover: nominalSpacing,
    sampleApLocal: () => 3.5,
    sampleCosTheta: () => Math.SQRT1_2,
  })
  for (const m of slopedTerraceRes.moves) {
    assert.ok((m.feedScale ?? 1) >= 1.0, `sloped roughing terrace must not over-throttle, got ${m.feedScale}`)
  }

  // Same sloped terrace with full-slot radial engagement (ae >= rEffChip) MUST still drop feed
  const slottedTerraceRes = applyFinishSurfaceChipLoadFeed({
    moves,
    operation: baseOp,
    tool: tapered,
    units: 'mm',
    machine,
    precedingStockToLeaveAxial: 0.508,
    precedingRoughStepdown: 3.175,
    nominalStepover: 2.0, // > rEffChip
    sampleApLocal: () => 2.5,
    sampleCosTheta: () => Math.SQRT1_2,
  })
  for (const m of slottedTerraceRes.moves) {
    assert.ok((m.feedScale ?? 1) < 1.0, `slotted terrace cut must still drop feed, got ${m.feedScale}`)
  }

  // Deep unroughed plug far exceeding terrace allowance (apLocal = 12.0 > 3.683) MUST still drop feed
  const deepPlugOnSlopeRes = applyFinishSurfaceChipLoadFeed({
    moves,
    operation: baseOp,
    tool: tapered,
    units: 'mm',
    machine,
    precedingStockToLeaveAxial: 0.508,
    precedingRoughStepdown: 3.175,
    nominalStepover: nominalSpacing,
    sampleApLocal: () => 12.0,
    sampleCosTheta: () => Math.SQRT1_2,
  })
  for (const m of deepPlugOnSlopeRes.moves) {
    assert.ok((m.feedScale ?? 1) < 1.0, `deep plug above terrace envelope must drop feed, got ${m.feedScale}`)
  }

  // Gate 2 Challenger: 1/16" TBN with apLocal = 4.5 mm (> 3.683 mm leave + stepdown) must throttle (< 1.0), never boost
  const tbnModeratePlugRes = applyFinishSurfaceChipLoadFeed({
    moves,
    operation: baseOp,
    tool: tapered,
    units: 'mm',
    machine,
    precedingStockToLeaveAxial: 0.508,
    precedingRoughStepdown: 3.175,
    nominalStepover: nominalSpacing,
    sampleApLocal: () => 4.5,
    sampleCosTheta: () => Math.SQRT1_2,
  })
  for (const m of tbnModeratePlugRes.moves) {
    assert.ok((m.feedScale ?? 1) < 1.0, `TBN apLocal=4.5 (>3.683) must throttle < 1.0, got ${m.feedScale}`)
  }

  // Gate 2 Challenger: r = 3.175 mm ball, leave = 0.5, stepdown = 2.0, cosTheta = 0.707, apLocal = 3.0 mm
  // at ae = 0.3 mm, 0.8 mm, 1.5 mm -> feedScale < 1.0 (never boosted!), while open-slope terrace (apLocal = 2.0 <= 2.5) boosts
  const ballQuarter = makeBallTool(6.35, 2)
  const ballBaseOp = makeFinishOp({
    finishFeedMode: 'chip_load',
    targetChipLoad: 1200 / (2 * 18000),
    rpm: 18000,
    chipLoadAllowBoost: true,
  })
  for (const ae of [0.3, 0.8, 1.5]) {
    const ballPlugRes = applyFinishSurfaceChipLoadFeed({
      moves,
      operation: ballBaseOp,
      tool: ballQuarter,
      units: 'mm',
      machine,
      precedingStockToLeaveAxial: 0.5,
      precedingRoughStepdown: 2.0,
      nominalStepover: ae,
      sampleApLocal: () => 3.0,
      sampleCosTheta: () => 0.707,
    })
    for (const m of ballPlugRes.moves) {
      assert.ok(
        (m.feedScale ?? 1) < 1.0,
        `r=3.175 ball apLocal=3.0 at ae=${ae} (>2.5 allowance) must throttle < 1.0, got ${m.feedScale}`,
      )
    }
  }
  const ballJustOverAllowanceRes = applyFinishSurfaceChipLoadFeed({
    moves,
    operation: ballBaseOp,
    tool: ballQuarter,
    units: 'mm',
    machine,
    precedingStockToLeaveAxial: 0.5,
    precedingRoughStepdown: 2.0,
    nominalStepover: 0.3,
    sampleApLocal: () => 2.52,
    sampleCosTheta: () => 0.707,
  })
  for (const m of ballJustOverAllowanceRes.moves) {
    assert.ok(
      (m.feedScale ?? 1) <= 1.0,
      `r=3.175 ball apLocal=2.52 (>2.5 allowance) must suppress boost <= 1.0, got ${m.feedScale}`,
    )
  }
  const ballOpenTerraceRes = applyFinishSurfaceChipLoadFeed({
    moves,
    operation: ballBaseOp,
    tool: ballQuarter,
    units: 'mm',
    machine,
    precedingStockToLeaveAxial: 0.5,
    precedingRoughStepdown: 2.0,
    nominalStepover: 0.3,
    sampleApLocal: () => 2.0,
    sampleCosTheta: () => 0.707,
  })
  for (const m of ballOpenTerraceRes.moves) {
    assert.ok(
      (m.feedScale ?? 1) > 1.0,
      `r=3.175 ball open-slope terrace apLocal=2.0 (<=2.5) at ae=0.3 must boost > 1.0, got ${m.feedScale}`,
    )
  }

  // Flat cut (cosTheta = 1.0 >= 0.996) with unroughed excess MUST still drop feed
  const flatOverloadRes = applyFinishSurfaceChipLoadFeed({
    moves,
    operation: baseOp,
    tool: tapered,
    units: 'mm',
    machine,
    precedingStockToLeaveAxial: 0.508,
    precedingRoughStepdown: 3.175,
    nominalStepover: nominalSpacing,
    sampleApLocal: () => 2.5,
    sampleCosTheta: () => 1.0,
  })
  for (const m of flatOverloadRes.moves) {
    assert.ok((m.feedScale ?? 1) <= 0.55 + 1e-6, `flat overload must drop feed, got ${m.feedScale}`)
  }

  // Semi-finished slope (precedingRoughStepdown = 0) with excess apLocal MUST still drop feed
  const semiSlopeOverloadRes = applyFinishSurfaceChipLoadFeed({
    moves,
    operation: baseOp,
    tool: tapered,
    units: 'mm',
    machine,
    precedingStockToLeaveAxial: 0.38,
    precedingRoughStepdown: 0,
    nominalStepover: nominalSpacing,
    sampleApLocal: () => 2.0,
    sampleCosTheta: () => Math.SQRT1_2,
  })
  for (const m of semiSlopeOverloadRes.moves) {
    assert.ok((m.feedScale ?? 1) <= 0.55 + 1e-6, `semi-finish corner overload must drop feed, got ${m.feedScale}`)
  }
  console.log('Roughing-terrace envelope vs plug/semi-finish tests: PASSED')
}

console.log('chipLoadFeed.test.ts: ALL PASSED')
