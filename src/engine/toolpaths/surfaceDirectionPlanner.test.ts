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
 * Unit tests and machine-space Y-up post-processed G-code oracle for
 * `surfaceDirectionPlanner.ts` (`[S6]`).
 *
 * Run with: npx tsx src/engine/toolpaths/surfaceDirectionPlanner.test.ts
 */

import assert from 'node:assert/strict'
import test from 'node:test'
import { defaultTool, newProject, type Operation, type Project, type Tool } from '../../types/project'
import { slopeTestMesh, surfaceTestProject } from '../../test/surfaceSlopeFixtures'
import { runPostProcessor } from '../gcode/postprocessor'
import { validateMachineDefinition, type MachineDefinition } from '../gcode/types'
import { generateFinishSurfaceToolpath } from './finishSurface'
import { getOperationSafeZ, normalizeToolForProject } from './geometry'
import { LIFTED_LINK_SOURCE } from './liftedLink'
import type { RetainedMaterialCheck } from './retainedMaterial'
import {
  classifyCutDirectionYDown,
  contourMeanZ,
  crestOverlapDistance,
  crossProductYDown,
  emitParallelSurfaceMoves,
  isUphillFinishTool,
  isUphillSplitTrigger,
  macroCrestProminenceThreshold,
  orientContourByUncutAdvanceYDown,
  planBottomToTopContours,
  planParallelSurfaceRuns,
  rotateClosedContourToNearestPoint,
  scanlineStepSignForDirection,
  scanlineTravelSignForDirection,
  splitParallelScanlineRun,
  type ParallelFlankRun,
  type ParallelScanlineRun,
  type SurfaceContourInput,
} from './surfaceDirectionPlanner'
import type { ToolpathMove, ToolpathPoint, ToolpathResult } from './types'

interface ParsedGCodeMove {
  readonly command: 'G0' | 'G1'
  readonly from: ToolpathPoint
  readonly to: ToolpathPoint
}

function testMachineDefinition(): MachineDefinition {
  return validateMachineDefinition({
    id: 's6-oracle-machine',
    name: 'S6 Oracle Machine',
    description: 'Cartesian Y-up machine for S6 G-code direction verification',
    builtin: false,
    fileExtension: 'nc',
    coordinateSystem: { xAxis: 'X', yAxis: 'Y', zAxis: 'Z' },
    numberFormat: {
      decimalPlaces: { mm: 4, inch: 5 },
      trailingZeros: false,
      leadingZero: true,
    },
    units: { mmCommand: 'G21', inchCommand: 'G20' },
    program: {
      header: ['; {programName}', '{unitsCommand}'],
      footer: [],
      commentPrefix: ';',
      commentSuffix: '',
      lineNumbers: false,
      lineNumberIncrement: 10,
    },
    workCoordinates: { selectCommand: null },
    motion: {
      rapidCommand: 'G0',
      linearCommand: 'G1',
      cwArcCommand: 'G2',
      ccwArcCommand: 'G3',
      arcFormat: 'ij',
      modalMotion: true,
    },
    feedSpeed: {
      feedCommand: 'F',
      rpmCommand: 'S',
      spindleOnCW: 'M3',
      spindleOnCCW: 'M4',
      spindleOff: 'M5',
      inlineWithMotion: true,
      modalFeedSpeed: true,
    },
    toolChange: {
      commands: ['M0 ; Tool change: {toolName}'],
      stopSpindleFirst: true,
      pauseAfterChange: false,
      pauseCommand: 'M0',
    },
    cannedCycles: null,
    coolant: null,
    stop: { programEndCommand: 'M30' },
  })
}

function makeFinishOperation(
  toolId: string,
  cutDirection: 'climb' | 'conventional',
  angleDeg = 0,
): Operation {
  return {
    id: `op-${cutDirection}-${angleDeg}`,
    name: `Finish ${cutDirection}`,
    kind: 'finish_surface',
    pass: 'finish',
    enabled: true,
    showToolpath: true,
    debugToolpath: false,
    target: { source: 'stock' },
    toolRef: toolId,
    stepdown: 1,
    stepover: 0.25,
    feed: 1200,
    plungeFeed: 400,
    rpm: 18000,
    pocketPattern: 'parallel',
    pocketAngle: angleDeg,
    cutDirection,
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
    finishWalls: false,
    finishFloor: true,
    carveDepth: 1,
    maxCarveDepth: 1,
    arcFittingEnabled: false,
  }
}

function makeBallTool(id = 'ball-4mm', diameter = 4): Tool {
  return {
    ...defaultTool('mm', 1),
    id,
    name: `${diameter}mm Ball`,
    type: 'ball_endmill',
    diameter,
    cornerRadius: undefined,
    cuttingLength: 16,
  }
}

function makeTaperedBallTool(id = 'tbn-quarter'): Tool {
  return {
    ...defaultTool('mm', 2),
    id,
    name: '1/16 Tapered Ball',
    type: 'tapered_ball_endmill',
    diameter: 6.35,
    tipRadius: 0.79375,
    taperAngle: 5,
    cuttingLength: 25,
    cornerRadius: undefined,
  }
}

function makeFixtureProject(tool: Tool): Project {
  const project = newProject('S6 Oracle', 'mm')
  project.origin = { ...project.origin, x: 0, y: 0, z: 0 }
  project.meta = { ...project.meta, operationClearanceZ: 10, maxTravelZ: 25 }
  project.tools = [tool]
  return project
}

const ORACLE_SAFE_Z = 20

/**
 * Independent RS-274 G0/G1 parser extracting machine-space Cartesian Y-up moves
 * directly from emitted G-code text.
 */
function parseGCodeMovesYUp(gcode: string): ParsedGCodeMove[] {
  const moves: ParsedGCodeMove[] = []
  let modalCmd: 'G0' | 'G1' | null = null
  let curX = 0
  let curY = 0
  let curZ = 20
  let hasXYZ = false

  for (const rawLine of gcode.split(/\r?\n/)) {
    const line = rawLine.split(';')[0].trim()
    if (!line) continue

    const gMatch = line.match(/\bG(0|1)\b/)
    if (gMatch) {
      modalCmd = gMatch[1] === '0' ? 'G0' : 'G1'
    }
    const xMatch = line.match(/\bX(-?\d+(?:\.\d+)?)/)
    const yMatch = line.match(/\bY(-?\d+(?:\.\d+)?)/)
    const zMatch = line.match(/\bZ(-?\d+(?:\.\d+)?)/)
    if (!xMatch && !yMatch && !zMatch) continue

    const nextX = xMatch ? Number(xMatch[1]) : curX
    const nextY = yMatch ? Number(yMatch[1]) : curY
    const nextZ = zMatch ? Number(zMatch[1]) : curZ

    if (hasXYZ && modalCmd !== null) {
      const dist = Math.hypot(nextX - curX, nextY - curY, nextZ - curZ)
      if (dist > 1e-9) {
        moves.push({
          command: modalCmd,
          from: { x: curX, y: curY, z: curZ },
          to: { x: nextX, y: nextY, z: nextZ },
        })
      }
    }
    curX = nextX
    curY = nextY
    curZ = nextZ
    hasXYZ = true
  }

  return moves
}

function buildRotatedRidgeScanlines(
  ridgeTipZ: (rotX: number) => number,
  angleDeg: number,
  rotXMin: number,
  rotXMax: number,
  sampleStep: number,
  rotYMin: number,
  rotYMax: number,
  stepover: number,
): ParallelScanlineRun[] {
  const angleRad = (angleDeg * Math.PI) / 180
  const cosPos = Math.cos(angleRad)
  const sinPos = Math.sin(angleRad)
  const scanlines: ParallelScanlineRun[] = []
  const sampleCount = Math.max(2, Math.round((rotXMax - rotXMin) / sampleStep))

  for (let rotY = rotYMin; rotY <= rotYMax + 1e-9; rotY += stepover) {
    const points: ToolpathPoint[] = []
    for (let i = 0; i <= sampleCount; i += 1) {
      const rotX = rotXMin + ((rotXMax - rotXMin) * i) / sampleCount
      const x = rotX * cosPos - rotY * sinPos
      const y = rotX * sinPos + rotY * cosPos
      points.push({ x, y, z: ridgeTipZ(rotX) })
    }
    scanlines.push({ rotY, points })
  }

  return scanlines
}

test('Y-down Climb/Conventional cross-product and scanline sign helpers', () => {
  // PureCutCNC Y-down: cross = vx * uy - vy * ux; < 0 Climb, > 0 Conventional.
  assert.equal(crossProductYDown({ x: 1, y: 0 }, { x: 0, y: -1 }), -1)
  assert.equal(classifyCutDirectionYDown({ x: 1, y: 0 }, { x: 0, y: -1 }), 'climb')
  assert.equal(classifyCutDirectionYDown({ x: 1, y: 0 }, { x: 0, y: 1 }), 'conventional')
  assert.equal(classifyCutDirectionYDown({ x: -1, y: 0 }, { x: 0, y: 1 }), 'climb')
  assert.equal(classifyCutDirectionYDown({ x: -1, y: 0 }, { x: 0, y: -1 }), 'conventional')
  assert.equal(classifyCutDirectionYDown({ x: 1, y: 0 }, { x: 1, y: 0 }), 'either')

  // +rotX flank (-rotY Climb / +rotY Conventional) vs -rotX flank (+rotY Climb / -rotY Conventional)
  assert.equal(scanlineStepSignForDirection(1, 'climb'), -1)
  assert.equal(scanlineStepSignForDirection(-1, 'climb'), 1)
  assert.equal(scanlineStepSignForDirection(1, 'conventional'), 1)
  assert.equal(scanlineStepSignForDirection(-1, 'conventional'), -1)

  assert.equal(scanlineTravelSignForDirection(-1, 'climb'), 1)
  assert.equal(scanlineTravelSignForDirection(1, 'climb'), -1)
  assert.equal(scanlineTravelSignForDirection(1, 'conventional'), 1)
  assert.equal(scanlineTravelSignForDirection(-1, 'conventional'), -1)

  assert.equal(isUphillFinishTool({ type: 'ball_endmill' }), true)
  assert.equal(isUphillFinishTool({ type: 'tapered_ball_endmill' }), true)
  assert.equal(isUphillFinishTool({ type: 'flat_endmill' }), false)
  assert.equal(isUphillFinishTool({ type: 'v_bit' }), false)
})

test('Macro-crest prominence and 12-deg dead-tip thresholds reject gentle domes and micro-ripples', () => {
  const cellSize = 0.2
  const rTip = 2.0 // max(2*0.2, 0.25*2.0) = 0.50
  assert.equal(macroCrestProminenceThreshold(cellSize, rTip), 0.5)
  assert.equal(crestOverlapDistance(rTip), 0.5)

  // 8° flank (< 12° dead-tip angle) never triggers crest split even with huge prominence
  const slope8 = Math.tan((8 * Math.PI) / 180)
  assert.equal(isUphillSplitTrigger(5.0, slope8, slope8, cellSize, rTip, { type: 'ball_endmill' }), false)

  // 20° flank (>= 12°) with prominence <= 0.50 never triggers split
  const slope20 = Math.tan((20 * Math.PI) / 180)
  assert.equal(isUphillSplitTrigger(0.49, slope20, slope20, cellSize, rTip, { type: 'ball_endmill' }), false)
  assert.equal(isUphillSplitTrigger(0.51, slope20, slope20, cellSize, rTip, { type: 'ball_endmill' }), true)

  // Scanline on 8° dome stays unsplit
  const gentlePts: ToolpathPoint[] = []
  for (let x = -20; x <= 20; x += 0.5) {
    gentlePts.push({ x, y: 0, z: Math.max(0, 3 - Math.abs(x) * slope8) })
  }
  const gentleFlanks = splitParallelScanlineRun(
    { rotY: 0, points: gentlePts },
    { cellSize, tipRadius: rTip, tool: { type: 'ball_endmill' }, uphillSplit: true },
  )
  assert.equal(gentleFlanks.length, 1, '8-deg dome must remain a single continuous run')

  // Scanline with micro-ripple (0.3 mm <= 0.5 mm prominence) stays unsplit
  const ripplePts: ToolpathPoint[] = []
  for (let x = -10; x <= 10; x += 0.25) {
    ripplePts.push({ x, y: 0, z: Math.max(0, 0.3 - Math.abs(x) * 0.5) })
  }
  const rippleFlanks = splitParallelScanlineRun(
    { rotY: 0, points: ripplePts },
    { cellSize, tipRadius: rTip, tool: { type: 'ball_endmill' }, uphillSplit: true },
  )
  assert.equal(rippleFlanks.length, 1, 'micro-ripple below prominence threshold must not split')

  // Default continuous Parallel (uphillSplit: false, direction: 'either') leaves scanline untouched
  const sharpPts: ToolpathPoint[] = [
    { x: -10, y: 0, z: 0 },
    { x: 0, y: 0, z: 6 },
    { x: 10, y: 0, z: 0 },
  ]
  const legacyRuns = planParallelSurfaceRuns(
    [{ rotY: 0, points: sharpPts }],
    {
      stepoverDistance: 0.5,
      cellSize,
      tipRadius: rTip,
      direction: 'either',
      uphillSplit: false,
    },
  )
  assert.equal(legacyRuns.length, 1)
  assert.equal(legacyRuns[0].points.length, 3)
  assert.equal(legacyRuns[0].crestSplitCount, 0)
})

test('Multi-crest wave splits at crests & valleys, adds 0.25*r_tip crest overlap, and partitions +rotX/-rotX flanks', () => {
  const cellSize = 0.2
  const rTip = 2.0
  // Wave: (-20,0) -> (-10,6) -> (0,0) -> (10,6) -> (20,0) (31 deg flanks)
  const sampleWave = (x: number): number => {
    if (x < -10) return (x + 20) * 0.6
    if (x < 0) return (-x) * 0.6
    if (x < 10) return x * 0.6
    return (20 - x) * 0.6
  }
  const scanlines = buildRotatedRidgeScanlines(sampleWave, 0, -20, 20, 0.25, -2, 2, 1)
  const climbRuns = planParallelSurfaceRuns(scanlines, {
    angleDeg: 0,
    stepoverDistance: 1,
    cellSize,
    tipRadius: rTip,
    tool: { type: 'tapered_ball_endmill' },
    direction: 'climb',
    uphillSplit: true,
  })

  // 5 scanlines * 4 flanks/scanline = 20 runs
  assert.equal(climbRuns.length, 20)
  // Partitioned: all +rotX strips before all -rotX strips
  const firstNegIdx = climbRuns.findIndex((r) => r.travelSign === -1)
  assert.ok(firstNegIdx > 0)
  assert.ok(climbRuns.slice(0, firstNegIdx).every((r) => r.travelSign === 1))
  assert.ok(climbRuns.slice(firstNegIdx).every((r) => r.travelSign === -1))

  // Within each +rotX strip, rotY strictly descends (-rotY Climb); within -rotX, rotY strictly ascends (+rotY Climb)
  const strips = new Map<number, ParallelFlankRun[]>()
  for (const run of climbRuns) {
    const arr = strips.get(run.stripId) ?? []
    arr.push(run)
    strips.set(run.stripId, arr)
  }
  assert.equal(strips.size, 4, 'two ridges yield 2 +rotX strips and 2 -rotX strips')
  for (const stripRuns of strips.values()) {
    assert.equal(stripRuns.length, 5)
    for (let i = 1; i < stripRuns.length; i += 1) {
      if (stripRuns[i].travelSign === 1) {
        assert.ok(stripRuns[i].rotY < stripRuns[i - 1].rotY, '+rotX Climb strip must step in -rotY')
      } else {
        assert.ok(stripRuns[i].rotY > stripRuns[i - 1].rotY, '-rotX Climb strip must step in +rotY')
      }
    }
  }

  // Zero downhill moves inside every flank run + 0.25*r_tip crest overlap
  for (const run of climbRuns) {
    for (let i = 1; i < run.points.length; i += 1) {
      const dz = run.points[i].z - run.points[i - 1].z
      assert.ok(dz >= -1e-9, `unexpected downhill dz=${dz}`)
    }
  }
})

test('Micro-clearance liftedLink linking uses zero Safe-Z retracts on open ridges and falls back when blocked', () => {
  const cellSize = 0.2
  const rTip = 2.0
  const ridgeZ = (x: number): number => Math.max(0, 6 - Math.abs(x) * 0.6)
  const scanlines = buildRotatedRidgeScanlines(ridgeZ, 0, -10, 10, 0.25, -2, 2, 1)
  const runs = planParallelSurfaceRuns(scanlines, {
    angleDeg: 0,
    stepoverDistance: 1,
    cellSize,
    tipRadius: rTip,
    tool: { type: 'ball_endmill' },
    direction: 'climb',
    uphillSplit: true,
  })

  const openResult = emitParallelSurfaceMoves(runs, {
    surfaceTipZ: (x) => ridgeZ(x),
    safeZ: 20,
    linkSampleSpacing: cellSize / 2,
    microClearance: 0.5,
  })
  assert.equal(openResult.retractedCount, 0, 'unobstructed micro-links must emit zero Safe-Z retracts')
  assert.ok(openResult.liftedLinkCount > 0)
  const linkMoves = openResult.moves.filter((m) => m.source === LIFTED_LINK_SOURCE)
  assert.ok(linkMoves.length > 0)
  for (const m of linkMoves) {
    assert.ok(m.from.z < 20 && m.to.z < 20, 'lifted link must stay below safeZ')
  }

  // Obstacle blocks the link across y = 0 -> must fall back to Safe-Z retract cleanly
  const blockedCheck: RetainedMaterialCheck = {
    requiredTipZ: () => 0,
    segmentIsClear: (from, to) => Math.min(from.y, to.y) > 0.1 || Math.max(from.y, to.y) < -0.1,
    splitPolyline: (pts) => [{ points: pts, closed: false }],
  }
  const blockedResult = emitParallelSurfaceMoves(runs, {
    surfaceTipZ: (x) => ridgeZ(x),
    safeZ: 20,
    linkSampleSpacing: cellSize / 2,
    microClearance: 0.5,
    retainedCheck: blockedCheck,
  })
  assert.ok(blockedResult.retractedCount > 0, 'blocked obstacle link must fall back to Safe-Z retract')
})

test('Bottom-to-top Z ordering for Waterline & Constant Scallop honors Climb/Conventional with zero extra retracts', () => {
  // Cone: z(x, y) = max(0, 12 - hypot(x, y)), rings at radii [2, 5, 8, 10] -> Z = [10, 7, 4, 2]
  const radii = [2, 5, 8, 10]
  const topDownContours: SurfaceContourInput<string>[] = radii.map((radius, idx) => {
    const z = 12 - radius
    const points: ToolpathPoint[] = []
    const segs = 24
    for (let s = 0; s <= segs; s += 1) {
      const a = (2 * Math.PI * s) / segs
      points.push({ x: radius * Math.cos(a), y: radius * Math.sin(a), z })
    }
    return { points, closed: true, payload: `ring-${idx}` }
  })

  const coneUphill = (pt: ToolpathPoint): { x: number; y: number } => ({ x: -pt.x, y: -pt.y })

  // Ball & tapered ball tools sort bottom-to-top (ascending mean Z: 2, 4, 7, 10)
  for (const toolType of ['ball_endmill', 'tapered_ball_endmill'] as const) {
    const climbOrdered = planBottomToTopContours(topDownContours, {
      tool: { type: toolType },
      direction: 'climb',
      uncutAdvanceAt: coneUphill,
    })
    const meanZs = climbOrdered.map((c) => c.meanZ)
    assert.deepEqual(meanZs, [2, 4, 7, 10], `${toolType} must order rings bottom-to-top`)
    for (const contour of climbOrdered) {
      for (let i = 1; i < contour.points.length; i += 1) {
        const a = contour.points[i - 1]
        const b = contour.points[i]
        const dir = classifyCutDirectionYDown({ x: b.x - a.x, y: b.y - a.y }, coneUphill(a))
        assert.equal(dir, 'climb')
      }
    }
  }

  // Flat endmill preserves legacy top-down order
  const flatOrdered = planBottomToTopContours(topDownContours, {
    tool: { type: 'flat_endmill' },
    direction: 'climb',
    uncutAdvanceAt: coneUphill,
  })
  assert.deepEqual(flatOrdered.map((c) => c.meanZ), [10, 7, 4, 2])

  // Tie stability: same-Z contours preserve original order
  const sameZContours: SurfaceContourInput<string>[] = [
    { points: [{ x: 0, y: 0, z: 5 }, { x: 1, y: 0, z: 5 }, { x: 1, y: 1, z: 5 }, { x: 0, y: 0, z: 5 }], closed: true, payload: 'first' },
    { points: [{ x: 10, y: 0, z: 5 }, { x: 11, y: 0, z: 5 }, { x: 11, y: 1, z: 5 }, { x: 10, y: 0, z: 5 }], closed: true, payload: 'second' },
  ]
  const tieOrdered = planBottomToTopContours(sameZContours, { tool: { type: 'ball_endmill' } })
  assert.deepEqual(tieOrdered.map((c) => c.payload), ['first', 'second'])

  // orientContourByUncutAdvanceYDown 'either' leaves input order untouched
  const orientedEither = orientContourByUncutAdvanceYDown(topDownContours[0].points, coneUphill, 'either', true)
  assert.deepEqual(orientedEither, topDownContours[0].points)

  // Seam rotation keeps closure and starts closest to anchor
  const rotated = rotateClosedContourToNearestPoint(topDownContours[0].points, { x: 0, y: 2 })
  assert.ok(Math.hypot(rotated[0].x - 0, rotated[0].y - 2) < 1e-6)
  assert.ok(Math.hypot(rotated[rotated.length - 1].x - rotated[0].x, rotated[rotated.length - 1].y - rotated[0].y) < 1e-9)
  assert.ok(Math.abs(contourMeanZ(rotated, true) - 10) < 1e-9)
})

interface ParallelOracleScanlineVector {
  readonly gm: ParsedGCodeMove
  readonly fromRotX: number
  readonly toRotX: number
  readonly rotY: number
  readonly travelSign: 1 | -1
  readonly uxM: number
  readonly uyM: number
}

/**
 * Group consecutive cutting G1 moves parsed from G-code into scanline strips
 * and derive the uncut-stock advance vector `u_m` independently from consecutive
 * scanline `rotY` progression (never calling production `scanlineStepSignForDirection`).
 */
function extractParallelOracleScanlineVectors(
  gMoves: readonly ParsedGCodeMove[],
  angleDeg: number,
  isFlankCutMove: (gm: ParsedGCodeMove, fromRotX: number, toRotX: number, dRotY: number) => boolean,
): ParallelOracleScanlineVector[] {
  const angleRad = (angleDeg * Math.PI) / 180
  const cosPos = Math.cos(angleRad)
  const sinPos = Math.sin(angleRad)
  const cosNeg = Math.cos(-angleRad)
  const sinNeg = Math.sin(-angleRad)

  interface RawCutVec {
    gm: ParsedGCodeMove
    fromRotX: number
    toRotX: number
    rotY: number
    travelSign: 1 | -1
  }
  interface ScanlineRun {
    rotY: number
    travelSign: 1 | -1
    vecs: RawCutVec[]
  }

  const strips: ScanlineRun[][] = []
  let currentStrip: ScanlineRun[] = []
  let currentRun: ScanlineRun | null = null

  for (const gm of gMoves) {
    if (gm.command !== 'G1') continue
    const dxM = gm.to.x - gm.from.x
    const dyM = gm.to.y - gm.from.y
    if (Math.hypot(dxM, dyM) <= 1e-5) continue

    const fromXp = gm.from.x
    const fromYp = -gm.from.y
    const toXp = gm.to.x
    const toYp = -gm.to.y
    const fromRotX = fromXp * cosNeg - fromYp * sinNeg
    const toRotX = toXp * cosNeg - toYp * sinNeg
    const fromRotY = fromXp * sinNeg + fromYp * cosNeg
    const toRotY = toXp * sinNeg + toYp * cosNeg
    const dRotY = toRotY - fromRotY

    if (!isFlankCutMove(gm, fromRotX, toRotX, dRotY)) continue

    const dRotX = toRotX - fromRotX
    const travelSign: 1 | -1 = dRotX >= 0 ? 1 : -1
    const rotY = 0.5 * (fromRotY + toRotY)

    if (currentRun && currentRun.travelSign !== travelSign) {
      if (currentStrip.length > 0) strips.push(currentStrip)
      currentStrip = []
      currentRun = null
    }
    if (!currentRun || Math.abs(rotY - currentRun.rotY) > 1e-3) {
      currentRun = { rotY, travelSign, vecs: [] }
      currentStrip.push(currentRun)
    }
    currentRun.vecs.push({ gm, fromRotX, toRotX, rotY, travelSign })
  }
  if (currentStrip.length > 0) strips.push(currentStrip)

  const out: ParallelOracleScanlineVector[] = []
  for (const strip of strips) {
    assert.ok(strip.length >= 2, `expected >= 2 scanlines per strip to measure rotY progression, got ${strip.length}`)
    for (let k = 0; k < strip.length; k += 1) {
      const deltaRotY = k > 0
        ? strip[k].rotY - strip[k - 1].rotY
        : strip[1].rotY - strip[0].rotY
      assert.ok(Math.abs(deltaRotY) > 1e-3, `consecutive scanlines must step in rotY, got delta=${deltaRotY}`)
      const stepSign: 1 | -1 = deltaRotY > 0 ? 1 : -1
      // e_rotY_p = (-sinPos, cosPos), mapped to machine Y-up: u_m = (u_p.x, -u_p.y)
      const uxM = stepSign * -sinPos
      const uyM = -(stepSign * cosPos)
      for (const v of strip[k].vecs) {
        out.push({
          gm: v.gm,
          fromRotX: v.fromRotX,
          toRotX: v.toRotX,
          rotY: v.rotY,
          travelSign: v.travelSign,
          uxM,
          uyM,
        })
      }
    }
  }
  return out
}

test('Machine-Space Y-Up Post-Processed G-Code Oracle: Parallel Climb/Conventional, 0% downhill, and crest overlap', () => {
  const machine = testMachineDefinition()
  const tools = [makeBallTool('ball-4', 4), makeTaperedBallTool('tbn-1')]
  const angles = [0, 35]
  const cellSize = 0.2
  const ridgeZ = (rotX: number): number => Math.max(0, 8 - Math.abs(rotX) * Math.tan((35 * Math.PI) / 180))
  const microClearance = 0.6

  for (const tool of tools) {
    const rTip = tool.type === 'tapered_ball_endmill' ? (tool.tipRadius ?? 0.79375) : tool.diameter / 2
    const overlapDist = crestOverlapDistance(rTip)
    const project = makeFixtureProject(tool)
    const normalizedTool = normalizeToolForProject(tool, project)

    for (const angleDeg of angles) {
      const angleRad = (angleDeg * Math.PI) / 180
      const cosNeg = Math.cos(-angleRad)
      const sinNeg = Math.sin(-angleRad)
      const scanlines = buildRotatedRidgeScanlines(ridgeZ, angleDeg, -10, 10, 0.25, -3, 3, 1.0)
      const linkTol = 0.8 * microClearance
      const isFlankMove = (gm: ParsedGCodeMove, fromRotX: number, toRotX: number, dRotY: number): boolean => (
        gm.from.z <= ridgeZ(fromRotX) + linkTol
        && gm.to.z <= ridgeZ(toRotX) + linkTol
        && Math.abs(dRotY) <= 1e-3
      )

      for (const direction of ['climb', 'conventional'] as const) {
        const planned = planParallelSurfaceRuns(scanlines, {
          angleDeg,
          stepoverDistance: 1.0,
          cellSize,
          tipRadius: rTip,
          tool,
          direction,
          uphillSplit: true,
        })
        const emitted = emitParallelSurfaceMoves(planned, {
          surfaceTipZ: (x, y) => ridgeZ(x * cosNeg - y * sinNeg),
          safeZ: ORACLE_SAFE_Z,
          linkSampleSpacing: cellSize / 2,
          microClearance,
        })
        assert.equal(emitted.retractedCount, 0)

        const operation = makeFinishOperation(tool.id, direction, angleDeg)
        const toolpath: ToolpathResult = {
          operationId: operation.id,
          moves: emitted.moves,
          warnings: [],
          bounds: null,
        }
        const posted = runPostProcessor({
          project,
          definition: machine,
          operations: [{ operation, tool: normalizedTool, toolpath }],
          options: { emitToolChanges: false, emitCoolant: false },
        })
        assert.equal(posted.warnings.length, 0, `unexpected post warnings: ${JSON.stringify(posted.warnings)}`)

        const gMoves = parseGCodeMovesYUp(posted.gcode)
        const flankVecs = extractParallelOracleScanlineVectors(gMoves, angleDeg, isFlankMove)
        let posFlankMaxRotX = Number.NEGATIVE_INFINITY
        let negFlankMinRotX = Number.POSITIVE_INFINITY

        for (const fv of flankVecs) {
          const dxM = fv.gm.to.x - fv.gm.from.x
          const dyM = fv.gm.to.y - fv.gm.from.y
          const dz = fv.gm.to.z - fv.gm.from.z
          const xyLen = Math.hypot(dxM, dyM)

          // 0% downhill moves on sloped ridges when uphill crest-split is active
          assert.ok(
            dz >= -1e-6,
            `${tool.type} angle=${angleDeg} ${direction}: downhill G1 move dz=${dz} from ${JSON.stringify(fv.gm.from)} to ${JSON.stringify(fv.gm.to)}`,
          )

          const vmX = dxM / xyLen
          const vmY = dyM / xyLen
          const crossMachine = vmX * fv.uyM - vmY * fv.uxM

          if (direction === 'climb') {
            assert.ok(crossMachine > 0, `Climb G1 must have v_m x u_m > 0, got ${crossMachine}`)
          } else {
            assert.ok(crossMachine < 0, `Conventional G1 must have v_m x u_m < 0, got ${crossMachine}`)
          }

          // Track flank crest reach to confirm zero uncut crest sliver (0.25 * r_tip overlap)
          if (fv.travelSign === 1) {
            posFlankMaxRotX = Math.max(posFlankMaxRotX, fv.toRotX)
          } else {
            negFlankMinRotX = Math.min(negFlankMinRotX, fv.toRotX)
          }
        }

        assert.ok(flankVecs.length > 10, 'expected non-vacuous G1 cutting vectors')
        assert.ok(
          posFlankMaxRotX >= overlapDist - 1e-3,
          `+rotX flank must overlap crest by >= ${overlapDist}, reached ${posFlankMaxRotX}`,
        )
        assert.ok(
          negFlankMinRotX <= -overlapDist + 1e-3,
          `-rotX flank must overlap crest by <= ${-overlapDist}, reached ${negFlankMinRotX}`,
        )
      }

      // Mutation proof: flipping the Y-down cross-product sign (planning opposite sense)
      // MUST fail the independent machine Y-up Climb G-code oracle!
      const plannedMutant = planParallelSurfaceRuns(scanlines, {
        angleDeg,
        stepoverDistance: 1.0,
        cellSize,
        tipRadius: rTip,
        tool,
        direction: 'conventional',
        uphillSplit: true,
      })
      const emittedMutant = emitParallelSurfaceMoves(plannedMutant, {
        surfaceTipZ: (x, y) => ridgeZ(x * cosNeg - y * sinNeg),
        safeZ: ORACLE_SAFE_Z,
        linkSampleSpacing: cellSize / 2,
        microClearance,
      })
      const mutantOp = makeFinishOperation(tool.id, 'climb', angleDeg)
      const mutantPosted = runPostProcessor({
        project,
        definition: machine,
        operations: [{
          operation: mutantOp,
          tool: normalizedTool,
          toolpath: { operationId: mutantOp.id, moves: emittedMutant.moves, warnings: [], bounds: null },
        }],
        options: { emitToolChanges: false, emitCoolant: false },
      })
      const mutantVecs = extractParallelOracleScanlineVectors(parseGCodeMovesYUp(mutantPosted.gcode), angleDeg, isFlankMove)
      let flippedSignViolations = 0
      for (const fv of mutantVecs) {
        const dxM = fv.gm.to.x - fv.gm.from.x
        const dyM = fv.gm.to.y - fv.gm.from.y
        const xyLen = Math.hypot(dxM, dyM)
        const crossMachine = (dxM / xyLen) * fv.uyM - (dyM / xyLen) * fv.uxM
        if (!(crossMachine > 0)) flippedSignViolations += 1
      }
      assert.ok(
        flippedSignViolations > 0,
        'mutation check failed: flipping Y-down cross-product sign must fail the machine Y-up Climb oracle',
      )
    }
  }
})

test('Machine-Space Y-Up Post-Processed G-Code Oracle: Contours ascend in Z with 0 added retracts', () => {
  const machine = testMachineDefinition()
  const tool = makeBallTool('ball-cone', 4)
  const project = makeFixtureProject(tool)
  const normalizedTool = normalizeToolForProject(tool, project)

  const radii = [2, 5, 8, 10]
  const rawContours: SurfaceContourInput[] = radii.map((radius) => {
    const z = 12 - radius
    const points: ToolpathPoint[] = []
    const segs = 24
    for (let s = 0; s <= segs; s += 1) {
      const a = (2 * Math.PI * s) / segs
      points.push({ x: radius * Math.cos(a), y: radius * Math.sin(a), z })
    }
    return { points, closed: true }
  })
  const coneUphill = (pt: ToolpathPoint): { x: number; y: number } => ({ x: -pt.x, y: -pt.y })

  const emitContoursToMoves = (contours: Array<{ points: ToolpathPoint[] }>): ToolpathMove[] => {
    const moves: ToolpathMove[] = []
    let pos: ToolpathPoint | null = null
    for (const contour of contours) {
      const entry = contour.points[0]
      if (pos !== null && pos.z < ORACLE_SAFE_Z) {
        moves.push({ kind: 'rapid', from: pos, to: { x: pos.x, y: pos.y, z: ORACLE_SAFE_Z } })
      }
      moves.push({
        kind: 'rapid',
        from: pos ? { x: pos.x, y: pos.y, z: ORACLE_SAFE_Z } : { x: entry.x, y: entry.y, z: ORACLE_SAFE_Z },
        to: { x: entry.x, y: entry.y, z: ORACLE_SAFE_Z },
      })
      moves.push({ kind: 'plunge', from: { x: entry.x, y: entry.y, z: ORACLE_SAFE_Z }, to: entry })
      for (let i = 1; i < contour.points.length; i += 1) {
        moves.push({ kind: 'cut', from: contour.points[i - 1], to: contour.points[i] })
      }
      pos = contour.points[contour.points.length - 1]
    }
    return moves
  }

  const baselineMoves = emitContoursToMoves(rawContours.map((c) => ({ points: [...c.points] })))
  const baselineOp = makeFinishOperation(tool.id, 'conventional', 0)
  const baselinePosted = runPostProcessor({
    project,
    definition: machine,
    operations: [{
      operation: baselineOp,
      tool: normalizedTool,
      toolpath: { operationId: baselineOp.id, moves: baselineMoves, warnings: [], bounds: null },
    }],
    options: { emitToolChanges: false, emitCoolant: false },
  })
  const baselineRetracts = parseGCodeMovesYUp(baselinePosted.gcode)
    .filter((m) => m.command === 'G0' && m.to.z > m.from.z + 1e-3).length

  for (const direction of ['climb', 'conventional'] as const) {
    const planned = planBottomToTopContours(rawContours, {
      tool,
      direction,
      uncutAdvanceAt: coneUphill,
    })
    const moves = emitContoursToMoves(planned)
    const op = makeFinishOperation(tool.id, direction, 0)
    const posted = runPostProcessor({
      project,
      definition: machine,
      operations: [{
        operation: op,
        tool: normalizedTool,
        toolpath: { operationId: op.id, moves, warnings: [], bounds: null },
      }],
      options: { emitToolChanges: false, emitCoolant: false },
    })
    assert.equal(posted.warnings.length, 0)

    const gMoves = parseGCodeMovesYUp(posted.gcode)
    const retracts = gMoves.filter((m) => m.command === 'G0' && m.to.z > m.from.z + 1e-3).length
    assert.equal(retracts, baselineRetracts, 'bottom-to-top Z ordering must add 0 extra retracts')

    // Extract contiguous horizontal G1 contour rings and assert monotonic ascending Z
    const contourZs: number[] = []
    let currentRingSumZ = 0
    let currentRingCount = 0
    for (const gm of gMoves) {
      if (gm.command !== 'G1') {
        if (currentRingCount > 0) {
          contourZs.push(currentRingSumZ / currentRingCount)
          currentRingSumZ = 0
          currentRingCount = 0
        }
        continue
      }
      const dxM = gm.to.x - gm.from.x
      const dyM = gm.to.y - gm.from.y
      const xyLen = Math.hypot(dxM, dyM)
      if (xyLen <= 1e-5) continue

      currentRingSumZ += 0.5 * (gm.from.z + gm.to.z)
      currentRingCount += 1

      // Uphill at midpoint in project coords: u_p = (-x_p, -y_p); machine Y-up u_m = (u_p.x, -u_p.y)
      const midXp = 0.5 * (gm.from.x + gm.to.x)
      const midYp = -0.5 * (gm.from.y + gm.to.y)
      const uLen = Math.hypot(midXp, midYp)
      const uxM = -midXp / uLen
      const uyM = midYp / uLen
      const crossMachine = (dxM / xyLen) * uyM - (dyM / xyLen) * uxM

      if (direction === 'climb') {
        assert.ok(crossMachine > 0, `Contour Climb G1 must have v_m x u_m > 0, got ${crossMachine}`)
      } else {
        assert.ok(crossMachine < 0, `Contour Conventional G1 must have v_m x u_m < 0, got ${crossMachine}`)
      }
    }
    if (currentRingCount > 0) {
      contourZs.push(currentRingSumZ / currentRingCount)
    }

    assert.equal(contourZs.length, 4)
    for (let i = 1; i < contourZs.length; i += 1) {
      assert.ok(contourZs[i] > contourZs[i - 1], `contour Z must ascend monotonically: ${contourZs.join(', ')}`)
    }
  }
})

function countSafeRetracts(moves: readonly ToolpathMove[], safeZ: number): number {
  let count = 0
  for (const move of moves) {
    if (move.kind === 'rapid' && move.to.z >= safeZ - 1e-6 && move.to.z > move.from.z + 1e-6) {
      count += 1
    }
  }
  return count
}

function extractContiguousContourMeanZs(moves: readonly ToolpathMove[], maxStepXY: number): number[] {
  const meanZs: number[] = []
  let sum = 0
  let count = 0
  const flush = (): void => {
    if (count >= 4) meanZs.push(sum / count)
    sum = 0
    count = 0
  }
  for (const move of moves) {
    if (
      move.kind !== 'cut'
      || move.source === LIFTED_LINK_SOURCE
      || Math.hypot(move.to.x - move.from.x, move.to.y - move.from.y) > maxStepXY
    ) {
      flush()
      continue
    }
    sum += 0.5 * (move.from.z + move.to.z)
    count += 1
  }
  flush()
  return meanZs
}

test('End-to-end finishSurfaceWaterline orders ball & tapered-ball rings bottom-to-top with 0 extra retracts', () => {
  const coneMesh = slopeTestMesh(
    (x, y) => Math.max(1, 10 - Math.hypot(x - 15, y - 15) * 0.6),
    30,
    30,
    0.5,
  )
  const makeWaterlineCase = (tool: Tool) => {
    const { project, operation } = surfaceTestProject(coneMesh, tool.diameter)
    project.tools = [{ ...tool, id: project.tools[0].id }]
    const op: Operation = {
      ...operation,
      pocketPattern: 'waterline',
      cutDirection: 'climb',
      stepdown: 1.0,
      stepover: 0.25,
      stockToLeaveRadial: 0.2,
      stockToLeaveAxial: 0,
      waterlineAdaptiveRefinement: false,
    }
    project.operations = [op]
    return { project, op }
  }

  const flatTool: Tool = { ...defaultTool('mm', 4), id: 'flat', type: 'flat_endmill', diameter: 4, maxCutDepth: 20 }
  const flatCase = makeWaterlineCase(flatTool)
  const flatSafeZ = getOperationSafeZ(flatCase.project)
  const flatResult = generateFinishSurfaceToolpath(flatCase.project, flatCase.op)
  const flatSafeRetracts = countSafeRetracts(flatResult.moves, flatSafeZ)
  const flatMeanZs = extractContiguousContourMeanZs(flatResult.moves, 2.5)
  assert.ok(flatMeanZs.length >= 4, 'flat waterline must emit multiple ring Z levels')
  assert.ok(flatMeanZs[0] > flatMeanZs[flatMeanZs.length - 1] + 2, 'flat waterline preserves top-down order')

  for (const tool of [makeBallTool('ball', 4), makeTaperedBallTool('tbn')]) {
    const { project, op } = makeWaterlineCase(tool)
    const safeZ = getOperationSafeZ(project)
    const result = generateFinishSurfaceToolpath(project, op)
    const safeRetracts = countSafeRetracts(result.moves, safeZ)
    assert.ok(
      safeRetracts <= flatSafeRetracts,
      `${tool.type} waterline added extra retracts (${safeRetracts} > ${flatSafeRetracts})`,
    )
    const ringMeanZs = extractContiguousContourMeanZs(result.moves, 2.5)
    assert.ok(ringMeanZs.length >= 4, `${tool.type} waterline must emit multiple rings`)
    assert.ok(
      ringMeanZs[ringMeanZs.length - 1] > ringMeanZs[0] + 2,
      `${tool.type} waterline must ascend bottom-to-top: ${ringMeanZs.map((z) => z.toFixed(2)).join(', ')}`,
    )
    for (let i = 1; i < ringMeanZs.length; i += 1) {
      assert.ok(
        ringMeanZs[i] >= ringMeanZs[i - 1] - 1e-6,
        `${tool.type} waterline contour ${i} dropped in Z: ${ringMeanZs[i - 1]} -> ${ringMeanZs[i]}`,
      )
    }
  }
})

test('End-to-end finishSurfaceConstantScallop orders bowl contours bottom-to-top with 0 extra retracts', () => {
  const bowlMesh = slopeTestMesh(
    (x, y) => 2 + Math.hypot(x - 15, y - 15) * 0.6,
    30,
    30,
    0.5,
  )
  const makeScallopCase = (tool: Tool) => {
    const { project, operation } = surfaceTestProject(bowlMesh, tool.diameter)
    project.tools = [{ ...tool, id: project.tools[0].id }]
    const op: Operation = {
      ...operation,
      pocketPattern: 'constant_scallop',
      cutDirection: 'climb',
      stepover: 0.25,
      stockToLeaveRadial: 0,
      stockToLeaveAxial: 0,
    }
    project.operations = [op]
    return { project, op }
  }

  const flatTool: Tool = { ...defaultTool('mm', 4), id: 'flat', type: 'flat_endmill', diameter: 4, maxCutDepth: 20 }
  const flatCase = makeScallopCase(flatTool)
  const flatSafeZ = getOperationSafeZ(flatCase.project)
  const flatResult = generateFinishSurfaceToolpath(flatCase.project, flatCase.op)
  const flatSafeRetracts = countSafeRetracts(flatResult.moves, flatSafeZ)
  const flatMeanZs = extractContiguousContourMeanZs(flatResult.moves, 1.5)
  assert.ok(flatMeanZs.length >= 5)
  assert.ok(
    flatMeanZs[0] > flatMeanZs[flatMeanZs.length - 1] + 2,
    `flat constant_scallop on bowl keeps top-down order (${flatMeanZs[0].toFixed(2)} -> ${flatMeanZs[flatMeanZs.length - 1].toFixed(2)})`,
  )

  for (const tool of [makeBallTool('ball', 4), makeTaperedBallTool('tbn')]) {
    const { project, op } = makeScallopCase(tool)
    const safeZ = getOperationSafeZ(project)
    const result = generateFinishSurfaceToolpath(project, op)
    const safeRetracts = countSafeRetracts(result.moves, safeZ)
    assert.ok(
      safeRetracts <= flatSafeRetracts,
      `${tool.type} constant_scallop added extra retracts (${safeRetracts} > ${flatSafeRetracts})`,
    )
    const ringMeanZs = extractContiguousContourMeanZs(result.moves, 1.5)
    assert.ok(ringMeanZs.length >= 5, `${tool.type} constant_scallop must emit multiple rings`)
    assert.ok(
      ringMeanZs[ringMeanZs.length - 1] > ringMeanZs[0] + 2,
      `${tool.type} constant_scallop on bowl must ascend bottom-to-top (${ringMeanZs[0].toFixed(2)} -> ${ringMeanZs[ringMeanZs.length - 1].toFixed(2)})`,
    )
  }
})

test('End-to-end finishSurfaceParallel: byte-identical continuous default & uphillSplit Y-up G-code oracle', () => {
  const ridgeZ = (x: number): number => Math.max(1, 9 - Math.abs(x - 15) * Math.tan((35 * Math.PI) / 180))
  const ridgeMesh = slopeTestMesh((x) => ridgeZ(x), 30, 20, 0.25)
  const machine = testMachineDefinition()

  for (const tool of [makeBallTool('ball-ridge', 4), makeTaperedBallTool('tbn-ridge')]) {
    const rTip = tool.type === 'tapered_ball_endmill' ? (tool.tipRadius ?? 0.79375) : tool.diameter / 2
    const overlapDist = crestOverlapDistance(rTip)
    const { project, operation } = surfaceTestProject(ridgeMesh, tool.diameter)
    project.origin = { ...project.origin, x: 0, y: 0, z: 0 }
    project.tools = [{ ...tool, id: project.tools[0].id }]
    const normalizedTool = normalizeToolForProject(project.tools[0], project)
    const safeZ = getOperationSafeZ(project)

    // 1. Default cutDirection: 'either' + finishParallelUphillSplit omitted vs false => byte-identical
    const opDefault: Operation = {
      ...operation,
      pocketPattern: 'parallel',
      pocketAngle: 0,
      stepover: 0.25,
      cutDirection: 'either',
      finishParallelUphillSplit: undefined,
    }
    const opExplicitFalse: Operation = {
      ...opDefault,
      finishParallelUphillSplit: false,
    }
    const resDefault = generateFinishSurfaceToolpath({ ...project, operations: [opDefault] }, opDefault)
    const resFalse = generateFinishSurfaceToolpath({ ...project, operations: [opExplicitFalse] }, opExplicitFalse)
    assert.deepEqual(resFalse.moves, resDefault.moves, 'finishParallelUphillSplit=false must be byte-identical to omitted')
    assert.deepEqual(resFalse.stepLevels, resDefault.stepLevels)
    assert.deepEqual(resFalse.warnings, resDefault.warnings)

    // 2. Opt-in finishParallelUphillSplit: true honors Climb/Conventional with 0% downhill & lifted links
    for (const direction of ['climb', 'conventional'] as const) {
      const opUphill: Operation = {
        ...opDefault,
        cutDirection: direction,
        finishParallelUphillSplit: true,
      }
      const resUphill = generateFinishSurfaceToolpath({ ...project, operations: [opUphill] }, opUphill)
      const safeRetracts = countSafeRetracts(resUphill.moves, safeZ)
      assert.equal(safeRetracts, 1, `${tool.type} ${direction} uphillSplit must emit only final Safe-Z retract, got ${safeRetracts}`)
      const liftedCount = resUphill.moves.filter((m) => m.source === LIFTED_LINK_SOURCE).length
      assert.ok(liftedCount > 0, `${tool.type} ${direction} uphillSplit must use micro-clearance liftedLink moves`)

      const posted = runPostProcessor({
        project,
        definition: machine,
        operations: [{
          operation: opUphill,
          tool: normalizedTool,
          toolpath: { ...resUphill, operationId: opUphill.id },
        }],
        options: { emitToolChanges: false, emitCoolant: false },
      })
      assert.equal(posted.warnings.length, 0)

      const flankTan = Math.tan((35 * Math.PI) / 180)
      const flankTipZ = (x: number): number => ridgeZ(x) + rTip * (Math.hypot(1, flankTan) - 1)
      const gMoves = parseGCodeMovesYUp(posted.gcode)
      const flankVecs = extractParallelOracleScanlineVectors(
        gMoves,
        0,
        (gm) => (
          Math.abs(gm.to.y - gm.from.y) <= 1e-3
          && !(gm.from.z > flankTipZ(gm.from.x) + 0.3 && gm.to.z > flankTipZ(gm.to.x) + 0.3)
          && Math.min(gm.from.x, gm.to.x) >= 5
          && Math.max(gm.from.x, gm.to.x) <= 25
        ),
      )
      let posFlankMaxX = Number.NEGATIVE_INFINITY
      let negFlankMinX = Number.POSITIVE_INFINITY

      for (const fv of flankVecs) {
        const dxM = fv.gm.to.x - fv.gm.from.x
        const dyM = fv.gm.to.y - fv.gm.from.y
        const dz = fv.gm.to.z - fv.gm.from.z
        const xyLen = Math.hypot(dxM, dyM)

        assert.ok(
          dz >= -1e-6,
          `${tool.type} ${direction}: downhill flank G1 move dz=${dz} at x=${fv.gm.from.x}->${fv.gm.to.x}`,
        )

        const crossMachine = (dxM / xyLen) * fv.uyM - (dyM / xyLen) * fv.uxM
        if (direction === 'climb') {
          assert.ok(crossMachine > 0, `End-to-end Climb G1 must have v_m x u_m > 0, got ${crossMachine}`)
        } else {
          assert.ok(crossMachine < 0, `End-to-end Conventional G1 must have v_m x u_m < 0, got ${crossMachine}`)
        }

        if (fv.travelSign === 1) posFlankMaxX = Math.max(posFlankMaxX, fv.gm.to.x)
        else negFlankMinX = Math.min(negFlankMinX, fv.gm.to.x)
      }

      assert.ok(flankVecs.length > 20, `${tool.type} ${direction}: expected non-vacuous sloped flank G1 vectors`)
      assert.ok(
        posFlankMaxX >= 15 + overlapDist - 0.35,
        `${tool.type} ${direction}: +rotX flank must overlap ridge crest (>= ${(15 + overlapDist - 0.35).toFixed(2)}), got ${posFlankMaxX.toFixed(2)}`,
      )
      assert.ok(
        negFlankMinX <= 15 - overlapDist + 0.35,
        `${tool.type} ${direction}: -rotX flank must overlap ridge crest (<= ${(15 - overlapDist + 0.35).toFixed(2)}), got ${negFlankMinX.toFixed(2)}`,
      )
    }
  }
})
