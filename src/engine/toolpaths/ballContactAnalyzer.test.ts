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
import { resetI18nStoreForTests, setActiveLocale } from '../../i18n/store'
import { toolpathWarningText } from '../../i18n/warningText'
import { useProjectStore } from '../../store/projectStore'
import { taperedBallGeometry, toolDeadTipAngleDeg } from '../../taperedBallGeometry'
import { projectWithFeatures } from '../../test/projectFixtures'
import { defaultTool, newProject, rectProfile, type Operation, type SketchFeature, type Tool } from '../../types/project'
import { createComputePool } from '../computePool/pool'
import { createNodeComputeWorkerSource, registerNodeKernelModule } from '../computePool/nodeTransport'
import { getRegisteredComputeKernel, type ComputeJob, type ComputeJobResult, type ComputeKernel } from '../computePool/protocol'
import {
  analyzeBallContact,
  analyzeBallContactAsync,
  ballContactAdvisoriesToWarnings,
  BIT_FIT_WARNING_CODES,
  RAPID_CONTACT_SENTINEL,
  type BallContactToolInput,
} from './ballContactAnalyzer'
import type { SurfaceComputePoolProvider } from './surfaceParallelKernels'
import { generateFinishSurfaceToolpath } from './finishSurface'
import { computeOperationToolpath } from './generateOperation'
import { normalizeToolForProject } from './geometry'
import type { HeightMap } from './finishSurfaceParallel'
import type { PocketToolpathResult, ToolpathMove } from './types'

function test(name: string, fn: () => void): void {
  fn()
  console.log(`  PASS: ${name}`)
}

function makeBallTool(diameterMm: number, cuttingLengthMm = 12): BallContactToolInput {
  return {
    type: 'ball_endmill',
    diameter: diameterMm,
    radius: diameterMm / 2,
    cuttingLength: cuttingLengthMm,
    taperedBall: null,
  }
}

function makeTaperedBallTool(
  shankDiameterMm: number,
  tipRadiusMm: number,
  taperAngleDeg: number,
  cuttingLengthMm: number,
): BallContactToolInput {
  const profile = taperedBallGeometry({
    type: 'tapered_ball_endmill',
    diameter: shankDiameterMm,
    tipRadius: tipRadiusMm,
    taperAngle: taperAngleDeg,
    cuttingLength: cuttingLengthMm,
  })
  assert.ok(profile, 'tapered ball profile must be valid')
  return {
    type: 'tapered_ball_endmill',
    diameter: shankDiameterMm,
    radius: shankDiameterMm / 2,
    cuttingLength: cuttingLengthMm,
    taperedBall: profile,
  }
}

function makeGridHeightMap(
  width: number,
  height: number,
  cellSize: number,
  originX: number,
  originY: number,
  zAt: (x: number, y: number) => number,
): HeightMap {
  const data = new Float32Array(width * height)
  for (let iy = 0; iy < height; iy += 1) {
    const y = originY + (iy + 0.5) * cellSize
    for (let ix = 0; ix < width; ix += 1) {
      const x = originX + (ix + 0.5) * cellSize
      data[iy * width + ix] = zAt(x, y)
    }
  }
  return { data, width, height, originX, originY, cellSize }
}

function buildGridMesh(
  width: number,
  height: number,
  cellSize: number,
  originX: number,
  originY: number,
  zAt: (x: number, y: number) => number,
): { positions: Float32Array; index: Uint32Array } {
  const cols = width + 1
  const rows = height + 1
  const positions = new Float32Array(cols * rows * 3)
  for (let iy = 0; iy < rows; iy += 1) {
    const y = originY + iy * cellSize
    for (let ix = 0; ix < cols; ix += 1) {
      const x = originX + ix * cellSize
      const v = (iy * cols + ix) * 3
      positions[v] = x
      positions[v + 1] = y
      positions[v + 2] = zAt(x, y)
    }
  }
  const index = new Uint32Array(width * height * 6)
  let ptr = 0
  for (let iy = 0; iy < height; iy += 1) {
    for (let ix = 0; ix < width; ix += 1) {
      const a = iy * cols + ix
      const b = a + 1
      const c = (iy + 1) * cols + ix
      const d = c + 1
      index[ptr++] = a
      index[ptr++] = b
      index[ptr++] = d
      index[ptr++] = a
      index[ptr++] = d
      index[ptr++] = c
    }
  }
  return { positions, index }
}

console.log('ballContactAnalyzer tests:')

test('Dead-tip threshold constant matches 12 deg contract', () => {
  assert.equal(toolDeadTipAngleDeg({ type: 'ball_endmill' }), 12)
  assert.equal(toolDeadTipAngleDeg({ type: 'tapered_ball_endmill' }), 12)
})

test('Flat plane puts 100% in 0-10 deg bin, deadTipDistanceRatio === 1.0, and fires dead_tip_rubbing', () => {
  const tool = makeBallTool(6.35, 16)
  const heightMap = makeGridHeightMap(120, 120, 0.25, -15, -15, () => 2.0)
  const moves: ToolpathMove[] = [
    { kind: 'rapid', from: { x: -10, y: 0, z: 15 }, to: { x: -10, y: 0, z: 5 } },
    { kind: 'plunge', from: { x: -10, y: 0, z: 5 }, to: { x: -10, y: 0, z: 2 } },
    { kind: 'cut', from: { x: -10, y: 0, z: 2 }, to: { x: 10, y: 0, z: 2 } },
    { kind: 'cut', from: { x: 10, y: 0, z: 2 }, to: { x: 10, y: 2, z: 2 } },
    { kind: 'cut', from: { x: 10, y: 2, z: 2 }, to: { x: -10, y: 2, z: 2 } },
    { kind: 'rapid', from: { x: -10, y: 2, z: 2 }, to: { x: -10, y: 2, z: 15 } },
  ]

  const telemetry = analyzeBallContact({
    moves,
    tool,
    heightMap,
    units: 'mm',
    modelTopZ: 2.0,
  })

  assert.ok(Math.abs(telemetry.totalCutDistance - 42) < 1e-6)
  assert.equal(telemetry.taperFlankDistance, 0)
  assert.ok(Math.abs(telemetry.latitudeBins[0] - telemetry.totalCutDistance) < 1e-6)
  for (let b = 1; b < 9; b += 1) {
    assert.equal(telemetry.latitudeBins[b], 0)
  }
  assert.equal(telemetry.deadTipDistanceRatio, 1.0)
  assert.equal(telemetry.downhillDistanceRatio, 0)
  assert.equal(telemetry.climbDistanceRatio, 0)
  assert.equal(telemetry.conventionalDistanceRatio, 0)
  assert.equal(telemetry.wearUniformityIndex, 0)

  assert.equal(telemetry.moveContactAngles[0], RAPID_CONTACT_SENTINEL)
  assert.equal(telemetry.moveContactAngles[1], RAPID_CONTACT_SENTINEL)
  assert.equal(telemetry.moveContactAngles[2], 0)
  assert.equal(telemetry.moveContactAngles[3], 0)
  assert.equal(telemetry.moveContactAngles[4], 0)
  assert.equal(telemetry.moveContactAngles[5], RAPID_CONTACT_SENTINEL)

  const deadTip = telemetry.advisories.find((a) => a.kind === 'dead_tip_rubbing')
  assert.ok(deadTip, 'expected dead_tip_rubbing advisory on flat plane')
  assert.equal(deadTip.severity, 'warning')
  assert.equal(deadTip.deadTipPercent, 100)
})

test('45 deg cone puts 100% in 40-50 deg bin and accurately measures climb vs conventional and downhill', () => {
  const tool = makeBallTool(6.35, 25) // r = 3.175 mm
  const r = tool.radius
  const coneHeight = 20
  const heightMap = makeGridHeightMap(
    180,
    180,
    0.25,
    -22.5,
    -22.5,
    (x, y) => Math.max(0, coneHeight - Math.hypot(x, y)),
  )

  // Circular contour on the 45° cone flank at radius R_path = 10 mm.
  // Tip Z for exact sphere tangency on a 45° cone: z_surf(R_path) + r * (sqrt(2) - 1).
  const pathRadius = 10
  const tipZ = (coneHeight - pathRadius) + r * (Math.SQRT2 - 1)
  const segments = 36

  // In Y-down coordinates (+X right, +Y down), uphill at (R, 0) is (-1, 0).
  // Moving +Y (increasing angle) gives cross = vx * uy - vy * ux = 0 - 1*(-1) = +1 > 0 -> Conventional.
  const conventionalMoves: ToolpathMove[] = []
  for (let i = 0; i < segments; i += 1) {
    const a0 = (2 * Math.PI * i) / segments
    const a1 = (2 * Math.PI * (i + 1)) / segments
    conventionalMoves.push({
      kind: 'cut',
      from: { x: pathRadius * Math.cos(a0), y: pathRadius * Math.sin(a0), z: tipZ },
      to: { x: pathRadius * Math.cos(a1), y: pathRadius * Math.sin(a1), z: tipZ },
    })
  }

  const convTelemetry = analyzeBallContact({
    moves: conventionalMoves,
    tool,
    heightMap,
    units: 'mm',
    modelTopZ: coneHeight,
    hasPrecedingRough: true,
  })

  assert.ok(convTelemetry.totalCutDistance > 60)
  assert.ok(
    Math.abs(convTelemetry.latitudeBins[4] - convTelemetry.totalCutDistance) < 1e-6,
    `expected 100% in 40-50 deg bin, got bins=${convTelemetry.latitudeBins.join(',')}`,
  )
  for (let b = 0; b < 9; b += 1) {
    if (b !== 4) assert.equal(convTelemetry.latitudeBins[b], 0)
  }
  assert.equal(convTelemetry.deadTipDistanceRatio, 0)
  assert.equal(convTelemetry.downhillDistanceRatio, 0)
  assert.ok(convTelemetry.conventionalDistanceRatio > 0.99, `expected conventional=1, got ${convTelemetry.conventionalDistanceRatio}`)
  assert.equal(convTelemetry.climbDistanceRatio, 0)
  assert.ok(!convTelemetry.advisories.some((a) => a.kind === 'dead_tip_rubbing'))
  assert.equal(convTelemetry.moveContactAngles[0], 127)

  // Reversed loop -> Climb
  const climbMoves = conventionalMoves.slice().reverse().map((m) => ({
    kind: 'cut' as const,
    from: m.to,
    to: m.from,
  }))
  const climbTelemetry = analyzeBallContact({
    moves: climbMoves,
    tool,
    heightMap,
    units: 'mm',
    modelTopZ: coneHeight,
    hasPrecedingRough: true,
  })
  assert.ok(climbTelemetry.climbDistanceRatio > 0.99, `expected climb=1, got ${climbTelemetry.climbDistanceRatio}`)
  assert.equal(climbTelemetry.conventionalDistanceRatio, 0)

  // Radial downhill move from r = 6 to r = 14 on the 45° cone flank
  const downhillMoves: ToolpathMove[] = [{
    kind: 'cut',
    from: { x: 6, y: 0, z: (coneHeight - 6) + r * (Math.SQRT2 - 1) },
    to: { x: 14, y: 0, z: (coneHeight - 14) + r * (Math.SQRT2 - 1) },
  }]
  const downhillTelemetry = analyzeBallContact({
    moves: downhillMoves,
    tool,
    heightMap,
    units: 'mm',
    modelTopZ: coneHeight,
    hasPrecedingRough: true,
  })
  assert.equal(downhillTelemetry.downhillDistanceRatio, 1.0)
  assert.ok(Math.abs(downhillTelemetry.latitudeBins[4] - downhillTelemetry.totalCutDistance) < 1e-6)
})

test('1/16" 5 deg tapered ball on steep wall produces taperFlankDistance > 0 and mixed wearUniformityIndex > 0', () => {
  // 1/4" shank (6.35 mm), 1/16" tip diameter (0.79375 mm tip radius), 5 deg taper, 25 mm flute
  const tool = makeTaperedBallTool(6.35, 0.79375, 5, 25)
  // Steep ~87 deg wall rising from Z = 0 (x < 0) to Z = 12 (x > 0.63)
  const heightMap = makeGridHeightMap(160, 80, 0.125, -10, -5, (x) => {
    if (x <= 0) return 0
    if (x >= 0.63) return 12
    return (x / 0.63) * 12
  })

  // Toolpath passes along Y on the flat floor (0°) and beside the steep wall (contacting taper flank at x = -1.1)
  const moves: ToolpathMove[] = [
    { kind: 'cut', from: { x: -5, y: -3, z: 0 }, to: { x: -5, y: 3, z: 0 } },
    { kind: 'cut', from: { x: -0.9, y: -3, z: 1.8 }, to: { x: -0.9, y: 3, z: 1.8 } },
  ]

  const telemetry = analyzeBallContact({
    moves,
    tool,
    heightMap,
    units: 'mm',
    modelTopZ: 12,
    hasPrecedingRough: true,
  })

  assert.ok(telemetry.taperFlankDistance > 5.5, `expected taperFlankDistance > 0, got ${telemetry.taperFlankDistance}`)
  assert.ok(telemetry.latitudeBins[0] > 5.5)
  const binSum = telemetry.latitudeBins.reduce((acc, v) => acc + v, 0)
  assert.ok(Math.abs(binSum + telemetry.taperFlankDistance - telemetry.totalCutDistance) < 1e-6)
  assert.ok(telemetry.wearUniformityIndex > 10 && telemetry.wearUniformityIndex <= 100)
})

test('Relief deeper than tool.cuttingLength (9.5 mm pocket with 6.0 mm flute) fires exceeds_cutting_length', () => {
  const shortFlute = makeBallTool(6.35, 6.0)
  const longFlute = makeBallTool(6.35, 12.0)

  // 9.5 mm deep pocket: walls at |x| >= 8 or |y| >= 8 are Z = 9.5; floor inside is Z = 0.
  const heightMap = makeGridHeightMap(120, 120, 0.25, -15, -15, (x, y) => {
    return Math.abs(x) >= 8 || Math.abs(y) >= 8 ? 9.5 : 0
  })

  // Floor pass running right along the pocket wall perimeter (within tool radius of wall)
  const moves: ToolpathMove[] = [
    { kind: 'cut', from: { x: -5.5, y: -5.5, z: 0 }, to: { x: 5.5, y: -5.5, z: 0 } },
    { kind: 'cut', from: { x: 5.5, y: -5.5, z: 0 }, to: { x: 5.5, y: 5.5, z: 0 } },
  ]

  const shortRes = analyzeBallContact({
    moves,
    tool: shortFlute,
    heightMap,
    units: 'mm',
    modelTopZ: 9.5,
    hasPrecedingRough: true,
  })
  const exceeds = shortRes.advisories.find((a) => a.kind === 'exceeds_cutting_length')
  assert.ok(exceeds, 'expected exceeds_cutting_length advisory for 9.5 mm pocket and 6.0 mm flute')
  assert.equal(exceeds.severity, 'warning')
  assert.ok((exceeds.maxDepthExcessMm ?? 0) > 3.0, `expected ~3.5 mm excess, got ${exceeds.maxDepthExcessMm}`)

  const longRes = analyzeBallContact({
    moves,
    tool: longFlute,
    heightMap,
    units: 'mm',
    modelTopZ: 9.5,
    hasPrecedingRough: true,
  })
  assert.ok(!longRes.advisories.some((a) => a.kind === 'exceeds_cutting_length'))
})

test('1/4" ball on 1.5 mm floral grooves fires unreached_concave_detail recommending <= 1/16" tip', () => {
  const quarterBall = makeBallTool(6.35, 16) // r_tip = 3.175 mm
  // 50 mm x 50 mm ONLAY_02-style plaque with parallel 1.5 mm wide semicircular floral grooves (R = 0.75 mm)
  const heightMap = makeGridHeightMap(200, 200, 0.25, 0, 0, (x, y) => {
    if (x < 3 || x > 47 || y < 3 || y > 47) return 5.0
    const pitch = 4.0
    const local = ((x - 3) % pitch) - pitch / 2
    if (Math.abs(local) < 0.75) {
      return 5.0 - Math.sqrt(Math.max(0, 0.75 * 0.75 - local * local))
    }
    return 5.0
  })

  const moves: ToolpathMove[] = [
    { kind: 'cut', from: { x: 5, y: 25, z: 5 }, to: { x: 45, y: 25, z: 5 } },
  ]

  const res = analyzeBallContact({
    moves,
    tool: quarterBall,
    heightMap,
    units: 'mm',
    modelTopZ: 5.0,
    hasPrecedingRough: true,
  })

  const unreached = res.advisories.find((a) => a.kind === 'unreached_concave_detail')
  assert.ok(unreached, 'expected unreached_concave_detail for 1/4" ball on 1.5 mm grooves')
  assert.equal(unreached.severity, 'info')
  assert.ok(
    (unreached.unreachedAreaMm2 ?? 0) >= 4 * Math.PI * 3.175 * 3.175,
    `expected unreached area >= 4*pi*r^2, got ${unreached.unreachedAreaMm2}`,
  )
  assert.ok(
    (unreached.recommendedMaxTipRadius ?? Infinity) <= 0.79375 + 0.05,
    `expected recommendedMaxTipRadius <= ~1/32" (1/16" tip), got ${unreached.recommendedMaxTipRadius}`,
  )

  // Control: precomputedCurvature override with zero concavity suppresses unreached_concave_detail
  const flatKappa = new Float32Array(heightMap.width * heightMap.height)
  const overrideRes = analyzeBallContact({
    moves,
    tool: quarterBall,
    heightMap,
    units: 'mm',
    precomputedCurvature: { kappa2: flatKappa },
    hasPrecedingRough: true,
  })
  assert.ok(!overrideRes.advisories.some((a) => a.kind === 'unreached_concave_detail'))
})

test('deep_unroughed_plug fires for unchained deep engagement and suppresses when rest or roughed', () => {
  const eighthBall = makeBallTool(3.175, 18) // r_tip = 1.5875 mm; 3 * r_tip = 4.7625 mm
  const heightMap = makeGridHeightMap(60, 60, 0.5, -15, -15, (x, y) => {
    return Math.abs(x) > 10 || Math.abs(y) > 10 ? 10 : 0
  })
  const moves: ToolpathMove[] = [
    { kind: 'cut', from: { x: -5, y: 0, z: 0 }, to: { x: 5, y: 0, z: 0 } },
  ]

  const unchained = analyzeBallContact({
    moves,
    tool: eighthBall,
    heightMap,
    units: 'mm',
    modelTopZ: 10,
    isRestOperation: false,
  })
  const plug = unchained.advisories.find((a) => a.kind === 'deep_unroughed_plug')
  assert.ok(plug, 'expected deep_unroughed_plug on unroughed 10 mm deep valley')
  assert.equal(plug.severity, 'warning')
  assert.ok((plug.maxDepthExcessMm ?? 0) > 5.0)

  const chainedRest = analyzeBallContact({
    moves,
    tool: eighthBall,
    heightMap,
    units: 'mm',
    modelTopZ: 10,
    isRestOperation: true,
  })
  assert.ok(!chainedRest.advisories.some((a) => a.kind === 'deep_unroughed_plug'))

  const priorStockMap = new Float32Array(heightMap.width * heightMap.height).fill(0.5)
  const roughed = analyzeBallContact({
    moves,
    tool: eighthBall,
    heightMap,
    units: 'mm',
    modelTopZ: 10,
    priorStockMap,
  })
  assert.ok(!roughed.advisories.some((a) => a.kind === 'deep_unroughed_plug'))
})

test('undersized_primary_ball fires on broad gentle stock for unchained <= 0.85 mm tip and suppresses for rest or larger ball', () => {
  const detailTaper = makeTaperedBallTool(6.35, 0.79375, 5, 20)
  const largeBall = makeBallTool(6.35, 20)
  // Gentle 200 mm radius dome over 80 mm x 80 mm (kappa ~ 0.005 mm^-1 << 0.315 mm^-1)
  const heightMap = makeGridHeightMap(80, 80, 1.0, -40, -40, (x, y) => {
    return 5 - (x * x + y * y) / 400
  })
  const moves: ToolpathMove[] = [
    { kind: 'cut', from: { x: -20, y: 0, z: 4 }, to: { x: 20, y: 0, z: 4 } },
  ]

  const unchainedSmall = analyzeBallContact({
    moves,
    tool: detailTaper,
    heightMap,
    units: 'mm',
    isRestOperation: false,
    hasPrecedingRough: true,
  })
  const undersized = unchainedSmall.advisories.find((a) => a.kind === 'undersized_primary_ball')
  assert.ok(undersized, 'expected undersized_primary_ball for unchained 1/16" tip on gentle dome')
  assert.equal(undersized.severity, 'info')

  const restSmall = analyzeBallContact({
    moves,
    tool: detailTaper,
    heightMap,
    units: 'mm',
    isRestOperation: true,
    hasPrecedingRough: true,
  })
  assert.ok(!restSmall.advisories.some((a) => a.kind === 'undersized_primary_ball'))

  const unchainedLarge = analyzeBallContact({
    moves,
    tool: largeBall,
    heightMap,
    units: 'mm',
    isRestOperation: false,
    hasPrecedingRough: true,
  })
  assert.ok(!unchainedLarge.advisories.some((a) => a.kind === 'undersized_primary_ball'))
})

test('Localized warnings render cleanly across all 5 locales and .camj save excludes ballContactTelemetry', () => {
  const tool = makeBallTool(6.35, 6.0)
  const mesh = buildGridMesh(80, 80, 0.5, -20, -20, (x, y) => {
    return Math.abs(x) > 10 || Math.abs(y) > 10 ? 9.5 : 0
  })
  const moves: ToolpathMove[] = [
    { kind: 'cut', from: { x: -8, y: -8, z: 0 }, to: { x: 8, y: -8, z: 0 } },
  ]
  const telemetry = analyzeBallContact({
    moves,
    tool,
    surfaceMesh: mesh,
    units: 'mm',
    modelTopZ: 9.5,
  })

  const warnings = ballContactAdvisoriesToWarnings(telemetry, 'mm', tool.radius)
  assert.ok(warnings.length >= 2, 'expected bit-fit warnings')

  const locales = ['en', 'de', 'es', 'fr', 'zh-CN'] as const
  for (const locale of locales) {
    setActiveLocale(locale)
    for (const warning of warnings) {
      const text = toolpathWarningText(warning)
      assert.ok(text.length > 10, `empty text for ${warning.code} in ${locale}`)
      assert.ok(!/\{[a-zA-Z0-9_]+\}/.test(text), `uninterpolated placeholder in ${locale}: ${text}`)
    }
  }
  resetI18nStoreForTests()

  // Verify runtime PocketToolpathResult holds ballContactTelemetry while .camj saveProject() excludes it.
  const project = newProject('BitFitSerializationTest', 'mm')
  const toolDef: Tool = {
    id: 'tool-ball-1',
    name: '1/4 Ball',
    type: 'ball_endmill',
    units: 'mm',
    diameter: 6.35,
    vBitAngle: null,
    cuttingLength: 6.0,
    flutes: 2,
    material: 'carbide',
    defaultRpm: 16000,
    defaultFeed: 1500,
    defaultPlungeFeed: 400,
    defaultStepdown: 1.5,
    defaultStepover: 0.4,
    maxCutDepth: 20,
  }
  project.tools.push(toolDef)

  const runtimeResult: PocketToolpathResult = {
    operationId: 'op-1',
    moves,
    warnings,
    bounds: { minX: -8, maxX: 8, minY: -8, maxY: 8, minZ: 0, maxZ: 9.5 },
    stepLevels: [9.5, 0],
    ballContactTelemetry: telemetry,
  }
  assert.ok(runtimeResult.ballContactTelemetry instanceof Object)
  assert.ok(runtimeResult.ballContactTelemetry.moveContactAngles instanceof Uint8Array)

  useProjectStore.getState().loadProject(project)
  const savedCamj = useProjectStore.getState().saveProject()
  assert.ok(!savedCamj.includes('ballContactTelemetry'), '.camj must never serialize ballContactTelemetry')
  assert.ok(!savedCamj.includes('moveContactAngles'), '.camj must never serialize moveContactAngles')
  assert.ok(!savedCamj.includes('latitudeBins'), '.camj must never serialize latitudeBins')
  assert.ok(!savedCamj.includes('wearUniformityIndex'), '.camj must never serialize wearUniformityIndex')
})

test('Inch-unit projects convert depth excess and unreached concave area to mm consistently', () => {
  const inchQuarterBall = makeBallTool(0.25, 6.0 / 25.4) // 1/4" diameter, 6.0 mm flute in inches
  const heightMap = makeGridHeightMap(120, 120, 0.25 / 25.4, -15 / 25.4, -15 / 25.4, (x, y) => {
    const xMm = x * 25.4
    const yMm = y * 25.4
    return (Math.abs(xMm) >= 8 || Math.abs(yMm) >= 8 ? 9.5 : 0) / 25.4
  })
  const moves: ToolpathMove[] = [
    { kind: 'cut', from: { x: -5.5 / 25.4, y: -5.5 / 25.4, z: 0 }, to: { x: 5.5 / 25.4, y: -5.5 / 25.4, z: 0 } },
  ]
  const res = analyzeBallContact({
    moves,
    tool: inchQuarterBall,
    heightMap,
    units: 'inch',
    modelTopZ: 9.5 / 25.4,
    hasPrecedingRough: true,
  })
  const exceeds = res.advisories.find((a) => a.kind === 'exceeds_cutting_length')
  assert.ok(exceeds, 'expected exceeds_cutting_length in inch units')
  assert.ok(
    Math.abs((exceeds.maxDepthExcessMm ?? 0) - 3.5) < 0.1,
    `expected ~3.5 mm excess from inch units, got ${exceeds.maxDepthExcessMm}`,
  )
})

function buildMeshStlDataUrl(positions: Float32Array, index: Uint32Array): string {
  const lines = ['solid bitfit_test']
  for (let i = 0; i < index.length; i += 3) {
    const a = index[i] * 3
    const b = index[i + 1] * 3
    const c = index[i + 2] * 3
    lines.push('  facet normal 0 0 0', '    outer loop')
    lines.push(`      vertex ${positions[a]} ${positions[a + 1]} ${positions[a + 2]}`)
    lines.push(`      vertex ${positions[b]} ${positions[b + 1]} ${positions[b + 2]}`)
    lines.push(`      vertex ${positions[c]} ${positions[c + 1]} ${positions[c + 2]}`)
    lines.push('    endloop', '  endfacet')
  }
  lines.push('endsolid bitfit_test')
  return `data:model/stl;base64,${Buffer.from(lines.join('\n'), 'utf8').toString('base64')}`
}

test('generateFinishSurfaceToolpath wires ballContactTelemetry, warnings, hasPrecedingRough, and surfaceRest priorStockMap', () => {
  const mesh = buildGridMesh(32, 32, 1.0, 0, 0, (x, y) => {
    return x >= 6 && x <= 26 && y >= 6 && y <= 26 ? 0.5 : 10.0
  })
  const stlDataUrl = buildMeshStlDataUrl(mesh.positions, mesh.index)

  const baseProject = newProject('FinishSurfaceBitFitWiring', 'mm')
  baseProject.stock = {
    ...baseProject.stock,
    profile: rectProfile(0, 0, 32, 32),
    thickness: 10,
  }
  const ballTool: Tool = {
    ...defaultTool('mm', 1),
    id: 'ball-short-flute',
    name: '1/4 Ball Short Flute',
    type: 'ball_endmill',
    diameter: 6.35,
    cuttingLength: 6.0,
    defaultStepdown: 1.5,
    defaultStepover: 0.4,
    maxCutDepth: 20,
  }
  const flatTool: Tool = {
    ...defaultTool('mm', 2),
    id: 'flat-control',
    name: '1/4 Flat',
    type: 'flat_endmill',
    diameter: 6.35,
    cuttingLength: 6.0,
    defaultStepdown: 1.5,
    defaultStepover: 0.4,
    maxCutDepth: 20,
  }
  const smallBallTool: Tool = {
    ...defaultTool('mm', 3),
    id: 'ball-detail',
    name: '1/8 Ball',
    type: 'ball_endmill',
    diameter: 3.175,
    cuttingLength: 15.0,
    defaultStepdown: 1.0,
    defaultStepover: 0.4,
    maxCutDepth: 20,
  }
  baseProject.tools.push(ballTool, flatTool, smallBallTool)

  const modelFeature: SketchFeature = {
    id: 'model-relief',
    name: 'Pocket Relief',
    kind: 'stl',
    folderId: null,
    operation: 'model',
    z_top: 10,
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
        { x: 32, y: 0 },
        { x: 32, y: 32 },
        { x: 0, y: 32 },
      ]],
    },
    sketch: {
      profile: rectProfile(0, 0, 32, 32),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
  }
  const project = projectWithFeatures(baseProject, [modelFeature])

  const finishOp: Operation = {
    id: 'op-finish-ball',
    name: 'Finish Relief',
    kind: 'finish_surface',
    pass: 'finish',
    enabled: true,
    showToolpath: true,
    debugToolpath: false,
    target: { source: 'features', featureIds: [modelFeature.id] },
    toolRef: ballTool.id,
    stepdown: 1.5,
    stepover: 0.4,
    feed: 1200,
    plungeFeed: 400,
    rpm: 16000,
    pocketPattern: 'parallel',
    pocketAngle: 0,
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
    finishWalls: true,
    finishFloor: true,
    carveDepth: 1,
    maxCarveDepth: 1,
    cutDirection: 'conventional',
    machiningOrder: 'feature_first',
  }

  // 1. Unchained ball finish without roughing emits telemetry + exceeds_cutting_length + deep_unroughed_plug
  project.operations = [finishOp]
  const ballResult = generateFinishSurfaceToolpath(project, finishOp)
  assert.ok(ballResult.moves.length > 0)
  assert.ok(ballResult.ballContactTelemetry, 'expected ballContactTelemetry on ball finish')
  assert.equal(ballResult.ballContactTelemetry.moveContactAngles.length, ballResult.moves.length)
  assert.equal(ballResult.ballContactTelemetry.moveRemainingStockRatio, undefined)
  assert.ok(ballResult.warnings.some((w) => w.code === 'finishBitFitExceedsCuttingLength'))
  assert.ok(ballResult.warnings.some((w) => w.code === 'finishBitFitDeepUnroughedPlug'))

  // 2. Flat endmill control emits no ballContactTelemetry and no bit-fit warnings
  const flatOp: Operation = { ...finishOp, id: 'op-finish-flat', toolRef: flatTool.id }
  const flatResult = generateFinishSurfaceToolpath(project, flatOp)
  assert.equal(flatResult.ballContactTelemetry, undefined)
  assert.ok(!flatResult.warnings.some((w) => BIT_FIT_WARNING_CODES.includes(w.code)))

  // 3. Preceding rough_surface in the same setup suppresses deep_unroughed_plug
  const roughOp: Operation = {
    ...finishOp,
    id: 'op-rough-1',
    name: 'Rough Relief',
    kind: 'rough_surface',
    pass: 'rough',
    pocketPattern: 'offset',
  }
  project.operations = [roughOp, finishOp]
  const roughedFinish = generateFinishSurfaceToolpath(project, finishOp)
  assert.ok(!roughedFinish.warnings.some((w) => w.code === 'finishBitFitDeepUnroughedPlug'))

  // 4. Rest finish forwards priorStockMap -> populates moveRemainingStockRatio and suppresses deep_unroughed_plug
  const restOp: Operation = {
    ...finishOp,
    id: 'op-finish-rest',
    toolRef: smallBallTool.id,
  }
  project.operations = [finishOp, restOp]
  const restResult = generateFinishSurfaceToolpath(project, restOp, {
    priorPasses: [{ tool: normalizeToolForProject(ballTool, project), moves: ballResult.moves }],
    previousPass: { operation: finishOp, tool: normalizeToolForProject(ballTool, project) },
  })
  assert.ok(restResult.moves.length > 0)
  assert.ok(restResult.ballContactTelemetry, 'expected telemetry on rest finish')
  assert.ok(
    restResult.ballContactTelemetry.moveRemainingStockRatio instanceof Uint8Array,
    'expected moveRemainingStockRatio populated from surfaceRest priorStockMap',
  )
  assert.equal(restResult.ballContactTelemetry.moveRemainingStockRatio.length, restResult.moves.length)
  const firstRapidIdx = restResult.moves.findIndex((m) => m.kind === 'rapid')
  const firstCutIdx = restResult.moves.findIndex((m) => m.kind === 'cut')
  assert.ok(firstRapidIdx >= 0 && firstCutIdx >= 0)
  assert.equal(restResult.ballContactTelemetry.moveRemainingStockRatio[firstRapidIdx], RAPID_CONTACT_SENTINEL)
  assert.ok(restResult.ballContactTelemetry.moveRemainingStockRatio[firstCutIdx] < RAPID_CONTACT_SENTINEL)
  assert.ok(!restResult.warnings.some((w) => w.code === 'finishBitFitDeepUnroughedPlug'))

  // 5. .camj save never persists ballContactTelemetry or moveRemainingStockRatio
  useProjectStore.getState().loadProject(project)
  const savedCamj = useProjectStore.getState().saveProject()
  assert.ok(!savedCamj.includes('ballContactTelemetry'))
  assert.ok(!savedCamj.includes('moveRemainingStockRatio'))
})

test('computeOperationToolpath refreshes ballContactTelemetry after optimizeLinearMoves and applyClampWarnings', () => {
  const mesh = buildGridMesh(32, 32, 1.0, 0, 0, (x, y) => {
    return x >= 10 && x <= 22 && y >= 10 && y <= 22 ? 4.0 : 10.0
  })
  const stlDataUrl = buildMeshStlDataUrl(mesh.positions, mesh.index)

  const baseProject = newProject('FinishSurfacePostOptTelemetrySync', 'mm')
  baseProject.meta = { ...baseProject.meta, maxTravelZ: 40 }
  baseProject.stock = {
    ...baseProject.stock,
    profile: rectProfile(0, 0, 32, 32),
    thickness: 10,
  }
  const ballTool: Tool = {
    ...defaultTool('mm', 1),
    id: 'ball-quarter',
    name: '1/4 Ball',
    type: 'ball_endmill',
    diameter: 6.35,
    cuttingLength: 15.0,
    defaultStepdown: 1.5,
    defaultStepover: 0.4,
    maxCutDepth: 20,
  }
  const detailBallTool: Tool = {
    ...defaultTool('mm', 2),
    id: 'ball-sixteenth',
    name: '1/16 Ball',
    type: 'ball_endmill',
    diameter: 1.5875,
    cuttingLength: 15.0,
    defaultStepdown: 0.8,
    defaultStepover: 0.4,
    maxCutDepth: 20,
  }
  baseProject.tools.push(ballTool, detailBallTool)

  const modelFeature: SketchFeature = {
    id: 'model-clamp-sync',
    name: 'Clamp Sync Relief',
    kind: 'stl',
    folderId: null,
    operation: 'model',
    z_top: 10,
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
        { x: 32, y: 0 },
        { x: 32, y: 32 },
        { x: 0, y: 32 },
      ]],
    },
    sketch: {
      profile: rectProfile(0, 0, 32, 32),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
  }

  const rootFinish: Operation = {
    id: 'op-root-sync',
    name: 'Root Finish',
    kind: 'finish_surface',
    pass: 'finish',
    enabled: true,
    showToolpath: true,
    debugToolpath: false,
    target: { source: 'features', featureIds: [modelFeature.id] },
    toolRef: ballTool.id,
    stepdown: 1.5,
    stepover: 0.4,
    feed: 1200,
    plungeFeed: 400,
    rpm: 16000,
    pocketPattern: 'parallel',
    pocketAngle: 0,
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
    finishWalls: true,
    finishFloor: true,
    carveDepth: 1,
    maxCarveDepth: 1,
    cutDirection: 'conventional',
    machiningOrder: 'feature_first',
    retractHeight: 2,
  }
  const restFinish: Operation = {
    ...rootFinish,
    id: 'op-rest-sync',
    name: 'Rest Finish',
    toolRef: detailBallTool.id,
    chainLink: { rootId: rootFinish.id, role: 'rest' },
  }

  // Clamp sitting along the left side so the rapid to/from the pocket entry crosses above z=12 < requiredZ=22
  const clampProject = projectWithFeatures(
    {
      ...baseProject,
      clamps: [{
        id: 'clamp-sync-1',
        name: 'Sync Clamp',
        type: 'step_clamp',
        x: 2,
        y: 2,
        w: 4,
        h: 28,
        height: 20,
        visible: true,
      }],
      operations: [rootFinish, restFinish],
    },
    [modelFeature],
  )

  const directRoot = generateFinishSurfaceToolpath(clampProject, rootFinish)
  const rootEnv = computeOperationToolpath(clampProject, rootFinish)
  assert.ok(rootEnv, 'expected computed root finish envelope')
  const rootComputed = rootEnv.result
  assert.notEqual(
    rootComputed.moves.length,
    directRoot.moves.length,
    'expected optimizeLinearMoves / applyClampWarnings to change move count on flat+clamped path',
  )
  const rootTelemetry = (rootComputed as PocketToolpathResult).ballContactTelemetry
  assert.ok(rootTelemetry, 'expected refreshed ballContactTelemetry on root finish')
  if (!rootTelemetry) throw new Error('unreachable')
  assert.equal(rootTelemetry.moveContactAngles.length, rootComputed.moves.length)
  for (let i = 0; i < rootComputed.moves.length; i += 1) {
    const move = rootComputed.moves[i]
    const angleByte: number = rootTelemetry.moveContactAngles[i]
    if (move.kind === 'rapid' || move.kind === 'plunge') {
      assert.equal(angleByte, RAPID_CONTACT_SENTINEL, `root rapid/plunge move ${i} must have sentinel`)
    } else {
      assert.ok(angleByte < RAPID_CONTACT_SENTINEL, `root cut move ${i} must have valid contact angle`)
    }
  }

  const restEnv = computeOperationToolpath(clampProject, restFinish)
  assert.ok(restEnv, 'expected computed rest finish envelope')
  const restComputed = restEnv.result
  assert.ok(restComputed.moves.length > 0)
  const restTelemetry = (restComputed as PocketToolpathResult).ballContactTelemetry
  assert.ok(restTelemetry, 'expected refreshed ballContactTelemetry on rest finish')
  if (!restTelemetry) throw new Error('unreachable')
  assert.equal(restTelemetry.moveContactAngles.length, restComputed.moves.length)
  const restStockRatio = restTelemetry.moveRemainingStockRatio
  assert.ok(
    restStockRatio instanceof Uint8Array,
    'expected moveRemainingStockRatio preserved across post-optimization refresh',
  )
  if (!(restStockRatio instanceof Uint8Array)) throw new Error('unreachable')
  assert.equal(restStockRatio.length, restComputed.moves.length)
  for (let i = 0; i < restComputed.moves.length; i += 1) {
    const move = restComputed.moves[i]
    const angleByte: number = restTelemetry.moveContactAngles[i]
    const stockByte: number = restStockRatio[i]
    if (move.kind === 'rapid' || move.kind === 'plunge') {
      assert.equal(angleByte, RAPID_CONTACT_SENTINEL, `rest rapid/plunge move ${i} angle must be sentinel`)
      assert.equal(stockByte, RAPID_CONTACT_SENTINEL, `rest rapid/plunge move ${i} stock must be sentinel`)
    } else {
      assert.ok(angleByte < RAPID_CONTACT_SENTINEL, `rest cut move ${i} must have valid contact angle`)
      assert.ok(stockByte < RAPID_CONTACT_SENTINEL, `rest cut move ${i} must have valid remaining stock byte`)
    }
  }
})

test('analyzeBallContact invalidates curvature cache when heightMap.data Float32Array is mutated between 32-stride points', () => {
  const width = 256
  const height = 256
  const data = new Float32Array(width * height).fill(5.0)
  const hm1 = { width, height, originX: 0, originY: 0, cellSize: 0.25, data }
  const tool = {
    id: 't-cache',
    name: 'Ball 8',
    type: 'ball_endmill' as const,
    diameter: 8,
    radius: 4,
    fluteLength: 20,
    maxCutDepth: 20,
    defaultFeed: 1000,
    defaultPlungeFeed: 300,
    defaultRpm: 18000,
    defaultStepover: 0.2,
    defaultStepdown: 1,
  }
  const moves: ToolpathMove[] = [{ kind: 'cut', from: { x: 2, y: 2, z: 5 }, to: { x: 10, y: 2, z: 5 } }]
  const before = analyzeBallContact({
    moves,
    tool,
    heightMap: hm1,
    units: 'mm',
    modelTopZ: 5,
    effectiveBottom: 0,
    stockTopZ: 10,
    isRestOperation: false,
    hasPrecedingRough: false,
    shankClearanceHit: false,
  })
  assert.ok(!before.advisories.some((a) => a.kind === 'unreached_concave_detail'))

  // Mutate `data` in place (avoiding every 32-sample stride index) to carve parallel floral grooves,
  // then pass a new HeightMap wrapper sharing the SAME Float32Array `data` to hit `cachedKappa2ByData`.
  const oldStride = Math.floor((width * height) / 32)
  for (let r = 12; r < 244; r += 1) {
    for (let c = 12; c < 244; c += 1) {
      const idx = r * width + c
      if (idx % oldStride === 0 || idx === width * height - 1) continue
      const x = c * 0.25
      const local = ((x - 3) % 4.0) - 2.0
      if (Math.abs(local) < 0.75) {
        data[idx] = 5.0 - Math.sqrt(Math.max(0, 0.75 * 0.75 - local * local))
      }
    }
  }

  const afterMutateSameBuffer = analyzeBallContact({
    moves,
    tool,
    heightMap: { ...hm1, data },
    units: 'mm',
    modelTopZ: 5,
    effectiveBottom: 0,
    stockTopZ: 10,
    isRestOperation: false,
    hasPrecedingRough: false,
    shankClearanceHit: false,
  })
  const freshBufferCopy = analyzeBallContact({
    moves,
    tool,
    heightMap: { ...hm1, data: new Float32Array(data) },
    units: 'mm',
    modelTopZ: 5,
    effectiveBottom: 0,
    stockTopZ: 10,
    isRestOperation: false,
    hasPrecedingRough: false,
    shankClearanceHit: false,
  })
  assert.ok(
    freshBufferCopy.advisories.some((a) => a.kind === 'unreached_concave_detail'),
    'expected narrow concave groove to trigger unreached_concave_detail',
  )
  assert.deepEqual(afterMutateSameBuffer.advisories, freshBufferCopy.advisories)
})

await (async () => {
  registerNodeKernelModule(new URL('./surfaceParallelKernels.ts', import.meta.url).href)
  const source = createNodeComputeWorkerSource({ availableParallelism: 4 })
  const pools = new Map<string, ReturnType<typeof createComputePool<unknown, unknown, unknown>>>()
  const seenKeys: string[] = []
  const provider: SurfaceComputePoolProvider = {
    async runKernelBatch<TSetup, TJob, TResult>(
      kernelId: string,
      setup: TSetup,
      jobs: readonly ComputeJob<TJob>[],
      options?: { readonly contextKey?: string },
    ): Promise<readonly ComputeJobResult<TResult>[] | null> {
      if (options?.contextKey) seenKeys.push(options.contextKey)
      const kernel = getRegisteredComputeKernel(kernelId) as ComputeKernel<unknown, unknown, unknown> | undefined
      if (!kernel) return null
      let pool = pools.get(kernelId)
      if (!pool) {
        pool = createComputePool(kernel, source, { maxWorkers: 2 })
        pools.set(kernelId, pool)
      }
      return (await pool.runBatch(jobs as readonly ComputeJob<unknown>[], {
        setup,
        contextKey: options?.contextKey,
      })) as readonly ComputeJobResult<TResult>[]
    },
  }

  try {
    const hm = {
      width: 64,
      height: 64,
      originX: 0,
      originY: 0,
      cellSize: 0.5,
      data: new Float32Array(64 * 64).fill(5.0),
    }
    const moves: ToolpathMove[] = Array.from({ length: 140 }, (_, i) => ({
      kind: 'cut',
      from: { x: 8, y: 4 + (i % 20) * 1.0, z: 0.5 },
      to: { x: 18, y: 4 + (i % 20) * 1.0, z: 0.5 },
    }))
    const shortBall = makeBallTool(4, 2)
    const longBall = makeBallTool(4, 20)

    await analyzeBallContactAsync(
      { moves, tool: shortBall, heightMap: hm, modelTopZ: 5 },
      { surfaceBatchPool: provider, contextKey: 'shared-bc' },
    )
    const asyncLong = await analyzeBallContactAsync(
      { moves, tool: longBall, heightMap: hm, modelTopZ: 5 },
      { surfaceBatchPool: provider, contextKey: 'shared-bc' },
    )
    const syncLong = analyzeBallContact({ moves, tool: longBall, heightMap: hm, modelTopZ: 5 })
    assert.deepEqual(asyncLong.advisories, syncLong.advisories)

    const p1 = new Float32Array(64 * 64).fill(2)
    const p2 = new Float32Array(64 * 64).fill(2)
    p2[266] = 25 // non-32-stride index inside cell (col=10, row=4)
    const pmMoves: ToolpathMove[] = Array.from({ length: 140 }, () => ({
      kind: 'cut',
      from: { x: 5.0, y: 2.25, z: 1.0 },
      to: { x: 5.5, y: 2.25, z: 1.0 },
    }))
    await analyzeBallContactAsync(
      { moves: pmMoves, tool: longBall, heightMap: hm, priorStockMap: p1 },
      { surfaceBatchPool: provider, contextKey: 'shared-pm' },
    )
    const asyncP2 = await analyzeBallContactAsync(
      { moves: pmMoves, tool: longBall, heightMap: hm, priorStockMap: p2 },
      { surfaceBatchPool: provider, contextKey: 'shared-pm' },
    )
    const syncP2 = analyzeBallContact({ moves: pmMoves, tool: longBall, heightMap: hm, priorStockMap: p2 })
    assert.deepEqual(asyncP2.advisories, syncP2.advisories)
    assert.deepEqual(asyncP2.moveRemainingStockRatio, syncP2.moveRemainingStockRatio)

    const precomputed = new Uint8Array(pmMoves.length).fill(42)
    await analyzeBallContactAsync(
      { moves: pmMoves, tool: longBall, heightMap: hm, priorStockMap: p1, moveRemainingStockRatio: precomputed },
      { surfaceBatchPool: provider, contextKey: 'shared-crs' },
    )
    const asyncCrs = await analyzeBallContactAsync(
      { moves: pmMoves, tool: longBall, heightMap: hm, priorStockMap: p1 },
      { surfaceBatchPool: provider, contextKey: 'shared-crs' },
    )
    const syncCrs = analyzeBallContact({ moves: pmMoves, tool: longBall, heightMap: hm, priorStockMap: p1 })
    assert.deepEqual(asyncCrs.moveRemainingStockRatio, syncCrs.moveRemainingStockRatio)

    assert.equal(seenKeys.length, 6)
    assert.notEqual(seenKeys[0], seenKeys[1], 'cuttingLength mutation must change |bc: contextKey')
    assert.notEqual(seenKeys[2], seenKeys[3], 'priorStockMap unsampled mutation must change |bc: contextKey')
    assert.notEqual(seenKeys[4], seenKeys[5], 'computeRemainingStockRatio toggle must change |bc: contextKey')
    console.log('  PASS: analyzeBallContactAsync distinguishes cuttingLength, priorStockMap, and computeRemainingStockRatio under shared contextKey')
  } finally {
    for (const pool of pools.values()) {
      await pool.dispose()
    }
    pools.clear()
  }
})()

console.log('All ballContactAnalyzer tests passed!')
