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

import { taperedBallGeometry } from '../../taperedBallGeometry'
import { defaultOperationForTarget } from '../../store/helpers/operationDefaults'
import { projectWithFeatures } from '../../test/projectFixtures'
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
import { createComputePool } from '../computePool/pool'
import { createNodeComputeWorkerSource, registerNodeKernelModule } from '../computePool/nodeTransport'
import { getRegisteredComputeKernel, type ComputeJob, type ComputeJobResult } from '../computePool/protocol'
import { initMeshSimdWasm } from '../meshSimdWasm'
import { verifyAgainstModel } from '../simulation/modelDeviation'
import type { SimulationReplayItem } from '../simulation/types'
import { buildExactCutterSupport } from './exactCutterSupport'
import { generateFinishSurfaceToolpath } from './finishSurface'
import { buildHeightMap, computeXYBounds, queryHeightMapTopZ, safeToolTipZAt } from './finishSurfaceParallel'
import { computeOperationToolpath } from './generateOperation'
import { normalizeToolForProject } from './geometry'
import { buildSurfaceFloorPredicates, SURFACE_KERNEL_IDS, type SurfaceComputePoolProvider } from './surfaceParallelKernels'
import { planSurfaceRest3d, planSurfaceRest3dAsync } from './surfaceRest3d'
import {
  computeConvexRefineEpsilon,
  computePeelStaggerOffset,
  generateSurfaceRest3dPeelMoves,
  generateSurfaceRest3dPeelMovesAsync,
  isPeelAirPoint,
  isPeelLayerSampleActive,
  liftPeelMovesWithSupportBatch,
  PEEL_AIR_SKIP_EPSILON,
  peelLayerTargetZ,
  planSurfaceRest3dPeel,
  refineConvexToolpathMoves,
  resolveEffectiveMaxStepdown,
  type PeelPoint2D,
  type SurfaceRest3dPeelLayerMoves,
  type SurfaceStockMapLike,
} from './surfaceRest3dPeel'
import { buildSurfaceInProcessStockMap, createSurfaceStockMap } from './surfaceStockMap'
import { clearWorkerGeometryCache, getWorkerGeometryCacheStats, resetWorkerGeometryCacheStats } from './workerGeometryCache'
import type { NormalizedTool, PocketToolpathResult, ToolpathMove, ToolpathResult } from './types'

registerNodeKernelModule(new URL('./surfaceParallelKernels.ts', import.meta.url).href)

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(`Assertion failed: ${message}`)
}

function assertClose(actual: number, expected: number, tolerance: number, label: string): void {
  assert(
    Math.abs(actual - expected) <= tolerance,
    `${label}: expected ${expected} (+/- ${tolerance}), got ${actual}`,
  )
}

function makeTaperedBallTool(options: {
  diameter?: number
  tipRadius?: number
  taperAngle?: number
  cuttingLength?: number
} = {}): NormalizedTool {
  const diameter = options.diameter ?? 6.35
  const tipRadius = options.tipRadius ?? 0.79375
  const taperAngle = options.taperAngle ?? 5
  const cuttingLength = options.cuttingLength ?? 12.7
  const taperedBall = taperedBallGeometry({
    type: 'tapered_ball_endmill',
    diameter,
    tipRadius,
    taperAngle,
    cuttingLength,
  })
  assert(taperedBall !== null, 'expected valid tapered ball geometry')
  return {
    id: 'tool-tapered-ball',
    name: '1/16 Tapered Ball 5deg',
    sourceUnits: 'mm',
    units: 'mm',
    type: 'tapered_ball_endmill',
    diameter,
    radius: diameter / 2,
    taperedBall,
    cuttingLength,
    vBitAngle: null,
    flutes: 2,
    material: 'carbide',
    defaultRpm: 18000,
    defaultFeed: 1200,
    defaultPlungeFeed: 400,
    defaultStepdown: 1.5,
    defaultStepover: 0.2,
    maxCutDepth: 25,
  }
}

function makeBallTool(radius: number, cuttingLength?: number): NormalizedTool {
  return {
    id: 'tool-ball',
    name: 'Ball Endmill',
    sourceUnits: 'mm',
    units: 'mm',
    type: 'ball_endmill',
    diameter: radius * 2,
    radius,
    cuttingLength,
    vBitAngle: null,
    flutes: 2,
    material: 'carbide',
    defaultRpm: 18000,
    defaultFeed: 1500,
    defaultPlungeFeed: 500,
    defaultStepdown: 1.5,
    defaultStepover: 0.2,
    maxCutDepth: 25,
  }
}

function buildGridStockMap(
  minX: number,
  minY: number,
  width: number,
  height: number,
  cellSize: number,
  heightFn: (x: number, y: number) => number,
): SurfaceStockMapLike {
  const stockZ = new Float32Array(width * height)
  for (let r = 0; r < height; r += 1) {
    const y = minY + (r + 0.5) * cellSize
    for (let c = 0; c < width; c += 1) {
      const x = minX + (c + 0.5) * cellSize
      stockZ[r * width + c] = heightFn(x, y)
    }
  }
  return {
    width,
    height,
    minX,
    minY,
    cellSize,
    stockZ,
    sampleStockZ(x: number, y: number): number {
      const c = Math.min(width - 1, Math.max(0, Math.floor((x - minX) / cellSize)))
      const r = Math.min(height - 1, Math.max(0, Math.floor((y - minY) / cellSize)))
      return stockZ[r * width + c]
    },
  }
}

function rectLoop(minX: number, minY: number, maxX: number, maxY: number): PeelPoint2D[] {
  return [
    { x: minX, y: minY },
    { x: maxX, y: minY },
    { x: maxX, y: maxY },
    { x: minX, y: maxY },
  ]
}

function extractDistinctRotatedLines(
  moves: readonly ToolpathMove[],
  angleDeg: number,
): number[] {
  const angleRad = (angleDeg * Math.PI) / 180
  const cosNeg = Math.cos(-angleRad)
  const sinNeg = Math.sin(-angleRad)
  const ys: number[] = []
  for (const move of moves) {
    if (move.kind !== 'cut') continue
    const y0 = move.from.x * sinNeg + move.from.y * cosNeg
    const y1 = move.to.x * sinNeg + move.to.y * cosNeg
    if (Math.abs(y1 - y0) > 1e-6) continue
    if (ys.every((existing) => Math.abs(existing - y0) > 1e-5)) {
      ys.push(y0)
    }
  }
  ys.sort((a, b) => a - b)
  return ys
}

/**
 * Independent move-by-move physics oracle:
 * verifies every cut and plunge move against the standing stock before its layer,
 * asserting zero gouges into `finalCutZ` and strict compliance with `effectiveMaxStepdown`.
 */
function assertEveryMoveRespectsStepdownAndNoGouge(options: {
  layers: readonly SurfaceRest3dPeelLayerMoves[]
  stockMap: SurfaceStockMapLike
  finalCutZ: (x: number, y: number) => number
  effectiveMaxStepdown: number
  minCutZAtPoint?: (point: Point) => number
  label: string
}): void {
  const { layers, stockMap, finalCutZ, effectiveMaxStepdown, minCutZAtPoint, label } = options
  const subSamples = 10

  for (const layer of layers) {
    const prevZAt = (x: number, y: number): number => {
      const stock = stockMap.sampleStockZ(x, y)
      const rawFinal = finalCutZ(x, y)
      const clampedFinal = minCutZAtPoint ? Math.max(rawFinal, minCutZAtPoint({ x, y })) : rawFinal
      if (layer.layerIndex <= 1) return stock
      return peelLayerTargetZ(stock, clampedFinal, layer.layerIndex - 1, effectiveMaxStepdown)
    }

    for (const move of layer.moves) {
      if (move.kind === 'plunge') {
        const x = move.to.x
        const y = move.to.y
        const z = move.to.z
        const rawFinal = finalCutZ(x, y)
        const clampedFinal = minCutZAtPoint ? Math.max(rawFinal, minCutZAtPoint({ x, y })) : rawFinal
        const prevZ = prevZAt(x, y)
        assert(
          z >= clampedFinal - 0.02,
          `${label} layer ${layer.layerIndex}: plunge gouged finalCutZ (${z} < ${clampedFinal}) at (${x}, ${y})`,
        )
        assert(
          prevZ - z <= effectiveMaxStepdown + 1e-4,
          `${label} layer ${layer.layerIndex}: plunge exceeded stepdown (${prevZ - z} > ${effectiveMaxStepdown}) at (${x}, ${y})`,
        )
        continue
      }

      if (move.kind !== 'cut') continue
      for (let i = 0; i <= subSamples; i += 1) {
        const t = i / subSamples
        const x = move.from.x + (move.to.x - move.from.x) * t
        const y = move.from.y + (move.to.y - move.from.y) * t
        const z = move.from.z + (move.to.z - move.from.z) * t
        const rawFinal = finalCutZ(x, y)
        const clampedFinal = minCutZAtPoint ? Math.max(rawFinal, minCutZAtPoint({ x, y })) : rawFinal
        const prevZ = prevZAt(x, y)
        assert(
          z >= clampedFinal - 0.02,
          `${label} layer ${layer.layerIndex}: cut gouged finalCutZ (${z} < ${clampedFinal}) at (${x.toFixed(3)}, ${y.toFixed(3)})`,
        )
        assert(
          prevZ - z <= effectiveMaxStepdown + 1e-4,
          `${label} layer ${layer.layerIndex}: cut exceeded stepdown (${(prevZ - z).toFixed(5)} > ${effectiveMaxStepdown}) at (${x.toFixed(3)}, ${y.toFixed(3)})`,
        )
      }
    }
  }
}

function testZeroKnobEffectiveMaxStepdown(): void {
  const tapered = makeTaperedBallTool({ diameter: 6.35, tipRadius: 0.79375, cuttingLength: 12.7 })
  // Explicit positive operation.stepdown wins
  assertClose(
    resolveEffectiveMaxStepdown({ stepdown: 1.25 } as Pick<Operation, 'stepdown'>, tapered),
    1.25,
    1e-9,
    'explicit positive stepdown',
  )
  // Zero/missing stepdown falls back to min(cuttingLength, 3 * tipRadius)
  assertClose(
    resolveEffectiveMaxStepdown({ stepdown: 0 } as Pick<Operation, 'stepdown'>, tapered),
    3 * 0.79375,
    1e-9,
    'zero stepdown falls back to 3 * tipRadius (not 3 * shankRadius)',
  )
  // Short cuttingLength caps stepdown below 3 * tipRadius
  const shortFlute = makeTaperedBallTool({ diameter: 6.35, tipRadius: 0.79375, cuttingLength: 1.6 })
  assertClose(
    resolveEffectiveMaxStepdown({ stepdown: 0 } as Pick<Operation, 'stepdown'>, shortFlute),
    1.6,
    1e-9,
    'short cuttingLength caps effectiveMaxStepdown',
  )
  // Standard ball endmill without cuttingLength
  const ball = makeBallTool(1.5, undefined)
  assertClose(
    resolveEffectiveMaxStepdown({ stepdown: -1 } as Pick<Operation, 'stepdown'>, ball),
    4.5,
    1e-9,
    'ball endmill fallback 3 * radius',
  )

  // Direct planner verification (for [S2a] SurfaceRest3DPlan integration)
  const stockMap = buildGridStockMap(0, 0, 20, 20, 0.5, () => 10.0)
  const planned = planSurfaceRest3dPeel({
    stockMap,
    finalCutZ: () => 5.73, // 4.27 mm residual
    tool: tapered,
    operation: { stepdown: 0 },
    spacing: 0.3,
    regions: [rectLoop(1, 1, 9, 9)],
  })
  assertClose(planned.maxResidualDepth, 4.27, 1e-6, 'plan maxResidualDepth')
  assertClose(planned.effectiveMaxStepdown, 2.38125, 1e-6, 'plan effectiveMaxStepdown')
  assert(planned.peelPassCount === 2, `plan peelPassCount expected 2, got ${planned.peelPassCount}`)
  assert(planned.layers.length === 1, `plan layers expected 1, got ${planned.layers.length}`)
}

function testDeepUnroughedPlugsOnlayScales(): void {
  const tool = makeTaperedBallTool()
  const cellSize = 0.25
  const region = [rectLoop(2, 2, 18, 18)]

  // Case A: ONLAY_01.stl 4.27 mm deep inner-curl plug with zero-knob stepdown (2.38125 mm -> K = 2)
  const stockMap01 = buildGridStockMap(0, 0, 80, 80, cellSize, () => 10.0)
  const finalCutZ01 = (x: number, y: number): number => {
    const r = Math.hypot(x - 10, y - 10)
    if (r <= 4.0) {
      // Smooth deep curl reaching 4.27 mm residual at center
      const t = 1 - r / 4.0
      return 10.0 - 4.27 * t
    }
    return 10.0
  }

  const res01Auto = generateSurfaceRest3dPeelMoves({
    stockMap: stockMap01,
    finalCutZ: finalCutZ01,
    tool,
    operation: { stepdown: 0 },
    spacing: 0.3,
    regions: region,
    safeZ: 15,
  })
  assertClose(res01Auto.plan.effectiveMaxStepdown, 2.38125, 1e-6, 'ONLAY_01 auto stepdown')
  assert(res01Auto.plan.maxResidualDepth > 4.2 && res01Auto.plan.maxResidualDepth <= 4.27 + 1e-6,
    `ONLAY_01 localized maxResidual expected ~4.27, got ${res01Auto.plan.maxResidualDepth}`)
  assert(
    res01Auto.plan.peelPassCount === Math.ceil(res01Auto.plan.maxResidualDepth / 2.38125),
    `ONLAY_01 auto K expected 2, got ${res01Auto.plan.peelPassCount}`,
  )
  assert(res01Auto.layers.length === 2, `expected 2 emitted layers (1 peel + 1 final), got ${res01Auto.layers.length}`)
  assertEveryMoveRespectsStepdownAndNoGouge({
    layers: res01Auto.layers,
    stockMap: stockMap01,
    finalCutZ: finalCutZ01,
    effectiveMaxStepdown: res01Auto.plan.effectiveMaxStepdown,
    label: 'ONLAY_01 auto',
  })

  // Case B: ONLAY_01.stl 4.27 mm plug with explicit 1.2 mm stepdown -> K = ceil(4.27 / 1.2) = 4
  const res01Multi = generateSurfaceRest3dPeelMoves({
    stockMap: stockMap01,
    finalCutZ: finalCutZ01,
    tool,
    operation: { stepdown: 1.2 },
    spacing: 0.3,
    regions: region,
    safeZ: 15,
  })
  assert(res01Multi.plan.peelPassCount === 4, `ONLAY_01 1.2mm K expected 4, got ${res01Multi.plan.peelPassCount}`)
  assert(res01Multi.layers.length === 4, `expected 4 total layers, got ${res01Multi.layers.length}`)
  assertEveryMoveRespectsStepdownAndNoGouge({
    layers: res01Multi.layers,
    stockMap: stockMap01,
    finalCutZ: finalCutZ01,
    effectiveMaxStepdown: 1.2,
    label: 'ONLAY_01 1.2mm',
  })

  // Case C: ONLAY_02.stl 4.08 mm plug with 1.5 mm stepdown -> K = ceil(4.08 / 1.5) = 3
  const stockMap02 = buildGridStockMap(0, 0, 80, 80, cellSize, () => 10.0)
  const finalCutZ02 = (x: number, y: number): number => {
    const r = Math.hypot(x - 10, y - 10)
    return r <= 3.5 ? 10.0 - 4.08 : 10.0
  }
  const res02 = generateSurfaceRest3dPeelMoves({
    stockMap: stockMap02,
    finalCutZ: finalCutZ02,
    tool,
    operation: { stepdown: 1.5 },
    spacing: 0.3,
    regions: region,
    safeZ: 15,
  })
  assert(res02.plan.peelPassCount === 3, `ONLAY_02 1.5mm K expected 3, got ${res02.plan.peelPassCount}`)
  assertEveryMoveRespectsStepdownAndNoGouge({
    layers: res02.layers,
    stockMap: stockMap02,
    finalCutZ: finalCutZ02,
    effectiveMaxStepdown: 1.5,
    label: 'ONLAY_02 1.5mm',
  })

  // Verify the deepest peel + final pass reaches the 4.08 mm plug bottom (Z = 5.92)
  const finalCuts = res02.layers[res02.layers.length - 1].moves.filter((m) => m.kind === 'cut')
  const minFinalZ = Math.min(...finalCuts.map((m) => Math.min(m.from.z, m.to.z)))
  assertClose(minFinalZ, 10.0 - 4.08, 1e-4, 'ONLAY_02 final pass reaches plug bottom')
}

function testAirSkippingAndPreviousLayerSkip(): void {
  const tool = makeTaperedBallTool()
  const stockMap = buildGridStockMap(0, 0, 100, 60, 0.25, () => 10.0)
  // Four zones inside [1..28] x [1..14]:
  // - x < 8: already roughed air plateau (residual = 5e-5 < 1e-4) -> 0 peel passes
  // - 8 <= x < 14: shallow slope (residual = 0.8 <= 1.5 stepdown) -> 0 peel passes (cut in single final pass)
  // - 14 <= x < 20: medium plug (residual = 2.2 in (1.5, 3.0]) -> cut on layer 1, air on layer 2
  // - x >= 20: deep 4.27 mm plug -> cut on layers 1, 2, 3
  const finalCutZ = (x: number, _y: number): number => {
    void _y
    if (x < 8) return 10.0 - 5e-5
    if (x < 14) return 10.0 - 0.8
    if (x < 20) return 10.0 - 2.2
    return 10.0 - 4.27
  }
  const regions = [rectLoop(1, 1, 28, 14)]

  assert(isPeelAirPoint(10.0 - 5e-5, 10.0), 'residual 5e-5 must be skipped as air')
  assert(isPeelAirPoint(10.0 - PEEL_AIR_SKIP_EPSILON, 10.0), 'boundary z_peel == stockZ - 1e-4 must be air')
  assert(!isPeelAirPoint(10.0 - 0.01, 10.0), '0.01 mm residual must not be air')

  const res = generateSurfaceRest3dPeelMoves({
    stockMap,
    finalCutZ,
    tool,
    operation: { stepdown: 1.5 },
    spacing: 0.4,
    regions,
    safeZ: 15,
    includeFinalPass: false,
  })
  assert(res.plan.peelPassCount === 3, `expected K=3, got ${res.plan.peelPassCount}`)
  assert(res.layers.length === 2, `expected 2 peel layers with includeFinalPass=false, got ${res.layers.length}`)

  const layer1Cuts = res.layers[0].moves.filter((m) => m.kind === 'cut')
  const layer2Cuts = res.layers[1].moves.filter((m) => m.kind === 'cut')
  assert(layer1Cuts.length > 0, 'expected cuts on layer 1 over medium+deep plugs')
  assert(
    layer1Cuts.every((m) => m.from.x >= 14 - 1e-4 && m.to.x >= 14 - 1e-4),
    'layer 1 must skip already-roughed air zone x<8 and shallow zone [8, 14) within 1*stepdown',
  )
  assert(
    layer1Cuts.some((m) => m.from.x < 19.5 || m.to.x < 19.5),
    'layer 1 should peel medium plug [14, 20)',
  )
  assert(
    layer2Cuts.every((m) => m.from.x >= 20 - 1e-4 && m.to.x >= 20 - 1e-4),
    'layer 2 must skip medium plug [14, 20) already within final stepdown of layer 1 depth',
  )
}

function testSemiFinishSpacingAndStepdownStagger(): void {
  const tool = makeTaperedBallTool()
  const stockMap = buildGridStockMap(0, 0, 100, 100, 0.25, () => 10.0)
  const finalCutZ = (): number => 10.0 - 4.27
  const regions = [rectLoop(2, 2, 22, 22)]

  // Case 1: 0.5 * stepdown < 1.5 * spacing -> literal 0.5 * stepdown stagger
  const detailSpacing = 0.8 // peelSpacing = 1.2
  const stepdown = 1.0 // 0.5 * stepdown = 0.5 < 1.2, K = ceil(4.27 / 1.0) = 5
  for (const angleDeg of [0, 37]) {
    const res = generateSurfaceRest3dPeelMoves({
      stockMap,
      finalCutZ,
      tool,
      operation: { stepdown },
      spacing: detailSpacing,
      regions,
      safeZ: 15,
      angleDeg,
    })
    assert(res.plan.peelPassCount === 5, 'expected K=5')
    assertClose(res.layers[0].spacing, 1.5 * detailSpacing, 1e-9, 'layer 1 spacing is 1.5x')
    assertClose(res.layers[0].staggerOffset, 0.5 * stepdown, 1e-9, 'layer 1 stagger is 0.5 * stepdown')
    assertClose(res.layers[1].staggerOffset, 0, 1e-9, 'layer 2 stagger is 0')
    assertClose(res.layers[2].staggerOffset, 0.5 * stepdown, 1e-9, 'layer 3 stagger is 0.5 * stepdown')

    const lines1 = extractDistinctRotatedLines(res.layers[0].moves, angleDeg)
    const lines2 = extractDistinctRotatedLines(res.layers[1].moves, angleDeg)
    const linesFinal = extractDistinctRotatedLines(res.layers[4].moves, angleDeg)

    assert(lines1.length >= 10 && lines2.length >= 10, 'expected >= 10 scanlines per peel layer')
    for (let i = 1; i < lines1.length; i += 1) {
      assertClose(lines1[i] - lines1[i - 1], 1.5 * detailSpacing, 1e-6, `layer 1 pitch (angle=${angleDeg})`)
    }
    for (let i = 1; i < linesFinal.length; i += 1) {
      assertClose(linesFinal[i] - linesFinal[i - 1], detailSpacing, 1e-6, `final pitch (angle=${angleDeg})`)
    }
    // Every scanline on odd layer 1 is staggered from even layer 2 by 0.5 * stepdown (mod peelSpacing)
    const expectedShift = computePeelStaggerOffset(1, stepdown, 1.5 * detailSpacing)
    for (const y1 of lines1) {
      const minDelta = Math.min(...lines2.map((y2) => Math.abs(y1 - y2)))
      assert(minDelta > 0.1, `layer 1 and layer 2 scanlines must be staggered (angle=${angleDeg})`)
      assertClose(
        Math.abs(((lines1[0] - lines2[0]) % (1.5 * detailSpacing) + 1.5 * detailSpacing) % (1.5 * detailSpacing)),
        expectedShift,
        1e-5,
        `measured stagger shift between layers 1 & 2 (angle=${angleDeg})`,
      )
    }
  }

  // Case 2: 0.5 * stepdown > peelSpacing and exact-multiple fallback keep non-zero stagger
  const wrappedShift = computePeelStaggerOffset(1, 2.38125, 0.45)
  assertClose(wrappedShift, (0.5 * 2.38125) % 0.45, 1e-9, 'wrapped stagger offset')
  assert(wrappedShift > 0 && wrappedShift < 0.45, 'wrapped stagger strictly inside (0, peelSpacing)')
  const exactMultipleFallback = computePeelStaggerOffset(1, 1.8, 0.45)
  assertClose(exactMultipleFallback, 0.225, 1e-9, 'exact-multiple stagger falls back to 0.5 * peelSpacing')
}

function testZeroPeelSinglePassWhenResidualWithinStepdown(): void {
  const tool = makeTaperedBallTool()
  const stockMap = buildGridStockMap(0, 0, 60, 60, 0.25, () => 10.0)
  const stepdown = 2.38125 // zero-knob 3 * 0.79375
  const regions = [rectLoop(2, 2, 12, 12)]

  // Exact equality: maxResidual === effectiveMaxStepdown
  const exactRes = generateSurfaceRest3dPeelMoves({
    stockMap,
    finalCutZ: () => 10.0 - stepdown,
    tool,
    operation: { stepdown: 0 },
    spacing: 0.4,
    regions,
    safeZ: 15,
  })
  assert(exactRes.plan.peelPassCount === 1, `expected K=1 at exact boundary, got ${exactRes.plan.peelPassCount}`)
  assert(exactRes.plan.layers.length === 0, 'expected 0 intermediate peel layers at exact boundary')
  assert(exactRes.layers.length === 1 && exactRes.layers[0].isFinalPass, 'expected only single final pass')
  assertEveryMoveRespectsStepdownAndNoGouge({
    layers: exactRes.layers,
    stockMap,
    finalCutZ: () => 10.0 - stepdown,
    effectiveMaxStepdown: stepdown,
    label: 'zero-peel exact boundary',
  })

  // Strictly below: maxResidual = 1.1 < stepdown -> includeFinalPass=false emits 0 moves
  const underNoFinal = generateSurfaceRest3dPeelMoves({
    stockMap,
    finalCutZ: () => 10.0 - 1.1,
    tool,
    operation: { stepdown: 0 },
    spacing: 0.4,
    regions,
    safeZ: 15,
    includeFinalPass: false,
  })
  assert(underNoFinal.plan.peelPassCount === 1, 'expected K=1 when residual < stepdown')
  assert(underNoFinal.moves.length === 0, 'expected 0 peel moves when includeFinalPass=false and K=1')
}

function testHoleRegionStepWallAndTabClamp(): void {
  const tool = makeTaperedBallTool()
  const stockMap = buildGridStockMap(0, 0, 80, 80, 0.25, () => 10.0)
  const outer = rectLoop(2, 2, 18, 18)
  const hole = rectLoop(8, 8, 12, 12).reverse()
  const regions = [outer, hole]

  // Steep step inside outer region + tab clamp at x in [14, 16]
  const finalCutZ = (x: number): number => (x >= 6 ? 10.0 - 4.08 : 10.0 - 0.5)
  const minCutZAtPoint = (pt: Point): number => (pt.x >= 14 && pt.x <= 16 && pt.y >= 6 && pt.y <= 14 ? 8.5 : -Infinity)

  const res = generateSurfaceRest3dPeelMoves({
    stockMap,
    finalCutZ,
    tool,
    operation: { stepdown: 1.5 },
    spacing: 0.4,
    regions,
    safeZ: 15,
    minCutZAtPoint,
  })

  assert(res.plan.peelPassCount === 3, `expected K=3, got ${res.plan.peelPassCount}`)
  // No cut move may cut through the excluded island [8.1, 11.9] x [8.1, 11.9]
  for (const move of res.moves) {
    if (move.kind !== 'cut') continue
    const mx = 0.5 * (move.from.x + move.to.x)
    const my = 0.5 * (move.from.y + move.to.y)
    const inHole = mx > 8.1 && mx < 11.9 && my > 8.1 && my < 11.9
    assert(!inHole, `cut move crossed excluded hole at (${mx.toFixed(2)}, ${my.toFixed(2)})`)
  }

  assertEveryMoveRespectsStepdownAndNoGouge({
    layers: res.layers,
    stockMap,
    finalCutZ,
    effectiveMaxStepdown: 1.5,
    minCutZAtPoint,
    label: 'hole + cliff + tab clamp',
  })
}

type StlVertex = readonly [number, number, number]

function pushStlTri(lines: string[], a: StlVertex, b: StlVertex, c: StlVertex): void {
  lines.push('  facet normal 0 0 0', '    outer loop')
  lines.push(`      vertex ${a[0]} ${a[1]} ${a[2]}`)
  lines.push(`      vertex ${b[0]} ${b[1]} ${b[2]}`)
  lines.push(`      vertex ${c[0]} ${c[1]} ${c[2]}`)
  lines.push('    endloop', '  endfacet')
}

/**
 * Watertight manifold relief block [0..28] x [0..28], Z = 0..10,
 * with a steep deep unroughed pocket in X=[11.5..16.5], Y=[11.5..16.5] dropping to Z=5.73
 * (4.27 mm deep). A 1/4" ball (R=3.175) bridges the 5 mm pocket and only drops ~0.78 mm,
 * leaving ~3.49 mm residual for the 1/16" 5° tapered ball rest pass to peel progressively.
 */
function deepPocketReliefStl(): string {
  const lines: string[] = []
  const xs = [0, 11.2, 12.2, 15.8, 16.8, 28]
  const ys = [0, 11.2, 12.2, 15.8, 16.8, 28]
  const zTop = 10.0
  const zPocket = 5.73
  const zBot = 0.0

  const topZ = (ix: number, iy: number): number =>
    ix >= 2 && ix <= 3 && iy >= 2 && iy <= 3 ? zPocket : zTop

  for (let iy = 0; iy < ys.length - 1; iy += 1) {
    for (let ix = 0; ix < xs.length - 1; ix += 1) {
      pushStlTri(lines, [xs[ix], ys[iy], topZ(ix, iy)], [xs[ix + 1], ys[iy], topZ(ix + 1, iy)], [xs[ix + 1], ys[iy + 1], topZ(ix + 1, iy + 1)])
      pushStlTri(lines, [xs[ix], ys[iy], topZ(ix, iy)], [xs[ix + 1], ys[iy + 1], topZ(ix + 1, iy + 1)], [xs[ix], ys[iy + 1], topZ(ix, iy + 1)])
      pushStlTri(lines, [xs[ix], ys[iy], zBot], [xs[ix + 1], ys[iy + 1], zBot], [xs[ix + 1], ys[iy], zBot])
      pushStlTri(lines, [xs[ix], ys[iy], zBot], [xs[ix], ys[iy + 1], zBot], [xs[ix + 1], ys[iy + 1], zBot])
    }
  }
  for (let ix = 0; ix < xs.length - 1; ix += 1) {
    pushStlTri(lines, [xs[ix], ys[0], zBot], [xs[ix + 1], ys[0], zBot], [xs[ix + 1], ys[0], topZ(ix + 1, 0)])
    pushStlTri(lines, [xs[ix], ys[0], zBot], [xs[ix + 1], ys[0], topZ(ix + 1, 0)], [xs[ix], ys[0], topZ(ix, 0)])
    const iyBack = ys.length - 1
    pushStlTri(lines, [xs[ix + 1], ys[iyBack], zBot], [xs[ix], ys[iyBack], zBot], [xs[ix], ys[iyBack], topZ(ix, iyBack)])
    pushStlTri(lines, [xs[ix + 1], ys[iyBack], zBot], [xs[ix], ys[iyBack], topZ(ix, iyBack)], [xs[ix + 1], ys[iyBack], topZ(ix + 1, iyBack)])
  }
  for (let iy = 0; iy < ys.length - 1; iy += 1) {
    pushStlTri(lines, [xs[0], ys[iy + 1], zBot], [xs[0], ys[iy], zBot], [xs[0], ys[iy], topZ(0, iy)])
    pushStlTri(lines, [xs[0], ys[iy + 1], zBot], [xs[0], ys[iy], topZ(0, iy)], [xs[0], ys[iy + 1], topZ(0, iy + 1)])
    const ixRight = xs.length - 1
    pushStlTri(lines, [xs[ixRight], ys[iy], zBot], [xs[ixRight], ys[iy + 1], zBot], [xs[ixRight], ys[iy + 1], topZ(ixRight, iy + 1)])
    pushStlTri(lines, [xs[ixRight], ys[iy], zBot], [xs[ixRight], ys[iy + 1], topZ(ixRight, iy + 1)], [xs[ixRight], ys[iy], topZ(ixRight, iy)])
  }

  const stl = ['solid deep_pocket_relief', ...lines, 'endsolid deep_pocket_relief'].join('\n')
  return `data:model/stl;base64,${Buffer.from(stl, 'utf8').toString('base64')}`
}

function testPlanSurfaceRest3dPeelPassCount(): void {
  const base = newProject('Rest3dPeelPlan', 'mm')
  const tool = normalizeToolForProject({
    ...defaultTool('mm', 1),
    type: 'tapered_ball_endmill',
    diameter: 6.35,
    tipRadius: 0.79375,
    taperAngle: 5,
    cuttingLength: 12.7,
  }, base)
  const heightMap = buildHeightMap(
    new Float32Array([0, 0, 0, 20, 0, 0, 20, 20, 0, 0, 20, 0]),
    new Uint32Array([0, 1, 2, 0, 2, 3]),
    { minX: 0, maxX: 20, minY: 0, maxY: 20 },
    0.5,
  )
  const stockMap = createSurfaceStockMap({
    width: heightMap.width,
    height: heightMap.height,
    minX: heightMap.originX,
    minY: heightMap.originY,
    cellSize: heightMap.cellSize,
    initialStockZ: 10.0,
  })
  const domain = [[{ X: 0, Y: 0 }, { X: 200000, Y: 0 }, { X: 200000, Y: 200000 }, { X: 0, Y: 200000 }]]
  const finalCutZAt = (x: number, y: number): number =>
    x >= 6 && x <= 14 && y >= 6 && y <= 14 ? 5.73 : 10.0

  // Zero-knob stepdown: 3 * 0.79375 = 2.38125; residual 4.27 -> ceil(4.27 / 2.38125) = 2
  const opZeroKnob: Operation = {
    ...defaultOperationForTarget(base, 'finish_surface', 'finish', { source: 'stock' }, 0),
    pocketPattern: 'constant_scallop',
    stepdown: 0,
    stepover: 0.2,
    finishScallopHeight: 0.01,
  }
  const zeroKnobPlan = planSurfaceRest3d({
    heightMap,
    stockMap,
    detailTool: tool,
    prevToolTipRadius: 3.175,
    operation: opZeroKnob,
    units: 'mm',
    machinableDomain: domain,
    finalCutZAt,
  })
  assertClose(zeroKnobPlan.maxResidualDepth, 4.27, 1e-4, 'planSurfaceRest3d maxResidualDepth')
  assert(zeroKnobPlan.peelPassCount === 2, `expected peelPassCount=2 for zero-knob, got ${zeroKnobPlan.peelPassCount}`)

  // Explicit 1.2 mm stepdown: ceil(4.27 / 1.2) = 4
  const explicitPlan = planSurfaceRest3d({
    heightMap,
    stockMap,
    detailTool: tool,
    prevToolTipRadius: 3.175,
    operation: { ...opZeroKnob, stepdown: 1.2 },
    units: 'mm',
    machinableDomain: domain,
    finalCutZAt,
  })
  assert(explicitPlan.peelPassCount === 4, `expected peelPassCount=4 for 1.2mm stepdown, got ${explicitPlan.peelPassCount}`)

  // Shallow residual <= stepdown: peelPassCount=1
  const shallowPlan = planSurfaceRest3d({
    heightMap,
    stockMap,
    detailTool: tool,
    prevToolTipRadius: 3.175,
    operation: { ...opZeroKnob, stepdown: 1.5 },
    units: 'mm',
    machinableDomain: domain,
    finalCutZAt: (x, y) => (x >= 6 && x <= 14 && y >= 6 && y <= 14 ? 8.8 : 10.0),
  })
  assert(shallowPlan.peelPassCount === 1, `expected peelPassCount=1 when residual <= stepdown, got ${shallowPlan.peelPassCount}`)
}

async function testEndToEndFinishSurfaceRestDeepPocketPeeling(): Promise<void> {
  const base = newProject('EndToEnd Deep Pocket Peel', 'mm')
  const ballQuarter: Tool = {
    ...defaultTool('mm', 1),
    id: 'ball-quarter',
    name: '1/4" Ball',
    type: 'ball_endmill',
    diameter: 6.35,
    maxCutDepth: 20,
    defaultStepdown: 1.5,
    defaultStepover: 0.25,
  }
  const taperedSixteenth: Tool = {
    ...defaultTool('mm', 2),
    id: 'tapered-sixteenth',
    name: '1/16" 5deg Tapered Ball',
    type: 'tapered_ball_endmill',
    diameter: 6.35,
    tipRadius: 0.79375,
    taperAngle: 5,
    cuttingLength: 15,
    maxCutDepth: 20,
    defaultStepdown: 1.2,
    defaultStepover: 0.2,
  }
  const modelId = 'deep-pocket-model'
  const modelFeature: SketchFeature = {
    id: modelId,
    name: 'Deep Pocket Block',
    kind: 'stl',
    folderId: null,
    operation: 'model',
    z_top: 10,
    z_bottom: 0,
    visible: true,
    locked: false,
    sketch: {
      profile: rectProfile(0, 0, 28, 28),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
    stl: {
      format: 'stl',
      fileData: deepPocketReliefStl(),
      scale: 1,
      axisSwap: 'none',
      silhouettePaths: [[
        { x: 0, y: 0 },
        { x: 28, y: 0 },
        { x: 28, y: 28 },
        { x: 0, y: 28 },
      ]],
    },
  }
  const project = projectWithFeatures({
    ...base,
    stock: { ...base.stock, shape: 'block', profile: rectProfile(0, 0, 28, 28), thickness: 10 },
    tools: [ballQuarter, taperedSixteenth],
  }, [modelFeature])

  const target = { source: 'features' as const, featureIds: [modelId] }
  const rootFinish: Operation = {
    ...defaultOperationForTarget(project, 'finish_surface', 'finish', target, 0),
    id: 'op-root',
    name: '1/4 Ball Root',
    toolRef: ballQuarter.id,
    pocketPattern: 'parallel',
    pocketAngle: 0,
    stepover: 0.12,
    finishScallopHeight: undefined,
    stockToLeaveAxial: 0,
    stockToLeaveRadial: 0,
  }
  const restStepdown = 1.2
  const restParallel: Operation = {
    ...defaultOperationForTarget(project, 'finish_surface', 'finish', target, 1),
    id: 'op-rest-parallel',
    name: '1/16 Tapered Rest Peel',
    toolRef: taperedSixteenth.id,
    pocketPattern: 'parallel',
    pocketAngle: 0,
    stepdown: restStepdown,
    stepover: 0.2,
    finishScallopHeight: undefined,
    stockToLeaveAxial: 0,
    stockToLeaveRadial: 0,
    debugToolpath: true,
    chainLink: { rootId: rootFinish.id, role: 'rest' },
  }

  const fullProject: Project = { ...project, operations: [rootFinish, restParallel] }
  const rootRes = computeOperationToolpath(fullProject, rootFinish)?.result
  assert(rootRes !== undefined, 'expected root finish result')
  const restComputed = computeOperationToolpath(fullProject, restParallel)?.result
  assert(restComputed !== undefined, 'expected computed rest result')

  // Also verify direct generateFinishSurfaceToolpath emits progressive peel passes + final pass.
  const normBall = normalizeToolForProject(ballQuarter, fullProject)
  const normTapered = normalizeToolForProject(taperedSixteenth, fullProject)
  const directRest = generateFinishSurfaceToolpath(fullProject, restParallel, {
    priorPasses: [{ tool: normBall, moves: rootRes.moves }],
    previousPass: { operation: rootFinish, tool: normBall },
  })

  // Must emit peel layer tags BEFORE the final full-detail pass (which starts after the peel retract).
  const peelLayerMoves = directRest.moves.filter((m) => m.source?.startsWith('rest3dPeel:layer_'))
  assert(peelLayerMoves.length > 0, 'expected progressive peel layer moves before final detail pass')
  const lastPeelCutIdx = directRest.moves.reduce(
    (last, m, idx) => (m.kind === 'cut' && m.source?.startsWith('rest3dPeel:layer_') ? idx : last),
    -1,
  )
  assert(lastPeelCutIdx >= 0, 'expected peel cut moves')
  const finalPassMoves = directRest.moves.slice(lastPeelCutIdx + 1)
  const finalPassCuts = finalPassMoves.filter((m) => m.kind === 'cut')
  assert(
    finalPassCuts.length > 0 && finalPassCuts.every((m) => !m.source?.startsWith('rest3dPeel:')),
    'final detail pass cuts must follow all peel layers',
  )
  const layer1LastIdx = directRest.moves.reduce(
    (last, m, idx) => (m.source === 'rest3dPeel:layer_1' ? idx : last),
    -1,
  )
  const layer2FirstIdx = directRest.moves.findIndex((m) => m.source === 'rest3dPeel:layer_2')
  assert(
    layer1LastIdx >= 0 && layer2FirstIdx > layer1LastIdx,
    `peel layer 1 must complete before peel layer 2 (${layer1LastIdx} < ${layer2FirstIdx})`,
  )

  // Verify peel layer stepLevels were merged into ToolpathResult.stepLevels and descending.
  assert(directRest.stepLevels.some((z) => z > 6.5 && z < 9.5), 'stepLevels must include intermediate peel Z levels')
  for (let i = 1; i < directRest.stepLevels.length; i += 1) {
    assert(directRest.stepLevels[i - 1] >= directRest.stepLevels[i], 'stepLevels must be sorted descending')
  }

  // Verify every peel layer and the final detail pass respect <= restStepdown per layer
  // at every cut point (x, y) against the stock map left by the root finish.
  const { resolveFinishModelSurface } = await import('./finishModelSurface')
  const { splitFeatureTargets } = await import('./regions')
  const resolvedModels = splitFeatureTargets(fullProject, [modelId]).machiningFeatures
  const surface = resolveFinishModelSurface(fullProject, resolvedModels)!
  const bbox = computeXYBounds(surface.mesh.positions)
  const stockCheckMap = buildSurfaceInProcessStockMap({
    heightMap: buildHeightMap(surface.mesh.positions, surface.mesh.index, bbox, 0.1),
    initialStockZ: 10.0,
    passes: [{ tool: normBall, moves: rootRes.moves }],
  })

  const peelLayersByIndex = new Map<number, ToolpathMove[]>()
  for (const move of directRest.moves) {
    if (move.kind !== 'cut' || !move.source?.startsWith('rest3dPeel:layer_')) continue
    const idx = Number(move.source.slice('rest3dPeel:layer_'.length))
    const list = peelLayersByIndex.get(idx) ?? []
    list.push(move)
    peelLayersByIndex.set(idx, list)
  }
  assert(peelLayersByIndex.size >= 2, `expected >= 2 peel layers, got ${peelLayersByIndex.size}`)

  const sortedLayerIndices = [...peelLayersByIndex.keys()].sort((a, b) => a - b)
  let prevLayerMinZ = Infinity
  for (const k of sortedLayerIndices) {
    const moves = peelLayersByIndex.get(k)!
    let layerMinZ = Infinity
    for (const move of moves) {
      for (const pt of [move.from, move.to]) {
        const standingBefore = Math.max(5.73, stockCheckMap.sampleStockZ(pt.x, pt.y) - (k - 1) * restStepdown)
        assert(
          standingBefore - pt.z <= restStepdown + 0.05,
          `peel layer ${k} exceeded stepdown at (${pt.x.toFixed(2)}, ${pt.y.toFixed(2)}): ${standingBefore} - ${pt.z} > ${restStepdown}`,
        )
        assert(pt.z >= 5.73 - 1e-4, `peel layer ${k} gouged below pocket floor: ${pt.z}`)
        if (pt.z < layerMinZ) layerMinZ = pt.z
      }
    }
    assert(layerMinZ < prevLayerMinZ, `layer ${k} must step deeper than previous layer`)
    prevLayerMinZ = layerMinZ
  }
  assert(prevLayerMinZ < Infinity, 'expected peel layers')

  const maxPeelK = sortedLayerIndices[sortedLayerIndices.length - 1]
  let finalMinZ = Infinity
  for (const move of finalPassCuts) {
    for (const pt of [move.from, move.to]) {
      const standingBefore = Math.max(5.73, stockCheckMap.sampleStockZ(pt.x, pt.y) - maxPeelK * restStepdown)
      assert(
        standingBefore - pt.z <= restStepdown + 0.05,
        `final pass exceeded stepdown at (${pt.x.toFixed(2)}, ${pt.y.toFixed(2)}): ${standingBefore} - ${pt.z} > ${restStepdown}`,
      )
      if (pt.z < finalMinZ) finalMinZ = pt.z
    }
  }
  assertClose(finalMinZ, 5.73, 0.05, 'final detail pass reaches pocket bottom')

  // Verify computeOperationToolpath (optimized stream) passes verifyAgainstModel with zero gouges.
  const toItem = (op: Operation, toolpath: ToolpathResult, tool: NormalizedTool): SimulationReplayItem => ({
    operationId: op.id,
    operationName: op.name,
    toolRef: op.toolRef,
    toolType: tool.type,
    toolRadius: tool.radius,
    vBitAngle: tool.vBitAngle,
    taperedBall: tool.taperedBall ?? undefined,
    toolpath,
  })
  const verified = await verifyAgainstModel({
    project: fullProject,
    setup: fullProject.setups[0],
    items: [toItem(rootFinish, rootRes, normBall), toItem(restParallel, restComputed, normTapered)],
    detailCells: 180,
  })
  assert(verified.status === 'verified', `expected verified status, got ${verified.status}`)
  assert(verified.summary.gougeCells === 0, `expected 0 gougeCells, got ${verified.summary.gougeCells}`)

  // Zero-knob constant_scallop (stepdown=0 -> 3 * tipRadius = 2.38125) also peels automatically.
  const restZeroKnob: Operation = {
    ...restParallel,
    id: 'op-rest-zero-knob',
    pocketPattern: 'constant_scallop',
    stepdown: 0,
    finishScallopHeight: 0.015,
  }
  const zeroKnobProject: Project = { ...project, operations: [rootFinish, restZeroKnob] }
  const zeroKnobRes = computeOperationToolpath(zeroKnobProject, restZeroKnob)?.result
  assert(zeroKnobRes !== undefined, 'expected zero-knob rest result')
  assert(
    zeroKnobRes.moves.some((m) => m.kind === 'cut' && m.source === 'rest3dPeel:layer_1'),
    'zero-knob constant_scallop rest pass must emit peel layer 1 over 4.27 mm deep pocket',
  )

  // Verify holding tab clamp keeps peel moves safe above tab.z_top.
  const tabbedProject: Project = {
    ...fullProject,
    tabs: [{
      id: 'tab-pocket',
      name: 'Pocket Tab',
      x: 13.5,
      y: 13.5,
      w: 1,
      h: 1,
      z_top: 7.2,
      z_bottom: 0,
      visible: true,
    }],
  }
  const tabbedRes = generateFinishSurfaceToolpath(tabbedProject, restParallel, {
    priorPasses: [{ tool: normBall, moves: rootRes.moves }],
    previousPass: { operation: rootFinish, tool: normBall },
  })
  assert(
    tabbedRes.moves.some((m) => m.kind === 'cut' && m.source?.startsWith('rest3dPeel:layer_')),
    'expected peel moves in tabbed project',
  )
  for (const move of tabbedRes.moves) {
    if (move.kind !== 'cut' && move.kind !== 'plunge') continue
    const mx = 0.5 * (move.from.x + move.to.x)
    const my = 0.5 * (move.from.y + move.to.y)
    if (Math.abs(mx - 14) <= 1.2 && Math.abs(my - 14) <= 1.2) {
      assert(
        move.from.z >= 7.2 - 1e-4 && move.to.z >= 7.2 - 1e-4,
        `peel/finish move violated tab z_top=7.2 at (${mx.toFixed(2)}, ${my.toFixed(2)}): ${move.from.z} -> ${move.to.z}`,
      )
    }
  }

  // Verify containingAddFeatures (retainedMaterial) clamp keeps peel moves >= plate z_top=7.5.
  const basePlate: SketchFeature = {
    id: 'base-plate',
    name: 'Containing Base Plate',
    kind: 'rect',
    folderId: null,
    operation: 'add',
    z_top: 7.5,
    z_bottom: 0,
    visible: true,
    locked: false,
    sketch: {
      profile: rectProfile(-2, -2, 32, 32),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
  }
  const plateProject = projectWithFeatures({
    ...base,
    stock: { ...base.stock, shape: 'block', profile: rectProfile(0, 0, 28, 28), thickness: 10 },
    tools: [ballQuarter, taperedSixteenth],
    operations: [rootFinish, restParallel],
  }, [basePlate, modelFeature])
  const plateRestRes = generateFinishSurfaceToolpath(plateProject, restParallel, {
    priorPasses: [{ tool: normBall, moves: rootRes.moves }],
    previousPass: { operation: rootFinish, tool: normBall },
  })
  assert(
    plateRestRes.moves.some((m) => m.kind === 'cut' && m.source?.startsWith('rest3dPeel:layer_')),
    'expected peel moves above containing base plate',
  )
  for (const move of plateRestRes.moves) {
    if (move.kind !== 'cut' && move.kind !== 'plunge') continue
    assert(
      move.from.z >= 7.5 - 1e-4 && move.to.z >= 7.5 - 1e-4,
      `peel/finish move violated retained base plate z_top=7.5: ${move.from.z} -> ${move.to.z}`,
    )
  }
}

function testUnitAwareConvexRefineAndLocalizedPeel(): void {
  // 1. Inch-mode smooth bowl must NOT trigger depth-8 recursion across smooth slopes
  const inchTool = makeTaperedBallTool({
    diameter: 0.25,
    tipRadius: 0.03125,
    taperAngle: 5,
    cuttingLength: 1.0,
  })
  const inchStock = buildGridStockMap(0, 0, 100, 100, 0.01, () => 0.3)
  const inchFinal = (x: number, y: number): number => {
    const r = Math.hypot(x - 0.5, y - 0.5)
    if (r >= 0.35) return 0.3
    const t = Math.cos((r / 0.35) * Math.PI * 0.5)
    return 0.3 - 0.115 * t
  }
  const inchRes = generateSurfaceRest3dPeelMoves({
    stockMap: inchStock,
    finalCutZ: inchFinal,
    tool: inchTool,
    operation: { stepdown: 0.03 },
    units: 'inch',
    spacing: 0.008,
    regions: [rectLoop(0.1, 0.1, 0.9, 0.9)],
    safeZ: 0.5,
    includeFinalPass: false,
  })
  assert(inchRes.plan.peelPassCount === 4, `expected 4 inch passes, got ${inchRes.plan.peelPassCount}`)
  assert(
    inchRes.moves.length < 25_000,
    `inch smooth bowl over-segmented (got ${inchRes.moves.length} moves; expected < 25,000)`,
  )

  // 2. Localized per-layer peel skips outer shallow zone on layer 2
  const mmTool = makeTaperedBallTool()
  const mmStock = buildGridStockMap(0, 0, 80, 80, 0.5, () => 10.0)
  const localizedFinal = (x: number, y: number): number => {
    if (x >= 30 && x <= 36 && y >= 30 && y <= 36) return 5.5
    if (x >= 4 && x <= 20 && y >= 4 && y <= 20) return 9.2
    return 10.0
  }
  const localizedRes = generateSurfaceRest3dPeelMoves({
    stockMap: mmStock,
    finalCutZ: localizedFinal,
    tool: mmTool,
    operation: { stepdown: 1.5 },
    units: 'mm',
    spacing: 0.5,
    regions: [rectLoop(2, 2, 38, 38)],
    safeZ: 15,
    includeFinalPass: false,
  })
  assert(localizedRes.layers.length >= 2, 'expected >= 2 localized peel layers')
  const layer2Cuts = localizedRes.layers[1].moves.filter((m) => m.kind === 'cut')
  assert(layer2Cuts.length > 0, 'expected cuts on layer 2 over deep plug')
  for (const m of layer2Cuts) {
    assert(
      m.from.x >= 28 && m.to.x >= 28 && m.from.y >= 28 && m.to.y >= 28,
      `layer 2 cut strayed outside localized plug [30..36]: (${m.from.x.toFixed(2)}, ${m.from.y.toFixed(2)})`,
    )
  }
  assertEveryMoveRespectsStepdownAndNoGouge({
    layers: localizedRes.layers,
    stockMap: mmStock,
    finalCutZ: localizedFinal,
    effectiveMaxStepdown: 1.5,
    label: 'localized peel',
  })
}

function testFinishSurfaceRestPreservesHoles(): void {
  const base = newProject('RestHoleTest', 'mm')
  const ballQuarter: Tool = {
    ...defaultTool('mm', 1),
    id: 'ball-q',
    name: '1/4 Ball',
    type: 'ball_endmill',
    diameter: 6.35,
    maxCutDepth: 20,
    defaultStepdown: 1.5,
    defaultStepover: 0.25,
  }
  const taperedSixteenth: Tool = {
    ...defaultTool('mm', 2),
    id: 'tap-16',
    name: '1/16 Tapered',
    type: 'tapered_ball_endmill',
    diameter: 6.35,
    tipRadius: 0.79375,
    taperAngle: 5,
    cuttingLength: 15,
    maxCutDepth: 20,
    defaultStepdown: 1.5,
    defaultStepover: 0.25,
  }

  // Ring moat relief [0..36]x[0..36]: outer plateau Z=10, narrow moat [8..28]x[8..28] Z=5.5,
  // central finished island [13..23]x[13..23] Z=10.
  const lines: string[] = []
  const xs = [0, 8, 9.2, 12.2, 13, 23, 23.8, 26.8, 28, 36]
  const ys = [0, 8, 9.2, 12.2, 13, 23, 23.8, 26.8, 28, 36]
  const topZ = (ix: number, iy: number): number => {
    const inMoatOuter = ix >= 2 && ix <= 7 && iy >= 2 && iy <= 7
    const inIsland = ix >= 4 && ix <= 5 && iy >= 4 && iy <= 5
    return inMoatOuter && !inIsland ? 5.5 : 10.0
  }
  for (let iy = 0; iy < ys.length - 1; iy += 1) {
    for (let ix = 0; ix < xs.length - 1; ix += 1) {
      pushStlTri(lines, [xs[ix], ys[iy], topZ(ix, iy)], [xs[ix + 1], ys[iy], topZ(ix + 1, iy)], [xs[ix + 1], ys[iy + 1], topZ(ix + 1, iy + 1)])
      pushStlTri(lines, [xs[ix], ys[iy], topZ(ix, iy)], [xs[ix + 1], ys[iy + 1], topZ(ix + 1, iy + 1)], [xs[ix], ys[iy + 1], topZ(ix, iy + 1)])
      pushStlTri(lines, [xs[ix], ys[iy], 0], [xs[ix + 1], ys[iy + 1], 0], [xs[ix + 1], ys[iy], 0])
      pushStlTri(lines, [xs[ix], ys[iy], 0], [xs[ix], ys[iy + 1], 0], [xs[ix + 1], ys[iy + 1], 0])
    }
  }
  const stl = `data:model/stl;base64,${Buffer.from(['solid moat', ...lines, 'endsolid moat'].join('\n'), 'utf8').toString('base64')}`
  const modelFeature: SketchFeature = {
    id: 'moat-model',
    name: 'Moat Relief',
    kind: 'stl',
    folderId: null,
    operation: 'model',
    z_top: 10,
    z_bottom: 0,
    visible: true,
    locked: false,
    sketch: {
      profile: rectProfile(0, 0, 36, 36),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
    stl: {
      format: 'stl',
      fileData: stl,
      scale: 1,
      axisSwap: 'none',
      silhouettePaths: [[{ x: 0, y: 0 }, { x: 36, y: 0 }, { x: 36, y: 36 }, { x: 0, y: 36 }]],
    },
  }
  const project = projectWithFeatures({
    ...base,
    stock: { ...base.stock, shape: 'block', profile: rectProfile(0, 0, 36, 36), thickness: 10 },
    tools: [ballQuarter, taperedSixteenth],
  }, [modelFeature])
  const target = { source: 'features' as const, featureIds: ['moat-model'] }
  const rootFinish: Operation = {
    ...defaultOperationForTarget(project, 'finish_surface', 'finish', target, 0),
    id: 'op-root-moat',
    toolRef: ballQuarter.id,
    pocketPattern: 'parallel',
    stepover: 0.16,
    stockToLeaveAxial: 0,
    stockToLeaveRadial: 0,
  }
  const restFinish: Operation = {
    ...defaultOperationForTarget(project, 'finish_surface', 'finish', target, 1),
    id: 'op-rest-moat',
    toolRef: taperedSixteenth.id,
    pocketPattern: 'parallel',
    stepdown: 1.5,
    stepover: 0.2,
    stockToLeaveAxial: 0,
    stockToLeaveRadial: 0,
    chainLink: { rootId: rootFinish.id, role: 'rest' },
  }
  const fullProj: Project = { ...project, operations: [rootFinish, restFinish] }
  const restRes = computeOperationToolpath(fullProj, restFinish)?.result as PocketToolpathResult | undefined
  assert(restRes !== undefined && restRes.moves.length > 0, 'expected moat rest result')
  const loops = restRes.generatedRestRegions?.[0]?.loops ?? []
  assert(loops.length >= 2, `expected moat restRegions to preserve outer + hole loop (got ${loops.length})`)
  // Ensure the finished central island interior [16..20]x[16..20] is skipped by rest cut moves
  for (const m of restRes.moves) {
    if (m.kind !== 'cut') continue
    const mx = 0.5 * (m.from.x + m.to.x)
    const my = 0.5 * (m.from.y + m.to.y)
    assert(
      !(mx > 16.5 && mx < 19.5 && my > 16.5 && my < 19.5),
      `rest cut crossed finished central island at (${mx.toFixed(2)}, ${my.toFixed(2)})`,
    )
  }
}

function testRefineConvexToolpathMovesSplitsRidgeDip(): void {
  const ridgeZAt = (x: number, _y: number, atLeast: number): number => {
    void _y
    if (x >= 3 && x <= 7) {
      const ridge = 10.0 - Math.abs(x - 5)
      return Math.max(ridge, atLeast)
    }
    // Valley below flat moves on [0..2]: returns atLeast unchanged
    return atLeast
  }
  const flatMove: ToolpathMove = {
    kind: 'cut',
    from: { x: 0, y: 5, z: 9.0 },
    to: { x: 2, y: 5, z: 9.0 },
  }
  const ridgeMove: ToolpathMove = {
    kind: 'cut',
    from: { x: 3, y: 5, z: 8.0 },
    to: { x: 7, y: 5, z: 8.0 },
  }
  const plungeMove: ToolpathMove = {
    kind: 'plunge',
    from: { x: 5, y: 5, z: 12.0 },
    to: { x: 5, y: 5, z: 8.0 },
  }
  const stepLevels = new Set<number>()
  const eps = computeConvexRefineEpsilon(0.25, 1.5, 'mm')
  const refined = refineConvexToolpathMoves(
    [flatMove, ridgeMove, plungeMove],
    ridgeZAt,
    eps,
    undefined,
    stepLevels,
  )
  assert(refined[0] === flatMove, 'unrefined flat/concave move must preserve identity')
  const ridgeSegments = refined.slice(1, refined.length - 1)
  assert(ridgeSegments.length >= 2, `expected ridge chord to subdivide, got ${ridgeSegments.length}`)
  for (const seg of ridgeSegments) {
    for (const t of [0, 0.25, 0.5, 0.75, 1]) {
      const x = seg.from.x + (seg.to.x - seg.from.x) * t
      const z = seg.from.z + (seg.to.z - seg.from.z) * t
      const exact = ridgeZAt(x, 5, z)
      assert(z + eps + 1e-6 >= exact, `refined ridge chord dipped below target at x=${x.toFixed(2)}: ${z} < ${exact}`)
    }
  }
  const refinedPlunge = refined[refined.length - 1]
  assert(refinedPlunge.kind === 'plunge' && Math.abs(refinedPlunge.to.z - 10.0) <= 1e-6, 'plunge endpoint should lift to ridge floor')
  assert(stepLevels.has(10.0), 'stepLevels should record lifted ridge Z')

  // Immediately following rapid after a lifted cut or plunge must keep from.z === prev.to.z
  const rapidSyncInput: ToolpathMove[] = [
    { kind: 'cut', from: { x: 3.5, y: 5, z: 8.0 }, to: { x: 5, y: 5, z: 8.0 } },
    { kind: 'rapid', from: { x: 5, y: 5, z: 8.0 }, to: { x: 5, y: 5, z: 15.0 } },
    { kind: 'plunge', from: { x: 5, y: 5, z: 15.0 }, to: { x: 5, y: 5, z: 8.0 } },
    { kind: 'rapid', from: { x: 5, y: 5, z: 8.0 }, to: { x: 5, y: 5, z: 15.0 } },
  ]
  const rapidSynced = refineConvexToolpathMoves(rapidSyncInput, ridgeZAt, eps)
  assert(rapidSynced.length === 4, `expected 4 moves after rapid sync, got ${rapidSynced.length}`)
  assertClose(rapidSynced[0].to.z, 10.0, 1e-9, 'lifted cut to.z')
  assert(rapidSynced[1].kind === 'rapid', 'expected rapid after cut')
  assertClose(rapidSynced[1].from.z, rapidSynced[0].to.z, 1e-9, 'rapid after lifted cut must sync from.z to prev.to.z')
  assertClose(rapidSynced[2].to.z, 10.0, 1e-9, 'lifted plunge to.z')
  assert(rapidSynced[3].kind === 'rapid', 'expected rapid after plunge')
  assertClose(rapidSynced[3].from.z, rapidSynced[2].to.z, 1e-9, 'rapid after lifted plunge must sync from.z to prev.to.z')
}

function testSmallInchStepdownPeelEmitsMoves(): void {
  const inchTool = makeTaperedBallTool({
    diameter: 0.25,
    tipRadius: 0.03125,
    taperAngle: 5,
    cuttingLength: 1.0,
  })
  const stepdown = 0.005
  const residual = 1.01 * stepdown // 0.00505"
  const stockZ = 0.5
  const finalZ = stockZ - residual
  const stockMap = buildGridStockMap(0, 0, 40, 40, 0.01, () => stockZ)
  const regions = [rectLoop(0.05, 0.05, 0.35, 0.35)]

  assert(
    isPeelLayerSampleActive(stockZ, finalZ, 1, stepdown),
    'small inch stepdown (0.005") with residual 0.00505" must mark layer 1 active',
  )

  const plan = planSurfaceRest3dPeel({
    stockMap,
    finalCutZ: () => finalZ,
    tool: inchTool,
    operation: { stepdown },
    spacing: 0.01,
    regions,
  })
  assert(plan.peelPassCount === 2, `expected peelPassCount=2 for 0.00505"/0.005", got ${plan.peelPassCount}`)
  assert(plan.layers.length === 1, `expected 1 peel layer, got ${plan.layers.length}`)

  const res = generateSurfaceRest3dPeelMoves({
    stockMap,
    finalCutZ: () => finalZ,
    tool: inchTool,
    operation: { stepdown },
    units: 'inch',
    spacing: 0.01,
    regions,
    safeZ: 0.75,
    includeFinalPass: false,
  })
  assert(res.layers.length === 1, `expected 1 emitted layer, got ${res.layers.length}`)
  const cutMoves = res.moves.filter((m) => m.kind === 'cut')
  assert(cutMoves.length > 0, 'small inch stepdown peel must emit cut moves instead of 0 moves')
  assertEveryMoveRespectsStepdownAndNoGouge({
    layers: res.layers,
    stockMap,
    finalCutZ: () => finalZ,
    effectiveMaxStepdown: stepdown,
    label: 'inch 0.005 stepdown peel',
  })
}

async function testFinishSurfaceRestClearsOffMeshWallFoot(): Promise<void> {
  const base = newProject('RestWallFootTest', 'mm')
  const ballQuarter: Tool = {
    ...defaultTool('mm', 1),
    id: 'ball-q-wf',
    name: '1/4 Ball',
    type: 'ball_endmill',
    diameter: 6.35,
    maxCutDepth: 20,
    defaultStepdown: 1.5,
    defaultStepover: 0.25,
  }
  const taperedSixteenth: Tool = {
    ...defaultTool('mm', 2),
    id: 'tap-16-wf',
    name: '1/16 Tapered',
    type: 'tapered_ball_endmill',
    diameter: 6.35,
    tipRadius: 0.79375,
    taperAngle: 5,
    cuttingLength: 15,
    maxCutDepth: 20,
    defaultStepdown: 12,
    defaultStepover: 0.12,
  }

  // Two stepped relief islands [2..8]x[4..16] and [11..17]x[4..16] (inner tall walls Z=10,
  // 1mm outer shelves [7..8] and [11..12] at Z=6, bottom Z=0) separated by a 3mm off-mesh
  // channel [8..11] where topZ === null. The 1/4" ball bridges across the shelves and channel,
  // leaving uncut stock; the 1/16" rest pass must clear past x=8 and x=11 into the channel.
  const lines: string[] = []
  for (const [x0, x1, z] of [
    [2, 7, 10],
    [7, 8, 6],
    [11, 12, 6],
    [12, 17, 10],
  ] as const) {
    pushStlTri(lines, [x0, 4, z], [x1, 4, z], [x1, 16, z])
    pushStlTri(lines, [x0, 4, z], [x1, 16, z], [x0, 16, z])
    pushStlTri(lines, [x0, 4, 0], [x1, 16, 0], [x1, 4, 0])
    pushStlTri(lines, [x0, 4, 0], [x0, 16, 0], [x1, 16, 0])
  }
  const stl = `data:model/stl;base64,${Buffer.from(['solid relief_patch', ...lines, 'endsolid relief_patch'].join('\n'), 'utf8').toString('base64')}`
  const modelFeature: SketchFeature = {
    id: 'wf-model',
    name: 'Relief Patch',
    kind: 'stl',
    folderId: null,
    operation: 'model',
    z_top: 10,
    z_bottom: 0,
    visible: true,
    locked: false,
    sketch: {
      profile: rectProfile(0, 0, 20, 20),
      origin: { x: 0, y: 0 },
      orientationAngle: 0,
      dimensions: [],
      constraints: [],
    },
    stl: {
      format: 'stl',
      fileData: stl,
      scale: 1,
      axisSwap: 'none',
      silhouettePaths: [[{ x: 0, y: 0 }, { x: 20, y: 0 }, { x: 20, y: 20 }, { x: 0, y: 20 }]],
    },
  }
  const project = projectWithFeatures({
    ...base,
    stock: { ...base.stock, shape: 'block', profile: rectProfile(0, 0, 20, 20), thickness: 10 },
    tools: [ballQuarter, taperedSixteenth],
  }, [modelFeature])
  const target = { source: 'features' as const, featureIds: ['wf-model'] }
  const rootFinish: Operation = {
    ...defaultOperationForTarget(project, 'finish_surface', 'finish', target, 0),
    id: 'op-root-wf',
    toolRef: ballQuarter.id,
    pocketPattern: 'parallel',
    stepover: 0.25,
    stockToLeaveAxial: 0,
    stockToLeaveRadial: 0,
  }
  const restFinish: Operation = {
    ...defaultOperationForTarget(project, 'finish_surface', 'finish', target, 1),
    id: 'op-rest-wf',
    toolRef: taperedSixteenth.id,
    pocketPattern: 'parallel',
    finishScallopHeight: undefined,
    stepdown: 12,
    stepover: 0.12,
    stockToLeaveAxial: 0,
    stockToLeaveRadial: 0,
    chainLink: { rootId: rootFinish.id, role: 'rest' },
  }
  const fullProj: Project = { ...project, operations: [rootFinish, restFinish] }
  const rootRes = computeOperationToolpath(fullProj, rootFinish)?.result as PocketToolpathResult | undefined
  const restRes = computeOperationToolpath(fullProj, restFinish)?.result as PocketToolpathResult | undefined
  assert(rootRes !== undefined && rootRes.moves.length > 0, 'expected root finish moves')
  assert(restRes !== undefined && restRes.moves.length > 0, 'expected rest finish moves')

  // Rest finishing cuts must extend into the off-mesh channel [8..11] past the queryHeightMapTopZ edge
  // Rest finishing cuts must extend into the off-mesh channel [8..11] past the queryHeightMapTopZ edge
  let minChannelWallFootZ = Infinity
  for (const m of restRes.moves) {
    if (m.kind !== 'cut') continue
    if ((m.from.x > 8.2 && m.from.x < 10.8) || (m.to.x > 8.2 && m.to.x < 10.8)) {
      minChannelWallFootZ = Math.min(minChannelWallFootZ, m.from.z, m.to.z)
    }
  }
  assert(
    minChannelWallFootZ < 5.98,
    `expected rest finish to roll down off-mesh channel wall foot inside (8.2..10.8), got minZ=${minChannelWallFootZ.toFixed(3)}`,
  )

  const normRest = normalizeToolForProject(taperedSixteenth, fullProj)
  const restReplay: SimulationReplayItem = {
    operationId: restFinish.id,
    operationName: restFinish.name,
    toolRef: restFinish.toolRef,
    toolType: normRest.type,
    toolRadius: normRest.radius,
    vBitAngle: normRest.vBitAngle,
    ...(normRest.taperedBall !== undefined ? { taperedBall: normRest.taperedBall ?? undefined } : {}),
    toolpath: restRes,
  }
  const verified = await verifyAgainstModel({
    project: fullProj,
    setup: fullProj.setups[0],
    items: [restReplay],
    detailCells: 120,
  })
  assert(verified.status === 'verified', 'expected verified result')
  assert(verified.summary.gougeCells === 0, `expected 0 gouge cells on wall-foot rest, got ${verified.summary.gougeCells}`)
}

async function testAsyncRestPlanAndPeelZeroCoordinatorSupport(): Promise<void> {
  await initMeshSimdWasm()

  // Steep-walled grooved mesh so ExactCutterSupport activates on cliffs & lifts peel endpoints.
  const xs = [0, 8, 8.05, 19.95, 20, 28]
  const ys = [0, 8, 8.05, 19.95, 20, 28]
  const topAt = (ix: number, iy: number): number =>
    ix >= 2 && ix <= 3 && iy >= 2 && iy <= 3 ? 5.0 : 10.0
  const posList: number[] = []
  const idxList: number[] = []
  const pushTri = (a: [number, number, number], b: [number, number, number], c: [number, number, number]): void => {
    const base = posList.length / 3
    posList.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2])
    idxList.push(base, base + 1, base + 2)
  }
  for (let iy = 0; iy < ys.length - 1; iy += 1) {
    for (let ix = 0; ix < xs.length - 1; ix += 1) {
      const a: [number, number, number] = [xs[ix], ys[iy], topAt(ix, iy)]
      const b: [number, number, number] = [xs[ix + 1], ys[iy], topAt(ix + 1, iy)]
      const c: [number, number, number] = [xs[ix + 1], ys[iy + 1], topAt(ix + 1, iy + 1)]
      const d: [number, number, number] = [xs[ix], ys[iy + 1], topAt(ix, iy + 1)]
      pushTri(a, b, c)
      pushTri(a, c, d)
    }
  }
  const positions = new Float32Array(posList)
  const index = new Uint32Array(idxList)
  const heightMap = buildHeightMap(positions, index, { minX: 0, maxX: 28, minY: 0, maxY: 28 }, 0.4)
  const stockMap = createSurfaceStockMap({
    width: heightMap.width,
    height: heightMap.height,
    minX: heightMap.originX,
    minY: heightMap.originY,
    cellSize: heightMap.cellSize,
    initialStockZ: 10.0,
  })
  const tool = makeTaperedBallTool({ diameter: 6.35, tipRadius: 0.79375, taperAngle: 5, cuttingLength: 15 })
  const base = newProject('AsyncRest3dParity', 'mm')
  const op: Operation = {
    ...defaultOperationForTarget(base, 'finish_surface', 'finish', { source: 'stock' }, 0),
    stepdown: 1.2,
    stepover: 0.25,
    finishScallopHeight: undefined,
    stockToLeaveAxial: 0.2,
  }
  const axialLeave = 0.2
  // Include a relatedSubtract floor covering [17..20] x [17..20] at Z = 9.0 so
  // `hasMachinableSurface` is false inside part of the groove while `cellSurfaceZ`
  // still preserves un-lifted `surfaceZ`.
  const floor = {
    stockFloor: 0,
    effectiveBottom: 0,
    tabFootprints: [],
    relatedSubtracts: [{
      paths: [[
        { X: 170000, Y: 170000 },
        { X: 200000, Y: 170000 },
        { X: 200000, Y: 200000 },
        { X: 170000, Y: 200000 },
      ]],
      bottomZ: 9.0,
    }],
  }
  const floorPredicates = buildSurfaceFloorPredicates(floor)
  const domain = [[{ X: 0, Y: 0 }, { X: 280000, Y: 0 }, { X: 280000, Y: 280000 }, { X: 0, Y: 280000 }]]

  // Sync reference execution using the same cell-center bilinear cache as finishSurface.ts.
  const syncSupport = buildExactCutterSupport({ positions, index }, heightMap, tool)
  assert(syncSupport !== null, 'expected ExactCutterSupport on steep-walled mesh')
  const w = heightMap.width
  const h = heightMap.height
  const syncCellCache = new Float64Array(w * h).fill(Number.NaN)
  const syncCellSurfaceZ = (col: number, row: number): number => {
    const idx = row * w + col
    const cached = syncCellCache[idx]
    if (!Number.isNaN(cached)) return cached
    const cx = heightMap.originX + (col + 0.5) * heightMap.cellSize
    const cy = heightMap.originY + (row + 0.5) * heightMap.cellSize
    if (queryHeightMapTopZ(heightMap, cx, cy) === null) {
      syncCellCache[idx] = Number.NEGATIVE_INFINITY
      return Number.NEGATIVE_INFINITY
    }
    const mapped = safeToolTipZAt(cx, cy, heightMap, tool)
    const val = syncSupport.tipZAt(cx, cy, mapped)
    syncCellCache[idx] = val
    return val
  }
  const syncFinalCutZ = (x: number, y: number): number => {
    const gx = (x - heightMap.originX) / heightMap.cellSize - 0.5
    const gy = (y - heightMap.originY) / heightMap.cellSize - 0.5
    const nearCol = Math.round(gx)
    const nearRow = Math.round(gy)
    let surfaceZ: number
    if (
      nearCol >= 0 && nearCol < w && nearRow >= 0 && nearRow < h
      && Math.abs(gx - nearCol) < 1e-6 && Math.abs(gy - nearRow) < 1e-6
    ) {
      surfaceZ = syncCellSurfaceZ(nearCol, nearRow)
    } else {
      const c0 = Math.max(0, Math.min(w - 1, Math.floor(gx)))
      const r0 = Math.max(0, Math.min(h - 1, Math.floor(gy)))
      const c1 = Math.min(w - 1, c0 + 1)
      const r1 = Math.min(h - 1, r0 + 1)
      const tx = Math.max(0, Math.min(1, gx - c0))
      const ty = Math.max(0, Math.min(1, gy - r0))
      const z00 = syncCellSurfaceZ(c0, r0)
      const z10 = syncCellSurfaceZ(c1, r0)
      const z01 = syncCellSurfaceZ(c0, r1)
      const z11 = syncCellSurfaceZ(c1, r1)
      let wSum = 0
      let sum = 0
      const w00 = (1 - tx) * (1 - ty)
      const w10 = tx * (1 - ty)
      const w01 = (1 - tx) * ty
      const w11 = tx * ty
      if (w00 > 1e-12 && Number.isFinite(z00)) { sum += w00 * z00; wSum += w00 }
      if (w10 > 1e-12 && Number.isFinite(z10)) { sum += w10 * z10; wSum += w10 }
      if (w01 > 1e-12 && Number.isFinite(z01)) { sum += w01 * z01; wSum += w01 }
      if (w11 > 1e-12 && Number.isFinite(z11)) { sum += w11 * z11; wSum += w11 }
      surfaceZ = wSum > 1e-12 ? sum / wSum : Number.NEGATIVE_INFINITY
    }
    if (!Number.isFinite(surfaceZ)) return Number.NEGATIVE_INFINITY
    const lifted = surfaceZ + axialLeave
    if (!floorPredicates.hasMachinableSurface({ x, y }, lifted)) return Number.NEGATIVE_INFINITY
    return Math.max(lifted, floorPredicates.minCutZAtPoint({ x, y }))
  }
  const syncPlan = planSurfaceRest3d({
    heightMap,
    stockMap,
    detailTool: tool,
    prevToolTipRadius: 3.175,
    operation: op,
    units: 'mm',
    machinableDomain: domain,
    finalCutZAt: syncFinalCutZ,
    minCutZAtPoint: floorPredicates.minCutZAtPoint,
  })
  assert(syncPlan.restRegions.length > 0 && syncPlan.peelPassCount > 1, 'expected multi-pass peel plan')
  const syncPeel = generateSurfaceRest3dPeelMoves({
    stockMap,
    finalCutZ: syncFinalCutZ,
    tool,
    operation: op,
    units: 'mm',
    effectiveMaxStepdown: syncPlan.peelPlan?.effectiveMaxStepdown,
    spacing: 0.4,
    regions: syncPlan.restRegions,
    rasterMask: syncPlan.rasterMask,
    safeZ: 15,
    angleDeg: 0,
    minCutZAtPoint: floorPredicates.minCutZAtPoint,
    maxResidualDepth: syncPlan.maxResidualDepth,
    includeFinalPass: false,
  })
  liftPeelMovesWithSupportBatch(syncPeel.moves, syncSupport, axialLeave, floorPredicates.minCutZAtPoint, syncPeel.stepLevels)

  // Async execution on real multi-worker ComputePool with zero coordinator support.
  const source = createNodeComputeWorkerSource({ availableParallelism: 6 })
  const dropPool = createComputePool(getRegisteredComputeKernel(SURFACE_KERNEL_IDS.restPlanDrops)!, source, { maxWorkers: 4 })
  const peelPool = createComputePool(getRegisteredComputeKernel(SURFACE_KERNEL_IDS.restPeelScanlines)!, source, { maxWorkers: 4 })
  const provider: SurfaceComputePoolProvider = {
    async runKernelBatch<TSetup, TJob, TResult>(
      kernelId: string,
      setup: TSetup,
      jobs: readonly ComputeJob<TJob>[],
      batchOptions?: { readonly contextKey?: string; readonly signal?: AbortSignal },
    ): Promise<readonly ComputeJobResult<TResult>[] | null> {
      const pool = kernelId === SURFACE_KERNEL_IDS.restPlanDrops
        ? dropPool
        : kernelId === SURFACE_KERNEL_IDS.restPeelScanlines
          ? peelPool
          : null
      if (!pool) return null
      return await pool.runBatch(jobs as readonly ComputeJob<unknown>[], {
        setup,
        contextKey: batchOptions?.contextKey,
        signal: batchOptions?.signal,
      }) as readonly ComputeJobResult<TResult>[]
    },
  }

  try {
    clearWorkerGeometryCache()
    resetWorkerGeometryCacheStats()

    let uncachedFinalCutZCalls = 0
    const asyncPlan = await planSurfaceRest3dAsync(
      {
        heightMap,
        stockMap,
        detailTool: tool,
        prevToolTipRadius: 3.175,
        operation: op,
        units: 'mm',
        machinableDomain: domain,
        finalCutZAt: () => {
          uncachedFinalCutZCalls += 1
          return Number.NEGATIVE_INFINITY
        },
        minCutZAtPoint: floorPredicates.minCutZAtPoint,
      },
      {
        surfaceBatchPool: provider,
        surfaceMesh: { positions, index },
        axialLeave,
        floor,
        contextKey: 'm1-test-ctx',
      },
    )

    assert(asyncPlan.cellCutZ !== undefined && asyncPlan.cellSurfaceZ !== undefined, 'expected cellCutZ and cellSurfaceZ from planSurfaceRest3dAsync')
    assert(asyncPlan.rasterMask !== undefined, 'expected rasterMask')

    // Verify all restRegions +1 border cells are populated (zero NaN) and un-lifted surfaceZ is preserved
    // even where hasMachinableSurface is false (cellCutZ === -Infinity).
    let checkedCells = 0
    let unmachinableWithSurface = 0
    const cc = asyncPlan.rasterMask.cellClass
    for (let r = 0; r < h; r += 1) {
      for (let c = 0; c < w; c += 1) {
        let nearRegion = false
        for (let nr = Math.max(0, r - 1); nr <= Math.min(h - 1, r + 1) && !nearRegion; nr += 1) {
          for (let nc = Math.max(0, c - 1); nc <= Math.min(w - 1, c + 1); nc += 1) {
            if (cc[nr * w + nc] !== 0) {
              nearRegion = true
              break
            }
          }
        }
        if (!nearRegion) continue
        checkedCells += 1
        const idx = r * w + c
        assert(!Number.isNaN(asyncPlan.cellCutZ[idx]), `cellCutZ[${r},${c}] must not be NaN inside restRegions +1 border`)
        assert(!Number.isNaN(asyncPlan.cellSurfaceZ[idx]), `cellSurfaceZ[${r},${c}] must not be NaN inside restRegions +1 border`)
        if (asyncPlan.cellCutZ[idx] === Number.NEGATIVE_INFINITY && Number.isFinite(asyncPlan.cellSurfaceZ[idx])) {
          unmachinableWithSurface += 1
          const cx = heightMap.originX + (c + 0.5) * heightMap.cellSize
          const cy = heightMap.originY + (r + 0.5) * heightMap.cellSize
          const expectedSurfaceZ = syncSupport.tipZAt(cx, cy, safeToolTipZAt(cx, cy, heightMap, tool))
          assertClose(asyncPlan.cellSurfaceZ[idx], expectedSurfaceZ, 1e-9, 'unmachinable cellSurfaceZ must be un-lifted')
        }
      }
    }
    assert(checkedCells > 0, 'expected checkedCells > 0')
    assert(unmachinableWithSurface > 0, 'expected unmachinable cells to retain un-lifted finite cellSurfaceZ')

    // Pre-seed surfaceZ cache exactly as finishSurface.ts does.
    const cellSurfaceZCache = new Float64Array(w * h)
    cellSurfaceZCache.fill(Number.NaN)
    for (let i = 0; i < cellSurfaceZCache.length; i += 1) {
      if (!Number.isNaN(asyncPlan.cellSurfaceZ[i])) {
        cellSurfaceZCache[i] = asyncPlan.cellSurfaceZ[i]
      }
    }
    const cachedFinalCutZ = (x: number, y: number): number => {
      const gx = (x - heightMap.originX) / heightMap.cellSize - 0.5
      const gy = (y - heightMap.originY) / heightMap.cellSize - 0.5
      const nearCol = Math.round(gx)
      const nearRow = Math.round(gy)
      let surfaceZ: number
      if (
        nearCol >= 0 && nearCol < w && nearRow >= 0 && nearRow < h
        && Math.abs(gx - nearCol) < 1e-6 && Math.abs(gy - nearRow) < 1e-6
      ) {
        surfaceZ = cellSurfaceZCache[nearRow * w + nearCol]
        if (Number.isNaN(surfaceZ)) {
          uncachedFinalCutZCalls += 1
          return Number.NEGATIVE_INFINITY
        }
      } else {
        const c0 = Math.max(0, Math.min(w - 1, Math.floor(gx)))
        const r0 = Math.max(0, Math.min(h - 1, Math.floor(gy)))
        const c1 = Math.min(w - 1, c0 + 1)
        const r1 = Math.min(h - 1, r0 + 1)
        const tx = Math.max(0, Math.min(1, gx - c0))
        const ty = Math.max(0, Math.min(1, gy - r0))
        const z00 = cellSurfaceZCache[r0 * w + c0]
        const z10 = cellSurfaceZCache[r0 * w + c1]
        const z01 = cellSurfaceZCache[r1 * w + c0]
        const z11 = cellSurfaceZCache[r1 * w + c1]
        if (Number.isNaN(z00) || Number.isNaN(z10) || Number.isNaN(z01) || Number.isNaN(z11)) {
          uncachedFinalCutZCalls += 1
          return Number.NEGATIVE_INFINITY
        }
        let wSum = 0
        let sum = 0
        const w00 = (1 - tx) * (1 - ty)
        const w10 = tx * (1 - ty)
        const w01 = (1 - tx) * ty
        const w11 = tx * ty
        if (w00 > 1e-12 && Number.isFinite(z00)) { sum += w00 * z00; wSum += w00 }
        if (w10 > 1e-12 && Number.isFinite(z10)) { sum += w10 * z10; wSum += w10 }
        if (w01 > 1e-12 && Number.isFinite(z01)) { sum += w01 * z01; wSum += w01 }
        if (w11 > 1e-12 && Number.isFinite(z11)) { sum += w11 * z11; wSum += w11 }
        surfaceZ = wSum > 1e-12 ? sum / wSum : Number.NEGATIVE_INFINITY
      }
      if (!Number.isFinite(surfaceZ)) return Number.NEGATIVE_INFINITY
      const lifted = surfaceZ + axialLeave
      if (!floorPredicates.hasMachinableSurface({ x, y }, lifted)) return Number.NEGATIVE_INFINITY
      return Math.max(lifted, floorPredicates.minCutZAtPoint({ x, y }))
    }

    let getSupportCalls = 0
    const asyncPeel = await generateSurfaceRest3dPeelMovesAsync(
      {
        stockMap,
        finalCutZ: cachedFinalCutZ,
        tool,
        operation: op,
        units: 'mm',
        effectiveMaxStepdown: asyncPlan.peelPlan?.effectiveMaxStepdown,
        spacing: 0.4,
        regions: asyncPlan.restRegions,
        rasterMask: asyncPlan.rasterMask,
        precomputedCellFinal: asyncPlan.cellCutZ,
        safeZ: 15,
        angleDeg: 0,
        minCutZAtPoint: floorPredicates.minCutZAtPoint,
        maxResidualDepth: asyncPlan.maxResidualDepth,
        includeFinalPass: false,
      },
      {
        surfaceBatchPool: provider,
        surfaceMesh: { positions, index },
        heightMap,
        getSupport: () => {
          getSupportCalls += 1
          return buildExactCutterSupport({ positions, index }, heightMap, tool)
        },
        axialLeave,
        floor,
        contextKey: 'm1-test-ctx',
      },
    )

    assert(asyncPeel.alreadySupportLifted === true, 'expected alreadySupportLifted=true on async peel')
    assert(getSupportCalls === 0, `expected 0 coordinator getSupport() calls, got ${getSupportCalls}`)
    assert(uncachedFinalCutZCalls === 0, `expected 0 uncached finalCutZ calls on coordinator, got ${uncachedFinalCutZCalls}`)
    const cacheStats = getWorkerGeometryCacheStats()
    assert(
      cacheStats.misses === 0 && cacheStats.hits === 0,
      `expected 0 coordinator buildExactCutterSupport cache accesses, got hits=${cacheStats.hits} misses=${cacheStats.misses}`,
    )
    assert(
      peelPool.stats().installs === 1,
      `expected scanlines + liftEndpoints to share warm worker context (1 install), got ${peelPool.stats().installs}`,
    )

    assert(asyncPeel.moves.length === syncPeel.moves.length, `move count mismatch: ${asyncPeel.moves.length} vs ${syncPeel.moves.length}`)
    for (let i = 0; i < syncPeel.moves.length; i += 1) {
      const a = asyncPeel.moves[i]
      const s = syncPeel.moves[i]
      assert(a.kind === s.kind, `move[${i}] kind mismatch: ${a.kind} vs ${s.kind}`)
      assert(a.from.x === s.from.x && a.from.y === s.from.y && a.from.z === s.from.z,
        `move[${i}].from mismatch: (${a.from.x},${a.from.y},${a.from.z}) vs (${s.from.x},${s.from.y},${s.from.z})`)
      assert(a.to.x === s.to.x && a.to.y === s.to.y && a.to.z === s.to.z,
        `move[${i}].to mismatch: (${a.to.x},${a.to.y},${a.to.z}) vs (${s.to.x},${s.to.y},${s.to.z})`)
    }
    const syncLevels = [...syncPeel.stepLevels].sort((x, y) => x - y)
    const asyncLevels = [...asyncPeel.stepLevels].sort((x, y) => x - y)
    assert(asyncLevels.length === syncLevels.length, `stepLevels count mismatch: ${asyncLevels.length} vs ${syncLevels.length}`)
    for (let i = 0; i < syncLevels.length; i += 1) {
      assert(asyncLevels[i] === syncLevels[i], `stepLevels[${i}] mismatch: ${asyncLevels[i]} vs ${syncLevels[i]}`)
    }

    // Also verify jobs.length < 2 fallback uses getSupport lazily and sets alreadySupportLifted.
    let smallFallbackSupportCalls = 0
    const smallRegion = [rectLoop(8.1, 8.1, 10.0, 8.3)]
    const smallSync = generateSurfaceRest3dPeelMoves({
      stockMap,
      finalCutZ: syncFinalCutZ,
      tool,
      operation: op,
      units: 'mm',
      spacing: 2.0,
      regions: smallRegion,
      safeZ: 15,
      minCutZAtPoint: floorPredicates.minCutZAtPoint,
      includeFinalPass: false,
    })
    liftPeelMovesWithSupportBatch(smallSync.moves, syncSupport, axialLeave, floorPredicates.minCutZAtPoint, smallSync.stepLevels)
    const smallAsync = await generateSurfaceRest3dPeelMovesAsync(
      {
        stockMap,
        finalCutZ: syncFinalCutZ,
        tool,
        operation: op,
        units: 'mm',
        spacing: 2.0,
        regions: smallRegion,
        safeZ: 15,
        minCutZAtPoint: floorPredicates.minCutZAtPoint,
        includeFinalPass: false,
      },
      {
        surfaceBatchPool: provider,
        surfaceMesh: { positions, index },
        heightMap,
        getSupport: () => {
          smallFallbackSupportCalls += 1
          return syncSupport
        },
        axialLeave,
        floor,
        contextKey: 'm1-small-fallback',
      },
    )
    assert(smallAsync.alreadySupportLifted === true, 'expected alreadySupportLifted=true on jobs.length < 2 fallback')
    if (smallSync.moves.length > 0) {
      assert(smallFallbackSupportCalls === 1, `expected 1 getSupport call on jobs.length < 2 fallback, got ${smallFallbackSupportCalls}`)
    }
    assert(smallAsync.moves.length === smallSync.moves.length, 'small fallback move count mismatch')
    for (let i = 0; i < smallSync.moves.length; i += 1) {
      assert(smallAsync.moves[i].from.z === smallSync.moves[i].from.z, `small fallback move[${i}].from.z mismatch`)
      assert(smallAsync.moves[i].to.z === smallSync.moves[i].to.z, `small fallback move[${i}].to.z mismatch`)
    }

    // Regression 1: custom minCutZAtPoint closure without asyncOptions.floor falls back to sync peel;
    // when asyncOptions.floor is provided, worker floor predicates derive directly from floor + retainedBands (T1.5).
    const customFloorFn = (pt: { x: number; y: number }): number => (pt.x >= 9 && pt.x <= 15 ? 8.8 : 4.0)
    const customClosureOpts = {
      stockMap,
      finalCutZ: cachedFinalCutZ,
      tool,
      operation: op,
      units: 'mm' as const,
      effectiveMaxStepdown: asyncPlan.peelPlan?.effectiveMaxStepdown,
      spacing: 0.6,
      regions: asyncPlan.restRegions,
      rasterMask: asyncPlan.rasterMask,
      precomputedCellFinal: asyncPlan.cellCutZ,
      safeZ: 15,
      angleDeg: 0,
      minCutZAtPoint: customFloorFn,
      maxResidualDepth: asyncPlan.maxResidualDepth,
      includeFinalPass: false,
    }
    const customSync = generateSurfaceRest3dPeelMoves(customClosureOpts)
    liftPeelMovesWithSupportBatch(customSync.moves, syncSupport, axialLeave, customFloorFn, customSync.stepLevels)
    const customAsyncNoFloor = await generateSurfaceRest3dPeelMovesAsync(customClosureOpts, {
      surfaceBatchPool: provider,
      surfaceMesh: { positions, index },
      heightMap,
      support: syncSupport,
      axialLeave,
      contextKey: 'm1-custom-no-floor',
    })
    assert(
      customAsyncNoFloor.moves.length === customSync.moves.length,
      `custom minCutZAtPoint (no floor) move count mismatch: ${customAsyncNoFloor.moves.length} vs ${customSync.moves.length}`,
    )
    const syncWithFloor = generateSurfaceRest3dPeelMoves({
      ...customClosureOpts,
      minCutZAtPoint: floorPredicates.minCutZAtPoint,
    })
    liftPeelMovesWithSupportBatch(syncWithFloor.moves, syncSupport, axialLeave, floorPredicates.minCutZAtPoint, syncWithFloor.stepLevels)
    const asyncFromProvidedFloor = await generateSurfaceRest3dPeelMovesAsync(customClosureOpts, {
      surfaceBatchPool: provider,
      surfaceMesh: { positions, index },
      heightMap,
      support: syncSupport,
      axialLeave,
      floor,
      contextKey: 'm1-provided-floor',
    })
    assert(
      asyncFromProvidedFloor.moves.length === syncWithFloor.moves.length,
      `asyncOptions.floor should govern worker predicates when provided: ${asyncFromProvidedFloor.moves.length} vs ${syncWithFloor.moves.length}`,
    )

    // Regression 2: localized stockZ interior mutation between 64-stride samples must not poison peelContextKey
    const mutatedStockMap = buildSurfaceInProcessStockMap({
      heightMap,
      initialStockZ: 10.0,
      passes: [],
    })
    mutatedStockMap.stockZ.set(stockMap.stockZ)
    const oldStockStride = Math.max(1, Math.floor(mutatedStockMap.stockZ.length / 64))
    for (let i = 0; i < mutatedStockMap.stockZ.length; i += 1) {
      if (i % oldStockStride === 0) continue
      mutatedStockMap.stockZ[i] = 5.73
    }
    const installsBeforeStockMutate = peelPool.stats().installs
    const mutatedAsync = await generateSurfaceRest3dPeelMovesAsync(
      {
        ...customClosureOpts,
        stockMap: mutatedStockMap,
        minCutZAtPoint: floorPredicates.minCutZAtPoint,
      },
      {
        surfaceBatchPool: provider,
        surfaceMesh: { positions, index },
        heightMap,
        support: syncSupport,
        axialLeave,
        floor,
        contextKey: 'm1-test-ctx',
      },
    )
    const mutatedSync = generateSurfaceRest3dPeelMoves({
      ...customClosureOpts,
      stockMap: mutatedStockMap,
      minCutZAtPoint: floorPredicates.minCutZAtPoint,
    })
    liftPeelMovesWithSupportBatch(mutatedSync.moves, syncSupport, axialLeave, floorPredicates.minCutZAtPoint, mutatedSync.stepLevels)
    if (mutatedAsync.moves.length > 0 && installsBeforeStockMutate > 0) {
      assert(
        mutatedAsync.moves.length === mutatedSync.moves.length,
        `localized stockZ mutation poisoned peelContextKey: async=${mutatedAsync.moves.length} vs sync=${mutatedSync.moves.length}`,
      )
    }
  } finally {
    await dropPool.dispose()
    await peelPool.dispose()
  }
}

async function runAllTests(): Promise<void> {
  testZeroKnobEffectiveMaxStepdown()
  testDeepUnroughedPlugsOnlayScales()
  testAirSkippingAndPreviousLayerSkip()
  testSemiFinishSpacingAndStepdownStagger()
  testZeroPeelSinglePassWhenResidualWithinStepdown()
  testHoleRegionStepWallAndTabClamp()
  testPlanSurfaceRest3dPeelPassCount()
  testUnitAwareConvexRefineAndLocalizedPeel()
  testFinishSurfaceRestPreservesHoles()
  testRefineConvexToolpathMovesSplitsRidgeDip()
  testSmallInchStepdownPeelEmitsMoves()
  await testFinishSurfaceRestClearsOffMeshWallFoot()
  await testEndToEndFinishSurfaceRestDeepPocketPeeling()
  await testAsyncRestPlanAndPeelZeroCoordinatorSupport()
  console.log('surfaceRest3d peel tests passed')
}

runAllTests().catch((err) => {
  console.error(err)
  process.exit(1)
})
