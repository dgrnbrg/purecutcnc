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
 * Unit checks for Plan C2 GPU heightfield simulation math and eligibility gates:
 * - Lossless IEEE-754 mantissa packing (`0x3e800000u | ((7u - marginBand) << 21u) | (moveIndex & 0x1fffffu)`)
 *   under strict `Math.fround` monotonicity across all `marginBand ∈ 0..7` and adjacent high `moveIndex`
 * - `encodeMoveToolVec4` parity across flat, ball, V-bit half-angle, plasma, and tapered ball nose
 * - `computeMoveCellBBox` clamping and footprint bounds
 * - `#1049` flat-round-bar seed parity against `createSimulationGrid`
 * - `canUseGpuSimulation` / `evaluateGpuSimulationEligibility` rejection gates
 *
 * Run with: npx tsx src/engine/simulation/gpuReplayMath.test.ts
 */

import assert from 'node:assert/strict'
import {
  buildFlatRoundBarSeedTopZ,
  canUseGpuSimulation,
  computeMoveCellBBox,
  encodeMoveToolVec4,
  encodeWinnerDepth,
  encodeWinnerDepthBits,
  evaluateGpuSimulationEligibility,
  GPU_REPLAY_MAX_MOVE_INDEX,
  MOVE_TABLE_MAX_MOVES,
} from './gpuReplay'
import { getStockBounds, newProject, roundStock } from '../../types/project'
import { createSimulationGrid } from './grid'
import type { FlatRoundBarDescriptor } from './types'

function mockWebgl2Context(options: {
  colorBufferFloat?: boolean
  blendMinmax?: boolean
  floatBlend?: boolean
  maxTextureSize?: number
  renderer?: string
} = {}): WebGL2RenderingContext {
  const {
    colorBufferFloat = true,
    blendMinmax = true,
    floatBlend = true,
    maxTextureSize = 4096,
    renderer = 'Apple M2 Pro',
  } = options
  const fake = {
    RENDERER: 0x1f01,
    MAX_TEXTURE_SIZE: 0x0d33,
    isContextLost: () => false,
    getExtension(name: string): unknown {
      if (name === 'EXT_color_buffer_float') return colorBufferFloat ? {} : null
      if (name === 'EXT_blend_minmax') return blendMinmax ? { MIN_EXT: 0x8007, MAX_EXT: 0x8008 } : null
      if (name === 'EXT_float_blend') return floatBlend ? {} : null
      if (name === 'WEBGL_debug_renderer_info') return { UNMASKED_RENDERER_WEBGL: 0x9246 }
      return null
    },
    getParameter(pname: number): unknown {
      if (pname === 0x9246 || pname === 0x1f01) return renderer
      if (pname === 0x0d33) return maxTextureSize
      return null
    },
  }
  return fake as unknown as WebGL2RenderingContext
}

// 1. IEEE-754 mantissa packing strict monotonicity in float32 (`Math.fround`).
{
  const buf = new ArrayBuffer(4)
  const u32 = new Uint32Array(buf)
  const f32 = new Float32Array(buf)
  const bitsToF32 = (bits: number): number => {
    u32[0] = bits
    return f32[0]
  }

  for (let band = 0; band <= 7; band += 1) {
    const low = bitsToF32(encodeWinnerDepthBits(band, 0))
    const high = bitsToF32(encodeWinnerDepthBits(band, GPU_REPLAY_MAX_MOVE_INDEX))
    assert.ok(low >= 0.25 && low < 1.0, `band ${band} low depth ${low} must sit in [0.25, 1.0)`)
    assert.ok(high >= 0.25 && high < 1.0, `band ${band} high depth ${high} must sit in [0.25, 1.0)`)
    assert.ok(low < high, `band ${band}: move 0 (${low}) < move max (${high})`)

    if (band < 7) {
      const nextBandMaxMove = bitsToF32(encodeWinnerDepthBits(band + 1, GPU_REPLAY_MAX_MOVE_INDEX))
      assert.ok(
        nextBandMaxMove < low,
        `band ${band + 1} max move (${nextBandMaxMove}) must beat band ${band} move 0 (${low})`,
      )
    }
  }

  // Adjacent indices across low, mid, high regions — would collapse under naive `0.5 + i * 1e-8`!
  const testIndices = [0, 1, 2, 1023, 1024, 100_000, 100_001, 524_287, 524_288, 2_097_150, 2_097_151]
  for (let band = 0; band <= 7; band += 1) {
    const margin = (band + 0.5) / 8
    for (let i = 0; i < testIndices.length - 1; i += 1) {
      const a = testIndices[i]
      const b = testIndices[i + 1]
      const depthA = Math.fround(bitsToF32(encodeWinnerDepthBits(band, a)))
      const depthB = Math.fround(bitsToF32(encodeWinnerDepthBits(band, b)))
      assert.ok(depthA < depthB, `band ${band}: move ${a} (${depthA}) must be strictly < move ${b} (${depthB})`)
    }
    const viaMargin = Math.fround(encodeWinnerDepth(margin, 1.0, 100_000))
    const viaMarginNext = Math.fround(encodeWinnerDepth(margin, 1.0, 100_001))
    assert.ok(viaMargin < viaMarginNext, `encodeWinnerDepth must preserve move 100000 < 100001 in float32`)
  }

  // Edge clamping for encodeWinnerDepth margin > maxToolRadius and negative margin
  assert.equal(encodeWinnerDepth(-2, 5, 42), encodeWinnerDepth(0, 5, 42))
  assert.equal(encodeWinnerDepth(10, 5, 42), encodeWinnerDepth(5, 5, 42))

  // Overflow guard for moveIndex >= 2,097,152 (must throw or clamp, never wrap back to moveIndex 0)
  const dMaxValid = Math.fround(encodeWinnerDepth(2.5, 5, GPU_REPLAY_MAX_MOVE_INDEX))
  let overflowGuarded = false
  try {
    const dOverflow = Math.fround(encodeWinnerDepth(2.5, 5, GPU_REPLAY_MAX_MOVE_INDEX + 1))
    overflowGuarded = dOverflow >= dMaxValid
  } catch {
    overflowGuarded = true
  }
  assert.ok(
    overflowGuarded,
    `encodeWinnerDepth must guard moveIndex >= ${GPU_REPLAY_MAX_MOVE_INDEX + 1} instead of wrapping to 0`,
  )
}

// 2. `encodeMoveToolVec4` across all cutter profiles, especially 60-degree V-bit half-angle.
{
  const flat = encodeMoveToolVec4({ toolType: 'flat_endmill', toolRadius: 3.175, vBitAngle: null })
  assert.deepEqual(flat, [0, 3.175, 0, 0])

  const ball = encodeMoveToolVec4({ toolType: 'ball_endmill', toolRadius: 2.0, vBitAngle: null })
  assert.deepEqual(ball, [1, 2.0, 0, 0])

  const plasma = encodeMoveToolVec4({ toolType: 'plasma', toolRadius: 0.75, vBitAngle: null })
  assert.deepEqual(plasma, [3, 0.75, 0, 0])

  const v60 = encodeMoveToolVec4({ toolType: 'v_bit', toolRadius: 6.35, vBitAngle: 60 })
  assert.equal(v60[0], 2)
  assert.equal(v60[1], 6.35)
  assert.ok(Math.abs(v60[2] - Math.sqrt(3)) < 1e-6, `60° V-bit must use half-angle 30° cotangent √3, got ${v60[2]}`)
  assert.equal(v60[3], 0)

  const v90 = encodeMoveToolVec4({ toolType: 'v_bit', toolRadius: 6.35, vBitAngle: 90 })
  assert.ok(Math.abs(v90[2] - 1.0) < 1e-6, `90° V-bit must have invSlope 1.0, got ${v90[2]}`)

  const tapered = encodeMoveToolVec4({
    toolType: 'tapered_ball_endmill',
    toolRadius: 3.175,
    vBitAngle: null,
    taperedBall: {
      outerRadius: 3.175,
      tipRadius: 0.5,
      taperAngle: 5,
      cuttingLength: 25,
      tanRadius: 0.5 * Math.cos((5 * Math.PI) / 180),
      tanHeight: 0.5 * (1 - Math.sin((5 * Math.PI) / 180)),
      cotBeta: 1 / Math.tan((5 * Math.PI) / 180),
      apexOffset: 0.5 * (1 - 1 / Math.sin((5 * Math.PI) / 180)),
      fluteTopRadius: 3.175,
    },
  })
  assert.equal(tapered[0], 5)
  assert.equal(tapered[1], 3.175)
  assert.ok(Math.abs(tapered[2] - 1 / Math.tan((5 * Math.PI) / 180)) < 1e-5)
  assert.equal(tapered[3], 0.5)
}

// 3. `computeMoveCellBBox` bounds & clamping.
{
  const bbox = computeMoveCellBBox(5, 10, 15, 20, 3, 0, 0, 0.5, 100, 100, 1)
  assert.equal(bbox.empty, false)
  assert.equal(bbox.colStart, Math.floor((2 - 0) / 0.5) - 1)
  assert.equal(bbox.colEnd, Math.floor((18 - 0) / 0.5) + 1)
  assert.equal(bbox.rowStart, Math.floor((7 - 0) / 0.5) - 1)
  assert.equal(bbox.rowEnd, Math.floor((23 - 0) / 0.5) + 1)

  const offGrid = computeMoveCellBBox(-50, -50, -30, -30, 1, 0, 0, 0.5, 100, 100, 1)
  assert.equal(offGrid.empty, true)
}

// 4. `#1049` flat-round-bar seed parity on both axes against `createSimulationGrid`.
{
  for (const axis of ['x', 'y'] as const) {
    const project = newProject('flat-round-bar-test', 'mm')
    project.stock = roundStock(24, 40, axis, { x: 10, y: 20 })
    const bounds = getStockBounds(project.stock)
    const flatRoundBar: FlatRoundBarDescriptor = {
      axis,
      radius: 12,
      pivot: 12,
      centre: axis === 'x' ? (bounds.minY + bounds.maxY) / 2 : (bounds.minX + bounds.maxX) / 2,
      length: 40,
    }
    const grid = createSimulationGrid(project, { targetLongAxisCells: 80, flatRoundBar })
    const seeded = buildFlatRoundBarSeedTopZ(grid, flatRoundBar)
    assert.equal(seeded.length, grid.topZ.length)
    for (let i = 0; i < seeded.length; i += 1) {
      assert.ok(
        Math.abs(seeded[i] - grid.topZ[i]) <= 1e-5,
        `#1049 axis=${axis} cell ${i}: seeded ${seeded[i]} != grid ${grid.topZ[i]}`,
      )
    }
  }
}

// 5. `evaluateGpuSimulationEligibility` & `canUseGpuSimulation` gating rules.
{
  const blockProject = newProject('flat-block-test', 'mm')
  const flatGrid = createSimulationGrid(blockProject, { targetLongAxisCells: 64 })
  const hardwareGl = mockWebgl2Context()
  assert.equal(canUseGpuSimulation(hardwareGl, flatGrid), true)
  const hardwareRes = evaluateGpuSimulationEligibility(hardwareGl, flatGrid, { moveCount: 100, toolCount: 2 })
  assert.equal(hardwareRes.eligible, true)
  assert.equal(hardwareRes.hasFloatBlend, true)

  // Missing `EXT_float_blend` stays eligible using DEPTH_COMPONENT32F fallback
  const noFloatBlendGl = mockWebgl2Context({ floatBlend: false })
  const noFloatBlendRes = evaluateGpuSimulationEligibility(noFloatBlendGl, flatGrid)
  assert.equal(noFloatBlendRes.eligible, true)
  assert.equal(noFloatBlendRes.hasFloatBlend, false)

  // Missing required extensions rejects cleanly
  assert.equal(canUseGpuSimulation(mockWebgl2Context({ colorBufferFloat: false }), flatGrid), false)
  assert.equal(canUseGpuSimulation(mockWebgl2Context({ blendMinmax: false }), flatGrid), false)
  assert.equal(canUseGpuSimulation(null, flatGrid), false)

  // Software renderer rejected unless forced
  const swiftGl = mockWebgl2Context({ renderer: 'ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)))' })
  assert.equal(canUseGpuSimulation(swiftGl, flatGrid), false)
  assert.equal(canUseGpuSimulation(swiftGl, flatGrid, { forceSoftwareGpu: true }), true)

  // Wrapped around grid, square blank, profiled cutter, > MOVE_TABLE_MAX_MOVES, > 8 tools rejected
  assert.equal(evaluateGpuSimulationEligibility(hardwareGl, { ...flatGrid, wrap: { axis: 'x', period: 40 } }).eligible, false)
  assert.equal(evaluateGpuSimulationEligibility(hardwareGl, flatGrid, { squareBar: { side: 20 } }).eligible, false)
  assert.equal(evaluateGpuSimulationEligibility(hardwareGl, { ...flatGrid, profiledCutterReplay: true }).eligible, false)
  assert.equal(evaluateGpuSimulationEligibility(hardwareGl, flatGrid, { moveCount: MOVE_TABLE_MAX_MOVES + 1 }).eligible, false)
  assert.equal(evaluateGpuSimulationEligibility(hardwareGl, flatGrid, { toolCount: 9 }).eligible, false)
  assert.equal(
    evaluateGpuSimulationEligibility(hardwareGl, flatGrid, {
      tools: [{ toolType: 'bowl_tray', toolRadius: 5, vBitAngle: null }],
    }).eligible,
    false,
  )
}

console.log('gpuReplayMath.test.ts: PASS')
