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
 * - `encodeMoveToolVec4` & `encodeMoveToolAuxVec4` parity across flat, ball, V-bit half-angle, plasma, and tapered ball nose
 * - `P0-1` Tapered-ball `cuttingLength` shank shoulder differential parity (`winnerCutZAux`/`winnerCutSlopeAux` vs CPU `applyMoveKernel`)
 * - `P0-3` 9th playback tool & subdivided move-count early guard in `canUseGpuSimulation` and `createGpuPlaybackDriver`
 * - `P0-4` Float32 depth-fallback `computeZBounds` padding for small spans & large `|Z|` offsets
 * - `computeMoveCellBBox` clamping and footprint bounds
 * - `#1049` flat-round-bar seed parity against `createSimulationGrid`
 * - `P1-6` / `P2-1` `gpuDeferredReplay` `deferCpuBuffers: true` + `flatRoundBar` `moveTable` preservation
 *
 * Run with: npx tsx src/engine/simulation/gpuReplayMath.test.ts
 */

import assert from 'node:assert/strict'
import { OUTLINE_PASS_FRAGMENT_GLSL } from './outlineCorners'
import {
  buildFlatRoundBarSeedTopZ,
  canUseGpuSimulation,
  computeMoveCellBBox,
  computeZBounds,
  createGpuPlaybackDriver,
  createGpuReplaySession,
  disposeCachedGpuReplayResources,
  encodeMoveToolAuxVec4,
  encodeMoveToolVec4,
  encodeWinnerDepth,
  encodeWinnerDepthBits,
  evaluateGpuSimulationEligibility,
  getCachedGpuReplayProgramCount,
  GPU_REPLAY_MAX_MOVE_INDEX,
  MOVE_TABLE_MAX_MOVES,
  prewarmGpuReplayPrograms,
  scheduleGpuReplayProgramPrewarm,
} from './gpuReplay'
import {
  acquireCachedGlProgram,
  hasVerifiedFboConfig,
  markVerifiedFboConfig,
} from './gpuProgramCache'
import {
  buildGpuDeferredSimulationResult,
  canDeferSimulationToGpu,
  isGpuDeferredGrid,
  materializeGpuDeferredGrid,
} from './gpuDeferredReplay'
import { compileScalarGlsl } from './glslScalar.testSupport'
import { appendMoveTableEntry, createMoveTable, moveTableToolSlot } from './moveTable'
import { replayItemsIntoGrid } from './replay'
import { applyMoveKernel } from './replayKernel'
import { computeSimulationStats } from './tiledReplay'
import { WINNER_CUT_GLSL } from './winnerShader'
import { taperedBallGeometry } from '../../taperedBallGeometry'
import { getStockBounds, newProject, rectProfile, roundStock } from '../../types/project'
import { createSimulationGrid } from './grid'
import type { FlatRoundBarDescriptor, SimulationReplayItem } from './types'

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
    assert.ok(viaMargin < viaMarginNext, 'encodeWinnerDepth must preserve move 100000 < 100001 in float32')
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

// 2. `encodeMoveToolVec4` & `encodeMoveToolAuxVec4` across all cutter profiles.
{
  const flat = encodeMoveToolVec4({ toolType: 'flat_endmill', toolRadius: 3.175, vBitAngle: null })
  assert.deepEqual(flat, [0, 3.175, 0, 0])
  assert.deepEqual(encodeMoveToolAuxVec4({ toolType: 'flat_endmill', toolRadius: 3.175, vBitAngle: null }), [1e30, 3.175, 0, 0])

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

  const tb = taperedBallGeometry({ diameter: 6.35, tipRadius: 0.5, taperAngle: 5, cuttingLength: 10 })!
  const tapered = encodeMoveToolVec4({
    toolType: 'tapered_ball_endmill',
    toolRadius: tb.outerRadius,
    vBitAngle: null,
    taperedBall: tb,
  })
  assert.equal(tapered[0], 5)
  assert.equal(tapered[1], tb.outerRadius)
  assert.ok(Math.abs(tapered[2] - tb.cotBeta) < 1e-5)
  assert.equal(tapered[3], 0.5)
  const taperedAux = encodeMoveToolAuxVec4({
    toolType: 'tapered_ball_endmill',
    toolRadius: tb.outerRadius,
    vBitAngle: null,
    taperedBall: tb,
  })
  assert.equal(taperedAux[0], 10)
  assert.equal(taperedAux[1], tb.fluteTopRadius)
}

// 2b. `P0-1` Tapered-Ball `cuttingLength` shank shoulder differential parity (horizontal & sloped).
{
  const scalar = compileScalarGlsl(WINNER_CUT_GLSL)
  const winnerCutZAux = scalar.winnerCutZAux as (...args: number[]) => number
  const winnerCutSlopeAux = scalar.winnerCutSlopeAux as (...args: number[]) => number

  const tb = taperedBallGeometry({ diameter: 6.35, tipRadius: 0.5, taperAngle: 5, cuttingLength: 10 })!
  assert.ok(tb.fluteTopRadius < tb.outerRadius, '6.35 mm D / 10 mm L tapered ball must have shoulder region')

  // Horizontal move cutting past a 25 mm wall: at d = 2.5 mm (> fluteTopRadius), cutZ === 10.0 mm
  const horizProj = newProject('tb-shoulder-horiz', 'mm')
  horizProj.stock.profile = rectProfile(0, 0, 20, 20)
  horizProj.stock.thickness = 25
  const horizGrid = createSimulationGrid(horizProj, { targetLongAxisCells: 40 })
  const horizMove = { kind: 'cut' as const, from: { x: 4, y: 10, z: 0 }, to: { x: 16, y: 10, z: 0 } }
  applyMoveKernel(horizGrid, horizMove, tb.outerRadius, 'tapered_ball_endmill', null, undefined, undefined, tb)

  const pyShoulder = 12.5
  const pxProbe = 10.0
  const colIdx = Math.floor((pxProbe - horizGrid.originX) / horizGrid.cellSize)
  const rowIdx = Math.floor((pyShoulder - horizGrid.originY) / horizGrid.cellSize)
  const cellCenterX = horizGrid.originX + (colIdx + 0.5) * horizGrid.cellSize
  const cellCenterY = horizGrid.originY + (rowIdx + 0.5) * horizGrid.cellSize
  const cpuHorizZ = horizGrid.topZ[rowIdx * horizGrid.cols + colIdx]
  const glHorizZ = winnerCutZAux(
    horizMove.from.x, horizMove.from.y, horizMove.from.z,
    horizMove.to.x, horizMove.to.y, horizMove.to.z,
    5, tb.outerRadius, tb.cotBeta, tb.tipRadius, tb.cuttingLength, tb.fluteTopRadius,
    cellCenterX, cellCenterY, horizGrid.stockBottomZ, 1.0,
  )
  assert.ok(Math.abs(glHorizZ - 10.0) < 1e-6, `Expected shank shoulder cutZ === 10.0, got ${glHorizZ}`)
  assert.ok(Math.abs(glHorizZ - cpuHorizZ) < 1e-5, `Horizontal shoulder GLSL (${glHorizZ}) != CPU (${cpuHorizZ})`)
  const glHorizSlopeY = winnerCutSlopeAux(
    horizMove.from.x, horizMove.from.y, horizMove.from.z,
    horizMove.to.x, horizMove.to.y, horizMove.to.z,
    5, tb.outerRadius, tb.cotBeta, tb.tipRadius, tb.cuttingLength, tb.fluteTopRadius,
    cellCenterX, cellCenterY, horizGrid.stockBottomZ, 1.0, 0.0,
  )
  assert.equal(glHorizSlopeY, 0, 'Flat shank shoulder on horizontal move must have zero slope')

  // Sloped move across the same 25 mm wall: test both flute cone & shank shoulder cells against CPU
  const slopeGrid = createSimulationGrid(horizProj, { targetLongAxisCells: 40 })
  const slopeMove = { kind: 'cut' as const, from: { x: 4, y: 10, z: 0 }, to: { x: 16, y: 10, z: 4 } }
  applyMoveKernel(slopeGrid, slopeMove, tb.outerRadius, 'tapered_ball_endmill', null, undefined, undefined, tb)
  for (let row = 0; row < slopeGrid.rows; row += 1) {
    for (let col = 0; col < slopeGrid.cols; col += 1) {
      const idx = row * slopeGrid.cols + col
      const cpuZ = slopeGrid.topZ[idx]
      const cx = slopeGrid.originX + (col + 0.5) * slopeGrid.cellSize
      const cy = slopeGrid.originY + (row + 0.5) * slopeGrid.cellSize
      const glZ = winnerCutZAux(
        slopeMove.from.x, slopeMove.from.y, slopeMove.from.z,
        slopeMove.to.x, slopeMove.to.y, slopeMove.to.z,
        5, tb.outerRadius, tb.cotBeta, tb.tipRadius, tb.cuttingLength, tb.fluteTopRadius,
        cx, cy, slopeGrid.stockBottomZ, 1.0,
      )
      const clampedGlZ = Math.min(slopeGrid.stockTopZ, glZ)
      assert.ok(
        Math.abs(clampedGlZ - cpuZ) < 2e-5,
        `Sloped shoulder differential cell (${col},${row}): GLSL=${clampedGlZ} vs CPU=${cpuZ}`,
      )
    }
  }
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

// 3b. `P0-4` Float32 depth-fallback `computeZBounds` padding for large `|Z|` offsets (`|Z| > 1000 * span`).
{
  const dummyTable = createMoveTable(4)
  for (const offset of [-20000, 20000]) {
    const zMinStock = offset
    const zMaxStock = offset + 5
    const bounds = computeZBounds({ stockBottomZ: zMinStock, stockTopZ: zMaxStock }, dummyTable)
    const u0 = Math.fround((zMinStock - bounds.zMin) * bounds.invZSpan)
    const u1 = Math.fround((zMinStock + 0.01 - bounds.zMin) * bounds.invZSpan)
    const uMax = Math.fround((zMaxStock - bounds.zMin) * bounds.invZSpan)
    assert.ok(u0 > 0 && u0 < u1, `offset ${offset}: u0 (${u0}) must stay > 0 and < u1 (${u1})`)
    assert.ok(uMax < 1, `offset ${offset}: uMax (${uMax}) must stay strictly < 1`)
  }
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

// 5. `evaluateGpuSimulationEligibility` & `canUseGpuSimulation` gating rules (incl. `P0-3` playbackTool).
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

  // `P0-3`: 8-tool table rejects a distinct 9th `playbackTool`, accepts an existing slot
  const eightToolTable = createMoveTable(16)
  for (let i = 0; i < 8; i += 1) {
    moveTableToolSlot(eightToolTable, { toolType: 'flat_endmill', toolRadius: 1 + i * 0.5, vBitAngle: null })
  }
  const eightToolGrid = { ...flatGrid, moveTable: eightToolTable }
  assert.equal(
    canUseGpuSimulation(hardwareGl, eightToolGrid, {
      playbackTool: { toolType: 'flat_endmill', toolRadius: 1, vBitAngle: null },
    }),
    true,
  )
  assert.equal(
    canUseGpuSimulation(hardwareGl, eightToolGrid, {
      playbackTool: { toolType: 'flat_endmill', toolRadius: 99, vBitAngle: null },
    }),
    false,
  )
}

interface MockCanvas {
  addEventListener(type: string, cb: () => void, options?: { once?: boolean }): void
  dispatchLost(): void
}

interface CreateMockGlOptions {
  floatBlend?: boolean
  colorBufferFloat?: boolean
  blendMinmax?: boolean
  renderer?: string
  clientWaitSyncHandler?: (sync: object, flags: number, timeout: number) => number
}

function createMockGl(options: CreateMockGlOptions = {}) {
  const floatBlend = options.floatBlend ?? true
  const colorBufferFloat = options.colorBufferFloat ?? true
  const blendMinmax = options.blendMinmax ?? true
  const renderer = options.renderer ?? 'Apple M2 Pro'
  let contextLost = false
  let nextId = 1
  const livePrograms = new Set<object>()
  const liveShaders = new Set<object>()
  const liveSyncs = new Set<object>()
  const lostListeners: Array<() => void> = []
  const counters = {
    compileShader: 0,
    linkProgram: 0,
    linkStatusChecks: 0,
    deleteProgram: 0,
    deleteShader: 0,
    checkFramebufferStatus: 0,
    getUniformLocation: 0,
    createTexture: 0,
    createFramebuffer: 0,
    fenceSync: 0,
    clientWaitSync: 0,
    deleteSync: 0,
  }
  const canvas: MockCanvas = {
    addEventListener(type: string, cb: () => void) {
      if (type === 'webglcontextlost') lostListeners.push(cb)
    },
    dispatchLost() {
      contextLost = true
      const cbs = lostListeners.splice(0, lostListeners.length)
      for (const cb of cbs) cb()
    },
  }
  const gl = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    RENDERER: 0x1f01,
    MAX_TEXTURE_SIZE: 0x0d33,
    IMPLEMENTATION_COLOR_READ_FORMAT: 0x8b9b,
    IMPLEMENTATION_COLOR_READ_TYPE: 0x8b9a,
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    NEAREST: 0x2600,
    CLAMP_TO_EDGE: 0x812f,
    UNPACK_FLIP_Y_WEBGL: 0x9240,
    UNPACK_ALIGNMENT: 0x0cf5,
    PACK_ALIGNMENT: 0x0d05,
    PACK_ROW_LENGTH: 0x0d02,
    PACK_SKIP_PIXELS: 0x0d04,
    PACK_SKIP_ROWS: 0x0d03,
    R32F: 0x822e,
    RED: 0x1903,
    FLOAT: 0x1406,
    R32UI: 0x8236,
    RED_INTEGER: 0x8d94,
    UNSIGNED_INT: 0x1405,
    RGBA8: 0x8058,
    RGBA: 0x1908,
    UNSIGNED_BYTE: 0x1401,
    RGBA32F: 0x8814,
    FRAMEBUFFER: 0x8d40,
    RENDERBUFFER: 0x8d41,
    ARRAY_BUFFER: 0x8892,
    PIXEL_PACK_BUFFER: 0x88eb,
    STATIC_DRAW: 0x88e4,
    STREAM_READ: 0x88e1,
    DEPTH_COMPONENT32F: 0x8cac,
    COLOR_ATTACHMENT0: 0x8ce0,
    DEPTH_ATTACHMENT: 0x8d00,
    COLOR: 0x1800,
    NONE: 0,
    FRAMEBUFFER_COMPLETE: 0x8cd5,
    BLEND: 0x0be2,
    DEPTH_TEST: 0x0b71,
    CULL_FACE: 0x0b44,
    SCISSOR_TEST: 0x0c11,
    SYNC_GPU_COMMANDS_COMPLETE: 0x9117,
    ALREADY_SIGNALED: 0x911a,
    TIMEOUT_EXPIRED: 0x911b,
    CONDITION_SATISFIED: 0x911c,
    WAIT_FAILED: 0x911d,
    canvas,
    isContextLost: () => contextLost,
    setContextLost(lost: boolean) {
      contextLost = lost
    },
    getExtension(name: string): unknown {
      if (name === 'EXT_color_buffer_float') return colorBufferFloat ? {} : null
      if (name === 'EXT_blend_minmax') return blendMinmax ? { MIN_EXT: 0x8007, MAX_EXT: 0x8008 } : null
      if (name === 'EXT_float_blend') return floatBlend ? {} : null
      if (name === 'WEBGL_debug_renderer_info') return { UNMASKED_RENDERER_WEBGL: 0x9246 }
      return null
    },
    getParameter(pname: number): unknown {
      if (pname === 0x9246 || pname === 0x1f01) return renderer
      if (pname === 0x0d33) return 4096
      if (pname === 0x8b9b) return 0x1903
      if (pname === 0x8b9a) return 0x1406
      return null
    },
    createShader() {
      const s = { id: nextId++ }
      liveShaders.add(s)
      return s
    },
    shaderSource() {},
    compileShader() {
      counters.compileShader += 1
    },
    getShaderParameter(_s: object, pname: number) {
      return pname === 0x8b81 ? true : null
    },
    deleteShader(s: object) {
      if (liveShaders.delete(s)) counters.deleteShader += 1
    },
    createProgram() {
      const p = { id: nextId++ }
      livePrograms.add(p)
      return p
    },
    attachShader() {},
    detachShader() {},
    linkProgram() {
      counters.linkProgram += 1
    },
    getProgramParameter(_p: object, pname: number) {
      if (pname === 0x8b82) {
        counters.linkStatusChecks += 1
        return true
      }
      return null
    },
    isProgram(p: object) {
      return livePrograms.has(p)
    },
    deleteProgram(p: object) {
      if (livePrograms.delete(p)) counters.deleteProgram += 1
    },
    getUniformLocation(_p: object, name: string) {
      counters.getUniformLocation += 1
      return { name }
    },
    createTexture: () => {
      counters.createTexture += 1
      return { id: nextId++ }
    },
    bindTexture() {},
    activeTexture() {},
    texParameteri() {},
    pixelStorei() {},
    texImage2D() {},
    deleteTexture() {},
    createFramebuffer: () => {
      counters.createFramebuffer += 1
      return { id: nextId++ }
    },
    bindFramebuffer() {},
    framebufferTexture2D() {},
    framebufferRenderbuffer() {},
    drawBuffers() {},
    readBuffer() {},
    readPixels() {},
    checkFramebufferStatus() {
      counters.checkFramebufferStatus += 1
      return 0x8cd5
    },
    deleteFramebuffer() {},
    createRenderbuffer: () => ({ id: nextId++ }),
    bindRenderbuffer() {},
    renderbufferStorage() {},
    deleteRenderbuffer() {},
    createBuffer: () => ({ id: nextId++ }),
    bindBuffer() {},
    bufferData() {},
    getBufferSubData(_target: number, _offset: number, dst: ArrayBufferView) {
      if (dst instanceof Float32Array) {
        dst.fill(10)
      }
    },
    deleteBuffer() {},
    createVertexArray: () => ({ id: nextId++ }),
    bindVertexArray() {},
    enableVertexAttribArray() {},
    vertexAttribPointer() {},
    deleteVertexArray() {},
    fenceSync() {
      counters.fenceSync += 1
      const sync = { id: nextId++ }
      liveSyncs.add(sync)
      return sync
    },
    clientWaitSync(sync: object, flags: number, timeout: number) {
      counters.clientWaitSync += 1
      return options.clientWaitSyncHandler ? options.clientWaitSyncHandler(sync, flags, timeout) : 0x911a
    },
    deleteSync(sync: object) {
      if (liveSyncs.delete(sync)) counters.deleteSync += 1
    },
    flush() {},
    disable() {},
    colorMask() {},
    depthMask() {},
    clearBufferfv() {},
    clearBufferuiv() {},
    counters,
    livePrograms,
    liveShaders,
    liveSyncs,
    canvasCtrl: canvas,
  }
  return gl
}

// 6. `gpuProgramCache`, `createGpuReplaySession` caching, and `P0-3` early null in `createGpuPlaybackDriver`.
{

  // 6a. `acquireCachedGlProgram` caches programs & uniform locations and cleans up shaders immediately.
  {
    const mock = createMockGl()
    const gl = mock as unknown as WebGL2RenderingContext
    const p1 = acquireCachedGlProgram(gl, 'vs-1', 'fs-1')
    assert.ok(p1 !== null)
    assert.equal(mock.counters.compileShader, 2)
    assert.equal(mock.counters.linkProgram, 1)
    assert.equal(mock.counters.linkStatusChecks, 1)
    assert.equal(mock.liveShaders.size, 0, 'shaders must be detached and deleted immediately')
    assert.equal(getCachedGpuReplayProgramCount(gl), 1)

    const p2 = acquireCachedGlProgram(gl, 'vs-1', 'fs-1')
    assert.equal(p2, p1)
    assert.equal(mock.counters.compileShader, 2)
    assert.equal(mock.counters.linkProgram, 1)
    assert.equal(mock.counters.linkStatusChecks, 1)

    const u1 = p1!.getUniformLocation('uMoveTable')
    const u2 = p1!.getUniformLocation('uMoveTable')
    assert.equal(u1, u2)
    assert.equal(mock.counters.getUniformLocation, 1)

    // `!isProgram()` invalidates stale cache entry and recompiles cleanly
    mock.livePrograms.delete(p1!.program)
    const p3 = acquireCachedGlProgram(gl, 'vs-1', 'fs-1')
    assert.ok(p3 !== null && p3 !== p1)
    assert.equal(mock.counters.linkProgram, 2)

    // `isContextLost()` returns null and clears cache
    mock.setContextLost(true)
    assert.equal(acquireCachedGlProgram(gl, 'vs-1', 'fs-1'), null)
    assert.equal(getCachedGpuReplayProgramCount(gl), 0)
    mock.setContextLost(false)

    // `webglcontextlost` event invalidates and deletes programs
    assert.ok(acquireCachedGlProgram(gl, 'vs-2', 'fs-2') !== null)
    assert.equal(getCachedGpuReplayProgramCount(gl), 1)
    mock.canvasCtrl.dispatchLost()
    assert.equal(getCachedGpuReplayProgramCount(gl), 0)
    assert.equal(mock.livePrograms.size, 0)
  }

  // 6b. `createGpuReplaySession` caches programs & FBO checks across sessions, and `.dispose()` keeps 0 leaks.
  {
    const mock = createMockGl()
    const gl = mock as unknown as WebGL2RenderingContext
    const proj = newProject('cache-session-test', 'mm')
    const grid = createSimulationGrid(proj, { targetLongAxisCells: 40 })
    const table = createMoveTable(4)
    const slot = moveTableToolSlot(table, { toolType: 'flat_endmill', toolRadius: 3, vBitAngle: null })
    appendMoveTableEntry(table, { kind: 'cut', from: { x: 5, y: 5, z: 8 }, to: { x: 20, y: 5, z: 8 } }, slot)

    const s1 = createGpuReplaySession(gl, grid, { moveTable: table, recordWinners: true })
    assert.ok(s1 !== null)
    const afterFirstCompile = mock.counters.compileShader
    const afterFirstLink = mock.counters.linkProgram
    const afterFirstFboChecks = mock.counters.checkFramebufferStatus
    const cachedAfterFirst = getCachedGpuReplayProgramCount(gl)
    assert.ok(cachedAfterFirst > 0 && afterFirstFboChecks > 0)
    s1!.dispose()
    assert.deepEqual(s1!.getLiveResourceCounts(), {
      textures: 0,
      framebuffers: 0,
      renderbuffers: 0,
      buffers: 0,
      vertexArrays: 0,
      programs: 0,
      shaders: 0,
      syncs: 0,
    })
    assert.equal(getCachedGpuReplayProgramCount(gl), cachedAfterFirst, 'session.dispose() must keep cached programs')

    // Second session with same fboConfigKey reuses programs AND skips redundant checkFramebufferStatus
    const s2 = createGpuReplaySession(gl, grid, { moveTable: table, recordWinners: true })
    assert.ok(s2 !== null)
    assert.equal(mock.counters.compileShader, afterFirstCompile)
    assert.equal(mock.counters.linkProgram, afterFirstLink)
    assert.equal(mock.counters.checkFramebufferStatus, afterFirstFboChecks)
    s2!.dispose()

    // Different fboConfigKey (`recordWinners: false`) runs FBO completeness verification for that config once
    assert.equal(hasVerifiedFboConfig(gl, 'true:false:false'), false)
    const s3 = createGpuReplaySession(gl, grid, { moveTable: table, recordWinners: false })
    assert.ok(s3 !== null)
    assert.equal(hasVerifiedFboConfig(gl, 'true:false:false'), true)
    assert.ok(mock.counters.checkFramebufferStatus > afterFirstFboChecks)
    s3!.dispose()
    markVerifiedFboConfig(gl, 'custom-key')
    assert.equal(hasVerifiedFboConfig(gl, 'custom-key'), true)

    disposeCachedGpuReplayResources(gl)
    assert.equal(getCachedGpuReplayProgramCount(gl), 0)
    assert.equal(mock.livePrograms.size, 0)
  }

  // 6c. `P0-3`: `createGpuPlaybackDriver` returns null before allocating GPU resources on 9th tool or subdivided overflow.
  {
    const mock = createMockGl()
    const gl = mock as unknown as WebGL2RenderingContext
    const proj = newProject('p0-3-driver-guard', 'mm')
    const baseGrid = createSimulationGrid(proj, { targetLongAxisCells: 40 })
    const fullTable = createMoveTable(16)
    for (let i = 0; i < 8; i += 1) {
      moveTableToolSlot(fullTable, { toolType: 'flat_endmill', toolRadius: 1 + i * 0.5, vBitAngle: null })
    }
    baseGrid.moveTable = fullTable

    const driver9th = createGpuPlaybackDriver(
      gl,
      baseGrid,
      [{ kind: 'cut', from: { x: 5, y: 5, z: 5 }, to: { x: 20, y: 5, z: 5 } }],
      { toolType: 'flat_endmill', toolRadius: 99, vBitAngle: null },
    )
    assert.equal(driver9th, null)
    assert.equal(mock.counters.createTexture, 0, '9th-tool guard must return null before GPU texture allocation')
    assert.equal(mock.counters.createFramebuffer, 0, '9th-tool guard must return null before FBO allocation')

    // Subdivided move overflow (`maxSegmentLength` forcing table count > MOVE_TABLE_MAX_MOVES)
    const baseNearlyFull = createSimulationGrid(proj, { targetLongAxisCells: 40 })
    const nearTable = createMoveTable(MOVE_TABLE_MAX_MOVES)
    const s0 = moveTableToolSlot(nearTable, { toolType: 'flat_endmill', toolRadius: 2, vBitAngle: null })
    for (let i = 0; i < MOVE_TABLE_MAX_MOVES - 2; i += 1) {
      appendMoveTableEntry(nearTable, { kind: 'cut', from: { x: 5, y: 5, z: 5 }, to: { x: 6, y: 5, z: 5 } }, s0)
    }
    baseNearlyFull.moveTable = nearTable
    const driverOverflow = createGpuPlaybackDriver(
      gl,
      baseNearlyFull,
      [{ kind: 'cut', from: { x: 5, y: 5, z: 5 }, to: { x: 25, y: 5, z: 5 } }],
      { toolType: 'flat_endmill', toolRadius: 2, vBitAngle: null },
      { maxSegmentLength: 1 },
    )
    assert.equal(driverOverflow, null)
    assert.equal(mock.counters.createTexture, 0, 'Subdivided move overflow must return null before GPU allocation')
  }
}

// 7. `gpuDeferredReplay`: `canDeferSimulationToGpu`, `buildGpuDeferredSimulationResult`, & `materializeGpuDeferredGrid`.
{
  const hardwareGl = mockWebgl2Context()
  const blockProj = newProject('deferred-block', 'mm')
  blockProj.stock.profile = rectProfile(0, 0, 60, 40)
  blockProj.stock.thickness = 10
  const item: SimulationReplayItem = {
    operationId: 'op-pocket',
    operationName: 'Pocket',
    toolRef: 't1',
    toolType: 'flat_endmill',
    toolRadius: 3,
    vBitAngle: null,
    toolpath: {
      operationId: 'op-pocket',
      moves: [
        { kind: 'plunge', from: { x: 15, y: 15, z: 10 }, to: { x: 15, y: 15, z: 6 } },
        { kind: 'cut', from: { x: 15, y: 15, z: 6 }, to: { x: 45, y: 15, z: 6 } },
        { kind: 'cut', from: { x: 45, y: 15, z: 6 }, to: { x: 45, y: 25, z: 6 } },
      ],
      warnings: [],
      bounds: null,
    },
  }

  assert.equal(canDeferSimulationToGpu(hardwareGl, blockProj, [item], { targetLongAxisCells: 80 }), true)

  const deferred = buildGpuDeferredSimulationResult(blockProj, [item], { targetLongAxisCells: 80 })
  assert.equal(isGpuDeferredGrid(deferred.grid), true)
  assert.ok(deferred.grid.moveTable && deferred.grid.moveTable.count === 3)
  assert.ok(deferred.grid.tileArena && deferred.grid.tileArena.moveCount === 3)
  assert.equal(deferred.stats.removedCellCount, 0)
  // `P2-1` deferred CPU buffers: topZ/winners/edgeCrossings start empty/unallocated until materialized
  assert.equal(deferred.grid.topZ.length, 0)
  assert.equal(deferred.grid.winners, undefined)
  assert.equal(deferred.grid.edgeCrossings, undefined)

  const cpuRefGrid = createSimulationGrid(blockProj, { targetLongAxisCells: 80 })
  const { processedMoveCount } = replayItemsIntoGrid(cpuRefGrid, [item])
  const cpuRefStats = computeSimulationStats(cpuRefGrid, processedMoveCount)

  const matStats = materializeGpuDeferredGrid(deferred.grid)
  assert.deepEqual(matStats, cpuRefStats)
  assert.equal(isGpuDeferredGrid(deferred.grid), false)
  assert.equal(deferred.grid.topZ.length, cpuRefGrid.topZ.length)
  assert.ok(deferred.grid.winners && deferred.grid.edgeCrossings)
  assert.equal(deferred.grid.moveTable!.count, 3, 'materializeGpuDeferredGrid must not double-append moveTable')
  for (let i = 0; i < cpuRefGrid.topZ.length; i += 1) {
    assert.equal(deferred.grid.topZ[i], cpuRefGrid.topZ[i])
  }

  // Idempotent second call returns cached stats without replaying
  const matStats2 = materializeGpuDeferredGrid(deferred.grid)
  assert.equal(matStats2, matStats)
  assert.equal(materializeGpuDeferredGrid(cpuRefGrid), null)

  // Flat round bar (`!grid.winners`): keeps initialTopZ populated, preserves moveTable on materialization (`P1-6`)
  const barProj = newProject('deferred-bar', 'mm')
  barProj.stock = roundStock(24, 60, 'x', { x: 0, y: 0 })
  const barBounds = getStockBounds(barProj.stock)
  const flatRoundBar: FlatRoundBarDescriptor = {
    axis: 'x',
    radius: 12,
    pivot: 12,
    centre: (barBounds.minY + barBounds.maxY) / 2,
    length: 60,
  }
  assert.equal(canDeferSimulationToGpu(hardwareGl, barProj, [item], { targetLongAxisCells: 64, flatRoundBar }), true)
  const deferredBar = buildGpuDeferredSimulationResult(barProj, [item], { targetLongAxisCells: 64, flatRoundBar })
  assert.ok(deferredBar.grid.moveTable && deferredBar.grid.moveTable.count === 3)
  assert.equal(deferredBar.grid.tileArena, undefined)
  assert.equal(deferredBar.grid.topZ.length, 0)
  assert.ok(deferredBar.grid.initialTopZ && deferredBar.grid.initialTopZ.length > 0)
  const barMatStats = materializeGpuDeferredGrid(deferredBar.grid)
  assert.ok(barMatStats !== null)
  assert.ok(deferredBar.grid.topZ.length === deferredBar.grid.cols * deferredBar.grid.rows)
  assert.ok(deferredBar.grid.moveTable && deferredBar.grid.moveTable.count === 3, 'P1-6: flatRoundBar materialization must preserve moveTable for context restore')

  // Rejections on `canDeferSimulationToGpu`
  assert.equal(canDeferSimulationToGpu(null, blockProj, [item], { targetLongAxisCells: 80 }), false)
  assert.equal(canDeferSimulationToGpu(hardwareGl, blockProj, [], { targetLongAxisCells: 80 }), false)
  assert.equal(
    canDeferSimulationToGpu(hardwareGl, blockProj, [{
      ...item,
      toolpath: {
        operationId: 'op-rapid',
        moves: [{ kind: 'rapid', from: { x: 0, y: 0, z: 10 }, to: { x: 10, y: 10, z: 10 } }],
        warnings: [],
        bounds: null,
      },
    }], { targetLongAxisCells: 80 }),
    false,
  )
  assert.equal(
    canDeferSimulationToGpu(hardwareGl, blockProj, [item], {
      targetLongAxisCells: 80,
      wrap: { axis: 'x', period: 40 },
    }),
    false,
  )
  assert.equal(
    canDeferSimulationToGpu(hardwareGl, blockProj, [item], {
      targetLongAxisCells: 80,
      squareBar: {
        side: 20,
        frame: { axis: 'x', centre: 0, radius: 10, zero: 0, sheetStart: -Math.PI * 10, circumference: Math.PI * 20 },
      },
    }),
    false,
  )
  assert.equal(
    canDeferSimulationToGpu(hardwareGl, blockProj, [{ ...item, toolType: 'bowl_tray' }], { targetLongAxisCells: 80 }),
    false,
  )
  assert.equal(
    canDeferSimulationToGpu(hardwareGl, blockProj, [{ ...item, toolType: 'point_roundover' }], { targetLongAxisCells: 80 }),
    false,
  )
  const nineToolItems: SimulationReplayItem[] = Array.from({ length: 9 }, (_, i) => ({
    ...item,
    operationId: `op-${i}`,
    toolRef: `tool-${i}`,
    toolRadius: 1 + i * 0.5,
  }))
  assert.equal(canDeferSimulationToGpu(hardwareGl, blockProj, nineToolItems, { targetLongAxisCells: 80 }), false)

  const hugeMoveItem: SimulationReplayItem = {
    ...item,
    toolpath: {
      operationId: 'op-huge',
      moves: new Array(MOVE_TABLE_MAX_MOVES + 1).fill(item.toolpath.moves[1]),
      warnings: [],
      bounds: null,
    },
  }
  assert.equal(canDeferSimulationToGpu(hardwareGl, blockProj, [hugeMoveItem], { targetLongAxisCells: 80 }), false)

  const importedProj = { ...blockProj, stock: { ...blockProj.stock, sourceFeatureId: 'imported-1' } }
  assert.equal(canDeferSimulationToGpu(hardwareGl, importedProj, [item], { targetLongAxisCells: 80 }), false)

  const swiftGl = mockWebgl2Context({ renderer: 'ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)))' })
  assert.equal(canDeferSimulationToGpu(swiftGl, blockProj, [item], { targetLongAxisCells: 80 }), false)

  const g = globalThis as Record<string, unknown>
  const prevDisable = g.__pcDisableGpuCompute
  try {
    g.__pcDisableGpuCompute = true
    assert.equal(canDeferSimulationToGpu(hardwareGl, blockProj, [item], { targetLongAxisCells: 80 }), false)
  } finally {
    if (prevDisable === undefined) delete g.__pcDisableGpuCompute
    else g.__pcDisableGpuCompute = prevDisable
  }
}

// 8. Stream A3: `prewarmGpuReplayPrograms`, `scheduleGpuReplayProgramPrewarm`, `MessageChannel` fast PBO polling, and `session.dispose()` port cleanup.
{
  const proj = newProject('a3-prewarm-test', 'mm')
  const grid = createSimulationGrid(proj, { targetLongAxisCells: 40 })
  const table = createMoveTable(4)
  const slot = moveTableToolSlot(table, { toolType: 'flat_endmill', toolRadius: 3, vBitAngle: null })
  appendMoveTableEntry(table, { kind: 'cut', from: { x: 5, y: 5, z: 8 }, to: { x: 20, y: 5, z: 8 } }, slot)

  // 8a. `prewarmGpuReplayPrograms` compiles & caches exact replay shaders for both float-blend and depth fallback paths.
  {
    const mockBlend = createMockGl({ floatBlend: true })
    const glBlend = mockBlend as unknown as WebGL2RenderingContext
    const count = prewarmGpuReplayPrograms(glBlend, { outlinePassFragmentGlsl: OUTLINE_PASS_FRAGMENT_GLSL })
    assert.equal(count, 5)
    assert.equal(getCachedGpuReplayProgramCount(glBlend), 5)

    const compiledBeforeSession = mockBlend.counters.compileShader
    const linkedBeforeSession = mockBlend.counters.linkProgram
    const session = createGpuReplaySession(glBlend, grid, {
      moveTable: table,
      recordWinners: true,
      outlinePassFragmentGlsl: OUTLINE_PASS_FRAGMENT_GLSL,
    })
    assert.ok(session !== null)
    assert.equal(mockBlend.counters.compileShader, compiledBeforeSession, 'session must reuse prewarmed shaders')
    assert.equal(mockBlend.counters.linkProgram, linkedBeforeSession, 'session must reuse prewarmed programs')
    session!.dispose()
    disposeCachedGpuReplayResources(glBlend)

    const mockDepth = createMockGl({ floatBlend: false })
    const glDepth = mockDepth as unknown as WebGL2RenderingContext
    const depthCount = prewarmGpuReplayPrograms(glDepth)
    assert.equal(depthCount, 5)
    assert.equal(getCachedGpuReplayProgramCount(glDepth), 5)
    const depthCompileBefore = mockDepth.counters.compileShader
    const depthSession = createGpuReplaySession(glDepth, grid, {
      moveTable: table,
      recordWinners: true,
    })
    assert.ok(depthSession !== null)
    assert.equal(mockDepth.counters.compileShader, depthCompileBefore, 'depth-fallback session must reuse prewarmed shaders')
    depthSession!.dispose()
    disposeCachedGpuReplayResources(glDepth)

    // Gating checks: context lost, missing extensions, software GPU, disabled flag
    const lostMock = createMockGl()
    lostMock.setContextLost(true)
    assert.equal(prewarmGpuReplayPrograms(lostMock as unknown as WebGL2RenderingContext), 0)
    assert.equal(prewarmGpuReplayPrograms(createMockGl({ colorBufferFloat: false }) as unknown as WebGL2RenderingContext), 0)
    assert.equal(prewarmGpuReplayPrograms(createMockGl({ blendMinmax: false }) as unknown as WebGL2RenderingContext), 0)
    const swiftMock = createMockGl({ renderer: 'SwiftShader Device (Subzero)' })
    assert.equal(prewarmGpuReplayPrograms(swiftMock as unknown as WebGL2RenderingContext), 0)
    assert.equal(
      prewarmGpuReplayPrograms(swiftMock as unknown as WebGL2RenderingContext, { forceSoftwareGpu: true }),
      4,
    )
    disposeCachedGpuReplayResources(swiftMock as unknown as WebGL2RenderingContext)

    const g = globalThis as Record<string, unknown>
    const prevDisable = g.__pcDisableGpuCompute
    try {
      g.__pcDisableGpuCompute = true
      assert.equal(prewarmGpuReplayPrograms(glBlend), 0)
    } finally {
      if (prevDisable === undefined) delete g.__pcDisableGpuCompute
      else g.__pcDisableGpuCompute = prevDisable
    }
  }

  // 8b. `scheduleGpuReplayProgramPrewarm` incremental idle compilation & immediate cancellation.
  {
    const g = globalThis as Record<string, unknown>
    const prevRequestIdle = g.requestIdleCallback
    const prevCancelIdle = g.cancelIdleCallback
    let nextIdleId = 1
    const idleQueue = new Map<number, (deadline: { timeRemaining: () => number }) => void>()
    const cancelledIdleIds: number[] = []

    g.requestIdleCallback = (cb: (deadline: { timeRemaining: () => number }) => void) => {
      const id = nextIdleId++
      idleQueue.set(id, cb)
      return id
    }
    g.cancelIdleCallback = (id: number) => {
      cancelledIdleIds.push(id)
      idleQueue.delete(id)
    }

    try {
      const mock = createMockGl({ floatBlend: true })
      const gl = mock as unknown as WebGL2RenderingContext
      const cancel = scheduleGpuReplayProgramPrewarm(gl, { outlinePassFragmentGlsl: OUTLINE_PASS_FRAGMENT_GLSL })
      assert.equal(getCachedGpuReplayProgramCount(gl), 0, 'prewarm must defer compilation to idle slices')
      assert.equal(idleQueue.size, 1)

      // Slice 1 with 0 ms remaining compiles 1 program and queues next slice
      const [id1, cb1] = Array.from(idleQueue.entries())[0]
      idleQueue.delete(id1)
      cb1({ timeRemaining: () => 0 })
      assert.equal(getCachedGpuReplayProgramCount(gl), 1)
      assert.equal(idleQueue.size, 1)

      // Cancel immediately cancels pending idle callback and stops further compilation
      const [id2] = Array.from(idleQueue.entries())[0]
      cancel()
      assert.deepEqual(cancelledIdleIds, [id2])
      assert.equal(idleQueue.size, 0)
      assert.equal(getCachedGpuReplayProgramCount(gl), 1)

      // Slice with >= 4 ms remaining completes all remaining programs
      const mockFull = createMockGl({ floatBlend: true })
      const glFull = mockFull as unknown as WebGL2RenderingContext
      scheduleGpuReplayProgramPrewarm(glFull, { outlinePassFragmentGlsl: OUTLINE_PASS_FRAGMENT_GLSL })
      const [idFull, cbFull] = Array.from(idleQueue.entries())[0]
      idleQueue.delete(idFull)
      cbFull({ timeRemaining: () => 20 })
      assert.equal(getCachedGpuReplayProgramCount(glFull), 5)
      assert.equal(idleQueue.size, 0)
      disposeCachedGpuReplayResources(glFull)

      // Context loss stops remaining slices cleanly
      const mockLoss = createMockGl({ floatBlend: true })
      const glLoss = mockLoss as unknown as WebGL2RenderingContext
      scheduleGpuReplayProgramPrewarm(glLoss)
      const [idLoss, cbLoss] = Array.from(idleQueue.entries())[0]
      idleQueue.delete(idLoss)
      mockLoss.setContextLost(true)
      cbLoss({ timeRemaining: () => 20 })
      assert.equal(getCachedGpuReplayProgramCount(glLoss), 0)
      assert.equal(idleQueue.size, 0)
    } finally {
      if (prevRequestIdle === undefined) delete g.requestIdleCallback
      else g.requestIdleCallback = prevRequestIdle
      if (prevCancelIdle === undefined) delete g.cancelIdleCallback
      else g.cancelIdleCallback = prevCancelIdle
    }

    // `setTimeout(..., 0)` fallback + immediate cancel & AbortSignal
    const mockTimeout = createMockGl({ floatBlend: true })
    const glTimeout = mockTimeout as unknown as WebGL2RenderingContext
    const cancelTimeoutPrewarm = scheduleGpuReplayProgramPrewarm(glTimeout)
    cancelTimeoutPrewarm()
    await new Promise((r) => setTimeout(r, 15))
    assert.equal(getCachedGpuReplayProgramCount(glTimeout), 0)

    const controller = new AbortController()
    scheduleGpuReplayProgramPrewarm(glTimeout, { signal: controller.signal })
    await new Promise((r) => setTimeout(r, 40))
    assert.equal(getCachedGpuReplayProgramCount(glTimeout), 4)
    disposeCachedGpuReplayResources(glTimeout)
  }

  // 8c. `waitSyncNonBlocking` `MessageChannel` fast-poll (visible vs `document.hidden`) & `session.dispose()` port cleanup.
  {
    const g = globalThis as Record<string, unknown>
    const OrigMessageChannel = globalThis.MessageChannel
    const origSetTimeout = globalThis.setTimeout
    const origClearTimeout = globalThis.clearTimeout
    const prevDocument = g.document

    interface TrackedChannel {
      readonly channel: MessageChannel
      port1Closed: number
      port2Closed: number
    }
    const trackedChannels: TrackedChannel[] = []
    const timeoutDelays: number[] = []
    const clearedTimeouts: unknown[] = []

    class SpyMessageChannel extends OrigMessageChannel {
      constructor() {
        super()
        const entry: TrackedChannel = { channel: this, port1Closed: 0, port2Closed: 0 }
        trackedChannels.push(entry)
        const origClose1 = this.port1.close.bind(this.port1)
        const origClose2 = this.port2.close.bind(this.port2)
        this.port1.close = () => {
          entry.port1Closed += 1
          origClose1()
        }
        this.port2.close = () => {
          entry.port2Closed += 1
          origClose2()
        }
      }
    }

    g.MessageChannel = SpyMessageChannel
    g.setTimeout = ((fn: (...args: unknown[]) => void, delay?: number, ...args: unknown[]) => {
      timeoutDelays.push(delay ?? 0)
      return origSetTimeout(fn, delay, ...args)
    }) as typeof setTimeout
    g.clearTimeout = ((handle: ReturnType<typeof setTimeout>) => {
      clearedTimeouts.push(handle)
      return origClearTimeout(handle)
    }) as typeof clearTimeout

    try {
      // Visible tab (`document.hidden = false`): 2 `MessageChannel` fast ticks complete before `setTimeout` backoff.
      g.document = { hidden: false }
      let pollsVisibleFast = 0
      const mockVisibleFast = createMockGl({
        clientWaitSyncHandler: () => {
          pollsVisibleFast += 1
          return pollsVisibleFast >= 3 ? 0x911c : 0x911b // TIMEOUT twice, CONDITION_SATISFIED on 3rd (2nd fast tick)
        },
      })
      const sessionVisibleFast = createGpuReplaySession(mockVisibleFast as unknown as WebGL2RenderingContext, grid, {
        moveTable: table,
        recordWinners: false,
      })!
      assert.ok(sessionVisibleFast !== null)
      const statsVisibleFast = await sessionVisibleFast.readbackStatsAsync(grid, table.count)
      assert.ok(statsVisibleFast !== null)
      assert.equal(pollsVisibleFast, 3)
      assert.equal(trackedChannels.length, 1, 'visible tab must use MessageChannel fast-poll')
      assert.equal(timeoutDelays.length, 0, 'fast-poll completing in <= 2 ticks must avoid setTimeout')
      assert.equal(trackedChannels[0].channel.port1.onmessage, null)
      assert.equal(trackedChannels[0].port1Closed, 1)
      assert.equal(trackedChannels[0].port2Closed, 1)
      assert.equal(mockVisibleFast.liveSyncs.size, 0)
      sessionVisibleFast.dispose()
      disposeCachedGpuReplayResources(mockVisibleFast as unknown as WebGL2RenderingContext)

      // Visible tab falling through after 2 `MessageChannel` fast ticks into `1 -> 2 ms` `setTimeout` backoff.
      trackedChannels.length = 0
      timeoutDelays.length = 0
      let pollsFallthrough = 0
      const mockFallthrough = createMockGl({
        clientWaitSyncHandler: () => {
          pollsFallthrough += 1
          return pollsFallthrough >= 5 ? 0x911c : 0x911b // initial + 2 fast + 1ms + 2ms
        },
      })
      const sessionFallthrough = createGpuReplaySession(mockFallthrough as unknown as WebGL2RenderingContext, grid, {
        moveTable: table,
        recordWinners: false,
      })!
      const statsFallthrough = await sessionFallthrough.readbackStatsAsync(grid, table.count)
      assert.ok(statsFallthrough !== null)
      assert.equal(pollsFallthrough, 5)
      assert.equal(trackedChannels.length, 1)
      assert.deepEqual(timeoutDelays, [1, 2])
      assert.equal(trackedChannels[0].port1Closed, 1)
      assert.equal(trackedChannels[0].port2Closed, 1)
      sessionFallthrough.dispose()
      disposeCachedGpuReplayResources(mockFallthrough as unknown as WebGL2RenderingContext)

      // Hidden tab (`document.hidden === true`): skips `MessageChannel` straight to `setTimeout`.
      trackedChannels.length = 0
      timeoutDelays.length = 0
      g.document = { hidden: true }
      let pollsHidden = 0
      const mockHidden = createMockGl({
        clientWaitSyncHandler: () => {
          pollsHidden += 1
          return pollsHidden >= 2 ? 0x911c : 0x911b
        },
      })
      const sessionHidden = createGpuReplaySession(mockHidden as unknown as WebGL2RenderingContext, grid, {
        moveTable: table,
        recordWinners: false,
      })!
      const statsHidden = await sessionHidden.readbackStatsAsync(grid, table.count)
      assert.ok(statsHidden !== null)
      assert.equal(pollsHidden, 2)
      assert.equal(trackedChannels.length, 0, 'document.hidden must skip MessageChannel fast-poll')
      assert.deepEqual(timeoutDelays, [1])
      sessionHidden.dispose()
      disposeCachedGpuReplayResources(mockHidden as unknown as WebGL2RenderingContext)

      // `session.dispose()` during active `MessageChannel` wait immediately closes/nulls ports and settles waiter.
      trackedChannels.length = 0
      timeoutDelays.length = 0
      g.document = { hidden: false }
      const mockDisposeChannel = createMockGl({
        clientWaitSyncHandler: () => 0x911b, // always TIMEOUT_EXPIRED
      })
      const sessionDisposeChannel = createGpuReplaySession(mockDisposeChannel as unknown as WebGL2RenderingContext, grid, {
        moveTable: table,
        recordWinners: false,
      })!
      const pendingChannelRead = sessionDisposeChannel.readbackStatsAsync(grid, table.count)
      await Promise.resolve()
      assert.equal(trackedChannels.length, 1)
      sessionDisposeChannel.dispose()
      assert.equal(trackedChannels[0].channel.port1.onmessage, null, 'dispose() must null port1.onmessage immediately')
      assert.equal(trackedChannels[0].port1Closed, 1, 'dispose() must close port1 immediately')
      assert.equal(trackedChannels[0].port2Closed, 1, 'dispose() must close port2 immediately')
      assert.equal(mockDisposeChannel.liveSyncs.size, 0, 'dispose() must delete pending WebGLSync immediately')
      assert.equal(await pendingChannelRead, null, 'dispose() must settle pending sync waiter cleanly')
      disposeCachedGpuReplayResources(mockDisposeChannel as unknown as WebGL2RenderingContext)

      // `session.dispose()` during active `setTimeout` wait immediately clears timer and settles waiter.
      trackedChannels.length = 0
      timeoutDelays.length = 0
      clearedTimeouts.length = 0
      g.document = { hidden: true }
      const mockDisposeTimer = createMockGl({
        clientWaitSyncHandler: () => 0x911b,
      })
      const sessionDisposeTimer = createGpuReplaySession(mockDisposeTimer as unknown as WebGL2RenderingContext, grid, {
        moveTable: table,
        recordWinners: false,
      })!
      const pendingTimerRead = sessionDisposeTimer.readbackStatsAsync(grid, table.count)
      await Promise.resolve()
      assert.deepEqual(timeoutDelays, [1])
      sessionDisposeTimer.dispose()
      assert.equal(clearedTimeouts.length, 1, 'dispose() must clearTimeout immediately')
      assert.equal(mockDisposeTimer.liveSyncs.size, 0)
      assert.equal(await pendingTimerRead, null)
      disposeCachedGpuReplayResources(mockDisposeTimer as unknown as WebGL2RenderingContext)
    } finally {
      g.MessageChannel = OrigMessageChannel
      g.setTimeout = origSetTimeout
      g.clearTimeout = origClearTimeout
      if (prevDocument === undefined) delete g.document
      else g.document = prevDocument
    }
  }
}

console.log('gpuReplayMath.test.ts: PASS')
