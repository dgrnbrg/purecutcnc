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
 * Full WebGL2 GPU Heightfield Simulation Material Removal (Plan C2).
 *
 * Executes flat-block and `#1049` flat-round-bar material removal directly on
 * the viewport's WebGL2 context:
 * - Pass 1: Chunked (`65,536` moves/draw) instanced move-bbox quads reading
 *   `SimulationMoveTable` (`RGBA32F`) + `uniform vec4 uMoveTools[8]` +
 *   `uniform vec4 uMoveToolAux[8]` and evaluating `WINNER_CUT_GLSL`
 *   (`winnerShader.ts`, Seam 3) into `R32F` `topZ` via `MIN_EXT` blending
 *   (with `DEPTH_COMPONENT32F` `GL_LESS` fallback when `EXT_float_blend` is absent).
 * - Pass 2: Order-independent `#1209` `winners` (`R32UI`) gated by
 *   `DEPTH_COMPONENT32F` `GL_LESS` with lossless IEEE-754 mantissa bit-packing
 *   `0x3e800000u | ((7u - marginBand) << 21u) | (moveIndex & 0x1fffffu)`.
 * - Pass 3: GPU `#973` outline `edgeCrossings` (`RGBA8`) over `edgeMayBeStep`
 *   wall cells + GPU `outlineCorners` solve (`OUTLINE_PASS_FRAGMENT_GLSL`).
 * - Incremental forward playback seeks `[prevMove..nextMove)` without CPU
 *   re-uploads, plus non-blocking `PIXEL_PACK_BUFFER` (`gl.fenceSync` +
 *   `getBufferSubData`) async readback into `SimulationGrid` / stats using
 *   `gl.RED` when supported and persistent capacity-grown PBOs.
 *
 * Wrapped rotary (`around`), `#1016` square radial grids, `> MOVE_TABLE_MAX_MOVES`,
 * `> MOVE_TABLE_MAX_TOOLS`, profiled cutters (`bowl_tray`/`point_roundover`),
 * and WebGL-unavailable sessions stay on `#29` CPU `replay.ts`.
 */

import { effectiveFeed } from '../toolpaths/feed'
import type { ToolpathMove } from '../toolpaths/types'
import { EDGE_CROSSING_STRIDE } from './edgeCrossings'
import {
  MOVE_TABLE_MAX_TOOLS,
  MOVE_TABLE_STRIDE,
  WINNER_NONE,
  WINNER_UNKNOWN,
  appendMoveTableEntry,
  extendMoveTable,
  moveTableToolSlot,
  type MoveTableTool,
  type SimulationMoveTable,
} from './moveTable'
import type { PlaybackOptions, PlaybackPose, PlaybackToolInfo } from './playback'
import { SHALLOW_SLOPE_CELLS } from './stepThreshold'
import type {
  FlatRoundBarDescriptor,
  SimulationGrid,
  SimulationStats,
} from './types'
import {
  MOVE_TABLE_LOOKUP_GLSL,
  MOVE_TABLE_MAX_MOVES,
  MOVE_TABLE_TEXTURE_MAX_ROWS,
  MOVE_TABLE_TEXTURE_WIDTH,
  WINNER_CUT_GLSL,
  WINNER_NO_CUT,
} from './winnerShader'
import {
  acquireCachedGlProgram,
  disposeCachedGpuReplayResources,
  getCachedGpuReplayProgramCount,
  hasVerifiedFboConfig,
  markVerifiedFboConfig,
  type CachedGlProgram,
} from './gpuProgramCache'
import { packMoveToolAuxTuple, packMoveToolUniformTuple } from './winnerShading'

export {
  MOVE_TABLE_MAX_MOVES,
  disposeCachedGpuReplayResources,
  getCachedGpuReplayProgramCount,
}

const SOFTWARE_RENDERER_RE =
  /swiftshader|llvmpipe|microsoft basic render driver|basic render driver|software rasterizer|softpipe/i

export function isGpuComputeDisabled(): boolean {
  const g = globalThis as Record<string, unknown>
  return g.__pcDisableGpuCompute === true
}

export function isGpuComputeForceSoftwareEnabled(explicit?: boolean): boolean {
  if (explicit === true) return true
  const g = globalThis as Record<string, unknown>
  if (g.__pcForceGpuCompute === true) return true
  if (typeof process !== 'undefined' && process?.env?.PURECUT_FORCE_GPU_COMPUTE === '1') {
    return true
  }
  return false
}

export function isSoftwareRendererName(renderer: string | null | undefined): boolean {
  if (!renderer) return false
  return SOFTWARE_RENDERER_RE.test(renderer)
}

/** Maximum instanced move quads submitted in one `drawArraysInstanced` call. */
export const GPU_REPLAY_CHUNK_SIZE = 65_536

/** Maximum 21-bit move index packed losslessly into `DEPTH_COMPONENT32F`. */
export const GPU_REPLAY_MAX_MOVE_INDEX = (1 << 21) - 1

const _packBuffer = new ArrayBuffer(4)
const _packU32 = new Uint32Array(_packBuffer)
const _packF32 = new Float32Array(_packBuffer)

/**
 * Lossless IEEE-754 bit-pattern encoding for `#1209` `DEPTH_COMPONENT32F`
 * winner tie-breaking:
 *   `0x3e800000u | ((7u - marginBand) << 21u) | (moveIndex & 0x1fffffu)`
 * Spans `[0.25, 1.0)` with zero float mantissa aliasing across all
 * `marginBand ∈ 0..7` and `moveIndex ∈ 0..2,097,151`.
 */
export function encodeWinnerDepthBits(marginBand: number, moveIndex: number): number {
  if (!Number.isFinite(moveIndex) || moveIndex < 0 || moveIndex > GPU_REPLAY_MAX_MOVE_INDEX) {
    throw new RangeError(`encodeWinnerDepthBits: moveIndex ${moveIndex} out of 21-bit range [0, ${GPU_REPLAY_MAX_MOVE_INDEX}]`)
  }
  const band = Math.max(0, Math.min(7, Math.floor(marginBand)))
  const idx = Math.floor(moveIndex)
  return (0x3e800000 + ((7 - band) << 21) + idx) >>> 0
}

/**
 * Encode `(interiorMargin, maxToolRadius, moveIndex)` to the exact `Float32`
 * depth value written to `gl_FragDepth` in Pass 2.
 */
export function encodeWinnerDepth(interiorMargin: number, maxToolRadius: number, moveIndex: number): number {
  const norm = maxToolRadius > 1e-6 ? Math.max(0, Math.min(1, interiorMargin / maxToolRadius)) : 0
  const band = Math.max(0, Math.min(7, Math.floor(norm * 7.9999)))
  _packU32[0] = encodeWinnerDepthBits(band, moveIndex)
  return _packF32[0]
}

export interface MoveCellBBox {
  readonly colStart: number
  readonly colEnd: number
  readonly rowStart: number
  readonly rowEnd: number
  readonly empty: boolean
}

/**
 * Compute clamped grid cell bounds for a move's XY segment expanded by `radius`,
 * matching `applyMoveKernel`'s footprint plus optional cell padding.
 */
export function computeMoveCellBBox(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  radius: number,
  originX: number,
  originY: number,
  cellSize: number,
  cols: number,
  rows: number,
  padCells = 1,
): MoveCellBBox {
  const minX = Math.min(x0, x1) - radius
  const maxX = Math.max(x0, x1) + radius
  const minY = Math.min(y0, y1) - radius
  const maxY = Math.max(y0, y1) + radius
  const rawColStart = Math.floor((minX - originX) / cellSize) - padCells
  const rawColEnd = Math.floor((maxX - originX) / cellSize) + padCells
  const rawRowStart = Math.floor((minY - originY) / cellSize) - padCells
  const rawRowEnd = Math.floor((maxY - originY) / cellSize) + padCells
  const colStart = Math.max(0, rawColStart)
  const colEnd = Math.min(cols - 1, rawColEnd)
  const rowStart = Math.max(0, rawRowStart)
  const rowEnd = Math.min(rows - 1, rawRowEnd)
  return {
    colStart,
    colEnd,
    rowStart,
    rowEnd,
    empty: colStart > colEnd || rowStart > rowEnd,
  }
}

/** Pure numeric tuple matching `moveToolUniform` (`[code, radius, invSlope, tipRadius]`) via Seam 3 single source of truth. */
export function encodeMoveToolVec4(tool: MoveTableTool | undefined): [number, number, number, number] {
  return packMoveToolUniformTuple(tool)
}

/** Pure numeric tuple matching `moveToolAuxUniform` (`[cuttingLength, fluteTopRadius, 0, 0]`). */
export function encodeMoveToolAuxVec4(tool: MoveTableTool | undefined): [number, number, number, number] {
  return packMoveToolAuxTuple(tool)
}

/**
 * Pure `#1049` flat-round-bar initial heightfield generator (mirrors
 * `seedFlatRoundBarTopZ` in `grid.ts` for standalone unit tests & verification).
 */
export function buildFlatRoundBarSeedTopZ(
  grid: Pick<SimulationGrid, 'cols' | 'rows' | 'originX' | 'originY' | 'cellSize' | 'stockBottomZ'>,
  flatRoundBar: FlatRoundBarDescriptor,
): Float32Array {
  const out = new Float32Array(grid.cols * grid.rows)
  const rSq = flatRoundBar.radius * flatRoundBar.radius
  const acrossOrigin = flatRoundBar.axis === 'x' ? grid.originY : grid.originX
  const acrossCount = flatRoundBar.axis === 'x' ? grid.rows : grid.cols
  const acrossHeights = new Float32Array(acrossCount)
  for (let across = 0; across < acrossCount; across += 1) {
    const coord = acrossOrigin + (across + 0.5) * grid.cellSize
    const d = coord - flatRoundBar.centre
    const dSq = d * d
    acrossHeights[across] = dSq >= rSq ? grid.stockBottomZ : flatRoundBar.pivot + Math.sqrt(rSq - dSq)
  }
  for (let row = 0; row < grid.rows; row += 1) {
    for (let col = 0; col < grid.cols; col += 1) {
      const across = flatRoundBar.axis === 'x' ? row : col
      out[row * grid.cols + col] = acrossHeights[across]
    }
  }
  return out
}

export interface GpuSimulationEligibilityOptions {
  readonly squareBar?: unknown
  readonly flatRoundBar?: FlatRoundBarDescriptor
  readonly moveCount?: number
  readonly toolCount?: number
  readonly tools?: readonly MoveTableTool[]
  readonly playbackTool?: MoveTableTool
  readonly forceSoftwareGpu?: boolean
}

export interface GpuSimulationEligibilityResult {
  readonly eligible: boolean
  readonly reason?: string
  readonly hasFloatBlend: boolean
  readonly minExt: number
  readonly maxExt: number
  readonly renderer: string | null
}

function sameMoveTableTool(a: MoveTableTool, b: MoveTableTool): boolean {
  if (a.toolType !== b.toolType || a.toolRadius !== b.toolRadius || a.vBitAngle !== b.vBitAngle) {
    return false
  }
  if (a.taperedBall === b.taperedBall) return true
  if (!a.taperedBall || !b.taperedBall) return false
  return a.taperedBall.outerRadius === b.taperedBall.outerRadius
    && a.taperedBall.tipRadius === b.taperedBall.tipRadius
    && a.taperedBall.taperAngle === b.taperedBall.taperAngle
    && a.taperedBall.cuttingLength === b.taperedBall.cuttingLength
}

function findToolSlotReadonly(tools: readonly MoveTableTool[], tool: MoveTableTool): number {
  return tools.findIndex((entry) => sameMoveTableTool(entry, tool))
}

function readWebgl2RendererName(gl: WebGL2RenderingContext): string | null {
  try {
    const dbg = gl.getExtension('WEBGL_debug_renderer_info') as { UNMASKED_RENDERER_WEBGL: number } | null
    if (dbg) {
      const unmasked = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)
      if (typeof unmasked === 'string' && unmasked.length > 0) return unmasked
    }
    const renderer = gl.getParameter(gl.RENDERER)
    return typeof renderer === 'string' && renderer.length > 0 ? renderer : null
  } catch {
    return null
  }
}

/**
 * Evaluate whether GPU heightfield simulation can execute for `grid` on `gl`:
 * - Flat block or `#1049` flat round bar (rejects wrapped `around`, `#1016`
 *   square blank, and profiled cutters `bowl_tray`/`point_roundover`)
 * - Move count `<= MOVE_TABLE_MAX_MOVES` (`2,097,152`) and `<= 8` tool slots
 *   (including optional `playbackTool`)
 * - Live WebGL2 context with `EXT_color_buffer_float` + `EXT_blend_minmax`
 * - Non-blacklisted GPU (or explicit test force `__pcForceGpuCompute` / `forceSoftwareGpu`)
 */
export function evaluateGpuSimulationEligibility(
  gl: WebGL2RenderingContext | null | undefined,
  grid: Pick<SimulationGrid, 'cols' | 'rows' | 'wrap' | 'profiledCutterReplay' | 'moveTable'>,
  options: GpuSimulationEligibilityOptions = {},
): GpuSimulationEligibilityResult {
  const denied = (reason: string, renderer: string | null = null): GpuSimulationEligibilityResult => ({
    eligible: false,
    reason,
    hasFloatBlend: false,
    minExt: 0,
    maxExt: 0,
    renderer,
  })

  if (isGpuComputeDisabled()) return denied('GPU compute disabled by global flag')
  if (grid.wrap) return denied('wrapped rotary grid uses CPU replay')
  if (options.squareBar !== undefined) return denied('square blank uses CPU replay')
  if (grid.profiledCutterReplay) return denied('profiled cutter uses CPU replay')
  if (grid.cols <= 0 || grid.rows <= 0) return denied('empty grid')

  const moveCount = options.moveCount ?? grid.moveTable?.count ?? 0
  const moveRows = Math.max(1, Math.ceil((moveCount * 2) / MOVE_TABLE_TEXTURE_WIDTH))
  if (moveCount > MOVE_TABLE_MAX_MOVES || moveRows > MOVE_TABLE_TEXTURE_MAX_ROWS) {
    return denied(`moveCount ${moveCount} exceeds ${MOVE_TABLE_MAX_MOVES}`)
  }

  const tools = options.tools ?? grid.moveTable?.tools ?? []
  const toolCount = options.toolCount ?? tools.length
  if (toolCount > MOVE_TABLE_MAX_TOOLS) return denied(`toolCount ${toolCount} exceeds ${MOVE_TABLE_MAX_TOOLS}`)
  for (let i = 0; i < tools.length; i += 1) {
    const t = tools[i].toolType
    if (t === 'bowl_tray' || t === 'point_roundover') {
      return denied(`profiled cutter ${t} uses CPU replay`)
    }
  }
  if (options.playbackTool) {
    const pt = options.playbackTool.toolType
    if (pt === 'bowl_tray' || pt === 'point_roundover') {
      return denied(`profiled playback cutter ${pt} uses CPU replay`)
    }
    const existingTools = grid.moveTable?.tools ?? tools
    const hasSlot = findToolSlotReadonly(existingTools, options.playbackTool) >= 0
    if (!hasSlot && Math.max(toolCount, existingTools.length) + 1 > MOVE_TABLE_MAX_TOOLS) {
      return denied(`playbackTool exceeds ${MOVE_TABLE_MAX_TOOLS} tool slots`)
    }
  }

  if (!gl) return denied('WebGL2 context unavailable')
  if (typeof WebGL2RenderingContext !== 'undefined' && !(gl instanceof WebGL2RenderingContext)) {
    return denied('not a WebGL2 context')
  }
  if (typeof gl.isContextLost === 'function' && gl.isContextLost()) {
    return denied('WebGL2 context lost')
  }

  const renderer = readWebgl2RendererName(gl)
  const forceSoftware = isGpuComputeForceSoftwareEnabled(options.forceSoftwareGpu)
  if (isSoftwareRendererName(renderer) && !forceSoftware) {
    return denied(`software renderer rejected (${renderer ?? 'unknown'})`, renderer)
  }

  if (!gl.getExtension('EXT_color_buffer_float')) {
    return denied('EXT_color_buffer_float unsupported', renderer)
  }

  const blendExt = gl.getExtension('EXT_blend_minmax') as { MIN_EXT: number; MAX_EXT: number } | null
  const hasCoreMinMax = typeof gl.MIN === 'number' && typeof gl.MAX === 'number'
  if (!blendExt && !hasCoreMinMax) {
    return denied('EXT_blend_minmax unsupported', renderer)
  }
  const minExt = blendExt?.MIN_EXT ?? gl.MIN
  const maxExt = blendExt?.MAX_EXT ?? gl.MAX
  const hasFloatBlend = gl.getExtension('EXT_float_blend') !== null

  const maxTexSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE))
  if (!Number.isFinite(maxTexSize) || maxTexSize < MOVE_TABLE_TEXTURE_WIDTH || maxTexSize < Math.max(grid.cols, grid.rows)) {
    return denied(`MAX_TEXTURE_SIZE ${maxTexSize} insufficient`, renderer)
  }

  return {
    eligible: true,
    hasFloatBlend,
    minExt,
    maxExt,
    renderer,
  }
}

export function canUseGpuSimulation(
  gl: WebGL2RenderingContext | null | undefined,
  grid: Pick<SimulationGrid, 'cols' | 'rows' | 'wrap' | 'profiledCutterReplay' | 'moveTable'>,
  options: GpuSimulationEligibilityOptions = {},
): boolean {
  return evaluateGpuSimulationEligibility(gl, grid, options).eligible
}

// ── GLSL Shaders (Reusing WINNER_CUT_GLSL & MOVE_TABLE_LOOKUP_GLSL) ─────────

const MOVE_QUAD_VS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  precision highp int;

  in vec2 aCorner;

  uniform highp sampler2D uMoveTable;
  uniform vec4 uMoveTools[${MOVE_TABLE_MAX_TOOLS}];
  uniform int uMoveStart;
  uniform int uMoveCurrent;
  uniform float uMoveElapsed;
  uniform vec2 uOrigin;
  uniform float uCellSize;
  uniform ivec2 uGridSize;
  uniform int uPadCells;

  flat out int vMoveIndex;

  ${MOVE_TABLE_LOOKUP_GLSL}

  void main() {
    int moveIdx = uMoveStart + gl_InstanceID;
    vMoveIndex = moveIdx;
    if (moveIdx < 0 || moveIdx > uMoveCurrent) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    vec4 from = moveTableTexel(2 * moveIdx);
    vec4 to = moveTableTexel(2 * moveIdx + 1);
    vec4 tool = uMoveTools[clamp(int(from.w + 0.5), 0, ${MOVE_TABLE_MAX_TOOLS - 1})];
    float maxT = moveIdx == uMoveCurrent ? uMoveElapsed : 1.0;

    vec2 endXY = mix(from.xy, to.xy, maxT);
    float reach = tool.y;
    vec2 minXY = min(from.xy, endXY) - vec2(reach);
    vec2 maxXY = max(from.xy, endXY) + vec2(reach);

    ivec2 cMin = max(ivec2(0), ivec2(floor((minXY - uOrigin) / uCellSize)) - ivec2(uPadCells));
    ivec2 cMax = min(uGridSize - ivec2(1), ivec2(floor((maxXY - uOrigin) / uCellSize)) + ivec2(uPadCells));
    if (cMin.x > cMax.x || cMin.y > cMax.y) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    vec2 texelPos = vec2(cMin) + aCorner * vec2(cMax - cMin + ivec2(1));
    vec2 ndc = (texelPos / vec2(uGridSize)) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
  }
`

const PASS1_CUT_BLEND_FS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  precision highp int;

  uniform highp sampler2D uMoveTable;
  uniform vec4 uMoveTools[${MOVE_TABLE_MAX_TOOLS}];
  uniform vec4 uMoveToolAux[${MOVE_TABLE_MAX_TOOLS}];
  uniform int uMoveCurrent;
  uniform float uMoveElapsed;
  uniform vec2 uOrigin;
  uniform float uCellSize;
  uniform ivec2 uGridSize;
  uniform float uStockBottomZ;

  flat in int vMoveIndex;
  out float outTopZ;

  ${MOVE_TABLE_LOOKUP_GLSL}
  ${WINNER_CUT_GLSL}

  void main() {
    if (vMoveIndex < 0 || vMoveIndex > uMoveCurrent) discard;
    ivec2 cell = clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), uGridSize - ivec2(1));
    float px = uOrigin.x + (float(cell.x) + 0.5) * uCellSize;
    float py = uOrigin.y + (float(cell.y) + 0.5) * uCellSize;

    vec4 from = moveTableTexel(2 * vMoveIndex);
    vec4 to = moveTableTexel(2 * vMoveIndex + 1);
    int slot = clamp(int(from.w + 0.5), 0, ${MOVE_TABLE_MAX_TOOLS - 1});
    vec4 tool = uMoveTools[slot];
    vec4 aux = uMoveToolAux[slot];
    float maxT = vMoveIndex == uMoveCurrent ? uMoveElapsed : 1.0;

    float cut = winnerCutZAux(
      from.x, from.y, from.z,
      to.x, to.y, to.z,
      tool.x, tool.y, tool.z, tool.w, aux.x, aux.y,
      px, py, uStockBottomZ, maxT
    );
    if (cut >= ${(WINNER_NO_CUT * 0.5).toExponential()}) discard;
    outTopZ = cut;
  }
`

const PASS1_CUT_DEPTH_FS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  precision highp int;

  uniform highp sampler2D uMoveTable;
  uniform vec4 uMoveTools[${MOVE_TABLE_MAX_TOOLS}];
  uniform vec4 uMoveToolAux[${MOVE_TABLE_MAX_TOOLS}];
  uniform int uMoveCurrent;
  uniform float uMoveElapsed;
  uniform vec2 uOrigin;
  uniform float uCellSize;
  uniform ivec2 uGridSize;
  uniform float uStockBottomZ;
  uniform float uZMin;
  uniform float uInvZSpan;

  flat in int vMoveIndex;
  out float outTopZ;

  ${MOVE_TABLE_LOOKUP_GLSL}
  ${WINNER_CUT_GLSL}

  void main() {
    if (vMoveIndex < 0 || vMoveIndex > uMoveCurrent) discard;
    ivec2 cell = clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), uGridSize - ivec2(1));
    float px = uOrigin.x + (float(cell.x) + 0.5) * uCellSize;
    float py = uOrigin.y + (float(cell.y) + 0.5) * uCellSize;

    vec4 from = moveTableTexel(2 * vMoveIndex);
    vec4 to = moveTableTexel(2 * vMoveIndex + 1);
    int slot = clamp(int(from.w + 0.5), 0, ${MOVE_TABLE_MAX_TOOLS - 1});
    vec4 tool = uMoveTools[slot];
    vec4 aux = uMoveToolAux[slot];
    float maxT = vMoveIndex == uMoveCurrent ? uMoveElapsed : 1.0;

    float cut = winnerCutZAux(
      from.x, from.y, from.z,
      to.x, to.y, to.z,
      tool.x, tool.y, tool.z, tool.w, aux.x, aux.y,
      px, py, uStockBottomZ, maxT
    );
    if (cut >= ${(WINNER_NO_CUT * 0.5).toExponential()}) discard;
    gl_FragDepth = clamp((cut - uZMin) * uInvZSpan, 0.0, 1.0);
    outTopZ = cut;
  }
`

const FULLSCREEN_QUAD_VS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  in vec2 aCorner;
  void main() {
    gl_Position = vec4(aCorner * 2.0 - 1.0, 0.0, 1.0);
  }
`

const PASS1_DEPTH_SEED_FS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  precision highp int;
  uniform highp sampler2D uTopZ;
  uniform ivec2 uGridSize;
  uniform float uZMin;
  uniform float uInvZSpan;
  void main() {
    ivec2 cell = clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), uGridSize - ivec2(1));
    float h = texelFetch(uTopZ, cell, 0).r;
    gl_FragDepth = clamp((h - uZMin) * uInvZSpan, 0.0, 1.0);
  }
`

const PASS2_SEED_DEPTH_FS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  precision highp int;

  uniform highp sampler2D uPrevTopZ;
  uniform highp sampler2D uTopZ;
  uniform highp usampler2D uWinners;
  uniform highp sampler2D uMoveTable;
  uniform vec4 uMoveTools[${MOVE_TABLE_MAX_TOOLS}];
  uniform int uPrevMoveCurrent;
  uniform float uPrevMoveElapsed;
  uniform vec2 uOrigin;
  uniform float uCellSize;
  uniform ivec2 uGridSize;
  uniform float uMaxToolRadius;

  ${MOVE_TABLE_LOOKUP_GLSL}
  ${WINNER_CUT_GLSL}

  void main() {
    ivec2 cell = clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), uGridSize - ivec2(1));
    float prevZ = texelFetch(uPrevTopZ, cell, 0).r;
    float curZ = texelFetch(uTopZ, cell, 0).r;
    if (curZ < prevZ - max(1e-5, abs(prevZ) * 1e-5)) {
      gl_FragDepth = 1.0;
      return;
    }
    uint winner = texelFetch(uWinners, cell, 0).r;
    if (winner >= ${WINNER_UNKNOWN}u) {
      gl_FragDepth = 1.0;
      return;
    }
    int entry = int(winner);
    float px = uOrigin.x + (float(cell.x) + 0.5) * uCellSize;
    float py = uOrigin.y + (float(cell.y) + 0.5) * uCellSize;
    vec4 from = moveTableTexel(2 * entry);
    vec4 to = moveTableTexel(2 * entry + 1);
    vec4 tool = uMoveTools[clamp(int(from.w + 0.5), 0, ${MOVE_TABLE_MAX_TOOLS - 1})];
    float maxT = entry == uPrevMoveCurrent ? uPrevMoveElapsed : 1.0;
    float txy = winnerMoveT(from.x, from.y, to.x, to.y, px, py, maxT);
    vec2 closest = from.xy + (to.xy - from.xy) * txy;
    float reach = max(0.0, tool.y - length(vec2(px, py) - closest));
    float normMargin = clamp(reach / max(uMaxToolRadius, 1e-6), 0.0, 1.0);
    uint marginBand = uint(clamp(floor(normMargin * 7.9999), 0.0, 7.0));
    uint packed = 0x3e800000u + ((7u - marginBand) << 21u) + (winner & 0x1fffffu);
    gl_FragDepth = uintBitsToFloat(packed);
  }
`

const PASS2_WINNERS_FS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  precision highp int;

  uniform highp sampler2D uTopZ;
  uniform highp sampler2D uInitialTopZ;
  uniform highp sampler2D uMoveTable;
  uniform vec4 uMoveTools[${MOVE_TABLE_MAX_TOOLS}];
  uniform vec4 uMoveToolAux[${MOVE_TABLE_MAX_TOOLS}];
  uniform int uMoveCurrent;
  uniform float uMoveElapsed;
  uniform vec2 uOrigin;
  uniform float uCellSize;
  uniform ivec2 uGridSize;
  uniform float uStockBottomZ;
  uniform float uMaxToolRadius;

  flat in int vMoveIndex;
  layout(location = 0) out uint outWinner;

  ${MOVE_TABLE_LOOKUP_GLSL}
  ${WINNER_CUT_GLSL}

  void main() {
    if (vMoveIndex < 0 || vMoveIndex > uMoveCurrent) discard;
    ivec2 cell = clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), uGridSize - ivec2(1));
    float initZ = texelFetch(uInitialTopZ, cell, 0).r;
    float finalZ = texelFetch(uTopZ, cell, 0).r;
    if (initZ <= uStockBottomZ || finalZ >= initZ - 1e-6) discard;

    float px = uOrigin.x + (float(cell.x) + 0.5) * uCellSize;
    float py = uOrigin.y + (float(cell.y) + 0.5) * uCellSize;

    vec4 from = moveTableTexel(2 * vMoveIndex);
    vec4 to = moveTableTexel(2 * vMoveIndex + 1);
    int slot = clamp(int(from.w + 0.5), 0, ${MOVE_TABLE_MAX_TOOLS - 1});
    vec4 tool = uMoveTools[slot];
    vec4 aux = uMoveToolAux[slot];
    float maxT = vMoveIndex == uMoveCurrent ? uMoveElapsed : 1.0;

    float cut = winnerCutZAux(
      from.x, from.y, from.z,
      to.x, to.y, to.z,
      tool.x, tool.y, tool.z, tool.w, aux.x, aux.y,
      px, py, uStockBottomZ, maxT
    );
    float tol = max(1e-5, abs(finalZ) * 1e-5);
    if (cut >= ${(WINNER_NO_CUT * 0.5).toExponential()} || cut > finalZ + tol) discard;

    float txy = winnerMoveT(from.x, from.y, to.x, to.y, px, py, maxT);
    vec2 closest = from.xy + (to.xy - from.xy) * txy;
    float reach = max(0.0, tool.y - length(vec2(px, py) - closest));
    float normMargin = clamp(reach / max(uMaxToolRadius, 1e-6), 0.0, 1.0);
    uint marginBand = uint(clamp(floor(normMargin * 7.9999), 0.0, 7.0));
    uint packed = 0x3e800000u + ((7u - marginBand) << 21u) + (uint(vMoveIndex) & 0x1fffffu);
    gl_FragDepth = uintBitsToFloat(packed);
    outWinner = uint(vMoveIndex);
  }
`

const PASS3_CROSSINGS_FS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  precision highp int;

  uniform highp sampler2D uTopZ;
  uniform highp sampler2D uMoveTable;
  uniform vec4 uMoveTools[${MOVE_TABLE_MAX_TOOLS}];
  uniform vec4 uMoveToolAux[${MOVE_TABLE_MAX_TOOLS}];
  uniform int uMoveCurrent;
  uniform float uMoveElapsed;
  uniform vec2 uOrigin;
  uniform float uCellSize;
  uniform ivec2 uGridSize;
  uniform float uStockBottomZ;
  uniform int uAxis;

  flat in int vMoveIndex;
  layout(location = 0) out vec4 outCrossings;

  ${MOVE_TABLE_LOOKUP_GLSL}
  ${WINNER_CUT_GLSL}

  void main() {
    if (vMoveIndex < 0 || vMoveIndex > uMoveCurrent) discard;
    ivec2 cell = clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), uGridSize - ivec2(1));
    ivec2 stepVec = uAxis == 0 ? ivec2(1, 0) : ivec2(0, 1);
    ivec2 nbr = cell + stepVec;
    if (nbr.x >= uGridSize.x || nbr.y >= uGridSize.y) discard;

    float hOwner = texelFetch(uTopZ, cell, 0).r;
    float hNbr = texelFetch(uTopZ, nbr, 0).r;
    if (abs(hOwner - hNbr) <= 1e-9) discard;

    float hLow = min(hOwner, hNbr);
    float hHigh = max(hOwner, hNbr);
    bool throughA = hLow <= uStockBottomZ + 1e-6;
    if (!throughA && (hHigh - hLow) <= ${SHALLOW_SLOPE_CELLS.toFixed(4)} * uCellSize) discard;

    bool ownerIsLow = hOwner < hNbr;
    ivec2 cellA = ownerIsLow ? cell : nbr;
    ivec2 cellN = ownerIsLow ? nbr : cell;
    vec2 posA = uOrigin + (vec2(cellA) + 0.5) * uCellSize;
    vec2 posN = uOrigin + (vec2(cellN) + 0.5) * uCellSize;

    vec4 from = moveTableTexel(2 * vMoveIndex);
    vec4 to = moveTableTexel(2 * vMoveIndex + 1);
    int slot = clamp(int(from.w + 0.5), 0, ${MOVE_TABLE_MAX_TOOLS - 1});
    vec4 tool = uMoveTools[slot];
    vec4 aux = uMoveToolAux[slot];
    float maxT = vMoveIndex == uMoveCurrent ? uMoveElapsed : 1.0;

    float cutA = winnerCutZAux(
      from.x, from.y, from.z,
      to.x, to.y, to.z,
      tool.x, tool.y, tool.z, tool.w, aux.x, aux.y,
      posA.x, posA.y, uStockBottomZ, maxT
    );
    float tol = max(1e-5, abs(hLow) * 1e-5);
    if (cutA >= ${(WINNER_NO_CUT * 0.5).toExponential()} || cutA > hLow + tol) discard;

    float level = throughA ? uStockBottomZ + 1e-6 : 0.5 * (hLow + hHigh);
    float cutN = winnerCutZAux(
      from.x, from.y, from.z,
      to.x, to.y, to.z,
      tool.x, tool.y, tool.z, tool.w, aux.x, aux.y,
      posN.x, posN.y, uStockBottomZ, maxT
    );
    if (cutN <= level) discard;

    float lo = 0.0;
    float hi = 1.0;
    for (int iter = 0; iter < 12; iter += 1) {
      float mid = 0.5 * (lo + hi);
      vec2 pm = mix(posA, posN, mid);
      float cm = winnerCutZAux(
        from.x, from.y, from.z,
        to.x, to.y, to.z,
        tool.x, tool.y, tool.z, tool.w, aux.x, aux.y,
        pm.x, pm.y, uStockBottomZ, maxT
      );
      if (cm <= level) lo = mid;
      else hi = mid;
    }
    float fraction = 0.5 * (lo + hi);
    vec2 pc = mix(posA, posN, fraction);
    float tRef = winnerSweptTAux(
      from.x, from.y, from.z,
      to.x, to.y, to.z,
      tool.x, tool.y, tool.z, tool.w, aux.x, aux.y,
      pc.x, pc.y, maxT
    );
    vec2 segD = (to.xy - from.xy) * maxT;
    float refScale = maxT > 1e-9 ? tRef / maxT : 0.0;
    vec2 nVec = pc - (from.xy + segD * refScale);
    if (abs(nVec.x) <= 1e-12 && abs(nVec.y) <= 1e-12) {
      nVec = (to.z - from.z) * (to.xy - from.xy);
      if (abs(nVec.x) <= 1e-12 && abs(nVec.y) <= 1e-12) {
        nVec = posN - posA;
      }
    }
    float turn = atan(nVec.y, nVec.x) / 6.283185307179586;
    if (turn < 0.0) turn += 1.0;
    float angleByte = mod(floor(turn * 256.0 + 0.5), 256.0);
    float fromOwner = ownerIsLow ? fraction : (1.0 - fraction);
    float posByte = 1.0 + floor(clamp(fromOwner, 0.0, 1.0) * 254.0 + 0.5);

    gl_FragDepth = 1.0 - clamp(fraction, 0.0, 1.0) * 0.999;
    outCrossings = uAxis == 0
      ? vec4(posByte / 255.0, angleByte / 255.0, 0.0, 0.0)
      : vec4(0.0, 0.0, posByte / 255.0, angleByte / 255.0);
  }
`

// ── WebGL2 Resource Tracking & Compilation Helpers ──────────────────────────

export interface GpuReplayResourceCounts {
  readonly textures: number
  readonly framebuffers: number
  readonly renderbuffers: number
  readonly buffers: number
  readonly vertexArrays: number
  readonly programs: number
  readonly shaders: number
  readonly syncs: number
}

class TrackedGlResources {
  readonly textures: WebGLTexture[] = []
  readonly framebuffers: WebGLFramebuffer[] = []
  readonly renderbuffers: WebGLRenderbuffer[] = []
  readonly buffers: WebGLBuffer[] = []
  readonly vertexArrays: WebGLVertexArrayObject[] = []
  readonly programs: WebGLProgram[] = []
  readonly shaders: WebGLShader[] = []
  readonly syncs = new Set<WebGLSync>()
  readonly syncWaiterCleanups = new Set<() => void>()
  disposed = false

  counts(): GpuReplayResourceCounts {
    return {
      textures: this.textures.length,
      framebuffers: this.framebuffers.length,
      renderbuffers: this.renderbuffers.length,
      buffers: this.buffers.length,
      vertexArrays: this.vertexArrays.length,
      programs: this.programs.length,
      shaders: this.shaders.length,
      syncs: this.syncs.size,
    }
  }

  createTexture2D(
    gl: WebGL2RenderingContext,
    width: number,
    height: number,
    internalFormat: number,
    format: number,
    type: number,
    data: ArrayBufferView | null = null,
  ): WebGLTexture | null {
    const tex = gl.createTexture()
    if (!tex) return null
    this.textures.push(tex)
    gl.bindTexture(gl.TEXTURE_2D, tex)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false)
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4)
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, width, height, 0, format, type, data)
    gl.bindTexture(gl.TEXTURE_2D, null)
    return tex
  }

  disposeAll(gl: WebGL2RenderingContext): void {
    if (this.disposed) return
    this.disposed = true
    for (const cleanup of Array.from(this.syncWaiterCleanups)) {
      try { cleanup() } catch { /* ignore */ }
    }
    this.syncWaiterCleanups.clear()
    try {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null)
      gl.bindRenderbuffer(gl.RENDERBUFFER, null)
      gl.bindVertexArray(null)
      gl.bindBuffer(gl.ARRAY_BUFFER, null)
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null)
      gl.bindTexture(gl.TEXTURE_2D, null)
    } catch {
      // Context may already be lost.
    }
    for (const sync of this.syncs) {
      try { gl.deleteSync(sync) } catch { /* ignore */ }
    }
    this.syncs.clear()
    for (const vao of this.vertexArrays) {
      try { gl.deleteVertexArray(vao) } catch { /* ignore */ }
    }
    this.vertexArrays.length = 0
    for (const fbo of this.framebuffers) {
      try { gl.deleteFramebuffer(fbo) } catch { /* ignore */ }
    }
    this.framebuffers.length = 0
    for (const rbo of this.renderbuffers) {
      try { gl.deleteRenderbuffer(rbo) } catch { /* ignore */ }
    }
    this.renderbuffers.length = 0
    for (const buf of this.buffers) {
      try { gl.deleteBuffer(buf) } catch { /* ignore */ }
    }
    this.buffers.length = 0
    for (const tex of this.textures) {
      try { gl.deleteTexture(tex) } catch { /* ignore */ }
    }
    this.textures.length = 0
    for (const prog of this.programs) {
      try { gl.deleteProgram(prog) } catch { /* ignore */ }
    }
    this.programs.length = 0
    for (const shader of this.shaders) {
      try { gl.deleteShader(shader) } catch { /* ignore */ }
    }
    this.shaders.length = 0
  }
}

export interface GpuReplayProgramPrewarmOptions {
  readonly outlinePassFragmentGlsl?: string
  readonly forceSoftwareGpu?: boolean
}

export interface GpuReplayProgramPrewarmScheduleOptions extends GpuReplayProgramPrewarmOptions {
  readonly signal?: AbortSignal
}

interface PrewarmProgramSpec {
  readonly vsSrc: string
  readonly fsSrc: string
}

function checkPrewarmGlCapability(
  gl: WebGL2RenderingContext | null | undefined,
  forceSoftwareGpu?: boolean,
): { ok: true; hasFloatBlend: boolean } | { ok: false } {
  if (isGpuComputeDisabled()) return { ok: false }
  if (!gl) return { ok: false }
  if (typeof WebGL2RenderingContext !== 'undefined' && !(gl instanceof WebGL2RenderingContext)) {
    return { ok: false }
  }
  if (typeof gl.isContextLost === 'function' && gl.isContextLost()) {
    return { ok: false }
  }
  const renderer = readWebgl2RendererName(gl)
  const forceSoftware = isGpuComputeForceSoftwareEnabled(forceSoftwareGpu)
  if (isSoftwareRendererName(renderer) && !forceSoftware) {
    return { ok: false }
  }
  if (!gl.getExtension('EXT_color_buffer_float')) {
    return { ok: false }
  }
  const blendExt = gl.getExtension('EXT_blend_minmax')
  const hasCoreMinMax = typeof gl.MIN === 'number' && typeof gl.MAX === 'number'
  if (!blendExt && !hasCoreMinMax) {
    return { ok: false }
  }
  return {
    ok: true,
    hasFloatBlend: gl.getExtension('EXT_float_blend') !== null,
  }
}

function buildPrewarmProgramSpecs(
  hasFloatBlend: boolean,
  outlinePassFragmentGlsl?: string,
): PrewarmProgramSpec[] {
  const specs: PrewarmProgramSpec[] = [
    {
      vsSrc: MOVE_QUAD_VS_GLSL,
      fsSrc: hasFloatBlend ? PASS1_CUT_BLEND_FS_GLSL : PASS1_CUT_DEPTH_FS_GLSL,
    },
  ]
  if (!hasFloatBlend) {
    specs.push({
      vsSrc: FULLSCREEN_QUAD_VS_GLSL,
      fsSrc: PASS1_DEPTH_SEED_FS_GLSL,
    })
  }
  specs.push(
    {
      vsSrc: MOVE_QUAD_VS_GLSL,
      fsSrc: PASS2_WINNERS_FS_GLSL,
    },
    {
      vsSrc: FULLSCREEN_QUAD_VS_GLSL,
      fsSrc: PASS2_SEED_DEPTH_FS_GLSL,
    },
    {
      vsSrc: MOVE_QUAD_VS_GLSL,
      fsSrc: PASS3_CROSSINGS_FS_GLSL,
    },
  )
  if (outlinePassFragmentGlsl) {
    specs.push({
      vsSrc: FULLSCREEN_QUAD_VS_GLSL,
      fsSrc: `#version 300 es\nprecision highp float;\nprecision highp int;\n${outlinePassFragmentGlsl}`,
    })
  }
  return specs
}

/**
 * Synchronously compile and cache GPU heightfield replay shader programs on `gl`
 * via `acquireCachedGlProgram`, returning the number of ready programs (or `0`
 * when GPU compute is disabled, context is lost, software-rendered without
 * `forceSoftwareGpu`, or required float/blend extensions are missing).
 */
export function prewarmGpuReplayPrograms(
  gl: WebGL2RenderingContext,
  options: GpuReplayProgramPrewarmOptions = {},
): number {
  const cap = checkPrewarmGlCapability(gl, options.forceSoftwareGpu)
  if (!cap.ok) return 0
  const specs = buildPrewarmProgramSpecs(cap.hasFloatBlend, options.outlinePassFragmentGlsl)
  let ready = 0
  for (let i = 0; i < specs.length; i += 1) {
    if (typeof gl.isContextLost === 'function' && gl.isContextLost()) {
      return 0
    }
    const compiled = acquireCachedGlProgram(gl, specs[i].vsSrc, specs[i].fsSrc)
    if (!compiled) {
      return typeof gl.isContextLost === 'function' && gl.isContextLost() ? 0 : ready
    }
    ready += 1
  }
  return ready
}

interface IdleDeadlineLike {
  timeRemaining(): number
}

interface IdleGlobalLike {
  requestIdleCallback?: (
    cb: (deadline: IdleDeadlineLike) => void,
    options?: { timeout?: number },
  ) => number
  cancelIdleCallback?: (handle: number) => void
}

/**
 * Schedule incremental GPU replay shader compilation across idle slices
 * (`requestIdleCallback` with `setTimeout(..., 0)` fallback) so ANGLE D3D11
 * HLSL compile stalls do not block initial viewport interaction.
 */
export function scheduleGpuReplayProgramPrewarm(
  gl: WebGL2RenderingContext,
  options: GpuReplayProgramPrewarmScheduleOptions = {},
): () => void {
  if (options.signal?.aborted) {
    return () => {}
  }
  const cap = checkPrewarmGlCapability(gl, options.forceSoftwareGpu)
  if (!cap.ok) {
    return () => {}
  }
  const specs = buildPrewarmProgramSpecs(cap.hasFloatBlend, options.outlinePassFragmentGlsl)
  if (specs.length === 0) {
    return () => {}
  }

  const idleGlobal = globalThis as IdleGlobalLike
  let index = 0
  let cancelled = false
  let idleHandle: number | null = null
  let timeoutHandle: ReturnType<typeof setTimeout> | null = null

  const detachAbort = (): void => {
    if (options.signal) {
      options.signal.removeEventListener('abort', cancel)
    }
  }

  const cancel = (): void => {
    if (cancelled) return
    cancelled = true
    if (idleHandle !== null && typeof idleGlobal.cancelIdleCallback === 'function') {
      idleGlobal.cancelIdleCallback(idleHandle)
      idleHandle = null
    }
    if (timeoutHandle !== null) {
      clearTimeout(timeoutHandle)
      timeoutHandle = null
    }
    detachAbort()
  }

  const runSlice = (deadline?: IdleDeadlineLike): void => {
    idleHandle = null
    timeoutHandle = null
    if (
      cancelled
      || options.signal?.aborted
      || isGpuComputeDisabled()
      || (typeof gl.isContextLost === 'function' && gl.isContextLost())
    ) {
      cancel()
      return
    }
    while (index < specs.length) {
      const spec = specs[index]
      index += 1
      const compiled = acquireCachedGlProgram(gl, spec.vsSrc, spec.fsSrc)
      if (!compiled || (typeof gl.isContextLost === 'function' && gl.isContextLost())) {
        cancel()
        return
      }
      if (!deadline || deadline.timeRemaining() < 4) {
        break
      }
    }
    if (index < specs.length && !cancelled && !options.signal?.aborted) {
      scheduleNext()
    } else {
      detachAbort()
    }
  }

  const scheduleNext = (): void => {
    if (cancelled || options.signal?.aborted) return
    if (typeof idleGlobal.requestIdleCallback === 'function') {
      idleHandle = idleGlobal.requestIdleCallback((deadline) => {
        runSlice(deadline)
      })
    } else {
      timeoutHandle = setTimeout(() => {
        runSlice()
      }, 0)
    }
  }

  if (options.signal) {
    options.signal.addEventListener('abort', cancel, { once: true })
  }
  scheduleNext()
  return cancel
}

function isBackgroundTab(): boolean {
  return typeof document !== 'undefined' && document.hidden === true
}

export interface GpuReplaySessionOptions {
  readonly moveTable?: SimulationMoveTable
  readonly outlinePassFragmentGlsl?: string
  readonly recordWinners?: boolean
  /** Seed `baseTopZTex`/`topZTex` from `grid.topZ` (e.g. `#1049` round-bar Op 2+ without base `moveTable`). */
  readonly seedFromGridTopZ?: boolean
  readonly forceSoftwareGpu?: boolean
  readonly onResetGlState?: () => void
}

export interface GpuReplayReadbackOptions {
  readonly signal?: AbortSignal
  readonly includeWinners?: boolean
  readonly includeCrossings?: boolean
}

export interface GpuReplaySession {
  readonly cols: number
  readonly rows: number
  readonly hasWinners: boolean
  readonly topZTex: WebGLTexture
  readonly winnersTex: WebGLTexture | null
  readonly edgeCrossingsTex: WebGLTexture
  readonly moveTableTex: WebGLTexture
  readonly outlineCornersTex: WebGLTexture | null
  readonly moveCount: number
  /** Execute material removal for `[0..moveIndex]` (full) or incremental forward `[prev..moveIndex]`. */
  executeTo(moveIndex: number, elapsedFraction: number): void
  /** Snapshot current GPU state as the base state (used when entering playback after base cuts). */
  snapshotBase(): void
  /** Restore GPU state to the base snapshot with zero CPU uploads. */
  resetToBase(): void
  /** Append or refresh move-table contents on the GPU (e.g., playback piece table). */
  syncMoveTable(table: SimulationMoveTable): void
  /** Refresh outline corners on GPU from `topZTex` and `edgeCrossingsTex`. */
  updateOutlineCorners(): void
  /** Non-blocking `PIXEL_PACK_BUFFER` (`gl.fenceSync` + `getBufferSubData`) readback into `grid`. */
  readbackIntoGridAsync(grid: SimulationGrid, options?: GpuReplayReadbackOptions): Promise<boolean>
  /** Non-blocking async PBO readback computing `SimulationStats` against `initialTopZ` / `stockTopZ`. */
  readbackStatsAsync(
    grid: Pick<SimulationGrid, 'cols' | 'rows' | 'stockTopZ' | 'initialTopZ'>,
    processedMoveCount: number,
    signal?: AbortSignal,
  ): Promise<SimulationStats | null>
  /** Synchronous readback helper (primarily for deterministic parity verification). */
  readbackIntoGridSync(grid: SimulationGrid, includeWinners?: boolean, includeCrossings?: boolean): void
  /** Live WebGL object counts owned by this session (0 after `.dispose()`). */
  getLiveResourceCounts(): GpuReplayResourceCounts
  dispose(): void
}

function restoreDefaultGlState(gl: WebGL2RenderingContext, onResetGlState?: () => void): void {
  gl.bindFramebuffer(gl.FRAMEBUFFER, null)
  gl.bindRenderbuffer(gl.RENDERBUFFER, null)
  gl.bindVertexArray(null)
  gl.bindBuffer(gl.ARRAY_BUFFER, null)
  gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null)
  for (let unit = 3; unit >= 0; unit -= 1) {
    gl.activeTexture(gl.TEXTURE0 + unit)
    gl.bindTexture(gl.TEXTURE_2D, null)
  }
  gl.disable(gl.BLEND)
  gl.disable(gl.DEPTH_TEST)
  gl.disable(gl.CULL_FACE)
  gl.disable(gl.SCISSOR_TEST)
  gl.colorMask(true, true, true, true)
  gl.depthMask(true)
  onResetGlState?.()
}

function buildMoveTableUploadData(table: SimulationMoveTable): { data: Float32Array; rows: number } {
  const rows = Math.max(1, Math.ceil((table.count * 2) / MOVE_TABLE_TEXTURE_WIDTH))
  const needed = rows * MOVE_TABLE_TEXTURE_WIDTH * 4
  if (table.data.length >= needed) {
    return { data: table.data.subarray(0, needed), rows }
  }
  const data = new Float32Array(needed)
  data.set(table.data.subarray(0, table.count * MOVE_TABLE_STRIDE))
  return { data, rows }
}

function packToolsFlat(tools: readonly MoveTableTool[]): {
  flat: Float32Array
  auxFlat: Float32Array
  maxRadius: number
} {
  const flat = new Float32Array(MOVE_TABLE_MAX_TOOLS * 4)
  const auxFlat = new Float32Array(MOVE_TABLE_MAX_TOOLS * 4)
  let maxRadius = 0
  for (let i = 0; i < MOVE_TABLE_MAX_TOOLS; i += 1) {
    const [c, r, s, tip] = encodeMoveToolVec4(tools[i])
    flat[i * 4] = c
    flat[i * 4 + 1] = r
    flat[i * 4 + 2] = s
    flat[i * 4 + 3] = tip
    const [cutLen, fluteTop, z, w] = encodeMoveToolAuxVec4(tools[i])
    auxFlat[i * 4] = cutLen
    auxFlat[i * 4 + 1] = fluteTop
    auxFlat[i * 4 + 2] = z
    auxFlat[i * 4 + 3] = w
    if (r > maxRadius) maxRadius = r
  }
  return { flat, auxFlat, maxRadius: Math.max(maxRadius, 1e-4) }
}

export function computeZBounds(
  grid: Pick<SimulationGrid, 'stockBottomZ' | 'stockTopZ'>,
  table: SimulationMoveTable,
): { zMin: number; invZSpan: number } {
  let zMin = grid.stockBottomZ
  let zMax = grid.stockTopZ
  for (let i = 0; i < table.count; i += 1) {
    const o = i * MOVE_TABLE_STRIDE
    const z0 = table.data[o + 2]
    const z1 = table.data[o + 6]
    if (z0 < zMin) zMin = z0
    if (z1 < zMin) zMin = z1
    if (z0 > zMax) zMax = z0
    if (z1 > zMax) zMax = z1
  }
  const span = Math.max(1e-4, zMax - zMin)
  const pad = Math.max(span * 0.01, Math.abs(zMin) * 1e-5, Math.abs(zMax) * 1e-5, 1e-4)
  return { zMin: zMin - pad, invZSpan: 1 / (span + 2 * pad) }
}

/**
 * Create a self-contained WebGL2 GPU simulation replay session for `grid` + `moveTable`.
 * Returns `null` cleanly if WebGL2 capabilities or FBO completeness fail.
 */
export function createGpuReplaySession(
  gl: WebGL2RenderingContext,
  grid: SimulationGrid,
  options: GpuReplaySessionOptions = {},
): GpuReplaySession | null {
  const table = options.moveTable ?? grid.moveTable
  if (!table) return null
  const elig = evaluateGpuSimulationEligibility(gl, grid, {
    moveCount: table.count,
    toolCount: table.tools.length,
    tools: table.tools,
    forceSoftwareGpu: options.forceSoftwareGpu,
  })
  if (!elig.eligible) return null

  const hasWinners = options.recordWinners !== undefined
    ? options.recordWinners
    : (grid.winners !== undefined || (!grid.wrap && !grid.initialTopZ && !grid.profiledCutterReplay))
  const res = new TrackedGlResources()
  const { cols, rows } = grid

  try {
    const pass1Program = acquireCachedGlProgram(
      gl,
      MOVE_QUAD_VS_GLSL,
      elig.hasFloatBlend ? PASS1_CUT_BLEND_FS_GLSL : PASS1_CUT_DEPTH_FS_GLSL,
    )
    const pass1DepthSeedProgram = elig.hasFloatBlend
      ? null
      : acquireCachedGlProgram(gl, FULLSCREEN_QUAD_VS_GLSL, PASS1_DEPTH_SEED_FS_GLSL)
    const pass2Program = hasWinners ? acquireCachedGlProgram(gl, MOVE_QUAD_VS_GLSL, PASS2_WINNERS_FS_GLSL) : null
    const pass2SeedProgram = hasWinners ? acquireCachedGlProgram(gl, FULLSCREEN_QUAD_VS_GLSL, PASS2_SEED_DEPTH_FS_GLSL) : null
    const pass3Program = acquireCachedGlProgram(gl, MOVE_QUAD_VS_GLSL, PASS3_CROSSINGS_FS_GLSL)
    const outlineProgram = options.outlinePassFragmentGlsl
      ? acquireCachedGlProgram(
          gl,
          FULLSCREEN_QUAD_VS_GLSL,
          `#version 300 es\nprecision highp float;\nprecision highp int;\n${options.outlinePassFragmentGlsl}`,
        )
      : null

    if (
      !pass1Program
      || (!elig.hasFloatBlend && !pass1DepthSeedProgram)
      || (hasWinners && (!pass2Program || !pass2SeedProgram))
      || !pass3Program
      || (options.outlinePassFragmentGlsl && !outlineProgram)
    ) {
      res.disposeAll(gl)
      restoreDefaultGlState(gl, options.onResetGlState)
      return null
    }

    const cellCount = cols * rows
    const hasInitialTopZ = Boolean(grid.initialTopZ && grid.initialTopZ.length === cellCount)
    const hasGridTopZ = grid.topZ.length === cellCount
    const canGpuClear = typeof gl.clearBufferfv === 'function' && typeof gl.clearBufferuiv === 'function'

    let initialUpload: Float32Array | null = null
    if (hasInitialTopZ) {
      initialUpload = grid.initialTopZ!
    } else if (!canGpuClear) {
      initialUpload = new Float32Array(cellCount).fill(grid.stockTopZ)
    }

    let seedUpload: Float32Array | null = null
    if (options.seedFromGridTopZ && hasGridTopZ) {
      seedUpload = grid.topZ
    } else if (hasInitialTopZ) {
      seedUpload = grid.initialTopZ!
    } else if (table.count === 0 && hasGridTopZ) {
      seedUpload = grid.topZ
    } else if (!canGpuClear) {
      seedUpload = initialUpload ?? new Float32Array(cellCount).fill(grid.stockTopZ)
    }

    const initialTopZTex = res.createTexture2D(gl, cols, rows, gl.R32F, gl.RED, gl.FLOAT, initialUpload)
    const baseTopZTex = res.createTexture2D(gl, cols, rows, gl.R32F, gl.RED, gl.FLOAT, seedUpload)
    const topZTex = res.createTexture2D(gl, cols, rows, gl.R32F, gl.RED, gl.FLOAT, seedUpload)
    const prevTopZTex = res.createTexture2D(gl, cols, rows, gl.R32F, gl.RED, gl.FLOAT, seedUpload)

    let initialWinnerUpload: Uint32Array | null = null
    if (hasWinners) {
      if (!hasInitialTopZ && hasGridTopZ && (options.seedFromGridTopZ || table.count === 0)) {
        let hasCutThroughSeed = false
        for (let i = 0; i < cellCount; i += 1) {
          if (grid.topZ[i] <= grid.stockBottomZ) {
            hasCutThroughSeed = true
            break
          }
        }
        if (hasCutThroughSeed || !canGpuClear) {
          initialWinnerUpload = new Uint32Array(cellCount).fill(WINNER_NONE)
          if (hasCutThroughSeed) {
            for (let i = 0; i < cellCount; i += 1) {
              if (grid.topZ[i] <= grid.stockBottomZ) initialWinnerUpload[i] = WINNER_UNKNOWN
            }
          }
        }
      } else if (!canGpuClear) {
        initialWinnerUpload = new Uint32Array(cellCount).fill(WINNER_NONE)
      }
    }

    const baseWinnersTex = hasWinners
      ? res.createTexture2D(gl, cols, rows, gl.R32UI, gl.RED_INTEGER, gl.UNSIGNED_INT, initialWinnerUpload)
      : null
    const winnersTex = hasWinners
      ? res.createTexture2D(gl, cols, rows, gl.R32UI, gl.RED_INTEGER, gl.UNSIGNED_INT, initialWinnerUpload)
      : null

    const hasSeedCrossings = Boolean(
      options.seedFromGridTopZ && grid.edgeCrossings && grid.edgeCrossings.length === cellCount * EDGE_CROSSING_STRIDE,
    )
    const seedCrossings = hasSeedCrossings
      ? new Uint8Array(grid.edgeCrossings!)
      : (canGpuClear ? null : new Uint8Array(cellCount * EDGE_CROSSING_STRIDE))
    const baseCrossingsTex = res.createTexture2D(gl, cols, rows, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, seedCrossings)
    const edgeCrossingsTex = res.createTexture2D(gl, cols, rows, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, seedCrossings)
    const outlineCornersTex = outlineProgram
      ? res.createTexture2D(gl, cols + 1, rows + 1, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, null)
      : null

    const tableUpload = buildMoveTableUploadData(table)
    let moveTableRows = tableUpload.rows
    const moveTableTex = res.createTexture2D(
      gl,
      MOVE_TABLE_TEXTURE_WIDTH,
      moveTableRows,
      gl.RGBA32F,
      gl.RGBA,
      gl.FLOAT,
      tableUpload.data,
    )

    const fboPass1 = gl.createFramebuffer()
    const fboDepthSeed = gl.createFramebuffer()
    const fboPass2 = hasWinners ? gl.createFramebuffer() : null
    const fboPass3 = gl.createFramebuffer()
    const fboOutline = outlineProgram ? gl.createFramebuffer() : null
    const fboCopy = gl.createFramebuffer()
    const depthRbo = gl.createRenderbuffer()
    const quadVbo = gl.createBuffer()
    const vao = gl.createVertexArray()
    const pboFloat = gl.createBuffer()
    const pboUint = hasWinners ? gl.createBuffer() : null
    const pboBytes = gl.createBuffer()

    if (
      !initialTopZTex || !baseTopZTex || !topZTex || !prevTopZTex
      || (hasWinners && (!baseWinnersTex || !winnersTex))
      || !baseCrossingsTex || !edgeCrossingsTex
      || (outlineProgram && !outlineCornersTex)
      || !moveTableTex
      || !fboPass1 || !fboDepthSeed || (hasWinners && !fboPass2) || !fboPass3 || (outlineProgram && !fboOutline) || !fboCopy
      || !depthRbo || !quadVbo || !vao || !pboFloat || (hasWinners && !pboUint) || !pboBytes
    ) {
      if (fboPass1) res.framebuffers.push(fboPass1)
      if (fboDepthSeed) res.framebuffers.push(fboDepthSeed)
      if (fboPass2) res.framebuffers.push(fboPass2)
      if (fboPass3) res.framebuffers.push(fboPass3)
      if (fboOutline) res.framebuffers.push(fboOutline)
      if (fboCopy) res.framebuffers.push(fboCopy)
      if (depthRbo) res.renderbuffers.push(depthRbo)
      if (quadVbo) res.buffers.push(quadVbo)
      if (vao) res.vertexArrays.push(vao)
      if (pboFloat) res.buffers.push(pboFloat)
      if (pboUint) res.buffers.push(pboUint)
      if (pboBytes) res.buffers.push(pboBytes)
      res.disposeAll(gl)
      restoreDefaultGlState(gl, options.onResetGlState)
      return null
    }

    res.framebuffers.push(fboPass1, fboDepthSeed, fboPass3, fboCopy)
    if (fboPass2) res.framebuffers.push(fboPass2)
    if (fboOutline) res.framebuffers.push(fboOutline)
    res.renderbuffers.push(depthRbo)
    res.buffers.push(quadVbo, pboFloat, pboBytes)
    if (pboUint) res.buffers.push(pboUint)
    res.vertexArrays.push(vao)

    gl.bindRenderbuffer(gl.RENDERBUFFER, depthRbo)
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT32F, cols, rows)
    gl.bindRenderbuffer(gl.RENDERBUFFER, null)

    const fboConfigKey = `${elig.hasFloatBlend}:${hasWinners}:${Boolean(outlineProgram)}`
    const needFboCheck = !hasVerifiedFboConfig(gl, fboConfigKey)

    gl.bindFramebuffer(gl.FRAMEBUFFER, fboPass1)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, topZTex, 0)
    if (!elig.hasFloatBlend) {
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRbo)
    }
    if (needFboCheck && gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      res.disposeAll(gl)
      restoreDefaultGlState(gl, options.onResetGlState)
      return null
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, fboDepthSeed)
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRbo)
    gl.drawBuffers([gl.NONE])
    if (needFboCheck && gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      res.disposeAll(gl)
      restoreDefaultGlState(gl, options.onResetGlState)
      return null
    }

    if (fboPass2 && winnersTex) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboPass2)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, winnersTex, 0)
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRbo)
      if (needFboCheck && gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        res.disposeAll(gl)
        restoreDefaultGlState(gl, options.onResetGlState)
        return null
      }
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, fboPass3)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, edgeCrossingsTex, 0)
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRbo)
    if (needFboCheck && gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      res.disposeAll(gl)
      restoreDefaultGlState(gl, options.onResetGlState)
      return null
    }

    if (fboOutline && outlineCornersTex) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboOutline)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, outlineCornersTex, 0)
      if (needFboCheck && gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        res.disposeAll(gl)
        restoreDefaultGlState(gl, options.onResetGlState)
        return null
      }
    }

    if (needFboCheck) {
      markVerifiedFboConfig(gl, fboConfigKey)
    }

    // Seed GPU textures directly when CPU buffers were deferred (`topZ.length === 0`).
    if (canGpuClear && (!initialUpload || !seedUpload || (hasWinners && !initialWinnerUpload) || !seedCrossings)) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboCopy)
      gl.disable(gl.SCISSOR_TEST)
      gl.colorMask(true, true, true, true)
      if (!initialUpload || !seedUpload) {
        const stockTopVec = new Float32Array([grid.stockTopZ, 0, 0, 1])
        const clearFloatTex = (tex: WebGLTexture): void => {
          gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0)
          gl.clearBufferfv(gl.COLOR, 0, stockTopVec)
        }
        if (!initialUpload) clearFloatTex(initialTopZTex)
        if (!seedUpload) {
          clearFloatTex(baseTopZTex)
          clearFloatTex(topZTex)
          clearFloatTex(prevTopZTex)
        }
      }
      if (hasWinners && !initialWinnerUpload && baseWinnersTex && winnersTex) {
        const winnerClearVec = new Uint32Array([WINNER_NONE, 0, 0, 0])
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, baseWinnersTex, 0)
        gl.clearBufferuiv(gl.COLOR, 0, winnerClearVec)
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, winnersTex, 0)
        gl.clearBufferuiv(gl.COLOR, 0, winnerClearVec)
      }
      if (!seedCrossings) {
        const zeroVec = new Float32Array([0, 0, 0, 0])
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, baseCrossingsTex, 0)
        gl.clearBufferfv(gl.COLOR, 0, zeroVec)
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, edgeCrossingsTex, 0)
        gl.clearBufferfv(gl.COLOR, 0, zeroVec)
      }
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0)
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null)

    // Shared unit quad VBO [0, 1]^2
    gl.bindBuffer(gl.ARRAY_BUFFER, quadVbo)
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW)
    gl.bindVertexArray(vao)
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0)
    gl.bindVertexArray(null)
    gl.bindBuffer(gl.ARRAY_BUFFER, null)

    let activeTable = table
    let toolsState = packToolsFlat(activeTable.tools)
    let zBounds = computeZBounds(grid, activeTable)
    let currentMoveIndex = -1
    let currentMoveFraction = 1
    let stateVersion = 0
    let disposed = false
    let redFloatReadbackSupported: boolean | null = null
    let statsReadBuffer: Float32Array | null = null
    const pboQueues = new Map<WebGLBuffer, Promise<void>>()
    const pboCapacities = new Map<WebGLBuffer, number>()
    let inFlightStats: { version: number; promise: Promise<SimulationStats | null> } | null = null

    const supportsRedFloatReadback = (): boolean => {
      if (redFloatReadbackSupported !== null) return redFloatReadbackSupported
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboCopy)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, topZTex, 0)
      if (typeof gl.readBuffer === 'function') {
        gl.readBuffer(gl.COLOR_ATTACHMENT0)
      }
      const fmt = gl.getParameter(gl.IMPLEMENTATION_COLOR_READ_FORMAT)
      const typ = gl.getParameter(gl.IMPLEMENTATION_COLOR_READ_TYPE)
      redFloatReadbackSupported = fmt === gl.RED && typ === gl.FLOAT
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0)
      gl.bindFramebuffer(gl.FRAMEBUFFER, null)
      return redFloatReadbackSupported
    }

    const ensurePboCapacity = (pbo: WebGLBuffer, neededBytes: number): void => {
      if ((pboCapacities.get(pbo) ?? 0) < neededBytes) {
        gl.bufferData(gl.PIXEL_PACK_BUFFER, neededBytes, gl.STREAM_READ)
        pboCapacities.set(pbo, neededBytes)
      }
    }

    const copyTextureGpu = (src: WebGLTexture, dst: WebGLTexture, w: number, h: number): void => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboCopy)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, src, 0)
      gl.readBuffer(gl.COLOR_ATTACHMENT0)
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, dst)
      gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, w, h)
      gl.bindTexture(gl.TEXTURE_2D, null)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0)
    }

    const bindMoveQuadUniforms = (
      prog: CachedGlProgram,
      moveStart: number,
      moveCurrent: number,
      moveElapsed: number,
      padCells: number,
    ): void => {
      gl.uniform1i(prog.getUniformLocation('uMoveTable'), 0)
      gl.uniform4fv(prog.getUniformLocation('uMoveTools'), toolsState.flat)
      const auxLoc = prog.getUniformLocation('uMoveToolAux')
      if (auxLoc) {
        gl.uniform4fv(auxLoc, toolsState.auxFlat)
      }
      gl.uniform1i(prog.getUniformLocation('uMoveStart'), moveStart)
      gl.uniform1i(prog.getUniformLocation('uMoveCurrent'), moveCurrent)
      gl.uniform1f(prog.getUniformLocation('uMoveElapsed'), moveElapsed)
      gl.uniform2f(prog.getUniformLocation('uOrigin'), grid.originX, grid.originY)
      gl.uniform1f(prog.getUniformLocation('uCellSize'), grid.cellSize)
      gl.uniform2i(prog.getUniformLocation('uGridSize'), cols, rows)
      gl.uniform1i(prog.getUniformLocation('uPadCells'), padCells)
    }

    const drawMoveRange = (
      prog: CachedGlProgram,
      startIdx: number,
      endIdx: number,
      moveCurrent: number,
      moveElapsed: number,
      padCells: number,
    ): void => {
      if (endIdx < startIdx) return
      const uStartLoc = prog.getUniformLocation('uMoveStart')
      bindMoveQuadUniforms(prog, startIdx, moveCurrent, moveElapsed, padCells)
      gl.bindVertexArray(vao)
      for (let chunkStart = startIdx; chunkStart <= endIdx; chunkStart += GPU_REPLAY_CHUNK_SIZE) {
        const count = Math.min(GPU_REPLAY_CHUNK_SIZE, endIdx - chunkStart + 1)
        gl.uniform1i(uStartLoc, chunkStart)
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count)
      }
      gl.bindVertexArray(null)
    }

    const updateOutlineCorners = (): void => {
      if (disposed || !outlineProgram || !fboOutline) return
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboOutline)
      gl.viewport(0, 0, cols + 1, rows + 1)
      gl.disable(gl.BLEND)
      gl.disable(gl.DEPTH_TEST)
      gl.disable(gl.SCISSOR_TEST)
      gl.colorMask(true, true, true, true)
      gl.useProgram(outlineProgram.program)
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, topZTex)
      gl.uniform1i(outlineProgram.getUniformLocation('uHeightfield'), 0)
      gl.activeTexture(gl.TEXTURE1)
      gl.bindTexture(gl.TEXTURE_2D, edgeCrossingsTex)
      gl.uniform1i(outlineProgram.getUniformLocation('uEdgeCrossings'), 1)
      gl.uniform1f(outlineProgram.getUniformLocation('uStockBottomZ'), grid.stockBottomZ)
      gl.uniform1f(outlineProgram.getUniformLocation('uCellSize'), grid.cellSize)
      gl.bindVertexArray(vao)
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
      gl.bindVertexArray(null)
      restoreDefaultGlState(gl, options.onResetGlState)
    }

    const executeRange = (targetMoveIndex: number, targetFraction: number): void => {
      if (disposed || gl.isContextLost()) return
      const maxValidMove = activeTable.count - 1
      const clampedTarget = Math.min(maxValidMove, targetMoveIndex)
      const clampedFrac = Math.max(0, Math.min(1, targetFraction))

      if (clampedTarget < 0) {
        stateVersion += 1
        inFlightStats = null
        copyTextureGpu(baseTopZTex, topZTex, cols, rows)
        if (hasWinners && baseWinnersTex && winnersTex) copyTextureGpu(baseWinnersTex, winnersTex, cols, rows)
        copyTextureGpu(baseCrossingsTex, edgeCrossingsTex, cols, rows)
        currentMoveIndex = -1
        currentMoveFraction = 1
        updateOutlineCorners()
        return
      }

      const isForward = currentMoveIndex >= 0
        && (clampedTarget > currentMoveIndex || (clampedTarget === currentMoveIndex && clampedFrac >= currentMoveFraction))

      let startIdx: number
      if (!isForward) {
        copyTextureGpu(baseTopZTex, topZTex, cols, rows)
        if (hasWinners && baseWinnersTex && winnersTex) copyTextureGpu(baseWinnersTex, winnersTex, cols, rows)
        copyTextureGpu(baseCrossingsTex, edgeCrossingsTex, cols, rows)
        startIdx = 0
      } else {
        startIdx = currentMoveFraction < 1 ? currentMoveIndex : currentMoveIndex + 1
        if (startIdx > clampedTarget) {
          return
        }
      }

      stateVersion += 1
      inFlightStats = null

      if (hasWinners) {
        copyTextureGpu(topZTex, prevTopZTex, cols, rows)
      }

      gl.viewport(0, 0, cols, rows)
      gl.disable(gl.CULL_FACE)
      gl.disable(gl.SCISSOR_TEST)
      gl.colorMask(true, true, true, true)

      // ── Pass 1: MIN_EXT (or depth-tested fallback) Material Removal ────────
      if (elig.hasFloatBlend) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, fboPass1)
        gl.disable(gl.DEPTH_TEST)
        gl.enable(gl.BLEND)
        gl.blendEquation(elig.minExt)
        gl.blendFunc(gl.ONE, gl.ONE)
      } else {
        // Depth-only seed FBO avoids sampling `topZTex` while bound as COLOR_ATTACHMENT0 (WebGL2 feedback loop).
        gl.bindFramebuffer(gl.FRAMEBUFFER, fboDepthSeed)
        gl.disable(gl.BLEND)
        gl.enable(gl.DEPTH_TEST)
        gl.depthMask(true)
        gl.depthFunc(gl.ALWAYS)
        gl.colorMask(false, false, false, false)
        gl.useProgram(pass1DepthSeedProgram!.program)
        gl.activeTexture(gl.TEXTURE0)
        gl.bindTexture(gl.TEXTURE_2D, topZTex)
        gl.uniform1i(pass1DepthSeedProgram!.getUniformLocation('uTopZ'), 0)
        gl.uniform2i(pass1DepthSeedProgram!.getUniformLocation('uGridSize'), cols, rows)
        gl.uniform1f(pass1DepthSeedProgram!.getUniformLocation('uZMin'), zBounds.zMin)
        gl.uniform1f(pass1DepthSeedProgram!.getUniformLocation('uInvZSpan'), zBounds.invZSpan)
        gl.bindVertexArray(vao)
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
        gl.bindVertexArray(null)
        gl.bindTexture(gl.TEXTURE_2D, null)

        gl.bindFramebuffer(gl.FRAMEBUFFER, fboPass1)
        gl.colorMask(true, true, true, true)
        gl.depthFunc(gl.LESS)
      }

      gl.useProgram(pass1Program.program)
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, moveTableTex)
      gl.uniform1f(pass1Program.getUniformLocation('uStockBottomZ'), grid.stockBottomZ)
      if (!elig.hasFloatBlend) {
        gl.uniform1f(pass1Program.getUniformLocation('uZMin'), zBounds.zMin)
        gl.uniform1f(pass1Program.getUniformLocation('uInvZSpan'), zBounds.invZSpan)
      }
      drawMoveRange(pass1Program, startIdx, clampedTarget, clampedTarget, clampedFrac, 1)

      // ── Pass 2: Order-Independent #1209 Winners (R32UI + DEPTH_COMPONENT32F) ─
      if (hasWinners && fboPass2 && pass2Program && pass2SeedProgram && winnersTex) {
        gl.disable(gl.BLEND)
        gl.enable(gl.DEPTH_TEST)
        gl.depthMask(true)

        if (isForward) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, fboDepthSeed)
          gl.colorMask(false, false, false, false)
          gl.depthFunc(gl.ALWAYS)
          gl.useProgram(pass2SeedProgram.program)
          gl.activeTexture(gl.TEXTURE0)
          gl.bindTexture(gl.TEXTURE_2D, prevTopZTex)
          gl.uniform1i(pass2SeedProgram.getUniformLocation('uPrevTopZ'), 0)
          gl.activeTexture(gl.TEXTURE1)
          gl.bindTexture(gl.TEXTURE_2D, topZTex)
          gl.uniform1i(pass2SeedProgram.getUniformLocation('uTopZ'), 1)
          gl.activeTexture(gl.TEXTURE2)
          gl.bindTexture(gl.TEXTURE_2D, winnersTex)
          gl.uniform1i(pass2SeedProgram.getUniformLocation('uWinners'), 2)
          gl.activeTexture(gl.TEXTURE3)
          gl.bindTexture(gl.TEXTURE_2D, moveTableTex)
          gl.uniform1i(pass2SeedProgram.getUniformLocation('uMoveTable'), 3)
          gl.uniform4fv(pass2SeedProgram.getUniformLocation('uMoveTools'), toolsState.flat)
          gl.uniform1i(pass2SeedProgram.getUniformLocation('uPrevMoveCurrent'), currentMoveIndex)
          gl.uniform1f(pass2SeedProgram.getUniformLocation('uPrevMoveElapsed'), currentMoveFraction)
          gl.uniform2f(pass2SeedProgram.getUniformLocation('uOrigin'), grid.originX, grid.originY)
          gl.uniform1f(pass2SeedProgram.getUniformLocation('uCellSize'), grid.cellSize)
          gl.uniform2i(pass2SeedProgram.getUniformLocation('uGridSize'), cols, rows)
          gl.uniform1f(pass2SeedProgram.getUniformLocation('uMaxToolRadius'), toolsState.maxRadius)
          gl.bindVertexArray(vao)
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
          gl.bindVertexArray(null)
          for (let unit = 3; unit >= 0; unit -= 1) {
            gl.activeTexture(gl.TEXTURE0 + unit)
            gl.bindTexture(gl.TEXTURE_2D, null)
          }
          gl.bindFramebuffer(gl.FRAMEBUFFER, fboPass2)
          gl.colorMask(true, true, true, true)
        } else {
          gl.bindFramebuffer(gl.FRAMEBUFFER, fboPass2)
          gl.clearBufferfv(gl.DEPTH, 0, new Float32Array([1.0]))
        }

        gl.depthFunc(gl.LESS)
        gl.useProgram(pass2Program.program)
        gl.activeTexture(gl.TEXTURE0)
        gl.bindTexture(gl.TEXTURE_2D, moveTableTex)
        gl.activeTexture(gl.TEXTURE1)
        gl.bindTexture(gl.TEXTURE_2D, topZTex)
        gl.uniform1i(pass2Program.getUniformLocation('uTopZ'), 1)
        gl.activeTexture(gl.TEXTURE2)
        gl.bindTexture(gl.TEXTURE_2D, initialTopZTex)
        gl.uniform1i(pass2Program.getUniformLocation('uInitialTopZ'), 2)
        gl.uniform1f(pass2Program.getUniformLocation('uStockBottomZ'), grid.stockBottomZ)
        gl.uniform1f(pass2Program.getUniformLocation('uMaxToolRadius'), toolsState.maxRadius)
        drawMoveRange(pass2Program, startIdx, clampedTarget, clampedTarget, clampedFrac, 1)
      }

      // ── Pass 3: GPU #973 Outline Edge Crossings (East & South) ──────────────
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboPass3)
      gl.disable(gl.BLEND)
      gl.enable(gl.DEPTH_TEST)
      gl.depthMask(true)
      gl.depthFunc(gl.LESS)

      gl.colorMask(true, true, true, true)
      if (!options.seedFromGridTopZ) {
        gl.clearBufferfv(gl.COLOR, 0, new Float32Array([0, 0, 0, 0]))
      }

      gl.useProgram(pass3Program.program)
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, moveTableTex)
      gl.activeTexture(gl.TEXTURE1)
      gl.bindTexture(gl.TEXTURE_2D, topZTex)
      gl.uniform1i(pass3Program.getUniformLocation('uTopZ'), 1)
      gl.uniform1f(pass3Program.getUniformLocation('uStockBottomZ'), grid.stockBottomZ)

      // East edges (R, G)
      gl.clearBufferfv(gl.DEPTH, 0, new Float32Array([1.0]))
      gl.colorMask(true, true, false, false)
      gl.uniform1i(pass3Program.getUniformLocation('uAxis'), 0)
      drawMoveRange(pass3Program, 0, clampedTarget, clampedTarget, clampedFrac, 1)

      // South edges (B, A)
      gl.clearBufferfv(gl.DEPTH, 0, new Float32Array([1.0]))
      gl.colorMask(false, false, true, true)
      gl.uniform1i(pass3Program.getUniformLocation('uAxis'), 1)
      drawMoveRange(pass3Program, 0, clampedTarget, clampedTarget, clampedFrac, 1)

      gl.colorMask(true, true, true, true)
      currentMoveIndex = clampedTarget
      currentMoveFraction = clampedFrac

      if (outlineProgram) {
        updateOutlineCorners()
      } else {
        restoreDefaultGlState(gl, options.onResetGlState)
      }
    }

    const waitSyncNonBlocking = (sync: WebGLSync, signal?: AbortSignal): Promise<boolean> => {
      return new Promise((resolve) => {
        let settled = false
        let delayMs = 1
        let fastTicksRemaining = 2
        let timerHandle: ReturnType<typeof setTimeout> | null = null
        let channel: MessageChannel | null = null

        const closeChannel = (): void => {
          if (!channel) return
          try {
            channel.port1.onmessage = null
          } catch {
            /* ignore */
          }
          try {
            channel.port1.close()
          } catch {
            /* ignore */
          }
          try {
            channel.port2.close()
          } catch {
            /* ignore */
          }
          channel = null
        }

        const finish = (ready: boolean): void => {
          if (timerHandle !== null) {
            clearTimeout(timerHandle)
            timerHandle = null
          }
          closeChannel()
          if (signal) {
            signal.removeEventListener('abort', onAbort)
          }
          res.syncWaiterCleanups.delete(cancelWaiter)
          if (res.syncs.delete(sync)) {
            try { gl.deleteSync(sync) } catch { /* ignore */ }
          }
          if (!settled) {
            settled = true
            resolve(ready)
          }
        }

        const cancelWaiter = (): void => {
          finish(false)
        }

        const onAbort = (): void => {
          finish(false)
        }

        const scheduleNext = (): void => {
          if (settled || disposed || signal?.aborted || gl.isContextLost()) {
            finish(false)
            return
          }
          if (fastTicksRemaining > 0 && !isBackgroundTab() && typeof MessageChannel !== 'undefined') {
            fastTicksRemaining -= 1
            try {
              if (!channel) {
                channel = new MessageChannel()
                channel.port1.onmessage = () => {
                  poll()
                }
              }
              channel.port2.postMessage(undefined)
              return
            } catch {
              closeChannel()
            }
          }
          closeChannel()
          const nextDelay = delayMs
          delayMs = Math.min(4, delayMs * 2)
          timerHandle = setTimeout(() => {
            timerHandle = null
            poll()
          }, nextDelay)
        }

        const poll = (): void => {
          if (settled || disposed || signal?.aborted || gl.isContextLost()) {
            finish(false)
            return
          }
          const status = gl.clientWaitSync(sync, 0, 0)
          if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED) {
            finish(true)
            return
          }
          if (status === gl.WAIT_FAILED) {
            finish(false)
            return
          }
          scheduleNext()
        }

        if (signal) {
          if (signal.aborted) {
            finish(false)
            return
          }
          signal.addEventListener('abort', onAbort, { once: true })
        }
        res.syncWaiterCleanups.add(cancelWaiter)
        poll()
      })
    }

    const readAttachmentSync = (
      tex: WebGLTexture,
      format: number,
      type: number,
      dst: ArrayBufferView,
    ): void => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboCopy)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0)
      gl.readBuffer(gl.COLOR_ATTACHMENT0)
      gl.pixelStorei(gl.PACK_ALIGNMENT, 4)
      gl.pixelStorei(gl.PACK_ROW_LENGTH, 0)
      gl.pixelStorei(gl.PACK_SKIP_PIXELS, 0)
      gl.pixelStorei(gl.PACK_SKIP_ROWS, 0)
      gl.readPixels(0, 0, cols, rows, format, type, dst)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0)
      gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    }

    const serializePbo = <T>(pbo: WebGLBuffer, run: () => Promise<T>): Promise<T> => {
      const prev = pboQueues.get(pbo) ?? Promise.resolve()
      const next = prev.then(run, run)
      pboQueues.set(pbo, next.then(() => undefined, () => undefined))
      return next
    }

    const readAttachmentAsync = (
      tex: WebGLTexture,
      pbo: WebGLBuffer,
      format: number,
      type: number,
      dst: ArrayBufferView,
      signal?: AbortSignal,
    ): Promise<boolean> => serializePbo(pbo, async () => {
      if (disposed || signal?.aborted || gl.isContextLost()) return false
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboCopy)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0)
      gl.readBuffer(gl.COLOR_ATTACHMENT0)
      gl.pixelStorei(gl.PACK_ALIGNMENT, 4)
      gl.pixelStorei(gl.PACK_ROW_LENGTH, 0)
      gl.pixelStorei(gl.PACK_SKIP_PIXELS, 0)
      gl.pixelStorei(gl.PACK_SKIP_ROWS, 0)
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo)
      ensurePboCapacity(pbo, dst.byteLength)
      gl.readPixels(0, 0, cols, rows, format, type, 0)
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0)
      gl.bindFramebuffer(gl.FRAMEBUFFER, null)

      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0)
      if (!sync) {
        restoreDefaultGlState(gl, options.onResetGlState)
        return false
      }
      res.syncs.add(sync)
      gl.flush()
      restoreDefaultGlState(gl, options.onResetGlState)

      const ready = await waitSyncNonBlocking(sync, signal)
      if (!ready || disposed || signal?.aborted || gl.isContextLost()) return false

      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo)
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, dst)
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null)
      return true
    })

    return {
      cols,
      rows,
      hasWinners,
      topZTex,
      winnersTex,
      edgeCrossingsTex,
      moveTableTex,
      outlineCornersTex,
      get moveCount() {
        return activeTable.count
      },
      executeTo(moveIndex: number, elapsedFraction: number) {
        executeRange(moveIndex, elapsedFraction)
      },
      snapshotBase() {
        if (disposed || gl.isContextLost()) return
        copyTextureGpu(topZTex, baseTopZTex, cols, rows)
        if (hasWinners && baseWinnersTex && winnersTex) {
          copyTextureGpu(winnersTex, baseWinnersTex, cols, rows)
        }
        copyTextureGpu(edgeCrossingsTex, baseCrossingsTex, cols, rows)
        currentMoveIndex = -1
        currentMoveFraction = 1
        restoreDefaultGlState(gl, options.onResetGlState)
      },
      resetToBase() {
        if (disposed || gl.isContextLost()) return
        stateVersion += 1
        inFlightStats = null
        copyTextureGpu(baseTopZTex, topZTex, cols, rows)
        if (hasWinners && baseWinnersTex && winnersTex) {
          copyTextureGpu(baseWinnersTex, winnersTex, cols, rows)
        }
        copyTextureGpu(baseCrossingsTex, edgeCrossingsTex, cols, rows)
        currentMoveIndex = -1
        currentMoveFraction = 1
        updateOutlineCorners()
      },
      syncMoveTable(nextTable: SimulationMoveTable) {
        if (disposed || gl.isContextLost()) return
        stateVersion += 1
        inFlightStats = null
        activeTable = nextTable
        toolsState = packToolsFlat(activeTable.tools)
        zBounds = computeZBounds(grid, activeTable)
        const nextUpload = buildMoveTableUploadData(nextTable)
        gl.activeTexture(gl.TEXTURE0)
        gl.bindTexture(gl.TEXTURE_2D, moveTableTex)
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false)
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4)
        if (nextUpload.rows === moveTableRows) {
          gl.texSubImage2D(
            gl.TEXTURE_2D, 0, 0, 0, MOVE_TABLE_TEXTURE_WIDTH, nextUpload.rows,
            gl.RGBA, gl.FLOAT, nextUpload.data,
          )
        } else {
          moveTableRows = nextUpload.rows
          gl.texImage2D(
            gl.TEXTURE_2D, 0, gl.RGBA32F, MOVE_TABLE_TEXTURE_WIDTH, moveTableRows, 0,
            gl.RGBA, gl.FLOAT, nextUpload.data,
          )
        }
        gl.bindTexture(gl.TEXTURE_2D, null)
      },
      updateOutlineCorners,
      async readbackIntoGridAsync(targetGrid: SimulationGrid, readOpts: GpuReplayReadbackOptions = {}): Promise<boolean> {
        const count = cols * rows
        if (targetGrid.topZ.length !== count) {
          targetGrid.topZ = new Float32Array(count)
        }
        const useRed = supportsRedFloatReadback()
        if (useRed) {
          const redFloat = new Float32Array(count)
          const okZ = await readAttachmentAsync(topZTex, pboFloat, gl.RED, gl.FLOAT, redFloat, readOpts.signal)
          if (!okZ) return false
          targetGrid.topZ.set(redFloat)
        } else {
          const rgbaFloat = new Float32Array(count * 4)
          const okZ = await readAttachmentAsync(topZTex, pboFloat, gl.RGBA, gl.FLOAT, rgbaFloat, readOpts.signal)
          if (!okZ) return false
          for (let i = 0; i < count; i += 1) {
            targetGrid.topZ[i] = rgbaFloat[i * 4]
          }
        }
        if (readOpts.includeWinners && hasWinners && winnersTex && pboUint) {
          if (!targetGrid.winners || targetGrid.winners.length !== count) {
            targetGrid.winners = new Uint32Array(count)
          }
          const rgbaUint = new Uint32Array(count * 4)
          const okW = await readAttachmentAsync(winnersTex, pboUint, gl.RGBA_INTEGER, gl.UNSIGNED_INT, rgbaUint, readOpts.signal)
          if (!okW) return false
          for (let i = 0; i < count; i += 1) {
            targetGrid.winners[i] = rgbaUint[i * 4]
          }
        }
        if (readOpts.includeCrossings) {
          if (!targetGrid.edgeCrossings || targetGrid.edgeCrossings.length !== count * EDGE_CROSSING_STRIDE) {
            targetGrid.edgeCrossings = new Uint8Array(count * EDGE_CROSSING_STRIDE)
          }
          const okC = await readAttachmentAsync(edgeCrossingsTex, pboBytes, gl.RGBA, gl.UNSIGNED_BYTE, targetGrid.edgeCrossings, readOpts.signal)
          if (!okC) return false
        }
        return true
      },
      readbackStatsAsync(
        statGrid: Pick<SimulationGrid, 'cols' | 'rows' | 'stockTopZ' | 'initialTopZ'>,
        processedMoveCount: number,
        signal?: AbortSignal,
      ): Promise<SimulationStats | null> {
        if (inFlightStats && inFlightStats.version === stateVersion && !signal?.aborted) {
          return inFlightStats.promise
        }
        const versionAtStart = stateVersion
        const count = cols * rows
        const promise = serializePbo(pboFloat, async (): Promise<SimulationStats | null> => {
          if (disposed || signal?.aborted || gl.isContextLost()) return null
          const useRed = supportsRedFloatReadback()
          const stride = useRed ? 1 : 4
          const neededFloats = count * stride
          if (!statsReadBuffer || statsReadBuffer.length !== neededFloats) {
            statsReadBuffer = new Float32Array(neededFloats)
          }
          const readFormat = useRed ? gl.RED : gl.RGBA

          gl.bindFramebuffer(gl.FRAMEBUFFER, fboCopy)
          gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, topZTex, 0)
          gl.readBuffer(gl.COLOR_ATTACHMENT0)
          gl.pixelStorei(gl.PACK_ALIGNMENT, 4)
          gl.pixelStorei(gl.PACK_ROW_LENGTH, 0)
          gl.pixelStorei(gl.PACK_SKIP_PIXELS, 0)
          gl.pixelStorei(gl.PACK_SKIP_ROWS, 0)
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pboFloat)
          ensurePboCapacity(pboFloat, statsReadBuffer.byteLength)
          gl.readPixels(0, 0, cols, rows, readFormat, gl.FLOAT, 0)
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null)
          gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0)
          gl.bindFramebuffer(gl.FRAMEBUFFER, null)

          const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0)
          if (!sync) {
            restoreDefaultGlState(gl, options.onResetGlState)
            return null
          }
          res.syncs.add(sync)
          gl.flush()
          restoreDefaultGlState(gl, options.onResetGlState)

          const ready = await waitSyncNonBlocking(sync, signal)
          if (!ready || disposed || signal?.aborted || gl.isContextLost()) return null

          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pboFloat)
          gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, statsReadBuffer)
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null)

          const baseline = statGrid.initialTopZ
          let removedCellCount = 0
          let minTopZ = statGrid.stockTopZ
          let maxRemovedDepth = 0
          if (useRed) {
            for (let i = 0; i < count; i += 1) {
              const z = statsReadBuffer[i]
              const start = baseline ? baseline[i] : statGrid.stockTopZ
              const removed = start - z
              if (removed > 1e-6) {
                removedCellCount += 1
                if (removed > maxRemovedDepth) maxRemovedDepth = removed
              }
              if (z < minTopZ) minTopZ = z
            }
          } else {
            for (let i = 0; i < count; i += 1) {
              const z = statsReadBuffer[i * 4]
              const start = baseline ? baseline[i] : statGrid.stockTopZ
              const removed = start - z
              if (removed > 1e-6) {
                removedCellCount += 1
                if (removed > maxRemovedDepth) maxRemovedDepth = removed
              }
              if (z < minTopZ) minTopZ = z
            }
          }
          return { removedCellCount, minTopZ, maxRemovedDepth, processedMoveCount }
        }).finally(() => {
          if (inFlightStats?.version === versionAtStart) inFlightStats = null
        })
        inFlightStats = { version: versionAtStart, promise }
        return promise
      },
      readbackIntoGridSync(targetGrid: SimulationGrid, includeWinners = true, includeCrossings = true): void {
        if (disposed || gl.isContextLost()) return
        const count = cols * rows
        if (targetGrid.topZ.length !== count) {
          targetGrid.topZ = new Float32Array(count)
        }
        if (supportsRedFloatReadback()) {
          const redFloat = new Float32Array(count)
          readAttachmentSync(topZTex, gl.RED, gl.FLOAT, redFloat)
          targetGrid.topZ.set(redFloat)
        } else {
          const rgbaFloat = new Float32Array(count * 4)
          readAttachmentSync(topZTex, gl.RGBA, gl.FLOAT, rgbaFloat)
          for (let i = 0; i < count; i += 1) {
            targetGrid.topZ[i] = rgbaFloat[i * 4]
          }
        }
        if (includeWinners && hasWinners && winnersTex) {
          if (!targetGrid.winners || targetGrid.winners.length !== count) {
            targetGrid.winners = new Uint32Array(count)
          }
          const rgbaUint = new Uint32Array(count * 4)
          readAttachmentSync(winnersTex, gl.RGBA_INTEGER, gl.UNSIGNED_INT, rgbaUint)
          for (let i = 0; i < count; i += 1) {
            targetGrid.winners[i] = rgbaUint[i * 4]
          }
        }
        if (includeCrossings) {
          if (!targetGrid.edgeCrossings || targetGrid.edgeCrossings.length !== count * EDGE_CROSSING_STRIDE) {
            targetGrid.edgeCrossings = new Uint8Array(count * EDGE_CROSSING_STRIDE)
          }
          readAttachmentSync(edgeCrossingsTex, gl.RGBA, gl.UNSIGNED_BYTE, targetGrid.edgeCrossings)
        }
        restoreDefaultGlState(gl, options.onResetGlState)
      },
      getLiveResourceCounts(): GpuReplayResourceCounts {
        return res.counts()
      },
      dispose() {
        if (disposed) return
        disposed = true
        pboCapacities.clear()
        statsReadBuffer = null
        res.disposeAll(gl)
        restoreDefaultGlState(gl, options.onResetGlState)
      },
    }
  } catch {
    res.disposeAll(gl)
    restoreDefaultGlState(gl, options.onResetGlState)
    return null
  }
}

// ── GPU Timeline Playback Driver (Zero CPU Cutting / Zero Texture Upload) ───

function moveLen(move: ToolpathMove): number {
  const dx = move.to.x - move.from.x
  const dy = move.to.y - move.from.y
  const dz = move.to.z - move.from.z
  return Math.hypot(dx, dy, dz)
}

function interpolateMovePoint(move: ToolpathMove, fraction: number): { x: number; y: number; z: number; a?: number } {
  const point: { x: number; y: number; z: number; a?: number } = {
    x: move.from.x + (move.to.x - move.from.x) * fraction,
    y: move.from.y + (move.to.y - move.from.y) * fraction,
    z: move.from.z + (move.to.z - move.from.z) * fraction,
  }
  if (move.from.a !== undefined && move.to.a !== undefined) {
    point.a = move.from.a + (move.to.a - move.from.a) * fraction
  }
  return point
}

function isMaterialCuttingMove(move: ToolpathMove): boolean {
  return move.kind === 'cut' || move.kind === 'plunge' || move.kind === 'lead_in' || move.kind === 'lead_out'
}

function subdividePlaybackMoves(moves: ToolpathMove[], maxSegmentLength: number): ToolpathMove[] {
  if (!(maxSegmentLength > 0) || moves.length === 0) return moves.slice()
  const out: ToolpathMove[] = []
  for (let i = 0; i < moves.length; i += 1) {
    const move = moves[i]
    const len = moveLen(move)
    if (len <= maxSegmentLength + 1e-9) {
      out.push(move)
      continue
    }
    const subdivisions = Math.ceil(len / maxSegmentLength)
    for (let s = 0; s < subdivisions; s += 1) {
      const t0 = s / subdivisions
      const t1 = (s + 1) / subdivisions
      out.push({
        ...move,
        from: interpolateMovePoint(move, t0),
        to: interpolateMovePoint(move, t1),
      })
    }
  }
  return out
}

export interface GpuPlaybackDriver {
  readonly liveGrid: SimulationGrid
  readonly moves: ToolpathMove[]
  readonly totalPathLength: number
  readonly session: GpuReplaySession
  advance(budget: number): boolean
  seekToDistance(target: number): boolean
  seekToFraction(fraction: number): boolean
  reset(): void
  isFinished(): boolean
  getDistanceTraveled(): number
  getPose(): PlaybackPose
  getWinnerProgress(): { index: number; fraction: number }
  dispose(): void
}

/**
 * Create a GPU-driven playback driver matching `PlaybackController`'s timeline
 * and pose semantics while executing material removal, `#1209` winners, and
 * `#973` edge crossings incrementally on the GPU.
 */
export function createGpuPlaybackDriver(
  gl: WebGL2RenderingContext,
  baseGrid: SimulationGrid,
  rawMoves: ToolpathMove[],
  tool: PlaybackToolInfo,
  options: PlaybackOptions & {
    outlinePassFragmentGlsl?: string
    recordWinners?: boolean
    forceSoftwareGpu?: boolean
    onResetGlState?: () => void
  } = {},
): GpuPlaybackDriver | null {
  if (tool.toolType === 'bowl_tray' || tool.toolType === 'point_roundover') {
    return null
  }
  const maxSegmentLength = options.maxSegmentLength ?? Math.max(tool.toolRadius * 1.5, 0.5)
  const moves = subdividePlaybackMoves(rawMoves, maxSegmentLength)
  const cuttingCount = moves.reduce((acc, m) => acc + (isMaterialCuttingMove(m) ? 1 : 0), 0)
  const baseCount = baseGrid.moveTable?.count ?? 0
  if (baseCount + cuttingCount > MOVE_TABLE_MAX_MOVES) {
    return null
  }
  const table = extendMoveTable(baseGrid.moveTable, cuttingCount)
  const slot = moveTableToolSlot(table, tool)
  if (slot < 0) {
    return null
  }
  const tableIndex = new Int32Array(moves.length)
  for (let i = 0; i < moves.length; i += 1) {
    tableIndex[i] = isMaterialCuttingMove(moves[i]) ? appendMoveTableEntry(table, moves[i], slot) : -1
  }
  let next = table.count
  for (let i = moves.length - 1; i >= 0; i -= 1) {
    if (tableIndex[i] < 0) tableIndex[i] = next
    else next = tableIndex[i]
  }

  const liveGrid: SimulationGrid = {
    ...baseGrid,
    topZ: new Float32Array(baseGrid.topZ),
    ...(baseGrid.edgeCrossings ? { edgeCrossings: new Uint8Array(baseGrid.edgeCrossings) } : {}),
    ...(baseGrid.winners ? { winners: new Uint32Array(baseGrid.winners) } : {}),
    moveTable: table,
  }

  const hasCpuSeedTopZ = baseGrid.topZ.length === baseGrid.cols * baseGrid.rows
  const recordWinners = options.recordWinners ?? (
    baseGrid.winners !== undefined || (!baseGrid.wrap && !baseGrid.initialTopZ && !baseGrid.profiledCutterReplay)
  )
  const session = createGpuReplaySession(gl, liveGrid, {
    moveTable: table,
    outlinePassFragmentGlsl: options.outlinePassFragmentGlsl,
    recordWinners,
    seedFromGridTopZ: baseCount === 0 && hasCpuSeedTopZ,
    forceSoftwareGpu: options.forceSoftwareGpu,
    onResetGlState: options.onResetGlState,
  })
  if (!session) return null

  if (baseCount > 0) {
    session.executeTo(baseCount - 1, 1)
    session.snapshotBase()
  }

  const totalPathLength = moves.reduce((sum, m) => sum + moveLen(m), 0)
  const referenceFeed = options.referenceFeedPerSecond && options.referenceFeedPerSecond > 0
    ? options.referenceFeedPerSecond
    : 0
  const plungeFeed = options.plungeFeedPerSecond && options.plungeFeedPerSecond > 0
    ? options.plungeFeedPerSecond
    : 0

  let moveIndex = 0
  let moveFraction = 0
  let distanceTraveled = 0
  let finished = moves.length === 0

  const feedRatioForMove = (move: ToolpathMove): number => {
    if (referenceFeed <= 0 || move.kind === 'rapid') return 1
    if (move.kind === 'plunge' && plungeFeed <= 0) return 1
    const feed = effectiveFeed(move.kind, move.feedScale, referenceFeed, plungeFeed)
    return Math.max(feed / referenceFeed, 1e-3)
  }

  const advanceToNextMove = (): void => {
    moveIndex += 1
    moveFraction = 0
    if (moveIndex >= moves.length) {
      moveIndex = Math.max(0, moves.length - 1)
      moveFraction = moves.length > 0 ? 1 : 0
      finished = true
    }
  }

  const getWinnerProgress = (): { index: number; fraction: number } => {
    if (finished || tableIndex.length === 0) return { index: table.count, fraction: 1 }
    const idx = tableIndex[moveIndex]
    return { index: idx, fraction: isMaterialCuttingMove(moves[moveIndex]) ? moveFraction : 0 }
  }

  const syncGpuToCurrentProgress = (): void => {
    if (finished) {
      session.executeTo(table.count - 1, 1)
      return
    }
    if (moves.length === 0) return
    const idx = tableIndex[moveIndex]
    const cutting = isMaterialCuttingMove(moves[moveIndex])
    if (cutting) {
      if (moveFraction > 1e-9) {
        session.executeTo(idx, moveFraction)
      } else if (idx > baseCount) {
        session.executeTo(idx - 1, 1)
      } else {
        session.resetToBase()
      }
    } else if (idx > baseCount) {
      session.executeTo(idx - 1, 1)
    } else {
      session.resetToBase()
    }
  }

  const step = (amount: number, feedScaled: boolean): boolean => {
    if (finished || amount <= 0) return false
    let remaining = amount
    let changed = false

    while (remaining > 0 && !finished) {
      const move = moves[moveIndex]
      const length = moveLen(move)
      if (length <= 1e-9) {
        if (isMaterialCuttingMove(move)) changed = true
        advanceToNextMove()
        continue
      }
      const ratio = feedScaled ? feedRatioForMove(move) : 1
      const available = length * (1 - moveFraction)
      const budgetToFinish = available / ratio
      if (remaining >= budgetToFinish - 1e-9) {
        if (isMaterialCuttingMove(move)) changed = true
        distanceTraveled += available
        remaining -= budgetToFinish
        advanceToNextMove()
      } else {
        const geometric = remaining * ratio
        moveFraction += geometric / length
        distanceTraveled += geometric
        if (isMaterialCuttingMove(move)) changed = true
        remaining = 0
      }
    }

    if (changed) {
      syncGpuToCurrentProgress()
    }
    return changed
  }

  return {
    liveGrid,
    moves,
    totalPathLength,
    session,
    advance(budget: number) {
      return step(budget, true)
    },
    seekToDistance(target: number) {
      const clampedTarget = Math.max(0, Math.min(totalPathLength, target))
      const delta = clampedTarget - distanceTraveled
      if (delta > 0 && !finished) {
        return step(delta, false)
      }
      if (delta >= -1e-9) return false
      session.resetToBase()
      moveIndex = 0
      moveFraction = 0
      distanceTraveled = 0
      finished = moves.length === 0
      if (clampedTarget > 0) {
        step(clampedTarget, false)
      }
      return true
    },
    seekToFraction(fraction: number) {
      return this.seekToDistance(fraction * totalPathLength)
    },
    reset() {
      session.resetToBase()
      moveIndex = 0
      moveFraction = 0
      distanceTraveled = 0
      finished = moves.length === 0
    },
    isFinished() {
      return finished
    },
    getDistanceTraveled() {
      return distanceTraveled
    },
    getPose(): PlaybackPose {
      if (moves.length === 0) return { x: 0, y: 0, z: 0, moveKind: null, feedScale: undefined }
      if (finished) {
        const last = moves[moves.length - 1]
        return {
          x: last.to.x,
          y: last.to.y,
          z: last.to.z,
          moveKind: last.kind,
          feedScale: last.feedScale,
          ...(last.to.a !== undefined ? { a: last.to.a } : {}),
        }
      }
      const move = moves[moveIndex]
      const p = interpolateMovePoint(move, moveFraction)
      return {
        x: p.x,
        y: p.y,
        z: p.z,
        moveKind: move.kind,
        feedScale: move.feedScale,
        ...(p.a !== undefined ? { a: p.a } : {}),
      }
    },
    getWinnerProgress,
    dispose() {
      session.dispose()
    },
  }
}
