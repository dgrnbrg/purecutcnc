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
 * 3D finish-surface feed adaptation (`'engagement'` and `'chip_load'` modes, S7).
 *
 * Pure O(1)-per-move physics pass reading live local axial stock `ap_local`
 * from `SurfaceInProcessStockMap` and slope `cos(theta)` from `HeightMap`:
 * - Computes `F_base = targetChipLoad * flutes * rpm` (never inventing feeds).
 * - Computes effective cutting radius `r_eff_chip` for spherical and tapered-ball
 *   cutters from contact height `h_chip = r_tip * (1 - cos(theta)) + ap_local`.
 * - Applies radial chip-thinning boost `CTF_radial <= 2.5` when enabled and `ae < r_eff_chip`.
 * - Suppresses boost and clamps overload `ap_local > ap_nominal` via `sqrt(ap_nominal / ap_local)`.
 * - Enforces Machine Max-Feed Ceiling Lock (`min(chipLoadMaxFeed, machineMaxFeedInUnits)`),
 *   capping `feedScale <= 1.0` with `chipLoadBoostNeedsMaxFeed` when no ceiling is configured.
 * - Quantizes onto `#498`/`#591` discrete rungs with immediate plug-entry drops,
 *   `>= 3 * cellSize` upward hysteresis, and G2/G3 arc preservation.
 */

import type { ComputeJob, ComputeJobResult, ComputeKernelInstance } from '../computePool/protocol'
import { machineMaxFeedInUnits, type MachineDefinition } from '../gcode/types'
import { effectiveToolTipRadius } from '../../taperedBallGeometry'
import type { Operation } from '../../types/project'
import type { Units } from '../../utils/units'
import { RAPID_CONTACT_SENTINEL } from './ballContactAnalyzer'
import { DiscreteFeedRungQuantizer, MAX_FEED_BOOST_SCALE } from './engagement'
import type { HeightMap } from './finishSurfaceParallel'
import { fingerprintHeightMap } from './exactCutterSupport'
import {
  SURFACE_KERNEL_IDS,
  runSurfaceKernelBatch,
  type SurfaceComputePoolProvider,
} from './surfaceParallelKernels'
import type { SurfaceInProcessStockMap } from './surfaceStockMap'
import type { NormalizedTool, ToolpathMove } from './types'
import type { ToolpathWarning } from './warningCodes'

export type FinishFeedMode = 'fixed' | 'engagement' | 'chip_load'

export const CHIP_LOAD_MAX_RADIAL_BOOST = MAX_FEED_BOOST_SCALE
export const DEFAULT_FINISH_SLOT_SCALE = 0.25
export const CHIP_LOAD_HYSTERESIS_CELL_MULTIPLIER = 3
const OVERLOAD_AP_NOISE_RATIO = 0.02

export interface ChipLoadToolInput extends Pick<NormalizedTool, 'type' | 'radius' | 'flutes' | 'vBitAngle' | 'taperedBall'> {
  readonly defaultChipLoad?: number
}

export interface ResolveChipLoadBaseFeedResult {
  readonly valid: boolean
  readonly baseFeed: number
  readonly chipLoad: number
}

export interface ResolveChipLoadMaxFeedResult {
  readonly effectiveMaxFeed: number
  readonly machineMaxFeed?: number
  readonly opMaxFeed?: number
}

export interface ResolveNominalFinishApOptions {
  readonly operation: Pick<Operation, 'stepdown'>
  readonly tool: Pick<NormalizedTool, 'type' | 'radius' | 'taperedBall'>
  readonly precedingStockToLeaveAxial?: number
  readonly nominalAp?: number
}

export interface ApplyFinishSurfaceChipLoadFeedInput {
  readonly moves: readonly ToolpathMove[]
  readonly operation: Operation
  readonly tool: ChipLoadToolInput
  readonly toolDefaultChipLoad?: number
  readonly units: Units
  readonly machine?: Pick<MachineDefinition, 'feedSpeed'> | null
  readonly heightMap?: HeightMap
  readonly stockMap?: SurfaceInProcessStockMap
  readonly stockTopZ?: number
  readonly precedingStockToLeaveAxial?: number
  readonly nominalAp?: number
  readonly nominalStepover?: number
  readonly slotScale?: number
  readonly cellSize?: number
  readonly upwardHoldDistance?: number
  readonly aeAtMove?: (move: ToolpathMove, index: number) => number | undefined
  readonly sampleApLocal?: (move: ToolpathMove, index: number) => number
  readonly sampleCosTheta?: (move: ToolpathMove, index: number) => number
}

export interface FinishSurfaceChipLoadFeedResult {
  readonly valid: boolean
  readonly applied: boolean
  readonly mode: FinishFeedMode
  readonly baseFeed: number
  readonly effectiveMaxFeed: number
  readonly moves: ToolpathMove[]
  readonly moveChipLoadRatio?: Uint8Array
  readonly warnings: ToolpathWarning[]
}

function isFedMove(move: ToolpathMove): boolean {
  return move.kind === 'cut' || move.kind === 'lead_in' || move.kind === 'lead_out'
}

/**
 * Resolve `F_base = targetChipLoad * flutes * rpm`.
 * Never invents feeds from `operation.feed` or defaults when missing or `<= 0`.
 */
export function resolveChipLoadBaseFeed(
  operation: Pick<Operation, 'targetChipLoad' | 'rpm'>,
  tool: Pick<ChipLoadToolInput, 'flutes' | 'defaultChipLoad'>,
  toolDefaultChipLoad?: number,
): ResolveChipLoadBaseFeedResult {
  const chipLoad = operation.targetChipLoad !== undefined
    ? operation.targetChipLoad
    : (tool.defaultChipLoad ?? toolDefaultChipLoad)
  const { flutes } = tool
  const { rpm } = operation
  if (
    chipLoad === undefined
    || !Number.isFinite(chipLoad)
    || chipLoad <= 0
    || !Number.isFinite(flutes)
    || flutes <= 0
    || !Number.isFinite(rpm)
    || rpm <= 0
  ) {
    return { valid: false, baseFeed: 0, chipLoad: 0 }
  }
  return {
    valid: true,
    baseFeed: chipLoad * flutes * rpm,
    chipLoad,
  }
}

/**
 * Resolve the effective base cutting feed for an operation in project units/min.
 * For `finish_surface` in `'chip_load'` mode, resolves `F_base = fz * flutes * rpm`
 * when valid; otherwise returns `operation.feed || tool?.defaultFeed || 0`.
 */
export function resolveOperationCutFeed(
  operation: Pick<Operation, 'kind' | 'finishFeedMode' | 'targetChipLoad' | 'rpm' | 'feed'>,
  tool: Pick<NormalizedTool, 'flutes' | 'defaultFeed' | 'defaultChipLoad'> | null | undefined,
): number {
  if (operation.kind === 'finish_surface' && operation.finishFeedMode === 'chip_load' && tool) {
    const base = resolveChipLoadBaseFeed(operation, tool)
    if (base.valid) {
      return base.baseFeed
    }
  }
  return operation.feed || tool?.defaultFeed || 0
}

/**
 * Resolve the effective cutting feed ceiling in project units/min:
 * `min(operation.chipLoadMaxFeed ?? Infinity, machineMaxFeedInUnits ?? Infinity)`.
 */
export function resolveChipLoadMaxFeed(options: {
  readonly operation: Pick<Operation, 'chipLoadMaxFeed'>
  readonly machine?: Pick<MachineDefinition, 'feedSpeed'> | null
  readonly units: Units
}): ResolveChipLoadMaxFeedResult {
  const machineMaxFeed = options.machine
    ? machineMaxFeedInUnits(options.machine, options.units)
    : undefined
  const rawOpMax = options.operation.chipLoadMaxFeed
  const opMaxFeed = rawOpMax !== undefined && Number.isFinite(rawOpMax) && rawOpMax > 0
    ? rawOpMax
    : undefined
  const effectiveMaxFeed = Math.min(
    opMaxFeed ?? Number.POSITIVE_INFINITY,
    machineMaxFeed ?? Number.POSITIVE_INFINITY,
  )
  return {
    effectiveMaxFeed,
    ...(machineMaxFeed !== undefined ? { machineMaxFeed } : {}),
    ...(opMaxFeed !== undefined ? { opMaxFeed } : {}),
  }
}

/**
 * Effective horizontal cutting radius `r_eff_chip` (`Contract 01 §4`) from
 * contact height `h_chip = r_tip * (1 - cos(theta)) + ap_local`.
 */
export function effectiveChipContactRadius(
  tool: Pick<ChipLoadToolInput, 'type' | 'radius' | 'vBitAngle' | 'taperedBall'>,
  cosTheta: number,
  apLocal: number,
): number {
  const safeAp = Number.isFinite(apLocal) && apLocal > 0 ? apLocal : 0
  const safeCos = Number.isFinite(cosTheta) ? Math.min(1, Math.max(0, cosTheta)) : 1

  if (tool.type === 'flat_endmill' || tool.type === 'bowl_tray') {
    return Math.max(1e-6, tool.radius)
  }
  if (tool.type === 'v_bit') {
    const includedDeg = Math.min(179, Math.max(1, tool.vBitAngle ?? 60))
    const halfRad = (includedDeg * Math.PI) / 360
    const rMin = 0.05 * tool.radius
    return Math.max(1e-6, Math.max(rMin, Math.min(tool.radius, safeAp * Math.tan(halfRad))))
  }

  const tapered = tool.type === 'tapered_ball_endmill' ? (tool.taperedBall ?? null) : null
  const rTip = Math.max(1e-6, tapered ? tapered.tipRadius : effectiveToolTipRadius(tool))
  const hChip = rTip * (1 - safeCos) + safeAp

  if (tapered !== null && hChip > tapered.tanHeight) {
    const tanB = 1 / tapered.cotBeta
    return Math.min(tapered.fluteTopRadius, tapered.tanRadius + (hChip - tapered.tanHeight) * tanB)
  }

  const cosTop = Math.max(0, safeCos - safeAp / rTip)
  return Math.max(0.05 * rTip, rTip * Math.sqrt(Math.max(0, 1 - cosTop * cosTop)))
}

/**
 * Radial chip-thinning compensation factor (`Contract 01 §4`):
 * `(!allowBoost || ae >= r_eff_chip) ? 1.0 : min(2.5, 1 / sqrt(max(1e-4, (ae / r_eff_chip) * (2 - ae / r_eff_chip))))`.
 */
export function radialChipThinningFactor(
  ae: number,
  rEffChip: number,
  allowBoost: boolean,
): number {
  if (
    !allowBoost
    || !Number.isFinite(ae)
    || ae <= 0
    || !Number.isFinite(rEffChip)
    || rEffChip <= 0
    || ae >= rEffChip
  ) {
    return 1.0
  }
  const ratio = ae / rEffChip
  return Math.min(
    CHIP_LOAD_MAX_RADIAL_BOOST,
    1 / Math.sqrt(Math.max(1e-4, ratio * (2 - ratio))),
  )
}

/**
 * Axial overload guard (`Contract 01 §4`):
 * `ap_local > ap_nominal ? clamp(sqrt(ap_nominal / ap_local), slotScale, 1.0) : 1.0`.
 */
export function axialOverloadScale(
  apLocal: number,
  apNominal: number,
  slotScale: number,
): number {
  const clampedSlot = Math.min(1, Math.max(0.05, Number.isFinite(slotScale) ? slotScale : DEFAULT_FINISH_SLOT_SCALE))
  if (!Number.isFinite(apLocal) || !Number.isFinite(apNominal) || apNominal <= 0 || apLocal <= apNominal) {
    return 1.0
  }
  return Math.min(1.0, Math.max(clampedSlot, Math.sqrt(apNominal / apLocal)))
}

/**
 * Resolve nominal axial finishing depth `ap_nominal` in project units.
 */
export function resolveNominalFinishAp(options: ResolveNominalFinishApOptions): number {
  if (options.nominalAp !== undefined && Number.isFinite(options.nominalAp) && options.nominalAp > 0) {
    return options.nominalAp
  }
  if (
    options.precedingStockToLeaveAxial !== undefined
    && Number.isFinite(options.precedingStockToLeaveAxial)
    && options.precedingStockToLeaveAxial > 0
  ) {
    return options.precedingStockToLeaveAxial
  }
  const rTip = Math.max(1e-4, effectiveToolTipRadius(options.tool))
  const stepdown = options.operation.stepdown
  if (Number.isFinite(stepdown) && stepdown > 0) {
    return Math.min(stepdown, 0.5 * rTip)
  }
  return 0.25 * rTip
}

/**
 * Quantize a per-move feedScale into a `0..254` `Uint8Array` buffer with
 * `255` (`RAPID_CONTACT_SENTINEL`) for rapid and plunge moves.
 */
export function encodeMoveChipLoadRatio(
  moves: readonly ToolpathMove[],
  maxBoostScale = CHIP_LOAD_MAX_RADIAL_BOOST,
): Uint8Array {
  const out = new Uint8Array(moves.length)
  const scaleNorm = Number.isFinite(maxBoostScale) && maxBoostScale > 0 ? maxBoostScale : CHIP_LOAD_MAX_RADIAL_BOOST
  for (let i = 0; i < moves.length; i += 1) {
    const move = moves[i]
    if (!isFedMove(move)) {
      out[i] = RAPID_CONTACT_SENTINEL
      continue
    }
    const scale = move.feedScale ?? 1
    const ratio = Math.min(1, Math.max(0, scale / scaleNorm))
    out[i] = Math.min(254, Math.max(0, Math.round(ratio * 254)))
  }
  return out
}

function sampleHeightMapCosTheta(heightMap: HeightMap, x: number, y: number): number | null {
  const { width, height, originX, originY, cellSize, data } = heightMap
  if (width < 3 || height < 3 || !(cellSize > 0)) return null
  const col = Math.floor((x - originX) / cellSize)
  const row = Math.floor((y - originY) / cellSize)
  if (col <= 0 || col >= width - 1 || row <= 0 || row >= height - 1) return null
  const idx = row * width + col
  const zm = data[idx - 1]
  const zp = data[idx + 1]
  const zn = data[idx - width]
  const zs = data[idx + width]
  if (!Number.isFinite(zm) || !Number.isFinite(zp) || !Number.isFinite(zn) || !Number.isFinite(zs)) {
    return null
  }
  const zx = (zp - zm) / (2 * cellSize)
  const zy = (zs - zn) / (2 * cellSize)
  return 1 / Math.sqrt(1 + zx * zx + zy * zy)
}

function sampleMoveApLocal(
  move: ToolpathMove,
  index: number,
  apNominal: number,
  stockMap: SurfaceInProcessStockMap | undefined,
  stockTopZ: number | undefined,
  sampleOverride: ((move: ToolpathMove, index: number) => number) | undefined,
): number {
  if (sampleOverride) {
    const val = sampleOverride(move, index)
    return Number.isFinite(val) ? Math.max(0, val) : apNominal
  }
  if (stockMap) {
    const mx = 0.5 * (move.from.x + move.to.x)
    const my = 0.5 * (move.from.y + move.to.y)
    const mz = 0.5 * (move.from.z + move.to.z)
    const zMid = stockMap.sampleStockZ(mx, my)
    const zTo = stockMap.sampleStockZ(move.to.x, move.to.y)
    const apMid = Number.isFinite(zMid) ? Math.max(0, zMid - mz) : Number.NaN
    const apTo = Number.isFinite(zTo) ? Math.max(0, zTo - move.to.z) : Number.NaN
    if (Number.isFinite(apMid) && Number.isFinite(apTo)) return Math.max(apMid, apTo)
    if (Number.isFinite(apTo)) return apTo
    if (Number.isFinite(apMid)) return apMid
    return apNominal
  }
  if (stockTopZ !== undefined && Number.isFinite(stockTopZ)) {
    const minZ = Math.min(move.from.z, move.to.z)
    return Math.max(0, stockTopZ - minZ)
  }
  return apNominal
}

/**
 * Apply 3D `'engagement'` or `'chip_load'` feed adaptation to a finish-surface
 * toolpath in strictly O(1) work per move.
 *
 * When `operation.finishFeedMode` is `'fixed'` or `undefined`, returns `moves`
 * unmodified by reference for 100% legacy byte-identity.
 */
export function applyFinishSurfaceChipLoadFeed(
  input: ApplyFinishSurfaceChipLoadFeedInput,
): FinishSurfaceChipLoadFeedResult {
  const mode: FinishFeedMode = input.operation.finishFeedMode ?? 'fixed'
  const { moves, operation, tool, units } = input
  const warnings: ToolpathWarning[] = []

  const maxFeedResolution = resolveChipLoadMaxFeed({
    operation,
    machine: input.machine,
    units,
  })

  if (mode === 'fixed') {
    return {
      valid: true,
      applied: false,
      mode,
      baseFeed: operation.feed,
      effectiveMaxFeed: maxFeedResolution.effectiveMaxFeed,
      moves: moves as ToolpathMove[],
      warnings,
    }
  }

  let baseFeed: number
  let effectiveBoostEnabled = false
  let maxAllowedScale = 1.0

  if (mode === 'chip_load') {
    const base = resolveChipLoadBaseFeed(operation, tool, input.toolDefaultChipLoad)
    if (!base.valid) {
      return {
        valid: false,
        applied: false,
        mode,
        baseFeed: 0,
        effectiveMaxFeed: maxFeedResolution.effectiveMaxFeed,
        moves: [],
        warnings: [{ code: 'finishChipLoadInvalid' }],
      }
    }
    baseFeed = base.baseFeed
    const requestedBoost = operation.chipLoadAllowBoost ?? true
    if (requestedBoost && !Number.isFinite(maxFeedResolution.effectiveMaxFeed)) {
      warnings.push({ code: 'chipLoadBoostNeedsMaxFeed' })
      effectiveBoostEnabled = false
      maxAllowedScale = 1.0
    } else if (!requestedBoost) {
      effectiveBoostEnabled = false
      maxAllowedScale = Number.isFinite(maxFeedResolution.effectiveMaxFeed)
        ? Math.min(1.0, maxFeedResolution.effectiveMaxFeed / baseFeed)
        : 1.0
    } else {
      effectiveBoostEnabled = true
      maxAllowedScale = Math.min(
        CHIP_LOAD_MAX_RADIAL_BOOST,
        maxFeedResolution.effectiveMaxFeed / baseFeed,
      )
    }
  } else {
    // 'engagement' mode: strictly downward-only adaptation relative to operation.feed.
    baseFeed = operation.feed
    effectiveBoostEnabled = false
    maxAllowedScale = 1.0
  }

  const slotScale = Math.min(
    1,
    Math.max(
      0.05,
      input.slotScale !== undefined && Number.isFinite(input.slotScale)
        ? input.slotScale
        : DEFAULT_FINISH_SLOT_SCALE,
    ),
  )
  const apNominal = resolveNominalFinishAp({
    operation,
    tool,
    precedingStockToLeaveAxial: input.precedingStockToLeaveAxial,
    nominalAp: input.nominalAp,
  })
  const nominalStepover = input.nominalStepover !== undefined && Number.isFinite(input.nominalStepover)
    ? input.nominalStepover
    : operation.stepover

  const rTip = Math.max(1e-4, effectiveToolTipRadius(tool))
  const resolvedCellSize = input.cellSize
    ?? input.heightMap?.cellSize
    ?? input.stockMap?.cellSize
    ?? Math.max(1e-3, 0.25 * rTip)
  const minHold = CHIP_LOAD_HYSTERESIS_CELL_MULTIPLIER * resolvedCellSize
  const upwardHoldDistance = Math.max(minHold, input.upwardHoldDistance ?? minHold)

  const quantizer = new DiscreteFeedRungQuantizer({
    minScale: slotScale,
    maxScale: maxAllowedScale,
    upwardHoldDistance,
  })

  const outMoves = moves.slice() as ToolpathMove[]
  const moveChipLoadRatio = new Uint8Array(moves.length)
  const { heightMap, stockMap, stockTopZ, aeAtMove, sampleApLocal, sampleCosTheta } = input

  for (let i = 0; i < moves.length; i += 1) {
    const move = moves[i]
    if (!isFedMove(move)) {
      moveChipLoadRatio[i] = RAPID_CONTACT_SENTINEL
      quantizer.reset()
      continue
    }

    const dx = move.to.x - move.from.x
    const dy = move.to.y - move.from.y
    const dz = move.to.z - move.from.z
    const moveLen = Math.hypot(dx, dy, dz)

    const apLocal = sampleMoveApLocal(move, i, apNominal, stockMap, stockTopZ, sampleApLocal)

    let rawContinuousScale: number
    if (apLocal > apNominal * (1 + OVERLOAD_AP_NOISE_RATIO)) {
      // Overload guard suppresses boost and drops immediately onto lower rung.
      rawContinuousScale = axialOverloadScale(apLocal, apNominal, slotScale)
    } else if (mode === 'chip_load' && effectiveBoostEnabled) {
      let cosTheta: number
      if (sampleCosTheta) {
        cosTheta = Math.min(1, Math.max(0, sampleCosTheta(move, i)))
      } else if (heightMap) {
        const mx = 0.5 * (move.from.x + move.to.x)
        const my = 0.5 * (move.from.y + move.to.y)
        const hmCos = sampleHeightMapCosTheta(heightMap, mx, my)
        if (hmCos !== null) {
          cosTheta = hmCos
        } else {
          const dxy = Math.hypot(dx, dy)
          cosTheta = dxy > 1e-9 ? dxy / Math.hypot(dxy, Math.abs(dz)) : 1
        }
      } else {
        const dxy = Math.hypot(dx, dy)
        cosTheta = dxy > 1e-9 ? dxy / Math.hypot(dxy, Math.abs(dz)) : 1
      }

      const rEffChip = effectiveChipContactRadius(tool, cosTheta, apLocal)
      const ae = aeAtMove ? (aeAtMove(move, i) ?? nominalStepover) : nominalStepover
      rawContinuousScale = radialChipThinningFactor(ae, rEffChip, true)
    } else {
      rawContinuousScale = 1.0
    }

    rawContinuousScale = Math.min(rawContinuousScale, maxAllowedScale)
    const quantizedScale = quantizer.step(rawContinuousScale, moveLen)
    const finalScale = Math.min(quantizedScale, maxAllowedScale)

    const normalizedRatio = Math.min(1, Math.max(0, finalScale / CHIP_LOAD_MAX_RADIAL_BOOST))
    moveChipLoadRatio[i] = Math.min(254, Math.max(0, Math.round(normalizedRatio * 254)))

    if (Math.abs(finalScale - 1) <= 1e-12) {
      if (move.feedScale !== undefined) {
        const copy: ToolpathMove = { ...move }
        delete copy.feedScale
        outMoves[i] = copy
      }
    } else if (move.feedScale !== finalScale) {
      outMoves[i] = { ...move, feedScale: finalScale }
    }
  }

  return {
    valid: true,
    applied: true,
    mode,
    baseFeed,
    effectiveMaxFeed: maxFeedResolution.effectiveMaxFeed,
    moves: outMoves,
    moveChipLoadRatio,
    warnings,
  }
}

export const CHIP_LOAD_FEED_PARALLEL_THRESHOLD = 8_192
const CHIP_LOAD_NON_FED_SENTINEL = -1

export interface ApplyFinishSurfaceChipLoadFeedAsyncOptions {
  readonly surfaceBatchPool?: SurfaceComputePoolProvider
  readonly contextKey?: string
  readonly signal?: AbortSignal
}

export interface ChipLoadStockMapSnapshot {
  readonly width: number
  readonly height: number
  readonly minX: number
  readonly minY: number
  readonly cellSize: number
  readonly stockZ: Float32Array
}

export interface ChipLoadFeedSetup {
  readonly mode: 'engagement' | 'chip_load'
  readonly tool: Pick<ChipLoadToolInput, 'type' | 'radius' | 'vBitAngle' | 'taperedBall'>
  readonly apNominal: number
  readonly nominalStepover: number
  readonly slotScale: number
  readonly maxAllowedScale: number
  readonly effectiveBoostEnabled: boolean
  readonly upwardHoldDistance: number
  readonly stockTopZ?: number
  readonly heightMap?: HeightMap
  readonly stockMap?: ChipLoadStockMapSnapshot
}

export interface ChipLoadFeedJob {
  readonly startIndex: number
  readonly count: number
  readonly coords: Float64Array
  readonly fedFlags: Uint8Array
  /**
   * True when this chunk begins at a fresh quantizer state (index 0 or right
   * after a non-fed move where `quantizer.reset()` occurs), allowing the worker
   * to run `DiscreteFeedRungQuantizer` directly with exact parity.
   */
  readonly quantizeInWorker: boolean
}

export interface ChipLoadFeedResult {
  readonly startIndex: number
  readonly quantized: boolean
  /** Populated when `quantized === true`: final quantized scale per move (`-1` for non-fed). */
  readonly finalScales?: Float64Array
  /** Populated when `quantized === true`: `0..254` or `RAPID_CONTACT_SENTINEL`. */
  readonly moveChipLoadRatio?: Uint8Array
  /** Populated when `quantized === false`: pre-quantizer continuous scale per move (`-1` for non-fed). */
  readonly rawContinuousScales?: Float64Array
  /** Populated when `quantized === false`: 3D move length per move. */
  readonly moveLengths?: Float64Array
}

function sampleStockMapSnapshotZ(map: ChipLoadStockMapSnapshot, x: number, y: number): number {
  const { width, height, minX, minY, cellSize, stockZ } = map
  const gx = Math.max(0, Math.min(width - 1, (x - minX) / cellSize - 0.5))
  const gy = Math.max(0, Math.min(height - 1, (y - minY) / cellSize - 0.5))
  const c0 = Math.floor(gx)
  const r0 = Math.floor(gy)
  const c1 = Math.min(width - 1, c0 + 1)
  const r1 = Math.min(height - 1, r0 + 1)
  const tx = gx - c0
  const ty = gy - r0
  const z00 = stockZ[r0 * width + c0]
  const z10 = stockZ[r0 * width + c1]
  const z01 = stockZ[r1 * width + c0]
  const z11 = stockZ[r1 * width + c1]
  return (z00 * (1 - tx) + z10 * tx) * (1 - ty) + (z01 * (1 - tx) + z11 * tx) * ty
}

function exactFloat32ArraySig(arr: Float32Array): string {
  const bits = new Uint32Array(arr.buffer, arr.byteOffset, arr.length)
  let h1 = (0x811c9dc5 ^ bits.length) >>> 0
  let h2 = (0x9e3779b1 ^ bits.length) >>> 0
  for (let i = 0; i < bits.length; i += 1) {
    const v = bits[i]
    h1 = Math.imul(h1 ^ v, 0x01000193) >>> 0
    h2 = Math.imul(h2 ^ ((v + i) >>> 0), 0x85ebca6b) >>> 0
  }
  return `${bits.length}:${h1.toString(16)}-${h2.toString(16)}`
}

export function createChipLoadFeedKernelInstance(
  setup: ChipLoadFeedSetup,
): ComputeKernelInstance<ChipLoadFeedJob, ChipLoadFeedResult> {
  const {
    mode,
    tool,
    apNominal,
    nominalStepover,
    slotScale,
    maxAllowedScale,
    effectiveBoostEnabled,
    upwardHoldDistance,
    stockTopZ,
    heightMap,
    stockMap,
  } = setup
  const overloadThreshold = apNominal * (1 + OVERLOAD_AP_NOISE_RATIO)

  return {
    run(jobs: readonly ComputeJob<ChipLoadFeedJob>[]): ComputeJobResult<ChipLoadFeedResult>[] {
      return jobs.map((job) => {
        const { startIndex, count, coords, fedFlags, quantizeInWorker } = job.payload
        const finalScales = quantizeInWorker ? new Float64Array(count) : undefined
        const moveChipLoadRatio = quantizeInWorker ? new Uint8Array(count) : undefined
        const rawContinuousScales = quantizeInWorker ? undefined : new Float64Array(count)
        const moveLengths = quantizeInWorker ? undefined : new Float64Array(count)
        const quantizer = quantizeInWorker
          ? new DiscreteFeedRungQuantizer({
              minScale: slotScale,
              maxScale: maxAllowedScale,
              upwardHoldDistance,
            })
          : null

        for (let i = 0; i < count; i += 1) {
          if (fedFlags[i] === 0) {
            if (quantizeInWorker) {
              finalScales![i] = CHIP_LOAD_NON_FED_SENTINEL
              moveChipLoadRatio![i] = RAPID_CONTACT_SENTINEL
              quantizer!.reset()
            } else {
              rawContinuousScales![i] = CHIP_LOAD_NON_FED_SENTINEL
              moveLengths![i] = 0
            }
            continue
          }

          const off = i * 6
          const fx = coords[off]
          const fy = coords[off + 1]
          const fz = coords[off + 2]
          const tx = coords[off + 3]
          const ty = coords[off + 4]
          const tz = coords[off + 5]
          const dx = tx - fx
          const dy = ty - fy
          const dz = tz - fz
          const moveLen = Math.hypot(dx, dy, dz)

          let apLocal: number
          if (stockMap) {
            const mx = 0.5 * (fx + tx)
            const my = 0.5 * (fy + ty)
            const mz = 0.5 * (fz + tz)
            const zMid = sampleStockMapSnapshotZ(stockMap, mx, my)
            const zTo = sampleStockMapSnapshotZ(stockMap, tx, ty)
            const apMid = Number.isFinite(zMid) ? Math.max(0, zMid - mz) : Number.NaN
            const apTo = Number.isFinite(zTo) ? Math.max(0, zTo - tz) : Number.NaN
            if (Number.isFinite(apMid) && Number.isFinite(apTo)) {
              apLocal = Math.max(apMid, apTo)
            } else if (Number.isFinite(apTo)) {
              apLocal = apTo
            } else if (Number.isFinite(apMid)) {
              apLocal = apMid
            } else {
              apLocal = apNominal
            }
          } else if (stockTopZ !== undefined && Number.isFinite(stockTopZ)) {
            apLocal = Math.max(0, stockTopZ - Math.min(fz, tz))
          } else {
            apLocal = apNominal
          }

          let rawContinuousScale: number
          if (apLocal > overloadThreshold) {
            rawContinuousScale = axialOverloadScale(apLocal, apNominal, slotScale)
          } else if (mode === 'chip_load' && effectiveBoostEnabled) {
            let cosTheta: number
            if (heightMap) {
              const mx = 0.5 * (fx + tx)
              const my = 0.5 * (fy + ty)
              const hmCos = sampleHeightMapCosTheta(heightMap, mx, my)
              if (hmCos !== null) {
                cosTheta = hmCos
              } else {
                const dxy = Math.hypot(dx, dy)
                cosTheta = dxy > 1e-9 ? dxy / Math.hypot(dxy, Math.abs(dz)) : 1
              }
            } else {
              const dxy = Math.hypot(dx, dy)
              cosTheta = dxy > 1e-9 ? dxy / Math.hypot(dxy, Math.abs(dz)) : 1
            }
            const rEffChip = effectiveChipContactRadius(tool, cosTheta, apLocal)
            rawContinuousScale = radialChipThinningFactor(nominalStepover, rEffChip, true)
          } else {
            rawContinuousScale = 1.0
          }

          rawContinuousScale = Math.min(rawContinuousScale, maxAllowedScale)

          if (quantizeInWorker) {
            const quantizedScale = quantizer!.step(rawContinuousScale, moveLen)
            const finalScale = Math.min(quantizedScale, maxAllowedScale)
            finalScales![i] = finalScale
            const normalizedRatio = Math.min(1, Math.max(0, finalScale / CHIP_LOAD_MAX_RADIAL_BOOST))
            moveChipLoadRatio![i] = Math.min(254, Math.max(0, Math.round(normalizedRatio * 254)))
          } else {
            rawContinuousScales![i] = rawContinuousScale
            moveLengths![i] = moveLen
          }
        }

        return {
          jobIndex: job.jobIndex,
          payload: quantizeInWorker
            ? { startIndex, quantized: true, finalScales, moveChipLoadRatio }
            : { startIndex, quantized: false, rawContinuousScales, moveLengths },
        }
      })
    },
  }
}

export async function applyFinishSurfaceChipLoadFeedAsync(
  input: ApplyFinishSurfaceChipLoadFeedInput,
  options?: ApplyFinishSurfaceChipLoadFeedAsyncOptions,
): Promise<FinishSurfaceChipLoadFeedResult> {
  if (options?.signal?.aborted) {
    const err = new Error('Chip-load feed adaptation aborted')
    err.name = 'AbortError'
    throw err
  }
  const mode: FinishFeedMode = input.operation.finishFeedMode ?? 'fixed'
  if (
    mode === 'fixed'
    || !options?.surfaceBatchPool
    || input.moves.length < CHIP_LOAD_FEED_PARALLEL_THRESHOLD
    || input.aeAtMove !== undefined
    || input.sampleApLocal !== undefined
    || input.sampleCosTheta !== undefined
  ) {
    return applyFinishSurfaceChipLoadFeed(input)
  }

  const { moves, operation, tool, units } = input
  const warnings: ToolpathWarning[] = []
  const maxFeedResolution = resolveChipLoadMaxFeed({
    operation,
    machine: input.machine,
    units,
  })

  let baseFeed: number
  let effectiveBoostEnabled = false
  let maxAllowedScale = 1.0

  if (mode === 'chip_load') {
    const base = resolveChipLoadBaseFeed(operation, tool, input.toolDefaultChipLoad)
    if (!base.valid) {
      return {
        valid: false,
        applied: false,
        mode,
        baseFeed: 0,
        effectiveMaxFeed: maxFeedResolution.effectiveMaxFeed,
        moves: [],
        warnings: [{ code: 'finishChipLoadInvalid' }],
      }
    }
    baseFeed = base.baseFeed
    const requestedBoost = operation.chipLoadAllowBoost ?? true
    if (requestedBoost && !Number.isFinite(maxFeedResolution.effectiveMaxFeed)) {
      warnings.push({ code: 'chipLoadBoostNeedsMaxFeed' })
      effectiveBoostEnabled = false
      maxAllowedScale = 1.0
    } else if (!requestedBoost) {
      effectiveBoostEnabled = false
      maxAllowedScale = Number.isFinite(maxFeedResolution.effectiveMaxFeed)
        ? Math.min(1.0, maxFeedResolution.effectiveMaxFeed / baseFeed)
        : 1.0
    } else {
      effectiveBoostEnabled = true
      maxAllowedScale = Math.min(
        CHIP_LOAD_MAX_RADIAL_BOOST,
        maxFeedResolution.effectiveMaxFeed / baseFeed,
      )
    }
  } else {
    baseFeed = operation.feed
    effectiveBoostEnabled = false
    maxAllowedScale = 1.0
  }

  const slotScale = Math.min(
    1,
    Math.max(
      0.05,
      input.slotScale !== undefined && Number.isFinite(input.slotScale)
        ? input.slotScale
        : DEFAULT_FINISH_SLOT_SCALE,
    ),
  )
  const apNominal = resolveNominalFinishAp({
    operation,
    tool,
    precedingStockToLeaveAxial: input.precedingStockToLeaveAxial,
    nominalAp: input.nominalAp,
  })
  const nominalStepover = input.nominalStepover !== undefined && Number.isFinite(input.nominalStepover)
    ? input.nominalStepover
    : operation.stepover
  const rTip = Math.max(1e-4, effectiveToolTipRadius(tool))
  const resolvedCellSize = input.cellSize
    ?? input.heightMap?.cellSize
    ?? input.stockMap?.cellSize
    ?? Math.max(1e-3, 0.25 * rTip)
  const minHold = CHIP_LOAD_HYSTERESIS_CELL_MULTIPLIER * resolvedCellSize
  const upwardHoldDistance = Math.max(minHold, input.upwardHoldDistance ?? minHold)

  const stockMapSnapshot: ChipLoadStockMapSnapshot | undefined = input.stockMap
    ? {
        width: input.stockMap.width,
        height: input.stockMap.height,
        minX: input.stockMap.minX,
        minY: input.stockMap.minY,
        cellSize: input.stockMap.cellSize,
        stockZ: input.stockMap.stockZ,
      }
    : undefined

  const setup: ChipLoadFeedSetup = {
    mode,
    tool: {
      type: tool.type,
      radius: tool.radius,
      vBitAngle: tool.vBitAngle ?? null,
      taperedBall: tool.taperedBall ?? null,
    },
    apNominal,
    nominalStepover,
    slotScale,
    maxAllowedScale,
    effectiveBoostEnabled,
    upwardHoldDistance,
    ...(input.stockTopZ !== undefined ? { stockTopZ: input.stockTopZ } : {}),
    ...(input.heightMap !== undefined ? { heightMap: input.heightMap } : {}),
    ...(stockMapSnapshot !== undefined ? { stockMap: stockMapSnapshot } : {}),
  }

  // Split moves into chunks, snapping boundaries onto non-fed moves (`rapid`/`plunge`)
  // whenever one lies within +/- 25% of the target boundary so workers can run
  // `DiscreteFeedRungQuantizer` independently with 100% exact parity.
  const total = moves.length
  const targetChunks = Math.min(24, Math.max(2, Math.ceil(total / 8_192)))
  const baseChunk = Math.ceil(total / targetChunks)
  const snapRadius = Math.min(2048, Math.floor(baseChunk * 0.25))
  const boundaries: number[] = [0]
  let cursor = 0
  while (cursor < total) {
    let next = Math.min(total, cursor + baseChunk)
    if (next < total) {
      let snapped = -1
      for (let d = 0; d <= snapRadius; d += 1) {
        if (next + d < total && !isFedMove(moves[next + d])) {
          snapped = next + d
          break
        }
        if (d > 0 && next - d > cursor && !isFedMove(moves[next - d])) {
          snapped = next - d
          break
        }
      }
      if (snapped > cursor) next = snapped
    }
    boundaries.push(next)
    cursor = next
  }

  let allBoundariesResetQuantizer = true
  for (let b = 1; b < boundaries.length - 1; b += 1) {
    if (isFedMove(moves[boundaries[b]])) {
      allBoundariesResetQuantizer = false
      break
    }
  }

  const jobs: ComputeJob<ChipLoadFeedJob>[] = []
  for (let b = 0; b < boundaries.length - 1; b += 1) {
    const start = boundaries[b]
    const end = boundaries[b + 1]
    const count = end - start
    const coords = new Float64Array(count * 6)
    const fedFlags = new Uint8Array(count)
    for (let i = 0; i < count; i += 1) {
      const m = moves[start + i]
      const off = i * 6
      coords[off] = m.from.x
      coords[off + 1] = m.from.y
      coords[off + 2] = m.from.z
      coords[off + 3] = m.to.x
      coords[off + 4] = m.to.y
      coords[off + 5] = m.to.z
      fedFlags[i] = isFedMove(m) ? 1 : 0
    }
    jobs.push({
      jobIndex: b,
      payload: {
        startIndex: start,
        count,
        coords,
        fedFlags,
        quantizeInWorker: allBoundariesResetQuantizer,
      },
    })
  }

  const hmSig = input.heightMap ? fingerprintHeightMap(input.heightMap) : 'none'
  const smSig = stockMapSnapshot
    ? `${stockMapSnapshot.width}x${stockMapSnapshot.height}:${stockMapSnapshot.minX},${stockMapSnapshot.minY}:${stockMapSnapshot.cellSize}:${exactFloat32ArraySig(stockMapSnapshot.stockZ)}`
    : 'none'
  const tb = tool.taperedBall
  const tbSig = tb ? `${tb.tipRadius}:${tb.outerRadius}:${tb.tanHeight}:${tb.tanRadius}:${tb.cotBeta}:${tb.fluteTopRadius}` : 'none'
  const setupSig = `${mode}:${tool.type}:${tool.radius}:${tool.vBitAngle ?? 'n'}:${tbSig}:${apNominal}:${nominalStepover}:${slotScale}:${maxAllowedScale}:${effectiveBoostEnabled ? 1 : 0}:${upwardHoldDistance}:${input.stockTopZ ?? 'n'}:${hmSig}:${smSig}`
  const resolvedContextKey = options.contextKey
    ? `${options.contextKey}|clf:${setupSig}`
    : `chip-load-feed:${setupSig}`

  const chunkResults = await runSurfaceKernelBatch<ChipLoadFeedSetup, ChipLoadFeedJob, ChipLoadFeedResult>(
    options.surfaceBatchPool,
    SURFACE_KERNEL_IDS.chipLoadFeed,
    setup,
    jobs,
    createChipLoadFeedKernelInstance,
    { contextKey: resolvedContextKey, signal: options.signal },
  )

  const outMoves = moves.slice() as ToolpathMove[]
  const moveChipLoadRatio = new Uint8Array(total)

  if (allBoundariesResetQuantizer) {
    for (let c = 0; c < chunkResults.length; c += 1) {
      const res = chunkResults[c].payload
      const start = res.startIndex
      const finalScales = res.finalScales!
      const ratios = res.moveChipLoadRatio!
      moveChipLoadRatio.set(ratios, start)
      for (let i = 0; i < finalScales.length; i += 1) {
        const finalScale = finalScales[i]
        if (finalScale < 0) continue
        const idx = start + i
        const move = moves[idx]
        if (Math.abs(finalScale - 1) <= 1e-12) {
          if (move.feedScale !== undefined) {
            const copy: ToolpathMove = { ...move }
            delete copy.feedScale
            outMoves[idx] = copy
          }
        } else if (move.feedScale !== finalScale) {
          outMoves[idx] = { ...move, feedScale: finalScale }
        }
      }
    }
  } else {
    const quantizer = new DiscreteFeedRungQuantizer({
      minScale: slotScale,
      maxScale: maxAllowedScale,
      upwardHoldDistance,
    })
    for (let c = 0; c < chunkResults.length; c += 1) {
      const res = chunkResults[c].payload
      const start = res.startIndex
      const rawScales = res.rawContinuousScales!
      const moveLens = res.moveLengths!
      for (let i = 0; i < rawScales.length; i += 1) {
        const idx = start + i
        const rawScale = rawScales[i]
        if (rawScale < 0) {
          moveChipLoadRatio[idx] = RAPID_CONTACT_SENTINEL
          quantizer.reset()
          continue
        }
        const quantizedScale = quantizer.step(rawScale, moveLens[i])
        const finalScale = Math.min(quantizedScale, maxAllowedScale)
        const normalizedRatio = Math.min(1, Math.max(0, finalScale / CHIP_LOAD_MAX_RADIAL_BOOST))
        moveChipLoadRatio[idx] = Math.min(254, Math.max(0, Math.round(normalizedRatio * 254)))
        const move = moves[idx]
        if (Math.abs(finalScale - 1) <= 1e-12) {
          if (move.feedScale !== undefined) {
            const copy: ToolpathMove = { ...move }
            delete copy.feedScale
            outMoves[idx] = copy
          }
        } else if (move.feedScale !== finalScale) {
          outMoves[idx] = { ...move, feedScale: finalScale }
        }
      }
    }
  }

  return {
    valid: true,
    applied: true,
    mode,
    baseFeed,
    effectiveMaxFeed: maxFeedResolution.effectiveMaxFeed,
    moves: outMoves,
    moveChipLoadRatio,
    warnings,
  }
}
