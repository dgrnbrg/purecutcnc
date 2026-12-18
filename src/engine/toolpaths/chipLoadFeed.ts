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
 * 3D finish-surface feed adaptation (`'chip_load'` mode, S7).
 *
 * Pure O(1)-per-move physics pass reading live local axial stock `ap_local`
 * from `SurfaceInProcessStockMap` and slope `cos(theta)` from `HeightMap`:
 * - Computes `F_base = targetChipLoad * flutes * rpm` (never inventing feeds).
 * - Computes effective cutting radius `r_eff_chip` for spherical and tapered-ball
 *   cutters from contact height `h_chip = r_tip * (1 - cos(theta)) + ap_local`.
 * - Applies radial chip-thinning boost `CTF_radial <= 2.5` when `chipLoadAllowBoost`
 *   is enabled and `ae < r_eff_chip` (downward-only when `chipLoadAllowBoost: false`).
 * - Allows the planar staircase terrace envelope `ap_nominal + precedingRoughStepdown`
 *   on non-flat sloped cuts (`theta > ~5 deg`, `ae < r_eff_chip`) combined with radial
 *   engagement scaling `sqrt(radialFrac / 0.5)` when preceded by roughing, while
 *   clamping true overload (`ap_eff > ap_allowance`) via `sqrt(ap_allowance / ap_eff)`.
 * - Enforces Machine Max-Feed Ceiling Lock (`min(chipLoadMaxFeed, machineMaxFeedInUnits)`),
 *   capping `feedScale <= 1.0` with `chipLoadBoostNeedsMaxFeed` when no ceiling is configured.
 * - Quantizes onto `#498`/`#591` discrete rungs with immediate plug-entry drops,
 *   `>= 3 * cellSize` upward hysteresis, and G2/G3 arc preservation.
 */

import { machineMaxFeedInUnits, type MachineDefinition } from '../gcode/types'
import { effectiveToolTipRadius } from '../../taperedBallGeometry'
import type { Operation } from '../../types/project'
import type { Units } from '../../utils/units'
import { RAPID_CONTACT_SENTINEL } from './ballContactAnalyzer'
import { DiscreteFeedRungQuantizer, MAX_FEED_BOOST_SCALE } from './engagement'
import type { HeightMap } from './finishSurfaceParallel'
import type { SurfaceInProcessStockMap } from './surfaceStockMap'
import type { NormalizedTool, ToolpathMove } from './types'
import type { ToolpathWarning } from './warningCodes'

export type FinishFeedMode = 'fixed' | 'chip_load'

export const CHIP_LOAD_MAX_RADIAL_BOOST = MAX_FEED_BOOST_SCALE
export const DEFAULT_FINISH_SLOT_SCALE = 0.25
export const CHIP_LOAD_HYSTERESIS_CELL_MULTIPLIER = 3
const OVERLOAD_AP_NOISE_RATIO = 0.02
const TERRACE_SLOPE_COS_THRESHOLD = 0.996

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
  readonly precedingRoughStepdown?: number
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
 * Apply 3D `'chip_load'` feed adaptation to a finish-surface
 * toolpath in strictly O(1) work per move.
 *
 * When `operation.finishFeedMode` is `'fixed'` or `undefined`, returns `moves`
 * unmodified by reference for 100% legacy byte-identity.
 */
export function applyFinishSurfaceChipLoadFeed(
  input: ApplyFinishSurfaceChipLoadFeedInput,
): FinishSurfaceChipLoadFeedResult {
  const mode: FinishFeedMode = input.operation.finishFeedMode === 'chip_load' ? 'chip_load' : 'fixed'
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
  const baseFeed = base.baseFeed
  let effectiveBoostEnabled = false
  let maxAllowedScale = 1.0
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
  const precedingRoughStepdown =
    input.precedingRoughStepdown !== undefined
    && Number.isFinite(input.precedingRoughStepdown)
    && input.precedingRoughStepdown > 0
      ? input.precedingRoughStepdown
      : 0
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

    let apEffective = apLocal
    let apAllowance = apNominal
    let exceededAllowance = apLocal > apAllowance * (1 + OVERLOAD_AP_NOISE_RATIO)
    if (precedingRoughStepdown > 0 && cosTheta < TERRACE_SLOPE_COS_THRESHOLD) {
      const safeAe = Number.isFinite(ae) && ae > 0 ? ae : 0
      apAllowance = safeAe >= rEffChip ? apNominal : apNominal + precedingRoughStepdown
      if (apLocal <= apAllowance) {
        const radialFrac = Math.min(1, safeAe / (2 * rEffChip))
        apEffective = apLocal * Math.sqrt(radialFrac / 0.5)
        exceededAllowance = apEffective > apAllowance * (1 + OVERLOAD_AP_NOISE_RATIO)
      } else {
        exceededAllowance = true
      }
    }

    let rawContinuousScale: number
    if (apEffective > apAllowance * (1 + OVERLOAD_AP_NOISE_RATIO)) {
      // Overload guard suppresses boost and drops immediately onto lower rung.
      rawContinuousScale = axialOverloadScale(apEffective, apAllowance, slotScale)
    } else if (effectiveBoostEnabled && !exceededAllowance) {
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
