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
 * Core flat/3D CPU heightfield cut kernel, CrossingFinalizer, and stats.
 */

import { bowlTraySurfaceOffset, type BowlTrayGeometry } from '../../bowlTrayGeometry'
import { pointRoundoverSurfaceOffset } from '../../pointRoundoverGeometry'
import type { TaperedBallProfile } from '../../taperedBallGeometry'
import type { ToolpathMove } from '../toolpaths/types'
import {
  SweptCutter,
  cutterProfileCode,
  outlineMasks,
  outlineMasksWindow,
  refineEdgeCrossings,
  refineEdgeCrossingsWindow,
  stampEdgeCrossings,
  type EdgeCrossingWindow,
} from './edgeCrossings'
import {
  WINNER_UNKNOWN,
  moveTableDistanceSq,
  moveTableRadius,
  moveTableReach,
} from './moveTable'
import type { DirtyRegion, SimulationGrid, SimulationReplayItem, SimulationStats } from './types'

export function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value))
}

export function pointToCellRange(
  min: number,
  max: number,
  origin: number,
  cellSize: number,
  count: number,
): [number, number] {
  const start = clamp(Math.floor((min - origin) / cellSize), 0, count - 1)
  const end = clamp(Math.floor((max - origin) / cellSize), 0, count - 1)
  return [Math.min(start, end), Math.max(start, end)]
}

export function moveIsMaterialRemoving(move: ToolpathMove): boolean {
  return move.kind === 'cut' || move.kind === 'plunge' || move.kind === 'lead_in' || move.kind === 'lead_out'
}

export interface ApplyMoveResult {
  changedCount: number
  dirtyRegion: DirtyRegion | null
}

/**
 * Strip window bounds and optional backing stride/attribution buffer for
 * allocation-free windowed replay (`replayMoveStreamOnWindow`).
 */
export interface ReplayWindowBounds {
  readonly colStart: number
  readonly colEnd: number
  readonly rowStart: number
  readonly rowEnd: number
  readonly stride: number
  readonly lastItem?: Int32Array
  itemIndex?: number
}

export interface PackedReplayTool {
  readonly toolType: SimulationReplayItem['toolType']
  readonly toolRadius: number
  readonly vBitAngle: number | null
  readonly bowlTray?: BowlTrayGeometry
  readonly taperedBall?: TaperedBallProfile
  readonly moveTableSlot: number
}

export interface PackedReplayMoveStream {
  readonly moveCount: number
  readonly coords: Float64Array
  readonly toolSlots: Uint16Array
  readonly winnerIndices: Int32Array
  readonly itemIndices?: Int32Array
  readonly tools: readonly PackedReplayTool[]
}

/**
 * Grids whose static replay records crossings after the fact
 * (`CrossingFinalizer`); the kernel skips recording for them. A set rather
 * than removing the grid's array, which would turn the grid into a slow
 * dictionary-mode object for the hot loop.
 */
export const DEFERRING_CROSSINGS = new WeakSet<SimulationGrid>()

/** Reused for every move: the crossing search allocates nothing per move. */
const SHARED_CUTTER = new SweptCutter()

export function vBitInverseSlope(vBitAngle: number | null): number {
  const includedAngle = Math.max(1, Math.min(179, vBitAngle ?? 60))
  const slope = Math.tan((includedAngle * Math.PI) / 360)
  return slope > 1e-9 ? 1 / slope : 0
}

/** Point `cutter` at one move, with the same profile math as `applyMoveKernel`. */
export function configureCutter(
  cutter: SweptCutter,
  move: ToolpathMove,
  toolRadius: number,
  toolType: SimulationReplayItem['toolType'],
  vBitAngle: number | null,
  stockBottomZ: number,
  bowlTray?: BowlTrayGeometry,
  taperedBall?: TaperedBallProfile,
): void {
  const segDx = move.to.x - move.from.x
  const segDy = move.to.y - move.from.y
  const segLengthSq = segDx * segDx + segDy * segDy
  const stationary = segLengthSq <= 1e-12
  const reach = toolRadius + 1e-9
  cutter.set(
    move.from.x, move.from.y, move.from.z, segDx, segDy, move.to.z - move.from.z,
    stationary ? 0 : 1 / segLengthSq, stationary, Math.min(move.from.z, move.to.z),
    reach * reach, toolRadius,
    cutterProfileCode(toolType),
    toolType === 'v_bit' ? vBitInverseSlope(vBitAngle) : 0, stockBottomZ, bowlTray, taperedBall,
  )
}

export function applyMoveKernel(
  grid: SimulationGrid,
  move: ToolpathMove,
  toolRadius: number,
  toolType: SimulationReplayItem['toolType'],
  vBitAngle: number | null,
  winnerIndex: number | undefined,
  bowlTray?: BowlTrayGeometry,
  taperedBall?: TaperedBallProfile,
  stripWin?: ReplayWindowBounds,
): ApplyMoveResult {
  const minX = Math.min(move.from.x, move.to.x) + -toolRadius
  const maxX = Math.max(move.from.x, move.to.x) + toolRadius
  const minY = Math.min(move.from.y, move.to.y) + -toolRadius
  const maxY = Math.max(move.from.y, move.to.y) + toolRadius

  const [moveColStart, moveColEnd] = pointToCellRange(minX, maxX, grid.originX, grid.cellSize, grid.cols)
  const [moveRowStart, moveRowEnd] = pointToCellRange(minY, maxY, grid.originY, grid.cellSize, grid.rows)
  const winColStart = stripWin ? stripWin.colStart : 0
  const winColEnd = stripWin ? stripWin.colEnd : grid.cols - 1
  const winRowStart = stripWin ? stripWin.rowStart : 0
  const winRowEnd = stripWin ? stripWin.rowEnd : grid.rows - 1
  const winStride = stripWin ? stripWin.stride : grid.cols
  const colStart = Math.max(moveColStart, winColStart)
  const colEnd = Math.min(moveColEnd, winColEnd)
  const rowStart = Math.max(moveRowStart, winRowStart)
  const rowEnd = Math.min(moveRowEnd, winRowEnd)
  if (colStart > colEnd || rowStart > rowEnd) {
    return { changedCount: 0, dirtyRegion: null }
  }
  const attrLastItem = stripWin?.lastItem
  const attrItemIndex = stripWin?.itemIndex ?? -1
  let changed = 0
  let dirtyColMin = grid.cols
  let dirtyColMax = -1
  let dirtyRowMin = grid.rows
  let dirtyRowMax = -1

  const x0 = move.from.x
  const y0 = move.from.y
  const z0 = move.from.z
  const segDx = move.to.x - x0
  const segDy = move.to.y - y0
  const segDz = move.to.z - z0
  const segLengthSq = segDx * segDx + segDy * segDy
  const xyStationary = segLengthSq <= 1e-12
  const invSegLengthSq = xyStationary ? 0 : 1 / segLengthSq
  const stationaryZ = Math.min(move.from.z, move.to.z)

  const radiusWithTolerance = toolRadius + 1e-9
  const radiusSqWithTolerance = radiusWithTolerance * radiusWithTolerance
  const isBall = toolType === 'ball_endmill'
  const isVBit = toolType === 'v_bit'
  const isPointRoundover = toolType === 'point_roundover'
  const isTaperedBall = toolType === 'tapered_ball_endmill' && taperedBall !== undefined
  const isPlasma = toolType === 'plasma'
  const toolRadiusSq = toolRadius * toolRadius
  const vBitInvSlope = isVBit ? vBitInverseSlope(vBitAngle) : 0
  const tbTipRadius = isTaperedBall ? taperedBall.tipRadius : 0
  const tbTipRadiusSq = tbTipRadius * tbTipRadius
  const tbTanRadiusSq = isTaperedBall ? taperedBall.tanRadius * taperedBall.tanRadius : 0
  const tbCotBeta = isTaperedBall ? taperedBall.cotBeta : 0
  const tbCotBetaSq = tbCotBeta * tbCotBeta
  const tbApexOffset = isTaperedBall ? taperedBall.apexOffset : 0
  const tbCuttingLength = isTaperedBall ? taperedBall.cuttingLength : 0
  const isSloped = !xyStationary && !isPlasma && !isPointRoundover && bowlTray === undefined && Math.abs(segDz) > 1e-12
  const segLength = isSloped ? Math.sqrt(segLengthSq) : 0
  const invSegLength = isSloped ? 1 / segLength : 0
  const slopeM = isSloped ? segDz * invSegLength : 0
  const ballOnePlusM2 = isSloped && isBall ? 1 + slopeM * slopeM : 0
  const ballSqrt1PlusM2 = isSloped && isBall ? Math.sqrt(ballOnePlusM2) : 0
  const ballSlopeFactor = isSloped && isBall ? slopeM / ballSqrt1PlusM2 : 0
  const ballSlopeFactorSq = ballSlopeFactor * ballSlopeFactor
  const vBitSteep = isSloped && isVBit && Math.abs(slopeM) >= vBitInvSlope
  const vBitSlopeFactor = isSloped && isVBit && !vBitSteep
    ? slopeM / Math.sqrt(vBitInvSlope * vBitInvSlope - slopeM * slopeM)
    : 0
  const tbSteep = isSloped && isTaperedBall && Math.abs(slopeM) >= tbCotBeta
  const tbSphereSlopeFactor = isSloped && isTaperedBall ? slopeM / Math.sqrt(1 + slopeM * slopeM) : 0
  const tbConeSlopeFactor = isSloped && isTaperedBall && !tbSteep
    ? slopeM / Math.sqrt(tbCotBetaSq - slopeM * slopeM)
    : 0

  const topZ = grid.topZ
  const stockBottomZ = grid.stockBottomZ
  const cellSize = grid.cellSize
  const originX = grid.originX
  const originY = grid.originY
  const minMoveZ = isPlasma ? stockBottomZ : Math.max(stockBottomZ, stationaryZ)
  const minMoveZRounded = Math.fround(minMoveZ)

  const crossings = DEFERRING_CROSSINGS.has(grid) ? undefined : grid.edgeCrossings
  const rimDistance = Math.max(0, toolRadius - cellSize)
  const rimDistanceSq = rimDistance * rimDistance
  const shapedTip = isBall || isVBit || isPointRoundover || isTaperedBall || bowlTray !== undefined
  const crossingCutter = crossings ? SHARED_CUTTER : null
  if (crossingCutter) {
    crossingCutter.set(
      x0, y0, z0, segDx, segDy, segDz, invSegLengthSq, xyStationary, stationaryZ,
      radiusSqWithTolerance, toolRadius, cutterProfileCode(toolType), vBitInvSlope, stockBottomZ, bowlTray, taperedBall,
    )
  }
  let crossColMin = grid.cols
  let crossColMax = -1
  let crossRowMin = grid.rows
  let crossRowMax = -1

  const winners = grid.winners
  const winnerTable = winnerIndex === undefined || winners === undefined ? undefined : grid.moveTable
  const winner = winnerIndex ?? WINNER_UNKNOWN
  let winnerColMin = grid.cols
  let winnerColMax = -1
  let winnerRowMin = grid.rows
  let winnerRowMax = -1

  if (isSloped) {
    const stepU = cellSize * segDx * invSegLength
    const stepC = cellSize * segDy * invSegLength
    const firstRelX = originX + (moveColStart + 0.5) * cellSize - x0
    for (let row = rowStart; row <= rowEnd; row += 1) {
      const y = originY + (row + 0.5) * cellSize
      const relY = y - y0
      const uRow0 = (firstRelX * segDx + relY * segDy) * invSegLength
      const cRow0 = (firstRelX * segDy - relY * segDx) * invSegLength
      const rowBase = (row - winRowStart) * winStride - winColStart
      for (let col = colStart; col <= colEnd; col += 1) {
        const idx = rowBase + col
        const curTopZ = topZ[idx]
        if (minMoveZRounded > curTopZ + 1e-9) continue
        const k = col - moveColStart
        const c = cRow0 + k * stepC
        const cSq = c * c
        if (cSq > radiusSqWithTolerance) continue
        const u = uRow0 + k * stepU
        let distanceSq: number
        if (u < 0) distanceSq = u * u + cSq
        else if (u > segLength) {
          const uEnd = u - segLength
          distanceSq = uEnd * uEnd + cSq
        } else distanceSq = cSq
        if (distanceSq > radiusSqWithTolerance) continue

        const rSecSq = toolRadiusSq - cSq
        let cutZ: number
        let tStar = 0
        let rimCheckDistSq = distanceSq
        if (isBall) {
          const zMargin = Math.abs(curTopZ) * 1e-6 + 1e-6
          const atStart = segDz > 0
            ? (u <= 0 || u * u <= ballSlopeFactorSq * rSecSq)
            : (u <= 0 && (rSecSq <= 0 || u * u >= ballSlopeFactorSq * rSecSq))
          if (atStart) {
            tStar = 0
            const sweptDistSq = u <= 0 ? Math.min(toolRadiusSq, distanceSq) : Math.min(toolRadiusSq, u * u + cSq)
            const remSq = toolRadiusSq - sweptDistSq
            const req = z0 + toolRadius - curTopZ - zMargin
            if (req > 0 && remSq < req * req) continue
            cutZ = z0 + toolRadius - Math.sqrt(remSq)
            rimCheckDistSq = sweptDistSq
          } else {
            const uEnd = u - segLength
            const atEnd = segDz > 0
              ? (uEnd >= 0 && (rSecSq <= 0 || uEnd * uEnd >= ballSlopeFactorSq * rSecSq))
              : (uEnd >= 0 || uEnd * uEnd <= ballSlopeFactorSq * rSecSq)
            if (atEnd) {
              tStar = 1
              const sweptDistSq = uEnd >= 0 ? Math.min(toolRadiusSq, distanceSq) : Math.min(toolRadiusSq, uEnd * uEnd + cSq)
              const remSq = toolRadiusSq - sweptDistSq
              const req = z0 + segDz + toolRadius - curTopZ - zMargin
              if (req > 0 && remSq < req * req) continue
              cutZ = z0 + segDz + toolRadius - Math.sqrt(remSq)
              rimCheckDistSq = sweptDistSq
            } else {
              const req = z0 + slopeM * u + toolRadius - curTopZ - zMargin
              if (req > 0 && rSecSq * ballOnePlusM2 < req * req) continue
              const rSec = rSecSq > 0 ? Math.sqrt(rSecSq) : 0
              cutZ = z0 + slopeM * u + toolRadius - rSec * ballSqrt1PlusM2
              if (crossingCutter !== null) {
                tStar = (u - ballSlopeFactor * rSec) * invSegLength
                const du = u - segLength * tStar
                rimCheckDistSq = Math.min(toolRadiusSq, du * du + cSq)
              }
            }
          }
        } else if (isVBit) {
          const rSec = rSecSq > 0 ? Math.sqrt(rSecSq) : 0
          const tLo = clamp((u - rSec) * invSegLength, 0, 1)
          const tHi = clamp((u + rSec) * invSegLength, tLo, 1)
          if (vBitSteep) {
            tStar = segDz > 0 ? tLo : tHi
          } else {
            const sStar = clamp(vBitSlopeFactor * Math.abs(c), -rSec, rSec)
            tStar = clamp((u - sStar) * invSegLength, tLo, tHi)
          }
          const du = u - segLength * tStar
          const sweptDistSq = Math.min(toolRadiusSq, du * du + cSq)
          cutZ = z0 + segDz * tStar + Math.sqrt(sweptDistSq) * vBitInvSlope
          rimCheckDistSq = sweptDistSq
        } else if (isTaperedBall) {
          const rSec = rSecSq > 0 ? Math.sqrt(rSecSq) : 0
          const tLo = clamp((u - rSec) * invSegLength, 0, 1)
          const tHi = clamp((u + rSec) * invSegLength, tLo, 1)
          let tFlute: number
          if (tbSteep) {
            tFlute = segDz > 0 ? tLo : tHi
          } else {
            let sStar: number
            if (cSq * tbCotBetaSq <= tbTanRadiusSq * (tbCotBetaSq - slopeM * slopeM)) {
              sStar = tbSphereSlopeFactor * Math.sqrt(Math.max(0, tbTipRadiusSq - cSq))
            } else {
              sStar = tbConeSlopeFactor * Math.abs(c)
            }
            sStar = clamp(sStar, -rSec, rSec)
            tFlute = clamp((u - sStar) * invSegLength, tLo, tHi)
          }
          const du = u - segLength * tFlute
          const sweptDistSq = Math.min(toolRadiusSq, du * du + cSq)
          const fluteZ = sweptDistSq <= tbTanRadiusSq
            ? z0 + segDz * tFlute + tbTipRadius - Math.sqrt(Math.max(0, tbTipRadiusSq - sweptDistSq))
            : z0 + segDz * tFlute + tbApexOffset + Math.sqrt(sweptDistSq) * tbCotBeta
          const tShoulder = segDz > 0 ? tLo : tHi
          const shoulderZ = z0 + segDz * tShoulder + tbCuttingLength
          if (shoulderZ < fluteZ) {
            cutZ = shoulderZ
            tStar = tShoulder
            const duShoulder = u - segLength * tShoulder
            rimCheckDistSq = Math.min(toolRadiusSq, duShoulder * duShoulder + cSq)
          } else {
            cutZ = fluteZ
            tStar = tFlute
            rimCheckDistSq = sweptDistSq
          }
        } else {
          const rSec = rSecSq > 0 ? Math.sqrt(rSecSq) : 0
          tStar = clamp((segDz > 0 ? u - rSec : u + rSec) * invSegLength, 0, 1)
          cutZ = z0 + segDz * tStar
          if (crossingCutter !== null) {
            const du = u - segLength * tStar
            rimCheckDistSq = Math.min(toolRadiusSq, du * du + cSq)
          }
        }

        const nextZ = cutZ > stockBottomZ ? cutZ : stockBottomZ
        const lowered = nextZ < curTopZ - 1e-9
        if (lowered) {
          topZ[idx] = nextZ
          if (attrLastItem !== undefined && topZ[idx] < curTopZ) attrLastItem[idx] = attrItemIndex
          changed += 1
          if (col < dirtyColMin) dirtyColMin = col
          if (col > dirtyColMax) dirtyColMax = col
          if (row < dirtyRowMin) dirtyRowMin = row
          if (row > dirtyRowMax) dirtyRowMax = row
          if (winners !== undefined) winners[idx] = winner
        } else if (winnerTable !== undefined && Math.fround(nextZ) <= curTopZ + 1e-9) {
          const current = winners![idx]
          if (current !== winner && current < WINNER_UNKNOWN) {
            const x = originX + (col + 0.5) * cellSize
            const tieT = clamp(((x - x0) * segDx + relY * segDy) * invSegLengthSq, 0, 1)
            const tieDx = x - (x0 + segDx * tieT)
            const tieDy = y - (y0 + segDy * tieT)
            const tieDistSq = tieDx * tieDx + tieDy * tieDy
            let deeper: boolean
            let level: boolean
            if (moveTableRadius(winnerTable, current) === toolRadius) {
              const currentSq = moveTableDistanceSq(winnerTable, current, x, y)
              deeper = tieDistSq < currentSq - 1e-18
              level = !deeper && tieDistSq <= currentSq + 1e-18
            } else {
              const reach = toolRadius - Math.sqrt(tieDistSq)
              const currentReach = moveTableReach(winnerTable, current, x, y)
              deeper = reach > currentReach + 1e-12
              level = !deeper && reach >= currentReach - 1e-12
            }
            if (deeper || (level && winner < current)) {
              winners![idx] = winner
              if (col < winnerColMin) winnerColMin = col
              if (col > winnerColMax) winnerColMax = col
              if (row < winnerRowMin) winnerRowMin = row
              if (row > winnerRowMax) winnerRowMax = row
            }
          }
        }
        if (
          crossingCutter !== null
          && (rimCheckDistSq > rimDistanceSq || distanceSq > rimDistanceSq || cutZ <= stockBottomZ)
          && (lowered || Math.fround(nextZ) <= curTopZ + 1e-9)
        ) {
          const relX = firstRelX + k * cellSize
          const t = u <= 0 ? 0 : u >= segLength ? 1 : u * invSegLength
          const ddx = relX - segDx * t
          const ddy = relY - segDy * t
          const outX = relX - segDx * tStar
          const outY = relY - segDy * tStar
          const cellZ = lowered ? topZ[idx] : curTopZ
          let written = stampEdgeCrossings(
            crossings!, topZ, grid.cols, grid.rows, originX, originY, cellSize, stockBottomZ,
            crossingCutter, col, row, cellZ, lowered, ddx, ddy,
          )
          if ((outX !== 0 && outX * ddx <= 0) || (outY !== 0 && outY * ddy <= 0)) {
            written |= stampEdgeCrossings(
              crossings!, topZ, grid.cols, grid.rows, originX, originY, cellSize, stockBottomZ,
              crossingCutter, col, row, cellZ, lowered,
              outX !== 0 && outX * ddx <= 0 ? outX : 0,
              outY !== 0 && outY * ddy <= 0 ? outY : 0,
            )
          }
          if (written !== 0) {
            if (col - 1 < crossColMin) crossColMin = col - 1
            if (col > crossColMax) crossColMax = col
            if (row - 1 < crossRowMin) crossRowMin = row - 1
            if (row > crossRowMax) crossRowMax = row
          }
        }
      }
    }
  } else {
    for (let row = rowStart; row <= rowEnd; row += 1) {
      const y = originY + (row + 0.5) * cellSize
      const relY = y - y0
      const relYSegDy = relY * segDy
      const rowBase = (row - winRowStart) * winStride - winColStart
      for (let col = colStart; col <= colEnd; col += 1) {
        const idx = rowBase + col
        const curTopZ = topZ[idx]
        if (minMoveZRounded > curTopZ + 1e-9) continue

        const x = originX + (col + 0.5) * cellSize
        const relX = x - x0

        let t = 0
        if (!xyStationary) {
          t = clamp((relX * segDx + relYSegDy) * invSegLengthSq, 0, 1)
        }
        const ddx = relX - segDx * t
        const ddy = relY - segDy * t
        const distanceSq = ddx * ddx + ddy * ddy
        if (distanceSq > radiusSqWithTolerance) continue

        const toolCenterZ = isPlasma
          ? stockBottomZ
          : xyStationary ? stationaryZ : z0 + segDz * t

        let cutZ: number
        if (isBall) {
          const clampedSq = Math.min(toolRadiusSq, distanceSq)
          cutZ = toolCenterZ + toolRadius - Math.sqrt(toolRadiusSq - clampedSq)
        } else if (isVBit) {
          cutZ = toolCenterZ + Math.sqrt(distanceSq) * vBitInvSlope
        } else if (bowlTray) {
          cutZ = toolCenterZ + bowlTraySurfaceOffset(bowlTray, Math.sqrt(distanceSq))
        } else if (isTaperedBall) {
          if (distanceSq <= tbTanRadiusSq) {
            cutZ = toolCenterZ + tbTipRadius - Math.sqrt(Math.max(0, tbTipRadiusSq - distanceSq))
          } else {
            const clampedDist = Math.min(toolRadius, Math.sqrt(distanceSq))
            cutZ = toolCenterZ + Math.min(tbCuttingLength, tbApexOffset + clampedDist * tbCotBeta)
          }
        } else if (isPointRoundover) {
          cutZ = toolCenterZ + pointRoundoverSurfaceOffset(toolRadius, Math.sqrt(distanceSq))
        } else {
          cutZ = toolCenterZ
        }

        const nextZ = cutZ > stockBottomZ ? cutZ : stockBottomZ
        const lowered = nextZ < curTopZ - 1e-9
        if (lowered) {
          topZ[idx] = nextZ
          if (attrLastItem !== undefined && topZ[idx] < curTopZ) attrLastItem[idx] = attrItemIndex
          changed += 1
          if (col < dirtyColMin) dirtyColMin = col
          if (col > dirtyColMax) dirtyColMax = col
          if (row < dirtyRowMin) dirtyRowMin = row
          if (row > dirtyRowMax) dirtyRowMax = row
          if (winners !== undefined) winners[idx] = winner
        } else if (winnerTable !== undefined && Math.fround(nextZ) <= curTopZ + 1e-9) {
          const current = winners![idx]
          if (current !== winner && current < WINNER_UNKNOWN) {
            let deeper: boolean
            let level: boolean
            if (moveTableRadius(winnerTable, current) === toolRadius) {
              const currentSq = moveTableDistanceSq(winnerTable, current, x, y)
              deeper = distanceSq < currentSq - 1e-18
              level = !deeper && distanceSq <= currentSq + 1e-18
            } else {
              const reach = toolRadius - Math.sqrt(distanceSq)
              const currentReach = moveTableReach(winnerTable, current, x, y)
              deeper = reach > currentReach + 1e-12
              level = !deeper && reach >= currentReach - 1e-12
            }
            if (deeper || (level && winner < current)) {
              winners![idx] = winner
              if (col < winnerColMin) winnerColMin = col
              if (col > winnerColMax) winnerColMax = col
              if (row < winnerRowMin) winnerRowMin = row
              if (row > winnerRowMax) winnerRowMax = row
            }
          }
        }
        if (
          crossingCutter !== null
          && (distanceSq > rimDistanceSq || (shapedTip && cutZ <= stockBottomZ))
          && (lowered || Math.fround(nextZ) <= curTopZ + 1e-9)
        ) {
          const written = stampEdgeCrossings(
            crossings!, topZ, grid.cols, grid.rows, originX, originY, cellSize, stockBottomZ,
            crossingCutter, col, row, lowered ? topZ[idx] : curTopZ, lowered, ddx, ddy,
          )
          if (written !== 0) {
            if (col - 1 < crossColMin) crossColMin = col - 1
            if (col > crossColMax) crossColMax = col
            if (row - 1 < crossRowMin) crossRowMin = row - 1
            if (row > crossRowMax) crossRowMax = row
          }
        }
      }
    }
  }

  if (winnerColMax >= 0) {
    crossColMin = Math.min(crossColMin, winnerColMin)
    crossColMax = Math.max(crossColMax, winnerColMax)
    crossRowMin = Math.min(crossRowMin, winnerRowMin)
    crossRowMax = Math.max(crossRowMax, winnerRowMax)
  }
  if (crossColMax >= 0) {
    dirtyColMin = Math.min(dirtyColMin, Math.max(0, crossColMin))
    dirtyColMax = Math.max(dirtyColMax, crossColMax)
    dirtyRowMin = Math.min(dirtyRowMin, Math.max(0, crossRowMin))
    dirtyRowMax = Math.max(dirtyRowMax, crossRowMax)
  }
  return {
    changedCount: changed,
    dirtyRegion: changed > 0 || crossColMax >= 0 ? { colMin: dirtyColMin, colMax: dirtyColMax, rowMin: dirtyRowMin, rowMax: dirtyRowMax } : null,
  }
}

export function computeSimulationStats(grid: SimulationGrid, processedMoveCount: number): SimulationStats {
  if (grid.topZ.length === 0) {
    let minTopZ = grid.stockTopZ
    if (grid.initialTopZ) {
      for (let index = 0; index < grid.initialTopZ.length; index += 1) {
        if (grid.initialTopZ[index] < minTopZ) minTopZ = grid.initialTopZ[index]
      }
    }
    return { removedCellCount: 0, minTopZ, maxRemovedDepth: 0, processedMoveCount }
  }

  const baseline = grid.initialTopZ
  if (baseline) {
    let removedCellCount = 0
    let minTopZ = grid.stockTopZ
    let maxRemovedDepth = 0
    for (let index = 0; index < grid.topZ.length; index += 1) {
      const z = grid.topZ[index]
      if (z < minTopZ) minTopZ = z
      if (z < baseline[index] - 1e-9) removedCellCount += 1
      const depth = baseline[index] - z
      if (depth > maxRemovedDepth) maxRemovedDepth = depth
    }
    return { removedCellCount, minTopZ, maxRemovedDepth, processedMoveCount }
  }

  let removedCellCount = 0
  let minTopZ = grid.stockTopZ
  for (let index = 0; index < grid.topZ.length; index += 1) {
    const z = grid.topZ[index]
    minTopZ = Math.min(minTopZ, z)
    if (z < grid.stockTopZ - 1e-9) removedCellCount += 1
  }
  return {
    removedCellCount,
    minTopZ,
    maxRemovedDepth: Math.max(0, grid.stockTopZ - minTopZ),
    processedMoveCount,
  }
}

const OUTLINE_TILE_CELLS = 16

/**
 * The edge crossings of a finished static replay (issue #973), worked out once
 * the heights are final instead of move by move.
 */
export class CrossingFinalizer {
  private readonly masks: Uint8Array
  private readonly tileCols: number
  private readonly tileRows: number
  private readonly tileStart: Int32Array
  private readonly tileCells: Int32Array
  private readonly tileTop: Float32Array
  private readonly cutter = new SweptCutter()
  private readonly grid: SimulationGrid
  private readonly crossings: Uint8Array
  private readonly tileSpan: number
  private readonly crossingWindow?: EdgeCrossingWindow
  private readonly winColStart: number
  private readonly winRowStart: number
  private readonly winCols: number

  constructor(grid: SimulationGrid, crossings: Uint8Array, crossingWindow?: EdgeCrossingWindow) {
    this.grid = grid
    this.crossings = crossings
    this.crossingWindow = crossingWindow
    this.winColStart = crossingWindow ? crossingWindow.winColStart : 0
    this.winRowStart = crossingWindow ? crossingWindow.winRowStart : 0
    this.winCols = crossingWindow ? crossingWindow.stride : grid.cols
    const winRows = crossingWindow ? crossingWindow.winRowEnd - crossingWindow.winRowStart + 1 : grid.rows
    crossings.fill(0)
    this.masks = crossingWindow
      ? outlineMasksWindow(grid.topZ, crossingWindow, grid.cellSize, grid.stockBottomZ)
      : outlineMasks(grid.topZ, grid.cols, grid.rows, grid.cellSize, grid.stockBottomZ)
    this.tileCols = Math.ceil(this.winCols / OUTLINE_TILE_CELLS)
    this.tileRows = Math.ceil(winRows / OUTLINE_TILE_CELLS)
    this.tileSpan = grid.cellSize * OUTLINE_TILE_CELLS
    const tileCount = this.tileCols * this.tileRows
    const counts = new Int32Array(tileCount + 1)
    this.tileTop = new Float32Array(tileCount).fill(-Infinity)
    for (let index = 0; index < this.masks.length; index += 1) {
      if (this.masks[index] === 0) continue
      const col = index % this.winCols
      const row = (index - col) / this.winCols
      const tile = Math.floor(row / OUTLINE_TILE_CELLS) * this.tileCols + Math.floor(col / OUTLINE_TILE_CELLS)
      counts[tile + 1] += 1
      if (grid.topZ[index] > this.tileTop[tile]) this.tileTop[tile] = grid.topZ[index]
    }
    for (let tile = 1; tile < counts.length; tile += 1) counts[tile] += counts[tile - 1]
    this.tileStart = counts
    this.tileCells = new Int32Array(counts[counts.length - 1])
    const fill = counts.slice(0, tileCount)
    for (let index = 0; index < this.masks.length; index += 1) {
      if (this.masks[index] === 0) continue
      const col = index % this.winCols
      const row = (index - col) / this.winCols
      this.tileCells[fill[Math.floor(row / OUTLINE_TILE_CELLS) * this.tileCols + Math.floor(col / OUTLINE_TILE_CELLS)]++] = index
    }
  }

  /** Refine the crossings of every outline cell this move cut to its final height. */
  move(
    move: ToolpathMove,
    toolRadius: number,
    toolType: SimulationReplayItem['toolType'],
    vBitAngle: number | null,
    bowlTray?: BowlTrayGeometry,
    taperedBall?: TaperedBallProfile,
  ): void {
    if (toolType === 'bowl_tray' && !bowlTray) return
    if (toolType === 'tapered_ball_endmill' && !taperedBall) return
    const grid = this.grid
    const lowest = Math.fround(toolType === 'plasma' ? grid.stockBottomZ : Math.min(move.from.z, move.to.z))
    const minX = (move.from.x < move.to.x ? move.from.x : move.to.x) - toolRadius - grid.originX
    const maxX = (move.from.x > move.to.x ? move.from.x : move.to.x) + toolRadius - grid.originX
    const minY = (move.from.y < move.to.y ? move.from.y : move.to.y) - toolRadius - grid.originY
    const maxY = (move.from.y > move.to.y ? move.from.y : move.to.y) + toolRadius - grid.originY
    const localOffsetX = this.winColStart * grid.cellSize
    const localOffsetY = this.winRowStart * grid.cellSize
    const tileColStart = Math.max(0, Math.floor((minX - localOffsetX) / this.tileSpan))
    const tileColEnd = Math.min(this.tileCols - 1, Math.floor((maxX - localOffsetX) / this.tileSpan))
    const tileRowStart = Math.max(0, Math.floor((minY - localOffsetY) / this.tileSpan))
    const tileRowEnd = Math.min(this.tileRows - 1, Math.floor((maxY - localOffsetY) / this.tileSpan))
    let configured = false
    for (let tileRow = tileRowStart; tileRow <= tileRowEnd; tileRow += 1) {
      for (let tileCol = tileColStart; tileCol <= tileColEnd; tileCol += 1) {
        const tile = tileRow * this.tileCols + tileCol
        if (this.tileTop[tile] < lowest - 1e-9) continue
        const end = this.tileStart[tile + 1]
        for (let k = this.tileStart[tile]; k < end; k += 1) {
          const index = this.tileCells[k]
          const height = grid.topZ[index]
          if (height < lowest - 1e-9) continue
          const localCol = index % this.winCols
          const localRow = (index - localCol) / this.winCols
          const col = this.winColStart + localCol
          const row = this.winRowStart + localRow
          const x = grid.originX + (col + 0.5) * grid.cellSize
          const y = grid.originY + (row + 0.5) * grid.cellSize
          if (x < minX + grid.originX || x > maxX + grid.originX || y < minY + grid.originY || y > maxY + grid.originY) continue
          if (!configured) {
            configureCutter(this.cutter, move, toolRadius, toolType, vBitAngle, grid.stockBottomZ, bowlTray, taperedBall)
            configured = true
          }
          const cut = this.cutter.cutAt(x, y)
          if (Math.fround(cut > grid.stockBottomZ ? cut : grid.stockBottomZ) > height + 1e-9) continue
          if (this.crossingWindow) {
            refineEdgeCrossingsWindow(
              this.crossings, grid.topZ, this.crossingWindow, grid.originX, grid.originY, grid.cellSize, grid.stockBottomZ,
              this.cutter, col, row, height, this.masks[index],
            )
          } else {
            refineEdgeCrossings(
              this.crossings, grid.topZ, grid.cols, grid.originX, grid.originY, grid.cellSize, grid.stockBottomZ,
              this.cutter, col, row, height, this.masks[index],
            )
          }
        }
      }
    }
  }
}
