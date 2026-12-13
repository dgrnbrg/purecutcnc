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
 * Dominant-axis strip-tiled CPU heightfield simulation replay & Verify kernels.
 *
 * Unifies with Seam 1 (`ComputePool`) and Seam 2 stage separation:
 * - Zero `three`, zero `csg`, zero `node:*`, zero DOM globals (`workerGraph.test.ts` clean).
 * - Dominant-axis (`sum|dx|` vs `sum|dy|`) strip partitioning + compact typed
 *   move-stream packing + per-strip bbox binning (`Uint32Array`).
 * - Shares `applyMoveKernel`, `applyWrappedMoveKernel`, and `CrossingFinalizer`
 *   in `replay.ts` via `replayMoveStreamOnWindow`.
 * - 1-cell read halo for `#973` `edgeCrossings` and periodic modulo `rows`/`cols`
 *   wrap on wrapped rotary `around` / `#1016` square grids.
 * - Strip-windowed `rasterTrianglesWindow` (`modelTarget`), strip-windowed
 *   `classifyModelDeviationWindow`, and strip-local connected-component
 *   extraction for `ModelDeviation` seam Union-Find merging.
 */

import { bowlTraySurfaceOffset, type BowlTrayGeometry } from '../../bowlTrayGeometry'
import { pointRoundoverSurfaceOffset } from '../../pointRoundoverGeometry'
import type { TaperedBallProfile } from '../../taperedBallGeometry'
import type { Project } from '../../types/project'
import {
  createComputePool,
  planComputePool,
  type ComputeJob,
  type ComputeJobResult,
  type ComputeKernel,
  type ComputePool,
  type ComputePoolOptions,
  type ComputeWorkerSource,
} from '../computePool/pool'
import type {
  ComputeWorkerPort,
  ComputeWorkerReply,
  ComputeWorkerRequest,
} from '../computePool/protocol'
import {
  COMPUTE_LEASE_PING_INTERVAL_MS,
  collectTransferables,
  estimateSetupBytes,
  isComputeWorkerReply,
  registerComputeKernel,
} from '../computePool/protocol'
import type { ToolpathMove } from '../toolpaths/types'
import type { ToolpathWarning } from '../toolpaths/warningCodes'
import {
  EDGE_CROSSING_STRIDE,
  SweptCutter,
  cutterProfileCode,
  outlineMasks,
  outlineMasksWindow,
  refineEdgeCrossings,
  refineEdgeCrossingsWindow,
  stampEdgeCrossings,
  type EdgeCrossingWindow,
} from './edgeCrossings'
import { createSimulationGrid } from './grid'
import {
  MOVE_TABLE_STRIDE,
  WINNER_NONE,
  WINNER_UNKNOWN,
  appendMoveTableEntry,
  moveTableDistanceSq,
  moveTableRadius,
  moveTableReach,
  moveTableToolSlot,
  reserveMoveTable,
  type MoveTableTool,
  type SimulationMoveTable,
} from './moveTable'
import { createTileSegmentArena } from './tileSegmentArena'
import { cutterRayIntervalInPlace } from './tools'
import type {
  DirtyRegion,
  SimulationBuildOptions,
  SimulationGrid,
  SimulationReplayItem,
  SimulationResult,
  SimulationStats,
} from './types'

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value))
}

function pointToCellRange(min: number, max: number, origin: number, cellSize: number, count: number): [number, number] {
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

function applyMoveKernel(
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

  // This is the hottest loop in the simulator (called per sub-move per frame
  // during playback and for the whole path on seeks/replays), so the cutter
  // profile is dispatched once per move and the distance math is inlined with
  // a squared-distance early-out. Flat endmills and drills never pay a sqrt.
  const radiusWithTolerance = toolRadius + 1e-9
  const radiusSqWithTolerance = radiusWithTolerance * radiusWithTolerance
  const isBall = toolType === 'ball_endmill'
  const isVBit = toolType === 'v_bit'
  const isPointRoundover = toolType === 'point_roundover'
  const isTaperedBall = toolType === 'tapered_ball_endmill' && taperedBall !== undefined
  // A torch is a flat through-cut: one kerf wide, the full sheet deep, at any Z
  // its path carries (the torch rides at cut height above the sheet). Like
  // `isBall`/`isVBit`, the profile is chosen once per move, not per cell.
  const isPlasma = toolType === 'plasma'
  const toolRadiusSq = toolRadius * toolRadius
  const vBitInvSlope = isVBit ? vBitInverseSlope(vBitAngle) : 0
  const tbTipRadius = isTaperedBall ? taperedBall.tipRadius : 0
  const tbTipRadiusSq = tbTipRadius * tbTipRadius
  const tbTanRadiusSq = isTaperedBall ? taperedBall.tanRadius * taperedBall.tanRadius : 0
  const tbCotBeta = isTaperedBall ? taperedBall.cotBeta : 0
  const tbCotBetaSq = tbCotBeta * tbCotBeta
  const tbApexOffset = isTaperedBall ? taperedBall.apexOffset : 0
  // Sloped 3D flat milling moves (flat/drill, ball, V-bit, tapered ball) evaluate the exact
  // closed-form lower envelope over the cutter's chord [tLo, tHi] so ramps and
  // 3D surface passes do not leave phantom stock or depend on subdivision.
  // Horizontal, stationary, plasma, bowl/tray, and point-roundover moves keep
  // their single-pose fast path byte-for-byte.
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
  // Every cutter profile has surface offset >= 0 above its tip plane (plasma
  // forces stockBottomZ). Because Math.fround is monotone and topZ is float32,
  // a cell below minMoveZRounded can neither be lowered nor tie for winners or
  // edge crossings, so it can be skipped before any distance or envelope math.
  const minMoveZ = isPlasma ? stockBottomZ : Math.max(stockBottomZ, stationaryZ)
  const minMoveZRounded = Math.fround(minMoveZ)

  // Issue #973: where this move's boundary falls between cell centres. Only
  // cells near the rim of its reach, or (for a ball or V-bit) where it reaches
  // the stock bottom, can sit beside a wall it makes; the rest skip on one
  // compare. A grid without `edgeCrossings` (rotary) pays nothing.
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

  // Issue #1209: which move set each cell's height. A lowered cell takes this
  // move. A cell this move leaves at the same height (a shared floor, the stock
  // bottom) keeps whichever move contains its centre more deeply, the lower
  // index on a tie, so the winner never depends on the order moves arrive in.
  // A move without an index marks what it lowers unknown.
  const winners = grid.winners
  const winnerTable = winnerIndex === undefined ? undefined : grid.moveTable
  const winner = winnerIndex ?? WINNER_UNKNOWN
  let winnerColMin = grid.cols
  let winnerColMax = -1
  let winnerRowMin = grid.rows
  let winnerRowMax = -1

  if (isSloped) {
    // Dedicated sloped hot loop in orthonormal move coordinates (u, c):
    // avoids redundant 2D (t, ddx, ddy) projections and steps linearly in col.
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
        if (minMoveZRounded > curTopZ + 1e-9) {
          continue
        }
        const k = col - moveColStart
        const c = cRow0 + k * stepC
        const cSq = c * c
        if (cSq > radiusSqWithTolerance) {
          continue
        }
        const u = uRow0 + k * stepU
        let distanceSq: number
        if (u < 0) {
          distanceSq = u * u + cSq
        } else if (u > segLength) {
          const uEnd = u - segLength
          distanceSq = uEnd * uEnd + cSq
        } else {
          distanceSq = cSq
        }
        if (distanceSq > radiusSqWithTolerance) {
          continue
        }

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
            if (req > 0 && remSq < req * req) {
              continue
            }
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
              if (req > 0 && remSq < req * req) {
                continue
              }
              cutZ = z0 + segDz + toolRadius - Math.sqrt(remSq)
              rimCheckDistSq = sweptDistSq
            } else {
              const req = z0 + slopeM * u + toolRadius - curTopZ - zMargin
              if (req > 0 && rSecSq * ballOnePlusM2 < req * req) {
                continue
              }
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
          let tLo = (u - rSec) * invSegLength
          if (tLo < 0) tLo = 0
          else if (tLo > 1) tLo = 1
          let tHi = (u + rSec) * invSegLength
          if (tHi < tLo) tHi = tLo
          else if (tHi > 1) tHi = 1
          if (vBitSteep) {
            tStar = segDz > 0 ? tLo : tHi
          } else {
            let sStar = vBitSlopeFactor * Math.abs(c)
            if (sStar < -rSec) sStar = -rSec
            else if (sStar > rSec) sStar = rSec
            const rawT = (u - sStar) * invSegLength
            tStar = rawT < tLo ? tLo : rawT > tHi ? tHi : rawT
          }
          const du = u - segLength * tStar
          const sweptDistSq = Math.min(toolRadiusSq, du * du + cSq)
          cutZ = z0 + segDz * tStar + Math.sqrt(sweptDistSq) * vBitInvSlope
          rimCheckDistSq = sweptDistSq
        } else if (isTaperedBall) {
          const rSec = rSecSq > 0 ? Math.sqrt(rSecSq) : 0
          let tLo = (u - rSec) * invSegLength
          if (tLo < 0) tLo = 0
          else if (tLo > 1) tLo = 1
          let tHi = (u + rSec) * invSegLength
          if (tHi < tLo) tHi = tLo
          else if (tHi > 1) tHi = 1
          if (tbSteep) {
            tStar = segDz > 0 ? tLo : tHi
          } else {
            let sStar: number
            if (cSq * tbCotBetaSq <= tbTanRadiusSq * (tbCotBetaSq - slopeM * slopeM)) {
              sStar = tbSphereSlopeFactor * Math.sqrt(Math.max(0, tbTipRadiusSq - cSq))
            } else {
              sStar = tbConeSlopeFactor * Math.abs(c)
            }
            if (sStar < -rSec) sStar = -rSec
            else if (sStar > rSec) sStar = rSec
            const rawT = (u - sStar) * invSegLength
            tStar = rawT < tLo ? tLo : rawT > tHi ? tHi : rawT
          }
          const du = u - segLength * tStar
          const sweptDistSq = Math.min(toolRadiusSq, du * du + cSq)
          if (sweptDistSq <= tbTanRadiusSq) {
            cutZ = z0 + segDz * tStar + tbTipRadius - Math.sqrt(Math.max(0, tbTipRadiusSq - sweptDistSq))
          } else {
            cutZ = z0 + segDz * tStar + tbApexOffset + Math.sqrt(sweptDistSq) * tbCotBeta
          }
          rimCheckDistSq = sweptDistSq
        } else {
          const rSec = rSecSq > 0 ? Math.sqrt(rSecSq) : 0
          tStar = (segDz > 0 ? u - rSec : u + rSec) * invSegLength
          if (tStar < 0) tStar = 0
          else if (tStar > 1) tStar = 1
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
            let tieT = ((x - x0) * segDx + relY * segDy) * invSegLengthSq
            if (tieT < 0) tieT = 0
            else if (tieT > 1) tieT = 1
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
        if (minMoveZRounded > curTopZ + 1e-9) {
          continue
        }

        const x = originX + (col + 0.5) * cellSize
        const relX = x - x0

        let t = 0
        if (!xyStationary) {
          t = (relX * segDx + relYSegDy) * invSegLengthSq
          if (t < 0) t = 0
          else if (t > 1) t = 1
        }
        const ddx = relX - segDx * t
        const ddy = relY - segDy * t
        const distanceSq = ddx * ddx + ddy * ddy
        if (distanceSq > radiusSqWithTolerance) {
          continue
        }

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
            cutZ = toolCenterZ + tbApexOffset + clampedDist * tbCotBeta
          }
        } else if (isPointRoundover) {
          cutZ = toolCenterZ + pointRoundoverSurfaceOffset(toolRadius, Math.sqrt(distanceSq))
        } else {
          // flat_endmill, drill and the plasma torch cut a flat bottom at the
          // tool center Z (the torch's is forced to the stock bottom above).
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
            // Same cutter (the usual tie, passes of one operation): compare
            // squared distances and skip both roots.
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
          // topZ is float32: a depth that rounds down in it still matches.
          && (lowered || Math.fround(nextZ) <= curTopZ + 1e-9)
        ) {
          const written = stampEdgeCrossings(
            crossings!, topZ, grid.cols, grid.rows, originX, originY, cellSize, stockBottomZ,
            crossingCutter, col, row, lowered ? topZ[idx] : curTopZ, lowered, ddx, ddy,
          )
          if (written !== 0) {
            // The edge is stored on its low-index cell, which may be the
            // neighbour on the low side; widen by one so an upload covers it.
            if (col - 1 < crossColMin) crossColMin = col - 1
            if (col > crossColMax) crossColMax = col
            if (row - 1 < crossRowMin) crossRowMin = row - 1
            if (row > crossRowMax) crossRowMax = row
          }
        }
      }
    }
  }

  // A winner can change with no height changing (the tie rule above).
  if (winnerColMax >= 0) {
    crossColMin = Math.min(crossColMin, winnerColMin)
    crossColMax = Math.max(crossColMax, winnerColMax)
    crossRowMin = Math.min(crossRowMin, winnerRowMin)
    crossRowMax = Math.max(crossRowMax, winnerRowMax)
  }
  // A crossing can move with no height changing (a second pass at the same
  // depth reaching a little further), so the dirty region covers both.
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

/**
 * The widest sheet-space angle any cell this move can lower may sit at (issue
 * #1016 C2-F8, F8b). This is the across bound of the per-move search box: the
 * tighter its profile, the fewer cells the hot loop touches.
 *
 * A cuttable cell always has `top > floor`, where `floor` is the deeper of the
 * stock bottom and the move's lowest tip: every profile's ray interval `lo` is
 * at or above its own tip, and a cell at or below the tip cannot be lowered. The
 * exact reach then depends on the solid, not just `rt / floor`:
 *
 *  - **Flat/drill.** The bottom face is the plane `x = tip`, radius `rt`. The
 *    widest ray from the bar axis that still meets the solid with `r >= floor`
 *    is `atan(rt / tip)` when the tip is above 0, and widens to `asin(rt/floor)`
 *    once the bottom face reaches the axis and the stock bottom is higher than
 *    the cutter. The old sheet bound `π/2 · R0` was up to twice too wide.
 *  - **Ball.** The nose's widest angular chord is the tangent from the pivot,
 *    `asin(rt / (tip + rt))`, far narrower than the flat cylinder's bound. Once
 *    the allowed radius is beyond that tangent, the shank's `asin(rt / floor)`
 *    covers it.
 *  - **V-bit.** The cone is widest at its truncation disc, so the bound is
 *    `atan(rt / (tip + rt / slope))`; a truncation at or below the pivot spans
 *    the whole half period.
 *
 * These are upper bounds on the solid, so no cuttable cell is skipped; the tests
 * check that against the dense oracle and the 25 mm square-to-round case.
 */
export function wrappedAcrossReachAngle(
  toolType: SimulationReplayItem['toolType'],
  toolRadius: number,
  tipMin: number,
  tipFloor: number,
  vBitAngle: number | null,
): number {
  if (toolType === 'ball_endmill') {
    const centre = tipMin + toolRadius
    if (centre <= toolRadius) return Math.PI / 2
    const tangentRadiusSq = centre * centre - toolRadius * toolRadius
    if (tipFloor > 0 && tipFloor * tipFloor > tangentRadiusSq) {
      // The tangent is below the deepest cell the stock leaves cuttable; the
      // shank's cylinder bound is the safe one.
      return Math.asin(toolRadius / tipFloor)
    }
    return Math.asin(toolRadius / centre)
  }

  if (toolType === 'v_bit') {
    const includedAngle = Math.max(1, Math.min(179, vBitAngle ?? 60))
    const slope = Math.tan((includedAngle * Math.PI) / 360)
    if (slope <= 1e-9 || tipMin <= 0) return Math.PI / 2
    const truncation = tipMin + toolRadius / slope
    return truncation > 0 ? Math.atan(toolRadius / truncation) : Math.PI / 2
  }

  // flat_endmill and drill: a cylinder bottomed at the move's deepest tip.
  if (tipMin <= 0) {
    if (tipFloor <= 0) return Math.PI / 2
    return tipFloor <= toolRadius ? Math.PI / 2 : Math.asin(toolRadius / tipFloor)
  }
  if (tipFloor * tipFloor >= tipMin * tipMin + toolRadius * toolRadius) {
    return Math.asin(toolRadius / tipFloor)
  }
  return Math.atan(toolRadius / tipMin)
}

/** The single-event fast path, and the multi-event fixed point, in one place. */
function fixedPointTop(lo: readonly number[], hi: readonly number[], count: number, top: number, stockBottomZ: number): number {
  if (count === 0) return top
  let nextTop = top
  if (count === 1) {
    if (nextTop <= hi[0]) {
      const candidate = lo[0] > stockBottomZ ? lo[0] : stockBottomZ
      if (candidate < nextTop - 1e-9) nextTop = candidate
    }
    return nextTop
  }
  // The operators are monotone and deflationary; a fair sweep reaches their
  // greatest fixed point below `top` in at most eventCount + 1 passes. That
  // fixed point is what makes the result order-independent.
  for (let pass = 0; pass <= count; pass += 1) {
    let lowered = false
    for (let event = 0; event < count; event += 1) {
      if (nextTop > hi[event]) continue
      const candidate = lo[event] > stockBottomZ ? lo[event] : stockBottomZ
      if (candidate < nextTop - 1e-9) {
        nextTop = candidate
        lowered = true
      }
    }
    if (!lowered) break
  }
  return nextTop
}

/**
 * The interval one cutter image removes from one cell at sweep parameter `t`,
 * or `false` when that image misses the ray. Writes `wrappedRayScratch` so the
 * hot loop never allocates; read it immediately.
 */
const wrappedRayScratch = { lo: 0, hi: 0 }

function wrappedRayInterval(
  isBall: boolean,
  toolType: SimulationReplayItem['toolType'],
  toolRadius: number,
  vBitAngle: number | null,
  top: number,
  alongCell: number,
  acrossCell: number,
  alongFrom: number,
  alongDelta: number,
  acrossFrom: number,
  acrossDelta: number,
  imageShift: number,
  t: number,
  sweepStationary: boolean,
  stationaryZ: number,
  sweepZ0: number,
  sweepDz: number,
  invFrameRadius: number,
): boolean {
  const toolCenterZ = sweepStationary ? stationaryZ : sweepZ0 + sweepDz * t
  // Every profile's interval starts at or above its own tip.
  if (top <= toolCenterZ) return false
  const alongOffset = alongCell - (alongFrom + alongDelta * t)
  // No profile reaches further from its axial plane than its radius.
  if (alongOffset > toolRadius || alongOffset < -toolRadius) return false
  const angle = (acrossCell - (acrossFrom + imageShift + acrossDelta * t)) * invFrameRadius
  const absAngle = angle < 0 ? -angle : angle
  if (absAngle >= Math.PI / 2) return false
  if (isBall && toolCenterZ > 0) {
    // Cheap lower bound on the ball's entry radius on this ray. The nose entry
    // is `z + C·D²/2 - …` (C = z + rt); when the ray is beyond the sphere's
    // reach only the shank is left, whose entry is at least C. A cell at or
    // below this cannot be lowered.
    const c = toolCenterZ + toolRadius
    const absAngleSq = absAngle * absAngle
    const sinLower = absAngle - (absAngleSq * absAngle) / 6
    let loLower: number
    if (c * sinLower > toolRadius) {
      loLower = c
    } else {
      const k = (c * c) / (2 * toolRadius) - c / 2 - (c * c * absAngleSq) / (6 * toolRadius)
      loLower = toolCenterZ + (k > 0 ? absAngleSq * k : 0)
    }
    if (top <= loLower) return false
  }
  const interval = cutterRayIntervalInPlace(toolType, toolRadius, toolCenterZ, vBitAngle, alongOffset, angle)
  if (interval === null) return false
  wrappedRayScratch.lo = interval.lo
  wrappedRayScratch.hi = interval.hi
  return true
}

/**
 * Whether a move needs the swept ramp path (issue #1048 review). A move whose Z
 * changes by no more than one cell across the cutter's diameter cannot
 * under-cut by more than the grid's height resolution, so the exact nearest-pose
 * path handles it. The threshold is absolute, so a truncated replay and every
 * playback piece agree on it.
 */
export function wrappedNeedsSweep(
  grid: SimulationGrid,
  sweep: ToolpathMove,
  toolRadius: number,
): boolean {
  const pathLength = Math.hypot(sweep.to.x - sweep.from.x, sweep.to.y - sweep.from.y)
  const dz = sweep.to.z - sweep.from.z
  if (!(pathLength > 1e-6) || dz === 0) return false
  const slope = Math.abs(dz) / pathLength
  return slope * 2 * toolRadius > grid.cellSize
}

/**
 * The fraction of a source move between adjacent ramp sweep poses. It is
 * absolute — derived only from the move's slope and the grid's cell height — so
 * a truncated replay and every playback piece sample exactly the same poses.
 * Returns 0 for a move the nearest pose is accurate enough for.
 */
export function wrappedSweepStep(
  grid: SimulationGrid,
  sweep: ToolpathMove,
  toolRadius: number,
): number {
  if (!wrappedNeedsSweep(grid, sweep, toolRadius)) return 0
  const pathLength = Math.hypot(sweep.to.x - sweep.from.x, sweep.to.y - sweep.from.y)
  const dz = sweep.to.z - sweep.from.z
  // Half a cell of Z per sample keeps the swept depth well inside the grid's
  // height resolution; the sample's along position follows from the slope.
  const step = (grid.cellSize * 0.5) / (Math.abs(dz) / pathLength)
  return step / pathLength
}

/** First index of the ascending `sorted` array whose value is >= `value`. */
function sampleLowerBound(sorted: readonly number[], value: number, length = sorted.length): number {
  let low = 0
  let high = length
  while (low < high) {
    const mid = (low + high) >>> 1
    if (sorted[mid] < value - 1e-12) low = mid + 1
    else high = mid
  }
  return low
}

/** First index of the ascending `sorted` array whose value is > `value`. */
function sampleUpperBound(sorted: readonly number[], value: number, length = sorted.length): number {
  let low = 0
  let high = length
  while (low < high) {
    const mid = (low + high) >>> 1
    if (sorted[mid] <= value + 1e-12) low = mid + 1
    else high = mid
  }
  return low
}

/** Every absolute ramp sample fraction of `sweep`, endpoint included. */
export function wrappedSweepSampleFractions(
  grid: SimulationGrid,
  sweep: ToolpathMove,
  toolRadius: number,
): number[] {
  return sweepScheduleFor(grid, sweep, toolRadius).fractions.slice()
}

/**
 * The ramp sample schedule of one source move (issue #1048 correction 3).
 *
 * Playback applies the same source move once per rendered frame — dozens of
 * times for a long plunge or ramp — and every piece used to re-derive the
 * identical absolute schedule and allocate it afresh. The schedule is a pure
 * function of the source move and the grid (it is absolute precisely so batch
 * and playback agree), so it is cached per move object and per grid cell size.
 * A move that needs no sweep caches an empty schedule; a move that does caches
 * one array reused by every piece.
 */
interface SweepSchedule {
  cellSize: number
  toolRadius: number
  fractions: readonly number[]
}

const EMPTY_SCHEDULE: readonly number[] = []
const sweepSchedules = new WeakMap<ToolpathMove, SweepSchedule[]>()

/**
 * One real ramp-schedule derivation: a cache miss that built the schedule of
 * `move` for this grid cell size and cutter radius (issue #1111). The counts are
 * a property of the path, not of the machine, so they gate the schedule cache
 * without measuring time.
 */
export interface SweepScheduleDerivation {
  /** The source move the schedule describes; its object identity is the cache key. */
  move: ToolpathMove
  cellSize: number
  toolRadius: number
  /** Absolute sample fractions in the derived schedule; 0 means it needs no sweep. */
  sampleCount: number
}

export type SweepScheduleObserver = (derivation: SweepScheduleDerivation) => void

let sweepScheduleObserver: SweepScheduleObserver | null = null

/**
 * Opt-in diagnostic seam around the schedule cache (issue #1111). It reports
 * every real derivation — a cache miss that built a schedule — and nothing when
 * the cache serves the schedule, so the number of derivations measures the work
 * the cache saves independently of load. Off by default, and nothing in the app
 * installs an observer.
 *
 * It only reads the cache's decision: it is called after the entry is stored and
 * cannot change which schedule is returned, so collection leaves the simulation
 * grid byte-identical. Pass `null` to stop collecting.
 */
export function setSweepScheduleObserver(observer: SweepScheduleObserver | null): void {
  sweepScheduleObserver = observer
}

function sweepScheduleFor(
  grid: SimulationGrid,
  sweep: ToolpathMove,
  toolRadius: number,
): SweepSchedule {
  const cellSize = grid.cellSize
  let entries = sweepSchedules.get(sweep)
  if (entries) {
    for (const entry of entries) {
      if (entry.cellSize === cellSize && entry.toolRadius === toolRadius) return entry
    }
  } else {
    entries = []
    sweepSchedules.set(sweep, entries)
  }

  const tStep = wrappedSweepStep(grid, sweep, toolRadius)
  const fractions: readonly number[] = tStep > 0
    ? buildSweepFractions(tStep)
    : EMPTY_SCHEDULE
  const entry = { cellSize, toolRadius, fractions }
  entries.push(entry)
  sweepScheduleObserver?.({ move: sweep, cellSize, toolRadius, sampleCount: fractions.length })
  return entry
}

function buildSweepFractions(tStep: number): number[] {
  const out: number[] = []
  for (let k = 0; ; k += 1) {
    const t = k * tStep
    if (t > 1 + 1e-12) break
    out.push(t >= 1 - 1e-12 ? 1 : t)
    if (t >= 1 - 1e-12) break
  }
  if (out[out.length - 1] < 1 - 1e-12) out.push(1)
  return out
}

/**
 * The wrapped (Around) cut kernel (issues #1016 C2-F8 and F8b): the same
 * per-move parameterization as {@link applyMoveKernel}, but each cell is
 * resolved against the cutter's true solid instead of the flat-sheet circle.
 *
 * In the unrolled sheet an across distance `u` is arc length at the frame
 * radius `R0 = period / 2π`, i.e. an angle `u / R0`. A cell at radius `r` and
 * angle `D` from the tool line is therefore `r·sin D` across the cutter and
 * `r·cos D` along it, not `u` across and flat. `cutterRayInterval` turns that
 * into the exact radial span this column loses. A cell keeps one radius, so the
 * cutter only lowers it when it also reaches the outside (`top <= hi`); a cutter
 * that passes through the middle leaves the outer shell in place. Cells are
 * never raised.
 *
 * `move` is the motion this application may remove — the whole move for a batch
 * replay, one elapsed piece (or partial piece) for playback. `sweep` is the
 * source move the cutter is resolved against, so a split path uses the same
 * cutter parameters as the unsplit one, and `elapsed` is the fraction of
 * `sweep` that this application has reached (1 for a batch replay). Every cell
 * inside the applied piece's swept footprint is evaluated against *all* the
 * source move's periodic cutter images, and the intervals are applied until
 * their cut reaches a fixed point (F8b):
 *
 *  - The fixed point depends only on the set of intervals and the incoming top,
 *    not on the order they are applied in, so overlapping seam copies cannot
 *    leave finished playback different from a batch replay. It also makes
 *    repeated application idempotent, which is what lets a playback piece cut a
 *    cell early and a later piece touch it again without changing the result.
 *  - A **ramp** (a move whose Z changes while it moves) is swept, not resolved
 *    at each cell's nearest pose. The cutter is a disk whose edge can reach a
 *    cell before or after the cell's closest approach, and on an ascending move
 *    that earlier pose is *lower* (issue #1048 review): a flat cutter at
 *    (4.95, -0.258) of the 3 mm rise from (2,0,1) to (10,0,4) is reached at
 *    x ≈ 3.95 with its bottom at 1.731, while the nearest pose is x = 4.95 at
 *    2.106. A later pose cannot put material back, so the batch must cut at the
 *    swept minimum too. The sweep has **one fixed set of sample poses**, a
 *    function of the source move and the grid only (half a cell of Z apart,
 *    {@link wrappedSweepSampleFractions}); the batch applies all of them and a
 *    playback piece applies exactly those with `t <= elapsed` plus each cell's
 *    nearest pose once the piece has reached it. It never adds the reached
 *    endpoint as an extra pose, so the union over any sequence of pieces is the
 *    batch set and the finished playback equals the batch for every step size;
 *    playback may lag the true pose by under one sample step. Cells are only
 *    evaluated against the poses whose cutter footprint can reach their current
 *    top (the along/across index range below), so the cost is proportional to
 *    the cutter's footprint, not the move's length. A move whose Z changes by
 *    less than one cell across the cutter's diameter uses the exact single-pose
 *    path (the nearest pose is then within the grid's resolution); a part-played
 *    *horizontal* move keeps that path clamped to `min(t, elapsed)`, so a
 *    thread's next turn or a ring's far seam image cannot cut a slot the cutter
 *    has not reached. Every cutter solid lies inside the cylinder of radius
 *    `toolRadius` about its axis, so a pose can only reach a cell whose current
 *    top is `h` when its along offset is within `toolRadius` and
 *    `h·|sin(angle)| <= toolRadius`; that is the per-cell index range, widened
 *    as the fixed point lowers `h`, for axial and circumferential motion alike.
 *  - A cell at or below the deepest tip this move can reach (`tipFloor`) can
 *    never be lowered, so it is rejected before the trigonometric work. The
 *    across box uses the tight profile-specific reach from
 *    {@link wrappedAcrossReachAngle}, which is exact for the ball and V-bit and
 *    much narrower than the old flat bound.
 */

function applyWrappedMoveKernel(
  grid: SimulationGrid,
  move: ToolpathMove,
  toolRadius: number,
  toolType: SimulationReplayItem['toolType'],
  vBitAngle: number | null,
  sweep: ToolpathMove,
  elapsed: number,
  stripWin?: ReplayWindowBounds,
): ApplyMoveResult {
  // The sheet's across coordinate is arc length at the frame radius, so the
  // angular distance from the tool line is `across / R0`. The bar axis is the
  // other sheet axis; nothing downstream needs the stock shape.
  const wrap = grid.wrap
  if (!wrap) return { changedCount: 0, dirtyRegion: null }
  const acrossIsX = wrap.axis === 'x'
  const frameRadius = wrap.period / (2 * Math.PI)
  const invFrameRadius = 1 / frameRadius
  const isBall = toolType === 'ball_endmill'

  const sweepX = sweep.from.x
  const sweepY = sweep.from.y
  const sweepDx = sweep.to.x - sweepX
  const sweepDy = sweep.to.y - sweepY
  const sweepLengthSq = sweepDx * sweepDx + sweepDy * sweepDy
  const sweepStationary = sweepLengthSq <= 1e-12
  const invSweepLengthSq = sweepStationary ? 0 : 1 / sweepLengthSq
  const sweepZ0 = sweep.from.z
  const sweepDz = sweep.to.z - sweepZ0
  // A plunge's depth is the deepest end of the piece actually applied, so its
  // sub-segments deepen progressively and their union is the full plunge.
  const stationaryZ = Math.min(move.from.z, move.to.z)

  const alongAxis = acrossIsX ? 'y' as const : 'x' as const
  const acrossAxis = acrossIsX ? 'x' as const : 'y' as const
  const alongFrom = acrossIsX ? sweepY : sweepX
  const alongDelta = acrossIsX ? sweepDy : sweepDx
  const acrossFrom = acrossIsX ? sweepX : sweepY
  const acrossDelta = acrossIsX ? sweepDx : sweepDy

  // A cuttable cell is strictly above the deepest tip, so the tight
  // profile-specific angular reach covers every cell the solid can lower.
  const tipMin = Math.min(sweep.from.z, sweep.to.z)
  const tipFloor = Math.max(grid.stockBottomZ, tipMin)
  const acrossReach = wrappedAcrossReachAngle(toolType, toolRadius, tipMin, tipFloor, vBitAngle) * frameRadius

  // The periodic images are a property of the source move, not of the piece:
  // batch and playback must evaluate the same set. A copy is needed when the
  // move's reach crosses a sheet seam.
  const low = acrossIsX ? grid.originX : grid.originY
  const high = low + wrap.period
  const sweepAcrossMin = Math.min(sweep.from[acrossAxis], sweep.to[acrossAxis])
  const sweepAcrossMax = Math.max(sweep.from[acrossAxis], sweep.to[acrossAxis])
  const shifts: number[] = [0]
  if (sweepAcrossMin - acrossReach < low) shifts.push(wrap.period)
  if (sweepAcrossMax + acrossReach > high) shifts.push(-wrap.period)
  const imageCount = shifts.length

  const topZ = grid.topZ
  const stockBottomZ = grid.stockBottomZ
  const cellSize = grid.cellSize
  const originX = grid.originX
  const originY = grid.originY
  const gridMaxX = originX + grid.cols * cellSize
  const gridMaxY = originY + grid.rows * cellSize

  // A part-played move only cuts the part of the source move it has reached
  // (issue #1048). Fractions within a rounding step of the finish are the full
  // move, so the finished playback takes the batch path bit for bit.
  const partial = elapsed < 1
  const reached = partial ? (elapsed > 0 ? elapsed : 0) : 1
  // A flat/drill cutter at a constant Z whose across position does not change
  // removes along the same ray at every pose: its interval's lower end is
  // `tip / cos(angle)`, a function of the across angle only. The batch ceiling
  // of a partial move therefore cannot be deeper than the reached pose's own
  // fixed point, and need not be evaluated. An across move (a thread's rotation,
  // a ring) still needs it, as does a ball/V-bit whose entry depends on the along
  // offset, and any ramp.
  const capRedundant = sweepDz === 0
    && acrossDelta === 0
    && (toolType === 'flat_endmill' || toolType === 'drill')

  // Ramps are swept at sample poses (see the doc comment). The poses are an
  // absolute property of the source move and the grid — never of the playback
  // frame — so every piece applies exactly the sub-set with `t <= elapsed` and
  // the union over any sequence of pieces is the batch set. The piece's reached
  // endpoint is not added as a pose: playback may lag the true pose by less
  // than one sample step, and adding it would make the finish frame-dependent.
  //
  // The schedule itself is cached per source move (correction 3): only the
  // prefix length this piece has reached is recomputed, by binary search, so a
  // ramp that is applied once per frame allocates no schedule and derives no
  // fractions again. A stationary move (a vertical plunge, whose footprint does
  // not change with `t`) has an empty schedule and keeps the nearest-pose path.
  const schedule = sweepScheduleFor(grid, sweep, toolRadius)
  const fractions = schedule.fractions
  const ramp = fractions.length > 0
  const rampPrefixLength = ramp && reached < 1
    ? sampleUpperBound(fractions, reached)
    : fractions.length

  // Reused per cell, so the hot loop stays allocation-free. `pose*` holds every
  // interval already evaluated for this cell; `seenSample` stamps which absolute
  // poses they came from, so a widening pass never evaluates one twice. `cap*`
  // is the horizontal batch ceiling.
  const reachedLo = [0, 0, 0]
  const reachedHi = [0, 0, 0]
  const capLo = [0, 0, 0]
  const capHi = [0, 0, 0]
  // + 2 leaves room for the nearest-pose intervals and a sample that coincides
  // with one of them (duplicates only repeat an interval already in the set).
  const poseLo: number[] = ramp ? new Array<number>(imageCount * (rampPrefixLength + 2)) : []
  const poseHi: number[] = ramp ? new Array<number>(imageCount * (rampPrefixLength + 2)) : []
  const seenSample = ramp ? new Uint32Array(rampPrefixLength) : new Uint32Array(0)
  let cellSerial = 0

  let changed = 0
  let dirtyColMin = grid.cols
  let dirtyColMax = -1
  let dirtyRowMin = grid.rows
  let dirtyRowMax = -1
  const winColStart = stripWin ? stripWin.colStart : 0
  const winColEnd = stripWin ? stripWin.colEnd : grid.cols - 1
  const winRowStart = stripWin ? stripWin.rowStart : 0
  const winRowEnd = stripWin ? stripWin.rowEnd : grid.rows - 1
  const winStride = stripWin ? stripWin.stride : grid.cols
  const attrLastItem = stripWin?.lastItem
  const attrItemIndex = stripWin?.itemIndex ?? -1

  // The applied piece is walked once per image whose footprint can touch the
  // grid. Every cell in that footprint is resolved against the full image set
  // at the pose the piece has reached, so a reached cell gets the same fixed
  // point as the batch replay of the truncated path. Re-walking an overlap is
  // idempotent.
  for (const shift of shifts) {
    const acrossMin = Math.min(move.from[acrossAxis], move.to[acrossAxis]) + shift - acrossReach
    const acrossMax = Math.max(move.from[acrossAxis], move.to[acrossAxis]) + shift + acrossReach
    const alongMin = Math.min(move.from[alongAxis], move.to[alongAxis]) - toolRadius
    const alongMax = Math.max(move.from[alongAxis], move.to[alongAxis]) + toolRadius
    const minX = acrossIsX ? acrossMin : alongMin
    const maxX = acrossIsX ? acrossMax : alongMax
    const minY = acrossIsX ? alongMin : acrossMin
    const maxY = acrossIsX ? alongMax : acrossMax
    if (maxX < originX || minX > gridMaxX || maxY < originY || minY > gridMaxY) continue

    const [moveColStart, moveColEnd] = pointToCellRange(minX, maxX, originX, cellSize, grid.cols)
    const [moveRowStart, moveRowEnd] = pointToCellRange(minY, maxY, originY, cellSize, grid.rows)
    const colStart = Math.max(moveColStart, winColStart)
    const colEnd = Math.min(moveColEnd, winColEnd)
    const rowStart = Math.max(moveRowStart, winRowStart)
    const rowEnd = Math.min(moveRowEnd, winRowEnd)
    if (colStart > colEnd || rowStart > rowEnd) continue

    for (let row = rowStart; row <= rowEnd; row += 1) {
      const y = originY + (row + 0.5) * cellSize
      const rowBase = (row - winRowStart) * winStride - winColStart
      for (let col = colStart; col <= colEnd; col += 1) {
        const idx = rowBase + col
        const top = topZ[idx]
        // Nothing at or below the deepest tip can be lowered by this move.
        if (top <= tipFloor) continue

        const x = originX + (col + 0.5) * cellSize
        const alongCell = acrossIsX ? y : x
        const acrossCell = acrossIsX ? x : y
        let nextTop = top

        let tBase = 0
        if (!sweepStationary) {
          tBase = ((x - sweepX) * sweepDx + (y - sweepY) * sweepDy) * invSweepLengthSq
        }

        if (ramp) {
          // The source move's fixed pose set, resolved against this cell. The
          // sweep samples carry the Z variation; each image's closest approach
          // covers the along/across geometry between samples. Both are absolute
          // poses of the source move, so a truncated replay and every piece here
          // evaluate sub-sets of the one batch set.
          let poseCount = 0
          cellSerial += 1
          const serial = cellSerial

          // Each image's closest approach is a pose of the source move. It is
          // part of this piece only once the piece has reached it; a future pose
          // belongs to the piece that reaches it.
          for (let image = 0; image < imageCount; image += 1) {
            let t = 0
            if (!sweepStationary) {
              t = tBase - shifts[image] * acrossDelta * invSweepLengthSq
              if (t < 0) t = 0
              else if (t > 1) t = 1
            }
            if (t > reached + 1e-12) continue
            if (wrappedRayInterval(
              isBall, toolType, toolRadius, vBitAngle,
              top, alongCell, acrossCell,
              alongFrom, alongDelta, acrossFrom, acrossDelta, shifts[image],
              t, sweepStationary, stationaryZ, sweepZ0, sweepDz, invFrameRadius,
            )) {
              poseLo[poseCount] = wrappedRayScratch.lo
              poseHi[poseCount] = wrappedRayScratch.hi
              poseCount += 1
            }
          }

          // Every cutter solid lies inside the cylinder of radius `toolRadius`
          // about its axis, so a pose can only reach this cell's *current* top
          // `h` when its along offset is within `toolRadius` and, across the
          // unrolled sheet, `|h·sin(angle)| <= sqrt(toolRadius² - along²)`.
          // `alongMin` is the smallest along offset the source move can bring
          // the cutter to for this cell, so the bound below is the widest across
          // reach any pose can have here. That gives the index range of `t`
          // worth evaluating — for axial and circumferential motion alike. The
          // range widens as the fixed point lowers the cell, so passes repeat
          // until the top stops moving; each sample is still evaluated at most
          // once per cell.
          let alongMin: number
          if (alongDelta !== 0) {
            let tAlong = (alongCell - alongFrom) / alongDelta
            if (tAlong < 0) tAlong = 0
            else if (tAlong > 1) tAlong = 1
            alongMin = Math.abs(alongCell - (alongFrom + alongDelta * tAlong))
          } else {
            alongMin = Math.abs(alongCell - alongFrom)
          }
          const acrossSideSq = toolRadius * toolRadius - alongMin * alongMin
          const acrossSideMax = acrossSideSq > 0 ? Math.sqrt(acrossSideSq) : 0
          for (let pass = 0; pass <= rampPrefixLength + 1; pass += 1) {
            const reachAngle = nextTop > acrossSideMax ? Math.asin(acrossSideMax / nextTop) : Math.PI / 2
            const acrossReachForCell = reachAngle * frameRadius
            let alongReachable = true
            let alongFirst = 0
            let alongLast = rampPrefixLength - 1
            if (alongDelta !== 0) {
              const tA = (alongCell - toolRadius - alongFrom) / alongDelta
              const tB = (alongCell + toolRadius - alongFrom) / alongDelta
              alongFirst = sampleLowerBound(fractions, Math.min(tA, tB), rampPrefixLength)
              alongLast = sampleUpperBound(fractions, Math.max(tA, tB), rampPrefixLength) - 1
            } else if (Math.abs(alongCell - alongFrom) > toolRadius) {
              alongReachable = false
            }
            let rangeFirst = rampPrefixLength
            let rangeLast = -1
            if (alongReachable) {
              for (let image = 0; image < imageCount; image += 1) {
                let first = alongFirst
                let last = alongLast
                if (acrossDelta !== 0) {
                  const tA = (acrossCell - acrossReachForCell - acrossFrom - shifts[image]) / acrossDelta
                  const tB = (acrossCell + acrossReachForCell - acrossFrom - shifts[image]) / acrossDelta
                  first = Math.max(first, sampleLowerBound(fractions, Math.min(tA, tB), rampPrefixLength))
                  last = Math.min(last, sampleUpperBound(fractions, Math.max(tA, tB), rampPrefixLength) - 1)
                } else if (Math.abs(acrossCell - acrossFrom - shifts[image]) > acrossReachForCell) {
                  continue
                }
                if (first > last) continue
                if (first < rangeFirst) rangeFirst = first
                if (last > rangeLast) rangeLast = last
              }
            }
            if (rangeLast < rangeFirst) {
              // The nearest pose may already have lowered the cell below the
              // reach this pass was computed at. Do not give up: the next pass
              // recomputes the range at the lowered top and may include poses
              // this one did not.
              const candidate = poseCount > 0
                ? fixedPointTop(poseLo, poseHi, poseCount, top, stockBottomZ)
                : nextTop
              if (candidate >= nextTop - 1e-9) break
              nextTop = candidate
              continue
            }

            // Walk the range from the deepest tip towards the shallow end: a
            // sample at or above the cell's current best top cannot lower it
            // (every profile's interval starts at or above its own tip), and
            // every later sample in this order is at least as high, so the walk
            // stops there. The best top is updated as intervals come in, so the
            // first active sample ends the pass; the fixed point after the walk
            // still re-applies the intervals already collected, which is what
            // lets a previously inert sample become active when the cell drops.
            let scanTop = nextTop
            const direction = sweepDz >= 0 ? 1 : -1
            const firstSample = direction > 0 ? rangeFirst : rangeLast
            const lastSample = direction > 0 ? rangeLast : rangeFirst
            for (let sample = firstSample; direction > 0 ? sample <= lastSample : sample >= lastSample; sample += direction) {
              const t = fractions[sample]
              if (sweepZ0 + sweepDz * t >= scanTop) break
              if (seenSample[sample] === serial) continue
              seenSample[sample] = serial
              for (let image = 0; image < imageCount; image += 1) {
                if (wrappedRayInterval(
                  isBall, toolType, toolRadius, vBitAngle,
                  top, alongCell, acrossCell,
                  alongFrom, alongDelta, acrossFrom, acrossDelta, shifts[image],
                  t, sweepStationary, stationaryZ, sweepZ0, sweepDz, invFrameRadius,
                )) {
                  const intervalLo = wrappedRayScratch.lo
                  const intervalHi = wrappedRayScratch.hi
                  poseLo[poseCount] = intervalLo
                  poseHi[poseCount] = intervalHi
                  poseCount += 1
                  if (scanTop <= intervalHi && intervalLo < scanTop - 1e-9) {
                    scanTop = intervalLo > stockBottomZ ? intervalLo : stockBottomZ
                  }
                }
              }
            }

            const candidate = poseCount > 0
              ? fixedPointTop(poseLo, poseHi, poseCount, top, stockBottomZ)
              : nextTop
            if (candidate >= nextTop - 1e-9) break
            nextTop = candidate
          }

          if (poseCount > 0) {
            nextTop = fixedPointTop(poseLo, poseHi, poseCount, top, stockBottomZ)
          }
        } else {
          // The nearest pose is the deepest one for a horizontal move. It is
          // clamped to the elapsed end so a future turn or seam image cannot cut
          // a slot the cutter has not reached (issue #1048). A horizontal move
          // keeps the batch as its ceiling: the projection is the deepest pose,
          // and the ceiling only absorbs its sub-cell rounding, never a swept
          // cut (the ramp path above has no ceiling).
          let reachedCount = 0
          let anyFuture = false
          for (let image = 0; image < imageCount; image += 1) {
            const imageShift = shifts[image]
            // Translating the sweep across the sheet shifts the cell's projected
            // parameter by exactly `shift · (across direction) / |sweep|²`.
            let t = 0
            if (!sweepStationary) {
              t = tBase - imageShift * acrossDelta * invSweepLengthSq
              if (t < 0) t = 0
              else if (t > 1) t = 1
            }
            const future = partial && t > reached
            if (future) anyFuture = true
            // The interval test is inlined here, not routed through
            // `wrappedRayInterval`: this is the per-cell hot path for every
            // horizontal move, i.e. almost all playback of an ordinary job
            // (correction 3). The helper's argument marshalling measured a
            // large share of this job's frame cost when every cell paid it.
            const poseT = future ? reached : t
            const toolCenterZ = sweepStationary ? stationaryZ : sweepZ0 + sweepDz * poseT
            let intervalLo = 0
            let intervalHi = 0
            if (top > toolCenterZ) {
              const alongOffset = alongCell - (alongFrom + alongDelta * poseT)
              if (alongOffset <= toolRadius && alongOffset >= -toolRadius) {
                const angle = (acrossCell - (acrossFrom + imageShift + acrossDelta * poseT)) * invFrameRadius
                const absAngle = angle < 0 ? -angle : angle
                if (absAngle < Math.PI / 2) {
                  let hit = true
                  if (isBall && toolCenterZ > 0) {
                    const c = toolCenterZ + toolRadius
                    const absAngleSq = absAngle * absAngle
                    const sinLower = absAngle - (absAngleSq * absAngle) / 6
                    let loLower: number
                    if (c * sinLower > toolRadius) {
                      loLower = c
                    } else {
                      const k = (c * c) / (2 * toolRadius) - c / 2 - (c * c * absAngleSq) / (6 * toolRadius)
                      loLower = toolCenterZ + (k > 0 ? absAngleSq * k : 0)
                    }
                    hit = top > loLower
                  }
                  if (hit) {
                    const interval = cutterRayIntervalInPlace(
                      toolType, toolRadius, toolCenterZ, vBitAngle, alongOffset, angle,
                    )
                    if (interval !== null) {
                      intervalLo = interval.lo
                      intervalHi = interval.hi
                      reachedLo[reachedCount] = intervalLo
                      reachedHi[reachedCount] = intervalHi
                      reachedCount += 1
                    }
                  }
                }
              }
            }
          }
          if (reachedCount === 0) continue
          // The overwhelmingly common cell has one event; folding it here keeps
          // the per-cell cost at the inline kernel's (correction 3).
          if (reachedCount === 1) {
            if (top <= reachedHi[0]) {
              const candidate = reachedLo[0] > stockBottomZ ? reachedLo[0] : stockBottomZ
              if (candidate < top - 1e-9) nextTop = candidate
            }
          } else {
            nextTop = fixedPointTop(reachedLo, reachedHi, reachedCount, top, stockBottomZ)
          }
          if (!capRedundant && anyFuture && nextTop < top - 1e-9) {
            // The ceiling is only needed for a partial move whose projection
            // lies ahead of the reached pose. Re-derive each image's pose here
            // instead of storing five per-image arrays for every cell on the
            // chance that one cell needs them (correction 3).
            let capCount = 0
            for (let image = 0; image < imageCount; image += 1) {
              const imageShift = shifts[image]
              let t = 0
              if (!sweepStationary) {
                t = tBase - imageShift * acrossDelta * invSweepLengthSq
                if (t < 0) t = 0
                else if (t > 1) t = 1
              }
              // The ceiling is the source move's own closest pose for this
              // image, whatever the piece has reached: it is the batch value
              // the piece may never exceed.
              if (wrappedRayInterval(
                isBall, toolType, toolRadius, vBitAngle,
                top, alongCell, acrossCell,
                alongFrom, alongDelta, acrossFrom, acrossDelta, imageShift,
                t, sweepStationary, stationaryZ, sweepZ0, sweepDz, invFrameRadius,
              )) {
                capLo[capCount] = wrappedRayScratch.lo
                capHi[capCount] = wrappedRayScratch.hi
                capCount += 1
              }
            }
            const capTop = fixedPointTop(capLo, capHi, capCount, top, stockBottomZ)
            if (capTop > nextTop) nextTop = capTop
          }
        }

        if (nextTop < top - 1e-9) {
          topZ[idx] = nextTop
          if (attrLastItem !== undefined && topZ[idx] < top) attrLastItem[idx] = attrItemIndex
          changed += 1
          if (col < dirtyColMin) dirtyColMin = col
          if (col > dirtyColMax) dirtyColMax = col
          if (row < dirtyRowMin) dirtyRowMin = row
          if (row > dirtyRowMax) dirtyRowMax = row
        }
      }
    }
  }

  return {
    changedCount: changed,
    dirtyRegion: changed > 0 ? { colMin: dirtyColMin, colMax: dirtyColMax, rowMin: dirtyRowMin, rowMax: dirtyRowMax } : null,
  }
}

/**
 * The one cutting path, for every blank shape: a square grid is a radial
 * heightfield whose cells simply start at their true cross-section heights, so
 * it goes through this kernel and the periodic seam copies with no branch
 * (issue #1016 C2). Flat grids and the plasma torch keep the original flat
 * kernel byte-for-byte; only a wrapped milled grid resolves the cutter's true
 * solid (F8).
 *
 * `sweep` is the source move a playback piece was cut from; it defaults to
 * `move`, and replay/static callers never pass it. `elapsed` is the fraction of
 * `sweep` a playback piece has reached (1 for a batch replay); a partial
 * application resolves the cutter at the reached pose and uses the full move
 * only as the depth it may not pass (issue #1048). The wrapped kernel folds the
 * `winnerIndex` names `move`'s entry in the grid's move table (issue #1209);
 * without one, a flat block grid marks the cells it lowers as unknown.
 * The wrapped kernel folds the
 * periodic copies into one cell pass and reaches the order-independent fixed
 * point over all the source move's images (F8b), so a subdivided, partial or
 * re-applied playback finishes exactly equal to the batch replay of the same
 * path. Flat and plasma grids keep the old separate seam-copy dispatch, which
 * is byte-identical for flat stock.
 */
function applyMoveWithWindow(
  grid: SimulationGrid,
  move: ToolpathMove,
  toolRadius: number,
  toolType: SimulationReplayItem['toolType'],
  vBitAngle: number | null,
  sweep: ToolpathMove = move,
  elapsed: number = 1,
  winnerIndex?: number,
  bowlTray?: BowlTrayGeometry,
  taperedBall?: TaperedBallProfile,
  stripWin?: ReplayWindowBounds,
): ApplyMoveResult {
  if (toolType === 'bowl_tray') {
    if (!bowlTray || grid.wrap) return { changedCount: 0, dirtyRegion: null }
    grid.profiledCutterReplay = true
  } else if (toolType === 'point_roundover') {
    if (grid.wrap) return { changedCount: 0, dirtyRegion: null }
    grid.profiledCutterReplay = true
  } else if (toolType === 'tapered_ball_endmill') {
    if (!taperedBall || grid.wrap) return { changedCount: 0, dirtyRegion: null }
  }
  // A torch is a one-kerf flat through-cut with no rotary solid to resolve, and
  // a flat grid is already exact: both keep the original kernel.
  if (grid.wrap && toolType !== 'plasma') {
    return applyWrappedMoveKernel(grid, move, toolRadius, toolType, vBitAngle, sweep, elapsed, stripWin)
  }

  const result = applyMoveKernel(grid, move, toolRadius, toolType, vBitAngle, winnerIndex, bowlTray, taperedBall, stripWin)
  if (!grid.wrap) return result
  // Periodic cutter overlap is dispatched outside the unchanged cell kernel.
  const { axis, period } = grid.wrap
  const low = axis === 'x' ? grid.originX : grid.originY
  const min = Math.min(move.from[axis], move.to[axis]) - toolRadius
  const max = Math.max(move.from[axis], move.to[axis]) + toolRadius
  const shifts: number[] = []
  if (min < low) shifts.push(period)
  if (max > low + period) shifts.push(-period)
  for (const shift of shifts) {
    const shifted = {
      ...move,
      from: { ...move.from, [axis]: move.from[axis] + shift },
      to: { ...move.to, [axis]: move.to[axis] + shift },
    }
    const copy = applyMoveKernel(grid, shifted, toolRadius, toolType, vBitAngle, undefined, undefined, undefined, stripWin)
    result.changedCount += copy.changedCount
    if (copy.dirtyRegion) {
      const region = result.dirtyRegion
      result.dirtyRegion = region ? {
        colMin: Math.min(region.colMin, copy.dirtyRegion.colMin),
        colMax: Math.max(region.colMax, copy.dirtyRegion.colMax),
        rowMin: Math.min(region.rowMin, copy.dirtyRegion.rowMin),
        rowMax: Math.max(region.rowMax, copy.dirtyRegion.rowMax),
      } : copy.dirtyRegion
    }
  }
  return result
}

export function applyMoveToGrid(
  grid: SimulationGrid,
  move: ToolpathMove,
  toolRadius: number,
  toolType: SimulationReplayItem['toolType'],
  vBitAngle: number | null,
  sweep: ToolpathMove = move,
  elapsed: number = 1,
  winnerIndex?: number,
  bowlTray?: BowlTrayGeometry,
  taperedBall?: TaperedBallProfile,
): ApplyMoveResult {
  return applyMoveWithWindow(grid, move, toolRadius, toolType, vBitAngle, sweep, elapsed, winnerIndex, bowlTray, taperedBall)
}

export function computeSimulationStats(grid: SimulationGrid, processedMoveCount: number): SimulationStats {
  return computeStats(grid, processedMoveCount)
}

function computeStats(grid: SimulationGrid, processedMoveCount: number): SimulationStats {
  // A grid that does not start uniformly (a square blank's true cross section)
  // carries an immutable per-cell baseline, so removal is measured against each
  // cell's own start (issue #1016 C2). `minTopZ` is the lowest current height,
  // and the depth is the deepest drop from a cell's baseline — never
  // `stockTopZ - minTopZ`, which would invent removal on virgin stock.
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
    if (z < grid.stockTopZ - 1e-9) {
      removedCellCount += 1
    }
  }

  return {
    removedCellCount,
    minTopZ,
    maxRemovedDepth: Math.max(0, grid.stockTopZ - minTopZ),
    processedMoveCount,
  }
}

/** Outline cells are listed per square tile of this many cells. */
const OUTLINE_TILE_CELLS = 16

/**
 * The edge crossings of a finished static replay (issue #973), worked out once
 * the heights are final instead of move by move. Recording them while cutting
 * spends most of its searches at each move's leading edge, against a neighbour
 * the next move cuts anyway; that doubled the replay. Here only cells that end
 * on an outline are searched, and a move only visits the outline cells inside
 * its own reach, found through a coarse tile index.
 *
 * Playback keeps recording while it cuts (`stampEdgeCrossings`): it applies a
 * handful of moves a frame and must show each one at once.
 */
export class CrossingFinalizer {
  private readonly masks: Uint8Array
  private readonly tileCols: number
  private readonly tileRows: number
  private readonly tileStart: Int32Array
  private readonly tileCells: Int32Array
  /** The highest final height of any outline cell in each tile. */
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
  move(move: ToolpathMove, toolRadius: number, toolType: SimulationReplayItem['toolType'], vBitAngle: number | null,
    bowlTray?: BowlTrayGeometry,
    taperedBall?: TaperedBallProfile,
  ): void {
    if (toolType === 'bowl_tray' && !bowlTray) return
    if (toolType === 'tapered_ball_endmill' && !taperedBall) return
    const grid = this.grid
    // The deepest this move cuts anywhere: no outline cell in a tile that is
    // all higher than every cell the move reaches can have it as its bound.
    // Heights are float32: compare against the move's depths rounded the same
    // way, or a level whose float32 rounds down never matches the move that
    // cut it (a third of a rough's terrace walls lost their crossings).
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
          // Only a move that cut this cell to its final height bounds it.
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

function vBitInverseSlope(vBitAngle: number | null): number {
  const includedAngle = Math.max(1, Math.min(179, vBitAngle ?? 60))
  const slope = Math.tan((includedAngle * Math.PI) / 360)
  return slope > 1e-9 ? 1 / slope : 0
}

/** Point `cutter` at one move, with the same profile math as `applyMoveKernel`. */
function configureCutter(
  cutter: SweptCutter, move: ToolpathMove, toolRadius: number,
  toolType: SimulationReplayItem['toolType'], vBitAngle: number | null, stockBottomZ: number,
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

/**
 * Strip-windowed entry point sharing `applyMoveKernel`, `applyWrappedMoveKernel`,
 * and `CrossingFinalizer` without duplicating move-cut math.
 */
export function replayMoveStreamOnWindow(
  grid: SimulationGrid,
  stream: PackedReplayMoveStream,
  moveIndices: Uint32Array,
  stripWin: ReplayWindowBounds,
  crossingWindow?: EdgeCrossingWindow,
): void {
  const coords = stream.coords
  const toolSlots = stream.toolSlots
  const winnerIndices = stream.winnerIndices
  const itemIndices = stream.itemIndices
  const tools = stream.tools
  const isWrapped = Boolean(grid.wrap)
  const scratchMove: ToolpathMove = {
    kind: 'cut',
    from: { x: 0, y: 0, z: 0 },
    to: { x: 0, y: 0, z: 0 },
  }

  DEFERRING_CROSSINGS.add(grid)
  try {
    for (let i = 0; i < moveIndices.length; i += 1) {
      const m = moveIndices[i]
      const co = m * 6
      const tool = tools[toolSlots[m]]
      const winnerIdx = winnerIndices[m]
      const winnerIndex = winnerIdx >= 0 ? winnerIdx : undefined
      if (itemIndices !== undefined) {
        stripWin.itemIndex = itemIndices[m]
      }
      if (isWrapped && tool.toolType !== 'plasma') {
        const moveObj: ToolpathMove = {
          kind: 'cut',
          from: { x: coords[co], y: coords[co + 1], z: coords[co + 2] },
          to: { x: coords[co + 3], y: coords[co + 4], z: coords[co + 5] },
        }
        applyMoveWithWindow(
          grid, moveObj, tool.toolRadius, tool.toolType, tool.vBitAngle,
          moveObj, 1, winnerIndex, tool.bowlTray, tool.taperedBall, stripWin,
        )
      } else {
        scratchMove.from.x = coords[co]
        scratchMove.from.y = coords[co + 1]
        scratchMove.from.z = coords[co + 2]
        scratchMove.to.x = coords[co + 3]
        scratchMove.to.y = coords[co + 4]
        scratchMove.to.z = coords[co + 5]
        applyMoveWithWindow(
          grid, scratchMove, tool.toolRadius, tool.toolType, tool.vBitAngle,
          scratchMove, 1, winnerIndex, tool.bowlTray, tool.taperedBall, stripWin,
        )
      }
    }
  } finally {
    DEFERRING_CROSSINGS.delete(grid)
  }

  if (grid.edgeCrossings && crossingWindow) {
    const finalizer = new CrossingFinalizer(grid, grid.edgeCrossings, crossingWindow)
    for (let i = 0; i < moveIndices.length; i += 1) {
      const m = moveIndices[i]
      const co = m * 6
      const tool = tools[toolSlots[m]]
      scratchMove.from.x = coords[co]
      scratchMove.from.y = coords[co + 1]
      scratchMove.from.z = coords[co + 2]
      scratchMove.to.x = coords[co + 3]
      scratchMove.to.y = coords[co + 4]
      scratchMove.to.z = coords[co + 5]
      finalizer.move(scratchMove, tool.toolRadius, tool.toolType, tool.vBitAngle, tool.bowlTray, tool.taperedBall)
    }
  }
}

export const DEFAULT_REPLAY_HALO_CELLS = 1

export const TILED_REPLAY_KERNEL_ID = 'simulation:replayStrip'
export const MODEL_TARGET_STRIP_KERNEL_ID = 'simulation:modelTargetStrip'
export const MODEL_DEVIATION_CLASSIFY_KERNEL_ID = 'simulation:modelDeviationClassify'
export const MODEL_DEVIATION_REGIONS_KERNEL_ID = 'simulation:modelDeviationRegions'
export const SIMULATION_TILED_KERNEL_ID = 'simulation:tiled'

export type StripSplitAxis = 'rows' | 'cols'

export interface StripPartition {
  readonly stripIndex: number
  readonly axis: StripSplitAxis
  readonly intColStart: number
  readonly intColEnd: number
  readonly intRowStart: number
  readonly intRowEnd: number
  readonly winColStart: number
  readonly winColEnd: number
  readonly winRowStart: number
  readonly winRowEnd: number
}

// ── Default Browser Worker Source & Persistent Pool Registry ────────────────

type GenericComputePool = ComputePool<unknown, unknown, unknown>
type GenericComputeWorkerSource = ComputeWorkerSource<unknown, unknown, unknown>

let defaultSimulationWorkerSource: GenericComputeWorkerSource | null = null

const simulationPoolCache = new WeakMap<GenericComputeWorkerSource, Map<string, GenericComputePool>>()
const activeSimulationPools = new Set<GenericComputePool>()
const poolToSource = new WeakMap<GenericComputePool, { readonly source: GenericComputeWorkerSource; readonly key: string }>()
const poolInFlightBatches = new WeakMap<GenericComputePool, number>()
let totalInFlightBatches = 0

const fnKeyIds = new WeakMap<(...args: never[]) => unknown, number>()
let nextFnKeyId = 1

function getFunctionKeyId(fn: ((...args: never[]) => unknown) | undefined): string {
  if (fn === undefined) return ''
  let id = fnKeyIds.get(fn)
  if (id === undefined) {
    id = nextFnKeyId
    nextFnKeyId += 1
    fnKeyIds.set(fn, id)
  }
  return String(id)
}

function poolOptionsCacheKey(options?: ComputePoolOptions): string {
  if (!options) return 'default'
  const mw = options.maxWorkers !== undefined ? String(options.maxWorkers) : ''
  const mb = options.maxBufferBytes !== undefined ? String(options.maxBufferBytes) : ''
  const pw = options.perWorkerBytes !== undefined ? String(options.perWorkerBytes) : ''
  const es = getFunctionKeyId(options.estimateSetupBytes as ((...args: never[]) => unknown) | undefined)
  if (mw === '' && mb === '' && pw === '' && es === '') return 'default'
  return `${mw}|${mb}|${pw}|${es}`
}

export interface SimulationLockManager {
  request(name: string, callback: () => void | Promise<void>): Promise<void>
}

export interface SimulationWorkerSourceOptions {
  readonly locks?: SimulationLockManager | null
  readonly parentLockName?: string
  readonly leasePingIntervalMs?: number
}

const sourceCleanupMap = new WeakMap<GenericComputeWorkerSource, () => void>()
const activeSourceCleanups = new Set<() => void>()

function generateSimulationParentLockName(): string {
  const cryptoObj = typeof crypto !== 'undefined' ? crypto : undefined
  if (cryptoObj && typeof cryptoObj.randomUUID === 'function') {
    return `purecut-sim-parent-${cryptoObj.randomUUID()}`
  }
  return `purecut-sim-parent-${Math.random().toString(36).slice(2)}-${Date.now().toString(36)}`
}

function resolveDefaultSimulationLocks(): SimulationLockManager | null {
  if (typeof navigator === 'undefined') return null
  const locks = (navigator as { locks?: unknown }).locks
  if (locks !== null && typeof locks === 'object' && typeof (locks as SimulationLockManager).request === 'function') {
    return locks as SimulationLockManager
  }
  return null
}

export interface SimulationWorkerLike {
  postMessage(message: unknown, transfer?: Transferable[]): void
  onmessage: ((event: { data: unknown }) => void) | null
  onmessageerror?: ((event: unknown) => void) | null
  onerror?: ((event: unknown) => void) | null
  terminate(): void
}

/**
 * Wrap a browser `Worker` factory in a `ComputeWorkerSource` without referencing
 * global `Worker` directly inside `tiledReplay.ts` (so worker graphs stay clean).
 * Holds an exclusive Web Lock (`parentLockName`) while workers are live so
 * `simulationSub.worker.ts` stays alive across idle gaps and closes immediately
 * on parent death, falling back to a periodic `ping` when Web Locks are absent.
 */
export function createSimulationWorkerSource(
  workerFactory: () => SimulationWorkerLike,
  availableParallelism?: number,
  options: SimulationWorkerSourceOptions = {},
): ComputeWorkerSource<unknown, unknown, unknown> {
  const locks = options.locks !== undefined ? options.locks : resolveDefaultSimulationLocks()
  const parentLockName = options.parentLockName ?? generateSimulationParentLockName()
  const leasePingIntervalMs = options.leasePingIntervalMs ?? COMPUTE_LEASE_PING_INTERVAL_MS

  let releaseParentLock: (() => void) | null = null
  let parentLockActive = false
  let lockGen = 0
  let pingTimer: ReturnType<typeof setInterval> | null = null
  const livePorts = new Set<{ sendPing(): void; terminate(): void }>()

  const stopPingLoop = (): void => {
    if (pingTimer !== null) {
      clearInterval(pingTimer)
      pingTimer = null
    }
  }

  const startPingLoop = (): void => {
    if (pingTimer !== null || livePorts.size === 0) return
    pingTimer = setInterval(() => {
      for (const port of livePorts) {
        port.sendPing()
      }
    }, leasePingIntervalMs)
    ;(pingTimer as unknown as { unref?: () => void }).unref?.()
  }

  const releaseLockAndStopPings = (): void => {
    lockGen += 1
    stopPingLoop()
    if (releaseParentLock !== null) {
      const release = releaseParentLock
      releaseParentLock = null
      release()
    }
    parentLockActive = false
  }

  const cleanup = (): void => {
    releaseLockAndStopPings()
    for (const port of [...livePorts]) {
      port.terminate()
    }
    livePorts.clear()
    activeSourceCleanups.delete(cleanup)
  }

  const ensureParentLock = (): void => {
    if (parentLockActive) return
    if (locks === null) {
      startPingLoop()
      return
    }
    const myGen = lockGen
    parentLockActive = true
    try {
      void Promise.resolve(locks.request(parentLockName, () => new Promise<void>((resolve) => {
        if (myGen !== lockGen) {
          resolve()
          return
        }
        releaseParentLock = resolve
      }))).catch(() => {
        if (myGen === lockGen) {
          parentLockActive = false
          releaseParentLock = null
          startPingLoop()
        }
      })
    } catch {
      if (myGen === lockGen) {
        parentLockActive = false
        releaseParentLock = null
        startPingLoop()
      }
    }
  }

  const source: ComputeWorkerSource<unknown, unknown, unknown> = {
    availableParallelism,
    create: <TSetup, TJob, TResult>(): ComputeWorkerPort<TSetup, TJob, TResult> => {
      ensureParentLock()
      activeSourceCleanups.add(cleanup)
      const worker = workerFactory()
      let replyHandler: ((reply: ComputeWorkerReply<TResult>) => void) | null = null
      let failureHandler: ((error: Error) => void) | null = null
      const bufferedReplies: ComputeWorkerReply<TResult>[] = []
      let bufferedFailure: Error | null = null
      let terminated = false

      const managed = {
        sendPing(): void {
          if (terminated) return
          try {
            worker.postMessage({ kind: 'ping', epoch: 0 })
          } catch {
            // Best-effort lease heartbeat.
          }
        },
        terminate(): void {
          if (terminated) return
          terminated = true
          livePorts.delete(managed)
          if (livePorts.size === 0) {
            releaseLockAndStopPings()
            activeSourceCleanups.delete(cleanup)
          }
          try {
            worker.terminate()
          } catch {
            // Best-effort worker termination.
          }
        },
      }

      const shutdown = (error: Error): void => {
        if (terminated) return
        managed.terminate()
        if (failureHandler !== null) failureHandler(error)
        else bufferedFailure = error
      }

      livePorts.add(managed)
      if (!parentLockActive) {
        startPingLoop()
      }

      worker.onmessage = (event: { data: unknown }) => {
        if (terminated) return
        if (!isComputeWorkerReply(event.data)) {
          shutdown(new Error('simulation sub-worker sent malformed reply'))
          return
        }
        const reply = event.data as ComputeWorkerReply<TResult>
        if (replyHandler !== null) replyHandler(reply)
        else bufferedReplies.push(reply)
      }
      worker.onerror = (event) => {
        const msg = event && typeof event === 'object' && 'message' in event
          ? String((event as { message?: unknown }).message)
          : 'simulation sub-worker error'
        shutdown(new Error(msg))
      }
      worker.onmessageerror = () => {
        shutdown(new Error('simulation sub-worker message deserialisation failed'))
      }

      return {
        post(message: ComputeWorkerRequest<TSetup, TJob>, transfer: readonly ArrayBuffer[]): void {
          if (terminated) throw new Error('simulation sub-worker is terminated')
          const outbound = message.kind === 'install' && parentLockActive
            ? { ...message, parentLockName }
            : message
          worker.postMessage(outbound, transfer as Transferable[])
        },
        onReply(handler) {
          replyHandler = handler
          while (bufferedReplies.length > 0) handler(bufferedReplies.shift()!)
        },
        onFailure(handler) {
          failureHandler = handler
          if (bufferedFailure !== null) {
            const err = bufferedFailure
            bufferedFailure = null
            handler(err)
          }
        },
        terminate() {
          managed.terminate()
        },
      }
    },
  }

  sourceCleanupMap.set(source, cleanup)
  return source
}

export function hasInFlightSimulationPoolBatch(): boolean {
  return totalInFlightBatches > 0
}

export function releaseSimulationPoolContexts(
  source?: ComputeWorkerSource<unknown, unknown, unknown> | null,
): void {
  if (source === null) return
  if (source !== undefined) {
    const byOptions = simulationPoolCache.get(source)
    if (!byOptions) return
    for (const pool of byOptions.values()) {
      if ((poolInFlightBatches.get(pool) ?? 0) > 0) continue
      pool.releaseContext()
    }
    return
  }
  for (const pool of activeSimulationPools) {
    if ((poolInFlightBatches.get(pool) ?? 0) > 0) continue
    pool.releaseContext()
  }
}

export async function disposeSimulationPools(
  source?: ComputeWorkerSource<unknown, unknown, unknown> | null,
): Promise<void> {
  if (source === null) return
  if (source !== undefined) {
    const byOptions = simulationPoolCache.get(source)
    simulationPoolCache.delete(source)
    const pools = byOptions ? [...byOptions.values()] : []
    byOptions?.clear()
    for (const pool of pools) {
      activeSimulationPools.delete(pool)
      try {
        await pool.dispose()
      } catch {
        // Best-effort pool disposal.
      }
    }
    sourceCleanupMap.get(source)?.()
    return
  }
  const pools = [...activeSimulationPools]
  activeSimulationPools.clear()
  for (const pool of pools) {
    const entry = poolToSource.get(pool)
    if (entry) {
      simulationPoolCache.get(entry.source)?.delete(entry.key)
    }
    try {
      await pool.dispose()
    } catch {
      // Best-effort pool disposal.
    }
  }
  for (const cleanup of [...activeSourceCleanups]) {
    cleanup()
  }
}

export function setDefaultSimulationWorkerSource(
  source: ComputeWorkerSource<unknown, unknown, unknown> | null,
): void {
  const previous = defaultSimulationWorkerSource
  defaultSimulationWorkerSource = source
  if (previous !== null && previous !== source) {
    void disposeSimulationPools(previous)
  }
}

export function getDefaultSimulationWorkerSource(): ComputeWorkerSource<unknown, unknown, unknown> | null {
  return defaultSimulationWorkerSource
}

// ── Dominant-Axis Partitioning & Halo Wrap Helpers ──────────────────────────

export function chooseStripSplitAxis(items: readonly SimulationReplayItem[]): StripSplitAxis {
  let sumAbsDx = 0
  let sumAbsDy = 0
  for (let i = 0; i < items.length; i += 1) {
    const moves = items[i].toolpath.moves
    for (let j = 0; j < moves.length; j += 1) {
      const move = moves[j]
      if (!moveIsMaterialRemoving(move)) continue
      sumAbsDx += Math.abs(move.to.x - move.from.x)
      sumAbsDy += Math.abs(move.to.y - move.from.y)
    }
  }
  return sumAbsDx >= sumAbsDy ? 'rows' : 'cols'
}

/**
 * Map a cell index onto `[0, count - 1]`. Wrapped rotary axes wrap modulo
 * `count` across the A0/A360 seam rather than clamping at `0`/`count - 1`.
 */
export function wrapGridIndex(index: number, count: number, periodic: boolean): number {
  if (count <= 0) return 0
  if (periodic) {
    const mod = index % count
    return mod < 0 ? mod + count : mod
  }
  return index < 0 ? 0 : index >= count ? count - 1 : index
}

/**
 * Read a cell height from a full grid using periodic wrap along `grid.wrap?.axis`
 * and clamping along non-wrapped axes.
 */
export function readHaloCellHeight(
  topZ: Float32Array,
  cols: number,
  rows: number,
  col: number,
  row: number,
  wrap?: SimulationGrid['wrap'],
): number {
  const c = wrapGridIndex(col, cols, wrap?.axis === 'x')
  const r = wrapGridIndex(row, rows, wrap?.axis === 'y')
  return topZ[r * cols + c]
}

export function planStripPartitions(
  cols: number,
  rows: number,
  axis: StripSplitAxis,
  requestedStrips: number,
  haloCells: number = DEFAULT_REPLAY_HALO_CELLS,
): readonly StripPartition[] {
  const axisLen = axis === 'rows' ? rows : cols
  const stripCount = Math.max(1, Math.min(axisLen, Math.floor(requestedStrips)))
  const halo = Math.max(0, Math.floor(haloCells))
  const baseSize = Math.floor(axisLen / stripCount)
  const remainder = axisLen % stripCount
  const partitions: StripPartition[] = []
  let cursor = 0

  for (let stripIndex = 0; stripIndex < stripCount; stripIndex += 1) {
    const span = baseSize + (stripIndex < remainder ? 1 : 0)
    const intStart = cursor
    const intEnd = cursor + span - 1
    cursor += span

    if (axis === 'rows') {
      partitions.push({
        stripIndex,
        axis,
        intColStart: 0,
        intColEnd: cols - 1,
        intRowStart: intStart,
        intRowEnd: intEnd,
        winColStart: 0,
        winColEnd: cols - 1,
        winRowStart: Math.max(0, intStart - halo),
        winRowEnd: Math.min(rows - 1, intEnd + halo),
      })
    } else {
      partitions.push({
        stripIndex,
        axis,
        intColStart: intStart,
        intColEnd: intEnd,
        intRowStart: 0,
        intRowEnd: rows - 1,
        winColStart: Math.max(0, intStart - halo),
        winColEnd: Math.min(cols - 1, intEnd + halo),
        winRowStart: 0,
        winRowEnd: rows - 1,
      })
    }
  }
  return partitions
}

// ── Move-Stream Packing & Strip Bbox Binning ────────────────────────────────

function sameTaperedBall(a?: TaperedBallProfile, b?: TaperedBallProfile): boolean {
  if (a === b) return true
  if (!a || !b) return false
  return a.outerRadius === b.outerRadius
    && a.tipRadius === b.tipRadius
    && a.taperAngle === b.taperAngle
    && a.cuttingLength === b.cuttingLength
}

function sameBowlTray(a?: BowlTrayGeometry, b?: BowlTrayGeometry): boolean {
  if (a === b) return true
  if (!a || !b) return false
  return a.radius === b.radius
    && a.cornerRadius === b.cornerRadius
    && a.flatRadius === b.flatRadius
    && a.cuttingLength === b.cuttingLength
}

interface PackedItemsResult {
  readonly stream: PackedReplayMoveStream
  readonly moveCount: number
  readonly sumAbsDx: number
  readonly sumAbsDy: number
}

function packReplayItems(
  grid: SimulationGrid,
  items: readonly SimulationReplayItem[],
  trackAttribution: boolean,
): PackedItemsResult {
  let moveCount = 0
  let sumAbsDx = 0
  let sumAbsDy = 0
  for (let i = 0; i < items.length; i += 1) {
    const moves = items[i].toolpath.moves
    for (let j = 0; j < moves.length; j += 1) {
      const move = moves[j]
      if (!moveIsMaterialRemoving(move)) continue
      moveCount += 1
      sumAbsDx += Math.abs(move.to.x - move.from.x)
      sumAbsDy += Math.abs(move.to.y - move.from.y)
    }
  }

  if (grid.moveTable) {
    reserveMoveTable(grid.moveTable, moveCount)
    if (!grid.tileArena) {
      grid.tileArena = createTileSegmentArena(grid, grid.moveTable)
    }
  }

  const coords = new Float64Array(moveCount * 6)
  const toolSlots = new Uint16Array(moveCount)
  const winnerIndices = new Int32Array(moveCount)
  const itemIndices = trackAttribution ? new Int32Array(moveCount) : undefined
  const tools: PackedReplayTool[] = []

  const resolveToolSlot = (item: SimulationReplayItem): number => {
    for (let idx = 0; idx < tools.length; idx += 1) {
      const existing = tools[idx]
      if (
        existing.toolType === item.toolType
        && existing.toolRadius === item.toolRadius
        && existing.vBitAngle === item.vBitAngle
        && sameBowlTray(existing.bowlTray, item.bowlTray)
        && sameTaperedBall(existing.taperedBall, item.taperedBall)
      ) {
        return idx
      }
    }
    const moveTableSlot = grid.moveTable ? moveTableToolSlot(grid.moveTable, item) : -1
    const packed: PackedReplayTool = {
      toolType: item.toolType,
      toolRadius: item.toolRadius,
      vBitAngle: item.vBitAngle,
      ...(item.bowlTray ? { bowlTray: item.bowlTray } : {}),
      ...(item.taperedBall ? { taperedBall: item.taperedBall } : {}),
      moveTableSlot,
    }
    tools.push(packed)
    return tools.length - 1
  }

  let cursor = 0
  for (let itemIdx = 0; itemIdx < items.length; itemIdx += 1) {
    const item = items[itemIdx]
    const slot = resolveToolSlot(item)
    const tableSlot = tools[slot].moveTableSlot
    const moves = item.toolpath.moves
    for (let j = 0; j < moves.length; j += 1) {
      const move = moves[j]
      if (!moveIsMaterialRemoving(move)) continue

      if (item.toolType === 'bowl_tray') {
        if (item.bowlTray && !grid.wrap) grid.profiledCutterReplay = true
      } else if (item.toolType === 'point_roundover') {
        if (!grid.wrap) grid.profiledCutterReplay = true
      }

      const co = cursor * 6
      coords[co] = move.from.x
      coords[co + 1] = move.from.y
      coords[co + 2] = move.from.z
      coords[co + 3] = move.to.x
      coords[co + 4] = move.to.y
      coords[co + 5] = move.to.z
      toolSlots[cursor] = slot
      if (itemIndices !== undefined) {
        itemIndices[cursor] = itemIdx
      }
      if (tableSlot >= 0 && grid.moveTable) {
        const winnerIndex = appendMoveTableEntry(grid.moveTable, move, tableSlot)
        if (grid.tileArena) {
          grid.tileArena.appendMove(winnerIndex, item.bowlTray, move)
        }
        winnerIndices[cursor] = winnerIndex
      } else {
        winnerIndices[cursor] = -1
      }
      cursor += 1
    }
  }

  return {
    stream: {
      moveCount,
      coords,
      toolSlots,
      winnerIndices,
      ...(itemIndices !== undefined ? { itemIndices } : {}),
      tools,
    },
    moveCount,
    sumAbsDx,
    sumAbsDy,
  }
}

class Uint32GrowableList {
  data: Uint32Array
  length = 0

  constructor(initialCapacity = 64) {
    this.data = new Uint32Array(Math.max(8, initialCapacity))
  }

  push(value: number): void {
    if (this.length >= this.data.length) {
      const next = new Uint32Array(this.data.length * 2)
      next.set(this.data)
      this.data = next
    }
    this.data[this.length] = value
    this.length += 1
  }

  toUint32Array(): Uint32Array {
    return this.data.slice(0, this.length)
  }
}

/**
 * Bin every move in `stream` into the strips whose window (`[winStart..winEnd]`
 * including halo) overlaps the move's XY/radial swept bbox.
 *
 * On wrapped grids, periodic boundaries wrap modulo `cols`/`rows` so seam-crossing
 * moves reach the opposite seam strip rather than clamping.
 */
export function binMovesToStrips(
  grid: Pick<SimulationGrid, 'originX' | 'originY' | 'cellSize' | 'cols' | 'rows' | 'stockBottomZ' | 'wrap'>,
  stream: PackedReplayMoveStream,
  partitions: readonly StripPartition[],
  haloCells: number = DEFAULT_REPLAY_HALO_CELLS,
): Uint32Array[] {
  const K = partitions.length
  if (K <= 1) {
    const all = new Uint32Array(stream.moveCount)
    for (let i = 0; i < stream.moveCount; i += 1) all[i] = i
    return [all]
  }

  const axis = partitions[0].axis
  const axisLen = axis === 'rows' ? grid.rows : grid.cols
  const stripOfCell = new Int32Array(axisLen)
  for (let s = 0; s < K; s += 1) {
    const p = partitions[s]
    const s0 = axis === 'rows' ? p.intRowStart : p.intColStart
    const s1 = axis === 'rows' ? p.intRowEnd : p.intColEnd
    for (let i = s0; i <= s1; i += 1) {
      stripOfCell[i] = s
    }
  }

  const buckets = Array.from({ length: K }, () => new Uint32GrowableList(Math.max(16, Math.ceil(stream.moveCount / K))))
  const seenStamp = new Uint32Array(K)
  const { originX, originY, cellSize, stockBottomZ, wrap } = grid
  const wrapRows = wrap?.axis === 'y'
  const wrapCols = wrap?.axis === 'x'
  const frameRadius = wrap ? wrap.period / (2 * Math.PI) : 0
  const invCellSize = 1 / cellSize
  const coords = stream.coords
  const toolSlots = stream.toolSlots
  const tools = stream.tools
  const halo = Math.max(0, Math.floor(haloCells))

  for (let m = 0; m < stream.moveCount; m += 1) {
    const co = m * 6
    const x0 = coords[co]
    const y0 = coords[co + 1]
    const z0 = coords[co + 2]
    const x1 = coords[co + 3]
    const y1 = coords[co + 4]
    const z1 = coords[co + 5]
    const tool = tools[toolSlots[m]]

    let reachX = tool.toolRadius
    let reachY = tool.toolRadius
    if (wrap && tool.toolType !== 'plasma') {
      const tipMin = z0 < z1 ? z0 : z1
      const tipFloor = stockBottomZ > tipMin ? stockBottomZ : tipMin
      const acrossReach = wrappedAcrossReachAngle(
        tool.toolType,
        tool.toolRadius,
        tipMin,
        tipFloor,
        tool.vBitAngle,
      ) * frameRadius
      if (wrap.axis === 'x') reachX = acrossReach
      else reachY = acrossReach
    }

    const minX = (x0 < x1 ? x0 : x1) - reachX
    const maxX = (x0 > x1 ? x0 : x1) + reachX
    const minY = (y0 < y1 ? y0 : y1) - reachY
    const maxY = (y0 > y1 ? y0 : y1) + reachY

    const rawLo = axis === 'rows'
      ? Math.floor((minY - originY) * invCellSize) - halo
      : Math.floor((minX - originX) * invCellSize) - halo
    const rawHi = axis === 'rows'
      ? Math.floor((maxY - originY) * invCellSize) + halo
      : Math.floor((maxX - originX) * invCellSize) + halo

    const periodic = axis === 'rows' ? wrapRows : wrapCols
    const stamp = m + 1
    if (periodic) {
      const span = rawHi - rawLo + 1
      if (span >= axisLen) {
        for (let s = 0; s < K; s += 1) {
          buckets[s].push(m)
        }
      } else {
        for (let c = rawLo; c <= rawHi; c += 1) {
          const wrappedIdx = wrapGridIndex(c, axisLen, true)
          const s = stripOfCell[wrappedIdx]
          if (seenStamp[s] !== stamp) {
            seenStamp[s] = stamp
            buckets[s].push(m)
          }
        }
      }
    } else {
      const cLo = rawLo < 0 ? 0 : rawLo >= axisLen ? axisLen - 1 : rawLo
      const cHi = rawHi < 0 ? 0 : rawHi >= axisLen ? axisLen - 1 : rawHi
      if (cLo <= cHi) {
        const sLo = stripOfCell[cLo]
        const sHi = stripOfCell[cHi]
        for (let s = sLo; s <= sHi; s += 1) {
          buckets[s].push(m)
        }
      }
    }
  }

  return buckets.map((b) => b.toUint32Array())
}

// ── Replay Strip ComputeKernel (Seam 1) ─────────────────────────────────────

export interface ReplayStripSetup {
  readonly gridSpec: {
    readonly originX: number
    readonly originY: number
    readonly cellSize: number
    readonly cols: number
    readonly rows: number
    readonly stockBottomZ: number
    readonly stockTopZ: number
    readonly wrap?: { readonly axis: 'x' | 'y'; readonly period: number }
  }
  readonly hasEdgeCrossings: boolean
  readonly hasWinners: boolean
  readonly hasAttribution: boolean
  readonly coords: Float64Array
  readonly toolSlots: Uint16Array
  readonly winnerIndices: Int32Array
  readonly itemIndices?: Int32Array
  readonly tools: readonly PackedReplayTool[]
  readonly moveTableData?: Float32Array
  readonly moveTableCount?: number
  readonly moveTableTools?: readonly MoveTableTool[]
}

export interface ReplayStripJob {
  readonly stripIndex: number
  readonly intColStart: number
  readonly intColEnd: number
  readonly intRowStart: number
  readonly intRowEnd: number
  readonly winColStart: number
  readonly winColEnd: number
  readonly winRowStart: number
  readonly winRowEnd: number
  readonly moveIndices: Uint32Array
  readonly initialWindowTopZ?: Float32Array
  readonly initialWindowWinners?: Uint32Array
}

export interface ReplayStripResult {
  readonly stripIndex: number
  readonly intColStart: number
  readonly intColEnd: number
  readonly intRowStart: number
  readonly intRowEnd: number
  readonly interiorTopZ: Float32Array
  readonly interiorWinners?: Uint32Array
  readonly interiorEdgeCrossings?: Uint8Array
  readonly interiorLastItem?: Int32Array
}

function extractWindowSliceFloat32(
  src: Float32Array,
  fullCols: number,
  winColStart: number,
  winColEnd: number,
  winRowStart: number,
  winRowEnd: number,
): Float32Array {
  const winCols = winColEnd - winColStart + 1
  const winRows = winRowEnd - winRowStart + 1
  if (winColStart === 0 && winCols === fullCols) {
    return src.slice(winRowStart * fullCols, (winRowEnd + 1) * fullCols)
  }
  const out = new Float32Array(winCols * winRows)
  for (let r = 0; r < winRows; r += 1) {
    const srcStart = (winRowStart + r) * fullCols + winColStart
    out.set(src.subarray(srcStart, srcStart + winCols), r * winCols)
  }
  return out
}

function extractWindowSliceUint32(
  src: Uint32Array,
  fullCols: number,
  winColStart: number,
  winColEnd: number,
  winRowStart: number,
  winRowEnd: number,
): Uint32Array {
  const winCols = winColEnd - winColStart + 1
  const winRows = winRowEnd - winRowStart + 1
  if (winColStart === 0 && winCols === fullCols) {
    return src.slice(winRowStart * fullCols, (winRowEnd + 1) * fullCols)
  }
  const out = new Uint32Array(winCols * winRows)
  for (let r = 0; r < winRows; r += 1) {
    const srcStart = (winRowStart + r) * fullCols + winColStart
    out.set(src.subarray(srcStart, srcStart + winCols), r * winCols)
  }
  return out
}

function sliceInteriorTyped<T extends Float32Array | Uint32Array>(
  winBuf: T,
  winColStart: number,
  winRowStart: number,
  winStride: number,
  intColStart: number,
  intColEnd: number,
  intRowStart: number,
  intRowEnd: number,
  strideScale: number,
  ctor: new (length: number) => T,
): T {
  const intCols = intColEnd - intColStart + 1
  const intRows = intRowEnd - intRowStart + 1
  const out = new ctor(intCols * intRows * strideScale)
  if (intColStart === winColStart && intCols === winStride) {
    const srcStart = (intRowStart - winRowStart) * winStride * strideScale
    const len = intCols * intRows * strideScale
    out.set(winBuf.subarray(srcStart, srcStart + len))
    return out
  }
  for (let r = 0; r < intRows; r += 1) {
    const srcRow = intRowStart + r - winRowStart
    const srcOff = (srcRow * winStride + (intColStart - winColStart)) * strideScale
    out.set(winBuf.subarray(srcOff, srcOff + intCols * strideScale), r * intCols * strideScale)
  }
  return out
}

function sliceInteriorUint8(
  winBuf: Uint8Array,
  winColStart: number,
  winRowStart: number,
  winStride: number,
  intColStart: number,
  intColEnd: number,
  intRowStart: number,
  intRowEnd: number,
  strideScale: number,
): Uint8Array {
  const intCols = intColEnd - intColStart + 1
  const intRows = intRowEnd - intRowStart + 1
  const out = new Uint8Array(intCols * intRows * strideScale)
  if (intColStart === winColStart && intCols === winStride) {
    const srcStart = (intRowStart - winRowStart) * winStride * strideScale
    const len = intCols * intRows * strideScale
    out.set(winBuf.subarray(srcStart, srcStart + len))
    return out
  }
  for (let r = 0; r < intRows; r += 1) {
    const srcRow = intRowStart + r - winRowStart
    const srcOff = (srcRow * winStride + (intColStart - winColStart)) * strideScale
    out.set(winBuf.subarray(srcOff, srcOff + intCols * strideScale), r * intCols * strideScale)
  }
  return out
}

function sliceInteriorInt32(
  winBuf: Int32Array,
  winColStart: number,
  winRowStart: number,
  winStride: number,
  intColStart: number,
  intColEnd: number,
  intRowStart: number,
  intRowEnd: number,
): Int32Array {
  const intCols = intColEnd - intColStart + 1
  const intRows = intRowEnd - intRowStart + 1
  const out = new Int32Array(intCols * intRows)
  if (intColStart === winColStart && intCols === winStride) {
    const srcStart = (intRowStart - winRowStart) * winStride
    out.set(winBuf.subarray(srcStart, srcStart + intCols * intRows))
    return out
  }
  for (let r = 0; r < intRows; r += 1) {
    const srcRow = intRowStart + r - winRowStart
    const srcOff = srcRow * winStride + (intColStart - winColStart)
    out.set(winBuf.subarray(srcOff, srcOff + intCols), r * intCols)
  }
  return out
}

export const REPLAY_STRIP_KERNEL: ComputeKernel<ReplayStripSetup, ReplayStripJob, ReplayStripResult> = {
  kernelId: TILED_REPLAY_KERNEL_ID,

  estimateSetupBytes(setup) {
    return (
      setup.coords.byteLength
      + setup.toolSlots.byteLength
      + setup.winnerIndices.byteLength
      + (setup.itemIndices?.byteLength ?? 0)
      + (setup.moveTableData?.byteLength ?? 0)
    )
  },

  resultTransfer(results) {
    const buffers: ArrayBuffer[] = []
    for (let i = 0; i < results.length; i += 1) {
      const p = results[i].payload
      buffers.push(p.interiorTopZ.buffer as ArrayBuffer)
      if (p.interiorWinners) buffers.push(p.interiorWinners.buffer as ArrayBuffer)
      if (p.interiorEdgeCrossings) buffers.push(p.interiorEdgeCrossings.buffer as ArrayBuffer)
      if (p.interiorLastItem) buffers.push(p.interiorLastItem.buffer as ArrayBuffer)
    }
    return buffers
  },

  create(setup) {
    const { gridSpec } = setup
    const moveCount = setup.winnerIndices.length
    const stream: PackedReplayMoveStream = {
      moveCount,
      coords: setup.coords,
      toolSlots: setup.toolSlots,
      winnerIndices: setup.winnerIndices,
      ...(setup.itemIndices ? { itemIndices: setup.itemIndices } : {}),
      tools: setup.tools,
    }

    let moveTable: SimulationMoveTable | undefined
    if (setup.hasWinners && setup.moveTableData && setup.moveTableTools && setup.moveTableCount !== undefined) {
      moveTable = {
        data: setup.moveTableData,
        count: setup.moveTableCount,
        tools: setup.moveTableTools.map((t) => ({ ...t })),
      }
    } else if (setup.hasWinners) {
      const tools: MoveTableTool[] = []
      const slotMap = new Int32Array(setup.tools.length).fill(-1)
      for (let i = 0; i < setup.tools.length; i += 1) {
        const t = setup.tools[i]
        if (t.moveTableSlot >= 0) {
          while (tools.length <= t.moveTableSlot) {
            tools.push({ toolType: 'flat_endmill', toolRadius: 0, vBitAngle: null })
          }
          tools[t.moveTableSlot] = {
            toolType: t.toolType,
            toolRadius: t.toolRadius,
            vBitAngle: t.vBitAngle,
            ...(t.taperedBall ? { taperedBall: t.taperedBall } : {}),
          }
          slotMap[i] = t.moveTableSlot
        }
      }
      const data = new Float32Array(Math.max(1, moveCount) * MOVE_TABLE_STRIDE)
      let maxIdx = -1
      for (let m = 0; m < moveCount; m += 1) {
        const w = setup.winnerIndices[m]
        if (w < 0) continue
        if (w > maxIdx) maxIdx = w
        const o = w * MOVE_TABLE_STRIDE
        const co = m * 6
        data[o] = setup.coords[co]
        data[o + 1] = setup.coords[co + 1]
        data[o + 2] = setup.coords[co + 2]
        data[o + 3] = slotMap[setup.toolSlots[m]]
        data[o + 4] = setup.coords[co + 3]
        data[o + 5] = setup.coords[co + 4]
        data[o + 6] = setup.coords[co + 5]
        data[o + 7] = 0
      }
      moveTable = { data, count: maxIdx + 1, tools }
    }

    return {
      run(jobs: readonly ComputeJob<ReplayStripJob>[]): readonly ComputeJobResult<ReplayStripResult>[] {
        const out: ComputeJobResult<ReplayStripResult>[] = []
        for (let i = 0; i < jobs.length; i += 1) {
          const job = jobs[i]
          const p = job.payload
          const winCols = p.winColEnd - p.winColStart + 1
          const winRows = p.winRowEnd - p.winRowStart + 1
          const cellCount = winCols * winRows

          const topZ = new Float32Array(cellCount)
          if (p.initialWindowTopZ) {
            topZ.set(p.initialWindowTopZ)
          } else {
            topZ.fill(gridSpec.stockTopZ)
          }

          let winners: Uint32Array | undefined
          if (setup.hasWinners) {
            winners = new Uint32Array(cellCount)
            if (p.initialWindowWinners) {
              winners.set(p.initialWindowWinners)
            } else {
              winners.fill(WINNER_NONE)
            }
          }

          const edgeCrossings = setup.hasEdgeCrossings
            ? new Uint8Array(cellCount * EDGE_CROSSING_STRIDE)
            : undefined

          const lastItem = setup.hasAttribution
            ? new Int32Array(cellCount).fill(-1)
            : undefined

          const stripGrid: SimulationGrid = {
            originX: gridSpec.originX,
            originY: gridSpec.originY,
            cellSize: gridSpec.cellSize,
            cols: gridSpec.cols,
            rows: gridSpec.rows,
            stockBottomZ: gridSpec.stockBottomZ,
            stockTopZ: gridSpec.stockTopZ,
            ...(gridSpec.wrap ? { wrap: gridSpec.wrap } : {}),
            topZ,
            ...(edgeCrossings ? { edgeCrossings } : {}),
            ...(winners ? { winners } : {}),
            ...(moveTable ? { moveTable } : {}),
          }

          const windowBounds: ReplayWindowBounds = {
            colStart: p.winColStart,
            colEnd: p.winColEnd,
            rowStart: p.winRowStart,
            rowEnd: p.winRowEnd,
            stride: winCols,
            ...(lastItem ? { lastItem } : {}),
          }

          const crossingWindow: EdgeCrossingWindow | undefined = edgeCrossings
            ? {
                fullCols: gridSpec.cols,
                fullRows: gridSpec.rows,
                winColStart: p.winColStart,
                winColEnd: p.winColEnd,
                winRowStart: p.winRowStart,
                winRowEnd: p.winRowEnd,
                intColStart: p.intColStart,
                intColEnd: p.intColEnd,
                intRowStart: p.intRowStart,
                intRowEnd: p.intRowEnd,
                stride: winCols,
              }
            : undefined

          replayMoveStreamOnWindow(stripGrid, stream, p.moveIndices, windowBounds, crossingWindow)

          const interiorTopZ = sliceInteriorTyped(
            topZ, p.winColStart, p.winRowStart, winCols,
            p.intColStart, p.intColEnd, p.intRowStart, p.intRowEnd, 1, Float32Array,
          )
          const interiorWinners = winners
            ? sliceInteriorTyped(
                winners, p.winColStart, p.winRowStart, winCols,
                p.intColStart, p.intColEnd, p.intRowStart, p.intRowEnd, 1, Uint32Array,
              )
            : undefined
          const interiorEdgeCrossings = edgeCrossings
            ? sliceInteriorUint8(
                edgeCrossings, p.winColStart, p.winRowStart, winCols,
                p.intColStart, p.intColEnd, p.intRowStart, p.intRowEnd, EDGE_CROSSING_STRIDE,
              )
            : undefined
          const interiorLastItem = lastItem
            ? sliceInteriorInt32(
                lastItem, p.winColStart, p.winRowStart, winCols,
                p.intColStart, p.intColEnd, p.intRowStart, p.intRowEnd,
              )
            : undefined

          out.push({
            jobIndex: job.jobIndex,
            payload: {
              stripIndex: p.stripIndex,
              intColStart: p.intColStart,
              intColEnd: p.intColEnd,
              intRowStart: p.intRowStart,
              intRowEnd: p.intRowEnd,
              interiorTopZ,
              ...(interiorWinners ? { interiorWinners } : {}),
              ...(interiorEdgeCrossings ? { interiorEdgeCrossings } : {}),
              ...(interiorLastItem ? { interiorLastItem } : {}),
            },
          })
        }
        return out
      },
    }
  },
}

registerComputeKernel(REPLAY_STRIP_KERNEL)

// ── Tiled Replay Coordinators (Sync + Async Seam 2) ─────────────────────────

export interface TiledReplayOptions {
  readonly stripCount?: number
  readonly splitAxis?: StripSplitAxis
  readonly haloCells?: number
  readonly workerSource?: ComputeWorkerSource<unknown, unknown, unknown> | null
  readonly poolOptions?: ComputePoolOptions
  readonly trackAttribution?: boolean
  readonly signal?: AbortSignal
}

export interface TiledReplayOutcome {
  readonly processedMoveCount: number
  readonly warnings: ToolpathWarning[]
  readonly lastItem?: Int32Array
  readonly splitAxis: StripSplitAxis
  readonly stripCount: number
}

function gridNeedsInitialCopy(grid: SimulationGrid): boolean {
  if (grid.initialTopZ !== undefined) return true
  const top = grid.stockTopZ
  const topZ = grid.topZ
  for (let i = 0; i < topZ.length; i += 1) {
    if (topZ[i] !== top) return true
  }
  if (grid.winners) {
    const winners = grid.winners
    for (let i = 0; i < winners.length; i += 1) {
      if (winners[i] !== WINNER_NONE) return true
    }
  }
  return false
}

function buildReplayPlan(
  grid: SimulationGrid,
  items: readonly SimulationReplayItem[],
  options: TiledReplayOptions,
): {
  readonly setup: ReplayStripSetup
  readonly jobs: readonly ComputeJob<ReplayStripJob>[]
  readonly moveCount: number
  readonly splitAxis: StripSplitAxis
  readonly stripCount: number
} {
  const trackAttribution = options.trackAttribution === true
  const packed = packReplayItems(grid, items, trackAttribution)
  const splitAxis = options.splitAxis ?? (packed.sumAbsDx >= packed.sumAbsDy ? 'rows' : 'cols')
  const haloCells = options.haloCells ?? DEFAULT_REPLAY_HALO_CELLS
  const axisLen = splitAxis === 'rows' ? grid.rows : grid.cols
  const defaultStrips = packed.moveCount === 0
    ? 1
    : Math.max(1, Math.min(axisLen, options.stripCount ?? 8))
  const partitions = planStripPartitions(grid.cols, grid.rows, splitAxis, defaultStrips, haloCells)
  const binned = binMovesToStrips(grid, packed.stream, partitions, haloCells)
  const needsInitial = gridNeedsInitialCopy(grid)
  const hasWinners = grid.winners !== undefined && grid.moveTable !== undefined

  const setup: ReplayStripSetup = {
    gridSpec: {
      originX: grid.originX,
      originY: grid.originY,
      cellSize: grid.cellSize,
      cols: grid.cols,
      rows: grid.rows,
      stockBottomZ: grid.stockBottomZ,
      stockTopZ: grid.stockTopZ,
      ...(grid.wrap ? { wrap: { axis: grid.wrap.axis, period: grid.wrap.period } } : {}),
    },
    hasEdgeCrossings: grid.edgeCrossings !== undefined,
    hasWinners,
    hasAttribution: trackAttribution,
    coords: packed.stream.coords,
    toolSlots: packed.stream.toolSlots,
    winnerIndices: packed.stream.winnerIndices,
    ...(packed.stream.itemIndices ? { itemIndices: packed.stream.itemIndices } : {}),
    tools: packed.stream.tools,
    ...(hasWinners && grid.moveTable ? {
      moveTableData: grid.moveTable.data.slice(0, grid.moveTable.count * MOVE_TABLE_STRIDE),
      moveTableCount: grid.moveTable.count,
      moveTableTools: grid.moveTable.tools.map((t) => ({ ...t })),
    } : {}),
  }

  const jobs: ComputeJob<ReplayStripJob>[] = partitions.map((p, idx) => ({
    jobIndex: idx,
    payload: {
      stripIndex: p.stripIndex,
      intColStart: p.intColStart,
      intColEnd: p.intColEnd,
      intRowStart: p.intRowStart,
      intRowEnd: p.intRowEnd,
      winColStart: p.winColStart,
      winColEnd: p.winColEnd,
      winRowStart: p.winRowStart,
      winRowEnd: p.winRowEnd,
      moveIndices: binned[idx],
      ...(needsInitial ? {
        initialWindowTopZ: extractWindowSliceFloat32(
          grid.topZ, grid.cols, p.winColStart, p.winColEnd, p.winRowStart, p.winRowEnd,
        ),
      } : {}),
      ...(needsInitial && grid.winners ? {
        initialWindowWinners: extractWindowSliceUint32(
          grid.winners, grid.cols, p.winColStart, p.winColEnd, p.winRowStart, p.winRowEnd,
        ),
      } : {}),
    },
  }))

  return {
    setup,
    jobs,
    moveCount: packed.moveCount,
    splitAxis,
    stripCount: partitions.length,
  }
}

function stitchReplayResults(
  grid: SimulationGrid,
  results: readonly ComputeJobResult<ReplayStripResult>[],
  lastItemOut?: Int32Array,
): void {
  const cols = grid.cols
  for (let i = 0; i < results.length; i += 1) {
    const res = results[i].payload
    const intCols = res.intColEnd - res.intColStart + 1
    const intRows = res.intRowEnd - res.intRowStart + 1

    if (res.intColStart === 0 && intCols === cols) {
      const dstOff = res.intRowStart * cols
      grid.topZ.set(res.interiorTopZ, dstOff)
      if (grid.winners && res.interiorWinners) {
        grid.winners.set(res.interiorWinners, dstOff)
      }
      if (grid.edgeCrossings && res.interiorEdgeCrossings) {
        grid.edgeCrossings.set(res.interiorEdgeCrossings, dstOff * EDGE_CROSSING_STRIDE)
      }
      if (lastItemOut && res.interiorLastItem) {
        lastItemOut.set(res.interiorLastItem, dstOff)
      }
    } else {
      for (let r = 0; r < intRows; r += 1) {
        const dstOff = (res.intRowStart + r) * cols + res.intColStart
        const srcOff = r * intCols
        grid.topZ.set(res.interiorTopZ.subarray(srcOff, srcOff + intCols), dstOff)
        if (grid.winners && res.interiorWinners) {
          grid.winners.set(res.interiorWinners.subarray(srcOff, srcOff + intCols), dstOff)
        }
        if (grid.edgeCrossings && res.interiorEdgeCrossings) {
          grid.edgeCrossings.set(
            res.interiorEdgeCrossings.subarray(
              srcOff * EDGE_CROSSING_STRIDE,
              (srcOff + intCols) * EDGE_CROSSING_STRIDE,
            ),
            dstOff * EDGE_CROSSING_STRIDE,
          )
        }
        if (lastItemOut && res.interiorLastItem) {
          lastItemOut.set(res.interiorLastItem.subarray(srcOff, srcOff + intCols), dstOff)
        }
      }
    }
  }
}

/**
 * Synchronous multi-strip replay executing `REPLAY_STRIP_KERNEL` directly over
 * `K` strips on the caller thread (Seam 2 parity & deterministic test path).
 */
export function tiledReplayItemsIntoGridSync(
  grid: SimulationGrid,
  items: readonly SimulationReplayItem[],
  options: TiledReplayOptions = {},
): TiledReplayOutcome {
  const plan = buildReplayPlan(grid, items, options)
  const lastItem = options.trackAttribution ? new Int32Array(grid.cols * grid.rows).fill(-1) : undefined
  if (plan.moveCount === 0) {
    if (grid.edgeCrossings) grid.edgeCrossings.fill(0)
    return {
      processedMoveCount: 0,
      warnings: [],
      ...(lastItem ? { lastItem } : {}),
      splitAxis: plan.splitAxis,
      stripCount: plan.stripCount,
    }
  }

  const instance = REPLAY_STRIP_KERNEL.create(plan.setup)
  try {
    const results = instance.run(plan.jobs)
    stitchReplayResults(grid, results, lastItem)
  } finally {
    instance.dispose?.()
  }

  return {
    processedMoveCount: plan.moveCount,
    warnings: [],
    ...(lastItem ? { lastItem } : {}),
    splitAxis: plan.splitAxis,
    stripCount: plan.stripCount,
  }
}

/**
 * Async multi-worker strip-tiled replay driven through `ComputePool` (Seam 1).
 * Degrades cleanly to serial execution when `workerSource` is absent or unavailable.
 */
export async function tiledReplayItemsIntoGridAsync(
  grid: SimulationGrid,
  items: readonly SimulationReplayItem[],
  options: TiledReplayOptions = {},
): Promise<TiledReplayOutcome | null> {
  if (options.signal?.aborted) return null
  const source = options.workerSource !== undefined
    ? options.workerSource
    : defaultSimulationWorkerSource

  const axis = options.splitAxis ?? chooseStripSplitAxis(items)
  const axisLen = axis === 'rows' ? grid.rows : grid.cols
  const parallelCeiling = source?.availableParallelism
    ? Math.max(1, Math.min(8, source.availableParallelism - 2))
    : 1
  const autoStripCount = options.stripCount ?? Math.max(1, Math.min(axisLen, parallelCeiling))
  const plan = buildReplayPlan(grid, items, {
    ...options,
    splitAxis: axis,
    stripCount: autoStripCount,
  })
  const lastItem = options.trackAttribution ? new Int32Array(grid.cols * grid.rows).fill(-1) : undefined

  if (plan.moveCount === 0) {
    if (grid.edgeCrossings) grid.edgeCrossings.fill(0)
    return {
      processedMoveCount: 0,
      warnings: [],
      ...(lastItem ? { lastItem } : {}),
      splitAxis: plan.splitAxis,
      stripCount: plan.stripCount,
    }
  }

  let results: readonly ComputeJobResult<ReplayStripResult>[]
  try {
    results = await runSimulationTiledBatch<ReplayStripJob, ReplayStripResult>(
      source,
      options.poolOptions,
      { subKernelId: TILED_REPLAY_KERNEL_ID, subSetup: plan.setup },
      plan.jobs,
    )
  } catch (error) {
    if (options.signal?.aborted) return null
    throw error
  }
  if (options.signal?.aborted) return null
  stitchReplayResults(grid, results, lastItem)

  return {
    processedMoveCount: plan.moveCount,
    warnings: [],
    ...(lastItem ? { lastItem } : {}),
    splitAxis: plan.splitAxis,
    stripCount: plan.stripCount,
  }
}

export function tiledSimulateReplayItemsSync(
  project: Project,
  items: readonly SimulationReplayItem[],
  buildOptions: SimulationBuildOptions = {},
  tiledOptions: TiledReplayOptions = {},
): SimulationResult {
  const grid = createSimulationGrid(project, buildOptions)
  const outcome = tiledReplayItemsIntoGridSync(grid, items, tiledOptions)
  return {
    grid,
    stats: computeSimulationStats(grid, outcome.processedMoveCount),
    warnings: outcome.warnings,
  }
}

export async function tiledSimulateReplayItemsAsync(
  project: Project,
  items: readonly SimulationReplayItem[],
  buildOptions: SimulationBuildOptions = {},
  tiledOptions: TiledReplayOptions = {},
): Promise<SimulationResult | null> {
  const grid = createSimulationGrid(project, buildOptions)
  const outcome = await tiledReplayItemsIntoGridAsync(grid, items, tiledOptions)
  if (outcome === null) return null
  return {
    grid,
    stats: computeSimulationStats(grid, outcome.processedMoveCount),
    warnings: outcome.warnings,
  }
}

// ── Tiled Model Target Rasterization (Pure Typed Arrays) ────────────────────

export interface ModelTargetMeshBuffer {
  readonly positions: Float32Array
  readonly stride: number
  readonly index: Uint32Array
}

export interface ModelTargetStripSetup {
  readonly originX: number
  readonly originY: number
  readonly cellSize: number
  readonly cols: number
  readonly rows: number
  readonly stockBottomZ: number
  readonly meshes: readonly ModelTargetMeshBuffer[]
}

export interface ModelTargetStripJob {
  readonly stripIndex: number
  readonly rowStart: number
  readonly rowEnd: number
}

export interface ModelTargetStripResult {
  readonly stripIndex: number
  readonly rowStart: number
  readonly rowEnd: number
  readonly heights: Float32Array
}

/**
 * Windowed triangle height rasterization preserving exact `#1268` / `#1307`
 * cell-center barycentric sampling over rows `[winRowStart..winRowEnd]`.
 */
export function rasterTrianglesWindow(
  heights: Float32Array,
  grid: Pick<SimulationGrid, 'originX' | 'originY' | 'cellSize' | 'cols' | 'rows'>,
  positions: ArrayLike<number>,
  stride: number,
  index: ArrayLike<number>,
  winRowStart: number,
  winRowEnd: number,
): void {
  const { originX, originY, cellSize, cols } = grid
  for (let t = 0; t + 2 < index.length; t += 3) {
    const a = index[t] * stride
    const b = index[t + 1] * stride
    const c = index[t + 2] * stride
    const x0 = positions[a], y0 = positions[a + 1], z0 = positions[a + 2]
    const x1 = positions[b], y1 = positions[b + 1], z1 = positions[b + 2]
    const x2 = positions[c], y2 = positions[c + 1], z2 = positions[c + 2]
    const area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    if (Math.abs(area) <= 1e-12) continue
    const inv = 1 / area
    const eps = 1e-9
    const colStart = Math.max(0, Math.ceil((Math.min(x0, x1, x2) - originX) / cellSize - 0.5))
    const colEnd = Math.min(cols - 1, Math.floor((Math.max(x0, x1, x2) - originX) / cellSize - 0.5))
    if (colStart > colEnd) continue
    const rowStart = Math.max(winRowStart, Math.ceil((Math.min(y0, y1, y2) - originY) / cellSize - 0.5))
    const rowEnd = Math.min(winRowEnd, Math.floor((Math.max(y0, y1, y2) - originY) / cellSize - 0.5))
    if (rowStart > rowEnd) continue
    for (let row = rowStart; row <= rowEnd; row += 1) {
      const py = originY + (row + 0.5) * cellSize
      const localRowBase = (row - winRowStart) * cols
      for (let col = colStart; col <= colEnd; col += 1) {
        const px = originX + (col + 0.5) * cellSize
        const w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv
        const w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv
        const w2 = 1 - w0 - w1
        if (w0 < -eps || w1 < -eps || w2 < -eps) continue
        const z = w0 * z0 + w1 * z1 + w2 * z2
        const cell = localRowBase + col
        if (z > heights[cell]) heights[cell] = z
      }
    }
  }
}

export const MODEL_TARGET_STRIP_KERNEL: ComputeKernel<
  ModelTargetStripSetup,
  ModelTargetStripJob,
  ModelTargetStripResult
> = {
  kernelId: MODEL_TARGET_STRIP_KERNEL_ID,

  estimateSetupBytes(setup) {
    let total = 0
    for (let i = 0; i < setup.meshes.length; i += 1) {
      total += setup.meshes[i].positions.byteLength + setup.meshes[i].index.byteLength
    }
    return total
  },

  resultTransfer(results) {
    return results.map((r) => r.payload.heights.buffer as ArrayBuffer)
  },

  create(setup) {
    return {
      run(jobs) {
        const out: ComputeJobResult<ModelTargetStripResult>[] = []
        for (let i = 0; i < jobs.length; i += 1) {
          const job = jobs[i]
          const p = job.payload
          const stripRows = p.rowEnd - p.rowStart + 1
          const heights = new Float32Array(setup.cols * stripRows).fill(Number.NEGATIVE_INFINITY)
          for (let m = 0; m < setup.meshes.length; m += 1) {
            const mesh = setup.meshes[m]
            rasterTrianglesWindow(
              heights,
              setup,
              mesh.positions,
              mesh.stride,
              mesh.index,
              p.rowStart,
              p.rowEnd,
            )
          }
          for (let cell = 0; cell < heights.length; cell += 1) {
            if (heights[cell] < setup.stockBottomZ) heights[cell] = setup.stockBottomZ
          }
          out.push({
            jobIndex: job.jobIndex,
            payload: {
              stripIndex: p.stripIndex,
              rowStart: p.rowStart,
              rowEnd: p.rowEnd,
              heights,
            },
          })
        }
        return out
      },
    }
  },
}

registerComputeKernel(MODEL_TARGET_STRIP_KERNEL)

export async function rasterModelTargetMeshesTiledAsync(
  grid: Pick<SimulationGrid, 'originX' | 'originY' | 'cellSize' | 'cols' | 'rows' | 'stockBottomZ'>,
  meshes: readonly ModelTargetMeshBuffer[],
  options: {
    readonly stripCount?: number
    readonly workerSource?: ComputeWorkerSource<unknown, unknown, unknown> | null
    readonly poolOptions?: ComputePoolOptions
  } = {},
): Promise<Float32Array> {
  const source = options.workerSource !== undefined
    ? options.workerSource
    : defaultSimulationWorkerSource
  const parallelCeiling = source?.availableParallelism
    ? Math.max(1, Math.min(8, source.availableParallelism - 2))
    : 1
  const stripCount = options.stripCount ?? Math.max(1, Math.min(grid.rows, parallelCeiling))
  const partitions = planStripPartitions(grid.cols, grid.rows, 'rows', stripCount, 0)
  const setup: ModelTargetStripSetup = {
    originX: grid.originX,
    originY: grid.originY,
    cellSize: grid.cellSize,
    cols: grid.cols,
    rows: grid.rows,
    stockBottomZ: grid.stockBottomZ,
    meshes,
  }
  const jobs: ComputeJob<ModelTargetStripJob>[] = partitions.map((p, idx) => ({
    jobIndex: idx,
    payload: {
      stripIndex: p.stripIndex,
      rowStart: p.intRowStart,
      rowEnd: p.intRowEnd,
    },
  }))

  const heights = new Float32Array(grid.cols * grid.rows)
  if (partitions.length <= 1 && !source) {
    const instance = MODEL_TARGET_STRIP_KERNEL.create(setup)
    try {
      const res = instance.run(jobs)
      heights.set(res[0].payload.heights, 0)
      return heights
    } finally {
      instance.dispose?.()
    }
  }

  const results = await runSimulationTiledBatch<ModelTargetStripJob, ModelTargetStripResult>(
    source,
    options.poolOptions,
    { subKernelId: MODEL_TARGET_STRIP_KERNEL_ID, subSetup: setup },
    jobs,
  )
  for (let i = 0; i < results.length; i += 1) {
    const r = results[i].payload
    heights.set(r.heights, r.rowStart * grid.cols)
  }
  return heights
}

// ── Tiled ModelDeviation Classification & Strip Component Extraction ──────────

export const DEV_OK = 0
export const DEV_GOUGE = 1
export const DEV_INTENDED = 2
export const DEV_UNINTENDED = 3

const MAX_DEV_NEIGHBOURHOOD = 64
const DEV_WALL_SLOPE = Math.tan((60 * Math.PI) / 180)

function dilateWindowMask(
  mask: Uint8Array,
  cols: number,
  rowCount: number,
  radius: number,
): Uint8Array {
  if (radius <= 0) return mask
  const count = cols * rowCount
  const across = new Uint8Array(count)
  for (let row = 0; row < rowCount; row += 1) {
    let inWindow = 0
    const base = row * cols
    for (let col = 0; col < Math.min(cols, radius); col += 1) inWindow += mask[base + col]
    for (let col = 0; col < cols; col += 1) {
      if (col + radius < cols) inWindow += mask[base + col + radius]
      if (col - radius - 1 >= 0) inWindow -= mask[base + col - radius - 1]
      across[base + col] = inWindow > 0 ? 1 : 0
    }
  }
  const near = new Uint8Array(count)
  for (let col = 0; col < cols; col += 1) {
    let inWindow = 0
    for (let row = 0; row < Math.min(rowCount, radius); row += 1) inWindow += across[row * cols + col]
    for (let row = 0; row < rowCount; row += 1) {
      if (row + radius < rowCount) inWindow += across[(row + radius) * cols + col]
      if (row - radius - 1 >= 0) inWindow -= across[(row - radius - 1) * cols + col]
      near[row * cols + col] = inWindow > 0 ? 1 : 0
    }
  }
  return near
}

function windowWallReach(
  surfaces: readonly Float32Array[],
  cols: number,
  fullRows: number,
  cellSize: number,
  reach: number,
  extStart: number,
  extEnd: number,
  rWall: number,
): Uint8Array {
  const dilateStart = Math.max(0, extStart - rWall)
  const dilateEnd = Math.min(fullRows - 1, extEnd + rWall)
  const rowCount = dilateEnd - dilateStart + 1
  const wall = new Uint8Array(cols * rowCount)
  const step = cellSize * DEV_WALL_SLOPE

  for (let s = 0; s < surfaces.length; s += 1) {
    const heights = surfaces[s]
    for (let row = dilateStart; row <= dilateEnd; row += 1) {
      const localBase = (row - dilateStart) * cols
      const fullBase = row * cols
      for (let col = 0; col < cols; col += 1) {
        const cell = fullBase + col
        const localCell = localBase + col
        if (col + 1 < cols && Math.abs(heights[cell + 1] - heights[cell]) > step) {
          wall[localCell] = 1
          wall[localCell + 1] = 1
        }
        if (row + 1 < fullRows && Math.abs(heights[cell + cols] - heights[cell]) > step) {
          wall[localCell] = 1
          if (row + 1 <= dilateEnd) {
            wall[localCell + cols] = 1
          }
        }
        if (row === dilateStart && row > 0 && Math.abs(heights[cell] - heights[cell - cols]) > step) {
          wall[localCell] = 1
        }
      }
    }
  }

  const radius = Math.min(MAX_DEV_NEIGHBOURHOOD, Math.ceil(reach / cellSize))
  const dilated = dilateWindowMask(wall, cols, rowCount, radius)
  const extRows = extEnd - extStart + 1
  const startOff = (extStart - dilateStart) * cols
  return dilated.subarray(startOff, startOff + extRows * cols)
}

function devOffsetAbove(
  target: Float32Array,
  cols: number,
  rows: number,
  cellSize: number,
  col: number,
  row: number,
  radial: number,
  axial: number,
): number {
  const reach = Math.min(MAX_DEV_NEIGHBOURHOOD, Math.floor(radial / cellSize))
  const radialSq = radial * radial
  let best = target[row * cols + col] + axial
  for (let dr = -reach; dr <= reach; dr += 1) {
    const r = row + dr
    if (r < 0 || r >= rows) continue
    for (let dc = -reach; dc <= reach; dc += 1) {
      const c = col + dc
      if (c < 0 || c >= cols || (dr === 0 && dc === 0)) continue
      const distSq = (dc * dc + dr * dr) * cellSize * cellSize
      if (distSq > radialSq) continue
      const height = target[r * cols + c] + axial * Math.sqrt(1 - distSq / radialSq)
      if (height > best) best = height
    }
  }
  return best
}

function devModelReachesDownTo(
  target: Float32Array,
  cols: number,
  rows: number,
  cellSize: number,
  col: number,
  row: number,
  sideways: number,
  s: number,
  vert: number,
): boolean {
  const reach = Math.min(MAX_DEV_NEIGHBOURHOOD, Math.floor(sideways / cellSize))
  const reachSq = sideways * sideways
  for (let dr = -reach; dr <= reach; dr += 1) {
    const r = row + dr
    if (r < 0 || r >= rows) continue
    for (let dc = -reach; dc <= reach; dc += 1) {
      const c = col + dc
      if (c < 0 || c >= cols) continue
      if ((dc * dc + dr * dr) * cellSize * cellSize > reachSq) continue
      if (target[r * cols + c] <= s + vert) return true
    }
  }
  return false
}

function devMatchesNearbyModelLevel(
  target: Float32Array,
  cols: number,
  rows: number,
  cellSize: number,
  col: number,
  row: number,
  sideways: number,
  s: number,
  t: number,
  vert: number,
): boolean {
  const reach = Math.min(MAX_DEV_NEIGHBOURHOOD, Math.floor(sideways / cellSize))
  const reachSq = sideways * sideways
  for (let dr = -reach; dr <= reach; dr += 1) {
    const r = row + dr
    if (r < 0 || r >= rows) continue
    for (let dc = -reach; dc <= reach; dc += 1) {
      const c = col + dc
      if (c < 0 || c >= cols) continue
      if ((dc * dc + dr * dr) * cellSize * cellSize > reachSq) continue
      const level = target[r * cols + c]
      if (Math.abs(level - t) <= vert) continue
      const above = s - level
      if (above >= -vert && above <= vert) return true
    }
  }
  return false
}

/**
 * Strip-windowed classification matching `classifyModelDeviation` bit for bit
 * across rows `[rowStart..rowEnd]`.
 */
export function classifyModelDeviationWindow(
  cols: number,
  rows: number,
  cellSize: number,
  lat: number,
  vert: number,
  topZ: Float32Array,
  target: Float32Array,
  radialAllowance: Float32Array,
  axialAllowance: Float32Array,
  intendedCeilings: Float32Array | undefined,
  rowStart: number,
  rowEnd: number,
): { readonly cellClasses: Uint8Array; readonly deviation: Float32Array } {
  const rWall = Math.min(MAX_DEV_NEIGHBOURHOOD, Math.ceil(lat / cellSize))
  const extStart = Math.max(0, rowStart - rWall)
  const extEnd = Math.min(rows - 1, rowEnd + rWall)
  const extRows = extEnd - extStart + 1
  const extCount = cols * extRows

  const nearWall = windowWallReach([target, topZ], cols, rows, cellSize, lat, extStart, extEnd, rWall)
  const nearModelWall = windowWallReach([target], cols, rows, cellSize, lat, extStart, extEnd, rWall)
  const shifted = new Uint8Array(extCount)
  const extClasses = new Uint8Array(extCount)

  const stripRows = rowEnd - rowStart + 1
  const stripDeviation = new Float32Array(cols * stripRows)

  for (let row = extStart; row <= extEnd; row += 1) {
    const extRowBase = (row - extStart) * cols
    const fullRowBase = row * cols
    const inInterior = row >= rowStart && row <= rowEnd
    const stripRowBase = (row - rowStart) * cols
    for (let col = 0; col < cols; col += 1) {
      const cell = fullRowBase + col
      const extCell = extRowBase + col
      const s = topZ[cell]
      const t = target[cell]
      if (inInterior) {
        stripDeviation[stripRowBase + col] = s - t
      }
      const sideways = nearWall[extCell] ? lat : 0
      if (s >= t - vert && s <= t + vert) continue
      const radial = radialAllowance[cell]
      const axial = axialAllowance[cell]
      if (s < t - vert) {
        if (nearModelWall[extCell] && devModelReachesDownTo(target, cols, rows, cellSize, col, row, lat, s, vert)) {
          shifted[extCell] = 1
        } else {
          extClasses[extCell] = DEV_GOUGE
        }
        continue
      }
      if (intendedCeilings && s <= intendedCeilings[cell] + vert) {
        extClasses[extCell] = DEV_INTENDED
      } else if ((radial > 0 || axial > 0)
        && s <= devOffsetAbove(target, cols, rows, cellSize, col, row, radial + sideways, axial + vert)) {
        extClasses[extCell] = DEV_INTENDED
      } else if (sideways > 0 && devMatchesNearbyModelLevel(target, cols, rows, cellSize, col, row, sideways, s, t, vert)) {
        shifted[extCell] = 1
      } else {
        extClasses[extCell] = DEV_UNINTENDED
      }
    }
  }

  const wallStep = cellSize * DEV_WALL_SLOPE
  for (let step = 0; step < rWall; step += 1) {
    const adoptedCells: number[] = []
    const adoptedCodes: number[] = []
    for (let row = extStart; row <= extEnd; row += 1) {
      const extRowBase = (row - extStart) * cols
      const fullRowBase = row * cols
      for (let col = 0; col < cols; col += 1) {
        const extCell = extRowBase + col
        if (!shifted[extCell] || extClasses[extCell] !== DEV_OK) continue
        const fullCell = fullRowBase + col
        const z = topZ[fullCell]
        let code = DEV_OK
        if (col > 0 && extClasses[extCell - 1] !== DEV_OK && Math.abs(topZ[fullCell - 1] - z) <= wallStep) {
          code = extClasses[extCell - 1]
        } else if (col + 1 < cols && extClasses[extCell + 1] !== DEV_OK && Math.abs(topZ[fullCell + 1] - z) <= wallStep) {
          code = extClasses[extCell + 1]
        } else if (row > extStart && extClasses[extCell - cols] !== DEV_OK && Math.abs(topZ[fullCell - cols] - z) <= wallStep) {
          code = extClasses[extCell - cols]
        } else if (row < extEnd && extClasses[extCell + cols] !== DEV_OK && Math.abs(topZ[fullCell + cols] - z) <= wallStep) {
          code = extClasses[extCell + cols]
        }
        if (code !== DEV_OK) {
          adoptedCells.push(extCell)
          adoptedCodes.push(code)
        }
      }
    }
    if (adoptedCells.length === 0) break
    for (let i = 0; i < adoptedCells.length; i += 1) {
      extClasses[adoptedCells[i]] = adoptedCodes[i]
    }
  }

  const startOff = (rowStart - extStart) * cols
  const cellClasses = extClasses.slice(startOff, startOff + cols * stripRows)
  return { cellClasses, deviation: stripDeviation }
}

export interface ModelDeviationClassifySetup {
  readonly cols: number
  readonly rows: number
  readonly cellSize: number
  readonly lat: number
  readonly vert: number
  readonly topZ: Float32Array
  readonly target: Float32Array
  readonly radialAllowance: Float32Array
  readonly axialAllowance: Float32Array
  readonly intendedCeilings?: Float32Array
}

export interface ModelDeviationClassifyJob {
  readonly stripIndex: number
  readonly rowStart: number
  readonly rowEnd: number
}

export interface ModelDeviationClassifyResult {
  readonly stripIndex: number
  readonly rowStart: number
  readonly rowEnd: number
  readonly cellClasses: Uint8Array
  readonly deviation: Float32Array
}

export const MODEL_DEVIATION_CLASSIFY_KERNEL: ComputeKernel<
  ModelTargetStripSetup extends never ? never : ModelDeviationClassifySetup,
  ModelDeviationClassifyJob,
  ModelDeviationClassifyResult
> = {
  kernelId: MODEL_DEVIATION_CLASSIFY_KERNEL_ID,

  estimateSetupBytes(setup) {
    return (
      setup.topZ.byteLength
      + setup.target.byteLength
      + setup.radialAllowance.byteLength
      + setup.axialAllowance.byteLength
      + (setup.intendedCeilings?.byteLength ?? 0)
    )
  },

  resultTransfer(results) {
    const buffers: ArrayBuffer[] = []
    for (let i = 0; i < results.length; i += 1) {
      buffers.push(
        results[i].payload.cellClasses.buffer as ArrayBuffer,
        results[i].payload.deviation.buffer as ArrayBuffer,
      )
    }
    return buffers
  },

  create(setup) {
    return {
      run(jobs) {
        const out: ComputeJobResult<ModelDeviationClassifyResult>[] = []
        for (let i = 0; i < jobs.length; i += 1) {
          const job = jobs[i]
          const p = job.payload
          const res = classifyModelDeviationWindow(
            setup.cols,
            setup.rows,
            setup.cellSize,
            setup.lat,
            setup.vert,
            setup.topZ,
            setup.target,
            setup.radialAllowance,
            setup.axialAllowance,
            setup.intendedCeilings,
            p.rowStart,
            p.rowEnd,
          )
          out.push({
            jobIndex: job.jobIndex,
            payload: {
              stripIndex: p.stripIndex,
              rowStart: p.rowStart,
              rowEnd: p.rowEnd,
              cellClasses: res.cellClasses,
              deviation: res.deviation,
            },
          })
        }
        return out
      },
    }
  },
}

registerComputeKernel(MODEL_DEVIATION_CLASSIFY_KERNEL)

export async function classifyModelDeviationTiledAsync(
  cols: number,
  rows: number,
  cellSize: number,
  lat: number,
  vert: number,
  topZ: Float32Array,
  target: Float32Array,
  radialAllowance: Float32Array,
  axialAllowance: Float32Array,
  intendedCeilings: Float32Array | undefined,
  options: {
    readonly stripCount?: number
    readonly workerSource?: ComputeWorkerSource<unknown, unknown, unknown> | null
    readonly poolOptions?: ComputePoolOptions
  } = {},
): Promise<{ readonly cellClasses: Uint8Array; readonly deviation: Float32Array }> {
  const source = options.workerSource !== undefined
    ? options.workerSource
    : defaultSimulationWorkerSource
  const parallelCeiling = source?.availableParallelism
    ? Math.max(1, Math.min(8, source.availableParallelism - 2))
    : 1
  const stripCount = options.stripCount ?? Math.max(1, Math.min(rows, parallelCeiling))
  const partitions = planStripPartitions(cols, rows, 'rows', stripCount, 0)
  const setup: ModelDeviationClassifySetup = {
    cols,
    rows,
    cellSize,
    lat,
    vert,
    topZ,
    target,
    radialAllowance,
    axialAllowance,
    ...(intendedCeilings ? { intendedCeilings } : {}),
  }
  const jobs: ComputeJob<ModelDeviationClassifyJob>[] = partitions.map((p, idx) => ({
    jobIndex: idx,
    payload: { stripIndex: p.stripIndex, rowStart: p.intRowStart, rowEnd: p.intRowEnd },
  }))

  const cellClasses = new Uint8Array(cols * rows)
  const deviation = new Float32Array(cols * rows)
  if (partitions.length <= 1 && !source) {
    const instance = MODEL_DEVIATION_CLASSIFY_KERNEL.create(setup)
    try {
      const res = instance.run(jobs)[0].payload
      cellClasses.set(res.cellClasses, 0)
      deviation.set(res.deviation, 0)
      return { cellClasses, deviation }
    } finally {
      instance.dispose?.()
    }
  }

  const results = await runSimulationTiledBatch<ModelDeviationClassifyJob, ModelDeviationClassifyResult>(
    source,
    options.poolOptions,
    { subKernelId: MODEL_DEVIATION_CLASSIFY_KERNEL_ID, subSetup: setup },
    jobs,
  )
  for (let i = 0; i < results.length; i += 1) {
    const r = results[i].payload
    const off = r.rowStart * cols
    cellClasses.set(r.cellClasses, off)
    deviation.set(r.deviation, off)
  }
  return { cellClasses, deviation }
}

// ── Strip-Local Deviation Component Extraction (for Seam Union-Find) ────────

export interface StripDeviationComponent {
  readonly code: number
  readonly cellCount: number
  readonly minCol: number
  readonly maxCol: number
  readonly minRow: number
  readonly maxRow: number
  readonly sumCol: number
  readonly sumRow: number
  readonly maxDeviation: number
  readonly maxCell: number
  readonly minZ: number
  readonly maxZ: number
  readonly votes: readonly (readonly [number, number])[]
  readonly borderVotes: readonly (readonly [number, number])[]
}

export interface ModelDeviationRegionsSetup {
  readonly cols: number
  readonly rows: number
  readonly cellSize: number
  readonly topZ: Float32Array
  readonly target: Float32Array
  readonly cellClasses: Uint8Array
  readonly deviation: Float32Array
  readonly cellOperation: Int32Array
}

export interface ModelDeviationRegionsJob {
  readonly stripIndex: number
  readonly rowStart: number
  readonly rowEnd: number
}

export interface ModelDeviationRegionsResult {
  readonly stripIndex: number
  readonly rowStart: number
  readonly rowEnd: number
  readonly stripLabels: Int32Array
  readonly components: readonly StripDeviationComponent[]
}

function devGougeDepth(
  target: Float32Array,
  topZ: Float32Array,
  cols: number,
  rows: number,
  cellSize: number,
  col: number,
  row: number,
): number {
  const cell = row * cols + col
  const cut = topZ[cell]
  let best = Math.max(0, target[cell] - cut)
  const rings = Math.min(MAX_DEV_NEIGHBOURHOOD, Math.ceil(best / cellSize))
  for (let ring = 1; ring <= rings && ring * cellSize < best; ring += 1) {
    for (let dr = -ring; dr <= ring; dr += 1) {
      const r = row + dr
      if (r < 0 || r >= rows) continue
      const edge = dr === -ring || dr === ring
      for (let dc = -ring; dc <= ring; dc += edge ? 1 : 2 * ring) {
        const c = col + dc
        if (c < 0 || c >= cols) continue
        if (target[r * cols + c] > cut) continue
        const distance = Math.hypot(dc, dr) * cellSize
        if (distance < best) best = distance
      }
    }
  }
  return best
}

export function extractStripDeviationComponents(
  setup: ModelDeviationRegionsSetup,
  rowStart: number,
  rowEnd: number,
): { readonly stripLabels: Int32Array; readonly components: readonly StripDeviationComponent[] } {
  const { cols, rows, cellSize, topZ, target, cellClasses, deviation, cellOperation } = setup
  const stripRows = rowEnd - rowStart + 1
  const stripLabels = new Int32Array(cols * stripRows).fill(-1)
  const components: StripDeviationComponent[] = []
  const stack: number[] = []
  const stripStartCell = rowStart * cols
  const stripEndCell = (rowEnd + 1) * cols

  for (let start = stripStartCell; start < stripEndCell; start += 1) {
    const code = cellClasses[start]
    if (code === DEV_OK) continue
    const startLocal = start - stripStartCell
    if (stripLabels[startLocal] >= 0) continue

    const compId = components.length
    stripLabels[startLocal] = compId
    stack.push(start)

    let cellCount = 0
    let minCol = cols
    let maxCol = -1
    let minRow = rows
    let maxRow = -1
    let sumCol = 0
    let sumRow = 0
    let maxDeviation = -1
    let maxCell = start
    let minZ = Infinity
    let maxZ = -Infinity
    const votes = new Map<number, number>()
    const borderVotes = new Map<number, number>()

    while (stack.length > 0) {
      const cell = stack.pop()!
      const col = cell % cols
      const row = (cell - col) / cols
      cellCount += 1

      const tz = topZ[cell]
      if (Number.isFinite(tz)) {
        if (tz < minZ) minZ = tz
        if (tz > maxZ) maxZ = tz
      }
      const tg = target[cell]
      if (Number.isFinite(tg)) {
        if (tg < minZ) minZ = tg
        if (tg > maxZ) maxZ = tg
      }

      sumCol += col
      sumRow += row
      if (col < minCol) minCol = col
      if (col > maxCol) maxCol = col
      if (row < minRow) minRow = row
      if (row > maxRow) maxRow = row

      const size = code === DEV_GOUGE
        ? devGougeDepth(target, topZ, cols, rows, cellSize, col, row)
        : Math.abs(deviation[cell])
      if (size > maxDeviation || (size === maxDeviation && cell < maxCell)) {
        maxDeviation = size
        maxCell = cell
      }

      const op = cellOperation[cell]
      if (op >= 0) votes.set(op, (votes.get(op) ?? 0) + 1)

      // Check 4-neighbors across full grid for border votes, and within strip for flood fill.
      if (col > 0) {
        const next = cell - 1
        if (cellClasses[next] !== code) {
          const b = cellOperation[next]
          if (b >= 0) borderVotes.set(b, (borderVotes.get(b) ?? 0) + 1)
        } else if (stripLabels[next - stripStartCell] < 0) {
          stripLabels[next - stripStartCell] = compId
          stack.push(next)
        }
      }
      if (col < cols - 1) {
        const next = cell + 1
        if (cellClasses[next] !== code) {
          const b = cellOperation[next]
          if (b >= 0) borderVotes.set(b, (borderVotes.get(b) ?? 0) + 1)
        } else if (stripLabels[next - stripStartCell] < 0) {
          stripLabels[next - stripStartCell] = compId
          stack.push(next)
        }
      }
      if (row > 0) {
        const next = cell - cols
        if (cellClasses[next] !== code) {
          const b = cellOperation[next]
          if (b >= 0) borderVotes.set(b, (borderVotes.get(b) ?? 0) + 1)
        } else if (row - 1 >= rowStart && stripLabels[next - stripStartCell] < 0) {
          stripLabels[next - stripStartCell] = compId
          stack.push(next)
        }
      }
      if (row < rows - 1) {
        const next = cell + cols
        if (cellClasses[next] !== code) {
          const b = cellOperation[next]
          if (b >= 0) borderVotes.set(b, (borderVotes.get(b) ?? 0) + 1)
        } else if (row + 1 <= rowEnd && stripLabels[next - stripStartCell] < 0) {
          stripLabels[next - stripStartCell] = compId
          stack.push(next)
        }
      }
    }

    components.push({
      code,
      cellCount,
      minCol,
      maxCol,
      minRow,
      maxRow,
      sumCol,
      sumRow,
      maxDeviation,
      maxCell,
      minZ,
      maxZ,
      votes: [...votes.entries()],
      borderVotes: [...borderVotes.entries()],
    })
  }

  return { stripLabels, components }
}

export const MODEL_DEVIATION_REGIONS_KERNEL: ComputeKernel<
  ModelDeviationRegionsSetup,
  ModelDeviationRegionsJob,
  ModelDeviationRegionsResult
> = {
  kernelId: MODEL_DEVIATION_REGIONS_KERNEL_ID,

  estimateSetupBytes(setup) {
    return (
      setup.topZ.byteLength
      + setup.target.byteLength
      + setup.cellClasses.byteLength
      + setup.deviation.byteLength
      + setup.cellOperation.byteLength
    )
  },

  resultTransfer(results) {
    return results.map((r) => r.payload.stripLabels.buffer as ArrayBuffer)
  },

  create(setup) {
    return {
      run(jobs) {
        const out: ComputeJobResult<ModelDeviationRegionsResult>[] = []
        for (let i = 0; i < jobs.length; i += 1) {
          const job = jobs[i]
          const p = job.payload
          const extracted = extractStripDeviationComponents(setup, p.rowStart, p.rowEnd)
          out.push({
            jobIndex: job.jobIndex,
            payload: {
              stripIndex: p.stripIndex,
              rowStart: p.rowStart,
              rowEnd: p.rowEnd,
              stripLabels: extracted.stripLabels,
              components: extracted.components,
            },
          })
        }
        return out
      },
    }
  },
}

registerComputeKernel(MODEL_DEVIATION_REGIONS_KERNEL)

export async function extractDeviationStripComponentsAsync(
  setup: ModelDeviationRegionsSetup,
  options: {
    readonly stripCount?: number
    readonly workerSource?: ComputeWorkerSource<unknown, unknown, unknown> | null
    readonly poolOptions?: ComputePoolOptions
  } = {},
): Promise<readonly ModelDeviationRegionsResult[]> {
  const source = options.workerSource !== undefined
    ? options.workerSource
    : defaultSimulationWorkerSource
  const parallelCeiling = source?.availableParallelism
    ? Math.max(1, Math.min(8, source.availableParallelism - 2))
    : 1
  const stripCount = options.stripCount ?? Math.max(1, Math.min(setup.rows, parallelCeiling))
  const partitions = planStripPartitions(setup.cols, setup.rows, 'rows', stripCount, 0)
  const jobs: ComputeJob<ModelDeviationRegionsJob>[] = partitions.map((p, idx) => ({
    jobIndex: idx,
    payload: { stripIndex: p.stripIndex, rowStart: p.intRowStart, rowEnd: p.intRowEnd },
  }))

  if (partitions.length <= 1 && !source) {
    const instance = MODEL_DEVIATION_REGIONS_KERNEL.create(setup)
    try {
      return instance.run(jobs).map((r) => r.payload)
    } finally {
      instance.dispose?.()
    }
  }

  const results = await runSimulationTiledBatch<ModelDeviationRegionsJob, ModelDeviationRegionsResult>(
    source,
    options.poolOptions,
    { subKernelId: MODEL_DEVIATION_REGIONS_KERNEL_ID, subSetup: setup },
    jobs,
  )
  return results.map((r) => r.payload)
}

export type SimulationTiledSubKernelId =
  | typeof TILED_REPLAY_KERNEL_ID
  | typeof MODEL_TARGET_STRIP_KERNEL_ID
  | typeof MODEL_DEVIATION_CLASSIFY_KERNEL_ID
  | typeof MODEL_DEVIATION_REGIONS_KERNEL_ID

export type SimulationTiledSetup =
  | { readonly subKernelId: typeof TILED_REPLAY_KERNEL_ID; readonly subSetup: ReplayStripSetup }
  | { readonly subKernelId: typeof MODEL_TARGET_STRIP_KERNEL_ID; readonly subSetup: ModelTargetStripSetup }
  | { readonly subKernelId: typeof MODEL_DEVIATION_CLASSIFY_KERNEL_ID; readonly subSetup: ModelDeviationClassifySetup }
  | { readonly subKernelId: typeof MODEL_DEVIATION_REGIONS_KERNEL_ID; readonly subSetup: ModelDeviationRegionsSetup }

export type SimulationTiledJob =
  | ReplayStripJob
  | ModelTargetStripJob
  | ModelDeviationClassifyJob
  | ModelDeviationRegionsJob

export type SimulationTiledResult =
  | ReplayStripResult
  | ModelTargetStripResult
  | ModelDeviationClassifyResult
  | ModelDeviationRegionsResult

function resolveTiledSubKernel(
  subKernelId: SimulationTiledSubKernelId,
): ComputeKernel<SimulationTiledSetup['subSetup'], SimulationTiledJob, SimulationTiledResult> {
  switch (subKernelId) {
    case TILED_REPLAY_KERNEL_ID:
      return REPLAY_STRIP_KERNEL as unknown as ComputeKernel<
        SimulationTiledSetup['subSetup'],
        SimulationTiledJob,
        SimulationTiledResult
      >
    case MODEL_TARGET_STRIP_KERNEL_ID:
      return MODEL_TARGET_STRIP_KERNEL as unknown as ComputeKernel<
        SimulationTiledSetup['subSetup'],
        SimulationTiledJob,
        SimulationTiledResult
      >
    case MODEL_DEVIATION_CLASSIFY_KERNEL_ID:
      return MODEL_DEVIATION_CLASSIFY_KERNEL as unknown as ComputeKernel<
        SimulationTiledSetup['subSetup'],
        SimulationTiledJob,
        SimulationTiledResult
      >
    case MODEL_DEVIATION_REGIONS_KERNEL_ID:
      return MODEL_DEVIATION_REGIONS_KERNEL as unknown as ComputeKernel<
        SimulationTiledSetup['subSetup'],
        SimulationTiledJob,
        SimulationTiledResult
      >
  }
}

export const SIMULATION_TILED_MULTIPLEX_KERNEL: ComputeKernel<
  SimulationTiledSetup,
  SimulationTiledJob,
  SimulationTiledResult
> = {
  kernelId: SIMULATION_TILED_KERNEL_ID,

  estimateSetupBytes(setup) {
    const sub = resolveTiledSubKernel(setup.subKernelId)
    return sub.estimateSetupBytes ? sub.estimateSetupBytes(setup.subSetup) : estimateSetupBytes(setup.subSetup)
  },

  estimatePerWorkerBytes(setup) {
    const sub = resolveTiledSubKernel(setup.subKernelId)
    if (sub.estimatePerWorkerBytes) return sub.estimatePerWorkerBytes(setup.subSetup)
    return sub.estimateSetupBytes ? sub.estimateSetupBytes(setup.subSetup) : estimateSetupBytes(setup.subSetup)
  },

  resultTransfer(results) {
    if (results.length === 0) return []
    const sample = results[0].payload
    if ('interiorTopZ' in sample && REPLAY_STRIP_KERNEL.resultTransfer) {
      return REPLAY_STRIP_KERNEL.resultTransfer(results as readonly ComputeJobResult<ReplayStripResult>[])
    }
    if ('heights' in sample && MODEL_TARGET_STRIP_KERNEL.resultTransfer) {
      return MODEL_TARGET_STRIP_KERNEL.resultTransfer(results as readonly ComputeJobResult<ModelTargetStripResult>[])
    }
    if ('cellClasses' in sample && MODEL_DEVIATION_CLASSIFY_KERNEL.resultTransfer) {
      return MODEL_DEVIATION_CLASSIFY_KERNEL.resultTransfer(results as readonly ComputeJobResult<ModelDeviationClassifyResult>[])
    }
    if ('stripLabels' in sample && MODEL_DEVIATION_REGIONS_KERNEL.resultTransfer) {
      return MODEL_DEVIATION_REGIONS_KERNEL.resultTransfer(results as readonly ComputeJobResult<ModelDeviationRegionsResult>[])
    }
    return collectTransferables(results)
  },

  create(setup) {
    const sub = resolveTiledSubKernel(setup.subKernelId)
    return sub.create(setup.subSetup)
  },
}

registerComputeKernel(SIMULATION_TILED_MULTIPLEX_KERNEL)

function getOrCreateSimulationPool(
  source: GenericComputeWorkerSource,
  poolOptions?: ComputePoolOptions,
): ComputePool<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult> {
  let byOptions = simulationPoolCache.get(source)
  if (byOptions === undefined) {
    byOptions = new Map<string, GenericComputePool>()
    simulationPoolCache.set(source, byOptions)
  }
  const key = poolOptionsCacheKey(poolOptions)
  let pool = byOptions.get(key)
  if (pool === undefined) {
    pool = createComputePool(
      SIMULATION_TILED_MULTIPLEX_KERNEL,
      source as ComputeWorkerSource<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult>,
      poolOptions,
    ) as GenericComputePool
    byOptions.set(key, pool)
    activeSimulationPools.add(pool)
    poolToSource.set(pool, { source, key })
  }
  return pool as ComputePool<SimulationTiledSetup, SimulationTiledJob, SimulationTiledResult>
}

async function runSimulationTiledBatch<TJob extends SimulationTiledJob, TResult extends SimulationTiledResult>(
  source: GenericComputeWorkerSource | null,
  poolOptions: ComputePoolOptions | undefined,
  subSetup: SimulationTiledSetup,
  jobs: readonly ComputeJob<TJob>[],
): Promise<readonly ComputeJobResult<TResult>[]> {
  if (source === null) {
    const serialPool = createComputePool(
      SIMULATION_TILED_MULTIPLEX_KERNEL,
      null,
      poolOptions,
    )
    try {
      const results = await serialPool.runBatch(jobs, { setup: subSetup })
      return results as readonly ComputeJobResult<TResult>[]
    } finally {
      await serialPool.dispose()
    }
  }
  const pool = getOrCreateSimulationPool(source, poolOptions)
  totalInFlightBatches += 1
  poolInFlightBatches.set(pool, (poolInFlightBatches.get(pool) ?? 0) + 1)
  try {
    const results = await pool.runBatch(jobs, { setup: subSetup })
    return results as readonly ComputeJobResult<TResult>[]
  } finally {
    const remaining = Math.max(0, (poolInFlightBatches.get(pool) ?? 1) - 1)
    poolInFlightBatches.set(pool, remaining)
    totalInFlightBatches = Math.max(0, totalInFlightBatches - 1)
  }
}

export function planRecommendedStripCount(
  axisLength: number,
  workerSource?: ComputeWorkerSource<unknown, unknown, unknown> | null,
): number {
  const plan = planComputePool({
    jobCount: axisLength,
    availableParallelism: workerSource?.availableParallelism ?? null,
    perWorkerBytes: 0,
  })
  return plan.workers
}
