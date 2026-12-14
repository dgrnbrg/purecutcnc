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
 * Wrapped (rotary around / square blank) heightfield simulation cut kernel
 * and ramp sweep schedule cache (#1016, #1048, #1111).
 */

import type { BowlTrayGeometry } from '../../bowlTrayGeometry'
import type { TaperedBallProfile } from '../../taperedBallGeometry'
import type { ToolpathMove } from '../toolpaths/types'
import { cutterRayIntervalInPlace } from './tools'
import {
  CrossingFinalizer,
  DEFERRING_CROSSINGS,
  applyMoveKernel,
  type ApplyMoveResult,
  type PackedReplayMoveStream,
  type ReplayWindowBounds,
} from './replayKernel'
import type { EdgeCrossingWindow } from './edgeCrossings'
import type { SimulationGrid, SimulationReplayItem } from './types'

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value))
}

function pointToCellRange(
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

/**
 * The widest sheet-space angle any cell this move can lower may sit at (issue
 * #1016 C2-F8, F8b).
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

  if (tipMin <= 0) {
    if (tipFloor <= 0) return Math.PI / 2
    return tipFloor <= toolRadius ? Math.PI / 2 : Math.asin(toolRadius / tipFloor)
  }
  if (tipFloor * tipFloor >= tipMin * tipMin + toolRadius * toolRadius) {
    return Math.asin(toolRadius / tipFloor)
  }
  return Math.atan(toolRadius / tipMin)
}

function fixedPointTop(
  lo: readonly number[],
  hi: readonly number[],
  count: number,
  top: number,
  stockBottomZ: number,
): number {
  if (count === 0) return top
  let nextTop = top
  if (count === 1) {
    if (nextTop <= hi[0]) {
      const candidate = lo[0] > stockBottomZ ? lo[0] : stockBottomZ
      if (candidate < nextTop - 1e-9) nextTop = candidate
    }
    return nextTop
  }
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
  if (top <= toolCenterZ) return false
  const alongOffset = alongCell - (alongFrom + alongDelta * t)
  if (alongOffset > toolRadius || alongOffset < -toolRadius) return false
  const angle = (acrossCell - (acrossFrom + imageShift + acrossDelta * t)) * invFrameRadius
  const absAngle = angle < 0 ? -angle : angle
  if (absAngle >= Math.PI / 2) return false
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
    if (top <= loLower) return false
  }
  const interval = cutterRayIntervalInPlace(toolType, toolRadius, toolCenterZ, vBitAngle, alongOffset, angle)
  if (interval === null) return false
  wrappedRayScratch.lo = interval.lo
  wrappedRayScratch.hi = interval.hi
  return true
}

/** Whether a move needs the swept ramp path (issue #1048 review). */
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

/** The fraction of a source move between adjacent ramp sweep poses. */
export function wrappedSweepStep(
  grid: SimulationGrid,
  sweep: ToolpathMove,
  toolRadius: number,
): number {
  if (!wrappedNeedsSweep(grid, sweep, toolRadius)) return 0
  const pathLength = Math.hypot(sweep.to.x - sweep.from.x, sweep.to.y - sweep.from.y)
  const dz = sweep.to.z - sweep.from.z
  const step = (grid.cellSize * 0.5) / (Math.abs(dz) / pathLength)
  return step / pathLength
}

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

interface SweepSchedule {
  cellSize: number
  toolRadius: number
  fractions: readonly number[]
}

const EMPTY_SCHEDULE: readonly number[] = []
const sweepSchedules = new WeakMap<ToolpathMove, SweepSchedule[]>()

export interface SweepScheduleDerivation {
  move: ToolpathMove
  cellSize: number
  toolRadius: number
  sampleCount: number
}

export type SweepScheduleObserver = (derivation: SweepScheduleDerivation) => void

let sweepScheduleObserver: SweepScheduleObserver | null = null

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
 * The wrapped (Around) cut kernel (issues #1016 C2-F8 and F8b).
 */
export function applyWrappedMoveKernel(
  grid: SimulationGrid,
  move: ToolpathMove,
  toolRadius: number,
  toolType: SimulationReplayItem['toolType'],
  vBitAngle: number | null,
  sweep: ToolpathMove,
  elapsed: number,
  stripWin?: ReplayWindowBounds,
): ApplyMoveResult {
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
  const stationaryZ = Math.min(move.from.z, move.to.z)

  const alongAxis = acrossIsX ? 'y' as const : 'x' as const
  const acrossAxis = acrossIsX ? 'x' as const : 'y' as const
  const alongFrom = acrossIsX ? sweepY : sweepX
  const alongDelta = acrossIsX ? sweepDy : sweepDx
  const acrossFrom = acrossIsX ? sweepX : sweepY
  const acrossDelta = acrossIsX ? sweepDx : sweepDy

  const tipMin = Math.min(sweep.from.z, sweep.to.z)
  const tipFloor = Math.max(grid.stockBottomZ, tipMin)
  const acrossReach = wrappedAcrossReachAngle(toolType, toolRadius, tipMin, tipFloor, vBitAngle) * frameRadius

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

  const partial = elapsed < 1
  const reached = partial ? (elapsed > 0 ? elapsed : 0) : 1
  const capRedundant = sweepDz === 0
    && acrossDelta === 0
    && (toolType === 'flat_endmill' || toolType === 'drill')

  const schedule = sweepScheduleFor(grid, sweep, toolRadius)
  const fractions = schedule.fractions
  const ramp = fractions.length > 0
  const rampPrefixLength = ramp && reached < 1
    ? sampleUpperBound(fractions, reached)
    : fractions.length

  const reachedLo = [0, 0, 0]
  const reachedHi = [0, 0, 0]
  const capLo = [0, 0, 0]
  const capHi = [0, 0, 0]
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
          let poseCount = 0
          cellSerial += 1
          const serial = cellSerial

          for (let image = 0; image < imageCount; image += 1) {
            let t = 0
            if (!sweepStationary) {
              t = clamp(tBase - shifts[image] * acrossDelta * invSweepLengthSq, 0, 1)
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

          let alongMin: number
          if (alongDelta !== 0) {
            const tAlong = clamp((alongCell - alongFrom) / alongDelta, 0, 1)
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
              const candidate = poseCount > 0
                ? fixedPointTop(poseLo, poseHi, poseCount, top, stockBottomZ)
                : nextTop
              if (candidate >= nextTop - 1e-9) break
              nextTop = candidate
              continue
            }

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
          let reachedCount = 0
          let anyFuture = false
          for (let image = 0; image < imageCount; image += 1) {
            const imageShift = shifts[image]
            let t = 0
            if (!sweepStationary) {
              t = clamp(tBase - imageShift * acrossDelta * invSweepLengthSq, 0, 1)
            }
            const future = partial && t > reached
            if (future) anyFuture = true
            const poseT = future ? reached : t
            const toolCenterZ = sweepStationary ? stationaryZ : sweepZ0 + sweepDz * poseT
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
                      reachedLo[reachedCount] = interval.lo
                      reachedHi[reachedCount] = interval.hi
                      reachedCount += 1
                    }
                  }
                }
              }
            }
          }
          if (reachedCount === 0) continue
          if (reachedCount === 1) {
            if (top <= reachedHi[0]) {
              const candidate = reachedLo[0] > stockBottomZ ? reachedLo[0] : stockBottomZ
              if (candidate < top - 1e-9) nextTop = candidate
            }
          } else {
            nextTop = fixedPointTop(reachedLo, reachedHi, reachedCount, top, stockBottomZ)
          }
          if (!capRedundant && anyFuture && nextTop < top - 1e-9) {
            let capCount = 0
            for (let image = 0; image < imageCount; image += 1) {
              const imageShift = shifts[image]
              let t = 0
              if (!sweepStationary) {
                t = clamp(tBase - imageShift * acrossDelta * invSweepLengthSq, 0, 1)
              }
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

export function applyMoveWithWindow(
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
  if (grid.wrap && toolType !== 'plasma') {
    return applyWrappedMoveKernel(grid, move, toolRadius, toolType, vBitAngle, sweep, elapsed, stripWin)
  }

  const result = applyMoveKernel(grid, move, toolRadius, toolType, vBitAngle, winnerIndex, bowlTray, taperedBall, stripWin)
  if (!grid.wrap) return result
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
  const scratchMove: ToolpathMove = { kind: 'cut', from: { x: 0, y: 0, z: 0 }, to: { x: 0, y: 0, z: 0 } }

  DEFERRING_CROSSINGS.add(grid)
  try {
    for (let i = 0; i < moveIndices.length; i += 1) {
      const m = moveIndices[i]
      const co = m * 6
      const tool = tools[toolSlots[m]]
      const winnerIdx = winnerIndices[m]
      const winnerIndex = winnerIdx >= 0 ? winnerIdx : undefined
      if (itemIndices !== undefined) stripWin.itemIndex = itemIndices[m]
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
