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
 * Neutral flat/wrapped simulation move & packed-stream window orchestrator
 * dispatching to `applyMoveKernel` (`replayKernel.ts`) and
 * `applyWrappedMoveKernel` (`wrappedReplayKernel.ts`).
 */

import type { BowlTrayGeometry } from '../../bowlTrayGeometry'
import type { TaperedBallProfile } from '../../taperedBallGeometry'
import type { ToolpathMove } from '../toolpaths/types'
import type { EdgeCrossingWindow } from './edgeCrossings'
import {
  CrossingFinalizer,
  DEFERRING_CROSSINGS,
  applyMoveKernel,
  unpackMoveCoords,
  type ApplyMoveResult,
  type PackedReplayMoveStream,
  type ReplayWindowBounds,
} from './replayKernel'
import { applyWrappedMoveKernel } from './wrappedReplayKernel'
import type { SimulationGrid, SimulationReplayItem } from './types'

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
  cacheSweepSchedule = true,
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
    return applyWrappedMoveKernel(
      grid, move, toolRadius, toolType, vBitAngle, sweep, elapsed, stripWin, cacheSweepSchedule,
    )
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
  const scratchMove: ToolpathMove = { kind: 'cut', from: { x: 0, y: 0, z: 0 }, to: { x: 0, y: 0, z: 0 } }

  DEFERRING_CROSSINGS.add(grid)
  try {
    for (let i = 0; i < moveIndices.length; i += 1) {
      const m = moveIndices[i]
      const tool = tools[toolSlots[m]]
      const winnerIdx = winnerIndices[m]
      const winnerIndex = winnerIdx >= 0 ? winnerIdx : undefined
      if (itemIndices !== undefined) stripWin.itemIndex = itemIndices[m]
      unpackMoveCoords(coords, m, scratchMove)
      applyMoveWithWindow(
        grid, scratchMove, tool.toolRadius, tool.toolType, tool.vBitAngle,
        scratchMove, 1, winnerIndex, tool.bowlTray, tool.taperedBall, stripWin, false,
      )
    }
  } finally {
    DEFERRING_CROSSINGS.delete(grid)
  }

  if (grid.edgeCrossings && crossingWindow) {
    const finalizer = new CrossingFinalizer(grid, grid.edgeCrossings, crossingWindow)
    for (let i = 0; i < moveIndices.length; i += 1) {
      const m = moveIndices[i]
      const tool = tools[toolSlots[m]]
      unpackMoveCoords(coords, m, scratchMove)
      finalizer.move(scratchMove, tool.toolRadius, tool.toolType, tool.vBitAngle, tool.bowlTray, tool.taperedBall)
    }
  }
}
