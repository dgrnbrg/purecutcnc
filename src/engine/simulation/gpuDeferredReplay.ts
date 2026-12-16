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
 * GPU-deferred simulation result builder and lazy CPU materializer.
 *
 * When WebGL2 GPU heightfield simulation is active and eligible, `useSimulationModel`
 * skips redundant CPU `tiledSimulateReplayItemsAsync` / `replayItemsIntoGrid`
 * execution and instead populates only the virgin `SimulationGrid` spec (deferring
 * `topZ`/`winners`/`edgeCrossings` CPU allocations), `moveTable`, and (for flat
 * blocks) `tileArena`.
 *
 * If the viewport later falls back to CPU rendering or playback (ineligibility,
 * WebGL context loss, or profiled-cutter playback on an Op 2+ deferred base),
 * `materializeGpuDeferredGrid` allocates the deferred CPU buffers on demand and
 * replays the stored items lazily and idempotently without duplicating or losing
 * `moveTable` entries (so `webglcontextrestored` recovers GPU replay cleanly).
 */

import type { Project } from '../../types/project'
import { EDGE_CROSSING_STRIDE } from './edgeCrossings'
import { evaluateGpuSimulationEligibility } from './gpuReplay'
import { createSimulationGrid, resolveSimulationGridSpec } from './grid'
import {
  MOVE_TABLE_MAX_TOOLS,
  WINNER_NONE,
  WINNER_UNKNOWN,
  appendMoveTableEntry,
  createMoveTable,
  moveTableToolSlot,
  reserveMoveTable,
  sameMoveTableTool,
  type MoveTableTool,
} from './moveTable'
import { replayItemsIntoGrid } from './replay'
import { createTileSegmentArena } from './tileSegmentArena'
import { computeSimulationStats, moveIsMaterialRemoving } from './tiledReplay'
import { MOVE_TABLE_MAX_MOVES } from './winnerShader'
import type {
  SimulationBuildOptions,
  SimulationGrid,
  SimulationReplayItem,
  SimulationResult,
  SimulationStats,
} from './types'

interface GpuDeferredMeta {
  readonly items: readonly SimulationReplayItem[]
  readonly isFlatBlock: boolean
  materialized: boolean
  stats?: SimulationStats
}

const deferredMeta = new WeakMap<SimulationGrid, GpuDeferredMeta>()

function collectEligibleMoveSummary(
  items: readonly SimulationReplayItem[],
): { moveCount: number; tools: MoveTableTool[] } | null {
  let moveCount = 0
  const tools: MoveTableTool[] = []

  for (let i = 0; i < items.length; i += 1) {
    const item = items[i]
    if (item.toolType === 'bowl_tray' || item.toolType === 'point_roundover') {
      return null
    }
    if (!tools.some((entry) => sameMoveTableTool(entry, item))) {
      tools.push({
        toolType: item.toolType,
        toolRadius: item.toolRadius,
        vBitAngle: item.vBitAngle,
        ...(item.taperedBall ? { taperedBall: item.taperedBall } : {}),
      })
      if (tools.length > MOVE_TABLE_MAX_TOOLS) {
        return null
      }
    }
    const moves = item.toolpath.moves
    for (let m = 0; m < moves.length; m += 1) {
      if (moveIsMaterialRemoving(moves[m])) {
        moveCount += 1
        if (moveCount > MOVE_TABLE_MAX_MOVES) {
          return null
        }
      }
    }
  }

  return moveCount > 0 ? { moveCount, tools } : null
}

/**
 * Determine whether `items` + `options` can execute directly via WebGL2 GPU
 * heightfield replay on `gl`, skipping CPU heightfield simulation.
 */
export function canDeferSimulationToGpu(
  gl: WebGL2RenderingContext | null | undefined,
  project: Project,
  items: readonly SimulationReplayItem[],
  options: SimulationBuildOptions = {},
): boolean {
  return countEligibleGpuDeferredMoves(gl, project, items, options) !== null
}

function countEligibleGpuDeferredMoves(
  gl: WebGL2RenderingContext | null | undefined,
  project: Project,
  items: readonly SimulationReplayItem[],
  options: SimulationBuildOptions = {},
): number | null {
  if (!gl || items.length === 0) return null
  if (options.wrap !== undefined || options.squareBar !== undefined) return null
  if (Boolean(project.stock.sourceFeatureId) && !options.flatRoundBar) return null

  const summary = collectEligibleMoveSummary(items)
  if (!summary) return null

  const spec = resolveSimulationGridSpec(project, options)
  const specProbe: Pick<SimulationGrid, 'cols' | 'rows' | 'wrap' | 'profiledCutterReplay' | 'moveTable'> = {
    cols: spec.cols,
    rows: spec.rows,
    wrap: undefined,
    profiledCutterReplay: undefined,
    moveTable: undefined,
  }

  const eligible = evaluateGpuSimulationEligibility(gl, specProbe, {
    moveCount: summary.moveCount,
    toolCount: summary.tools.length,
    tools: summary.tools,
    flatRoundBar: options.flatRoundBar,
  }).eligible
  return eligible ? summary.moveCount : null
}

export function tryBuildGpuDeferredSimulationResult(
  gl: WebGL2RenderingContext | null | undefined,
  project: Project,
  items: readonly SimulationReplayItem[],
  options: SimulationBuildOptions = {},
): SimulationResult | null {
  const moveCount = countEligibleGpuDeferredMoves(gl, project, items, options)
  if (moveCount === null) return null
  return buildGpuDeferredSimulationResult(project, items, options, moveCount)
}


/**
 * Returns true when `grid` was built by `buildGpuDeferredSimulationResult`
 * and has not yet been materialized on the CPU.
 */
export function isGpuDeferredGrid(grid: SimulationGrid): boolean {
  const meta = deferredMeta.get(grid)
  return meta !== undefined && !meta.materialized
}

/**
 * Build a GPU-deferred `SimulationResult` carrying the deferred `SimulationGrid`
 * (`topZ` empty, `initialTopZ` populated for `flatRoundBar`), populated
 * `moveTable`, and (for flat blocks) `tileArena`, without allocating or running
 * CPU move cutting over `grid.topZ`.
 */
export function buildGpuDeferredSimulationResult(
  project: Project,
  items: readonly SimulationReplayItem[],
  options: SimulationBuildOptions = {},
  precountedMoveCount?: number,
): SimulationResult {
  const grid = createSimulationGrid(project, { ...options, deferCpuBuffers: true })
  let cuttingMoveCount = precountedMoveCount ?? 0
  if (precountedMoveCount === undefined) {
    for (let i = 0; i < items.length; i += 1) {
      const moves = items[i].toolpath.moves
      for (let m = 0; m < moves.length; m += 1) {
        if (moveIsMaterialRemoving(moves[m])) {
          cuttingMoveCount += 1
        }
      }
    }
  }

  const moveTable = grid.moveTable ?? createMoveTable(cuttingMoveCount)
  if (grid.moveTable) {
    reserveMoveTable(moveTable, cuttingMoveCount)
  }
  grid.moveTable = moveTable

  const isFlatBlock = !options.wrap && !options.squareBar && !options.flatRoundBar
  const tileArena = isFlatBlock ? (grid.tileArena ?? createTileSegmentArena(grid, moveTable)) : undefined
  if (tileArena) {
    grid.tileArena = tileArena
  }

  for (let i = 0; i < items.length; i += 1) {
    const item = items[i]
    const slot = moveTableToolSlot(moveTable, item)
    if (slot < 0) continue
    const moves = item.toolpath.moves
    for (let m = 0; m < moves.length; m += 1) {
      const move = moves[m]
      if (!moveIsMaterialRemoving(move)) continue
      const moveIdx = appendMoveTableEntry(moveTable, move, slot)
      if (tileArena) {
        tileArena.appendMove(moveIdx, item.bowlTray, move)
      }
    }
  }

  let virginMinTopZ = grid.stockTopZ
  if (grid.initialTopZ) {
    const baseline = grid.initialTopZ
    for (let i = 0; i < baseline.length; i += 1) {
      if (baseline[i] < virginMinTopZ) virginMinTopZ = baseline[i]
    }
  }

  deferredMeta.set(grid, { items, isFlatBlock, materialized: false })
  return {
    grid,
    stats: {
      removedCellCount: 0,
      minTopZ: virginMinTopZ,
      maxRemovedDepth: 0,
      processedMoveCount: moveTable.count,
    },
    warnings: [],
  }
}

export function ensureMaterializedCpuGrid(grid: SimulationGrid): SimulationStats | null {
  if (isGpuDeferredGrid(grid) || grid.topZ.length === 0) {
    return materializeGpuDeferredGrid(grid)
  }
  return null
}

/**
 * Lazily materialize a GPU-deferred `SimulationGrid` on the CPU if it has not
 * yet been materialized. Allocates deferred CPU buffers (`topZ`, `winners`,
 * `edgeCrossings`) on demand and preserves `grid.moveTable` so subsequent
 * `webglcontextrestored` events recover GPU replay cleanly. Returns `null` for
 * grids not created by `buildGpuDeferredSimulationResult`.
 */
export function materializeGpuDeferredGrid(grid: SimulationGrid): SimulationStats | null {
  const meta = deferredMeta.get(grid)
  if (!meta) return null
  if (meta.materialized && meta.stats) {
    return meta.stats
  }

  const cellCount = grid.cols * grid.rows
  if (grid.topZ.length !== cellCount) {
    const topZ = new Float32Array(cellCount)
    if (grid.initialTopZ && grid.initialTopZ.length === cellCount) {
      topZ.set(grid.initialTopZ)
    } else {
      topZ.fill(grid.stockTopZ)
    }
    grid.topZ = topZ
  }
  if (!grid.edgeCrossings && !grid.wrap) {
    grid.edgeCrossings = new Uint8Array(cellCount * EDGE_CROSSING_STRIDE)
  }
  if (meta.isFlatBlock && !grid.winners) {
    const winners = new Uint32Array(cellCount).fill(WINNER_NONE)
    for (let i = 0; i < cellCount; i += 1) {
      if (grid.topZ[i] <= grid.stockBottomZ) {
        winners[i] = WINNER_UNKNOWN
      }
    }
    grid.winners = winners
  }

  if (grid.moveTable) {
    grid.moveTable.count = 0
    grid.moveTable.tools.length = 0
  }
  grid.tileArena = undefined

  const { processedMoveCount } = replayItemsIntoGrid(grid, meta.items)
  const stats = computeSimulationStats(grid, processedMoveCount)
  meta.stats = stats
  meta.materialized = true
  return stats
}
