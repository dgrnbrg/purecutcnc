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

import type { BowlTrayGeometry } from '../../bowlTrayGeometry'
import { taperedBallGeometry } from '../../taperedBallGeometry'
import { findOperationTool } from '../../toolPolicy'
import { convertLength } from '../../utils/units'
import type { Operation, Project } from '../../types/project'
import type { ToolpathWarning } from '../toolpaths/warningCodes'
import { normalizeToolForProject } from '../toolpaths/geometry'
import type { ToolpathMove, ToolpathResult } from '../toolpaths/types'
import { createSimulationGrid } from './grid'
import { appendMoveTableEntry, moveTableToolSlot, reserveMoveTable } from './moveTable'
import { createTileSegmentArena } from './tileSegmentArena'
import {
  CrossingFinalizer,
  DEFERRING_CROSSINGS,
  applyMoveToGrid,
  computeSimulationStats,
  moveIsMaterialRemoving,
} from './tiledReplay'
import type { SimulationBuildOptions, SimulationGrid, SimulationReplayItem, SimulationResult } from './types'

export {
  applyMoveToGrid,
  computeSimulationStats,
  moveIsMaterialRemoving,
  replayMoveStreamOnWindow,
  setSweepScheduleObserver,
  wrappedAcrossReachAngle,
  wrappedNeedsSweep,
  wrappedSweepSampleFractions,
  wrappedSweepStep,
  type ApplyMoveResult,
  type PackedReplayMoveStream,
  type PackedReplayTool,
  type ReplayWindowBounds,
  type SweepScheduleDerivation,
  type SweepScheduleObserver,
} from './tiledReplay'

/**
 * A static replay: every item's moves into the grid, then the edge crossings of
 * the final outline (`CrossingFinalizer`). What `simulateOperationHeightfield`
 * and `simulateReplayItemsHeightfield` run; exported for the tests.
 */
export function replayItemsIntoGrid(
  grid: SimulationGrid,
  items: readonly SimulationReplayItem[],
): { processedMoveCount: number; warnings: ToolpathWarning[] } {
  const warnings: ToolpathWarning[] = []
  let processedMoveCount = 0
  reserveReplayMoves(grid, items)
  ensureTileArena(grid)
  DEFERRING_CROSSINGS.add(grid)
  try {
    for (const item of items) {
      const replay = replayItemIntoGrid(grid, item)
      processedMoveCount += replay.processedMoveCount
      warnings.push(...replay.warnings)
    }
  } finally {
    DEFERRING_CROSSINGS.delete(grid)
  }
  finalizeEdgeCrossings(grid, items)
  return { processedMoveCount, warnings }
}

/**
 * Work out the edge crossings of the grid's final outline from `items` — every
 * item that cut it. `replayItemsIntoGrid` does this for its own items; a caller
 * that replays a run in several calls (the Verify view's per-operation
 * attribution, issue #1269) runs it once more over the whole run, or the walls
 * an earlier call cut keep no crossings.
 */
export function finalizeEdgeCrossings(grid: SimulationGrid, items: readonly SimulationReplayItem[]): void {
  if (!grid.edgeCrossings) return
  const finalizer = new CrossingFinalizer(grid, grid.edgeCrossings)
  for (const item of items) {
    for (const move of item.toolpath.moves) {
      if (moveIsMaterialRemoving(move)) finalizer.move(move, item.toolRadius, item.toolType, item.vBitAngle, item.bowlTray, item.taperedBall)
    }
  }
}

/** Size the grid's move table for a whole replay at once. */
function reserveReplayMoves(grid: SimulationGrid, items: readonly SimulationReplayItem[]): void {
  if (!grid.moveTable) return
  let count = 0
  for (const item of items) for (const move of item.toolpath.moves) if (moveIsMaterialRemoving(move)) count += 1
  reserveMoveTable(grid.moveTable, count)
}

/**
 * The move-table slot of a replay item's cutter, or -1 when the grid records
 * no winners (or the table has no slot left, which leaves its cells unknown).
 */
function replayToolSlot(grid: SimulationGrid, item: SimulationReplayItem): number {
  return grid.moveTable ? moveTableToolSlot(grid.moveTable, item) : -1
}

/** Ensure a flat block grid with `moveTable` carries its coarse-tile arena. */
function ensureTileArena(grid: SimulationGrid): void {
  if (!grid.moveTable || grid.tileArena) return
  grid.tileArena = createTileSegmentArena(grid, grid.moveTable)
}

/** Add a replayed move to the grid's table: its winner index, or undefined. */
function replayWinnerIndex(grid: SimulationGrid, slot: number, move: ToolpathMove, bowlTray?: BowlTrayGeometry): number | undefined {
  if (slot < 0 || !grid.moveTable) return undefined
  const index = appendMoveTableEntry(grid.moveTable, move, slot)
  if (grid.tileArena) {
    grid.tileArena.appendMove(index, bowlTray, move)
  }
  return index
}

function replayItemIntoGrid(grid: SimulationGrid, item: SimulationReplayItem): { processedMoveCount: number; warnings: ToolpathWarning[] } {
  const warnings: ToolpathWarning[] = []
  let processedMoveCount = 0
  const slot = replayToolSlot(grid, item)
  for (const move of item.toolpath.moves) {
    if (!moveIsMaterialRemoving(move)) {
      continue
    }

    applyMoveToGrid(grid, move, item.toolRadius, item.toolType, item.vBitAngle, move, 1, replayWinnerIndex(grid, slot, move, item.bowlTray), item.bowlTray, item.taperedBall)
    processedMoveCount += 1
  }

  return { processedMoveCount, warnings }
}

export function simulateReplayItemsHeightfield(
  project: Project,
  items: SimulationReplayItem[],
  options: SimulationBuildOptions = {},
): SimulationResult {
  const grid = createSimulationGrid(project, options)
  const { processedMoveCount, warnings } = replayItemsIntoGrid(grid, items)

  return {
    grid,
    stats: computeSimulationStats(grid, processedMoveCount),
    warnings,
  }
}

export function simulateOperationHeightfield(
  project: Project,
  operation: Operation,
  toolpath: ToolpathResult,
  options: SimulationBuildOptions = {},
): SimulationResult {
  const grid = createSimulationGrid(project, options)
  const warnings: ToolpathWarning[] = []
  const toolRecord = findOperationTool(project, operation)

  if (!toolRecord) {
    warnings.push({ code: 'replayNoTool' })
    return { grid, stats: computeSimulationStats(grid, 0), warnings }
  }

  const tool = normalizeToolForProject(toolRecord, project)
  const replay = replayItemsIntoGrid(grid, [replayItemFor(operation, toolRecord, tool, toolpath)])
  warnings.push(...replay.warnings)

  return {
    grid,
    stats: computeSimulationStats(grid, replay.processedMoveCount),
    warnings,
  }
}

/** The replay item one operation's selected cut describes. */
function replayItemFor(
  operation: Operation,
  toolRecord: NonNullable<ReturnType<typeof findOperationTool>>,
  tool: ReturnType<typeof normalizeToolForProject>,
  toolpath: ToolpathResult,
): SimulationReplayItem {
  const scale = toolRecord.units === tool.units ? 1 : convertLength(1, toolRecord.units, tool.units)
  const taperedBall = toolRecord.type === 'tapered_ball_endmill'
    ? taperedBallGeometry({
        diameter: tool.diameter,
        tipRadius: toolRecord.tipRadius !== undefined ? toolRecord.tipRadius * scale : undefined,
        taperAngle: toolRecord.taperAngle,
        cuttingLength: toolRecord.cuttingLength !== undefined ? toolRecord.cuttingLength * scale : undefined,
      }) ?? undefined
    : undefined
  return {
    operationId: operation.id,
    operationName: operation.name,
    toolRef: toolRecord.id,
    toolType: toolRecord.type,
    toolRadius: tool.radius,
    vBitAngle: tool.vBitAngle,
    ...(tool.bowlTray ? { bowlTray: tool.bowlTray } : {}),
    ...(taperedBall ? { taperedBall } : {}),
    toolpath,
  }
}

/**
 * How the async simulation entry points keep a heavy build off the render and
 * playback paths (issue #1112 review P1). `yieldToPaint` defaults to a
 * macrotask, which lets the browser paint between slices; `sliceMs` is the
 * synchronous budget between yields.
 */
export interface SimulationChunkOptions {
  signal?: AbortSignal
  yieldToPaint?: () => Promise<void>
  sliceMs?: number
}

const DEFAULT_SLICE_MS = 16

function yieldMacrotask(): Promise<void> {
  return new Promise((resolve) => { setTimeout(resolve, 0) })
}

interface ChunkedReplay {
  processedMoveCount: number
  warnings: ToolpathWarning[]
}

/**
 * Replay items in synchronous slices, yielding to the event loop between them.
 * Returns null as soon as `signal` aborts — including between the last move and
 * the caller's use of the result — so a superseded selection never pays for the
 * rest of a build or installs a partial grid. The optional callback observes
 * heights after each item, before the final boundary crossings are resolved.
 */
export async function replayItemsIntoGridChunked(
  grid: SimulationGrid,
  items: readonly SimulationReplayItem[],
  options: SimulationChunkOptions,
  onItemComplete?: (itemIndex: number) => void,
): Promise<ChunkedReplay | null> {
  const yieldToPaint = options.yieldToPaint ?? yieldMacrotask
  const sliceMs = options.sliceMs ?? DEFAULT_SLICE_MS
  const warnings: ToolpathWarning[] = []
  let processedMoveCount = 0
  let sliceStart = Date.now()

  // The first yield is what lets the tab and its loading state commit before a
  // single move is replayed.
  await yieldToPaint()
  if (options.signal?.aborted) return null

  // Crossings are recorded once the heights are final (see CrossingFinalizer).
  const crossings = grid.edgeCrossings
  reserveReplayMoves(grid, items)
  ensureTileArena(grid)
  DEFERRING_CROSSINGS.add(grid)
  try {
    for (const [itemIndex, item] of items.entries()) {
      const slot = replayToolSlot(grid, item)
      for (const move of item.toolpath.moves) {
        if (!moveIsMaterialRemoving(move)) {
          continue
        }
        if (options.signal?.aborted) return null
        applyMoveToGrid(grid, move, item.toolRadius, item.toolType, item.vBitAngle, move, 1, replayWinnerIndex(grid, slot, move, item.bowlTray), item.bowlTray, item.taperedBall)
        processedMoveCount += 1
        if (Date.now() - sliceStart >= sliceMs) {
          await yieldToPaint()
          if (options.signal?.aborted) return null
          sliceStart = Date.now()
        }
      }
      onItemComplete?.(itemIndex)
    }
  } finally {
    DEFERRING_CROSSINGS.delete(grid)
  }

  if (crossings) {
    const finalizer = new CrossingFinalizer(grid, crossings)
    let sinceClock = 0
    for (const item of items) {
      for (const move of item.toolpath.moves) {
        if (!moveIsMaterialRemoving(move)) continue
        finalizer.move(move, item.toolRadius, item.toolType, item.vBitAngle, item.bowlTray, item.taperedBall)
        // Most moves cost a few compares here; reading the clock every move
        // would cost more than they do.
        if (++sinceClock < 256) continue
        sinceClock = 0
        if (Date.now() - sliceStart >= sliceMs) {
          await yieldToPaint()
          if (options.signal?.aborted) return null
          sliceStart = Date.now()
        }
      }
    }
  }

  return { processedMoveCount, warnings }
}

/** The selected operation's cut, built in yielding slices instead of one render. */
export async function simulateOperationHeightfieldChunked(
  project: Project,
  operation: Operation,
  toolpath: ToolpathResult,
  options: SimulationBuildOptions = {},
  chunk: SimulationChunkOptions = {},
): Promise<SimulationResult | null> {
  const grid = createSimulationGrid(project, options)
  const toolRecord = findOperationTool(project, operation)
  if (!toolRecord) {
    return { grid, stats: computeSimulationStats(grid, 0), warnings: [{ code: 'replayNoTool' }] }
  }

  const tool = normalizeToolForProject(toolRecord, project)
  const replay = await replayItemsIntoGridChunked(
    grid,
    [replayItemFor(operation, toolRecord, tool, toolpath)],
    chunk,
  )
  if (replay === null) return null
  return {
    grid,
    stats: computeSimulationStats(grid, replay.processedMoveCount),
    warnings: replay.warnings,
  }
}

/** The visible replay of several items, built in yielding slices. */
export async function simulateReplayItemsHeightfieldChunked(
  project: Project,
  items: SimulationReplayItem[],
  options: SimulationBuildOptions = {},
  chunk: SimulationChunkOptions = {},
): Promise<SimulationResult | null> {
  const grid = createSimulationGrid(project, options)
  const replay = await replayItemsIntoGridChunked(grid, items, chunk)
  if (replay === null) return null
  return {
    grid,
    stats: computeSimulationStats(grid, replay.processedMoveCount),
    warnings: replay.warnings,
  }
}
