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
 * Strip-tiled simulation replay dispatch, move-stream packing, bbox binning,
 * and `REPLAY_STRIP_KERNEL` (`simulation:replayStrip`).
 */

import type { BowlTrayGeometry } from '../../bowlTrayGeometry'
import type { TaperedBallProfile } from '../../taperedBallGeometry'
import type { Project } from '../../types/project'
import type { ComputeJob, ComputeJobResult, ComputeKernel, ComputePoolOptions, ComputeWorkerSource } from '../computePool/pool'
import { registerComputeKernel } from '../computePool/protocol'
import type { ToolpathWarning } from '../toolpaths/warningCodes'
import { EDGE_CROSSING_STRIDE, type EdgeCrossingWindow } from './edgeCrossings'
import { createSimulationGrid } from './grid'
import {
  MOVE_TABLE_STRIDE, WINNER_NONE, appendMoveTableEntry, moveTableToolSlot, reserveMoveTable,
  type MoveTableTool, type SimulationMoveTable,
} from './moveTable'
import { createTileSegmentArena } from './tileSegmentArena'
import {
  computeSimulationStats, moveIsMaterialRemoving,
  type PackedReplayMoveStream, type PackedReplayTool, type ReplayWindowBounds,
} from './replayKernel'
import {
  DEFAULT_REPLAY_HALO_CELLS, TILED_REPLAY_KERNEL_ID, chooseStripSplitAxis, extractWindowSlice,
  getDefaultSimulationWorkerSource, hashMixNumber, hashMixTypedArray, planStripPartitions,
  runSimulationTiledBatch, sliceInterior, wrapGridIndex, type StripPartition, type StripSplitAxis,
} from './simulationPoolHost'
import { replayMoveStreamOnWindow, wrappedAcrossReachAngle } from './wrappedReplayKernel'
import type { SimulationBuildOptions, SimulationGrid, SimulationReplayItem, SimulationResult } from './types'

// ── Move-Stream Packing & Strip Bbox Binning ────────────────────────────────

function sameTaperedBall(a?: TaperedBallProfile, b?: TaperedBallProfile): boolean {
  if (a === b) return true
  if (!a || !b) return false
  return a.outerRadius === b.outerRadius && a.tipRadius === b.tipRadius
    && a.taperAngle === b.taperAngle && a.cuttingLength === b.cuttingLength
}

function sameBowlTray(a?: BowlTrayGeometry, b?: BowlTrayGeometry): boolean {
  if (a === b) return true
  if (!a || !b) return false
  return a.radius === b.radius && a.cornerRadius === b.cornerRadius
    && a.flatRadius === b.flatRadius && a.cuttingLength === b.cuttingLength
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
    tools.push({
      toolType: item.toolType,
      toolRadius: item.toolRadius,
      vBitAngle: item.vBitAngle,
      ...(item.bowlTray ? { bowlTray: item.bowlTray } : {}),
      ...(item.taperedBall ? { taperedBall: item.taperedBall } : {}),
      moveTableSlot,
    })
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
        for (let s = 0; s < K; s += 1) buckets[s].push(m)
      } else {
        for (let c = rawLo; c <= rawHi; c += 1) {
          const s = stripOfCell[wrapGridIndex(c, axisLen, true)]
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
        for (let s = sLo; s <= sHi; s += 1) buckets[s].push(m)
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

function isSizedBuffer<T extends Float32Array | Uint32Array | Uint8Array | Int32Array>(
  v: unknown,
  Ctor: new (length: number) => T,
  expectedLength: number,
): boolean {
  return (v instanceof Ctor || Array.isArray(v)) && v.length === expectedLength
}

export const REPLAY_STRIP_KERNEL: ComputeKernel<ReplayStripSetup, ReplayStripJob, ReplayStripResult> = {
  kernelId: TILED_REPLAY_KERNEL_ID,

  estimateSetupBytes(setup) {
    return setup.coords.byteLength + setup.toolSlots.byteLength + setup.winnerIndices.byteLength
      + (setup.itemIndices?.byteLength ?? 0) + (setup.moveTableData?.byteLength ?? 0)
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

  validateResult(result, expectedJob, setup?: ReplayStripSetup) {
    if (!result || !expectedJob || result.jobIndex !== expectedJob.jobIndex) return false
    const p = expectedJob.payload
    const r = result.payload
    if (!p || !r || typeof r !== 'object') return false
    if (
      r.stripIndex !== p.stripIndex || r.intColStart !== p.intColStart || r.intColEnd !== p.intColEnd
      || r.intRowStart !== p.intRowStart || r.intRowEnd !== p.intRowEnd
    ) return false
    const cols = p.intColEnd - p.intColStart + 1
    const rows = p.intRowEnd - p.intRowStart + 1
    if (cols <= 0 || rows <= 0) return false
    const cells = cols * rows
    if (!isSizedBuffer(r.interiorTopZ, Float32Array, cells)) return false
    const checkOpt = <T extends Uint32Array | Uint8Array | Int32Array>(
      flag: boolean | undefined, val: unknown, Ctor: new (len: number) => T, len: number,
    ): boolean => (flag ? isSizedBuffer(val, Ctor, len) : (val === undefined || (!setup && isSizedBuffer(val, Ctor, len))))
    return checkOpt(setup?.hasWinners, r.interiorWinners, Uint32Array, cells)
      && checkOpt(setup?.hasEdgeCrossings, r.interiorEdgeCrossings, Uint8Array, cells * EDGE_CROSSING_STRIDE)
      && checkOpt(setup?.hasAttribution, r.interiorLastItem, Int32Array, cells)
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
          if (p.initialWindowTopZ) topZ.set(p.initialWindowTopZ)
          else topZ.fill(gridSpec.stockTopZ)

          let winners: Uint32Array | undefined
          if (setup.hasWinners) {
            winners = new Uint32Array(cellCount)
            if (p.initialWindowWinners) winners.set(p.initialWindowWinners)
            else winners.fill(WINNER_NONE)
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

          const interiorTopZ = sliceInterior(
            topZ, p.winColStart, p.winRowStart, winCols,
            p.intColStart, p.intColEnd, p.intRowStart, p.intRowEnd, 1, Float32Array,
          )
          const interiorWinners = winners
            ? sliceInterior(
                winners, p.winColStart, p.winRowStart, winCols,
                p.intColStart, p.intColEnd, p.intRowStart, p.intRowEnd, 1, Uint32Array,
              )
            : undefined
          const interiorEdgeCrossings = edgeCrossings
            ? sliceInterior(
                edgeCrossings, p.winColStart, p.winRowStart, winCols,
                p.intColStart, p.intColEnd, p.intRowStart, p.intRowEnd, EDGE_CROSSING_STRIDE, Uint8Array,
              )
            : undefined
          const interiorLastItem = lastItem
            ? sliceInterior(
                lastItem, p.winColStart, p.winRowStart, winCols,
                p.intColStart, p.intColEnd, p.intRowStart, p.intRowEnd, 1, Int32Array,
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
  readonly contextKey?: string
  readonly signal?: AbortSignal
}

export interface TiledReplayOutcome {
  readonly processedMoveCount: number
  readonly warnings: ToolpathWarning[]
  readonly lastItem?: Int32Array
  readonly splitAxis: StripSplitAxis
  readonly stripCount: number
}

function assertCpuReplayGridReady(grid: SimulationGrid, caller: string): void {
  const expectedCells = grid.cols * grid.rows
  if (expectedCells > 0 && grid.topZ.length < expectedCells) {
    throw new Error(`${caller}: simulation grid topZ is unmaterialized (${grid.topZ.length} < ${expectedCells})`)
  }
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

function replaySetupContextKey(
  setup: ReplayStripSetup,
  splitAxis: StripSplitAxis,
  stripCount: number,
  explicitKey?: string,
): string {
  if (explicitKey !== undefined) return `${TILED_REPLAY_KERNEL_ID}:${explicitKey}`
  let h = 0x811c9dc5
  const g = setup.gridSpec
  h = hashMixNumber(h, g.originX)
  h = hashMixNumber(h, g.originY)
  h = hashMixNumber(h, g.cellSize)
  h = hashMixNumber(h, g.cols)
  h = hashMixNumber(h, g.rows)
  h = hashMixNumber(h, g.stockBottomZ)
  h = hashMixNumber(h, g.stockTopZ)
  h = hashMixNumber(h, g.wrap ? g.wrap.period : 0)
  h = hashMixNumber(h, g.wrap?.axis === 'x' ? 1 : g.wrap?.axis === 'y' ? 2 : 0)
  h = hashMixNumber(h, setup.hasEdgeCrossings ? 1 : 0)
  h = hashMixNumber(h, setup.hasWinners ? 1 : 0)
  h = hashMixNumber(h, setup.hasAttribution ? 1 : 0)
  h = hashMixNumber(h, splitAxis === 'rows' ? 1 : 2)
  h = hashMixNumber(h, stripCount)
  h = hashMixNumber(h, setup.tools.length)
  h = hashMixTypedArray(h, setup.coords)
  h = hashMixTypedArray(h, setup.toolSlots)
  h = hashMixTypedArray(h, setup.winnerIndices)
  if (setup.itemIndices) h = hashMixTypedArray(h, setup.itemIndices)
  if (setup.moveTableData) h = hashMixTypedArray(h, setup.moveTableData)
  return `${TILED_REPLAY_KERNEL_ID}:${g.cols}x${g.rows}:${setup.winnerIndices.length}:${stripCount}:${h.toString(16)}`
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
  assertCpuReplayGridReady(grid, 'buildReplayPlan')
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
        initialWindowTopZ: extractWindowSlice(
          grid.topZ, grid.cols, p.winColStart, p.winColEnd, p.winRowStart, p.winRowEnd, Float32Array,
        ),
      } : {}),
      ...(needsInitial && grid.winners ? {
        initialWindowWinners: extractWindowSlice(
          grid.winners, grid.cols, p.winColStart, p.winColEnd, p.winRowStart, p.winRowEnd, Uint32Array,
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

function makeReplayOutcome(
  processedMoveCount: number,
  splitAxis: StripSplitAxis,
  stripCount: number,
  lastItem?: Int32Array,
): TiledReplayOutcome {
  return {
    processedMoveCount,
    warnings: [],
    ...(lastItem ? { lastItem } : {}),
    splitAxis,
    stripCount,
  }
}

export function tiledReplayItemsIntoGridSync(
  grid: SimulationGrid,
  items: readonly SimulationReplayItem[],
  options: TiledReplayOptions = {},
): TiledReplayOutcome {
  const plan = buildReplayPlan(grid, items, options)
  const lastItem = options.trackAttribution ? new Int32Array(grid.cols * grid.rows).fill(-1) : undefined
  if (plan.moveCount === 0) {
    if (grid.edgeCrossings) grid.edgeCrossings.fill(0)
    return makeReplayOutcome(0, plan.splitAxis, plan.stripCount, lastItem)
  }

  const instance = REPLAY_STRIP_KERNEL.create(plan.setup)
  try {
    stitchReplayResults(grid, instance.run(plan.jobs), lastItem)
  } finally {
    instance.dispose?.()
  }
  return makeReplayOutcome(plan.moveCount, plan.splitAxis, plan.stripCount, lastItem)
}

export async function tiledReplayItemsIntoGridAsync(
  grid: SimulationGrid,
  items: readonly SimulationReplayItem[],
  options: TiledReplayOptions = {},
): Promise<TiledReplayOutcome | null> {
  if (options.signal?.aborted) return null
  const source = options.workerSource !== undefined ? options.workerSource : getDefaultSimulationWorkerSource()
  const axis = options.splitAxis ?? chooseStripSplitAxis(items)
  const axisLen = axis === 'rows' ? grid.rows : grid.cols
  const parallelCeiling = source?.availableParallelism ? Math.max(1, Math.min(8, source.availableParallelism - 2)) : 1
  const autoStripCount = options.stripCount ?? Math.max(1, Math.min(axisLen, parallelCeiling))
  const plan = buildReplayPlan(grid, items, { ...options, splitAxis: axis, stripCount: autoStripCount })
  const lastItem = options.trackAttribution ? new Int32Array(grid.cols * grid.rows).fill(-1) : undefined

  if (plan.moveCount === 0) {
    if (grid.edgeCrossings) grid.edgeCrossings.fill(0)
    return makeReplayOutcome(0, plan.splitAxis, plan.stripCount, lastItem)
  }

  const contextKey = replaySetupContextKey(plan.setup, plan.splitAxis, plan.stripCount, options.contextKey)
  let results: readonly ComputeJobResult<ReplayStripResult>[]
  try {
    results = await runSimulationTiledBatch<ReplayStripJob, ReplayStripResult>(
      source, options.poolOptions, { subKernelId: TILED_REPLAY_KERNEL_ID, subSetup: plan.setup },
      plan.jobs, { contextKey, signal: options.signal },
    )
  } catch (error) {
    if (options.signal?.aborted) return null
    throw error
  }
  if (options.signal?.aborted) return null
  stitchReplayResults(grid, results, lastItem)
  return makeReplayOutcome(plan.moveCount, plan.splitAxis, plan.stripCount, lastItem)
}

export function tiledSimulateReplayItemsSync(
  project: Project,
  items: readonly SimulationReplayItem[],
  buildOptions: SimulationBuildOptions = {},
  tiledOptions: TiledReplayOptions = {},
): SimulationResult {
  const grid = createSimulationGrid(project, buildOptions)
  const outcome = tiledReplayItemsIntoGridSync(grid, items, tiledOptions)
  return { grid, stats: computeSimulationStats(grid, outcome.processedMoveCount), warnings: outcome.warnings }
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
  return { grid, stats: computeSimulationStats(grid, outcome.processedMoveCount), warnings: outcome.warnings }
}
