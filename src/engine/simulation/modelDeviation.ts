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
 * Deviation of simulated stock from the combined model (issue #1268, slice
 * 2/3 of #1267).
 *
 * The moves come from either source — the internal toolpath or the exported
 * program mapped back to stock space — as plain `SimulationReplayItem`s, so
 * both are verified the same way. They are replayed cumulatively, in cut
 * order, into a fresh grid of one flat setup (Top or Bottom), recording per
 * cell the last item that lowered it; that item's operation supplies the cell's
 * stock-to-leave. The result is compared with the model's top surface
 * (`modelTarget.ts`) and every cell is classified:
 *
 * - **gouge** — the simulated surface is inside the model by more than the
 *   tolerance;
 * - **intendedLeftover** — material above the model, but within the cell's
 *   allowance (plus tolerance);
 * - **unintendedLeftover** — material above the model beyond it;
 * - **ok** — within the tolerance.
 *
 * Uncut stock the cuts have separated from the part — outside a cut-out, or the
 * slug of a through hole — is scrap, not a leftover, and reads as ok
 * (`releaseScrap`).
 *
 * "Within" is measured as an offset of the model surface, not only straight
 * down: the allowance is the operation's radial stock-to-leave sideways and
 * its axial stock-to-leave vertically (an axis-aligned ellipsoid swept over
 * the model surface), and the tolerance is a ball of its own radius. A wall's
 * radial skin, which is a full-height step in a heightfield, therefore reads as
 * intended leftover, and a wall a fraction of a cell off its true position
 * never reads as a gouge or a leftover.
 *
 * The normal simulation entry points are not touched: attribution replays one
 * item at a time through the same `replayItemsIntoGrid`, so the heights are
 * exactly the batch replay's.
 */

import { getManifoldModule } from '../csg'
import type { ComputeWorkerSource } from '../computePool/pool'
import { toolpathInSetupFrame } from '../setupFrameProject'
import { isRotaryOperationKind, isRoundStock, type MachiningSetup, type Operation, type Project, type RoundStock, type Tab } from '../../types/project'
import { barCentre, barInscribedRadius, barLength, barPivotZ } from '../../types/barStock'
import { applyFlatBottomModelTarget } from './flatBottomModelTarget'
import { createSimulationGrid } from './grid'
import {
  modelSetupView,
  modelTessellationTolerances,
  rasterModelTargetHeights,
  rasterModelTargetHeightsTiled,
} from './modelTarget'
import { spacingToScallopHeight } from '../toolpaths/scallopHeight'
import { finalizeEdgeCrossings, moveIsMaterialRemoving, replayItemsIntoGrid } from './replay'
import {
  assertCpuTopZAllocated,
  classifyModelDeviationTiledAsync,
  extractDeviationStripComponentsAsync,
  getDefaultSimulationWorkerSource,
  tiledReplayItemsIntoGridAsync,
  type ModelDeviationRegionsResult,
  type StripDeviationComponent,
} from './tiledReplay'
import {
  getDefaultSimulationLanBridge,
  setDefaultSimulationLanBridge,
  type SimulationLanBatchBridge,
} from './simulationPoolHost'
import {
  classifyModelDeviationWindow,
  dilateCells,
  extractStripDeviationComponents,
  gougeDepth,
  windowWallReach,
} from './tiledVerify'
import type { FlatRoundBarDescriptor, SimulationBuildOptions, SimulationGrid, SimulationReplayItem } from './types'

export { gougeDepth }

// ── Public types (consumed by the Verify view, #1269) ───────────────────────

/** One cell's verdict. */
export type ModelDeviationClass = 'ok' | 'gouge' | 'intendedLeftover' | 'unintendedLeftover'

/**
 * The classes in code order: `cellClasses[i]` holds an index into this list.
 * Stable — the codes are part of the public contract.
 */
export const MODEL_DEVIATION_CLASSES: readonly ModelDeviationClass[] = ['ok', 'gouge', 'intendedLeftover', 'unintendedLeftover']

export const MODEL_DEVIATION_OK = 0
export const MODEL_DEVIATION_GOUGE = 1
export const MODEL_DEVIATION_INTENDED_LEFTOVER = 2
export const MODEL_DEVIATION_UNINTENDED_LEFTOVER = 3

/**
 * Per-cell stock-to-leave, in project units: the radial and axial allowance of
 * the operation that last removed material in the cell, or 0 for a cell no
 * operation touched.
 */
export interface ModelCellAllowances {
  radial: Float32Array
  axial: Float32Array
}

/**
 * How far the simulated surface may stand from the model and still be ok, in
 * project units (issue #1269): `lateral` sideways — at least one cell, since a
 * wall sits anywhere inside its cell — and `vertical` up and down, which at a
 * cell centre is exact and so can resolve a scallop. The two form an
 * axis-aligned ellipsoid swept over the model surface.
 */
export interface ModelDeviationTolerance {
  lateral: number
  vertical: number
}

/** The per-cell verdict and its signed size. */
export interface ModelDeviationClassification {
  /** One code per cell (`MODEL_DEVIATION_CLASSES` index), row-major like `grid.topZ`. */
  cellClasses: Uint8Array
  /** Simulated minus target height per cell: negative inside the model, positive above it. */
  deviation: Float32Array
}

/**
 * One connected (4-neighbour) group of cells of the same non-ok class.
 * Coordinates are in the grid's frame: the setup-local project frame the
 * simulation runs in (for Top, the stock frame itself).
 */
export interface ModelDeviationRegion {
  class: Exclude<ModelDeviationClass, 'ok'>
  cellCount: number
  /** Plan area, `cellCount · cellSize²`. */
  area: number
  /** The cells' outer extent. */
  bounds: { minX: number; minY: number; maxX: number; maxY: number }
  /** Mean of the cell centres. */
  centroid: { x: number; y: number }
  /**
   * Largest deviation in the region, always positive: for a leftover its
   * height above the model; for a gouge how far the cut is into the model —
   * the shorter of straight down to the cut and sideways to where the model
   * comes down to it ({@link gougeDepth}), so a nick in a steep wall reads as
   * the nick, not as the wall's height.
   */
  maxDeviation: number
  /** Where `maxDeviation` occurs. */
  maxDeviationAt: { x: number; y: number; simulatedZ: number; targetZ: number }
  /** The lowest and highest of the cut and the model over the region's cells: its height range. */
  zRange: { min: number; max: number }
  /**
   * The operation responsible: for a gouge, the last operation that cut the
   * deepest cell; for a leftover, the operation that last cut most of the
   * region's cells (whose allowance applies), or — for material no operation
   * touched, such as a corner a round tool cannot reach — the one that last cut
   * most of the cells bordering it. `null` when neither was cut.
   */
  operationId: string | null
}

/** Why a comparison could not be made. Structured codes; the UI words them. */
export type ModelVerificationReason =
  /** The setup is an Around (rotary) setup: the wrapped simulation is not compared yet. */
  | 'aroundSetup'
  /** A replayed operation is a rotary rough/finish. */
  | 'rotaryOperation'
  /** A replayed move turns the rotary axis while cutting. */
  | 'rotaryMotion'
  /** The setup's orientation cannot be machined by this build. */
  | 'unsupportedSetup'
  /** `uptoOperationId` names no replayed item. */
  | 'uptoOperationNotFound'
  /** The project has no model to compare against (no add, no imported model). */
  | 'noModel'

/** A non-fatal observation about the comparison. */
export type ModelVerificationWarning =
  /** A replayed item names an operation the project does not hold; its cells get no allowance. */
  { code: 'unknownOperation'; operationId: string }

export interface ModelDeviationSummary {
  gougeCells: number
  intendedLeftoverCells: number
  unintendedLeftoverCells: number
  /** Uncut stock the cuts separate from the part (`releaseScrap`); classified ok, not counted above. */
  scrapCells: number
}

/**
 * The outcome of {@link verifyAgainstModel}. `verified` means the comparison
 * was made — it may still report gouges and leftovers; `unverified` means it
 * could not be, and `reason` says why. Every array is row-major over `grid`.
 */
export type ModelVerificationResult =
  | {
    status: 'verified'
    reason?: undefined
    warnings: ModelVerificationWarning[]
    /** The cumulative simulated stock after the selected operation. */
    grid: SimulationGrid
    /** The model's top surface at each cell centre. */
    target: Float32Array
    cellClasses: Uint8Array
    deviation: Float32Array
    /** Per cell: index into `operationIds` of the last operation that cut it, or -1. */
    cellOperation: Int32Array
    /** The replayed items' operation ids, in cut order (one entry per replayed item). */
    operationIds: string[]
    allowances: ModelCellAllowances
    /** The tolerance actually used (never below the resolution floor). */
    tolerance: ModelDeviationTolerance
    regions: ModelDeviationRegion[]
    summary: ModelDeviationSummary
  }
  | {
    status: 'unverified'
    reason: ModelVerificationReason
    warnings: ModelVerificationWarning[]
    grid: null
    target: null
    cellClasses: null
    deviation: null
    cellOperation: null
    operationIds: string[]
    allowances: null
    tolerance: null
    regions: []
    summary: null
  }

export interface ModelVerifyTiledOptions {
  readonly stripCount?: number
  readonly workerSource?: ComputeWorkerSource<unknown, unknown, unknown> | null
  readonly lanBridge?: SimulationLanBatchBridge | null
  readonly contextKey?: string
  readonly signal?: AbortSignal
}

async function withScopedLanTiledOptions<T>(
  axisLength: number,
  options: ModelVerifyTiledOptions,
  fn: (resolvedOptions: ModelVerifyTiledOptions) => Promise<T>,
): Promise<T> {
  const explicitBridge = options.lanBridge
  const activeBridge = explicitBridge !== undefined ? explicitBridge : getDefaultSimulationLanBridge()
  const resolvedOptions: ModelVerifyTiledOptions =
    activeBridge && activeBridge.hasActivePeers() && options.stripCount === undefined
      ? {
          ...options,
          stripCount: activeBridge.getRecommendedStripCount
            ? activeBridge.getRecommendedStripCount(axisLength)
            : Math.max(1, Math.min(axisLength, 8)),
        }
      : options

  if (explicitBridge === undefined) {
    return await fn(resolvedOptions)
  }
  const previous = getDefaultSimulationLanBridge()
  setDefaultSimulationLanBridge(explicitBridge)
  try {
    return await fn(resolvedOptions)
  } finally {
    setDefaultSimulationLanBridge(previous)
  }
}

export interface VerifyAgainstModelInput {
  /** The canonical (stock-space) project. */
  project: Project
  /**
   * The moves to verify, in cut order, in canonical stock space — the frame the
   * generated toolpath map and `exportOperationMotion` both use. They are
   * turned into the setup's frame here.
   */
  items: readonly SimulationReplayItem[]
  /** Replay up to and including this operation's last item; all items when absent. */
  uptoOperationId?: string
  /** The flat setup to verify; Top when absent. */
  setup?: Pick<MachiningSetup, 'orientation' | 'kind'>
  /**
   * Requested vertical tolerance; {@link defaultModelVerticalTolerance} when
   * absent. Raised to the resolution floor when smaller; the lateral tolerance
   * is the larger of it and its own floor (at least one cell).
   */
  tolerance?: number
  /** Grid cells along the stock's long axis (the simulation's detail). */
  detailCells?: number
  /** Optional tiled multi-worker execution override. */
  tiled?: ModelVerifyTiledOptions
  /** Optional abort signal for cancelling async tiled verification stages. */
  signal?: AbortSignal
}

// ── Attribution replay ──────────────────────────────────────────────────────

export interface RemovalAttribution {
  /** Per cell: index into the replayed `items` of the last one that lowered it, or -1. */
  lastItem: Int32Array
  processedMoveCount: number
}

/**
 * Replay `items` into `grid` in order, recording per cell the last item that
 * lowered it. Each item goes through the ordinary `replayItemsIntoGrid`, so the
 * final heights equal a batch replay of the same items; only this wrapper pays
 * for the per-item snapshot. The edge crossings are then worked out once over
 * all items, so they too equal the batch replay's.
 */
export function replayItemsWithRemovalAttribution(
  grid: SimulationGrid,
  items: readonly SimulationReplayItem[],
): RemovalAttribution {
  assertCpuTopZAllocated(grid, 'replayItemsWithRemovalAttribution')
  const lastItem = new Int32Array(grid.cols * grid.rows).fill(-1)
  const before = new Float32Array(grid.topZ.length)
  let processedMoveCount = 0
  items.forEach((item, itemIndex) => {
    before.set(grid.topZ)
    processedMoveCount += replayItemsIntoGrid(grid, [item]).processedMoveCount
    const topZ = grid.topZ
    for (let cell = 0; cell < topZ.length; cell += 1) {
      if (topZ[cell] < before[cell]) lastItem[cell] = itemIndex
    }
  })
  // Each call above finalized the crossings of its own item only.
  if (items.length > 1) finalizeEdgeCrossings(grid, items)
  return { lastItem, processedMoveCount }
}

/**
 * Strip-tiled parallel counterpart of {@link replayItemsWithRemovalAttribution}:
 * replays all items in one tiled pass with per-move item attribution, yielding
 * byte-identical `topZ`, `winners`, `edgeCrossings`, and `lastItem`.
 */
export async function replayItemsWithRemovalAttributionTiled(
  grid: SimulationGrid,
  items: readonly SimulationReplayItem[],
  options: ModelVerifyTiledOptions = {},
): Promise<RemovalAttribution> {
  assertCpuTopZAllocated(grid, 'replayItemsWithRemovalAttributionTiled')
  const outcome = await withScopedLanTiledOptions(Math.max(grid.rows, grid.cols), options, (resolved) =>
    tiledReplayItemsIntoGridAsync(grid, items, {
      ...resolved,
      trackAttribution: true,
    }),
  )
  if (!outcome || !outcome.lastItem) {
    return replayItemsWithRemovalAttribution(grid, items)
  }
  return { lastItem: outcome.lastItem, processedMoveCount: outcome.processedMoveCount }
}

// ── Classification ──────────────────────────────────────────────────────────

/** Neighbourhood half-width cap, in cells, so a huge allowance cannot stall a check. */
const MAX_NEIGHBOURHOOD_CELLS = 64

/**
 * Tabs as intended-leftover ceilings (issue #1269): inside a tab's footprint,
 * material up to the tab's top is meant to stay — the model has none there,
 * since a tab is not part of the part. A route keeps its whole tool off a
 * tab, so the material it leaves runs `margin` — the route's tool radius —
 * past the tab at each end; the footprint is grown by it. `null` when there
 * are no tabs. `tabs` are in the grid's frame
 * (`modelSetupView(...).localProject.tabs`).
 */
export function tabIntendedCeilings(
  grid: Pick<SimulationGrid, 'cols' | 'rows' | 'cellSize' | 'originX' | 'originY'>,
  tabs: readonly Pick<Tab, 'x' | 'y' | 'w' | 'h' | 'z_top'>[],
  margin = 0,
): Float32Array | null {
  if (tabs.length === 0) return null
  const { cols, rows, cellSize, originX, originY } = grid
  const ceilings = new Float32Array(cols * rows).fill(Number.NEGATIVE_INFINITY)
  for (const tab of tabs) {
    const minX = Math.min(tab.x, tab.x + tab.w) - margin
    const maxX = Math.max(tab.x, tab.x + tab.w) + margin
    const minY = Math.min(tab.y, tab.y + tab.h) - margin
    const maxY = Math.max(tab.y, tab.y + tab.h) + margin
    const colMin = Math.max(0, Math.ceil((minX - originX) / cellSize - 0.5))
    const colMax = Math.min(cols - 1, Math.floor((maxX - originX) / cellSize - 0.5))
    const rowMin = Math.max(0, Math.ceil((minY - originY) / cellSize - 0.5))
    const rowMax = Math.min(rows - 1, Math.floor((maxY - originY) / cellSize - 0.5))
    for (let row = rowMin; row <= rowMax; row += 1) {
      for (let col = colMin; col <= colMax; col += 1) {
        const cell = row * cols + col
        if (tab.z_top > ceilings[cell]) ceilings[cell] = tab.z_top
      }
    }
  }
  return ceilings
}

/**
 * Per cell, 1 when a wall — a step between 4-neighbours steeper than 60° in
 * any of `surfaces` (the model, and the simulated stock whose cut walls also
 * fall anywhere inside a cell) — lies within `reach` (square neighbourhood, in
 * cells rounded up).
 */
export function modelWallReach(surfaces: Float32Array | readonly Float32Array[], cols: number, rows: number, cellSize: number, reach: number): Uint8Array {
  return windowWallReach(surfaces, cols, rows, cellSize, reach)
}

/**
 * Give never-cut cells beside an operation's cut that operation's allowance
 * (issue #1269), in place. A pocket's radial stock-to-leave is a skin the tool
 * never touches, so its cells have no last cutter of their own; within the
 * operation's tool radius plus its radial allowance plus the lateral tolerance
 * of the cells it cut, they take its allowance. The tool radius is in the
 * reach because a round tool stays that far from a sharp inside corner: the
 * skin along both walls runs into the corner, past where the tool cut. Whether the material there is within it is still
 * decided by the classification's geometry, so a corner the tool cannot reach
 * stays unintended beyond the allowance.
 */
export function spreadAllowancesToUncutCells(
  grid: Pick<SimulationGrid, 'cols' | 'rows' | 'cellSize'>,
  allowances: ModelCellAllowances,
  lastItem: Int32Array,
  itemRadial: readonly number[],
  itemAxial: readonly number[],
  lateral: number,
  itemToolRadius: readonly number[] = [],
): void {
  const { cols, rows, cellSize } = grid
  const groups = new Map<string, { radial: number; axial: number; toolRadius: number; items: Set<number> }>()
  itemRadial.forEach((radial, item) => {
    if (!(radial > 0)) return
    const key = `${radial}:${itemAxial[item]}`
    const group = groups.get(key) ?? { radial, axial: itemAxial[item], toolRadius: 0, items: new Set<number>() }
    group.items.add(item)
    group.toolRadius = Math.max(group.toolRadius, itemToolRadius[item] ?? 0)
    groups.set(key, group)
  })
  for (const group of groups.values()) {
    const cut = new Uint8Array(cols * rows)
    let any = false
    for (let cell = 0; cell < cut.length; cell += 1) {
      if (group.items.has(lastItem[cell])) { cut[cell] = 1; any = true }
    }
    if (!any) continue
    const near = dilateCells(cut, cols, rows, Math.min(MAX_NEIGHBOURHOOD_CELLS, Math.ceil((group.toolRadius + group.radial + lateral) / cellSize)))
    for (let cell = 0; cell < near.length; cell += 1) {
      if (!near[cell] || lastItem[cell] >= 0) continue
      if (group.radial > allowances.radial[cell]) allowances.radial[cell] = group.radial
      if (group.axial > allowances.axial[cell]) allowances.axial[cell] = group.axial
    }
  }
}

function parseClassifyInputs(
  simulated: Pick<SimulationGrid, 'topZ' | 'cols' | 'rows' | 'cellSize'>,
  target: Float32Array,
  allowances: ModelCellAllowances,
  tolerance: number | ModelDeviationTolerance,
  caller: string,
): { topZ: Float32Array; cols: number; rows: number; cellSize: number; lat: number; vert: number } {
  assertCpuTopZAllocated(simulated, caller)
  const { topZ, cols, rows, cellSize } = simulated
  const count = cols * rows
  if (target.length !== count || allowances.radial.length !== count || allowances.axial.length !== count) {
    throw new RangeError(`${caller}: every raster must have one value per grid cell`)
  }
  return {
    topZ, cols, rows, cellSize,
    lat: Math.max(0, typeof tolerance === 'number' ? tolerance : tolerance.lateral),
    vert: Math.max(0, typeof tolerance === 'number' ? tolerance : tolerance.vertical),
  }
}

/**
 * Classify each cell of `simulated` against `target` (issue #1268).
 */
export function classifyModelDeviation(
  simulated: Pick<SimulationGrid, 'topZ' | 'cols' | 'rows' | 'cellSize'>,
  target: Float32Array,
  allowances: ModelCellAllowances,
  tolerance: number | ModelDeviationTolerance,
  intendedCeilings?: Float32Array,
): ModelDeviationClassification {
  const { topZ, cols, rows, cellSize, lat, vert } = parseClassifyInputs(
    simulated, target, allowances, tolerance, 'classifyModelDeviation',
  )
  return classifyModelDeviationWindow(
    cols, rows, cellSize, lat, vert, topZ, target,
    allowances.radial, allowances.axial, intendedCeilings, 0, rows - 1,
  )
}

// ── Scrap ───────────────────────────────────────────────────────────────────

/**
 * Per cell, 1 where a material-removing move's cutter swept over any part of
 * the cell below the stock top, else 0. A cut narrower than a cell lowers few
 * or no cell centres, so a route's kerf is a broken ring of lowered cells at
 * the grid's resolution; the swept footprint is not.
 */
export function cellsSweptByCutter(
  grid: Pick<SimulationGrid, 'cols' | 'rows' | 'cellSize' | 'originX' | 'originY' | 'stockTopZ'>,
  items: readonly SimulationReplayItem[],
): Uint8Array {
  const { cols, rows, cellSize, originX, originY, stockTopZ } = grid
  const swept = new Uint8Array(cols * rows)
  const halfDiagonal = cellSize * Math.SQRT1_2
  for (const item of items) {
    const reach = Math.max(0, item.toolRadius) + halfDiagonal
    const reachSq = reach * reach
    for (const move of item.toolpath.moves) {
      if (!moveIsMaterialRemoving(move) || Math.min(move.from.z, move.to.z) >= stockTopZ) continue
      const ax = move.from.x, ay = move.from.y
      const dx = move.to.x - ax, dy = move.to.y - ay
      const lengthSq = dx * dx + dy * dy
      const colMin = Math.max(0, Math.floor((Math.min(ax, move.to.x) - reach - originX) / cellSize))
      const colMax = Math.min(cols - 1, Math.floor((Math.max(ax, move.to.x) + reach - originX) / cellSize))
      const rowMin = Math.max(0, Math.floor((Math.min(ay, move.to.y) - reach - originY) / cellSize))
      const rowMax = Math.min(rows - 1, Math.floor((Math.max(ay, move.to.y) + reach - originY) / cellSize))
      for (let row = rowMin; row <= rowMax; row += 1) {
        const py = originY + (row + 0.5) * cellSize
        for (let col = colMin; col <= colMax; col += 1) {
          const cell = row * cols + col
          if (swept[cell]) continue
          const px = originX + (col + 0.5) * cellSize
          const t = lengthSq > 0 ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / lengthSq)) : 0
          const ex = px - (ax + t * dx), ey = py - (ay + t * dy)
          if (ex * ex + ey * ey <= reachSq) swept[cell] = 1
        }
      }
    }
  }
  return swept
}

/**
 * Clear the leftover that is scrap, not part: material no operation was meant
 * to remove. Outside a cut-out the stock is never machined, and the slug of a
 * through hole drops out; neither is a leftover on the part.
 *
 * A connected (4-neighbour) group of leftover cells is scrap when no operation
 * lowered any of them, the model has no material under any of them (its
 * surface is at the stock bottom), and the cutter swept over every neighbour
 * outside the group (`swept`, from {@link cellsSweptByCutter}) — the cuts
 * separate it from the part. Material still joined to the part therefore stays
 * a leftover: a forgotten cut-out, a corner a round tool cannot reach, an
 * uncleared island on a pocket floor. A kerf that stops short of the bottom
 * stays a leftover too: its cells were lowered, so they are never scrap.
 *
 * Scrap cells are set to ok in `classification.cellClasses`, in place; returns
 * how many there were.
 */
export function releaseScrap(
  grid: Pick<SimulationGrid, 'cols' | 'rows' | 'stockBottomZ'>,
  target: Float32Array,
  classification: ModelDeviationClassification,
  cellOperation: Int32Array,
  swept: Uint8Array,
  tolerance: number,
): number {
  const { cols, rows, stockBottomZ } = grid
  const { cellClasses } = classification
  const floor = stockBottomZ + Math.max(0, tolerance)
  const candidate = (cell: number) => cellOperation[cell] < 0
    && (cellClasses[cell] === MODEL_DEVIATION_UNINTENDED_LEFTOVER || cellClasses[cell] === MODEL_DEVIATION_INTENDED_LEFTOVER)
  const visited = new Uint8Array(cols * rows)
  const stack: number[] = []
  const group: number[] = []
  let released = 0
  for (let start = 0; start < cellClasses.length; start += 1) {
    if (visited[start] || !candidate(start)) continue
    visited[start] = 1
    stack.push(start)
    group.length = 0
    let scrap = true
    while (stack.length > 0) {
      const cell = stack.pop()!
      group.push(cell)
      if (target[cell] > floor) scrap = false
      const col = cell % cols
      const row = (cell - col) / cols
      const neighbours = [
        col > 0 ? cell - 1 : -1,
        col < cols - 1 ? cell + 1 : -1,
        row > 0 ? cell - cols : -1,
        row < rows - 1 ? cell + cols : -1,
      ]
      for (const next of neighbours) {
        if (next < 0) continue
        if (candidate(next)) {
          if (!visited[next]) {
            visited[next] = 1
            stack.push(next)
          }
        } else if (!swept[next]) {
          scrap = false
        }
      }
    }
    if (!scrap) continue
    for (const cell of group) cellClasses[cell] = MODEL_DEVIATION_OK
    released += group.length
  }
  return released
}

// ── Regions ─────────────────────────────────────────────────────────────────

interface DeviationComponentStats {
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
  readonly votes: Iterable<readonly [number, number]>
  readonly borderVotes: Iterable<readonly [number, number]>
}

function pickWinningOperation(
  votes: Iterable<readonly [number, number]>,
  borderVotes: Iterable<readonly [number, number]>,
): number {
  let operation = -1
  let bestVotes = 0
  let hasVotes = false
  for (const [op, n] of votes) {
    hasVotes = true
    if (n > bestVotes || (n === bestVotes && op > operation)) {
      bestVotes = n
      operation = op
    }
  }
  if (hasVotes) return operation
  for (const [op, n] of borderVotes) {
    if (n > bestVotes || (n === bestVotes && op > operation)) {
      bestVotes = n
      operation = op
    }
  }
  return operation
}

function componentToRegion(
  grid: Pick<SimulationGrid, 'topZ' | 'cols' | 'cellSize' | 'originX' | 'originY'>,
  target: Float32Array,
  cellOperation: Int32Array,
  operationIds: readonly string[],
  comp: DeviationComponentStats,
): ModelDeviationRegion {
  const { cols, cellSize, originX, originY, topZ } = grid
  const operation = comp.code === MODEL_DEVIATION_GOUGE
    ? cellOperation[comp.maxCell]
    : pickWinningOperation(comp.votes, comp.borderVotes)
  const maxCol0 = comp.maxCell % cols
  const maxRow0 = (comp.maxCell - maxCol0) / cols
  return {
    class: MODEL_DEVIATION_CLASSES[comp.code] as ModelDeviationRegion['class'],
    cellCount: comp.cellCount,
    area: comp.cellCount * cellSize * cellSize,
    bounds: {
      minX: originX + comp.minCol * cellSize,
      minY: originY + comp.minRow * cellSize,
      maxX: originX + (comp.maxCol + 1) * cellSize,
      maxY: originY + (comp.maxRow + 1) * cellSize,
    },
    centroid: {
      x: originX + (comp.sumCol / comp.cellCount + 0.5) * cellSize,
      y: originY + (comp.sumRow / comp.cellCount + 0.5) * cellSize,
    },
    maxDeviation: comp.maxDeviation,
    maxDeviationAt: {
      x: originX + (maxCol0 + 0.5) * cellSize,
      y: originY + (maxRow0 + 0.5) * cellSize,
      simulatedZ: topZ[comp.maxCell],
      targetZ: target[comp.maxCell],
    },
    zRange: { min: comp.minZ, max: comp.maxZ },
    operationId: operation >= 0 ? operationIds[operation] ?? null : null,
  }
}

function finalizeDeviationRegions(
  regions: ModelDeviationRegion[],
  label: Int32Array | null,
  grid: Pick<SimulationGrid, 'cols' | 'rows' | 'cellSize'>,
  groupReach?: (operationId: string | null) => number,
): ModelDeviationRegion[] {
  const grouped = label && groupReach ? groupNearbyRegions(regions, label, grid, groupReach) : regions
  const order = (region: ModelDeviationRegion) => MODEL_DEVIATION_CLASSES.indexOf(region.class)
  grouped.sort((a, b) => order(a) - order(b) || b.cellCount - a.cellCount)
  return grouped
}

export function modelDeviationRegions(
  grid: Pick<SimulationGrid, 'topZ' | 'cols' | 'rows' | 'cellSize' | 'originX' | 'originY'>,
  target: Float32Array,
  classification: ModelDeviationClassification,
  cellOperation: Int32Array,
  operationIds: readonly string[],
  groupReach?: (operationId: string | null) => number,
): ModelDeviationRegion[] {
  assertCpuTopZAllocated(grid, 'modelDeviationRegions')
  const { cols, rows, cellSize, topZ } = grid
  const { stripLabels, components } = extractStripDeviationComponents(
    {
      cols, rows, cellSize, topZ, target,
      cellClasses: classification.cellClasses, deviation: classification.deviation, cellOperation,
    },
    0,
    rows - 1,
  )
  const regions = components.map((comp) => componentToRegion(grid, target, cellOperation, operationIds, comp))
  return finalizeDeviationRegions(regions, groupReach ? stripLabels : null, grid, groupReach)
}

/**
 * Strip-tiled parallel counterpart of {@link classifyModelDeviation}.
 */
export async function classifyModelDeviationTiled(
  simulated: Pick<SimulationGrid, 'topZ' | 'cols' | 'rows' | 'cellSize'>,
  target: Float32Array,
  allowances: ModelCellAllowances,
  tolerance: number | ModelDeviationTolerance,
  intendedCeilings?: Float32Array,
  options: ModelVerifyTiledOptions = {},
): Promise<ModelDeviationClassification> {
  const { topZ, cols, rows, cellSize, lat, vert } = parseClassifyInputs(
    simulated, target, allowances, tolerance, 'classifyModelDeviationTiled',
  )
  return withScopedLanTiledOptions(rows, options, (resolved) =>
    classifyModelDeviationTiledAsync(
      cols, rows, cellSize, lat, vert, topZ, target,
      allowances.radial, allowances.axial, intendedCeilings, resolved,
    ),
  )
}

/**
 * 1D boundary Union-Find pass merging strip-local 4-connected gouge/leftover
 * components across strip seams into exact full-grid {@link ModelDeviationRegion}s.
 */
export function mergeStripDeviationRegionsAtSeams(
  grid: Pick<SimulationGrid, 'topZ' | 'cols' | 'rows' | 'cellSize' | 'originX' | 'originY'>,
  target: Float32Array,
  cellClasses: Uint8Array,
  cellOperation: Int32Array,
  operationIds: readonly string[],
  stripResults: readonly ModelDeviationRegionsResult[],
  groupReach?: (operationId: string | null) => number,
): ModelDeviationRegion[] {
  assertCpuTopZAllocated(grid, 'mergeStripDeviationRegionsAtSeams')
  const { cols, rows } = grid
  const orderedStrips = [...stripResults].sort((a, b) => a.rowStart - b.rowStart)
  const offsets: number[] = []
  let totalLocal = 0
  for (let s = 0; s < orderedStrips.length; s += 1) {
    offsets.push(totalLocal)
    totalLocal += orderedStrips[s].components.length
  }
  if (totalLocal === 0) return []

  const parent = new Int32Array(totalLocal)
  for (let i = 0; i < totalLocal; i += 1) parent[i] = i
  const find = (x: number): number => {
    let curr = x
    while (parent[curr] !== curr) {
      parent[curr] = parent[parent[curr]]
      curr = parent[curr]
    }
    return curr
  }
  const union = (a: number, b: number): void => {
    const ra = find(a)
    const rb = find(b)
    if (ra !== rb) {
      if (ra < rb) parent[rb] = ra
      else parent[ra] = rb
    }
  }

  for (let s = 0; s + 1 < orderedStrips.length; s += 1) {
    const upper = orderedStrips[s]
    const lower = orderedStrips[s + 1]
    if (upper.rowEnd + 1 !== lower.rowStart) continue
    const rowA = upper.rowEnd
    const rowB = lower.rowStart
    const upperRowOff = (rowA - upper.rowStart) * cols
    const fullRowA = rowA * cols
    const fullRowB = rowB * cols
    const offA = offsets[s]
    const offB = offsets[s + 1]
    for (let col = 0; col < cols; col += 1) {
      const clsA = cellClasses[fullRowA + col]
      if (clsA === MODEL_DEVIATION_OK || clsA !== cellClasses[fullRowB + col]) continue
      const localA = upper.stripLabels[upperRowOff + col]
      const localB = lower.stripLabels[col]
      if (localA >= 0 && localB >= 0) {
        union(offA + localA, offB + localB)
      }
    }
  }

  interface MergedAccumulator {
    code: number
    cellCount: number
    minCol: number
    maxCol: number
    minRow: number
    maxRow: number
    sumCol: number
    sumRow: number
    maxDeviation: number
    maxCell: number
    minZ: number
    maxZ: number
    votes: Map<number, number>
    borderVotes: Map<number, number>
  }

  const mergedByRoot = new Map<number, MergedAccumulator>()
  const rootToRegionIndex = new Map<number, number>()
  const addComp = (globalId: number, comp: StripDeviationComponent): void => {
    const root = find(globalId)
    let acc = mergedByRoot.get(root)
    if (!acc) {
      acc = {
        code: comp.code,
        cellCount: 0,
        minCol: cols,
        maxCol: -1,
        minRow: rows,
        maxRow: -1,
        sumCol: 0,
        sumRow: 0,
        maxDeviation: -1,
        maxCell: comp.maxCell,
        minZ: Infinity,
        maxZ: -Infinity,
        votes: new Map(),
        borderVotes: new Map(),
      }
      mergedByRoot.set(root, acc)
    }
    acc.cellCount += comp.cellCount
    if (comp.minCol < acc.minCol) acc.minCol = comp.minCol
    if (comp.maxCol > acc.maxCol) acc.maxCol = comp.maxCol
    if (comp.minRow < acc.minRow) acc.minRow = comp.minRow
    if (comp.maxRow > acc.maxRow) acc.maxRow = comp.maxRow
    acc.sumCol += comp.sumCol
    acc.sumRow += comp.sumRow
    if (
      comp.maxDeviation > acc.maxDeviation
      || (comp.maxDeviation === acc.maxDeviation && comp.maxCell < acc.maxCell)
    ) {
      acc.maxDeviation = comp.maxDeviation
      acc.maxCell = comp.maxCell
    }
    if (comp.minZ < acc.minZ) acc.minZ = comp.minZ
    if (comp.maxZ > acc.maxZ) acc.maxZ = comp.maxZ
    for (let i = 0; i < comp.votes.length; i += 1) {
      const [op, n] = comp.votes[i]
      acc.votes.set(op, (acc.votes.get(op) ?? 0) + n)
    }
    for (let i = 0; i < comp.borderVotes.length; i += 1) {
      const [op, n] = comp.borderVotes[i]
      acc.borderVotes.set(op, (acc.borderVotes.get(op) ?? 0) + n)
    }
  }

  for (let s = 0; s < orderedStrips.length; s += 1) {
    const strip = orderedStrips[s]
    const off = offsets[s]
    for (let c = 0; c < strip.components.length; c += 1) {
      addComp(off + c, strip.components[c])
    }
  }

  const regions: ModelDeviationRegion[] = []
  for (const [root, acc] of mergedByRoot.entries()) {
    rootToRegionIndex.set(root, regions.length)
    regions.push(componentToRegion(grid, target, cellOperation, operationIds, acc))
  }

  let label: Int32Array | null = null
  if (groupReach) {
    label = new Int32Array(cols * rows).fill(-1)
    for (let s = 0; s < orderedStrips.length; s += 1) {
      const strip = orderedStrips[s]
      const off = offsets[s]
      const dstOff = strip.rowStart * cols
      const labels = strip.stripLabels
      for (let i = 0; i < labels.length; i += 1) {
        const localId = labels[i]
        if (localId >= 0) {
          label[dstOff + i] = rootToRegionIndex.get(find(off + localId)) ?? -1
        }
      }
    }
  }
  return finalizeDeviationRegions(regions, label, grid, groupReach)
}

/**
 * Strip-partitioned parallel counterpart of {@link modelDeviationRegions}
 * with 1D boundary seam Union-Find region merging.
 */
export async function modelDeviationRegionsTiled(
  grid: Pick<SimulationGrid, 'topZ' | 'cols' | 'rows' | 'cellSize' | 'originX' | 'originY'>,
  target: Float32Array,
  classification: ModelDeviationClassification,
  cellOperation: Int32Array,
  operationIds: readonly string[],
  groupReach?: (operationId: string | null) => number,
  options: ModelVerifyTiledOptions = {},
): Promise<ModelDeviationRegion[]> {
  assertCpuTopZAllocated(grid, 'modelDeviationRegionsTiled')
  const stripResults = await withScopedLanTiledOptions(grid.rows, options, (resolved) =>
    extractDeviationStripComponentsAsync(
      {
        cols: grid.cols,
        rows: grid.rows,
        cellSize: grid.cellSize,
        topZ: grid.topZ,
        target,
        cellClasses: classification.cellClasses,
        deviation: classification.deviation,
        cellOperation,
      },
      resolved,
    ),
  )
  return mergeStripDeviationRegionsAtSeams(
    grid, target, classification.cellClasses, cellOperation, operationIds, stripResults, groupReach,
  )
}

/**
 * Combined parallel strip-tiled model deviation classification + seam-merged
 * connected-region extraction.
 */
export async function computeModelDeviationTiled(
  grid: Pick<SimulationGrid, 'topZ' | 'cols' | 'rows' | 'cellSize' | 'originX' | 'originY'>,
  target: Float32Array,
  allowances: ModelCellAllowances,
  tolerance: number | ModelDeviationTolerance,
  cellOperation: Int32Array,
  operationIds: readonly string[],
  intendedCeilings?: Float32Array,
  groupReach?: (operationId: string | null) => number,
  options: ModelVerifyTiledOptions = {},
): Promise<{ readonly classification: ModelDeviationClassification; readonly regions: ModelDeviationRegion[] }> {
  const classification = await classifyModelDeviationTiled(
    grid, target, allowances, tolerance, intendedCeilings, options,
  )
  const regions = await modelDeviationRegionsTiled(
    grid, target, classification, cellOperation, operationIds, groupReach, options,
  )
  return { classification, regions }
}

/**
 * Regions of the same class and operation within that operation's reach of
 * each other, joined (issue #1269). A scallop ridge or a strip along a wall
 * reads as many regions where cells between the passes are within the
 * tolerance; one feature should be one finding. Every region of a class floods
 * outward at once for half its operation's reach, in 4-neighbour steps and
 * through cells of any other class (a scallop's peaks are separated by the
 * intended cells between them); two floods of the same operation that meet
 * are one finding. The joined region
 * sums cells and area, takes the union of the bounds, the cell-weighted
 * centroid and the deepest point.
 */
function groupNearbyRegions(
  regions: ModelDeviationRegion[],
  label: Int32Array,
  grid: Pick<SimulationGrid, 'cols' | 'rows' | 'cellSize'>,
  groupReach: (operationId: string | null) => number,
): ModelDeviationRegion[] {
  const { cols, rows, cellSize } = grid
  const count = regions.length
  const parent = new Int32Array(count)
  for (let i = 0; i < count; i += 1) parent[i] = i
  const find = (i: number): number => {
    while (parent[i] !== i) {
      parent[i] = parent[parent[i]]
      i = parent[i]
    }
    return i
  }
  const steps = regions.map((region) => Math.min(MAX_NEIGHBOURHOOD_CELLS, Math.floor(Math.max(0, groupReach(region.operationId)) / cellSize / 2)))
  if (steps.every((n) => n === 0)) return regions
  const owner = new Int32Array(cols * rows)
  const distance = new Uint16Array(cols * rows)
  const joinable = (a: number, b: number): boolean => regions[a].operationId === regions[b].operationId
  for (const cls of new Set(regions.map((region) => region.class))) {
    owner.fill(-1)
    distance.fill(0)
    let frontier: number[] = []
    for (let cell = 0; cell < owner.length; cell += 1) {
      const region = label[cell]
      if (region < 0 || regions[region].class !== cls) continue
      owner[cell] = region
      if (steps[region] > 0) frontier.push(cell)
    }
    while (frontier.length > 0) {
      const next: number[] = []
      for (const cell of frontier) {
        const mine = owner[cell]
        if (distance[cell] >= steps[mine]) continue
        const col = cell % cols
        const row = (cell - col) / cols
        const neighbours = [
          col > 0 ? cell - 1 : -1,
          col < cols - 1 ? cell + 1 : -1,
          row > 0 ? cell - cols : -1,
          row < rows - 1 ? cell + cols : -1,
        ]
        for (const n of neighbours) {
          if (n < 0) continue
          const theirs = owner[n]
          if (theirs < 0) {
            owner[n] = mine
            distance[n] = distance[cell] + 1
            next.push(n)
          } else if (theirs !== mine && joinable(mine, theirs)) {
            const a = find(mine), b = find(theirs)
            if (a !== b) parent[Math.max(a, b)] = Math.min(a, b)
          }
        }
      }
      frontier = next
    }
  }
  const joined = new Map<number, ModelDeviationRegion>()
  const weight = new Map<number, number>()
  regions.forEach((region, index) => {
    const root = find(index)
    const into = joined.get(root)
    if (!into) {
      joined.set(root, { ...region, bounds: { ...region.bounds }, centroid: { ...region.centroid }, maxDeviationAt: { ...region.maxDeviationAt }, zRange: { ...region.zRange } })
      weight.set(root, region.cellCount)
      return
    }
    const total = (weight.get(root) ?? 0) + region.cellCount
    into.centroid = {
      x: (into.centroid.x * (total - region.cellCount) + region.centroid.x * region.cellCount) / total,
      y: (into.centroid.y * (total - region.cellCount) + region.centroid.y * region.cellCount) / total,
    }
    weight.set(root, total)
    into.cellCount += region.cellCount
    into.area += region.area
    into.bounds = {
      minX: Math.min(into.bounds.minX, region.bounds.minX),
      minY: Math.min(into.bounds.minY, region.bounds.minY),
      maxX: Math.max(into.bounds.maxX, region.bounds.maxX),
      maxY: Math.max(into.bounds.maxY, region.bounds.maxY),
    }
    into.zRange = { min: Math.min(into.zRange.min, region.zRange.min), max: Math.max(into.zRange.max, region.zRange.max) }
    if (region.maxDeviation > into.maxDeviation) {
      into.maxDeviation = region.maxDeviation
      into.maxDeviationAt = { ...region.maxDeviationAt }
    }
  })
  return [...joined.values()]
}

// ── The whole comparison ────────────────────────────────────────────────────

function unverified(reason: ModelVerificationReason, warnings: ModelVerificationWarning[] = [], operationIds: string[] = []): ModelVerificationResult {
  return {
    status: 'unverified', reason, warnings, grid: null, target: null, cellClasses: null, deviation: null,
    cellOperation: null, operationIds, allowances: null, tolerance: null, regions: [], summary: null,
  }
}

/** A flat setup of a round bar seeds the grid with the bar's real profile (issue #1049), as the simulation does. */
function flatRoundBarFor(stock: RoundStock): FlatRoundBarDescriptor {
  return { axis: stock.axis, pivot: barPivotZ(stock), radius: barInscribedRadius(stock), centre: barCentre(stock), length: barLength(stock) }
}

/**
 * The grid options verification builds its fresh grid with, for a flat
 * setup's local project (`modelSetupView(...).localProject`). Exported so the
 * Verify view (issue #1269) can replay other moves into the very same grid.
 */
export function modelVerificationGridOptions(localProject: Project, detailCells?: number): SimulationBuildOptions {
  return {
    ...(detailCells !== undefined ? { targetLongAxisCells: detailCells } : {}),
    ...(isRoundStock(localProject.stock) ? { flatRoundBar: flatRoundBarFor(localProject.stock) } : {}),
  }
}

/**
 * The default vertical tolerance, per unit (issue #1269), and the value the
 * Verify panel offers. Below it, float rounding and the generators' own
 * accuracy start to read as deviation; a requested tolerance may go lower.
 */
export function defaultModelVerticalTolerance(units: Project['meta']['units']): number {
  return units === 'inch' ? 0.0005 : 0.01
}

/**
 * The smallest tolerance the comparison can honestly resolve (issue #1269):
 * sideways one cell plus the model's plan tessellation; vertically the faceted
 * bar surface, if any. A request finer than the default vertical tolerance
 * ({@link defaultModelVerticalTolerance}) is honoured down to this floor.
 */
export function modelDeviationToleranceFloor(grid: Pick<SimulationGrid, 'cellSize'>, project: Project): ModelDeviationTolerance {
  const tessellation = modelTessellationTolerances(project)
  return { lateral: grid.cellSize + tessellation.lateral, vertical: tessellation.vertical }
}

/**
 * The scallop a finish operation is expected to leave, added to its cells'
 * axial allowance (issue #1269): its configured `finishScallopHeight` with a
 * +10% mesh/discretization margin (accommodating curvature-widened concave
 * `R_eff` passes and local infill tolerances), or for a ball tool the cusp its
 * stepover implies. 0 for any other operation or tool.
 */
export function expectedScallopHeight(
  operation: Pick<Operation, 'kind' | 'stepover' | 'finishScallopHeight'> | undefined,
  item: Pick<SimulationReplayItem, 'toolType' | 'toolRadius' | 'taperedBall'>,
): number {
  if (!operation || (operation.kind !== 'finish_surface' && operation.kind !== 'finish_surface_cleanup')) return 0
  const tipRadius = item.toolType === 'tapered_ball_endmill'
    ? item.taperedBall?.tipRadius ?? 0
    : item.toolType === 'ball_endmill'
      ? item.toolRadius
      : 0
  if (!(tipRadius > 0)) return 0
  if (operation.finishScallopHeight !== undefined && operation.finishScallopHeight > 0) {
    return operation.finishScallopHeight * 1.1
  }
  return spacingToScallopHeight(tipRadius, Math.max(0, operation.stepover) * tipRadius * 2) ?? 0
}

/**
 * Verify the cumulative simulated stock after the selected operation against
 * the combined model (issue #1268). Async only because the Manifold module
 * loads asynchronously; the work itself is synchronous.
 *
 * Rotary work — an Around setup, a rotary operation, or a move that turns the
 * A axis while cutting — is reported `unverified`, as is a project without a
 * model. Items naming an operation the project does not hold are replayed
 * with no allowance and reported as warnings.
 */
export async function verifyAgainstModel(input: VerifyAgainstModelInput): Promise<ModelVerificationResult> {
  const { project, setup } = input
  if (setup?.kind === 'around') return unverified('aroundSetup')

  let items = [...input.items]
  if (input.uptoOperationId !== undefined) {
    let last = -1
    items.forEach((item, index) => { if (item.operationId === input.uptoOperationId) last = index })
    if (last < 0) return unverified('uptoOperationNotFound')
    items = items.slice(0, last + 1)
  }
  const operationIds = items.map((item) => item.operationId)

  const operations = new Map(project.operations.map((operation) => [operation.id, operation]))
  const warnings: ModelVerificationWarning[] = []
  for (const id of new Set(operationIds)) {
    const operation = operations.get(id)
    if (!operation) warnings.push({ code: 'unknownOperation', operationId: id })
    else if (isRotaryOperationKind(operation.kind)) return unverified('rotaryOperation', warnings, operationIds)
  }
  for (const item of items) {
    for (const move of item.toolpath.moves) {
      if (moveIsMaterialRemoving(move) && (move.from.a ?? 0) !== (move.to.a ?? 0)) {
        return unverified('rotaryMotion', warnings, operationIds)
      }
    }
  }

  let view: ReturnType<typeof modelSetupView>
  try {
    view = modelSetupView(project, setup)
  } catch {
    return unverified('unsupportedSetup', warnings, operationIds)
  }

  const grid = createSimulationGrid(view.localProject, modelVerificationGridOptions(view.localProject, input.detailCells))
  const module = await getManifoldModule()
  const defaultSource = getDefaultSimulationWorkerSource()
  const defaultLanBridge = getDefaultSimulationLanBridge()
  const activeLanBridge = input.tiled?.lanBridge !== undefined ? input.tiled.lanBridge : defaultLanBridge
  const hasActiveLanBridge = activeLanBridge?.hasActivePeers() ?? false
  const useTiled = input.tiled !== undefined || ((defaultSource !== null || hasActiveLanBridge) && grid.cols * grid.rows >= 4096)
  const baseTiledOptions: ModelVerifyTiledOptions = input.tiled ?? {
    ...(defaultSource ? { workerSource: defaultSource } : {}),
    ...(defaultLanBridge ? { lanBridge: defaultLanBridge } : {}),
  }
  const tiledOptions: ModelVerifyTiledOptions = input.signal
    ? { ...baseTiledOptions, signal: baseTiledOptions.signal ?? input.signal }
    : baseTiledOptions

  const runStages = async (resolvedTiledOptions: ModelVerifyTiledOptions): Promise<ModelVerificationResult> => {
    const target = useTiled
      ? await rasterModelTargetHeightsTiled(module, grid, project, setup, resolvedTiledOptions)
      : rasterModelTargetHeights(module, grid, project, setup)
    if (!target) return unverified('noModel', warnings, operationIds)
    const flatBottomPasses = applyFlatBottomModelTarget(grid, target, view.localProject, view.face, operationIds)

    const localItems = items.map((item) => ({ ...item, toolpath: toolpathInSetupFrame(item.toolpath, view.frame) }))
    const { lastItem } = useTiled
      ? await replayItemsWithRemovalAttributionTiled(grid, localItems, resolvedTiledOptions)
      : replayItemsWithRemovalAttribution(grid, localItems)

    const floor = modelDeviationToleranceFloor(grid, view.localProject)
    const requested = input.tolerance ?? defaultModelVerticalTolerance(view.localProject.meta.units)
    const tolerance: ModelDeviationTolerance = {
      lateral: Math.max(requested, floor.lateral),
      vertical: Math.max(requested, floor.vertical),
    }
    const count = grid.cols * grid.rows
    const allowances: ModelCellAllowances = { radial: new Float32Array(count), axial: new Float32Array(count) }
    const itemRadial = items.map(({ operationId }) => (
      flatBottomPasses.has(operationId) ? 0 : Math.max(0, operations.get(operationId)?.stockToLeaveRadial ?? 0)
    ))
    const itemAxial = items.map((item) => {
      if (flatBottomPasses.has(item.operationId)) return 0
      const operation = operations.get(item.operationId)
      return Math.max(0, operation?.stockToLeaveAxial ?? 0) + expectedScallopHeight(operation, item)
    })
    for (let cell = 0; cell < count; cell += 1) {
      const item = lastItem[cell]
      if (item < 0) continue
      allowances.radial[cell] = itemRadial[item]
      allowances.axial[cell] = itemAxial[item]
    }

    spreadAllowancesToUncutCells(grid, allowances, lastItem, itemRadial, itemAxial, tolerance.lateral, items.map((item) => Math.max(0, item.toolRadius)))

    const routeToolRadius = items.reduce((radius, item) => {
      const kind = operations.get(item.operationId)?.kind
      return kind === 'edge_route_inside' || kind === 'edge_route_outside' ? Math.max(radius, item.toolRadius) : radius
    }, 0)
    const tabCeilings = tabIntendedCeilings(grid, view.localProject.tabs ?? [], routeToolRadius)
    const classification = useTiled
      ? await classifyModelDeviationTiled(grid, target, allowances, tolerance, tabCeilings ?? undefined, resolvedTiledOptions)
      : classifyModelDeviation(grid, target, allowances, tolerance, tabCeilings ?? undefined)
    const swept = cellsSweptByCutter(grid, localItems)
    const scrapCells = releaseScrap(grid, target, classification, lastItem, swept, tolerance.vertical)
    // A region joins its neighbours of the same kind within its operation's tool
    // radius: what one pass could have left is one finding.
    const toolRadiusByOperation = new Map<string, number>()
    for (const item of localItems) {
      toolRadiusByOperation.set(item.operationId, Math.max(toolRadiusByOperation.get(item.operationId) ?? 0, item.toolRadius))
    }
    const groupReachFn = (operationId: string | null) => (
      operationId === null ? 0 : toolRadiusByOperation.get(operationId) ?? 0
    )
    const regions = useTiled
      ? await modelDeviationRegionsTiled(grid, target, classification, lastItem, operationIds, groupReachFn, resolvedTiledOptions)
      : modelDeviationRegions(grid, target, classification, lastItem, operationIds, groupReachFn)
    const summary: ModelDeviationSummary = { gougeCells: 0, intendedLeftoverCells: 0, unintendedLeftoverCells: 0, scrapCells }
    for (const code of classification.cellClasses) {
      if (code === MODEL_DEVIATION_GOUGE) summary.gougeCells += 1
      else if (code === MODEL_DEVIATION_INTENDED_LEFTOVER) summary.intendedLeftoverCells += 1
      else if (code === MODEL_DEVIATION_UNINTENDED_LEFTOVER) summary.unintendedLeftoverCells += 1
    }

    return {
      status: 'verified',
      warnings,
      grid,
      target,
      cellClasses: classification.cellClasses,
      deviation: classification.deviation,
      cellOperation: lastItem,
      operationIds,
      allowances,
      tolerance,
      regions,
      summary,
    }
  }

  return useTiled
    ? await withScopedLanTiledOptions(grid.rows, tiledOptions, runStages)
    : await runStages(tiledOptions)
}
