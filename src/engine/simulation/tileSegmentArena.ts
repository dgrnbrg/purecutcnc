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
 * Zero-GC coarse-tile spatial segment arena (issue #1208).
 *
 * Partitions a flat simulation block into `16 × 16` cell tiles and records
 * every `SimulationMoveTable` index whose swept footprint overlaps each tile
 * in typed-array linked lists (`tileSegHead`, `tileSegTail`, `tileLastMove`,
 * `nodeMoveIndex`, `nodeNext`) with doubling capacity growth and zero
 * per-move object allocations.
 *
 * `sampleExactCutZAt` evaluates the exact closed-form 3D swept cutter lower
 * envelope (Contract 01 §6) over only the moves overlapping the queried tile,
 * giving sub-cell (~0.1 µm) surface height queries without GPU readback.
 */

import { bowlTraySurfaceOffset, type BowlTrayGeometry } from '../../bowlTrayGeometry'
import { pointRoundoverSurfaceOffset } from '../../pointRoundoverGeometry'
import type { ToolpathMove } from '../toolpaths/types'
import { MOVE_TABLE_STRIDE, type MoveTableTool, type SimulationMoveTable } from './moveTable'
import type { SimulationGrid } from './types'

export const TILE_SEGMENT_ARENA_CELLS = 16
const EXACT_COORD_STRIDE = 6

export interface TileSegmentArenaOptions {
  tileCells?: number
  initialNodeCapacity?: number
}

function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value
}

function vBitInverseSlope(vBitAngle: number | null): number {
  const includedAngle = Math.max(1, Math.min(179, vBitAngle ?? 60))
  const slope = Math.tan((includedAngle * Math.PI) / 360)
  return slope > 1e-9 ? 1 / slope : 0
}

/**
 * Exact 2D capsule-vs-AABB overlap test: true iff the minimum distance from
 * segment `(x0, y0) -> (x0 + dx, y0 + dy)` to `[rx0, rx1] × [ry0, ry1]` is
 * at most `r`.
 */
function segmentOverlapsTile(
  x0: number,
  y0: number,
  dx: number,
  dy: number,
  r: number,
  rx0: number,
  rx1: number,
  ry0: number,
  ry1: number,
): boolean {
  const lenSq = dx * dx + dy * dy
  if (lenSq <= 1e-18) {
    const cx = clamp(x0, rx0, rx1)
    const cy = clamp(y0, ry0, ry1)
    const ex = x0 - cx
    const ey = y0 - cy
    return ex * ex + ey * ey <= r * r
  }

  const ex0 = rx0 - r
  const ex1 = rx1 + r
  const ey0 = ry0 - r
  const ey1 = ry1 + r

  let tEnter = 0
  let tExit = 1
  if (Math.abs(dx) <= 1e-18) {
    if (x0 < ex0 || x0 > ex1) return false
  } else {
    const invDx = 1 / dx
    let t0 = (ex0 - x0) * invDx
    let t1 = (ex1 - x0) * invDx
    if (t0 > t1) {
      const tmp = t0
      t0 = t1
      t1 = tmp
    }
    if (t0 > tEnter) tEnter = t0
    if (t1 < tExit) tExit = t1
    if (tEnter > tExit) return false
  }

  if (Math.abs(dy) <= 1e-18) {
    if (y0 < ey0 || y0 > ey1) return false
  } else {
    const invDy = 1 / dy
    let t0 = (ey0 - y0) * invDy
    let t1 = (ey1 - y0) * invDy
    if (t0 > t1) {
      const tmp = t0
      t0 = t1
      t1 = tmp
    }
    if (t0 > tEnter) tEnter = t0
    if (t1 < tExit) tExit = t1
    if (tEnter > tExit) return false
  }

  const xa = x0 + dx * tEnter
  const xb = x0 + dx * tExit
  const xLo = xa < xb ? xa : xb
  const xHi = xa > xb ? xa : xb
  if (xHi >= rx0 && xLo <= rx1) return true

  const ya = y0 + dy * tEnter
  const yb = y0 + dy * tExit
  const yLo = ya < yb ? ya : yb
  const yHi = ya > yb ? ya : yb
  if (yHi >= ry0 && yLo <= ry1) return true

  const cornerX = xHi < rx0 ? rx0 : rx1
  const cornerY = yHi < ry0 ? ry0 : ry1
  const tProj = clamp(((cornerX - x0) * dx + (cornerY - y0) * dy) / lenSq, 0, 1)
  const cx = x0 + dx * tProj - cornerX
  const cy = y0 + dy * tProj - cornerY
  return cx * cx + cy * cy <= r * r
}

/**
 * Evaluate one move's exact 3D swept lower envelope (Contract 01 §6) at `(px, py)`
 * with parametric clamp `[0, maxT]`.
 */
function evaluateMoveCutZ(
  x0: number,
  y0: number,
  z0: number,
  x1: number,
  y1: number,
  z1: number,
  tool: MoveTableTool,
  bowlTray: BowlTrayGeometry | undefined,
  px: number,
  py: number,
  stockBottomZ: number,
  maxT: number,
  currentMinZ: number,
): number {
  const isPlasma = tool.toolType === 'plasma'
  const minEndpointZ = z0 < z1 ? z0 : z1
  if (!isPlasma && minEndpointZ >= currentMinZ - 1e-12) {
    return Infinity
  }

  const radius = tool.toolRadius
  const reach = radius + 1e-9
  const minAx = (x0 < x1 ? x0 : x1) - reach
  const maxAx = (x0 > x1 ? x0 : x1) + reach
  if (px < minAx || px > maxAx) return Infinity
  const minAy = (y0 < y1 ? y0 : y1) - reach
  const maxAy = (y0 > y1 ? y0 : y1) + reach
  if (py < minAy || py > maxAy) return Infinity

  const dx = x1 - x0
  const dy = y1 - y0
  const dz = z1 - z0
  const lengthSq = dx * dx + dy * dy
  const xyStationary = lengthSq <= 1e-12
  const tXY = xyStationary
    ? 0
    : clamp(((px - x0) * dx + (py - y0) * dy) / lengthSq, 0, maxT)
  const ddx = px - (x0 + dx * tXY)
  const ddy = py - (y0 + dy * tXY)
  const distSqXY = ddx * ddx + ddy * ddy
  if (distSqXY > reach * reach) {
    return Infinity
  }

  if (isPlasma) {
    return stockBottomZ
  }

  const toolRadiusSq = radius * radius
  const isPointRoundover = tool.toolType === 'point_roundover'
  const isBowlTray = tool.toolType === 'bowl_tray' && bowlTray !== undefined
  const taperedBall = tool.toolType === 'tapered_ball_endmill' ? tool.taperedBall : undefined
  const isTaperedBall = taperedBall !== undefined
  const isBall = tool.toolType === 'ball_endmill'
  const isVBit = tool.toolType === 'v_bit'
  const isSloped = !xyStationary && !isPointRoundover && !isBowlTray && Math.abs(dz) > 1e-12

  let cutZ: number
  if (isSloped) {
    const segLength = Math.sqrt(lengthSq)
    const invL = 1 / segLength
    const relX = px - x0
    const relY = py - y0
    const u = (relX * dx + relY * dy) * invL
    const c = (relX * dy - relY * dx) * invL
    const cSq = c * c
    const rSecSq = Math.max(0, toolRadiusSq - cSq)
    const rSec = Math.sqrt(rSecSq)
    const tLo = clamp((u - rSec) * invL, 0, maxT)
    const tHi = clamp((u + rSec) * invL, tLo, maxT)
    const slopeM = dz * invL

    if (isBall) {
      const sStar = (slopeM / Math.sqrt(1 + slopeM * slopeM)) * rSec
      const tStar = clamp((u - sStar) * invL, tLo, tHi)
      const du = u - segLength * tStar
      const sweptDistSq = Math.min(toolRadiusSq, du * du + cSq)
      cutZ = z0 + dz * tStar + radius - Math.sqrt(Math.max(0, toolRadiusSq - sweptDistSq))
    } else if (isVBit) {
      const invSlope = vBitInverseSlope(tool.vBitAngle)
      let tStar: number
      if (Math.abs(slopeM) >= invSlope) {
        tStar = dz > 0 ? tLo : tHi
      } else {
        const sStar = clamp(
          (slopeM / Math.sqrt(invSlope * invSlope - slopeM * slopeM)) * Math.abs(c),
          -rSec,
          rSec,
        )
        tStar = clamp((u - sStar) * invL, tLo, tHi)
      }
      const du = u - segLength * tStar
      const sweptDistSq = Math.min(toolRadiusSq, du * du + cSq)
      cutZ = z0 + dz * tStar + Math.sqrt(sweptDistSq) * invSlope
    } else if (isTaperedBall) {
      const cotB = taperedBall.cotBeta
      const cotSq = cotB * cotB
      const tanRadiusSq = taperedBall.tanRadius * taperedBall.tanRadius
      const tipRadius = taperedBall.tipRadius
      const tipRadiusSq = tipRadius * tipRadius
      let tStar: number
      if (Math.abs(slopeM) >= cotB) {
        tStar = dz > 0 ? tLo : tHi
      } else {
        let sStar: number
        if (cSq * cotSq <= tanRadiusSq * (cotSq - slopeM * slopeM)) {
          sStar = (slopeM / Math.sqrt(1 + slopeM * slopeM)) * Math.sqrt(Math.max(0, tipRadiusSq - cSq))
        } else {
          sStar = (slopeM / Math.sqrt(cotSq - slopeM * slopeM)) * Math.abs(c)
        }
        sStar = clamp(sStar, -rSec, rSec)
        tStar = clamp((u - sStar) * invL, tLo, tHi)
      }
      const du = u - segLength * tStar
      const sweptDistSq = Math.min(toolRadiusSq, du * du + cSq)
      if (sweptDistSq <= tanRadiusSq) {
        cutZ = z0 + dz * tStar + tipRadius - Math.sqrt(Math.max(0, tipRadiusSq - sweptDistSq))
      } else {
        cutZ = z0 + dz * tStar + taperedBall.apexOffset + Math.sqrt(sweptDistSq) * cotB
      }
    } else {
      const tStar = dz > 0 ? tLo : tHi
      cutZ = z0 + dz * tStar
    }
  } else {
    const centerZ = xyStationary ? Math.min(z0, z0 + dz * maxT) : z0 + dz * tXY
    const clampedDistSq = Math.min(toolRadiusSq, distSqXY)
    if (isBall) {
      cutZ = centerZ + radius - Math.sqrt(Math.max(0, toolRadiusSq - clampedDistSq))
    } else if (isVBit) {
      cutZ = centerZ + Math.sqrt(distSqXY) * vBitInverseSlope(tool.vBitAngle)
    } else if (isBowlTray) {
      cutZ = centerZ + bowlTraySurfaceOffset(bowlTray, Math.sqrt(distSqXY))
    } else if (isTaperedBall) {
      const tanRadiusSq = taperedBall.tanRadius * taperedBall.tanRadius
      if (clampedDistSq <= tanRadiusSq) {
        const tipR = taperedBall.tipRadius
        cutZ = centerZ + tipR - Math.sqrt(Math.max(0, tipR * tipR - clampedDistSq))
      } else {
        cutZ = centerZ + taperedBall.apexOffset + Math.sqrt(clampedDistSq) * taperedBall.cotBeta
      }
    } else if (isPointRoundover) {
      cutZ = centerZ + pointRoundoverSurfaceOffset(radius, Math.sqrt(distSqXY))
    } else {
      cutZ = centerZ
    }
  }

  return cutZ > stockBottomZ ? cutZ : stockBottomZ
}

export class TileSegmentArena {
  readonly tileCells: number
  readonly tilesX: number
  readonly tilesY: number
  readonly tileWorldSize: number
  readonly originX: number
  readonly originY: number
  readonly cellSize: number
  readonly cols: number
  readonly rows: number
  readonly stockTopZ: number
  readonly stockBottomZ: number

  readonly tileSegHead: Int32Array
  readonly tileSegTail: Int32Array
  readonly tileLastMove: Int32Array

  private _nodeMoveIndex: Int32Array
  private _nodeNext: Int32Array
  private _nodeCount = 0
  private _moveCount = 0
  private _moveTable: SimulationMoveTable
  private _moveCoords: Float64Array
  private _exactMoveMask: Uint8Array
  private _bowlTrays: (BowlTrayGeometry | undefined)[] = []
  private _defaultMaxMoveIndex = Infinity
  private _defaultMaxMoveFraction = 1

  constructor(
    grid: Pick<SimulationGrid, 'originX' | 'originY' | 'cellSize' | 'cols' | 'rows' | 'stockTopZ' | 'stockBottomZ'>,
    moveTable: SimulationMoveTable,
    options: TileSegmentArenaOptions = {},
  ) {
    this.tileCells = Math.max(1, Math.floor(options.tileCells ?? TILE_SEGMENT_ARENA_CELLS))
    this.originX = grid.originX
    this.originY = grid.originY
    this.cellSize = grid.cellSize
    this.cols = grid.cols
    this.rows = grid.rows
    this.stockTopZ = grid.stockTopZ
    this.stockBottomZ = grid.stockBottomZ
    this.tilesX = Math.max(1, Math.ceil(this.cols / this.tileCells))
    this.tilesY = Math.max(1, Math.ceil(this.rows / this.tileCells))
    this.tileWorldSize = this.tileCells * this.cellSize
    this._moveTable = moveTable

    const tileCount = this.tilesX * this.tilesY
    this.tileSegHead = new Int32Array(tileCount).fill(-1)
    this.tileSegTail = new Int32Array(tileCount).fill(-1)
    this.tileLastMove = new Int32Array(tileCount).fill(-1)

    const initialCap = Math.max(16, options.initialNodeCapacity ?? Math.max(1024, tileCount * 4))
    this._nodeMoveIndex = new Int32Array(initialCap)
    this._nodeNext = new Int32Array(initialCap).fill(-1)
    const initialMoveCap = Math.max(256, moveTable.count)
    this._moveCoords = new Float64Array(initialMoveCap * EXACT_COORD_STRIDE)
    this._exactMoveMask = new Uint8Array(initialMoveCap)

    this.sampleExactCutZAt = this.sampleExactCutZAt.bind(this)
    this.tileMoveIndices = this.tileMoveIndices.bind(this)
  }

  get nodeMoveIndex(): Int32Array {
    return this._nodeMoveIndex
  }

  get nodeNext(): Int32Array {
    return this._nodeNext
  }

  get nodeCount(): number {
    return this._nodeCount
  }

  get nodeCapacity(): number {
    return this._nodeMoveIndex.length
  }

  get moveCount(): number {
    return this._moveCount
  }

  get moveTable(): SimulationMoveTable {
    return this._moveTable
  }

  setMoveTable(moveTable: SimulationMoveTable): void {
    this._moveTable = moveTable
  }

  setPlaybackProgress(maxMoveIndex: number, maxMoveFraction: number): void {
    this._defaultMaxMoveIndex = maxMoveIndex
    this._defaultMaxMoveFraction = maxMoveFraction
  }

  private ensureNodeCapacity(needed: number): void {
    if (needed <= this._nodeMoveIndex.length) return
    let newCap = Math.max(16, this._nodeMoveIndex.length)
    while (newCap < needed) newCap *= 2
    const nextMoveIndex = new Int32Array(newCap)
    nextMoveIndex.set(this._nodeMoveIndex.subarray(0, this._nodeCount))
    this._nodeMoveIndex = nextMoveIndex
    const nextPtr = new Int32Array(newCap)
    nextPtr.set(this._nodeNext.subarray(0, this._nodeCount))
    this._nodeNext = nextPtr
  }

  private ensureMoveCoordCapacity(neededMoves: number): void {
    if (neededMoves <= this._exactMoveMask.length) return
    let newCap = Math.max(256, this._exactMoveMask.length)
    while (newCap < neededMoves) newCap *= 2
    const nextCoords = new Float64Array(newCap * EXACT_COORD_STRIDE)
    nextCoords.set(this._moveCoords)
    this._moveCoords = nextCoords
    const nextMask = new Uint8Array(newCap)
    nextMask.set(this._exactMoveMask)
    this._exactMoveMask = nextMask
  }

  private appendNode(tileIdx: number, moveIndex: number): void {
    if (this.tileLastMove[tileIdx] === moveIndex) return
    const nodeIdx = this._nodeCount
    this.ensureNodeCapacity(nodeIdx + 1)
    this._nodeCount = nodeIdx + 1
    this._nodeMoveIndex[nodeIdx] = moveIndex
    this._nodeNext[nodeIdx] = -1
    const tail = this.tileSegTail[tileIdx]
    if (tail < 0) {
      this.tileSegHead[tileIdx] = nodeIdx
    } else {
      this._nodeNext[tail] = nodeIdx
    }
    this.tileSegTail[tileIdx] = nodeIdx
    this.tileLastMove[tileIdx] = moveIndex
  }

  /**
   * Record a `moveTable` entry into every coarse tile whose world-space bounds
   * overlap the move's swept cutter footprint. Passing the source `move` retains
   * full `float64` endpoint precision across arbitrarily large panels.
   */
  appendMove(moveIndex: number, bowlTray?: BowlTrayGeometry, move?: ToolpathMove): void {
    if (moveIndex < 0 || moveIndex >= this._moveTable.count) return
    const data = this._moveTable.data
    const o = moveIndex * MOVE_TABLE_STRIDE
    const slot = data[o + 3] | 0
    const tool = this._moveTable.tools[slot]
    if (!tool) return
    if (bowlTray !== undefined) {
      this._bowlTrays[slot] = bowlTray
    }
    let x0: number
    let y0: number
    let x1: number
    let y1: number
    if (move !== undefined) {
      this.ensureMoveCoordCapacity(moveIndex + 1)
      const co = moveIndex * EXACT_COORD_STRIDE
      x0 = move.from.x
      y0 = move.from.y
      x1 = move.to.x
      y1 = move.to.y
      this._moveCoords[co] = x0
      this._moveCoords[co + 1] = y0
      this._moveCoords[co + 2] = move.from.z
      this._moveCoords[co + 3] = x1
      this._moveCoords[co + 4] = y1
      this._moveCoords[co + 5] = move.to.z
      this._exactMoveMask[moveIndex] = 1
    } else {
      x0 = data[o]
      y0 = data[o + 1]
      x1 = data[o + 4]
      y1 = data[o + 5]
    }
    if (moveIndex + 1 > this._moveCount) {
      this._moveCount = moveIndex + 1
    }

    const radius = tool.toolRadius + 1e-9
    const minX = (x0 < x1 ? x0 : x1) - radius
    const maxX = (x0 > x1 ? x0 : x1) + radius
    const minY = (y0 < y1 ? y0 : y1) - radius
    const maxY = (y0 > y1 ? y0 : y1) + radius

    const txMin = Math.max(0, Math.floor((minX - this.originX) / this.tileWorldSize))
    const txMax = Math.min(this.tilesX - 1, Math.floor((maxX - this.originX) / this.tileWorldSize))
    const tyMin = Math.max(0, Math.floor((minY - this.originY) / this.tileWorldSize))
    const tyMax = Math.min(this.tilesY - 1, Math.floor((maxY - this.originY) / this.tileWorldSize))
    if (txMin > txMax || tyMin > tyMax) return

    const dx = x1 - x0
    const dy = y1 - y0
    const singleTile = txMin === txMax && tyMin === tyMax
    for (let ty = tyMin; ty <= tyMax; ty += 1) {
      const ry0 = this.originY + ty * this.tileWorldSize
      const ry1 = ry0 + this.tileWorldSize
      const rowBase = ty * this.tilesX
      for (let tx = txMin; tx <= txMax; tx += 1) {
        if (!singleTile) {
          const rx0 = this.originX + tx * this.tileWorldSize
          const rx1 = rx0 + this.tileWorldSize
          if (!segmentOverlapsTile(x0, y0, dx, dy, radius, rx0, rx1, ry0, ry1)) {
            continue
          }
        }
        this.appendNode(rowBase + tx, moveIndex)
      }
    }
  }

  /** Read-only snapshot of all `moveTable` indices overlapping tile `(tx, ty)`. */
  tileMoveIndices(tx: number, ty: number): Int32Array {
    if (tx < 0 || tx >= this.tilesX || ty < 0 || ty >= this.tilesY) {
      return new Int32Array(0)
    }
    const tileIdx = ty * this.tilesX + tx
    let count = 0
    let node = this.tileSegHead[tileIdx]
    while (node >= 0) {
      count += 1
      node = this._nodeNext[node]
    }
    const out = new Int32Array(count)
    let i = 0
    node = this.tileSegHead[tileIdx]
    while (node >= 0) {
      out[i] = this._nodeMoveIndex[node]
      i += 1
      node = this._nodeNext[node]
    }
    return out
  }

  /**
   * Evaluate the exact sloped 3D swept cutter lower envelope at `(px, py)`
   * over only the moves overlapping the containing tile.
   *
   * Optional `maxMoveIndex` / `maxMoveFraction` match `getWinnerProgress()`:
   * moves `< maxMoveIndex` run to `maxT = 1`, `maxMoveIndex` runs to
   * `maxMoveFraction` (skipped when `<= 0`), and moves `> maxMoveIndex` are
   * skipped. When omitted, uses the arena's playback cutoff (or all moves).
   */
  sampleExactCutZAt(
    px: number,
    py: number,
    maxMoveIndex?: number,
    maxMoveFraction?: number,
  ): number {
    const maxX = this.originX + this.cols * this.cellSize
    const maxY = this.originY + this.rows * this.cellSize
    if (px < this.originX - 1e-9 || px > maxX + 1e-9 || py < this.originY - 1e-9 || py > maxY + 1e-9) {
      return this.stockTopZ
    }
    const tx = clamp(Math.floor((px - this.originX) / this.tileWorldSize), 0, this.tilesX - 1)
    const ty = clamp(Math.floor((py - this.originY) / this.tileWorldSize), 0, this.tilesY - 1)
    const tileIdx = ty * this.tilesX + tx

    const cutoffIndex = maxMoveIndex !== undefined ? maxMoveIndex : this._defaultMaxMoveIndex
    const cutoffFraction = maxMoveFraction !== undefined ? maxMoveFraction : this._defaultMaxMoveFraction
    const table = this._moveTable
    const data = table.data
    const tools = table.tools
    const bowlTrays = this._bowlTrays
    const moveCoords = this._moveCoords
    const exactMask = this._exactMoveMask
    const moveIndexArr = this._nodeMoveIndex
    const nextArr = this._nodeNext
    const stockBottomZ = this.stockBottomZ

    let minZ = this.stockTopZ
    let node = this.tileSegHead[tileIdx]
    while (node >= 0) {
      const m = moveIndexArr[node]
      node = nextArr[node]
      if (m > cutoffIndex) continue
      let maxT = 1
      if (m === cutoffIndex) {
        if (cutoffFraction <= 0) continue
        maxT = cutoffFraction < 1 ? cutoffFraction : 1
      }
      const o = m * MOVE_TABLE_STRIDE
      const slot = data[o + 3] | 0
      const tool = tools[slot]
      if (!tool) continue
      let x0: number
      let y0: number
      let z0: number
      let x1: number
      let y1: number
      let z1: number
      if (m < exactMask.length && exactMask[m] !== 0) {
        const co = m * EXACT_COORD_STRIDE
        x0 = moveCoords[co]
        y0 = moveCoords[co + 1]
        z0 = moveCoords[co + 2]
        x1 = moveCoords[co + 3]
        y1 = moveCoords[co + 4]
        z1 = moveCoords[co + 5]
      } else {
        x0 = data[o]
        y0 = data[o + 1]
        z0 = data[o + 2]
        x1 = data[o + 4]
        y1 = data[o + 5]
        z1 = data[o + 6]
      }
      const cutZ = evaluateMoveCutZ(
        x0,
        y0,
        z0,
        x1,
        y1,
        z1,
        tool,
        bowlTrays[slot],
        px,
        py,
        stockBottomZ,
        maxT,
        minZ,
      )
      if (cutZ < minZ) {
        minZ = cutZ
        if (minZ <= stockBottomZ) return stockBottomZ
      }
    }
    return minZ
  }

  clone(moveTableOverride?: SimulationMoveTable): TileSegmentArena {
    const copy = new TileSegmentArena(this, moveTableOverride ?? this._moveTable, {
      tileCells: this.tileCells,
      initialNodeCapacity: this._nodeMoveIndex.length,
    })
    copy.resetFrom(this)
    return copy
  }

  resetFrom(source: TileSegmentArena): void {
    this.tileSegHead.set(source.tileSegHead)
    this.tileSegTail.set(source.tileSegTail)
    this.tileLastMove.set(source.tileLastMove)
    if (source._nodeCount > 0) {
      this.ensureNodeCapacity(source._nodeCount)
      this._nodeMoveIndex.set(source._nodeMoveIndex.subarray(0, source._nodeCount))
      this._nodeNext.set(source._nodeNext.subarray(0, source._nodeCount))
    }
    if (source._moveCount > 0) {
      this.ensureMoveCoordCapacity(source._moveCount)
      this._moveCoords.set(source._moveCoords.subarray(0, source._moveCount * EXACT_COORD_STRIDE))
      this._exactMoveMask.set(source._exactMoveMask.subarray(0, source._moveCount))
    }
    if (this._exactMoveMask.length > source._moveCount) {
      this._exactMoveMask.fill(0, source._moveCount)
    }
    this._nodeCount = source._nodeCount
    this._moveCount = source._moveCount
    this._bowlTrays = source._bowlTrays.slice()
    this._defaultMaxMoveIndex = source._defaultMaxMoveIndex
    this._defaultMaxMoveFraction = source._defaultMaxMoveFraction
  }
}

export function createTileSegmentArena(
  grid: Pick<SimulationGrid, 'originX' | 'originY' | 'cellSize' | 'cols' | 'rows' | 'stockTopZ' | 'stockBottomZ'>,
  moveTable: SimulationMoveTable,
  options: TileSegmentArenaOptions = {},
): TileSegmentArena {
  const arena = new TileSegmentArena(grid, moveTable, options)
  for (let i = 0; i < moveTable.count; i += 1) {
    arena.appendMove(i)
  }
  return arena
}
