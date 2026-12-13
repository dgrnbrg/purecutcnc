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

import type { Point } from '../../types/project'
import { solveFastSweepingGeodesic } from './fastSweepingGeodesic'

export interface ConstantScallopGrid {
  width: number
  height: number
  originX: number
  originY: number
  cellSize: number
  cutterLocationZ: Float64Array
  valid: Uint8Array
}

export interface ConstantDistanceField extends ConstantScallopGrid {
  distance: Float64Array
  /**
   * Maximum geodesic distance reachable uphill from each cell (computed when
   * `recordMedialPeaks` is enabled so medial-axis remnants with `max < k + 1`
   * can receive a half-step closure contour).
   */
  peakAhead?: Float64Array
}

export interface ConstantDistanceContour {
  level: number
  points: Point[]
  closed: boolean
}

export interface BuildGeodesicDistanceOptions {
  /**
   * Optional per-cell local adaptive 3D spacing `s_local[i]` (same length as
   * `grid.cutterLocationZ`). When provided, 16-neighbor 3D edge weights are
   * normalized into pass units: `hypot(xy, dz) / (0.5 * (sLocal[from] + sLocal[to]))`.
   */
  localSpacing?: Float32Array | Float64Array
  /**
   * Priority queue / solver implementation:
   * - `'dial'`: 2-level Dial radix queue with `Δw = 0.005`-pass buckets
   * - `'heap'`: binary `DistanceHeap`
   * - `'fast-sweep'`: 4-sweep alternating Gauss-Seidel Fast-Sweeping solver
   * Defaults to `'fast-sweep'` for grids with `>= 250,000` cells, `'dial'`
   * when `localSpacing` is provided on smaller grids, and `'heap'` otherwise.
   */
  queueMode?: 'dial' | 'heap' | 'fast-sweep'
  /** Override bucket width for `'dial'` mode (defaults to `0.005` pass units). */
  bucketWidth?: number
  /** Optional pop counter / observer for deterministic work-count tests. */
  stats?: { pops: number }
  /** Record `peakAhead` uphill maxima so `extractConstantDistanceContours(..., { fillMedialGaps: true })` can bridge medial-axis gaps > 1 pass. */
  recordMedialPeaks?: boolean
}

const DEFAULT_DIAL_BUCKET_PASS = 0.005
const FAST_SWEEP_CELL_THRESHOLD = 250_000
const DIAL_FINE_BITS = 6
const DIAL_FINE_COUNT = 1 << DIAL_FINE_BITS
const DIAL_FINE_MASK = DIAL_FINE_COUNT - 1

/**
 * Per-level flat typed segment storage for zero-GC marching-squares contour
 * extraction. Endpoints carry 3-range integer lattice vertex IDs:
 * - `[0, cellCount)`: horizontal edge `(row, col)` -> `row * width + col`
 * - `[cellCount, 2 * cellCount)`: vertical edge `(row, col)` -> `cellCount + row * width + col`
 * - `[2 * cellCount, 3 * cellCount)`: grid corner `(row, col)` -> `2 * cellCount + row * width + col`
 */
interface LevelSegmentBuffer {
  count: number
  va: Int32Array
  vb: Int32Array
  ax: Float64Array
  ay: Float64Array
  bx: Float64Array
  by: Float64Array
}

function createLevelSegmentBuffer(initialCapacity = 64): LevelSegmentBuffer {
  return {
    count: 0,
    va: new Int32Array(initialCapacity),
    vb: new Int32Array(initialCapacity),
    ax: new Float64Array(initialCapacity),
    ay: new Float64Array(initialCapacity),
    bx: new Float64Array(initialCapacity),
    by: new Float64Array(initialCapacity),
  }
}

function pushLevelSegment(
  buf: LevelSegmentBuffer,
  va: number,
  ax: number,
  ay: number,
  vb: number,
  bx: number,
  by: number,
): void {
  const idx = buf.count
  if (idx === buf.va.length) {
    const nextCap = idx * 2
    const nextVa = new Int32Array(nextCap)
    nextVa.set(buf.va)
    buf.va = nextVa
    const nextVb = new Int32Array(nextCap)
    nextVb.set(buf.vb)
    buf.vb = nextVb
    const nextAx = new Float64Array(nextCap)
    nextAx.set(buf.ax)
    buf.ax = nextAx
    const nextAy = new Float64Array(nextCap)
    nextAy.set(buf.ay)
    buf.ay = nextAy
    const nextBx = new Float64Array(nextCap)
    nextBx.set(buf.bx)
    buf.bx = nextBx
    const nextBy = new Float64Array(nextCap)
    nextBy.set(buf.by)
    buf.by = nextBy
  }
  buf.va[idx] = va
  buf.ax[idx] = ax
  buf.ay[idx] = ay
  buf.vb[idx] = vb
  buf.bx[idx] = bx
  buf.by[idx] = by
  buf.count = idx + 1
}

interface ContourSortable {
  contour: ConstantDistanceContour
  minX: number
  minY: number
}

function compareContourSortables(left: ContourSortable, right: ContourSortable): number {
  const levelDiff = left.contour.level - right.contour.level
  if (levelDiff !== 0) return levelDiff
  const minYDiff = left.minY - right.minY
  if (minYDiff !== 0) return minYDiff
  const minXDiff = left.minX - right.minX
  if (minXDiff !== 0) return minXDiff
  const closedDiff = (left.contour.closed ? 0 : 1) - (right.contour.closed ? 0 : 1)
  if (closedDiff !== 0) return closedDiff
  return left.contour.points.length - right.contour.points.length
}

/** Scratch for single-edge crossing resolution without object allocation. */
let crossVertexId = 0
let crossX = 0
let crossY = 0

function resolveEdgeCrossing(
  edge: number,
  level: number,
  col: number,
  row: number,
  width: number,
  cellCount: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  v0: number,
  v1: number,
  v2: number,
  v3: number,
  cornerSnap: number,
): void {
  const cornerBase = 2 * cellCount
  let ax = 0
  let ay = 0
  let bx = 0
  let by = 0
  let av = 0
  let bv = 0
  let aCorner = 0
  let bCorner = 0
  let interiorEdgeId = 0
  let horizontal = true

  switch (edge) {
    case 0:
      ax = x0
      ay = y0
      bx = x1
      by = y0
      av = v0
      bv = v1
      aCorner = cornerBase + row * width + col
      bCorner = aCorner + 1
      interiorEdgeId = row * width + col
      horizontal = true
      break
    case 1:
      ax = x1
      ay = y0
      bx = x1
      by = y1
      av = v1
      bv = v2
      aCorner = cornerBase + row * width + (col + 1)
      bCorner = aCorner + width
      interiorEdgeId = cellCount + row * width + (col + 1)
      horizontal = false
      break
    case 2:
      ax = x1
      ay = y1
      bx = x0
      by = y1
      av = v2
      bv = v3
      aCorner = cornerBase + (row + 1) * width + (col + 1)
      bCorner = aCorner - 1
      interiorEdgeId = (row + 1) * width + col
      horizontal = true
      break
    case 3:
      ax = x0
      ay = y1
      bx = x0
      by = y0
      av = v3
      bv = v0
      aCorner = cornerBase + (row + 1) * width + col
      bCorner = aCorner - width
      interiorEdgeId = cellCount + row * width + col
      horizontal = false
      break
    default:
      throw new Error(`invalid marching-squares edge ${edge}`)
  }

  const range = bv - av
  const t = Math.abs(range) <= 1e-12 ? 0.5 : Math.max(0, Math.min(1, (level - av) / range))
  const px = ax + (bx - ax) * t
  const py = ay + (by - ay) * t
  crossX = px
  crossY = py
  if (horizontal) {
    if (Math.abs(px - ax) <= cornerSnap) crossVertexId = aCorner
    else if (Math.abs(px - bx) <= cornerSnap) crossVertexId = bCorner
    else crossVertexId = interiorEdgeId
  } else {
    if (Math.abs(py - ay) <= cornerSnap) crossVertexId = aCorner
    else if (Math.abs(py - by) <= cornerSnap) crossVertexId = bCorner
    else crossVertexId = interiorEdgeId
  }
}

function appendCellSegments(
  byLevel: Map<number, LevelSegmentBuffer>,
  field: ConstantDistanceField,
  col: number,
  row: number,
  spacing: number,
  fillMedialGaps: boolean,
  cornerSnap: number,
): void {
  const width = field.width
  const cellCount = width * field.height
  const topLeft = row * width + col
  const i0 = topLeft
  const i1 = topLeft + 1
  const i2 = topLeft + width + 1
  const i3 = topLeft + width
  const valid = field.valid
  if (valid[i0] === 0 || valid[i1] === 0 || valid[i2] === 0 || valid[i3] === 0) return

  const distance = field.distance
  const v0 = distance[i0]
  const v1 = distance[i1]
  const v2 = distance[i2]
  const v3 = distance[i3]
  if (!Number.isFinite(v0) || !Number.isFinite(v1) || !Number.isFinite(v2) || !Number.isFinite(v3)) return

  const minimum = Math.min(v0, v1, v2, v3)
  const maximum = Math.max(v0, v1, v2, v3)
  const firstLevel = Math.max(1, Math.ceil(minimum / spacing))
  const lastLevel = Math.floor(maximum / spacing)
  const hasIntegerLevels = lastLevel >= firstLevel

  // When a medial-axis remnant stalls between integer pass levels `k` and
  // `k + 1` with half-width > 0.52 * spacing, opposite sides of level `k` sit
  // > 1.04 * spacing apart. Emit a half-level (`k + 0.5`) closure inside only
  // those cells whose uphill `peakAhead` never reaches `(k + 1) * spacing`.
  let medialHalfKey: number | null = null
  let medialHalfLevel = 0
  if (fillMedialGaps && field.peakAhead) {
    const k = Math.floor(minimum / spacing)
    const lower = k * spacing
    const upper = (k + 1) * spacing
    const half = (k + 0.5) * spacing
    if (minimum < half && maximum >= half) {
      const peakAhead = field.peakAhead
      const maxPeak = Math.max(peakAhead[i0], peakAhead[i1], peakAhead[i2], peakAhead[i3])
      if (maxPeak > lower + 0.52 * spacing && maxPeak < upper) {
        medialHalfKey = k * 2 + 1
        medialHalfLevel = half
      }
    }
  }

  if (!hasIntegerLevels && medialHalfKey === null) return

  const cellSize = field.cellSize
  const x0 = field.originX + (col + 0.5) * cellSize
  const y0 = field.originY + (row + 0.5) * cellSize
  const x1 = x0 + cellSize
  const y1 = y0 + cellSize
  const cellAvg = (v0 + v1 + v2 + v3) / 4

  const emitPair = (buf: LevelSegmentBuffer, level: number, edgeA: number, edgeB: number): void => {
    resolveEdgeCrossing(edgeA, level, col, row, width, cellCount, x0, y0, x1, y1, v0, v1, v2, v3, cornerSnap)
    const va = crossVertexId
    const ax = crossX
    const ay = crossY
    resolveEdgeCrossing(edgeB, level, col, row, width, cellCount, x0, y0, x1, y1, v0, v1, v2, v3, cornerSnap)
    pushLevelSegment(buf, va, ax, ay, crossVertexId, crossX, crossY)
  }

  const emitAtLevel = (levelKey: number, level: number): void => {
    let mask = 0
    if (v0 >= level) mask |= 1
    if (v1 >= level) mask |= 2
    if (v2 >= level) mask |= 4
    if (v3 >= level) mask |= 8
    if (mask === 0 || mask === 15) return
    let buf = byLevel.get(levelKey)
    if (!buf) {
      buf = createLevelSegmentBuffer()
      byLevel.set(levelKey, buf)
    }
    const centreHigh = cellAvg >= level
    switch (mask) {
      case 1: emitPair(buf, level, 3, 0); break
      case 2: emitPair(buf, level, 0, 1); break
      case 3: emitPair(buf, level, 3, 1); break
      case 4: emitPair(buf, level, 1, 2); break
      case 5:
        if (centreHigh) {
          emitPair(buf, level, 0, 1)
          emitPair(buf, level, 2, 3)
        } else {
          emitPair(buf, level, 3, 0)
          emitPair(buf, level, 1, 2)
        }
        break
      case 6: emitPair(buf, level, 0, 2); break
      case 7: emitPair(buf, level, 3, 2); break
      case 8: emitPair(buf, level, 2, 3); break
      case 9: emitPair(buf, level, 0, 2); break
      case 10:
        if (centreHigh) {
          emitPair(buf, level, 3, 0)
          emitPair(buf, level, 1, 2)
        } else {
          emitPair(buf, level, 0, 1)
          emitPair(buf, level, 2, 3)
        }
        break
      case 11: emitPair(buf, level, 1, 2); break
      case 12: emitPair(buf, level, 1, 3); break
      case 13: emitPair(buf, level, 0, 1); break
      case 14: emitPair(buf, level, 3, 0); break
    }
  }

  for (let levelIndex = firstLevel; levelIndex <= lastLevel; levelIndex += 1) {
    emitAtLevel(fillMedialGaps ? levelIndex * 2 : levelIndex, levelIndex * spacing)
  }
  if (medialHalfKey !== null) {
    emitAtLevel(medialHalfKey, medialHalfLevel)
  }
}

interface ContourAdjacencyScratch {
  vertDeg: Int32Array
  vertSeg0: Int32Array
  vertSeg1: Int32Array
  overflow: Map<number, number[]>
  used: Uint8Array
}

function addAdjacencyEndpoint(scratch: ContourAdjacencyScratch, vertexId: number, segmentIndex: number): void {
  const deg = scratch.vertDeg[vertexId]
  if (deg === 0) {
    scratch.vertSeg0[vertexId] = segmentIndex
  } else if (deg === 1) {
    scratch.vertSeg1[vertexId] = segmentIndex
  } else {
    let extra = scratch.overflow.get(vertexId)
    if (!extra) {
      extra = []
      scratch.overflow.set(vertexId, extra)
    }
    extra.push(segmentIndex)
  }
  scratch.vertDeg[vertexId] = deg + 1
}

function nextUnusedIncidentSegment(
  scratch: ContourAdjacencyScratch,
  vertexId: number,
  used: Uint8Array,
): number {
  const deg = scratch.vertDeg[vertexId]
  if (deg === 0) return -1
  const s0 = scratch.vertSeg0[vertexId]
  if (used[s0] === 0) return s0
  if (deg === 1) return -1
  const s1 = scratch.vertSeg1[vertexId]
  if (used[s1] === 0) return s1
  if (deg === 2) return -1
  const extra = scratch.overflow.get(vertexId)
  if (extra) {
    for (let k = 0; k < extra.length; k += 1) {
      const sk = extra[k]
      if (used[sk] === 0) return sk
    }
  }
  return -1
}

function walkSegmentsFlat(
  buf: LevelSegmentBuffer,
  scratch: ContourAdjacencyScratch,
  startSegment: number,
  startAtB: boolean,
): { points: Point[]; closed: boolean; minX: number; minY: number } {
  const { va, vb, ax, ay, bx, by } = buf
  const used = scratch.used
  const firstV = startAtB ? vb[startSegment] : va[startSegment]
  const firstX = startAtB ? bx[startSegment] : ax[startSegment]
  const firstY = startAtB ? by[startSegment] : ay[startSegment]
  let nextV = startAtB ? va[startSegment] : vb[startSegment]
  const nextX = startAtB ? ax[startSegment] : bx[startSegment]
  const nextY = startAtB ? ay[startSegment] : by[startSegment]

  const points: Point[] = [{ x: firstX, y: firstY }, { x: nextX, y: nextY }]
  let minX = Math.min(firstX, nextX)
  let minY = Math.min(firstY, nextY)
  used[startSegment] = 1

  while (true) {
    const segmentIndex = nextUnusedIncidentSegment(scratch, nextV, used)
    if (segmentIndex < 0) break
    used[segmentIndex] = 1
    const fromA = va[segmentIndex] === nextV
    nextV = fromA ? vb[segmentIndex] : va[segmentIndex]
    if (nextV === firstV) {
      return { points, closed: true, minX, minY }
    }
    const px = fromA ? bx[segmentIndex] : ax[segmentIndex]
    const py = fromA ? by[segmentIndex] : ay[segmentIndex]
    if (px < minX) minX = px
    if (py < minY) minY = py
    points.push({ x: px, y: py })
  }
  return { points, closed: false, minX, minY }
}

function joinSegmentsFlat(
  buf: LevelSegmentBuffer,
  scratch: ContourAdjacencyScratch,
  level: number,
  out: ContourSortable[],
): void {
  const count = buf.count
  if (count === 0) return
  if (scratch.used.length < count) {
    scratch.used = new Uint8Array(count)
  } else {
    scratch.used.fill(0, 0, count)
  }
  const { va, vb } = buf
  for (let i = 0; i < count; i += 1) {
    addAdjacencyEndpoint(scratch, va[i], i)
    addAdjacencyEndpoint(scratch, vb[i], i)
  }

  const { vertDeg, used } = scratch
  for (let pass = 0; pass < 2; pass += 1) {
    for (let index = 0; index < count; index += 1) {
      if (used[index] !== 0) continue
      const aDegree = vertDeg[va[index]]
      const bDegree = vertDeg[vb[index]]
      const isOpenStart = aDegree === 1 || bDegree === 1
      if ((pass === 0) !== isOpenStart) continue
      const walked = walkSegmentsFlat(buf, scratch, index, bDegree === 1)
      if (walked.points.length >= (walked.closed ? 3 : 2)) {
        out.push({
          contour: { level, points: walked.points, closed: walked.closed },
          minX: walked.minX,
          minY: walked.minY,
        })
      }
    }
  }

  for (let i = 0; i < count; i += 1) {
    vertDeg[va[i]] = 0
    vertDeg[vb[i]] = 0
  }
  if (scratch.overflow.size > 0) scratch.overflow.clear()
}

export function extractConstantDistanceContours(
  field: ConstantDistanceField,
  spacing: number,
  options?: { fillMedialGaps?: boolean },
): ConstantDistanceContour[] {
  if (!(spacing > 0) || !Number.isFinite(spacing)) return []
  const fillMedialGaps = Boolean(options?.fillMedialGaps)
  const tolerance = Math.max(field.cellSize * 1e-7, 1e-9)
  const cornerSnap = Math.min(0.5 * tolerance, 0.25 * field.cellSize)
  const byLevel = new Map<number, LevelSegmentBuffer>()
  for (let row = 0; row + 1 < field.height; row += 1) {
    for (let col = 0; col + 1 < field.width; col += 1) {
      appendCellSegments(byLevel, field, col, row, spacing, fillMedialGaps, cornerSnap)
    }
  }
  if (byLevel.size === 0) return []

  const totalVertices = 3 * field.width * field.height
  let maxSegs = 0
  for (const buf of byLevel.values()) {
    if (buf.count > maxSegs) maxSegs = buf.count
  }
  const scratch: ContourAdjacencyScratch = {
    vertDeg: new Int32Array(totalVertices),
    vertSeg0: new Int32Array(totalVertices),
    vertSeg1: new Int32Array(totalVertices),
    overflow: new Map<number, number[]>(),
    used: new Uint8Array(maxSegs),
  }

  const levelKeys = Array.from(byLevel.keys()).sort((a, b) => a - b)
  const sortable: ContourSortable[] = []
  const levelStep = fillMedialGaps ? 0.5 * spacing : spacing
  for (let i = 0; i < levelKeys.length; i += 1) {
    const levelKey = levelKeys[i]
    const buf = byLevel.get(levelKey)!
    joinSegmentsFlat(buf, scratch, levelKey * levelStep, sortable)
  }
  sortable.sort(compareContourSortables)
  const contours: ConstantDistanceContour[] = new Array(sortable.length)
  for (let i = 0; i < sortable.length; i += 1) {
    contours[i] = sortable[i].contour
  }
  return contours
}

const DIJKSTRA_NEIGHBORS: ReadonlyArray<readonly [number, number]> = [
  [-1, 0], [1, 0], [0, -1], [0, 1],
  [-1, -1], [1, -1], [-1, 1], [1, 1],
  [-2, -1], [-2, 1], [2, -1], [2, 1],
  [-1, -2], [1, -2], [-1, 2], [1, 2],
]

const NEIGHBOR_DX = new Int8Array(DIJKSTRA_NEIGHBORS.map(([dx]) => dx))
const NEIGHBOR_DY = new Int8Array(DIJKSTRA_NEIGHBORS.map(([, dy]) => dy))
const NEIGHBOR_XY_MULT = new Float64Array(DIJKSTRA_NEIGHBORS.map(([dx, dy]) => Math.hypot(dx, dy)))

interface PriorityDistanceQueue {
  readonly empty: boolean
  addOrDecrease(node: number): void
  pop(): number
}

class DistanceHeap implements PriorityDistanceQueue {
  private readonly distance: Float64Array
  private readonly nodes: Int32Array
  private readonly positions: Int32Array
  private size = 0

  constructor(distance: Float64Array) {
    this.distance = distance
    this.nodes = new Int32Array(distance.length)
    this.positions = new Int32Array(distance.length)
    this.positions.fill(-1)
  }

  get empty(): boolean {
    return this.size === 0
  }

  addOrDecrease(node: number): void {
    const existing = this.positions[node]
    if (existing >= 0) {
      this.siftUp(existing)
      return
    }
    const at = this.size
    this.size += 1
    this.nodes[at] = node
    this.positions[node] = at
    this.siftUp(at)
  }

  pop(): number {
    const root = this.nodes[0]
    this.size -= 1
    this.positions[root] = -1
    if (this.size > 0) {
      const replacement = this.nodes[this.size]
      this.nodes[0] = replacement
      this.positions[replacement] = 0
      this.siftDown(0)
    }
    return root
  }

  private before(left: number, right: number): boolean {
    const leftDistance = this.distance[left]
    const rightDistance = this.distance[right]
    return leftDistance < rightDistance || (leftDistance === rightDistance && left < right)
  }

  private swap(left: number, right: number): void {
    const leftNode = this.nodes[left]
    const rightNode = this.nodes[right]
    this.nodes[left] = rightNode
    this.nodes[right] = leftNode
    this.positions[leftNode] = right
    this.positions[rightNode] = left
  }

  private siftUp(start: number): void {
    let at = start
    while (at > 0) {
      const parent = (at - 1) >> 1
      if (!this.before(this.nodes[at], this.nodes[parent])) break
      this.swap(at, parent)
      at = parent
    }
  }

  private siftDown(start: number): void {
    let at = start
    while (true) {
      const left = at * 2 + 1
      if (left >= this.size) return
      const right = left + 1
      const best = right < this.size && this.before(this.nodes[right], this.nodes[left]) ? right : left
      if (!this.before(this.nodes[best], this.nodes[at])) return
      this.swap(at, best)
      at = best
    }
  }
}

/**
 * 2-level Dial radix priority queue (Contract 02 §3):
 * - Level 0: growable coarse groups of 64 fine buckets (`Int32Array` doubly-linked list)
 * - Level 1: 64 active fine buckets (`Δw = 0.005`-pass width) with a 64-bit
 *   non-empty bitmask (`fineLow` + `fineHigh`) and FIFO insertion order so
 *   equal-distance boundary seeds pop in deterministic `cellIndex` order.
 */
class DialRadixQueue implements PriorityDistanceQueue {
  private readonly distance: Float64Array
  private readonly invBucketWidth: number
  private readonly nodeBucket: Int32Array
  private readonly prev: Int32Array
  private readonly next: Int32Array
  private readonly fineHeads = new Int32Array(DIAL_FINE_COUNT)
  private readonly fineTails = new Int32Array(DIAL_FINE_COUNT)
  private coarseHeads: Int32Array
  private fineLow = 0
  private fineHigh = 0
  private currentCoarse = 0
  private currentBucket = 0
  private maxCoarse = 0
  private size = 0

  constructor(distance: Float64Array, bucketWidth: number) {
    this.distance = distance
    this.invBucketWidth = 1 / bucketWidth
    const count = distance.length
    this.nodeBucket = new Int32Array(count)
    this.nodeBucket.fill(-1)
    this.prev = new Int32Array(count)
    this.prev.fill(-1)
    this.next = new Int32Array(count)
    this.next.fill(-1)
    this.fineHeads.fill(-1)
    this.fineTails.fill(-1)
    this.coarseHeads = new Int32Array(256)
    this.coarseHeads.fill(-1)
  }

  get empty(): boolean {
    return this.size === 0
  }

  private ensureCoarseCapacity(coarse: number): void {
    if (coarse < this.coarseHeads.length) return
    let nextLen = this.coarseHeads.length
    while (nextLen <= coarse) nextLen *= 2
    const grown = new Int32Array(nextLen)
    grown.fill(-1)
    grown.set(this.coarseHeads)
    this.coarseHeads = grown
  }

  private addToFine(node: number, fine: number): void {
    const tail = this.fineTails[fine]
    if (tail < 0) {
      this.fineHeads[fine] = node
      this.fineTails[fine] = node
      this.prev[node] = -1
      this.next[node] = -1
      if (fine < 32) this.fineLow |= 1 << fine
      else this.fineHigh |= 1 << (fine - 32)
    } else {
      this.next[tail] = node
      this.prev[node] = tail
      this.next[node] = -1
      this.fineTails[fine] = node
    }
  }

  private removeFromFine(node: number, fine: number): void {
    const p = this.prev[node]
    const n = this.next[node]
    if (p >= 0) this.next[p] = n
    else this.fineHeads[fine] = n
    if (n >= 0) this.prev[n] = p
    else this.fineTails[fine] = p
    if (this.fineHeads[fine] < 0) {
      if (fine < 32) this.fineLow &= ~(1 << fine)
      else this.fineHigh &= ~(1 << (fine - 32))
    }
  }

  private addToCoarse(node: number, coarse: number): void {
    this.ensureCoarseCapacity(coarse)
    if (coarse > this.maxCoarse) this.maxCoarse = coarse
    const head = this.coarseHeads[coarse]
    this.prev[node] = -1
    this.next[node] = head
    if (head >= 0) this.prev[head] = node
    this.coarseHeads[coarse] = node
  }

  private removeFromCoarse(node: number, coarse: number): void {
    const p = this.prev[node]
    const n = this.next[node]
    if (p >= 0) this.next[p] = n
    else this.coarseHeads[coarse] = n
    if (n >= 0) this.prev[n] = p
  }

  addOrDecrease(node: number): void {
    const rawBucket = Math.floor(this.distance[node] * this.invBucketWidth)
    const bucket = rawBucket > this.currentBucket ? rawBucket : this.currentBucket
    const oldBucket = this.nodeBucket[node]
    if (oldBucket === bucket) return
    if (oldBucket >= 0) {
      const oldCoarse = oldBucket >> DIAL_FINE_BITS
      if (oldCoarse === this.currentCoarse) {
        this.removeFromFine(node, oldBucket & DIAL_FINE_MASK)
      } else {
        this.removeFromCoarse(node, oldCoarse)
      }
    } else {
      this.size += 1
    }
    this.nodeBucket[node] = bucket
    const newCoarse = bucket >> DIAL_FINE_BITS
    if (newCoarse === this.currentCoarse) {
      this.addToFine(node, bucket & DIAL_FINE_MASK)
    } else {
      this.addToCoarse(node, newCoarse)
    }
  }

  pop(): number {
    while (this.fineLow === 0 && this.fineHigh === 0) {
      this.currentCoarse += 1
      if (this.currentCoarse > this.maxCoarse) {
        return -1
      }
      let node = this.coarseHeads[this.currentCoarse]
      this.coarseHeads[this.currentCoarse] = -1
      while (node >= 0) {
        const nxt = this.next[node]
        this.addToFine(node, this.nodeBucket[node] & DIAL_FINE_MASK)
        node = nxt
      }
    }
    const fine = this.fineLow !== 0
      ? 31 - Math.clz32(this.fineLow & -this.fineLow)
      : 32 + (31 - Math.clz32(this.fineHigh & -this.fineHigh))
    this.currentBucket = (this.currentCoarse << DIAL_FINE_BITS) + fine
    const node = this.fineHeads[fine]
    const n = this.next[node]
    this.fineHeads[fine] = n
    if (n >= 0) {
      this.prev[n] = -1
    } else {
      this.fineTails[fine] = -1
      if (fine < 32) this.fineLow &= ~(1 << fine)
      else this.fineHigh &= ~(1 << (fine - 32))
    }
    this.next[node] = -1
    this.nodeBucket[node] = -1
    this.size -= 1
    return node
  }
}

function isBoundaryCell(grid: ConstantScallopGrid, col: number, row: number): boolean {
  const { width, height, valid } = grid
  if (col === 0 || col + 1 === width || row === 0 || row + 1 === height) return true
  const center = row * width + col
  return valid[center - 1] === 0
    || valid[center + 1] === 0
    || valid[center - width] === 0
    || valid[center + width] === 0
    || valid[center - width - 1] === 0
    || valid[center - width + 1] === 0
    || valid[center + width - 1] === 0
    || valid[center + width + 1] === 0
}

function seedBoundary(grid: ConstantScallopGrid, distance: Float64Array, queue: PriorityDistanceQueue): number {
  let seeds = 0
  for (let row = 0; row < grid.height; row += 1) {
    for (let col = 0; col < grid.width; col += 1) {
      const at = row * grid.width + col
      if (grid.valid[at] === 0 || !isBoundaryCell(grid, col, row)) continue
      distance[at] = 0
      queue.addOrDecrease(at)
      seeds += 1
    }
  }
  return seeds
}

function relaxFromLegacy(
  grid: ConstantScallopGrid,
  distance: Float64Array,
  queue: PriorityDistanceQueue,
  from: number,
): void {
  const fromRow = Math.floor(from / grid.width)
  const fromCol = from - fromRow * grid.width
  const fromZ = grid.cutterLocationZ[from]
  for (const [dx, dy] of DIJKSTRA_NEIGHBORS) {
    const col = fromCol + dx
    const row = fromRow + dy
    if (col < 0 || col >= grid.width || row < 0 || row >= grid.height) continue
    const to = row * grid.width + col
    if (grid.valid[to] === 0) continue
    const dz = grid.cutterLocationZ[to] - fromZ
    const xy = grid.cellSize * Math.hypot(dx, dy)
    const candidate = distance[from] + Math.hypot(xy, dz)
    if (candidate + 1e-12 >= distance[to]) continue
    distance[to] = candidate
    queue.addOrDecrease(to)
  }
}

function relaxFromFast(
  width: number,
  height: number,
  cutterLocationZ: Float64Array,
  valid: Uint8Array,
  distance: Float64Array,
  queue: PriorityDistanceQueue,
  xySqTable: Float64Array,
  from: number,
  localSpacing?: Float32Array | Float64Array,
): void {
  const fromRow = (from / width) | 0
  const fromCol = from - fromRow * width
  const fromZ = cutterLocationZ[from]
  const fromDist = distance[from]
  const fromSpacing = localSpacing ? localSpacing[from] : 0
  for (let k = 0; k < 16; k += 1) {
    const col = fromCol + NEIGHBOR_DX[k]
    if (col < 0 || col >= width) continue
    const row = fromRow + NEIGHBOR_DY[k]
    if (row < 0 || row >= height) continue
    const to = row * width + col
    if (valid[to] === 0) continue
    const dz = cutterLocationZ[to] - fromZ
    const length3d = Math.sqrt(xySqTable[k] + dz * dz)
    const stepCost = localSpacing
      ? length3d / Math.max(1e-12, 0.5 * (fromSpacing + localSpacing[to]))
      : length3d
    const candidate = fromDist + stepCost
    if (candidate + 1e-12 >= distance[to]) continue
    distance[to] = candidate
    queue.addOrDecrease(to)
  }
}

export function buildGeodesicDistanceField(
  grid: ConstantScallopGrid,
  options?: BuildGeodesicDistanceOptions,
): ConstantDistanceField | null {
  const cellCount = grid.width * grid.height
  if (grid.valid.length !== cellCount || grid.cutterLocationZ.length !== cellCount) return null
  const localSpacing = options?.localSpacing
  if (localSpacing && localSpacing.length !== cellCount) return null
  const distance = new Float64Array(cellCount)
  distance.fill(Infinity)
  const queueMode = options?.queueMode
    ?? (cellCount >= FAST_SWEEP_CELL_THRESHOLD
      ? 'fast-sweep'
      : (localSpacing ? 'dial' : 'heap'))
  if (queueMode === 'fast-sweep') {
    const solved = solveFastSweepingGeodesic(grid, {
      localSpacing,
      recordMedialPeaks: options?.recordMedialPeaks,
    })
    if (!solved) return null
    return {
      ...grid,
      distance: solved.distance,
      ...(solved.peakAhead ? { peakAhead: solved.peakAhead } : {}),
    }
  }
  const bucketWidth = options?.bucketWidth !== undefined && options.bucketWidth > 0 && Number.isFinite(options.bucketWidth)
    ? options.bucketWidth
    : localSpacing
      ? DEFAULT_DIAL_BUCKET_PASS
      : DEFAULT_DIAL_BUCKET_PASS * Math.max(1e-9, grid.cellSize)
  const queue: PriorityDistanceQueue = queueMode === 'dial'
    ? new DialRadixQueue(distance, bucketWidth)
    : new DistanceHeap(distance)
  if (seedBoundary(grid, distance, queue) === 0) return null
  const stats = options?.stats
  if (queueMode === 'heap' && !localSpacing) {
    while (!queue.empty) {
      const nextNode = queue.pop()
      if (nextNode < 0) break
      if (stats) stats.pops += 1
      relaxFromLegacy(grid, distance, queue, nextNode)
    }
    return { ...grid, distance }
  }
  const xySqTable = new Float64Array(16)
  for (let k = 0; k < 16; k += 1) {
    const xy = grid.cellSize * NEIGHBOR_XY_MULT[k]
    xySqTable[k] = xy * xy
  }
  const { width, height, cutterLocationZ, valid } = grid
  const recordPeaks = options?.recordMedialPeaks ?? Boolean(localSpacing)
  const popOrder = recordPeaks ? new Int32Array(cellCount) : null
  let popCount = 0
  while (!queue.empty) {
    const nextNode = queue.pop()
    if (nextNode < 0) break
    if (stats) stats.pops += 1
    if (popOrder) {
      popOrder[popCount] = nextNode
      popCount += 1
    }
    relaxFromFast(width, height, cutterLocationZ, valid, distance, queue, xySqTable, nextNode, localSpacing)
  }
  if (!popOrder) {
    return { ...grid, distance }
  }
  const peakAhead = new Float64Array(cellCount)
  for (let p = popCount - 1; p >= 0; p -= 1) {
    const u = popOrder[p]
    const dU = distance[u]
    let best = dU
    const uRow = (u / width) | 0
    const uCol = u - uRow * width
    const uZ = cutterLocationZ[u]
    const uSpacing = localSpacing ? localSpacing[u] : 1
    for (let k = 0; k < 16; k += 1) {
      const col = uCol + NEIGHBOR_DX[k]
      if (col < 0 || col >= width) continue
      const row = uRow + NEIGHBOR_DY[k]
      if (row < 0 || row >= height) continue
      const v = row * width + col
      if (valid[v] === 0) continue
      const dv = distance[v]
      if (dv <= dU) continue
      const dz = cutterLocationZ[v] - uZ
      const len3d = Math.sqrt(xySqTable[k] + dz * dz)
      const stepCost = localSpacing
        ? len3d / Math.max(1e-12, 0.5 * (uSpacing + localSpacing[v]))
        : len3d
      // Follow wavefront normal propagation only (`dw / dCost >= 0.5`); do not
      // walk sideways down a medial-axis ridge where opposing fronts have collided.
      if ((dv - dU) < 0.5 * stepCost) continue
      if (peakAhead[v] > best) {
        best = peakAhead[v]
      }
    }
    peakAhead[u] = best
  }
  return { ...grid, distance, peakAhead }
}
