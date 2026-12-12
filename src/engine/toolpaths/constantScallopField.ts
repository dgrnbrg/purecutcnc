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
   * Priority queue implementation: `'dial'` (2-level Dial radix queue with
   * `Δw = 0.005`-pass buckets) or `'heap'` (binary `DistanceHeap`).
   * Defaults to `'dial'` when `localSpacing` is provided and `'heap'` when
   * omitted so unconfigured legacy runs remain 100% byte-identical.
   */
  queueMode?: 'dial' | 'heap'
  /** Override bucket width for `'dial'` mode (defaults to `0.005` pass units). */
  bucketWidth?: number
  /** Optional pop counter / observer for deterministic work-count tests. */
  stats?: { pops: number }
  /** Record `peakAhead` uphill maxima so `extractConstantDistanceContours(..., { fillMedialGaps: true })` can bridge medial-axis gaps > 1 pass. */
  recordMedialPeaks?: boolean
}

const DEFAULT_DIAL_BUCKET_PASS = 0.005
const DIAL_FINE_BITS = 6
const DIAL_FINE_COUNT = 1 << DIAL_FINE_BITS
const DIAL_FINE_MASK = DIAL_FINE_COUNT - 1

interface Segment {
  a: Point
  b: Point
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
      const parent = Math.floor((at - 1) / 2)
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
  const queueMode = options?.queueMode ?? (localSpacing ? 'dial' : 'heap')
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

function interpolatePoint(
  a: Point,
  b: Point,
  aValue: number,
  bValue: number,
  level: number,
): Point {
  const range = bValue - aValue
  const t = Math.abs(range) <= 1e-12 ? 0.5 : Math.max(0, Math.min(1, (level - aValue) / range))
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t }
}

function edgePoint(points: readonly Point[], values: readonly number[], edge: number, level: number): Point {
  switch (edge) {
    case 0: return interpolatePoint(points[0], points[1], values[0], values[1], level)
    case 1: return interpolatePoint(points[1], points[2], values[1], values[2], level)
    case 2: return interpolatePoint(points[2], points[3], values[2], values[3], level)
    case 3: return interpolatePoint(points[3], points[0], values[3], values[0], level)
    default: throw new Error(`invalid marching-squares edge ${edge}`)
  }
}

function edgePairs(mask: number, centreHigh: boolean): ReadonlyArray<readonly [number, number]> {
  switch (mask) {
    case 1: return [[3, 0]]
    case 2: return [[0, 1]]
    case 3: return [[3, 1]]
    case 4: return [[1, 2]]
    case 5: return centreHigh ? [[0, 1], [2, 3]] : [[3, 0], [1, 2]]
    case 6: return [[0, 2]]
    case 7: return [[3, 2]]
    case 8: return [[2, 3]]
    case 9: return [[0, 2]]
    case 10: return centreHigh ? [[3, 0], [1, 2]] : [[0, 1], [2, 3]]
    case 11: return [[1, 2]]
    case 12: return [[1, 3]]
    case 13: return [[0, 1]]
    case 14: return [[3, 0]]
    default: return []
  }
}

function appendCellSegments(
  byLevel: Map<number, Segment[]>,
  field: ConstantDistanceField,
  col: number,
  row: number,
  spacing: number,
  fillMedialGaps: boolean,
): void {
  const topLeft = row * field.width + col
  const indices = [topLeft, topLeft + 1, topLeft + field.width + 1, topLeft + field.width]
  if (indices.some((at) => field.valid[at] === 0 || !Number.isFinite(field.distance[at]))) return
  const values = indices.map((at) => field.distance[at])
  const minimum = Math.min(...values)
  const maximum = Math.max(...values)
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
      let maxPeak = 0
      for (const at of indices) {
        const p = field.peakAhead[at]
        if (p > maxPeak) maxPeak = p
      }
      if (maxPeak > lower + 0.52 * spacing && maxPeak < upper) {
        medialHalfKey = k * 2 + 1
        medialHalfLevel = half
      }
    }
  }

  if (!hasIntegerLevels && medialHalfKey === null) return
  const x = field.originX + (col + 0.5) * field.cellSize
  const y = field.originY + (row + 0.5) * field.cellSize
  const points = [
    { x, y },
    { x: x + field.cellSize, y },
    { x: x + field.cellSize, y: y + field.cellSize },
    { x, y: y + field.cellSize },
  ]
  const emitAtLevel = (levelKey: number, level: number): void => {
    let mask = 0
    for (let corner = 0; corner < 4; corner += 1) {
      if (values[corner] >= level) mask |= 1 << corner
    }
    const centreHigh = (values[0] + values[1] + values[2] + values[3]) / 4 >= level
    const segments = byLevel.get(levelKey) ?? []
    for (const [aEdge, bEdge] of edgePairs(mask, centreHigh)) {
      segments.push({
        a: edgePoint(points, values, aEdge, level),
        b: edgePoint(points, values, bEdge, level),
      })
    }
    if (segments.length > 0) byLevel.set(levelKey, segments)
  }
  for (let levelIndex = firstLevel; levelIndex <= lastLevel; levelIndex += 1) {
    emitAtLevel(fillMedialGaps ? levelIndex * 2 : levelIndex, levelIndex * spacing)
  }
  if (medialHalfKey !== null) {
    emitAtLevel(medialHalfKey, medialHalfLevel)
  }
}

function pointKey(point: Point, tolerance: number): string {
  return `${Math.round(point.x / tolerance)}:${Math.round(point.y / tolerance)}`
}

function buildAdjacency(segments: Segment[], tolerance: number): Map<string, number[]> {
  const adjacency = new Map<string, number[]>()
  const append = (point: Point, segmentIndex: number): void => {
    const key = pointKey(point, tolerance)
    const entries = adjacency.get(key) ?? []
    entries.push(segmentIndex)
    adjacency.set(key, entries)
  }
  segments.forEach((segment, index) => {
    append(segment.a, index)
    append(segment.b, index)
  })
  return adjacency
}

function walkSegments(
  segments: Segment[],
  adjacency: Map<string, number[]>,
  used: Uint8Array,
  startSegment: number,
  startAtB: boolean,
  tolerance: number,
): { points: Point[]; closed: boolean } {
  const first = startAtB ? segments[startSegment].b : segments[startSegment].a
  let next = startAtB ? segments[startSegment].a : segments[startSegment].b
  const points = [first, next]
  used[startSegment] = 1
  while (true) {
    const candidates = adjacency.get(pointKey(next, tolerance)) ?? []
    const segmentIndex = candidates.find((candidate) => used[candidate] === 0)
    if (segmentIndex === undefined) break
    used[segmentIndex] = 1
    const segment = segments[segmentIndex]
    next = pointKey(segment.a, tolerance) === pointKey(next, tolerance) ? segment.b : segment.a
    if (pointKey(next, tolerance) === pointKey(first, tolerance)) {
      return { points, closed: true }
    }
    points.push(next)
  }
  return { points, closed: false }
}

function joinSegments(segments: Segment[], tolerance: number): Array<{ points: Point[]; closed: boolean }> {
  const adjacency = buildAdjacency(segments, tolerance)
  const used = new Uint8Array(segments.length)
  const contours: Array<{ points: Point[]; closed: boolean }> = []
  for (let pass = 0; pass < 2; pass += 1) {
    for (let index = 0; index < segments.length; index += 1) {
      if (used[index] !== 0) continue
      const aDegree = adjacency.get(pointKey(segments[index].a, tolerance))?.length ?? 0
      const bDegree = adjacency.get(pointKey(segments[index].b, tolerance))?.length ?? 0
      const isOpenStart = aDegree === 1 || bDegree === 1
      if ((pass === 0) !== isOpenStart) continue
      const contour = walkSegments(segments, adjacency, used, index, bDegree === 1, tolerance)
      if (contour.points.length >= (contour.closed ? 3 : 2)) contours.push(contour)
    }
  }
  return contours
}

function contourSortKey(contour: ConstantDistanceContour): readonly number[] {
  let minX = Infinity
  let minY = Infinity
  for (const point of contour.points) {
    minX = Math.min(minX, point.x)
    minY = Math.min(minY, point.y)
  }
  return [contour.level, minY, minX, contour.closed ? 0 : 1]
}

function compareContours(left: ConstantDistanceContour, right: ConstantDistanceContour): number {
  const leftKey = contourSortKey(left)
  const rightKey = contourSortKey(right)
  for (let index = 0; index < leftKey.length; index += 1) {
    const difference = leftKey[index] - rightKey[index]
    if (difference !== 0) return difference
  }
  return left.points.length - right.points.length
}

export function extractConstantDistanceContours(
  field: ConstantDistanceField,
  spacing: number,
  options?: { fillMedialGaps?: boolean },
): ConstantDistanceContour[] {
  if (!(spacing > 0) || !Number.isFinite(spacing)) return []
  const fillMedialGaps = Boolean(options?.fillMedialGaps)
  const byLevel = new Map<number, Segment[]>()
  for (let row = 0; row + 1 < field.height; row += 1) {
    for (let col = 0; col + 1 < field.width; col += 1) {
      appendCellSegments(byLevel, field, col, row, spacing, fillMedialGaps)
    }
  }
  const contours: ConstantDistanceContour[] = []
  const tolerance = Math.max(field.cellSize * 1e-7, 1e-9)
  const levelStep = fillMedialGaps ? 0.5 * spacing : spacing
  for (const [levelKey, segments] of [...byLevel.entries()].sort((a, b) => a[0] - b[0])) {
    for (const contour of joinSegments(segments, tolerance)) {
      contours.push({ level: levelKey * levelStep, ...contour })
    }
  }
  return contours.sort(compareContours)
}
