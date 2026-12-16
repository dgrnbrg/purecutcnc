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

import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  buildGeodesicDistanceField,
  extractConstantDistanceContours,
  type ConstantScallopGrid,
} from './constantScallopField'
import { computeOperationToolpath } from './generateOperation'
import { finishScallopSpacing } from './scallopHeight'
import { createSimulationGrid } from '../simulation/grid'
import { replayItemsIntoGrid } from '../simulation/replay'
import {
  MODEL_DEVIATION_UNINTENDED_LEFTOVER,
  verifyAgainstModel,
} from '../simulation/modelDeviation'
import type { SimulationReplayItem } from '../simulation/types'
import { cpuRatio, runPerfGate } from '../../test/cpuRatio'
import { mixedSlopeHeight, slopeTestMesh, surfaceTestProject } from '../../test/surfaceSlopeFixtures'
import type { ToolpathMove } from './types'
import type { ConstantDistanceField } from './constantScallopField'

const ORACLE_NEIGHBOR_DX = new Int8Array([-1, 1, 0, 0, -1, 1, -1, 1, -2, -2, 2, 2, -1, 1, -1, 1])
const ORACLE_NEIGHBOR_DY = new Int8Array([0, 0, -1, 1, -1, -1, 1, 1, -1, 1, -1, 1, -2, -2, 2, 2])
const ORACLE_NEIGHBOR_XY_MULT = new Float64Array(
  Array.from({ length: 16 }, (_, k) => Math.hypot(ORACLE_NEIGHBOR_DX[k], ORACLE_NEIGHBOR_DY[k])),
)

class ReferenceDistanceHeap {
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

function isOracleBoundaryCell(grid: ConstantScallopGrid, col: number, row: number): boolean {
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

/**
 * Exact binary-heap Dijkstra reference oracle mirroring `relaxFromFast`
 * (`xySqTable` + `Math.sqrt` + flat `NEIGHBOR_DX`/`NEIGHBOR_DY`) so
 * `cpuRatio` isolates `DialRadixQueue` vs binary heap cleanly.
 */
function referenceBinaryHeapGeodesicDistanceField(
  grid: ConstantScallopGrid,
  options?: {
    localSpacing?: Float32Array | Float64Array
    stats?: { pops: number }
  },
): ConstantDistanceField | null {
  const cellCount = grid.width * grid.height
  if (grid.valid.length !== cellCount || grid.cutterLocationZ.length !== cellCount) return null
  const localSpacing = options?.localSpacing
  if (localSpacing && localSpacing.length !== cellCount) return null
  const distance = new Float64Array(cellCount)
  distance.fill(Infinity)
  const queue = new ReferenceDistanceHeap(distance)
  let seeds = 0
  for (let row = 0; row < grid.height; row += 1) {
    for (let col = 0; col < grid.width; col += 1) {
      const at = row * grid.width + col
      if (grid.valid[at] === 0 || !isOracleBoundaryCell(grid, col, row)) continue
      distance[at] = 0
      queue.addOrDecrease(at)
      seeds += 1
    }
  }
  if (seeds === 0) return null
  const xySqTable = new Float64Array(16)
  for (let k = 0; k < 16; k += 1) {
    const xy = grid.cellSize * ORACLE_NEIGHBOR_XY_MULT[k]
    xySqTable[k] = xy * xy
  }
  const { width, height, cutterLocationZ, valid } = grid
  const stats = options?.stats
  const popOrder = localSpacing ? new Int32Array(cellCount) : null
  let popCount = 0
  while (!queue.empty) {
    const nextNode = queue.pop()
    if (nextNode < 0) break
    if (stats) stats.pops += 1
    if (popOrder) {
      popOrder[popCount] = nextNode
      popCount += 1
    }
    const fromRow = (nextNode / width) | 0
    const fromCol = nextNode - fromRow * width
    const fromZ = cutterLocationZ[nextNode]
    const fromDist = distance[nextNode]
    const fromSpacing = localSpacing ? localSpacing[nextNode] : 0
    for (let k = 0; k < 16; k += 1) {
      const col = fromCol + ORACLE_NEIGHBOR_DX[k]
      if (col < 0 || col >= width) continue
      const row = fromRow + ORACLE_NEIGHBOR_DY[k]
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
      const col = uCol + ORACLE_NEIGHBOR_DX[k]
      if (col < 0 || col >= width) continue
      const row = uRow + ORACLE_NEIGHBOR_DY[k]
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
      if ((dv - dU) < 0.5 * stepCost) continue
      if (peakAhead[v] > best) {
        best = peakAhead[v]
      }
    }
    peakAhead[u] = best
  }
  return { ...grid, distance, peakAhead }
}

function buildCurvedScallopGrid(size: number, cellSize: number): {
  grid: ConstantScallopGrid
  localSpacing: Float32Array
  validCount: number
} {
  const len = size * size
  const cutterLocationZ = new Float64Array(len)
  const valid = new Uint8Array(len)
  const localSpacing = new Float32Array(len)
  const cx = (size - 1) * 0.5
  const cy = (size - 1) * 0.5
  const holeRadius = size * 0.14
  const outerRadius = size * 0.48
  let validCount = 0

  for (let row = 0; row < size; row += 1) {
    for (let col = 0; col < size; col += 1) {
      const idx = row * size + col
      const dx = (col - cx) * cellSize
      const dy = (row - cy) * cellSize
      const rCells = Math.hypot(col - cx, row - cy)
      if (rCells > outerRadius || (rCells < holeRadius && col > cx - 4)) {
        cutterLocationZ[idx] = NaN
        valid[idx] = 0
        localSpacing[idx] = 0.5
        continue
      }
      valid[idx] = 1
      validCount += 1
      cutterLocationZ[idx] = 4 + 2.5 * Math.sin(dx * 0.35) * Math.cos(dy * 0.35) + 0.08 * dx
      localSpacing[idx] = 0.25 + 0.55 * (0.5 + 0.5 * Math.sin(dx * 0.5 + dy * 0.3))
    }
  }

  return {
    grid: {
      width: size,
      height: size,
      originX: 0,
      originY: 0,
      cellSize,
      cutterLocationZ,
      valid,
    },
    localSpacing,
    validCount,
  }
}

function cutLengthInRegion(
  moves: readonly ToolpathMove[],
  predicate: (x: number, y: number) => boolean,
): number {
  let total = 0
  for (const move of moves) {
    if (move.kind !== 'cut') continue
    const mx = 0.5 * (move.from.x + move.to.x)
    const my = 0.5 * (move.from.y + move.to.y)
    if (!predicate(mx, my)) continue
    total += Math.hypot(move.to.x - move.from.x, move.to.y - move.from.y, move.to.z - move.from.z)
  }
  return total
}

test('2-level Dial Radix Queue matches binary heap reference oracle within 1e-9 with deterministic pops', () => {
  const { grid, localSpacing, validCount } = buildCurvedScallopGrid(110, 0.25)

  const dialStats = { pops: 0 }
  const heapStats = { pops: 0 }
  const dialField = buildGeodesicDistanceField(grid, {
    localSpacing,
    stats: dialStats,
  })
  const dialAdaptiveRepeat = buildGeodesicDistanceField(grid, {
    localSpacing,
  })
  const heapField = referenceBinaryHeapGeodesicDistanceField(grid, {
    localSpacing,
    stats: heapStats,
  })
  assert.ok(dialField && dialAdaptiveRepeat && heapField)
  assert.deepStrictEqual(dialField.distance, dialAdaptiveRepeat.distance)
  assert.equal(dialStats.pops, heapStats.pops)
  assert.equal(dialStats.pops, validCount)

  let maxDiff = 0
  for (let i = 0; i < grid.valid.length; i += 1) {
    if (grid.valid[i] === 0) continue
    const diff = Math.abs(dialField.distance[i] - heapField.distance[i])
    if (diff > maxDiff) maxDiff = diff
  }
  assert.ok(maxDiff < 1e-9, `expected Dial vs binary-heap oracle distance diff < 1e-9, got ${maxDiff}`)

  // Uniform (physical-length) mode parity & determinism check.
  const dialUniformStats = { pops: 0 }
  const heapUniformStats = { pops: 0 }
  const dialUniform = buildGeodesicDistanceField(grid, {
    stats: dialUniformStats,
  })
  const dialUniformRepeat = buildGeodesicDistanceField(grid)
  const heapUniform = referenceBinaryHeapGeodesicDistanceField(grid, {
    stats: heapUniformStats,
  })
  assert.ok(dialUniform && dialUniformRepeat && heapUniform)
  assert.deepStrictEqual(dialUniform.distance, dialUniformRepeat.distance)
  assert.equal(dialUniformStats.pops, heapUniformStats.pops)
  assert.equal(dialUniformStats.pops, validCount)
  let maxUniformDiff = 0
  for (let i = 0; i < grid.valid.length; i += 1) {
    if (grid.valid[i] === 0) continue
    const diff = Math.abs(dialUniform.distance[i] - heapUniform.distance[i])
    if (diff > maxUniformDiff) maxUniformDiff = diff
  }
  assert.ok(maxUniformDiff < 1e-9, `expected uniform Dial vs binary-heap oracle diff < 1e-9, got ${maxUniformDiff}`)
})

test('Dial Radix Queue cpuRatio speedup and unconditional pop-count check', () => {
  const { grid, localSpacing, validCount } = buildCurvedScallopGrid(240, 0.25)

  const dialStats = { pops: 0 }
  const heapStats = { pops: 0 }
  const dialField = buildGeodesicDistanceField(grid, { localSpacing, stats: dialStats })
  const heapField = referenceBinaryHeapGeodesicDistanceField(grid, { localSpacing, stats: heapStats })
  assert.ok(dialField && heapField)
  assert.equal(dialStats.pops, validCount)
  assert.equal(heapStats.pops, validCount)

  runPerfGate('constantScallop Dial Radix Queue vs binary-heap oracle', () => {
    const measurement = cpuRatio(
      { run: () => { buildGeodesicDistanceField(grid, { localSpacing }) } },
      { run: () => { referenceBinaryHeapGeodesicDistanceField(grid, { localSpacing }) } },
    )
    assert.ok(
      measurement.ratio < 0.85,
      `expected Dial Radix Queue to beat binary-heap oracle (ratio=${measurement.ratio.toFixed(3)}, dial=${measurement.subjectMs.toFixed(2)}ms, heap=${measurement.referenceMs.toFixed(2)}ms)`,
    )
  })
})

test('curvature-weighted Constant Scallop tightens ridge, handles bowl/flat/75° wall, and passes replay + Verify', async () => {
  // Bowl (x~16) + Flat (x~33) + Convex Ridge (x~51) + 75° Wall (x>=66)
  const cy = 11.5
  const bowlFlatRidgeWall = (x: number, y: number): number => {
    const base = 6.5
    const rBowl = Math.hypot(x - 16, y - cy)
    if (rBowl < 7.5) {
      return base - 1.8 * 0.5 * (1 + Math.cos((Math.PI * rBowl) / 7.5))
    }
    const dRidge = Math.abs(x - 51)
    if (dRidge < 6.5) {
      return base + 3.0 * 0.5 * (1 + Math.cos((Math.PI * dRidge) / 6.5))
    }
    if (x >= 66) {
      return base + Math.min(8, (x - 66) * Math.tan((75 * Math.PI) / 180))
    }
    return base
  }

  const mesh = slopeTestMesh(bowlFlatRidgeWall, 84, 23, 0.25)
  const hTarget = 0.08
  const toolDiameter = 4
  const { project: adaptiveProject, operation: adaptiveOp } = surfaceTestProject(mesh, toolDiameter)
  adaptiveOp.pocketPattern = 'constant_scallop'
  adaptiveOp.finishScallopHeight = hTarget

  const { project: uniformProject, operation: uniformOp } = surfaceTestProject(mesh, toolDiameter)
  uniformOp.pocketPattern = 'constant_scallop'
  const sFlat = finishScallopSpacing(adaptiveOp, adaptiveProject.tools[0])
  assert.ok(sFlat !== null && sFlat > 0)
  uniformOp.stepover = sFlat / toolDiameter

  const adaptiveEnvelope = computeOperationToolpath(adaptiveProject, adaptiveOp)
  const uniformEnvelope = computeOperationToolpath(uniformProject, uniformOp)
  assert.ok(adaptiveEnvelope && uniformEnvelope)
  const adaptiveResult = adaptiveEnvelope.result
  const uniformResult = uniformEnvelope.result
  assert.ok(adaptiveResult.moves.length > 0)
  assert.ok(uniformResult.moves.length > 0)

  // Verify adaptive tightens on the Convex Ridge crest relative to uniform sFlat.
  const ridgePred = (x: number, y: number) => Math.abs(x - 51) <= 2.5 && y >= 4 && y <= 19
  const adaptiveRidgeLen = cutLengthInRegion(adaptiveResult.moves, ridgePred)
  const uniformRidgeLen = cutLengthInRegion(uniformResult.moves, ridgePred)

  assert.ok(
    adaptiveRidgeLen > uniformRidgeLen * 1.10,
    `expected adaptive ridge cut length (${adaptiveRidgeLen.toFixed(2)}) > 1.10x uniform (${uniformRidgeLen.toFixed(2)})`,
  )

  const replayItem: SimulationReplayItem = {
    operationId: adaptiveOp.id,
    operationName: adaptiveOp.name,
    toolRef: adaptiveProject.tools[0].id,
    toolType: adaptiveProject.tools[0].type,
    toolRadius: adaptiveProject.tools[0].diameter / 2,
    vBitAngle: null,
    toolpath: adaptiveResult,
  }

  // Direct replayItemsIntoGrid check
  const grid = createSimulationGrid(adaptiveProject, { targetLongAxisCells: 300 })
  const directReplay = replayItemsIntoGrid(grid, [replayItem])
  assert.ok(directReplay.processedMoveCount > 0)

  // Full modelDeviation.ts Verify oracle across Bowl, Flat, Convex Ridge, and 75° Wall
  const verification = await verifyAgainstModel({
    project: adaptiveProject,
    items: [replayItem],
    detailCells: 300,
  })
  assert.equal(verification.status, 'verified')
  assert.equal(verification.summary.gougeCells, 0, 'expected zero gouge cells')

  const checkRegion = (name: string, pred: (x: number, y: number) => boolean, maxAllowedDev?: number) => {
    let unintended = 0
    let maxDev = Number.NEGATIVE_INFINITY
    let cells = 0
    for (let r = 0; r < verification.grid.rows; r += 1) {
      const y = verification.grid.originY + (r + 0.5) * verification.grid.cellSize
      for (let c = 0; c < verification.grid.cols; c += 1) {
        const x = verification.grid.originX + (c + 0.5) * verification.grid.cellSize
        if (!pred(x, y)) continue
        cells += 1
        const idx = r * verification.grid.cols + c
        if (verification.deviation[idx] > maxDev) maxDev = verification.deviation[idx]
        if (verification.cellClasses[idx] === MODEL_DEVIATION_UNINTENDED_LEFTOVER) unintended += 1
      }
    }
    assert.ok(cells > 0, `expected non-empty region ${name}`)
    assert.equal(unintended, 0, `expected 0 unintended leftover cells in ${name}, got ${unintended}`)
    if (maxAllowedDev !== undefined) {
      assert.ok(maxDev <= maxAllowedDev, `expected ${name} maxDev (${maxDev.toFixed(4)}) <= ${maxAllowedDev.toFixed(4)}`)
    }
  }

  checkRegion('bowl', (x, y) => Math.hypot(x - 16, y - cy) <= 6)
  checkRegion('flat', (x, y) => x >= 26 && x <= 40 && y >= 4 && y <= 19, hTarget * 1.1)
  checkRegion('convex ridge', (x, y) => Math.abs(x - 51) <= 4 && y >= 4 && y <= 19, hTarget * 1.1)
  checkRegion('75° wall', (x, y) => x >= 66.5 && x <= 68.2 && y >= 4 && y <= 19)
})

test('legacy byte-identity when finishScallopHeight is undefined', () => {
  const mesh = slopeTestMesh(mixedSlopeHeight, 60, 24, 0.5)
  const { project: p1, operation: op1 } = surfaceTestProject(mesh, 4)
  op1.pocketPattern = 'constant_scallop'
  op1.stepover = 0.25
  op1.finishScallopHeight = undefined

  const { project: p2, operation: op2 } = surfaceTestProject(mesh, 4)
  op2.pocketPattern = 'constant_scallop'
  op2.stepover = 0.25
  delete op2.finishScallopHeight

  const r1 = computeOperationToolpath(p1, op1)
  const r2 = computeOperationToolpath(p2, op2)
  assert.ok(r1 && r2)
  assert.deepStrictEqual(r1.result.moves, r2.result.moves)
  assert.deepStrictEqual(r1.result.bounds, r2.result.bounds)
  assert.deepStrictEqual(r1.result.warnings, r2.result.warnings)

  // Also ensure extractConstantDistanceContours with default Dial path produces finite valid contours
  const { grid } = buildCurvedScallopGrid(40, 0.5)
  const field = buildGeodesicDistanceField(grid)
  assert.ok(field)
  const contours = extractConstantDistanceContours(field, 1.0)
  assert.ok(contours.length > 0)
})
