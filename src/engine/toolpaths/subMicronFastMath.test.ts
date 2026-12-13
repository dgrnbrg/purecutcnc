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
 * Tests for WS-10B Sub-Micron (`<= 0.5 um`) Fast-Math Tier:
 * - `toConservativeUpperF32` exact IEEE-754 `+2 ULP` upward rounding across
 *   negative, `-0`/`+0`, subnormal, normal, and boundary floats (1M-value fuzz).
 * - Blelloch `O(log N)` prefix-union and balanced tree union vs sequential
 *   reduction.
 * - 4-sweep Fast-Sweeping geodesic solver vs 16-neighbor Dijkstra (`<= 0.5 um`
 *   contour Hausdorff distance, `< 0.2 um` convergence residual, 0 gouges).
 * - `runPerfGate` / `cpuRatio()` performance gate per `docs/PERF_ASSERTIONS.md`.
 *
 * Run with: npx tsx src/engine/toolpaths/subMicronFastMath.test.ts
 */

import assert from 'node:assert/strict'
import ClipperLib from 'clipper-lib'

import { cpuRatio, runPerfGate } from '../../test/cpuRatio'
import { unionPathsWasm } from '../clipperWasm'
import {
  buildGeodesicDistanceField,
  extractConstantDistanceContours,
  type ConstantDistanceContour,
  type ConstantScallopGrid,
} from './constantScallopField'
import {
  binaryTreeReduce,
  blellochPrefixScan,
  blellochPrefixUnionClipperPaths,
  blellochUnionClipperPaths,
  solveFastSweepingGeodesic,
  toConservativeUpperF32,
  toConservativeUpperF32Grid,
} from './fastSweepingGeodesic'
import { DEFAULT_CLIPPER_SCALE } from './geometry'
import { parallelUnionClipperPaths } from './linkedRest'
import type { ClipperPath } from './types'

function polygonAreaSum(paths: readonly ClipperPath[]): number {
  let area = 0
  for (const p of paths) {
    area += ClipperLib.Clipper.Area(p)
  }
  return Math.abs(area) / (DEFAULT_CLIPPER_SCALE * DEFAULT_CLIPPER_SCALE)
}

function pointToPolylineDist(px: number, py: number, pts: readonly { x: number; y: number }[], closed: boolean): number {
  let best = Infinity
  const segCount = closed ? pts.length : pts.length - 1
  for (let i = 0; i < segCount; i += 1) {
    const a = pts[i]
    const b = pts[(i + 1) % pts.length]
    const dx = b.x - a.x
    const dy = b.y - a.y
    const lenSq = dx * dx + dy * dy
    const t = lenSq > 0 ? Math.max(0, Math.min(1, ((px - a.x) * dx + (py - a.y) * dy) / lenSq)) : 0
    const cx = a.x + t * dx
    const cy = a.y + t * dy
    const d = Math.hypot(px - cx, py - cy)
    if (d < best) best = d
  }
  return best
}

function contourHausdorffDistance(
  left: readonly ConstantDistanceContour[],
  right: readonly ConstantDistanceContour[],
): number {
  if (left.length === 0 && right.length === 0) return 0
  if (left.length === 0 || right.length === 0) return Infinity

  const maxDirected = (a: readonly ConstantDistanceContour[], b: readonly ConstantDistanceContour[]): number => {
    let worst = 0
    for (const ca of a) {
      const sameLevel = b.filter((cb) => Math.abs(cb.level - ca.level) <= 1e-9)
      if (sameLevel.length === 0) return Infinity
      for (const p of ca.points) {
        let best = Infinity
        for (const cb of sameLevel) {
          const d = pointToPolylineDist(p.x, p.y, cb.points, cb.closed)
          if (d < best) best = d
        }
        if (best > worst) worst = best
      }
    }
    return worst
  }

  return Math.max(maxDirected(left, right), maxDirected(right, left))
}

function makeSurfaceGrid(
  width: number,
  height: number,
  cellSize: number,
  zAt: (x: number, y: number, col: number, row: number) => number,
  validAt?: (col: number, row: number) => boolean,
): ConstantScallopGrid {
  const len = width * height
  const cutterLocationZ = new Float64Array(len)
  const valid = new Uint8Array(len)
  for (let row = 0; row < height; row += 1) {
    const y = (row + 0.5) * cellSize
    for (let col = 0; col < width; col += 1) {
      const x = (col + 0.5) * cellSize
      const idx = row * width + col
      if (validAt && !validAt(col, row)) {
        valid[idx] = 0
        cutterLocationZ[idx] = Number.NaN
      } else {
        valid[idx] = 1
        cutterLocationZ[idx] = zAt(x, y, col, row)
      }
    }
  }
  return { width, height, originX: 0, originY: 0, cellSize, cutterLocationZ, valid }
}

function testConservativeUpperF32(): void {
  // Explicit edge values including Planted Mutation 1 negative-Z oracle.
  const edgeCases = [
    -3.4028235677973366e+38,
    -3.4028234663852886e+38,
    -1000.123456789,
    -12.3456789,
    -1.17549435e-38,
    -1.401298464324817e-45,
    -1e-300,
    -0,
    +0,
    1e-300,
    1.401298464324817e-45,
    1.17549435e-38,
    12.3456789,
    500.987654321,
    3.4028234663852886e+38,
  ]

  let prev = Number.NEGATIVE_INFINITY
  for (const z of edgeCases) {
    const up = toConservativeUpperF32(z)
    assert.ok(up >= z, `toConservativeUpperF32(${z}) = ${up} undercut input`)
    assert.ok(up > z || up === Number.POSITIVE_INFINITY, `toConservativeUpperF32(${z}) must round strictly upward`)
    assert.equal(Math.fround(up), up, `result ${up} must be exact IEEE-754 float32`)
    assert.ok(up >= prev, `monotonicity broken: ${up} < ${prev} at z=${z}`)
    prev = up
  }

  // Negative-float sign-bit regression guard (Planted Mutation 1).
  const negZ = -12.3456789
  const negUp = toConservativeUpperF32(negZ)
  assert.ok(negUp >= negZ, `negative float ${negZ} rounded downward to ${negUp}`)
  assert.ok(negUp > Math.fround(negZ), `negative float ${negZ} did not step upward past Math.fround`)
  assert.ok(negUp - negZ <= 1e-5, `excessive negative lift ${negUp - negZ}`)

  // Non-finite preservation.
  assert.ok(Number.isNaN(toConservativeUpperF32(Number.NaN)))
  assert.equal(toConservativeUpperF32(Number.POSITIVE_INFINITY), Number.POSITIVE_INFINITY)
  assert.equal(toConservativeUpperF32(Number.NEGATIVE_INFINITY), Number.NEGATIVE_INFINITY)

  // 1,000,000-value fuzz in [-500, 500] mm: zero undercuts and <= 1e-4 mm lift.
  let state = 0x12345678
  let maxLift = 0
  for (let i = 0; i < 1_000_000; i += 1) {
    state = (state * 1664525 + 1013904223) >>> 0
    const u0 = state / 4294967296
    state = (state * 1664525 + 1013904223) >>> 0
    const u1 = state / 4294967296
    const z = (u0 + u1 * 1e-7 - 0.5) * 1000
    const up = toConservativeUpperF32(z)
    if (!(up >= z)) {
      assert.fail(`fuzz sample ${i}: z=${z} undercut to ${up}`)
    }
    const lift = up - z
    if (lift > maxLift) maxLift = lift
    assert.ok(lift <= 1e-4, `fuzz sample ${i}: lift ${lift} > 1e-4 mm at z=${z}`)
  }
  assert.ok(maxLift > 0 && maxLift <= 1e-4, `maxLift=${maxLift}`)
}

function testBlellochUnionTree(): void {
  // Pure algebraic associativity & Blelloch inclusive prefix scan.
  const nums = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5]
  const treeSum = binaryTreeReduce(nums, 0, (a, b) => a + b)
  assert.equal(treeSum, nums.reduce((a, b) => a + b, 0))

  const prefixSums = blellochPrefixScan(nums, 0, (a, b) => a + b)
  const expectedPrefix: number[] = []
  let acc = 0
  for (const x of nums) {
    acc += x
    expectedPrefix.push(acc)
  }
  assert.deepEqual(prefixSums, expectedPrefix)

  // Polygon union parity: 24 overlapping + disjoint squares/islands.
  const rect = (x0: number, y0: number, x1: number, y1: number): ClipperPath => [
    { X: Math.round(x0 * DEFAULT_CLIPPER_SCALE), Y: Math.round(y0 * DEFAULT_CLIPPER_SCALE) },
    { X: Math.round(x1 * DEFAULT_CLIPPER_SCALE), Y: Math.round(y0 * DEFAULT_CLIPPER_SCALE) },
    { X: Math.round(x1 * DEFAULT_CLIPPER_SCALE), Y: Math.round(y1 * DEFAULT_CLIPPER_SCALE) },
    { X: Math.round(x0 * DEFAULT_CLIPPER_SCALE), Y: Math.round(y1 * DEFAULT_CLIPPER_SCALE) },
  ]
  const groups: ClipperPath[][] = []
  for (let i = 0; i < 24; i += 1) {
    const cx = (i % 6) * 4
    const cy = Math.floor(i / 6) * 4
    groups.push([rect(cx, cy, cx + 5.5, cy + 5.5)])
  }

  let seqUnion: ClipperPath[] = []
  for (const g of groups) {
    seqUnion = unionPathsWasm([...seqUnion, ...g])
  }
  const treeUnion = blellochUnionClipperPaths(groups)
  const linkedUnion = parallelUnionClipperPaths(groups)
  const seqArea = polygonAreaSum(seqUnion)
  const treeArea = polygonAreaSum(treeUnion)
  const linkedArea = polygonAreaSum(linkedUnion)
  assert.ok(Math.abs(treeArea - seqArea) < 1e-4, `Blelloch union area ${treeArea} != seq ${seqArea}`)
  assert.ok(Math.abs(linkedArea - seqArea) < 1e-4, `Linked parallel union area ${linkedArea} != seq ${seqArea}`)

  // Determinism check on repeated calls.
  assert.deepEqual(blellochUnionClipperPaths(groups), treeUnion)

  // Prefix-union layers check.
  const prefixLayers = blellochPrefixUnionClipperPaths(groups.slice(0, 8))
  assert.equal(prefixLayers.length, 8)
  let runSeq: ClipperPath[] = []
  for (let i = 0; i < 8; i += 1) {
    runSeq = unionPathsWasm([...runSeq, ...groups[i]])
    const diff = Math.abs(polygonAreaSum(prefixLayers[i]) - polygonAreaSum(runSeq))
    assert.ok(diff < 1e-4, `prefix layer ${i} area diff ${diff}`)
  }
}

function testFastSweepingVsDijkstraOracle(): void {
  const fixtures: Array<{ name: string; grid: ConstantScallopGrid; spacing: number }> = [
    {
      name: '0-deg flat',
      grid: makeSurfaceGrid(49, 49, 0.25, () => 2.0),
      spacing: 1.0,
    },
    {
      name: '30-deg ramp',
      grid: makeSurfaceGrid(55, 55, 0.25, (x) => 1.0 + x * Math.tan((30 * Math.PI) / 180)),
      spacing: 1.2,
    },
    {
      name: '45-deg ramp',
      grid: makeSurfaceGrid(55, 55, 0.25, (x, y) => 0.5 + 0.70710678 * (x + y)),
      spacing: 1.4,
    },
    {
      name: 'dome',
      grid: makeSurfaceGrid(61, 61, 0.25, (x, y) => {
        const dx = x - 7.625
        const dy = y - 7.625
        return 8.0 - 0.08 * (dx * dx + dy * dy)
      }),
      spacing: 1.2,
    },
    {
      name: 'saddle with island hole',
      grid: makeSurfaceGrid(
        61,
        61,
        0.25,
        (x, y) => 5.0 + 0.06 * ((x - 7.625) ** 2 - (y - 7.625) ** 2),
        (col, row) => Math.hypot(col - 30, row - 30) > 6 && Math.hypot(col - 30, row - 30) < 28,
      ),
      spacing: 1.1,
    },
  ]

  for (const fx of fixtures) {
    const dijkstra = buildGeodesicDistanceField(fx.grid, { queueMode: 'heap' })
    assert.ok(dijkstra, `${fx.name}: dijkstra field`)

    const sweepStats = { sweeps: 0, iterations: 0, maxResidual: Infinity }
    const sweep = solveFastSweepingGeodesic(fx.grid, {
      convergenceTol: 1e-7,
      stats: sweepStats,
    })
    assert.ok(sweep, `${fx.name}: fast-sweeping field`)
    assert.ok(sweepStats.maxResidual < 0.0002, `${fx.name}: residual ${sweepStats.maxResidual} >= 0.2 um`)

    const sweepUpperF32 = solveFastSweepingGeodesic(fx.grid, {
      useUpperF32Z: true,
      convergenceTol: 1e-7,
    })
    assert.ok(sweepUpperF32, `${fx.name}: upper-f32 fast-sweeping field`)

    const sweepParallel = solveFastSweepingGeodesic(fx.grid, {
      parallelQuadrants: true,
      convergenceTol: 1e-7,
    })
    assert.ok(sweepParallel, `${fx.name}: parallel quadrant fast-sweeping field`)

    // Verify 0 downward gouge on upper-f32 CL grid.
    for (let i = 0; i < fx.grid.valid.length; i += 1) {
      if (fx.grid.valid[i] === 0) continue
      assert.ok(
        sweepUpperF32.cutterLocationZ[i] >= fx.grid.cutterLocationZ[i],
        `${fx.name}[${i}]: upper-f32 height gouged below float64`,
      )
      assert.ok(
        Math.abs(sweep.distance[i] - dijkstra.distance[i]) < 1e-7,
        `${fx.name}[${i}]: distance diff ${Math.abs(sweep.distance[i] - dijkstra.distance[i])}`,
      )
      assert.ok(
        Math.abs(sweepParallel.distance[i] - dijkstra.distance[i]) < 1e-7,
        `${fx.name}[${i}]: parallel distance diff ${Math.abs(sweepParallel.distance[i] - dijkstra.distance[i])}`,
      )
    }

    const dijkstraContours = extractConstantDistanceContours(dijkstra, fx.spacing)
    const sweepContours = extractConstantDistanceContours(
      { ...fx.grid, distance: sweep.distance },
      fx.spacing,
    )
    const upperF32Contours = extractConstantDistanceContours(
      { ...fx.grid, distance: sweepUpperF32.distance },
      fx.spacing,
    )

    const hSweep = contourHausdorffDistance(dijkstraContours, sweepContours)
    const hUpper = contourHausdorffDistance(dijkstraContours, upperF32Contours)
    assert.ok(hSweep <= 0.0005, `${fx.name}: Hausdorff ${hSweep} > 0.5 um`)
    assert.ok(hUpper <= 0.0005, `${fx.name}: upper-f32 Hausdorff ${hUpper} > 0.5 um`)
  }

  // Adaptive localSpacing + medial peakAhead + queueMode: 'fast-sweep' parity.
  const adaptiveGrid = makeSurfaceGrid(
    51,
    51,
    0.25,
    (x, y) => 4 + 2 * Math.sin(x * 0.4) * Math.cos(y * 0.4),
    (col, row) => Math.hypot(col - 25, row - 25) <= 23,
  )
  const localSpacing = new Float32Array(adaptiveGrid.valid.length)
  for (let i = 0; i < localSpacing.length; i += 1) {
    localSpacing[i] = 0.35 + 0.4 * ((i % 51) / 50)
  }
  const dialField = buildGeodesicDistanceField(adaptiveGrid, {
    localSpacing,
    queueMode: 'dial',
    recordMedialPeaks: true,
  })
  const fastSweepField = buildGeodesicDistanceField(adaptiveGrid, {
    localSpacing,
    queueMode: 'fast-sweep',
    recordMedialPeaks: true,
  })
  assert.ok(dialField && fastSweepField && dialField.peakAhead && fastSweepField.peakAhead)
  for (let i = 0; i < adaptiveGrid.valid.length; i += 1) {
    if (adaptiveGrid.valid[i] === 0) continue
    assert.ok(Math.abs(fastSweepField.distance[i] - dialField.distance[i]) < 1e-6)
    assert.ok(Math.abs(fastSweepField.peakAhead[i] - dialField.peakAhead[i]) < 1e-6)
  }

  // Verify toConservativeUpperF32Grid helper preserves NaN for invalid cells.
  const f32Grid = toConservativeUpperF32Grid(adaptiveGrid.cutterLocationZ, adaptiveGrid.valid)
  for (let i = 0; i < adaptiveGrid.valid.length; i += 1) {
    if (adaptiveGrid.valid[i] === 0) {
      assert.ok(Number.isNaN(f32Grid[i]))
    } else {
      assert.ok(f32Grid[i] >= adaptiveGrid.cutterLocationZ[i])
    }
  }
}

function testFastSweepingPerfGate(): void {
  const grid = makeSurfaceGrid(
    220,
    220,
    0.25,
    (x, y) => 5.0 + 3.0 * Math.sin(x * 0.15) * Math.cos(y * 0.15),
  )
  // Warm JIT.
  solveFastSweepingGeodesic(grid, { convergenceTol: 1e-6 })
  buildGeodesicDistanceField(grid, { queueMode: 'heap' })

  runPerfGate('fastSweepingGeodesic vs DistanceHeap (220x220 curved surface)', () => {
    // Recorded measurements (docs/PERF_ASSERTIONS.md, 220x220 grid):
    //   Subject: solveFastSweepingGeodesic; Reference: binary DistanceHeap on same grid.
    const measured = cpuRatio(
      { run: () => { solveFastSweepingGeodesic(grid, { convergenceTol: 1e-6 }) } },
      { run: () => { buildGeodesicDistanceField(grid, { queueMode: 'heap' }) } },
    )
    console.log(
      `  fast-sweeping vs heap ratio: ${measured.ratio.toFixed(3)}x `
      + `(subject=${measured.subjectMs.toFixed(2)}ms, ref=${measured.referenceMs.toFixed(2)}ms)`,
    )
    assert.ok(
      measured.ratio < 0.85,
      `expected fast-sweeping to beat DistanceHeap (ratio=${measured.ratio.toFixed(3)})`,
    )
  })
}

function run(): void {
  testConservativeUpperF32()
  testBlellochUnionTree()
  testFastSweepingVsDijkstraOracle()
  testFastSweepingPerfGate()
  console.log('src/engine/toolpaths/subMicronFastMath.test.ts: all assertions passed')
}

run()
