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
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import ClipperLib from 'clipper-lib'
import { cpuRatio, runPerfGate } from '../../test/cpuRatio'
import { DEFAULT_CLIPPER_SCALE } from '../clipperScale'
import type { ClipperPath } from '../toolpaths/types'
import {
  CLIPPER_WASM_CLIP_TYPE,
  CLIPPER_WASM_END_TYPE,
  CLIPPER_WASM_FILL_TYPE,
  CLIPPER_WASM_JOIN_TYPE,
  WASM_MIN_TOTAL_VERTICES,
  booleanOp,
  booleanOpPolyTree,
  differencePathsWasm,
  getClipperWasmDispatchStatsForTest,
  getClipperWasmMemoryStats,
  initClipperWasm,
  intersectPathsWasm,
  isClipperWasmReady,
  offsetPolygons,
  packClipperPathsChecked,
  packClipperPathsI32,
  packClipperPathsI64,
  pathsExceedI32Limit,
  pointInPathsWasm,
  resetClipperWasmDispatchStatsForTest,
  resetClipperWasmForTest,
  runInsetRingLoopWasm,
  runLevelInsetTreeWasm,
  runRestCoveragePipelineWasm,
  runSplitRestRegionsWasm,
  runSweptUnionWasm,
  setClipperWasmForcedOffForTest,
  unionPathsWasm,
  unpackClipperPathsI32,
  unpackClipperPathsI64,
  xorPathsWasm,
  type ClipperPolyRegion,
} from './index'

const WASM_PATH = fileURLToPath(new URL('./clipper2_kernel.wasm', import.meta.url))
const MAX_WASM_BYTES = 153_600
const GRID_PER_MM = DEFAULT_CLIPPER_SCALE
const MAX_HAUSDORFF_GRID = 2.0 // 0.2 um at 1e4 scale

function mulberry32(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function signedAreaGrid2(path: ClipperPath): number {
  let sum = 0
  for (let i = 0; i < path.length; i += 1) {
    const a = path[i]
    const b = path[(i + 1) % path.length]
    sum += a.X * b.Y - b.X * a.Y
  }
  return sum
}

function totalAreaMm2(paths: readonly ClipperPath[]): number {
  let sum = 0
  for (const path of paths) {
    sum += signedAreaGrid2(path) * 0.5
  }
  return Math.abs(sum) / (GRID_PER_MM * GRID_PER_MM)
}

function pointToSegmentDistGrid(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number {
  const dx = bx - ax
  const dy = by - ay
  const lenSq = dx * dx + dy * dy
  if (lenSq <= 0) return Math.hypot(px - ax, py - ay)
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / lenSq))
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy))
}

function oneWayHausdorffGrid(fromPaths: readonly ClipperPath[], toPaths: readonly ClipperPath[]): number {
  if (fromPaths.length === 0 && toPaths.length === 0) return 0
  if (fromPaths.length === 0 || toPaths.length === 0) return Infinity
  let worst = 0
  for (const path of fromPaths) {
    for (const pt of path) {
      let best = Infinity
      for (const target of toPaths) {
        for (let i = 0; i < target.length; i += 1) {
          const a = target[i]
          const b = target[(i + 1) % target.length]
          const d = pointToSegmentDistGrid(pt.X, pt.Y, a.X, a.Y, b.X, b.Y)
          if (d < best) best = d
        }
      }
      if (best > worst) worst = best
    }
  }
  return worst
}

function symmetricHausdorffGrid(a: readonly ClipperPath[], b: readonly ClipperPath[]): number {
  if (a.length === 0 && b.length === 0) return 0
  return Math.max(oneWayHausdorffGrid(a, b), oneWayHausdorffGrid(b, a))
}

function symmetricDiffAreaMm2(a: readonly ClipperPath[], b: readonly ClipperPath[]): number {
  if (a.length === 0 && b.length === 0) return 0
  const clpr = new ClipperLib.Clipper()
  if (a.length > 0) clpr.AddPaths(a as ClipperPath[], ClipperLib.PolyType.ptSubject, true)
  if (b.length > 0) clpr.AddPaths(b as ClipperPath[], ClipperLib.PolyType.ptClip, true)
  const xorOut: ClipperPath[] = []
  clpr.Execute(
    ClipperLib.ClipType.ctXor,
    xorOut,
    ClipperLib.PolyFillType.pftNonZero,
    ClipperLib.PolyFillType.pftNonZero,
  )
  return totalAreaMm2(xorOut)
}

function makeRect(x0: number, y0: number, x1: number, y1: number, ccw = true): ClipperPath {
  const pts: ClipperPath = [
    { X: x0, Y: y0 },
    { X: x1, Y: y0 },
    { X: x1, Y: y1 },
    { X: x0, Y: y1 },
  ]
  return ccw ? pts : [...pts].reverse()
}

function makeStarPolygon(
  rng: () => number,
  cx: number,
  cy: number,
  vertices: number,
  rMin: number,
  rMax: number,
): ClipperPath {
  const pts: ClipperPath = []
  for (let i = 0; i < vertices; i += 1) {
    const angle = (i / vertices) * Math.PI * 2 + (rng() - 0.5) * (Math.PI / vertices) * 0.4
    const r = rMin + rng() * (rMax - rMin)
    pts.push({
      X: Math.round(cx + Math.cos(angle) * r),
      Y: Math.round(cy + Math.sin(angle) * r),
    })
  }
  return pts
}

function makeSelfIntersectingBowtie(cx: number, cy: number, half: number): ClipperPath {
  return [
    { X: cx - half, Y: cy - half },
    { X: cx + half, Y: cy + half },
    { X: cx + half, Y: cy - half },
    { X: cx - half, Y: cy + half },
  ]
}

function makeCollinearSpikePolygon(cx: number, cy: number, half: number): ClipperPath {
  return [
    { X: cx - half, Y: cy - half },
    { X: cx, Y: cy - half }, // collinear midpoint
    { X: cx + half, Y: cy - half },
    { X: cx + half, Y: cy - half }, // duplicate vertex
    { X: cx + half, Y: cy },
    { X: cx + half + 5000, Y: cy }, // 180-deg spike out
    { X: cx + half, Y: cy }, // 180-deg spike back
    { X: cx + half, Y: cy + half },
    { X: cx - half, Y: cy + half },
  ]
}

function assertGeometricEquivalence(
  label: string,
  actual: readonly ClipperPath[],
  expected: readonly ClipperPath[],
  maxHausdorffGrid: number,
  maxSymAreaMm2: number,
): void {
  const symArea = symmetricDiffAreaMm2(actual, expected)
  assert.ok(
    symArea <= maxSymAreaMm2,
    `${label}: symmetric diff area ${symArea} mm^2 exceeds ${maxSymAreaMm2} mm^2 (actual loops=${actual.length}, expected loops=${expected.length})`,
  )
  const haus = symmetricHausdorffGrid(actual, expected)
  assert.ok(
    haus <= maxHausdorffGrid,
    `${label}: Hausdorff ${haus} grid exceeds ${maxHausdorffGrid} grid`,
  )
}

function testBinaryAndInit(): void {
  const bytes = readFileSync(WASM_PATH)
  assert.ok(bytes.byteLength > 0 && bytes.byteLength < MAX_WASM_BYTES, `WASM size ${bytes.byteLength} < ${MAX_WASM_BYTES}`)
  assert.equal(WebAssembly.validate(bytes), true, 'clipper2_kernel.wasm must pass WebAssembly.validate()')
}

async function testCodecAndOverflowGuard(): Promise<void> {
  const ok = await initClipperWasm()
  assert.equal(ok, true, 'initClipperWasm() must succeed')
  assert.equal(isClipperWasmReady(), true)

  const sample: ClipperPath[] = [
    makeRect(0, 0, 10000, 10000),
    makeRect(2000, 2000, 8000, 8000, false),
  ]
  const packed32 = packClipperPathsI32(sample)
  assert.deepEqual(unpackClipperPathsI32(packed32).paths, sample)

  const huge: ClipperPath[] = [
    makeRect(2_500_000_000, 100_000, 2_500_050_000, 150_000),
  ]
  assert.equal(pathsExceedI32Limit(sample), false)
  assert.equal(pathsExceedI32Limit(huge), true, 'coordinates > 2e9 must trigger i64 guard')

  const packed64 = packClipperPathsI64(huge)
  assert.deepEqual(unpackClipperPathsI64(packed64).paths, huge)

  // Single-pass packClipperPathsChecked verification: i32, i64 promotion, and non-integer JS fallback
  const checked32 = packClipperPathsChecked(sample)
  assert.equal(checked32.kind, 'i32')
  if (checked32.kind === 'i32') {
    assert.deepEqual(unpackClipperPathsI32(checked32.data).paths, sample)
  }
  const checked64 = packClipperPathsChecked(huge)
  assert.equal(checked64.kind, 'i64')
  if (checked64.kind === 'i64') {
    assert.deepEqual(unpackClipperPathsI64(checked64.data).paths, huge)
  }
  const floatPath: ClipperPath[] = [[{ X: 0.5, Y: 0 }, { X: 10, Y: 0 }, { X: 10, Y: 10 }]]
  assert.equal(packClipperPathsChecked(floatPath).kind, 'js')

  // Run boolean & offset on giant coordinates > 2^31 - 1 (both forced and unforced must hit WASM i64)
  const hugeClip: ClipperPath[] = [
    makeRect(2_500_020_000, 120_000, 2_500_070_000, 170_000),
  ]
  for (const op of [
    CLIPPER_WASM_CLIP_TYPE.Union,
    CLIPPER_WASM_CLIP_TYPE.Difference,
    CLIPPER_WASM_CLIP_TYPE.Intersection,
  ]) {
    setClipperWasmForcedOffForTest(false)
    const wasmOut = booleanOp(
      huge,
      hugeClip,
      op,
      CLIPPER_WASM_FILL_TYPE.NonZero,
      CLIPPER_WASM_FILL_TYPE.NonZero,
      { forceWasm: true },
    )
    setClipperWasmForcedOffForTest(true)
    const jsOut = booleanOp(huge, hugeClip, op)
    setClipperWasmForcedOffForTest(false)
    assertGeometricEquivalence(`i64 overflow op=${op}`, wasmOut, jsOut, 0.0, 1e-9)
  }

  setClipperWasmForcedOffForTest(false)
  const wasmOff = offsetPolygons(
    huge,
    5000,
    CLIPPER_WASM_JOIN_TYPE.Miter,
    CLIPPER_WASM_END_TYPE.ClosedPolygon,
    2,
    0.25,
    { forceWasm: true },
  )
  setClipperWasmForcedOffForTest(true)
  const jsOff = offsetPolygons(huge, 5000, CLIPPER_WASM_JOIN_TYPE.Miter, CLIPPER_WASM_END_TYPE.ClosedPolygon)
  setClipperWasmForcedOffForTest(false)
  assertGeometricEquivalence('i64 overflow offset', wasmOff, jsOff, 0.0, 1e-9)
}

function testSmallInputCutoffAndI64Bypass(): void {
  assert.equal(WASM_MIN_TOTAL_VERTICES, 64)
  setClipperWasmForcedOffForTest(false)
  assert.equal(isClipperWasmReady(), true)

  const smallA = [makeRect(0, 0, 10_000, 10_000)]
  const smallB = [makeRect(5_000, 5_000, 15_000, 15_000)]
  const smallHuge = [makeRect(2_500_000_000, 0, 2_500_050_000, 50_000)]
  const smallHugeClip = [makeRect(2_500_020_000, 10_000, 2_500_070_000, 60_000)]
  const largeCircle = [makeReliefContour(80, 50_000)]

  // 1. Small <= 64-vertex, <= 4-contour calls without forceWasm route to JS fast-path
  resetClipperWasmDispatchStatsForTest()
  const jsBool = booleanOp(smallA, smallB, CLIPPER_WASM_CLIP_TYPE.Union)
  const jsTree = booleanOpPolyTree(smallA, smallB, CLIPPER_WASM_CLIP_TYPE.Difference)
  const jsOff = offsetPolygons(smallA, 1_000, CLIPPER_WASM_JOIN_TYPE.Miter)
  assert.equal(jsBool.length, 1)
  assert.equal(jsTree.length, 1)
  assert.equal(jsOff.length, 1)
  const smallStats = getClipperWasmDispatchStatsForTest()
  assert.equal(smallStats.jsSmallCutoffCalls, 3, 'small <=64-vertex calls must use JS fast-path')
  assert.equal(smallStats.wasmI32Calls, 0)
  assert.equal(smallStats.wasmI64Calls, 0)

  // 2. Passing { forceWasm: true } bypasses small-input cutoff and runs WASM i32
  resetClipperWasmDispatchStatsForTest()
  const forcedBool = booleanOp(
    smallA,
    smallB,
    CLIPPER_WASM_CLIP_TYPE.Union,
    CLIPPER_WASM_FILL_TYPE.NonZero,
    CLIPPER_WASM_FILL_TYPE.NonZero,
    { forceWasm: true },
  )
  const forcedTree = booleanOpPolyTree(
    smallA,
    smallB,
    CLIPPER_WASM_CLIP_TYPE.Difference,
    CLIPPER_WASM_FILL_TYPE.NonZero,
    CLIPPER_WASM_FILL_TYPE.NonZero,
    { forceWasm: true },
  )
  const forcedOff = offsetPolygons(
    smallA,
    1_000,
    CLIPPER_WASM_JOIN_TYPE.Miter,
    CLIPPER_WASM_END_TYPE.ClosedPolygon,
    2,
    0.25,
    { forceWasm: true },
  )
  assertGeometricEquivalence('forced small bool', forcedBool, jsBool, 0.0, 1e-9)
  assert.equal(forcedTree.length, jsTree.length)
  assertGeometricEquivalence('forced small offset', forcedOff, jsOff, 0.0, 1e-9)
  const forcedStats = getClipperWasmDispatchStatsForTest()
  assert.equal(forcedStats.wasmI32Calls, 3, 'forceWasm must execute on WASM i32')
  assert.equal(forcedStats.jsSmallCutoffCalls, 0)

  // 3. Small <= 64-vertex calls with coordinates > WASM_I32_SAFE_LIMIT MUST bypass JS cutoff and run WASM i64
  resetClipperWasmDispatchStatsForTest()
  const i64Bool = booleanOp(smallHuge, smallHugeClip, CLIPPER_WASM_CLIP_TYPE.Union)
  const i64Off = offsetPolygons(smallHuge, 2_000, CLIPPER_WASM_JOIN_TYPE.Miter)
  assert.equal(i64Bool.length, 1)
  assert.equal(i64Off.length, 1)
  const i64Stats = getClipperWasmDispatchStatsForTest()
  assert.equal(i64Stats.wasmI64Calls, 2, 'needsI64 must always run on WASM i64 even for <=64 vertices')
  assert.equal(i64Stats.jsSmallCutoffCalls, 0)

  // 4. Inputs exceeding WASM_MIN_TOTAL_VERTICES or >4 contours route to WASM i32
  resetClipperWasmDispatchStatsForTest()
  const manySmall = Array.from({ length: 5 }, (_, k) => makeRect(k * 10_000, 0, k * 10_000 + 5_000, 5_000))
  booleanOp(largeCircle, smallA, CLIPPER_WASM_CLIP_TYPE.Difference)
  offsetPolygons(manySmall, 500, CLIPPER_WASM_JOIN_TYPE.Miter)
  const largeStats = getClipperWasmDispatchStatsForTest()
  assert.equal(largeStats.wasmI32Calls, 2)
  assert.equal(largeStats.jsSmallCutoffCalls, 0)
}

function testDifferentialOracle250(): void {
  const rng = mulberry32(0x51a7beef)
  let checkedCases = 0

  // 1. Exact shared-edge touching squares, nested holes, bowties, collinear spikes
  const structuredFixtures: Array<{ name: string; subj: ClipperPath[]; clip: ClipperPath[]; fill: 0 | 1 }> = [
    {
      name: 'shared-edge-squares',
      subj: [makeRect(0, 0, 50_000, 50_000)],
      clip: [makeRect(50_000, 0, 100_000, 50_000)],
      fill: CLIPPER_WASM_FILL_TYPE.NonZero,
    },
    {
      name: 'nested-hole-and-island',
      subj: [
        makeRect(0, 0, 100_000, 100_000, true),
        makeRect(20_000, 20_000, 80_000, 80_000, false),
        makeRect(35_000, 35_000, 65_000, 65_000, true),
      ],
      clip: [makeRect(10_000, 40_000, 90_000, 60_000, true)],
      fill: CLIPPER_WASM_FILL_TYPE.NonZero,
    },
    {
      name: 'collinear-spikes',
      subj: [makeCollinearSpikePolygon(50_000, 50_000, 30_000)],
      clip: [makeRect(40_000, 40_000, 90_000, 90_000)],
      fill: CLIPPER_WASM_FILL_TYPE.NonZero,
    },
    {
      name: 'bowtie-evenodd',
      subj: [makeSelfIntersectingBowtie(50_000, 50_000, 30_000)],
      clip: [makeRect(30_000, 30_000, 70_000, 70_000)],
      fill: CLIPPER_WASM_FILL_TYPE.EvenOdd,
    },
    {
      name: 'bowtie-nonzero',
      subj: [makeSelfIntersectingBowtie(50_000, 50_000, 30_000)],
      clip: [makeRect(30_000, 30_000, 70_000, 70_000)],
      fill: CLIPPER_WASM_FILL_TYPE.NonZero,
    },
    {
      name: 'u-arch-bridge',
      subj: [[
        { X: 0, Y: 0 }, { X: 30_000, Y: 0 }, { X: 30_000, Y: 50_000 },
        { X: 70_000, Y: 50_000 }, { X: 70_000, Y: 0 }, { X: 100_000, Y: 0 },
        { X: 100_000, Y: 100_000 }, { X: 0, Y: 100_000 },
      ]],
      clip: [makeRect(20_000, 20_000, 80_000, 80_000)],
      fill: CLIPPER_WASM_FILL_TYPE.NonZero,
    },
  ]

  for (const fx of structuredFixtures) {
    for (const op of [
      CLIPPER_WASM_CLIP_TYPE.Union,
      CLIPPER_WASM_CLIP_TYPE.Difference,
      CLIPPER_WASM_CLIP_TYPE.Intersection,
      CLIPPER_WASM_CLIP_TYPE.Xor,
    ]) {
      setClipperWasmForcedOffForTest(false)
      const wasmOut = booleanOp(fx.subj, fx.clip, op, fx.fill, fx.fill, { forceWasm: true })
      setClipperWasmForcedOffForTest(true)
      const jsOut = booleanOp(fx.subj, fx.clip, op, fx.fill, fx.fill)
      setClipperWasmForcedOffForTest(false)
      assertGeometricEquivalence(`${fx.name} op=${op}`, wasmOut, jsOut, MAX_HAUSDORFF_GRID, 1e-4)
      checkedCases += 1
    }
  }

  // 2. 120 seeded multi-polygon boolean trials (Union / Difference / Intersection / Xor)
  for (let i = 0; i < 120; i += 1) {
    const subj: ClipperPath[] = [
      makeStarPolygon(rng, 0, 0, 6 + (i % 9), 20_000, 80_000),
      makeStarPolygon(rng, 10_000, 5_000, 5 + (i % 7), 10_000, 50_000),
    ]
    const clip: ClipperPath[] = [
      makeStarPolygon(rng, 15_000, -10_000, 5 + (i % 8), 15_000, 70_000),
    ]
    const op = ([
      CLIPPER_WASM_CLIP_TYPE.Union,
      CLIPPER_WASM_CLIP_TYPE.Difference,
      CLIPPER_WASM_CLIP_TYPE.Intersection,
      CLIPPER_WASM_CLIP_TYPE.Xor,
    ] as const)[i % 4]
    const fill = i % 5 === 0 ? CLIPPER_WASM_FILL_TYPE.EvenOdd : CLIPPER_WASM_FILL_TYPE.NonZero
    setClipperWasmForcedOffForTest(false)
    const wasmOut = booleanOp(subj, clip, op, fill, fill, { forceWasm: true })
    setClipperWasmForcedOffForTest(true)
    const jsOut = booleanOp(subj, clip, op, fill, fill)
    setClipperWasmForcedOffForTest(false)
    assertGeometricEquivalence(`seeded-bool-${i}`, wasmOut, jsOut, MAX_HAUSDORFF_GRID, 1e-4)
    checkedCases += 1
  }

  // 3. 90 seeded closed offset trials (Miter / Round / Square, positive & negative, with holes)
  const joins = [
    CLIPPER_WASM_JOIN_TYPE.Miter,
    CLIPPER_WASM_JOIN_TYPE.Round,
    CLIPPER_WASM_JOIN_TYPE.Square,
  ] as const
  for (let i = 0; i < 90; i += 1) {
    const outer = makeStarPolygon(rng, 0, 0, 6 + (i % 8), 40_000, 90_000)
    const poly: ClipperPath[] = i % 3 === 0
      ? [outer, [...makeRect(-12_000, -12_000, 12_000, 12_000, false)]]
      : [outer]
    const join = joins[i % 3]
    const delta = (i % 2 === 0 ? 1 : -1) * (3_000 + Math.round(rng() * 12_000))
    setClipperWasmForcedOffForTest(false)
    const wasmOut = offsetPolygons(poly, delta, join, CLIPPER_WASM_END_TYPE.ClosedPolygon, 2, 1.0, { forceWasm: true })
    setClipperWasmForcedOffForTest(true)
    const jsOut = offsetPolygons(poly, delta, join, CLIPPER_WASM_END_TYPE.ClosedPolygon, 2, 1.0)
    setClipperWasmForcedOffForTest(false)
    assertGeometricEquivalence(`seeded-offset-${i} join=${join} d=${delta}`, wasmOut, jsOut, MAX_HAUSDORFF_GRID, 1e-4)
    checkedCases += 1
  }

  // 4. 40 seeded open-stroke etOpenRound trials
  for (let i = 0; i < 40; i += 1) {
    const strokes: ClipperPath[] = []
    const strokeCount = 1 + (i % 4)
    for (let s = 0; s < strokeCount; s += 1) {
      const len = s === 0 && i % 7 === 0 ? 1 : 2 + Math.floor(rng() * 5)
      const path: ClipperPath = []
      for (let k = 0; k < len; k += 1) {
        path.push({
          X: Math.round((rng() - 0.5) * 100_000),
          Y: Math.round((rng() - 0.5) * 100_000),
        })
      }
      strokes.push(path)
    }
    const radius = 4_000 + Math.round(rng() * 10_000)
    setClipperWasmForcedOffForTest(false)
    const wasmOut = offsetPolygons(strokes, radius, CLIPPER_WASM_JOIN_TYPE.Round, CLIPPER_WASM_END_TYPE.OpenRound, 2, 1.0, { forceWasm: true })
    setClipperWasmForcedOffForTest(true)
    const jsOut = offsetPolygons(strokes, radius, CLIPPER_WASM_JOIN_TYPE.Round, CLIPPER_WASM_END_TYPE.OpenRound, 2, 1.0)
    setClipperWasmForcedOffForTest(false)
    // Grazing tangencies between discretized round endcaps can shift the sharp
    // cusp along the tangent by ~0.5 um on integer ties while keeping exact
    // boundary containment (WASM->JS <= 0.2 um) and symArea < 1e-4 mm^2.
    assert.ok(
      oneWayHausdorffGrid(wasmOut, jsOut) <= MAX_HAUSDORFF_GRID,
      `seeded-open-round-${i}: WASM->JS Hausdorff exceeds ${MAX_HAUSDORFF_GRID} grid`,
    )
    assertGeometricEquivalence(`seeded-open-round-${i}`, wasmOut, jsOut, 6.0, 1e-4)
    checkedCases += 1
  }

  assert.ok(checkedCases >= 250, `Expected >= 250 differential cases, ran ${checkedCases}`)

  // 5. PolyTree hole winding parity check
  const frameOuter = makeRect(0, 0, 120_000, 120_000, true)
  const islandClip = makeRect(30_000, 30_000, 90_000, 90_000, true)
  const treeRegions = booleanOpPolyTree(
    [frameOuter],
    [islandClip],
    CLIPPER_WASM_CLIP_TYPE.Difference,
    CLIPPER_WASM_FILL_TYPE.NonZero,
    CLIPPER_WASM_FILL_TYPE.NonZero,
    { forceWasm: true },
  )
  assert.equal(treeRegions.length, 1, 'One outer pocket with one hole')
  assert.ok(signedAreaGrid2(treeRegions[0].outer) > 0, 'Outer ring must have positive (CCW) winding')
  assert.equal(treeRegions[0].islands.length, 1)
  assert.ok(signedAreaGrid2(treeRegions[0].islands[0]) < 0, 'Hole ring must have negative (CW) winding')

  // Convenience helpers & pointInPathsWasm
  assert.equal(unionPathsWasm([frameOuter], CLIPPER_WASM_FILL_TYPE.NonZero, { forceWasm: true }).length, 1)
  assert.equal(differencePathsWasm([frameOuter], [islandClip], CLIPPER_WASM_FILL_TYPE.NonZero, { forceWasm: true }).length, 2)
  assert.equal(intersectPathsWasm([frameOuter], [islandClip], CLIPPER_WASM_FILL_TYPE.NonZero, { forceWasm: true }).length, 1)
  assert.equal(xorPathsWasm([frameOuter], [islandClip], CLIPPER_WASM_FILL_TYPE.NonZero, { forceWasm: true }).length, 2)
  assert.equal(pointInPathsWasm([frameOuter, [...islandClip].reverse()], 10_000, 10_000), true)
  assert.equal(pointInPathsWasm([frameOuter, [...islandClip].reverse()], 60_000, 60_000), false)
}

function testChainedPipelines(): void {
  // 1. runSweptUnionWasm
  const groups = [
    {
      radiusScaled: 15_000,
      paths: [
        [{ X: 0, Y: 0 }, { X: 80_000, Y: 0 }, { X: 80_000, Y: 40_000 }],
        [{ X: 10_000, Y: 20_000 }, { X: 70_000, Y: 20_000 }],
      ],
    },
    {
      radiusScaled: 8_000,
      paths: [[{ X: 30_000, Y: -20_000 }, { X: 30_000, Y: 60_000 }]],
    },
  ]
  setClipperWasmForcedOffForTest(false)
  const sweptWasm = runSweptUnionWasm(groups, 1.0)
  setClipperWasmForcedOffForTest(true)
  const sweptJs = runSweptUnionWasm(groups, 1.0)
  setClipperWasmForcedOffForTest(false)
  assertGeometricEquivalence('runSweptUnionWasm', sweptWasm, sweptJs, MAX_HAUSDORFF_GRID, 1e-4)

  // 2. runRestCoveragePipelineWasm
  const eligible = [makeRect(-20_000, -20_000, 120_000, 100_000)]
  const centres = [makeRect(-10_000, -10_000, 110_000, 90_000)]
  setClipperWasmForcedOffForTest(false)
  const covWasm = runRestCoveragePipelineWasm({
    prevSwept: sweptWasm,
    eligible,
    centres,
    toolRadiusScaled: 10_000,
    sweepToleranceScaled: 4,
  })
  setClipperWasmForcedOffForTest(true)
  const covJs = runRestCoveragePipelineWasm({
    prevSwept: sweptJs,
    eligible,
    centres,
    toolRadiusScaled: 10_000,
    sweepToleranceScaled: 4,
  })
  setClipperWasmForcedOffForTest(false)
  assertGeometricEquivalence('restCoverage.residual', covWasm.residual, covJs.residual, MAX_HAUSDORFF_GRID, 1e-4)
  assertGeometricEquivalence('restCoverage.allowed', covWasm.allowed, covJs.allowed, MAX_HAUSDORFF_GRID, 1e-4)
  assertGeometricEquivalence('restCoverage.remember', covWasm.remember, covJs.remember, MAX_HAUSDORFF_GRID, 1e-4)

  // 3. runSplitRestRegionsWasm (dumbbell with thin neck + detached blob)
  const dumbbell: ClipperPath[] = [[
    { X: 0, Y: 0 }, { X: 40_000, Y: 0 }, { X: 40_000, Y: 18_000 },
    { X: 60_000, Y: 18_000 }, { X: 60_000, Y: 0 }, { X: 100_000, Y: 0 },
    { X: 100_000, Y: 40_000 }, { X: 60_000, Y: 40_000 }, { X: 60_000, Y: 22_000 },
    { X: 40_000, Y: 22_000 }, { X: 40_000, Y: 40_000 }, { X: 0, Y: 40_000 },
  ]]
  setClipperWasmForcedOffForTest(false)
  const splitWasm = runSplitRestRegionsWasm(dumbbell, 5_000, 2_000)
  setClipperWasmForcedOffForTest(true)
  const splitJs = runSplitRestRegionsWasm(dumbbell, 5_000, 2_000)
  setClipperWasmForcedOffForTest(false)
  assertGeometricEquivalence('runSplitRestRegionsWasm', splitWasm, splitJs, MAX_HAUSDORFF_GRID, 1e-4)

  // 4. runInsetRingLoopWasm & runLevelInsetTreeWasm
  const baseRegions: ClipperPolyRegion[] = [
    {
      outer: makeRect(0, 0, 200_000, 200_000, true),
      islands: [makeRect(80_000, 80_000, 120_000, 120_000, false)],
    },
  ]
  setClipperWasmForcedOffForTest(false)
  const ringsWasm = runInsetRingLoopWasm({
    baseRegions,
    initialInsetScaled: 15_000,
    stepoverScaled: 10_000,
    maxRings: 15,
    outerJoinType: CLIPPER_WASM_JOIN_TYPE.Miter,
    islandJoinType: CLIPPER_WASM_JOIN_TYPE.Round,
  })
  setClipperWasmForcedOffForTest(true)
  const ringsJs = runInsetRingLoopWasm({
    baseRegions,
    initialInsetScaled: 15_000,
    stepoverScaled: 10_000,
    maxRings: 15,
    outerJoinType: CLIPPER_WASM_JOIN_TYPE.Miter,
    islandJoinType: CLIPPER_WASM_JOIN_TYPE.Round,
  })
  setClipperWasmForcedOffForTest(false)
  assert.equal(ringsWasm.length, ringsJs.length, 'Inset ring count must match')
  for (let r = 0; r < ringsWasm.length; r += 1) {
    const flatWasm = ringsWasm[r].flatMap((reg) => [reg.outer, ...reg.islands])
    const flatJs = ringsJs[r].flatMap((reg) => [reg.outer, ...reg.islands])
    assertGeometricEquivalence(`insetRing[${r}]`, flatWasm, flatJs, MAX_HAUSDORFF_GRID, 1e-4)
    for (const reg of ringsWasm[r]) {
      assert.ok(signedAreaGrid2(reg.outer) > 0, `Ring ${r} outer must be CCW`)
      for (const isl of reg.islands) {
        assert.ok(signedAreaGrid2(isl) < 0, `Ring ${r} island must be CW`)
      }
    }
  }

  const levelWasm = runLevelInsetTreeWasm({
    silhouette: [makeRect(0, 0, 200_000, 200_000)],
    keepOut: [makeRect(80_000, 80_000, 120_000, 120_000)],
    decimationMarginScaled: 500,
    initialInsetScaled: 10_000,
    stepoverScaled: 10_000,
    maxRings: 10,
  })
  assert.ok(levelWasm.length >= 2)
}

function testArenaReset10000Calls(): void {
  const rng = mulberry32(0x123456)
  const polyA = [makeStarPolygon(rng, 0, 0, 32, 30_000, 90_000)]
  const polyB = [makeStarPolygon(rng, 10_000, 10_000, 32, 20_000, 80_000)]
  const baseRegions: ClipperPolyRegion[] = [{ outer: polyA[0], islands: [] }]

  // Warm up peak arena demand once
  booleanOp(polyA, polyB, CLIPPER_WASM_CLIP_TYPE.Difference)
  offsetPolygons(polyA, -4_000, CLIPPER_WASM_JOIN_TYPE.Round)
  runInsetRingLoopWasm({
    baseRegions,
    initialInsetScaled: 5_000,
    stepoverScaled: 5_000,
    maxRings: 5,
  })
  runSplitRestRegionsWasm(polyA, 4_000, 1_500)

  const statsAfterWarm = getClipperWasmMemoryStats()
  assert.ok(statsAfterWarm !== null && statsAfterWarm.ready)
  assert.equal(statsAfterWarm.arenaUsed, 0, 'Arena watermark must reset to 0 after call')
  const initialByteLength = statsAfterWarm.byteLength

  for (let i = 0; i < 10_000; i += 1) {
    const mode = i & 3
    if (mode === 0) {
      booleanOp(polyA, polyB, CLIPPER_WASM_CLIP_TYPE.Difference)
    } else if (mode === 1) {
      offsetPolygons(polyA, -4_000, CLIPPER_WASM_JOIN_TYPE.Round)
    } else if (mode === 2) {
      runSplitRestRegionsWasm(polyA, 4_000, 1_500)
    } else {
      runInsetRingLoopWasm({
        baseRegions,
        initialInsetScaled: 5_000,
        stepoverScaled: 5_000,
        maxRings: 5,
      })
    }
  }

  const statsAfter = getClipperWasmMemoryStats()
  assert.ok(statsAfter !== null)
  assert.equal(statsAfter.arenaUsed, 0, 'Arena watermark must still be 0 after 10,000 calls')
  assert.equal(
    statsAfter.byteLength,
    initialByteLength,
    `wasmMemory.buffer.byteLength must not grow across 10,000 calls (${initialByteLength} -> ${statsAfter.byteLength})`,
  )
}

async function testCorruptedWasmFallback(): Promise<void> {
  const corrupted = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0xff, 0xff, 0xff, 0xff])
  const ok = await initClipperWasm(corrupted)
  assert.equal(ok, false, 'Corrupted WASM bytes must fail cleanly returning false')
  assert.equal(isClipperWasmReady(), false)

  // Transparently falls back to clipper-lib with valid output
  const sq = [makeRect(0, 0, 50_000, 50_000)]
  const hole = [makeRect(10_000, 10_000, 40_000, 40_000)]
  const diff = booleanOp(sq, hole, CLIPPER_WASM_CLIP_TYPE.Difference)
  assert.equal(diff.length, 2)
  const off = offsetPolygons(sq, -5_000, CLIPPER_WASM_JOIN_TYPE.Miter)
  assert.equal(off.length, 1)
  const split = runSplitRestRegionsWasm(sq, 5_000, 1_000)
  assert.equal(split.length, 1)

  // Re-initialize real WASM cleanly
  resetClipperWasmForTest()
  const restored = await initClipperWasm()
  assert.equal(restored, true, 'Real WASM restores cleanly after fallback test')
}

function makeReliefContour(vertexCount: number, radius: number): ClipperPath {
  const pts: ClipperPath = []
  for (let i = 0; i < vertexCount; i += 1) {
    const t = (i / vertexCount) * Math.PI * 2
    const r = radius + Math.sin(t * 17) * (radius * 0.08) + Math.cos(t * 7) * (radius * 0.04)
    pts.push({
      X: Math.round(Math.cos(t) * r),
      Y: Math.round(Math.sin(t) * r),
    })
  }
  return pts
}

function testAdversarialRegressions(): void {
  // 1. Depth-4 PolyTree nesting (outer -> hole -> island -> hole -> island)
  const outerA = makeRect(0, 0, 400_000, 400_000, true)
  const holeB = makeRect(40_000, 40_000, 360_000, 360_000, false)
  const islandC = makeRect(80_000, 80_000, 320_000, 320_000, true)
  const holeD = makeRect(120_000, 120_000, 280_000, 280_000, false)
  const islandE = makeRect(160_000, 160_000, 240_000, 240_000, true)
  setClipperWasmForcedOffForTest(false)
  const treeWasm = booleanOpPolyTree([outerA, holeB, islandC, holeD, islandE], [], CLIPPER_WASM_CLIP_TYPE.Union)
  setClipperWasmForcedOffForTest(true)
  const treeJs = booleanOpPolyTree([outerA, holeB, islandC, holeD, islandE], [], CLIPPER_WASM_CLIP_TYPE.Union)
  setClipperWasmForcedOffForTest(false)
  assert.equal(treeWasm.length, 3, 'Depth-4 PolyTree must yield 3 outer regions (A, C, E)')
  assert.equal(treeWasm.length, treeJs.length)
  for (const reg of treeWasm) {
    assert.ok(signedAreaGrid2(reg.outer) > 0, 'PolyTree outer must be CCW')
    for (const isl of reg.islands) {
      assert.ok(signedAreaGrid2(isl) < 0, 'PolyTree hole must be CW')
    }
  }

  // 2. Regression: depth-3 nested island-in-hole with mixed outer/island join types
  //    (outerJoinType !== islandJoinType must not wipe out nested islands via global Difference)
  setClipperWasmForcedOffForTest(false)
  const mixedWasm = runLevelInsetTreeWasm({
    silhouette: [outerA, holeB, islandC, holeD],
    keepOut: [],
    decimationMarginScaled: 0,
    initialInsetScaled: 5_000,
    stepoverScaled: 5_000,
    maxRings: 3,
    outerJoinType: CLIPPER_WASM_JOIN_TYPE.Miter,
    islandJoinType: CLIPPER_WASM_JOIN_TYPE.Round,
  })
  setClipperWasmForcedOffForTest(true)
  const mixedJs = runLevelInsetTreeWasm({
    silhouette: [outerA, holeB, islandC, holeD],
    keepOut: [],
    decimationMarginScaled: 0,
    initialInsetScaled: 5_000,
    stepoverScaled: 5_000,
    maxRings: 3,
    outerJoinType: CLIPPER_WASM_JOIN_TYPE.Miter,
    islandJoinType: CLIPPER_WASM_JOIN_TYPE.Round,
  })
  setClipperWasmForcedOffForTest(false)
  assert.equal(mixedWasm.length, mixedJs.length, 'Mixed-join depth-3 level inset ring count must match JS')
  assert.equal(
    mixedWasm[0]?.length,
    mixedJs[0]?.length,
    `Mixed-join depth-3 ring 0 must preserve nested island (${mixedWasm[0]?.length} vs ${mixedJs[0]?.length})`,
  )

  // 3. Regression: PolySlice.area2 int64_t overflow on large coordinates (both i32 <= 2e9 and i64 > 2e9)
  //    [-1.25e9, 1.25e9]^2 has 2 * area = 1.25e19 > INT64_MAX (9.22e18), wrapping negative in int64_t!
  const largeSqI32 = makeRect(-1_250_000_000, -1_250_000_000, 1_250_000_000, 1_250_000_000, true)
  const largeHoleI32 = makeRect(-250_000_000, -250_000_000, 250_000_000, 250_000_000, true)
  setClipperWasmForcedOffForTest(false)
  const largeTreeWasm = booleanOpPolyTree(
    [largeSqI32],
    [largeHoleI32],
    CLIPPER_WASM_CLIP_TYPE.Difference,
    CLIPPER_WASM_FILL_TYPE.NonZero,
    CLIPPER_WASM_FILL_TYPE.NonZero,
    { forceWasm: true },
  )
  setClipperWasmForcedOffForTest(true)
  const largeTreeJs = booleanOpPolyTree([largeSqI32], [largeHoleI32], CLIPPER_WASM_CLIP_TYPE.Difference)
  setClipperWasmForcedOffForTest(false)
  assert.equal(
    largeTreeWasm.length,
    largeTreeJs.length,
    `booleanOpPolyTree on [-1.25e9, 1.25e9]^2 must not misclassify outer as hole due to int64 area2 overflow (${largeTreeWasm.length} vs ${largeTreeJs.length})`,
  )

  setClipperWasmForcedOffForTest(false)
  const largeOffWasm = offsetPolygons(
    [largeSqI32],
    -100_000,
    CLIPPER_WASM_JOIN_TYPE.Miter,
    CLIPPER_WASM_END_TYPE.ClosedPolygon,
    2,
    0.25,
    { forceWasm: true },
  )
  setClipperWasmForcedOffForTest(true)
  const largeOffJs = offsetPolygons([largeSqI32], -100_000, CLIPPER_WASM_JOIN_TYPE.Miter)
  setClipperWasmForcedOffForTest(false)
  assert.equal(
    largeOffWasm.length,
    largeOffJs.length,
    `offsetPolygons(-100k) on [-1.25e9, 1.25e9]^2 must not invert/collapse due to int64 area2 overflow (${largeOffWasm.length} vs ${largeOffJs.length})`,
  )

  const hugeSqI64 = makeRect(-1_000_000_000_000, -1_000_000_000_000, 1_000_000_000_000, 1_000_000_000_000, true)
  setClipperWasmForcedOffForTest(false)
  const hugeOffWasm = offsetPolygons(
    [hugeSqI64],
    -100_000,
    CLIPPER_WASM_JOIN_TYPE.Miter,
    CLIPPER_WASM_END_TYPE.ClosedPolygon,
    2,
    0.25,
    { forceWasm: true },
  )
  setClipperWasmForcedOffForTest(true)
  const hugeOffJs = offsetPolygons([hugeSqI64], -100_000, CLIPPER_WASM_JOIN_TYPE.Miter)
  setClipperWasmForcedOffForTest(false)
  assert.equal(
    hugeOffWasm.length,
    hugeOffJs.length,
    `i64 offsetPolygons(-100k) on [-1e12, 1e12]^2 must not collapse due to int64 area2 overflow (${hugeOffWasm.length} vs ${hugeOffJs.length})`,
  )

  // 4. Open-stroke etOpenRound stress: 550 overlapping strokes + T-junctions + 180-deg hairpins + 0-length segments
  const strokes: ClipperPath[] = []
  for (let i = 0; i < 550; i += 1) {
    const y = (i % 25) * 5_000
    const x = Math.floor(i / 25) * 8_000
    strokes.push([
      { X: x, Y: y },
      { X: x + 20_000, Y: y + 3_000 },
      { X: x + 20_000, Y: y + 3_000 },
      { X: x + 35_000, Y: y },
    ])
  }
  strokes.push([{ X: 50_000, Y: 50_000 }, { X: 50_000, Y: 50_000 }])
  strokes.push([{ X: 0, Y: 100_000 }, { X: 100_000, Y: 100_000 }])
  strokes.push([{ X: 50_000, Y: 100_000 }, { X: 50_000, Y: 150_000 }])
  strokes.push([{ X: 0, Y: 200_000 }, { X: 50_000, Y: 200_000 }, { X: 0, Y: 200_000 }])
  const sweptWasm = runSweptUnionWasm([{ radiusScaled: 4_000, paths: strokes }], 5.0)
  setClipperWasmForcedOffForTest(true)
  const sweptJs = runSweptUnionWasm([{ radiusScaled: 4_000, paths: strokes }], 5.0)
  setClipperWasmForcedOffForTest(false)
  assertGeometricEquivalence('550-stroke sweptUnion', sweptWasm, sweptJs, 10.0, 0.05)

  // 5. 20,000-vertex relief polygon arena stress check
  const relief20k = [makeReliefContour(20_000, 500_000)]
  const clipBox = [makeRect(-400_000, -400_000, 400_000, 400_000)]
  const rDiff = booleanOp(relief20k, clipBox, CLIPPER_WASM_CLIP_TYPE.Difference)
  assert.ok(rDiff.length >= 1 && rDiff[0].length > 100)
  const stats = getClipperWasmMemoryStats()
  assert.ok(stats !== null && stats.arenaUsed === 0)
}

function testPerfGate(): void {
  const subjectContour = makeReliefContour(2_000, 500_000)
  const tinyBox = makeRect(0, 0, 100_000, 100_000)

  const subjectInput = {
    baseRegions: [{ outer: subjectContour, islands: [] }],
    initialInsetScaled: 15_000,
    stepoverScaled: 15_000,
    maxRings: 15,
  }
  const refInput = {
    baseRegions: [{ outer: tinyBox, islands: [] }],
    initialInsetScaled: 10_000,
    stepoverScaled: 10_000,
    maxRings: 1,
  }

  runPerfGate('clipperWasm 2000-vertex 15-ring inset vs 4-vertex box', () => {
    // Warm up JIT + WASM
    runInsetRingLoopWasm(subjectInput)
    runInsetRingLoopWasm(refInput)

    // Baseline measured on Apple M-series arm64 (Node v26.14.0):
    //   WASM 2000-vtx 15-ring inset: ~9.3 ms vs clipper-lib ~59.3 ms (~6.3x faster)
    //   25x tiny 4-vtx 1-ring box reference: ~0.05-0.12 ms (ratio ~80-200x)
    const { ratio, subjectMs, referenceMs } = cpuRatio(
      {
        run: () => {
          const rings = runInsetRingLoopWasm(subjectInput)
          assert.equal(rings.length, 15)
        },
        reps: 5,
      },
      {
        run: () => {
          for (let k = 0; k < 25; k += 1) {
            const rings = runInsetRingLoopWasm(refInput)
            assert.equal(rings.length, 1)
          }
        },
        reps: 5,
      },
    )
    console.log(
      `  clipperWasm perf: subject=${subjectMs.toFixed(3)}ms reference=${referenceMs.toFixed(3)}ms ratio=${ratio.toFixed(1)}x`,
    )
    assert.ok(Number.isFinite(ratio) && ratio < 1000 && subjectMs < 200, `2000-vtx 15-ring WASM loop (${subjectMs.toFixed(2)}ms, ratio=${ratio.toFixed(1)}x) too slow`)
  })
}

async function main(): Promise<void> {
  testBinaryAndInit()
  await testCodecAndOverflowGuard()
  testSmallInputCutoffAndI64Bypass()
  testDifferentialOracle250()
  testChainedPipelines()
  testArenaReset10000Calls()
  await testCorruptedWasmFallback()
  testAdversarialRegressions()
  testPerfGate()
  console.log('src/engine/clipperWasm/clipperWasm.test.ts: all assertions passed')
}

main().catch((error: unknown) => {
  console.error(error)
  process.exit(1)
})
