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
 * Unit tests for vendored Boost-1.0 Clipper2 WASM adapter (`src/engine/clipper2Wasm/`).
 *
 * Run with: ./node_modules/.bin/tsx src/engine/clipper2Wasm/clipper2Wasm.test.ts
 */

import assert from 'node:assert/strict'
import ClipperLib from 'clipper-lib'
import type { ClipperPath } from '../toolpaths/types'
import {
  clipperAreaWasm,
  executeClipperBooleanPolyTreeWasm,
  executeClipperBooleanWasm,
  executeClipperOffsetWasm,
  getClipper2WasmMemoryStats,
  initClipper2Wasm,
  isClipper2WasmReady,
  pointInPolygonWasm,
  resetClipper2WasmForTest,
  setClipper2WasmDisabledForTest,
} from './index'

function rect(x: number, y: number, w: number, h: number): ClipperPath {
  return [
    { X: x, Y: y },
    { X: x + w, Y: y },
    { X: x + w, Y: y + h },
    { X: x, Y: y + h },
  ]
}

function holeRect(x: number, y: number, w: number, h: number): ClipperPath {
  return rect(x, y, w, h).reverse()
}

function totalSignedArea(paths: readonly ClipperPath[]): number {
  let sum = 0
  for (const p of paths) sum += clipperAreaWasm(p)
  return sum
}

async function main(): Promise<void> {
  const ok = await initClipper2Wasm()
  assert.equal(ok, true, 'Clipper2 WASM should load and validate in Node')
  assert.equal(isClipper2WasmReady(), true)

  const stats0 = getClipper2WasmMemoryStats()
  assert.equal(stats0.ready, true)
  assert.equal(stats0.simd128Supported, true)
  assert.ok(stats0.heapBase > 0)

  // 1. Signed area parity against Clipper1
  const outer = rect(0, 0, 200_000, 100_000)
  const hole = holeRect(40_000, 20_000, 50_000, 50_000)
  assert.equal(clipperAreaWasm(outer), ClipperLib.Clipper.Area(outer))
  assert.equal(clipperAreaWasm(hole), ClipperLib.Clipper.Area(hole))
  assert.ok(clipperAreaWasm(outer) > 0)
  assert.ok(clipperAreaWasm(hole) < 0)

  // 2. PointInPolygon semantics: IsOutside -> 0, IsOn -> -1, IsInside -> 1
  const pipSamples = [
    { X: 100_000, Y: 50_000 }, // inside
    { X: 0, Y: 50_000 },       // on edge
    { X: 0, Y: 0 },            // on vertex
    { X: -1, Y: 50_000 },      // outside
    { X: 200_001, Y: 50_000 }, // outside
  ]
  for (const pt of pipSamples) {
    const expected = (ClipperLib.Clipper as unknown as {
      PointInPolygon(p: { X: number; Y: number }, poly: ClipperPath): number
    }).PointInPolygon(pt, outer)
    assert.equal(pointInPolygonWasm(pt, outer), expected, `PointInPolygon mismatch at (${pt.X}, ${pt.Y})`)
  }

  // 3. Boolean operations & PolyTree island-hole nesting parity
  const subj = [rect(0, 0, 1_000_000, 1_000_000)]
  const clip = [
    rect(200_000, 200_000, 600_000, 600_000),
    holeRect(350_000, 350_000, 300_000, 300_000), // inner island preserved after Difference
  ]

  for (const clipType of [
    ClipperLib.ClipType.ctUnion,
    ClipperLib.ClipType.ctIntersection,
    ClipperLib.ClipType.ctDifference,
    ClipperLib.ClipType.ctXor,
  ]) {
    const wasmFlat = executeClipperBooleanWasm(subj, clip, clipType, ClipperLib.PolyFillType.pftNonZero)
    setClipper2WasmDisabledForTest(true)
    const jsFlat = executeClipperBooleanWasm(subj, clip, clipType, ClipperLib.PolyFillType.pftNonZero)
    setClipper2WasmDisabledForTest(false)
    assert.equal(totalSignedArea(wasmFlat), totalSignedArea(jsFlat), `area mismatch for clipType=${clipType}`)
  }

  // Difference with island inside hole: PolyTree must produce Outer -> Hole -> Island
  const tree = executeClipperBooleanPolyTreeWasm(subj, clip, ClipperLib.ClipType.ctDifference)
  const level1 = tree.Childs()
  assert.equal(level1.length, 1, 'expected 1 root outer polygon')
  assert.equal(level1[0].IsHole(), false)
  assert.ok(clipperAreaWasm(level1[0].Contour()) > 0)

  const level2 = level1[0].Childs()
  assert.equal(level2.length, 1, 'expected 1 hole inside outer')
  assert.equal(level2[0].IsHole(), true)
  assert.ok(clipperAreaWasm(level2[0].Contour()) < 0)

  const level3 = level2[0].Childs()
  assert.equal(level3.length, 1, 'expected 1 island inside hole (0 dropped island holes)')
  assert.equal(level3[0].IsHole(), false)
  assert.ok(clipperAreaWasm(level3[0].Contour()) > 0)

  // EvenOdd fill rule parity
  const eoUnion = executeClipperBooleanWasm(
    [rect(0, 0, 100_000, 100_000), rect(20_000, 20_000, 60_000, 60_000)],
    [],
    ClipperLib.ClipType.ctUnion,
    ClipperLib.PolyFillType.pftEvenOdd,
  )
  assert.equal(totalSignedArea(eoUnion), 100_000 * 100_000 - 60_000 * 60_000)

  // 4. Offset parity: JoinType (Square/Round/Miter), EndType (OpenSquare..Polygon), ArcTolerance=0.25 default, negative winding
  const sq = rect(0, 0, 200_000, 200_000)
  const innerHole = holeRect(60_000, 60_000, 80_000, 80_000)
  const offInset = executeClipperOffsetWasm([sq, innerHole], -10_000, ClipperLib.JoinType.jtMiter)
  assert.equal(offInset.length, 2)
  assert.equal(totalSignedArea(offInset), 180_000 * 180_000 - 100_000 * 100_000)

  // Negative-wound single input must still expand and emit positive area (matching Clipper1)
  const offNegInput = executeClipperOffsetWasm([holeRect(0, 0, 100_000, 100_000)], 10_000, ClipperLib.JoinType.jtMiter)
  assert.equal(offNegInput.length, 1)
  assert.equal(clipperAreaWasm(offNegInput[0]), 120_000 * 120_000)

  // Default arcTolerance (0.25) vs explicit arcTolerance
  const wasmRoundDefault = executeClipperOffsetWasm([sq], 20_000, ClipperLib.JoinType.jtRound)
  setClipper2WasmDisabledForTest(true)
  const jsRoundDefault = executeClipperOffsetWasm([sq], 20_000, ClipperLib.JoinType.jtRound)
  setClipper2WasmDisabledForTest(false)
  assert.equal(wasmRoundDefault.length, 1)
  assert.equal(jsRoundDefault.length, 1)
  assert.ok(
    Math.abs(wasmRoundDefault[0].length - jsRoundDefault[0].length) <= 4,
    `default arcTolerance=0.25 round vertex count mismatch: wasm=${wasmRoundDefault[0].length}, js=${jsRoundDefault[0].length}`,
  )

  // Open EndTypes (etOpenSquare=0, etOpenRound=1, etOpenButt=2, etClosedLine=3)
  const openLine: ClipperPath = [{ X: 0, Y: 0 }, { X: 100_000, Y: 0 }]
  for (const endType of [0, 1, 2]) {
    const out = executeClipperOffsetWasm([openLine], 10_000, ClipperLib.JoinType.jtRound, endType)
    assert.equal(out.length, 1, `expected closed offset for endType=${endType}`)
    assert.ok(clipperAreaWasm(out[0]) > 0)
  }
  const closedLine = executeClipperOffsetWasm(
    [[{ X: 0, Y: 0 }, { X: 100_000, Y: 0 }, { X: 100_000, Y: 100_000 }, { X: 0, Y: 100_000 }]],
    10_000,
    ClipperLib.JoinType.jtMiter,
    3,
  )
  assert.equal(closedLine.length, 2, 'etClosedLine should offset both sides into outer + inner ring')

  // 5. Coordinate safety: <= 2^52 runs in WASM losslessly; > 2^52 falls back to JS clipper-lib
  const largeSafe = rect(2 ** 52 - 200, 0, 100, 100)
  const largeSafeUnion = executeClipperBooleanWasm([largeSafe], [], ClipperLib.ClipType.ctUnion)
  assert.equal(largeSafeUnion.length, 1)
  assert.equal(clipperAreaWasm(largeSafeUnion[0]), 10_000)

  // > 2^52 falls back to JS clipper-lib (whose RangeTest invokes ClipperLib.Error for > hiRange)
  const huge = rect(2 ** 53, 0, 100, 100)
  let fellBackToJs = false
  try {
    executeClipperBooleanWasm([huge], [], ClipperLib.ClipType.ctUnion)
  } catch {
    fellBackToJs = true
  }
  assert.equal(fellBackToJs, true, '> 2^52 coordinates must fall back to JS clipper-lib')

  // 6. Test disable/reset & memory leak check (all result allocations freed)
  const beforeMem = getClipper2WasmMemoryStats()
  for (let iter = 0; iter < 50; iter += 1) {
    executeClipperBooleanWasm(subj, clip, ClipperLib.ClipType.ctDifference)
    executeClipperOffsetWasm([sq, innerHole], -10_000, ClipperLib.JoinType.jtRound)
  }
  const afterMem = getClipper2WasmMemoryStats()
  assert.equal(
    afterMem.allocatedBytes,
    beforeMem.allocatedBytes,
    `WASM heap leaked across 50 iterations: before=${beforeMem.allocatedBytes}, after=${afterMem.allocatedBytes}`,
  )

  resetClipper2WasmForTest()
  assert.equal(isClipper2WasmReady(), false)
  const fallbackRes = executeClipperBooleanWasm(subj, clip, ClipperLib.ClipType.ctDifference)
  assert.ok(fallbackRes.length > 0, 'JS fallback must work after resetClipper2WasmForTest()')

  assert.equal(await initClipper2Wasm(), true)
  console.log('Clipper2 WASM parity, PolyTree, Offset, >2^52 safety & heap leak checks: PASSED')
}

await main()
