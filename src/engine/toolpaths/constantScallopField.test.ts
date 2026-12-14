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

import nodeAssert from 'node:assert/strict'
import { cpuRatio, runPerfGate } from '../../test/cpuRatio'
import type { Point } from '../../types/project'
import {
  buildGeodesicDistanceField,
  extractConstantDistanceContours,
  type ConstantDistanceContour,
  type ConstantDistanceField,
  type ConstantScallopGrid,
} from './constantScallopField'

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message)
}

/** Reference copy of legacy string-keyed contour extraction for byte-identical parity checks. */
function legacyExtractConstantDistanceContours(
  field: ConstantDistanceField,
  spacing: number,
  options?: { fillMedialGaps?: boolean },
): ConstantDistanceContour[] {
  if (!(spacing > 0) || !Number.isFinite(spacing)) return []
  const fillMedialGaps = Boolean(options?.fillMedialGaps)
  const interp = (a: Point, b: Point, av: number, bv: number, level: number): Point => {
    const range = bv - av
    const t = Math.abs(range) <= 1e-12 ? 0.5 : Math.max(0, Math.min(1, (level - av) / range))
    return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t }
  }
  const edgePt = (pts: readonly Point[], vals: readonly number[], edge: number, level: number): Point => {
    if (edge === 0) return interp(pts[0], pts[1], vals[0], vals[1], level)
    if (edge === 1) return interp(pts[1], pts[2], vals[1], vals[2], level)
    if (edge === 2) return interp(pts[2], pts[3], vals[2], vals[3], level)
    return interp(pts[3], pts[0], vals[3], vals[0], level)
  }
  const pairs = (mask: number, centreHigh: boolean): Array<[number, number]> => {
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
  const byLevel = new Map<number, Array<{ a: Point; b: Point }>>()
  for (let row = 0; row + 1 < field.height; row += 1) {
    for (let col = 0; col + 1 < field.width; col += 1) {
      const tl = row * field.width + col
      const indices = [tl, tl + 1, tl + field.width + 1, tl + field.width]
      if (indices.some((at) => field.valid[at] === 0 || !Number.isFinite(field.distance[at]))) continue
      const values = indices.map((at) => field.distance[at])
      const min = Math.min(...values)
      const max = Math.max(...values)
      const firstL = Math.max(1, Math.ceil(min / spacing))
      const lastL = Math.floor(max / spacing)
      let medialKey: number | null = null
      let medialLevel = 0
      if (fillMedialGaps && field.peakAhead) {
        const k = Math.floor(min / spacing)
        const lower = k * spacing
        const upper = (k + 1) * spacing
        const half = (k + 0.5) * spacing
        if (min < half && max >= half) {
          let maxPeak = 0
          for (const at of indices) {
            if (field.peakAhead[at] > maxPeak) maxPeak = field.peakAhead[at]
          }
          if (maxPeak > lower + 0.52 * spacing && maxPeak < upper) {
            medialKey = k * 2 + 1
            medialLevel = half
          }
        }
      }
      if (lastL < firstL && medialKey === null) continue
      const x = field.originX + (col + 0.5) * field.cellSize
      const y = field.originY + (row + 0.5) * field.cellSize
      const pts = [
        { x, y },
        { x: x + field.cellSize, y },
        { x: x + field.cellSize, y: y + field.cellSize },
        { x, y: y + field.cellSize },
      ]
      const emit = (lk: number, lv: number): void => {
        let mask = 0
        for (let c = 0; c < 4; c += 1) if (values[c] >= lv) mask |= 1 << c
        const ch = (values[0] + values[1] + values[2] + values[3]) / 4 >= lv
        const segs = byLevel.get(lk) ?? []
        for (const [ae, be] of pairs(mask, ch)) segs.push({ a: edgePt(pts, values, ae, lv), b: edgePt(pts, values, be, lv) })
        if (segs.length > 0) byLevel.set(lk, segs)
      }
      for (let li = firstL; li <= lastL; li += 1) emit(fillMedialGaps ? li * 2 : li, li * spacing)
      if (medialKey !== null) emit(medialKey, medialLevel)
    }
  }
  const tol = Math.max(field.cellSize * 1e-7, 1e-9)
  const pk = (pt: Point): string => `${Math.round(pt.x / tol)}:${Math.round(pt.y / tol)}`
  const contours: ConstantDistanceContour[] = []
  const step = fillMedialGaps ? 0.5 * spacing : spacing
  for (const [lk, segs] of [...byLevel.entries()].sort((a, b) => a[0] - b[0])) {
    const adj = new Map<string, number[]>()
    segs.forEach((s, i) => {
      for (const p of [s.a, s.b]) {
        const k = pk(p)
        const list = adj.get(k) ?? []
        list.push(i)
        adj.set(k, list)
      }
    })
    const used = new Uint8Array(segs.length)
    for (let pass = 0; pass < 2; pass += 1) {
      for (let idx = 0; idx < segs.length; idx += 1) {
        if (used[idx] !== 0) continue
        const aDeg = adj.get(pk(segs[idx].a))?.length ?? 0
        const bDeg = adj.get(pk(segs[idx].b))?.length ?? 0
        const openStart = aDeg === 1 || bDeg === 1
        if ((pass === 0) !== openStart) continue
        const startAtB = bDeg === 1
        const first = startAtB ? segs[idx].b : segs[idx].a
        let next = startAtB ? segs[idx].a : segs[idx].b
        const pts = [first, next]
        used[idx] = 1
        let closed = false
        while (true) {
          const cand = (adj.get(pk(next)) ?? []).find((c) => used[c] === 0)
          if (cand === undefined) break
          used[cand] = 1
          const seg = segs[cand]
          next = pk(seg.a) === pk(next) ? seg.b : seg.a
          if (pk(next) === pk(first)) {
            closed = true
            break
          }
          pts.push(next)
        }
        if (pts.length >= (closed ? 3 : 2)) contours.push({ level: lk * step, points: pts, closed })
      }
    }
  }
  const sk = (c: ConstantDistanceContour): readonly number[] => {
    let minX = Infinity
    let minY = Infinity
    for (const p of c.points) {
      minX = Math.min(minX, p.x)
      minY = Math.min(minY, p.y)
    }
    return [c.level, minY, minX, c.closed ? 0 : 1]
  }
  return contours.sort((l, r) => {
    const lk = sk(l)
    const rk = sk(r)
    for (let i = 0; i < lk.length; i += 1) if (lk[i] !== rk[i]) return lk[i] - rk[i]
    return l.points.length - r.points.length
  })
}

function grid(width: number, height: number, zAt: (col: number, row: number) => number): ConstantScallopGrid {
  const cutterLocationZ = new Float64Array(width * height)
  const valid = new Uint8Array(width * height)
  valid.fill(1)
  for (let row = 0; row < height; row += 1) {
    for (let col = 0; col < width; col += 1) cutterLocationZ[row * width + col] = zAt(col, row)
  }
  return { width, height, originX: 0, originY: 0, cellSize: 1, cutterLocationZ, valid }
}

function testFlatDistanceUsesNearestBoundary(): void {
  const field = buildGeodesicDistanceField(grid(7, 7, () => 4))
  assert(field, 'flat field should resolve')
  assert(Math.abs(field.distance[3 * 7 + 3] - 3) < 1e-9, `centre distance should be 3, got ${field.distance[24]}`)
}

function testInclinedDistanceUsesTrue3DEdgeLength(): void {
  const field = buildGeodesicDistanceField(grid(7, 101, (col) => col))
  assert(field, 'inclined field should resolve')
  const centre = 50 * 7 + 3
  const expected = 3 * Math.sqrt(2)
  assert(Math.abs(field.distance[centre] - expected) < 1e-9,
    `inclined distance should be ${expected}, got ${field.distance[centre]}`)
}

function testHoleAndDisconnectedComponentsSeedIndependently(): void {
  const input = grid(9, 7, () => 0)
  for (let row = 0; row < input.height; row += 1) input.valid[row * input.width + 4] = 0
  input.valid[3 * input.width + 1] = 0
  const field = buildGeodesicDistanceField(input)
  assert(field, 'disconnected field should resolve')
  assert(field.distance[3 * input.width + 2] === 0, 'cell beside a hole must be a seed')
  assert(Number.isFinite(field.distance[3 * input.width + 6]), 'second component must receive distances')
}

function testLevelSetsJoinIntoStableClosedContours(): void {
  const field = buildGeodesicDistanceField(grid(9, 9, () => 0))
  assert(field, 'contour field should resolve')
  const first = extractConstantDistanceContours(field, 2)
  const second = extractConstantDistanceContours(field, 2)
  assert(first.length > 0, 'distance field should emit an inset contour')
  assert(first.some((contour) => contour.closed), 'square inset should join into a closed contour')
  assert(JSON.stringify(first) === JSON.stringify(second), 'contour extraction must be deterministic')
}

function testAmbiguousCellProducesTwoDeterministicSegments(): void {
  const field: ConstantDistanceField = {
    width: 2,
    height: 2,
    originX: 0,
    originY: 0,
    cellSize: 1,
    cutterLocationZ: new Float64Array(4),
    valid: new Uint8Array([1, 1, 1, 1]),
    distance: new Float64Array([2, 0, 2, 0]),
  }
  const contours = extractConstantDistanceContours(field, 1)
  assert(contours.length === 2, `ambiguous cell should emit two fragments, got ${contours.length}`)
  assert(contours.every((contour) => !contour.closed && contour.points.length === 2),
    'ambiguous fragments should remain two-point open contours')
}

function testByteIdenticalContoursAcrossFixtures(): void {
  // 1. Planar ramp
  const rampField = buildGeodesicDistanceField(grid(19, 15, (col, row) => 0.4 * col + 0.2 * row))
  assert(rampField, 'ramp field')
  nodeAssert.deepEqual(
    extractConstantDistanceContours(rampField, 1.2),
    legacyExtractConstantDistanceContours(rampField, 1.2),
    'planar ramp contours must match legacy byte-identically',
  )

  // 2. Saddle dome with both centreHigh branches and exact corner level crossings
  const saddleField: ConstantDistanceField = {
    width: 6,
    height: 6,
    originX: 1.5,
    originY: -2.25,
    cellSize: 0.5,
    cutterLocationZ: new Float64Array(36),
    valid: new Uint8Array(36).fill(1),
    distance: new Float64Array([
      0.0, 0.4, 1.8, 0.4, 0.0, 0.2,
      0.4, 1.0, 0.5, 1.0, 0.4, 0.6,
      1.8, 0.5, 1.0, 0.5, 1.8, 1.2,
      0.4, 1.0, 0.5, 1.0, 0.4, 0.3,
      0.0, 0.4, 1.8, 0.4, 0.0, 0.1,
      0.2, 0.6, 1.2, 0.3, 0.1, 0.0,
    ]),
  }
  nodeAssert.deepEqual(
    extractConstantDistanceContours(saddleField, 0.5),
    legacyExtractConstantDistanceContours(saddleField, 0.5),
    'saddle and exact-corner crossings must match legacy byte-identically',
  )

  // 3. Multi-island holes + fillMedialGaps
  const holed = grid(21, 21, (col, row) => Math.sin(col * 0.3) + Math.cos(row * 0.3))
  for (let r = 6; r <= 8; r += 1) {
    for (let c = 6; c <= 8; c += 1) holed.valid[r * holed.width + c] = 0
  }
  for (let r = 13; r <= 15; r += 1) {
    for (let c = 12; c <= 14; c += 1) holed.valid[r * holed.width + c] = 0
  }
  const localSpacing = new Float64Array(holed.width * holed.height).fill(0.9)
  const dialField = buildGeodesicDistanceField(holed, {
    localSpacing,
    queueMode: 'dial',
    recordMedialPeaks: true,
  })
  assert(dialField, 'dial field with holes')
  nodeAssert.deepEqual(
    extractConstantDistanceContours(dialField, 1.0, { fillMedialGaps: true }),
    legacyExtractConstantDistanceContours(dialField, 1.0, { fillMedialGaps: true }),
    'multi-island fillMedialGaps contours must match legacy byte-identically',
  )
}

function testOpenChainBeforeClosedTraversal(): void {
  // Multi-segment open boundary chain (4 segments across 4 cells): middle segments have
  // degree 2 at both endpoints. Walking closed loops before open starts splits this chain
  // into fragments; open-before-closed MUST keep it as 1 unbroken open contour.
  const field: ConstantDistanceField = {
    width: 6,
    height: 3,
    originX: 0,
    originY: 0,
    cellSize: 1,
    cutterLocationZ: new Float64Array(18),
    valid: new Uint8Array(18).fill(1),
    distance: new Float64Array([
      0.2, 0.4, 0.6, 0.8, 0.9, 0.95,
      1.6, 1.5, 1.4, 1.3, 1.2, 1.1,
      2.2, 2.1, 2.0, 1.9, 1.8, 1.7,
    ]),
  }
  const contours = extractConstantDistanceContours(field, 1.0)
  nodeAssert.deepEqual(contours, legacyExtractConstantDistanceContours(field, 1.0))
  const openChains = contours.filter((c) => c.level === 1 && !c.closed)
  assert(openChains.length === 1, `expected 1 unbroken open chain at level 1, got ${openChains.length}`)
  assert(openChains[0].points.length === 6, `expected 6 points in unbroken chain, got ${openChains[0].points.length}`)
}

function testZeroAllocationContourPerfGate(): void {
  const denseField = buildGeodesicDistanceField(grid(120, 120, (col, row) => 0.15 * Math.hypot(col - 60, row - 60)))
  assert(denseField, 'dense field')
  // Warm JIT
  extractConstantDistanceContours(denseField, 0.5)
  extractConstantDistanceContours(denseField, 25)

  runPerfGate('constantScallop extractConstantDistanceContours', () => {
    // Recorded measurements (docs/PERF_ASSERTIONS.md, 120x120 grid, subject spacing=0.5 vs ref spacing=25):
    //   Baseline (3-range integer vertex IDs + flat Int32Array adjacency): subject=7.19ms, ref=0.38ms, ratio=18.92x
    //   Regressed (legacy `${x}:${y}` string-keyed Map + per-cell arrays): subject=27.48ms, ref=0.38ms, ratio=73.66x
    //   Geometric midpoint threshold: sqrt(18.92 * 73.66) = 37.3 -> 37x
    const measured = cpuRatio(
      { run: () => { extractConstantDistanceContours(denseField, 0.5) } },
      { run: () => { extractConstantDistanceContours(denseField, 25) } },
    )
    console.log(
      `  constantScallop contour ratio: ${measured.ratio.toFixed(2)}x `
      + `(subject=${measured.subjectMs.toFixed(2)}ms, ref=${measured.referenceMs.toFixed(2)}ms)`,
    )
    assert(
      measured.ratio < 37,
      `expected integer-edge contour extraction ratio < 37x, got ${measured.ratio.toFixed(2)}x`,
    )
  })
}

function testLargeGridUsesDialByDefaultAndHeapWhenRequested(): void {
  const width = 500
  const height = 500
  const largeGrid = grid(width, height, (col, row) => 0.05 * (col + row))
  const localSpacing = new Float32Array(width * height).fill(1.25)

  const defaultStats = { pops: 0 }
  const defaultField = buildGeodesicDistanceField(largeGrid, { stats: defaultStats })
  assert(defaultField, 'default >=250k field without localSpacing')
  assert(defaultStats.pops === width * height, `expected dial pops=${width * height}, got ${defaultStats.pops}`)
  const explicitDialNoLocal = buildGeodesicDistanceField(largeGrid, { queueMode: 'dial' })
  assert(explicitDialNoLocal, 'explicit dial >=250k field without localSpacing')
  nodeAssert.deepEqual(defaultField.distance, explicitDialNoLocal.distance, '>=250k default without localSpacing must match dial')

  const explicitHeap = buildGeodesicDistanceField(largeGrid, { queueMode: 'heap' })
  assert(explicitHeap, 'explicit heap >=250k field')
  assert(
    Math.abs(defaultField.distance[250 * width + 250] - explicitHeap.distance[250 * width + 250]) < 1e-6,
    '>=250k dial default must closely match explicit heap',
  )

  const dialStats = { pops: 0 }
  const defaultAdaptive = buildGeodesicDistanceField(largeGrid, { localSpacing, stats: dialStats })
  assert(defaultAdaptive, 'default >=250k field with localSpacing')
  assert(dialStats.pops === width * height, `expected dial pops=${width * height}, got ${dialStats.pops}`)
  const explicitDial = buildGeodesicDistanceField(largeGrid, { localSpacing, queueMode: 'dial' })
  assert(explicitDial, 'explicit dial >=250k field')
  nodeAssert.deepEqual(defaultAdaptive.distance, explicitDial.distance, '>=250k default with localSpacing must match dial')
}

function run(): void {
  testFlatDistanceUsesNearestBoundary()
  testInclinedDistanceUsesTrue3DEdgeLength()
  testHoleAndDisconnectedComponentsSeedIndependently()
  testLevelSetsJoinIntoStableClosedContours()
  testAmbiguousCellProducesTwoDeterministicSegments()
  testByteIdenticalContoursAcrossFixtures()
  testOpenChainBeforeClosedTraversal()
  testLargeGridUsesDialByDefaultAndHeapWhenRequested()
  testZeroAllocationContourPerfGate()
  console.log('constantScallopField tests passed')
}

run()
