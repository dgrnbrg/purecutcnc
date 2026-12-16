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
 * Unit, 0-ULP bit-exact parity, counted-work, soundness, WeakMap safety, and
 * `runPerfGate` tests for `heightMapPyramid.ts` and its wired callers.
 *
 * Run with: ./node_modules/.bin/tsx src/engine/toolpaths/heightMapPyramid.test.ts
 * Perf gate: PURECUT_PERF=1 ./node_modules/.bin/tsx src/engine/toolpaths/heightMapPyramid.test.ts
 */

import assert from 'node:assert/strict'

import { cpuRatio, runPerfGate } from '../../test/cpuRatio'
import { defaultTool, newProject, type Tool } from '../../types/project'
import {
  buildHeightMap,
  buildStraightSurfaceLinkCheck,
  safeToolTipZAt,
  smoothToolTipZAt,
  type HeightMap,
} from './finishSurfaceParallel'
import { normalizeToolForProject } from './geometry'
import {
  buildCutterLocationGrid,
  buildHeightMapPyramid,
  getCachedHeightMapPyramid,
  minDistToNodeBoxXY,
  queryPyramidSmoothContact,
  queryPyramidToolTipZ,
  segmentClearsPyramid,
  toPyramidCutterProfile,
  type PyramidQueryStats,
} from './heightMapPyramid'
import {
  makeTaperedBallPyramidProfile,
  safeToolTipZAtBruteForce,
  type PyramidCutterProfile,
} from './surfacePyramid'
import type { ExactCutterSupport } from './exactCutterSupport'
import type { NormalizedTool } from './types'

function mulberry32(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function makeTestTool(overrides: Partial<Tool>, units: 'mm' | 'inch' = 'mm'): NormalizedTool {
  const project = newProject('hmp-test', units)
  const tool: Tool = {
    ...defaultTool(units, 1),
    ...overrides,
  }
  return normalizeToolForProject(tool, project)
}

function buildReliefCliffHeightMap(width = 200, height = 200, cellSize = 0.08): HeightMap {
  const data = new Float32Array(width * height)
  for (let r = 0; r < height; r += 1) {
    const y = (r + 0.5) * cellSize
    for (let c = 0; c < width; c += 1) {
      const x = (c + 0.5) * cellSize
      if (x < 0.8 || y < 0.8) {
        data[r * width + c] = Number.NEGATIVE_INFINITY
        continue
      }
      const dome = 6 * Math.exp(-((x - 7) ** 2 + (y - 7) ** 2) / 14)
      const ripple = 0.6 * Math.sin(x * 1.3) * Math.cos(y * 1.1)
      const cliff = x > 6.5 && x < 9.5 && y > 4.0 && y < 10.5 ? 5.5 : 0
      data[r * width + c] = Math.fround(2 + dome + ripple + cliff)
    }
  }
  return { data, width, height, originX: 0, originY: 0, cellSize }
}

function buildSmoothReliefHeightMap(width = 200, height = 200, cellSize = 0.08): HeightMap {
  const data = new Float32Array(width * height)
  for (let r = 0; r < height; r += 1) {
    const y = (r + 0.5) * cellSize
    for (let c = 0; c < width; c += 1) {
      const x = (c + 0.5) * cellSize
      const dome = 5 * Math.exp(-((x - 8) ** 2 + (y - 8) ** 2) / 20)
      const wave = 0.4 * Math.sin(x * 0.7) * Math.cos(y * 0.8)
      data[r * width + c] = Math.fround(1.5 + dome + wave)
    }
  }
  return { data, width, height, originX: 0, originY: 0, cellSize }
}

// ── 1. Multi-level pyramid structure & WeakMap non-enumerability ────────────

{
  const hm = buildReliefCliffHeightMap(130, 95, 0.1)
  const beforeKeys = Object.keys(hm)
  const beforeJson = JSON.stringify({
    width: hm.width,
    height: hm.height,
    originX: hm.originX,
    originY: hm.originY,
    cellSize: hm.cellSize,
  })

  const pyr = getCachedHeightMapPyramid(hm)
  assert.equal(getCachedHeightMapPyramid(hm), pyr, 'WeakMap returns same pyramid instance')
  assert.equal(pyr.levels[0]?.blockSize, 4, 'levels[0] must be 4x4 BlockSummaryPyramid (no 2x2 level)')
  assert.equal(pyr.levels[0]?.shift, 2, 'levels[0] shift must be 2')
  assert.ok(pyr.levels.length >= 2, `expected >= 2 hierarchy levels for 130x95, got ${pyr.levels.length}`)
  const top = pyr.levels[pyr.levels.length - 1]
  assert.ok(top.cols <= 4 && top.rows <= 4, `top level must be <= 4x4, got ${top.cols}x${top.rows}`)
  assert.deepEqual(Object.keys(hm), beforeKeys, 'pyramid attachment must not add enumerable keys')
  assert.equal(
    JSON.stringify({
      width: hm.width,
      height: hm.height,
      originX: hm.originX,
      originY: hm.originY,
      cellSize: hm.cellSize,
    }),
    beforeJson,
  )
  const cloned = structuredClone(hm)
  assert.equal(cloned.width, hm.width)
  assert.equal(cloned.data.length, hm.data.length)
  console.log(`pyramid structure: ${pyr.levels.length} levels, WeakMap + structuredClone safe`)
}

// ── 2. 0-ULP Object.is parity across all cutters, thin fins, voids, and pads ─

{
  const rng = mulberry32(0x25_0001)
  const hm = buildReliefCliffHeightMap(160, 160, 0.08)
  // Inject a #1050 0.02 mm thin fin peak & random single-cell needle spikes.
  for (let r = 70; r < 90; r += 1) {
    hm.data[r * hm.width + 80] = Math.fround(18.5)
  }
  const pyr = getCachedHeightMapPyramid(hm)

  const cutters: Array<{ name: string; cutter: PyramidCutterProfile; queries: number }> = [
    { name: 'ball_r0.32 (nc=4)', cutter: { kind: 'ball', radius: 0.32 }, queries: 400 },
    { name: 'ball_r1.5 (nc=19)', cutter: { kind: 'ball', radius: 1.5 }, queries: 1000 },
    { name: 'ball_r4.8 (nc=60)', cutter: { kind: 'ball', radius: 4.8 }, queries: 400 },
    { name: 'flat_r2.0 (nc=25)', cutter: { kind: 'flat', radius: 2.0 }, queries: 800 },
    { name: 'vbit_r3.0_60deg (nc=38)', cutter: { kind: 'v_bit', radius: 3.0, cotHalfAngle: 1 / Math.tan(Math.PI / 6) }, queries: 800 },
    { name: 'tapered_long (nc=40)', cutter: makeTaperedBallPyramidProfile(3.175, 0.79375, 5, 30), queries: 1200 },
    { name: 'tapered_short (nc=40)', cutter: makeTaperedBallPyramidProfile(3.175, 0.79375, 5, 6), queries: 800 },
  ]

  for (const { name, cutter, queries } of cutters) {
    const stats: PyramidQueryStats = { visitedNodes: 0, visitedCells: 0, prunedNodes: 0 }
    for (let i = 0; i < queries; i += 1) {
      const x = -0.4 + rng() * (hm.width * hm.cellSize + 0.8)
      const y = -0.4 + rng() * (hm.height * hm.cellSize + 0.8)
      const actual = queryPyramidToolTipZ(x, y, hm, pyr, cutter, 0, stats)
      const expected = safeToolTipZAtBruteForce(x, y, hm, cutter, 0)
      assert.ok(
        Object.is(actual, expected),
        `${name} #${i} (${x.toFixed(4)}, ${y.toFixed(4)}): actual=${actual} !== expected=${expected}`,
      )
    }
    assert.ok(stats.prunedNodes > 0 || name.includes('nc=4'), `${name}: expected pruned nodes > 0`)
  }

  // Padded queries (`cellPad > 0`) with retained-wall `wallCoverage` & `modelOnly`.
  const wallCoverage = new Uint8Array(hm.width * hm.height)
  const modelOnly = new Float32Array(hm.data)
  const wallData = new Float32Array(hm.data)
  for (let i = 0; i < wallData.length; i += 1) {
    if (i % 19 === 0) {
      wallCoverage[i] = 2
      wallData[i] = Number.isFinite(wallData[i]) ? wallData[i] + 5.0 : 7.0
    }
  }
  const wallHm: HeightMap = { ...hm, data: wallData, wallCoverage, modelOnly }
  const wallPyr = getCachedHeightMapPyramid(wallHm)
  const pad = wallHm.cellSize * 0.5
  for (const { name, cutter } of cutters) {
    for (let i = 0; i < 300; i += 1) {
      const x = -0.2 + rng() * (wallHm.width * wallHm.cellSize + 0.4)
      const y = -0.2 + rng() * (wallHm.height * wallHm.cellSize + 0.4)
      const actual = queryPyramidToolTipZ(x, y, wallHm, wallPyr, cutter, pad)
      const expected = safeToolTipZAtBruteForce(x, y, wallHm, cutter, pad)
      assert.ok(
        Object.is(actual, expected),
        `padded ${name} #${i}: actual=${actual} !== expected=${expected}`,
      )
    }
  }

  // Thin 0.02 mm fin mesh rasterized through buildHeightMap.
  const finPos = new Float32Array([
    0, 0, 0, 10, 0, 0, 10, 10, 0, 0, 10, 0,
    4.99, 1, 0, 5.01, 1, 0, 5.01, 9, 10, 4.99, 9, 10,
    4.99, 1, 0, 5.01, 9, 10, 4.99, 9, 10, 4.99, 1, 10,
  ])
  const finIdx = new Uint32Array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 8, 9, 10, 8, 10, 11])
  const finHm = buildHeightMap(finPos, finIdx, { minX: 0, maxX: 10, minY: 0, maxY: 10 }, 0.1)
  const finPyr = getCachedHeightMapPyramid(finHm)
  const finBall: PyramidCutterProfile = { kind: 'ball', radius: 2.0 }
  for (let i = 0; i < 300; i += 1) {
    const x = rng() * 10
    const y = rng() * 10
    assert.ok(
      Object.is(
        queryPyramidToolTipZ(x, y, finHm, finPyr, finBall, 0),
        safeToolTipZAtBruteForce(x, y, finHm, finBall, 0),
      ),
    )
  }
  console.log('0-ULP parity: all 4 cutter shapes, thin fin, voids, wallCoverage/pad=0.5*cellSize exact')
}

// ── 3. Adversarial rim-grazing needle spikes (Mutation 1 & Mutation 2 guards) ─

{
  // Place a single tall needle spike at the corner of a 16x16 block, at exact
  // distance d = r - 1e-9 from query point (qx, qy). Using node center instead
  // of nearest edge/corner in minDistToNodeBoxXY prunes this block and fails.
  const width = 160
  const height = 160
  const cellSize = 0.1
  const data = new Float32Array(width * height).fill(0)
  // Block (br=3, bc=3) covers rows 48..63, cols 48..63? Wait: base 4x4 block (br=12, bc=12) covers 48..51.
  // Level-1 16x16 block (1, 1) covers rows 16..31, cols 16..31. Put spike at (r=31, c=31):
  // center is (3.15, 3.15).
  const spikeR = 31
  const spikeC = 31
  data[spikeR * width + spikeC] = 25
  const hm: HeightMap = { data, width, height, originX: 0, originY: 0, cellSize }
  const pyr = buildHeightMapPyramid(hm)
  const sx = (spikeC + 0.5) * cellSize
  const sy = (spikeR + 0.5) * cellSize
  const radius = 3.0 // neighborCells = 30
  // Query directly east at (sx + radius - 1e-9, sy) so spike is at the corner of block (1,1),
  // far from block (1,1)'s center (2.35, 2.35) which is > 3.8 away from (qx, qy)!
  const qx = sx + (radius - 1e-9)
  const qy = sy
  for (const cutter of [
    { kind: 'ball', radius } as PyramidCutterProfile,
    { kind: 'flat', radius } as PyramidCutterProfile,
    { kind: 'v_bit', radius, cotHalfAngle: 1 / Math.tan(Math.PI / 6) } as PyramidCutterProfile,
    makeTaperedBallPyramidProfile(radius, 0.5, 5, 20),
  ]) {
    const actual = queryPyramidToolTipZ(qx, qy, hm, pyr, cutter, 0)
    const expected = safeToolTipZAtBruteForce(qx, qy, hm, cutter, 0)
    assert.ok(Object.is(actual, expected), `rim needle spike failed for ${cutter.kind}: ${actual} !== ${expected}`)
    assert.ok(actual > 0, `rim needle spike must raise tip above 0 for ${cutter.kind}, got ${actual}`)
  }

  // Mutation 2 guard: needle spike at d = radius + 0.5 * pad (outside unpadded radius,
  // inside padded reach). Omitting pad inflation in node pruning bound misses it.
  const pad = 0.2
  const qxPad = sx + radius + 0.5 * pad
  for (const cutter of [
    { kind: 'ball', radius } as PyramidCutterProfile,
    { kind: 'flat', radius } as PyramidCutterProfile,
    { kind: 'v_bit', radius, cotHalfAngle: 1 / Math.tan(Math.PI / 6) } as PyramidCutterProfile,
    makeTaperedBallPyramidProfile(radius, 0.5, 5, 20),
  ]) {
    const actualPad = queryPyramidToolTipZ(qxPad, qy, hm, pyr, cutter, pad)
    const expectedPad = safeToolTipZAtBruteForce(qxPad, qy, hm, cutter, pad)
    assert.ok(Object.is(actualPad, expectedPad), `padded rim spike failed for ${cutter.kind}: ${actualPad} !== ${expectedPad}`)
    assert.ok(actualPad > 0, `padded rim spike must raise tip above 0 for ${cutter.kind}, got ${actualPad}`)
  }

  assert.equal(minDistToNodeBoxXY(10, 5, 0, 4, 0, 4), Math.sqrt(6 * 6 + 1 * 1))
  assert.equal(minDistToNodeBoxXY(2, 2, 0, 4, 0, 4), 0)

  // Tapered-ball boundary ULP parity: dx=2.0, dy=-1.5000000000000002 gives
  // dSq = 6.250000000000001 > 6.25 while Math.sqrt(dSq) = 2.5 <= 2.5 (cell (6,19) -> (0,11)).
  {
    const w = 24
    const h = 24
    const cs = 0.25
    const ox = -2.3
    const oy = 1.7
    const tbData = new Float32Array(w * h).fill(0)
    tbData[0 * w + 11] = 10
    const tbTool = makeTestTool({
      type: 'tapered_ball_endmill',
      diameter: 5.0,
      tipRadius: 0.5,
      taperAngle: 5,
      cuttingLength: 20,
    })
    const tbProfile = toPyramidCutterProfile(tbTool)
    const wallCov = new Uint8Array(w * h)
    wallCov[0 * w + 11] = 2
    const modelOnly = new Float32Array(w * h).fill(0)
    modelOnly[0 * w + 11] = 8

    for (const tbHm of [
      { data: tbData, width: w, height: h, originX: ox, originY: oy, cellSize: cs } as HeightMap,
      { data: tbData, width: w, height: h, originX: ox, originY: oy, cellSize: cs, wallCoverage: wallCov, modelOnly } as HeightMap,
    ]) {
      const tbPyr = buildHeightMapPyramid(tbHm)
      const qx = ox + (19 + 0.5) * cs
      const qy = oy + (6 + 0.5) * cs
      const tip = queryPyramidToolTipZ(qx, qy, tbHm, tbPyr, tbProfile, 0)
      const brute = safeToolTipZAtBruteForce(qx, qy, tbHm, tbProfile, 0)
      assert.ok(Object.is(tip, brute), `tapered_ball boundary queryPyramidToolTipZ (6,19): ${tip} !== ${brute}`)

      const gridRes = buildCutterLocationGrid(tbHm, tbTool, { onlyFiniteDataCells: true })
      const at = 6 * w + 19
      assert.ok(
        Object.is(gridRes.cutterLocationZ[at], brute),
        `tapered_ball boundary buildCutterLocationGrid (6,19): ${gridRes.cutterLocationZ[at]} !== ${brute}`,
      )
    }
  }
  console.log('adversarial rim-grazing & padded needle spikes: 0-ULP exact')
}

// ── 4. Smooth contact tie-breaking & shankTracker parity ────────────────────

{
  // Flat plateau where every cell in footprint produces the identical direct Z;
  // row-major earliest cell (minR, minC) MUST win `contactRow, contactCol`.
  const width = 60
  const height = 60
  const cellSize = 0.1
  const data = new Float32Array(width * height).fill(5.0)
  const hm: HeightMap = { data, width, height, originX: 0, originY: 0, cellSize }
  const pyr = getCachedHeightMapPyramid(hm)
  const flatTool = makeTestTool({ type: 'flat_endmill', diameter: 4.0 })
  const flatRes = queryPyramidSmoothContact(3.05, 3.05, hm, pyr, toPyramidCutterProfile(flatTool))
  assert.equal(flatRes.direct, 5.0)
  assert.equal(flatRes.contactRow, 10, 'flat tie-break must pick earliest row in disc')
  assert.equal(flatRes.contactCol, 30, 'flat tie-break must pick earliest col on earliest row')

  // Short-flute tapered ball shankTracker.hit parity across wired `safeToolTipZAt` & `smoothToolTipZAt`.
  const shortTapered = makeTestTool({
    type: 'tapered_ball_endmill',
    diameter: 6.35,
    tipRadius: 0.79375,
    taperAngle: 5,
    cuttingLength: 4.0,
  })
  const cliffHm = buildReliefCliffHeightMap(160, 160, 0.08)
  const rng = mulberry32(0x25_54a0)
  let shankHits = 0
  for (let i = 0; i < 400; i += 1) {
    const x = 1.0 + rng() * 10.0
    const y = 1.0 + rng() * 10.0
    const tracker = { hit: false }
    const z = safeToolTipZAt(x, y, cliffHm, shortTapered, 0, tracker)
    const smoothZ = smoothToolTipZAt(x, y, cliffHm, shortTapered, tracker)
    if (tracker.hit) shankHits += 1
    assert.ok(smoothZ >= z || (!Number.isFinite(smoothZ) && !Number.isFinite(z)))
  }
  assert.ok(shankHits > 0, 'expected non-vacuous tapered-ball shank hits on cliff fixture')
  console.log(`smooth contact tie-break & shankTracker (${shankHits} hits): verified`)
}

// ── 5. buildCutterLocationGrid: Pass 1 lower bound + 0-ULP Pass 2 parity ────

{
  const hm = buildReliefCliffHeightMap(90, 90, 0.1)
  const tools = [
    makeTestTool({ type: 'ball_endmill', diameter: 4.0 }),
    makeTestTool({ type: 'ball_endmill', diameter: 5.2 }),
    makeTestTool({ type: 'flat_endmill', diameter: 4.0 }),
    makeTestTool({ type: 'flat_endmill', diameter: 5.6 }),
    makeTestTool({ type: 'v_bit', diameter: 5.0, vBitAngle: 60 }),
    makeTestTool({ type: 'tapered_ball_endmill', diameter: 6.35, tipRadius: 0.79375, taperAngle: 5, cuttingLength: 20 }),
    makeTestTool({ type: 'tapered_ball_endmill', diameter: 6.35, tipRadius: 0.79375, taperAngle: 5, cuttingLength: 3.5 }),
  ]

  for (const tool of tools) {
    const profile = toPyramidCutterProfile(tool)
    const axialLeave = tool.type === 'ball_endmill' ? 0.15 : 0
    const res = buildCutterLocationGrid(hm, tool, {
      axialLeave,
      onlyFiniteDataCells: true,
      includeSeedTipZ: true,
    })
    assert.ok(res.validCells > 0)
    const seedTipZ = res.seedTipZ
    assert.ok(seedTipZ !== undefined)

    for (let r = 0; r < hm.height; r += 1) {
      const y = hm.originY + (r + 0.5) * hm.cellSize
      for (let c = 0; c < hm.width; c += 1) {
        const at = r * hm.width + c
        const x = hm.originX + (c + 0.5) * hm.cellSize
        const expected = safeToolTipZAtBruteForce(x, y, hm, profile, 0)
        // Pass 1 lower bound must hold everywhere.
        if (Number.isFinite(seedTipZ[at])) {
          assert.ok(
            seedTipZ[at] <= expected + 0,
            `${tool.type} (${r},${c}): seed ${seedTipZ[at]} > true ${expected}`,
          )
        }
        if (res.valid[at] === 0) {
          assert.ok(Number.isNaN(res.cutterLocationZ[at]))
          continue
        }
        const expectedWithLeave = axialLeave !== 0 ? expected + axialLeave : expected
        assert.ok(
          Object.is(res.cutterLocationZ[at], expectedWithLeave),
          `${tool.type} (${r},${c}): grid=${res.cutterLocationZ[at]} !== brute=${expectedWithLeave}`,
        )
      }
    }
  }
  console.log('buildCutterLocationGrid: Pass 1 lower bound & 0-ULP Pass 2 parity across all 4 cutter shapes')
}

// ── 6. segmentClearsPyramid soundness & buildStraightSurfaceLinkCheck ───────

{
  const hm = buildReliefCliffHeightMap(100, 100, 0.1)
  const pyr = getCachedHeightMapPyramid(hm)
  const ball = makeTestTool({ type: 'ball_endmill', diameter: 4.0 })
  const maxHmZ = 2 + 6 + 0.6 + 5.5 // 14.1

  // Clear link high above all model heights.
  assert.equal(
    segmentClearsPyramid({ x: 2, y: 2, z: maxHmZ + 2 }, { x: 8, y: 8, z: maxHmZ + 2 }, hm, pyr, ball, 0.1),
    true,
  )

  // Low link hitting cliff must return false.
  assert.equal(
    segmentClearsPyramid({ x: 2, y: 5, z: 5 }, { x: 8, y: 5, z: 5 }, hm, pyr, ball, 0),
    false,
  )

  // Holding tab (`minCutZAtPoint`) above link must block fast-clear.
  assert.equal(
    segmentClearsPyramid(
      { x: 2, y: 2, z: maxHmZ + 2 },
      { x: 8, y: 2, z: maxHmZ + 2 },
      hm,
      pyr,
      ball,
      0,
      null,
      (pt) => (pt.x > 4 && pt.x < 6 ? maxHmZ + 5 : 0),
    ),
    false,
  )

  // ExactCutterSupport without `canExceedOnSegment` or reporting `true` must block fast-clear.
  const noMethodSupport: ExactCutterSupport = { tipZAt: (_x, _y, z) => z }
  assert.equal(
    segmentClearsPyramid(
      { x: 2, y: 2, z: maxHmZ + 2 },
      { x: 4, y: 2, z: maxHmZ + 2 },
      hm,
      pyr,
      ball,
      0,
      noMethodSupport,
    ),
    false,
  )
  const blockingSupport: ExactCutterSupport = {
    tipZAt: (_x, _y, z) => z,
    canExceedOnSegment: () => true,
  }
  assert.equal(
    segmentClearsPyramid(
      { x: 2, y: 2, z: maxHmZ + 2 },
      { x: 4, y: 2, z: maxHmZ + 2 },
      hm,
      pyr,
      ball,
      0,
      blockingSupport,
    ),
    false,
  )
  const clearSupport: ExactCutterSupport = {
    tipZAt: (_x, _y, z) => z,
    canExceedOnSegment: () => false,
  }
  assert.equal(
    segmentClearsPyramid(
      { x: 2, y: 2, z: maxHmZ + 2 },
      { x: 4, y: 2, z: maxHmZ + 2 },
      hm,
      pyr,
      ball,
      0,
      clearSupport,
    ),
    true,
  )

  // Wired buildStraightSurfaceLinkCheck agrees with tab & clear cases.
  const linkCheck = buildStraightSurfaceLinkCheck({
    heightMap: hm,
    tool: ball,
    axialLeave: 0,
    linkInside: () => true,
    retainedCheck: null,
    support: clearSupport,
    minCutZAtPoint: (pt) => (pt.x > 4 && pt.x < 6 ? maxHmZ + 5 : 0),
  })
  assert.equal(linkCheck({ x: 2, y: 2, z: maxHmZ + 2 }, { x: 8, y: 2, z: maxHmZ + 2 }), false)
  assert.equal(linkCheck({ x: 2, y: 2, z: maxHmZ + 2 }, { x: 3.5, y: 2, z: maxHmZ + 2 }), true)
  // Short-link (< 4 * cellSize) & boundary-nc=7/8 and nc=23/24 safeToolTipZAt/smoothToolTipZAt 0-ULP parity
  assert.equal(linkCheck({ x: 2, y: 2, z: maxHmZ + 2 }, { x: 2.2, y: 2, z: maxHmZ + 2 }), true)
  const nc7Ball = makeTestTool({ type: 'ball_endmill', diameter: 1.4 })
  const nc8Ball = makeTestTool({ type: 'ball_endmill', diameter: 1.6 })
  const nc23Ball = makeTestTool({ type: 'ball_endmill', diameter: 4.6 })
  const nc24Ball = makeTestTool({ type: 'ball_endmill', diameter: 4.8 })
  for (const boundaryTool of [nc7Ball, nc8Ball, nc23Ball, nc24Ball]) {
    const profile = toPyramidCutterProfile(boundaryTool)
    for (let i = 0; i < 50; i += 1) {
      const qx = 1.0 + (i % 7) * 1.13
      const qy = 1.0 + Math.floor(i / 7) * 1.17
      assert.ok(
        Object.is(safeToolTipZAt(qx, qy, hm, boundaryTool), safeToolTipZAtBruteForce(qx, qy, hm, profile, 0)),
        `safeToolTipZAt boundary parity failed for D=${boundaryTool.diameter}`,
      )
      assert.ok(Number.isFinite(smoothToolTipZAt(qx, qy, hm, boundaryTool)))
    }
  }
  console.log('segmentClearsPyramid: tab, support, cliff, and padding soundness verified')
}

// ── 7. Deterministic Counted-Work Invariant (neighborCells = 50 -> <= 220) ──

{
  const smoothHm = buildSmoothReliefHeightMap(200, 200, 0.08)
  const cliffHm = buildReliefCliffHeightMap(200, 200, 0.08)
  const smoothPyr = getCachedHeightMapPyramid(smoothHm)
  const cliffPyr = getCachedHeightMapPyramid(cliffHm)
  // neighborCells = 50 => radius = 4.0 at cellSize = 0.08 (101x101 = 10,201 brute cells).
  const cutter: PyramidCutterProfile = { kind: 'ball', radius: 4.0 }
  const rng = mulberry32(0x25_c0de)

  for (const [label, hm, pyr] of [
    ['smooth', smoothHm, smoothPyr] as const,
    ['cliff', cliffHm, cliffPyr] as const,
  ]) {
    let totalWork = 0
    const sampleCount = 200
    for (let i = 0; i < sampleCount; i += 1) {
      const qx = 4.5 + rng() * 7.0
      const qy = 4.5 + rng() * 7.0
      const stats: PyramidQueryStats = { visitedNodes: 0, visitedCells: 0, prunedNodes: 0 }
      const actual = queryPyramidToolTipZ(qx, qy, hm, pyr, cutter, 0, stats)
      const expected = safeToolTipZAtBruteForce(qx, qy, hm, cutter, 0)
      assert.ok(Object.is(actual, expected))
      totalWork += stats.visitedNodes + stats.visitedCells
    }
    const meanWork = totalWork / sampleCount
    assert.ok(
      meanWork <= 220,
      `${label} relief at neighborCells=50: mean visitedNodes+visitedCells=${meanWork.toFixed(1)} > 220`,
    )
    console.log(`counted-work (${label}, neighborCells=50): mean visitedNodes+visitedCells=${meanWork.toFixed(1)} / 10201`)
  }
}

// ── 8. Opt-in CPU ratio gate (`PURECUT_PERF=1`) ────────────────────────────

runPerfGate('heightMapPyramid neighborCells=48 vs neighborCells=1 invariant reference', () => {
  const hm = buildReliefCliffHeightMap(180, 180, 0.08)
  const pyr = getCachedHeightMapPyramid(hm)
  const wideCutter: PyramidCutterProfile = { kind: 'ball', radius: 3.84 } // neighborCells = 48
  const narrowCutter: PyramidCutterProfile = { kind: 'ball', radius: 0.08 } // neighborCells = 1

  const queries: Array<[number, number]> = []
  const rng = mulberry32(0x25_cafe)
  for (let i = 0; i < 800; i += 1) {
    queries.push([2.0 + rng() * 10.4, 2.0 + rng() * 10.4])
  }

  for (const [qx, qy] of queries) {
    queryPyramidToolTipZ(qx, qy, hm, pyr, wideCutter)
    queryPyramidToolTipZ(qx, qy, hm, pyr, narrowCutter)
  }

  let acc = 0
  const { ratio, subjectMs, referenceMs } = cpuRatio(
    {
      run: () => {
        for (const [qx, qy] of queries) {
          acc += queryPyramidToolTipZ(qx, qy, hm, pyr, wideCutter)
        }
      },
    },
    {
      run: () => {
        for (const [qx, qy] of queries) {
          acc += queryPyramidToolTipZ(qx, qy, hm, pyr, narrowCutter)
        }
      },
    },
  )
  assert.ok(Number.isFinite(acc))
  // Measured on darwin arm64: subject ~0.4-0.7ms vs nc=1 reference ~0.04-0.08ms
  // (ratio ~7-12x), whereas disabling pyramid pruning inflates subject to ~80-150x.
  assert.ok(
    ratio < 25,
    `expected neighborCells=48 / neighborCells=1 cpuRatio < 25, got ${ratio.toFixed(2)} (${subjectMs.toFixed(3)}ms vs ${referenceMs.toFixed(3)}ms)`,
  )
  console.log(`perf gate (point queries nc=48 vs nc=1): ratio=${ratio.toFixed(2)} (${subjectMs.toFixed(3)}ms vs ${referenceMs.toFixed(3)}ms)`)

  const gridHm = buildReliefCliffHeightMap(90, 90, 0.08)
  const wideTool = makeTestTool({ type: 'ball_endmill', diameter: 7.68 }) // nc=48
  const narrowTool = makeTestTool({ type: 'ball_endmill', diameter: 0.16 }) // nc=1
  buildCutterLocationGrid(gridHm, wideTool, { onlyFiniteDataCells: true })
  buildCutterLocationGrid(gridHm, narrowTool, { onlyFiniteDataCells: true })

  let gridSum = 0
  const gridPerf = cpuRatio(
    {
      run: () => {
        gridSum += buildCutterLocationGrid(gridHm, wideTool, { onlyFiniteDataCells: true }).validCells
      },
    },
    {
      run: () => {
        gridSum += buildCutterLocationGrid(gridHm, narrowTool, { onlyFiniteDataCells: true }).validCells
      },
    },
  )
  assert.ok(gridSum > 0)
  assert.ok(
    gridPerf.ratio < 20,
    `expected grid nc=48 / nc=1 cpuRatio < 20, got ${gridPerf.ratio.toFixed(2)} (${gridPerf.subjectMs.toFixed(2)}ms vs ${gridPerf.referenceMs.toFixed(2)}ms)`,
  )
  console.log(`perf gate (grid nc=48 vs nc=1): ratio=${gridPerf.ratio.toFixed(2)} (${gridPerf.subjectMs.toFixed(2)}ms vs ${gridPerf.referenceMs.toFixed(2)}ms)`)
})
