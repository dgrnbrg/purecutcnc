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
import { cpuRatio, runPerfGate } from '../../test/cpuRatio'
import { buildLiftedLink, LIFTED_LINK_SOURCE } from './liftedLink'
import { buildStraightSurfaceLinkCheck, type HeightMap } from './finishSurfaceParallel'
import type { RetainedMaterialCheck } from './retainedMaterial'
import { optimizeSurfaceLinks } from './surfaceLinkOptimizer'
import type { NormalizedTool, ToolpathMove, ToolpathPoint } from './types'

function assertMoveChainContinuous(moves: ReadonlyArray<ToolpathMove>): void {
  for (let i = 1; i < moves.length; i += 1) {
    const prev = moves[i - 1].to
    const curr = moves[i].from
    assert.ok(
      Math.abs(prev.x - curr.x) < 1e-9
      && Math.abs(prev.y - curr.y) < 1e-9
      && Math.abs(prev.z - curr.z) < 1e-9,
      `Discontinuity at move ${i}: (${prev.x},${prev.y},${prev.z}) -> (${curr.x},${curr.y},${curr.z})`,
    )
  }
}

function transitionXYDistance(segments: ReadonlyArray<ReadonlyArray<ToolpathPoint>>): number {
  let total = 0
  for (let i = 1; i < segments.length; i += 1) {
    const prev = segments[i - 1][segments[i - 1].length - 1]
    const next = segments[i][0]
    total += Math.hypot(next.x - prev.x, next.y - prev.y)
  }
  return total
}

function makeTestTool(radius = 1.5): NormalizedTool {
  return {
    id: 'test-ball',
    name: 'Test Ball',
    sourceUnits: 'mm',
    units: 'mm',
    type: 'ball_endmill',
    diameter: radius * 2,
    radius,
    vBitAngle: null,
    flutes: 2,
    material: 'carbide',
    defaultRpm: 18000,
    defaultFeed: 1500,
    defaultPlungeFeed: 500,
    defaultStepdown: 1,
    defaultStepover: 0.2,
    maxCutDepth: 10,
  }
}

function makeFlatHeightMap(minX: number, minY: number, width: number, height: number, cellSize: number, z: number): HeightMap {
  const data = new Float32Array(width * height).fill(z)
  return {
    originX: minX,
    originY: minY,
    cellSize,
    width,
    height,
    data,
  }
}

// 1. Empty / degenerate inputs
{
  const empty = optimizeSurfaceLinks({
    segments: [],
    maxStepover: 1,
    maxLinkDistance: 2,
    safeZ: 10,
  })
  assert.equal(empty.orderedSegments.length, 0)
  assert.equal(empty.moves.length, 0)
  assert.equal(empty.endPoint, null)
  assert.equal(empty.stats.twoOptSwapLimit, 0)

  const degen = optimizeSurfaceLinks({
    segments: [[{ x: 0, y: 0, z: 0 }]],
    maxStepover: 1,
    maxLinkDistance: 2,
    safeZ: 10,
  })
  assert.equal(degen.orderedSegments.length, 0)
  assert.equal(degen.moves.length, 0)
}

// 2. 4*s_max spatial hash grid + island clustering + nearest-neighbor ordering
{
  const sMax = 1.0
  // Three islands separated by 50 mm (> 4*sMax = 4 mm), interleaved in input order.
  const islandA: ToolpathPoint[][] = [0, 1, 2, 3].map((row) => [
    { x: 0, y: row * 1.0, z: 0 },
    { x: 3, y: row * 1.0, z: 0 },
  ])
  const islandB: ToolpathPoint[][] = [0, 1, 2, 3].map((row) => [
    { x: 50, y: row * 1.0, z: 0 },
    { x: 53, y: row * 1.0, z: 0 },
  ])
  const islandC: ToolpathPoint[][] = [0, 1, 2, 3].map((row) => [
    { x: 0, y: 50 + row * 1.0, z: 0 },
    { x: 3, y: 50 + row * 1.0, z: 0 },
  ])

  const interleaved: ToolpathPoint[][] = []
  for (let i = 0; i < 4; i += 1) {
    interleaved.push(islandA[i], islandB[i], islandC[i])
  }

  const res = optimizeSurfaceLinks({
    segments: interleaved,
    maxStepover: sMax,
    maxLinkDistance: 2.0,
    safeZ: 10,
    straightLinkCheck: () => true,
  })

  assert.equal(res.stats.gridCellSize, 4 * sMax)
  assert.equal(res.stats.segmentCount, 12)
  assert.equal(res.stats.islandCount, 3)
  // Only 2 Safe-Z retracts (between the 3 islands); inside every island, strips zigzag with keep-down cuts!
  assert.equal(res.stats.retractCount, 2)
  assert.equal(res.stats.straightLinkCount, 9)
  assertMoveChainContinuous(res.moves)

  // Verify each island is visited contiguously (no island interleaving).
  const seenIslands: number[] = []
  for (const seg of res.orderedSegments) {
    if (seenIslands.length === 0 || seenIslands[seenIslands.length - 1] !== seg.islandId) {
      assert.ok(!seenIslands.includes(seg.islandId), 'Island was revisited after leaving it')
      seenIslands.push(seg.islandId)
    }
  }
  assert.equal(seenIslands.length, 3)
}

// 3. Bounded 2-Opt rapid-distance reduction + <= min(2N, 400) swap cap
{
  // Bow-tie / misaligned segments where greedy nearest-neighbor picks a crossing or suboptimal orientation
  // and 2-Opt strictly reduces transition distance.
  // Construct 20 clusters arranged in a figure-8 / crossed order starting from a fixed startPoint.
  const crossedSegments: ToolpathPoint[][] = [
    [{ x: 0, y: 0, z: 0 }, { x: 0, y: 1, z: 0 }],
    [{ x: 10, y: 10, z: 0 }, { x: 11, y: 10, z: 0 }],
    [{ x: 10, y: 0, z: 0 }, { x: 11, y: 0, z: 0 }],
    [{ x: 0, y: 10, z: 0 }, { x: 0, y: 11, z: 0 }],
  ]
  const rawDistance = transitionXYDistance(crossedSegments)
  const resSmall = optimizeSurfaceLinks({
    segments: crossedSegments,
    maxStepover: 1,
    maxLinkDistance: 2,
    safeZ: 10,
    startPoint: { x: 0, y: -1, z: 0 },
  })
  const optDistance = transitionXYDistance(resSmall.orderedSegments.map((s) => s.points))
  assert.ok(optDistance < rawDistance, `Expected optimized distance ${optDistance} < raw ${rawDistance}`)
  assert.ok(resSmall.stats.twoOptSwaps <= Math.min(2 * crossedSegments.length, 400))
  assert.equal(resSmall.stats.twoOptSwapLimit, 8)
  assertMoveChainContinuous(resSmall.moves)

  // Test hard swap cap `<= Math.min(2 * N, 400)` on a large scrambled N = 500 input.
  const largeN = 500
  const largeSegs: ToolpathPoint[][] = []
  for (let i = 0; i < largeN; i += 1) {
    // Deterministic pseudo-random scatter across a 200x200 mm area
    const angle = (i * 2.399963229728653) % (Math.PI * 2)
    const r = 10 + ((i * 73) % 190)
    const cx = Math.cos(angle) * r
    const cy = Math.sin(angle) * r
    largeSegs.push([
      { x: cx, y: cy, z: 0 },
      { x: cx + 1.5, y: cy + 0.5, z: 0 },
    ])
  }
  const resLarge = optimizeSurfaceLinks({
    segments: largeSegs,
    maxStepover: 1.0,
    maxLinkDistance: 2.0,
    safeZ: 10,
    straightLinkCheck: () => true,
  })
  assert.equal(resLarge.stats.twoOptSwapLimit, 400)
  assert.ok(
    resLarge.stats.twoOptSwaps <= Math.min(2 * largeN, 400),
    `2-Opt swaps ${resLarge.stats.twoOptSwaps} exceeded cap 400`,
  )
  assert.equal(resLarge.orderedSegments.length, largeN)
  assertMoveChainContinuous(resLarge.moves)
}

// 4. Deterministic ordering & tie-breaking on equidistant symmetric grid
{
  const symmetricSegs: ToolpathPoint[][] = []
  for (let gy = 0; gy < 4; gy += 1) {
    for (let gx = 0; gx < 4; gx += 1) {
      symmetricSegs.push([
        { x: gx * 2, y: gy * 2, z: 0 },
        { x: gx * 2 + 1, y: gy * 2, z: 0 },
      ])
    }
  }
  const runA = optimizeSurfaceLinks({
    segments: symmetricSegs,
    maxStepover: 0.5,
    maxLinkDistance: 2.5,
    safeZ: 10,
    straightLinkCheck: () => true,
  })
  const runB = optimizeSurfaceLinks({
    segments: symmetricSegs,
    maxStepover: 0.5,
    maxLinkDistance: 2.5,
    safeZ: 10,
    straightLinkCheck: () => true,
  })
  assert.deepEqual(
    runA.orderedSegments.map((s) => ({ sourceIndex: s.sourceIndex, reversed: s.reversed })),
    runB.orderedSegments.map((s) => ({ sourceIndex: s.sourceIndex, reversed: s.reversed })),
  )
  assert.deepEqual(runA.moves, runB.moves)
  assert.deepEqual(runA.stats, runB.stats)
}

// 5. #1377 liftedLink & buildStraightSurfaceLinkCheck obstacle fallback to Safe-Z retract
{
  const seg0: ToolpathPoint[] = [{ x: 0, y: 0, z: 0 }, { x: 4, y: 0, z: 0 }]
  const seg1: ToolpathPoint[] = [{ x: 0, y: 2, z: 0 }, { x: 4, y: 2, z: 0 }]

  // 5a: Surface crest at z = 3 (< safeZ = 10) between seg0 and seg1 -> liftedLink routes over crest without retract
  const crestLifted = buildLiftedLink({
    surfaceTipZ: (_x, y) => (y > 0.2 && y < 1.8 ? 3.0 : 0.0),
    spacing: 0.25,
    linkInside: () => true,
    retainedCheck: null,
    safeZ: 10,
    maxDistance: 5,
  })
  const crestRes = optimizeSurfaceLinks({
    segments: [seg0, seg1],
    maxStepover: 1,
    maxLinkDistance: 5,
    safeZ: 10,
    liftedLink: crestLifted,
    straightLinkCheck: () => false,
  })
  assert.equal(crestRes.stats.liftedLinkCount, 1)
  assert.equal(crestRes.stats.retractCount, 0)
  const liftedMoves = crestRes.moves.filter((m) => m.source === LIFTED_LINK_SOURCE)
  assert.ok(liftedMoves.length > 0, 'Expected lifted-link moves over surface crest')
  assert.ok(liftedMoves.some((m) => m.to.z >= 3.0 && m.to.z < 10), 'Expected lifted-link to climb crest below safeZ')
  assertMoveChainContinuous(crestRes.moves)

  // 5b: Wall obstacle exceeding safeZ (z = 12 >= safeZ = 10) -> liftedLink returns null, falls back to Safe-Z retract
  const wallLifted = buildLiftedLink({
    surfaceTipZ: (_x, y) => (y > 0.5 && y < 1.5 ? 12.0 : 0.0),
    spacing: 0.25,
    linkInside: () => true,
    retainedCheck: null,
    safeZ: 10,
    maxDistance: 5,
  })
  const wallRes = optimizeSurfaceLinks({
    segments: [seg0, seg1],
    maxStepover: 1,
    maxLinkDistance: 5,
    safeZ: 10,
    liftedLink: wallLifted,
    straightLinkCheck: () => false,
  })
  assert.equal(wallRes.stats.liftedLinkCount, 0)
  assert.equal(wallRes.stats.straightLinkCount, 0)
  assert.equal(wallRes.stats.retractCount, 1)
  assertMoveChainContinuous(wallRes.moves)
  // Verify the inter-segment transition went through safeZ via rapid + plunge (no cut move across y in (0,2))
  const obstacleCrossingCuts = wallRes.moves.filter(
    (m) => m.kind === 'cut' && Math.abs(m.to.y - m.from.y) > 0.1,
  )
  assert.equal(obstacleCrossingCuts.length, 0, 'Tool cut across obstacle instead of retracting to safeZ')

  // 5c: Real buildStraightSurfaceLinkCheck + holding tab (`minCutZAtPoint`) + retainedCheck rejection
  const tool = makeTestTool(1.5)
  const heightMap = makeFlatHeightMap(-2, -2, 32, 32, 0.25, 0)
  const tabStraightCheck = buildStraightSurfaceLinkCheck({
    heightMap,
    tool,
    axialLeave: 0,
    linkInside: () => true,
    retainedCheck: null,
    support: null,
    minCutZAtPoint: (p) => (p.y > 0.5 && p.y < 1.5 ? 2.5 : -Infinity),
  })
  const tabRes = optimizeSurfaceLinks({
    segments: [seg0, seg1],
    maxStepover: 1,
    maxLinkDistance: 5,
    safeZ: 10,
    straightLinkCheck: tabStraightCheck,
  })
  assert.equal(tabRes.stats.straightLinkCount, 0)
  assert.equal(tabRes.stats.retractCount, 1)
  assertMoveChainContinuous(tabRes.moves)

  // 5d: RetainedMaterialCheck blocking keep-down even if straightCheck would otherwise approve
  const blockingRetained: RetainedMaterialCheck = {
    requiredTipZ: () => 0,
    segmentIsClear: (from, to) => Math.abs(to.y - from.y) < 0.5,
    splitPolyline: (pts) => [{ points: pts, closed: false }],
  }
  const retainedRes = optimizeSurfaceLinks({
    segments: [seg0, seg1],
    maxStepover: 1,
    maxLinkDistance: 5,
    safeZ: 10,
    straightLinkCheck: () => true,
    retainedCheck: blockingRetained,
  })
  assert.equal(retainedRes.stats.straightLinkCount, 0)
  assert.equal(retainedRes.stats.retractCount, 1)
  assertMoveChainContinuous(retainedRes.moves)
}

// 6. Unconditional counted-work + opt-in cpuRatio() perf gate
{
  const sMax = 1.0
  // Subject: 1,200 segments organized into 120 spatial islands (10 strips each, 1.0 mm apart
  // inside each island, 20 mm between islands) across a 12x10 macro-grid.
  const subjectSegs: ToolpathPoint[][] = []
  for (let ir = 0; ir < 10; ir += 1) {
    for (let ic = 0; ic < 12; ic += 1) {
      for (let s = 0; s < 10; s += 1) {
        const x0 = ic * 20.0
        const y0 = ir * 20.0 + s * 1.0
        subjectSegs.push([
          { x: x0, y: y0, z: 0 },
          { x: x0 + 2.0, y: y0, z: 0 },
        ])
      }
    }
  }

  // Deterministic counted-work check (runs on every `npm test`):
  // Brute-force NN + 2-Opt on 1,200 segments would inspect ~720,000+ candidate pairs;
  // with the 4*sMax spatial hash grid, candidate checks stay linear in N.
  const counted = optimizeSurfaceLinks({
    segments: subjectSegs,
    maxStepover: sMax,
    maxLinkDistance: 3.0,
    safeZ: 10,
    straightLinkCheck: () => true,
  })
  assert.equal(counted.orderedSegments.length, 1200)
  assert.equal(counted.stats.islandCount, 120)
  assert.ok(
    counted.stats.candidateChecks < 1200 * 65,
    `Expected linear candidateChecks (< 78000), got ${counted.stats.candidateChecks}`,
  )

  runPerfGate('surfaceLinkOptimizer 4*s_max spatial hash vs single-bucket reference', () => {
    // Reference: 180 segments packed inside a single 4*sMax cell (cannot benefit from spatial hash pruning).
    const refSegs: ToolpathPoint[][] = []
    for (let i = 0; i < 180; i += 1) {
      const x = (i % 15) * 0.2
      const y = Math.floor(i / 15) * 0.2
      refSegs.push([
        { x, y, z: 0 },
        { x: x + 0.1, y, z: 0 },
      ])
    }

    const runSubject = (): void => {
      optimizeSurfaceLinks({
        segments: subjectSegs,
        maxStepover: sMax,
        maxLinkDistance: 3.0,
        safeZ: 10,
        straightLinkCheck: () => true,
      })
    }
    const runRef = (): void => {
      optimizeSurfaceLinks({
        segments: refSegs,
        maxStepover: sMax,
        maxLinkDistance: 3.0,
        safeZ: 10,
        straightLinkCheck: () => true,
      })
    }

    // Warm JIT before timing.
    runSubject()
    runRef()

    const { ratio, subjectMs, referenceMs } = cpuRatio(
      { run: runSubject },
      { run: runRef },
    )
    console.log(
      `  surfaceLinkOptimizer perf: subject(1200)=${subjectMs.toFixed(3)}ms, ref(180)=${referenceMs.toFixed(3)}ms, ratio=${ratio.toFixed(2)}x`,
    )
    // Baseline measured: subject(1200)=3.90ms, ref(180)=8.37ms, ratio=0.47x.
    // Without spatial-hash pruning, N=1200 quadratic scan scales ~44x ref (~10x+ ratio);
    // geometric midpoint ~2.2x -> threshold 2.5x leaves >5x baseline headroom.
    assert.ok(ratio < 2.5, `Expected spatial-hash ratio < 2.5x, got ${ratio.toFixed(2)}x`)
  })
}

console.log('surfaceLinkOptimizer.test.ts: all checks passed')
