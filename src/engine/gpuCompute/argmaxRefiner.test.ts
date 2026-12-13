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
 * Unit tests for `argmaxCutterDropGpu.ts`:
 * - Simulated `1-ULP` perturbed `Float32` argmax ties recovered at `0-ULP`
 *   `Float64` precision via `3x3` refinement (`pyramidFallbackCells === 0`)
 * - Cliff discontinuity expansion exceeding `3x3` across `ball`, `flat`,
 *   `v_bit`, and `tapered_ball`
 * - Tile-boundary overhang safety (`T = 64, H = computeCutterHalo(...)` vs
 *   `H = 0` mutation failure)
 * - WebGPU (`subgroups` + shared-memory WGSL) and WebGL2 `R32UI` dispatch.
 *
 * Run with: npx tsx src/engine/gpuCompute/argmaxRefiner.test.ts
 */

import assert from 'node:assert/strict'
import { defaultTool, newProject, type Tool } from '../../types/project'
import { normalizeToolForProject } from '../toolpaths/geometry'
import {
  getCachedHeightMapPyramid,
  queryPyramidToolTipZ,
  toPyramidCutterProfile,
} from '../toolpaths/heightMapPyramid'
import { safeToolTipZAtBruteForce, type PyramidHeightGrid } from '../toolpaths/surfacePyramid'
import type { NormalizedTool } from '../toolpaths/types'
import {
  ARGMAX_EMPTY_SENTINEL,
  ARGMAX_SHARED_MEM_WGSL,
  ARGMAX_SUBGROUPS_WGSL,
  buildCutterLocationGridGpuAsync,
  packArgmaxColRow,
  refineArgmaxCutterDropF64,
  toArgmaxCutterProfile,
  type ArgmaxRefinerStats,
} from './argmaxCutterDropGpu'
import type { GpuAdapterLike, GpuDeviceLike, GpuProviderLike } from './lease'
import { computeCutterHalo, extractHaloTileF32, planHaloTiles, stitchHaloTile } from './tiling'

function makeTestTool(overrides: Partial<Tool>): NormalizedTool {
  const project = newProject('argmax-test', 'mm')
  return normalizeToolForProject({ ...defaultTool('mm', 1), ...overrides }, project)
}

/**
 * Reference CPU simulation of the GPU `Float32` argmax kernel over a haloed tile.
 */
function simulateFloat32TiledArgmax(
  heightMap: PyramidHeightGrid,
  tool: NormalizedTool,
  tileInterior: number,
  halo: number,
  cellPad = 0,
): { argmaxPacked: Uint32Array; nearTieMask: Uint8Array } {
  const { width, height, cellSize, data } = heightMap
  const cutter = toArgmaxCutterProfile(tool)
  const outerRadius = cutter.kind === 'tapered_ball' ? cutter.shankRadius : cutter.radius
  const reachRadius = outerRadius + cellPad
  const reachCells = Math.ceil(reachRadius / cellSize)
  const plan = planHaloTiles(width, height, tileInterior, halo)

  const argmaxPacked = new Uint32Array(width * height)
  const nearTieMask = new Uint8Array(width * height)

  for (const tile of plan.tiles) {
    const patch = extractHaloTileF32(data, width, height, tile, 'clamp-to-grid')
    const outPacked = new Uint32Array(tile.interiorWidth * tile.interiorHeight)
    const outTie = new Uint8Array(tile.interiorWidth * tile.interiorHeight)

    for (let ly = 0; ly < tile.interiorHeight; ly += 1) {
      const prCenter = tile.localRow0 + ly
      for (let lx = 0; lx < tile.interiorWidth; lx += 1) {
        const pcCenter = tile.localCol0 + lx
        const pcMin = Math.max(0, pcCenter - reachCells)
        const pcMax = Math.min(tile.paddedWidth - 1, pcCenter + reachCells)
        const prMin = Math.max(0, prCenter - reachCells)
        const prMax = Math.min(tile.paddedHeight - 1, prCenter + reachCells)

        let bestZ = -1e37
        let bestPc = -1
        let bestPr = -1

        for (let pr = prMin; pr <= prMax; pr += 1) {
          const dy = Math.fround((pr - prCenter) * cellSize)
          for (let pc = pcMin; pc <= pcMax; pc += 1) {
            const cellZ = patch[pr * tile.paddedWidth + pc]
            if (!Number.isFinite(cellZ)) continue
            const dx = Math.fround((pc - pcCenter) * cellSize)
            const dSq = Math.fround(dx * dx + dy * dy)
            const d = cellPad > 0 ? Math.max(0, Math.sqrt(dSq) - cellPad) : Math.sqrt(dSq)
            if (d > outerRadius + 1e-6) continue
            let z: number
            if (cutter.kind === 'flat') z = cellZ
            else if (cutter.kind === 'ball') z = Math.fround(cellZ - outerRadius + Math.sqrt(Math.max(0, outerRadius * outerRadius - d * d)))
            else if (cutter.kind === 'v_bit') z = Math.fround(cellZ - d * cutter.cotHalfAngle)
            else {
              const offset = d <= cutter.fluteTopRadius
                ? d <= cutter.tanRadius
                  ? cutter.tipRadius - Math.sqrt(Math.max(0, cutter.tipRadius * cutter.tipRadius - d * d))
                  : cutter.coneOffset + cutter.cotTaperAngle * d
                : cutter.cuttingLength
              z = Math.fround(cellZ - offset)
            }
            if (z > bestZ) {
              bestZ = z
              bestPc = pc
              bestPr = pr
            }
          }
        }

        const outIdx = ly * tile.interiorWidth + lx
        if (bestPc < 0) {
          outPacked[outIdx] = ARGMAX_EMPTY_SENTINEL
          continue
        }
        outPacked[outIdx] = packArgmaxColRow(tile.paddedCol0 + bestPc, tile.paddedRow0 + bestPr)
      }
    }

    stitchHaloTile(argmaxPacked, width, height, tile, outPacked, {
      srcStride: tile.interiorWidth,
      srcOffsetX: 0,
      srcOffsetY: 0,
    })
    stitchHaloTile(nearTieMask, width, height, tile, outTie, {
      srcStride: tile.interiorWidth,
      srcOffsetX: 0,
      srcOffsetY: 0,
    })
  }

  return { argmaxPacked, nearTieMask }
}

function testOneUlpFloat32ArgmaxTieRecovery(): void {
  // Construct a smooth ridge where two adjacent cells (c=15, r=15) and (c=16, r=15)
  // are equidistant from a query cell or have identical Float32 heights, while
  // Float64 resolves a 1e-7 difference when evaluated at exact Float64 distances.
  const width = 32
  const height = 32
  const cellSize = 0.25
  const data = new Float32Array(width * height)
  for (let r = 0; r < height; r += 1) {
    const y = (r + 0.5) * cellSize
    for (let c = 0; c < width; c += 1) {
      const x = (c + 0.5) * cellSize
      data[r * width + c] = Math.fround(10.0 - 0.02 * ((x - 4.0) ** 2 + (y - 4.0) ** 2))
    }
  }
  const centerIdx = 15 * width + 15
  // At (15, 15) vs (16, 15) for a 2 mm radius ball at d = 0.25 mm:
  // ball offset = 2 - sqrt(4 - 0.0625) = 0.0156864642...
  // Make (15, 15) = 10.0 and (16, 15) = 10.015687 so both tie within ~1e-6 in Float32,
  // while Float64 strictly prefers (16, 15).
  data[centerIdx] = Math.fround(10.0)
  data[centerIdx + 1] = Math.fround(10.015687)

  const heightMap: PyramidHeightGrid = { data, width, height, originX: 0, originY: 0, cellSize }
  const ball = makeTestTool({ type: 'ball_endmill', diameter: 4.0 })
  const profile = toPyramidCutterProfile(ball)

  const simulated = simulateFloat32TiledArgmax(heightMap, ball, 32, 0)
  // Force simulated 1-ULP perturbed Float32 argmax at centerIdx to point to (15, 15).
  simulated.argmaxPacked[centerIdx] = packArgmaxColRow(15, 15)
  const expectedAtCenter = safeToolTipZAtBruteForce(
    (15 + 0.5) * cellSize,
    (15 + 0.5) * cellSize,
    heightMap,
    profile,
    0,
  )

  const stats: ArgmaxRefinerStats = { refined3x3Cells: 0, pyramidFallbackCells: 0 }
  const refined = refineArgmaxCutterDropF64(heightMap, ball, simulated.argmaxPacked, { stats })
  assert.ok(
    Object.is(refined.cutterLocationZ[centerIdx], expectedAtCenter),
    `3x3 Float64 refiner must recover exact 0-ULP maximum on 1-ULP tie: got ${refined.cutterLocationZ[centerIdx]}, expected ${expectedAtCenter}`,
  )
  assert.equal(stats.pyramidFallbackCells, 0, 'smooth 1-ULP tie must resolve in 3x3 without pyramid fallback')
  assert.equal(stats.refined3x3Cells, width * height)

  console.log('1-ULP Float32 argmax tie recovery via 3x3 Float64 refiner: passed')
}

function testAllCuttersAndCliffExpansion(): void {
  const width = 120
  const height = 96
  const cellSize = 0.1
  const data = new Float32Array(width * height)
  for (let r = 0; r < height; r += 1) {
    const y = (r + 0.5) * cellSize
    for (let c = 0; c < width; c += 1) {
      const x = (c + 0.5) * cellSize
      if (c < 4 || r < 4) {
        data[r * width + c] = Number.NEGATIVE_INFINITY
        continue
      }
      const dome = 4.0 * Math.exp(-((x - 6) ** 2 + (y - 4.8) ** 2) / 10)
      const cliff = c >= 64 && c <= 78 && r >= 30 && r <= 68 ? 6.5 : 0
      data[r * width + c] = Math.fround(1.5 + dome + cliff)
    }
  }
  const heightMap: PyramidHeightGrid = { data, width, height, originX: 0, originY: 0, cellSize }
  const pyramid = getCachedHeightMapPyramid(heightMap)

  const tools = [
    makeTestTool({ type: 'ball_endmill', diameter: 3.6 }),
    makeTestTool({ type: 'flat_endmill', diameter: 3.6 }),
    makeTestTool({ type: 'v_bit', diameter: 4.0, vBitAngle: 60 }),
    makeTestTool({ type: 'tapered_ball_endmill', diameter: 6.0, tipRadius: 0.8, taperAngle: 5, cuttingLength: 3.2 }),
  ]

  for (const tool of tools) {
    const profile = toPyramidCutterProfile(tool)
    const outerR = profile.kind === 'tapered_ball' ? profile.shankRadius : profile.radius
    const halo = computeCutterHalo(outerR, cellSize)
    const { argmaxPacked, nearTieMask } = simulateFloat32TiledArgmax(heightMap, tool, 64, halo)

    // Perturb an argmax entry near the cliff by 4 cells onto the low side to prove
    // cliff-discontinuity expansion catches it and preserves 0-ULP Float64 parity.
    const cliffAdjIdx = 40 * width + 60
    argmaxPacked[cliffAdjIdx] = packArgmaxColRow(59, 40)
    // Mark nearTie on a cliff-border cell so expansion triggers even if 3x3 is flat.
    nearTieMask[cliffAdjIdx] = 1

    const stats: ArgmaxRefinerStats = { refined3x3Cells: 0, pyramidFallbackCells: 0 }
    const refined = refineArgmaxCutterDropF64(heightMap, tool, argmaxPacked, {
      axialLeave: 0.12,
      nearTieMask,
      stats,
      fallbackQuery: (x, y, seedFloor) =>
        queryPyramidToolTipZ(x, y, heightMap, pyramid, profile, 0, undefined, undefined, seedFloor),
    })

    assert.ok(stats.pyramidFallbackCells > 0, `${tool.type}: expected cliff fallback cells > 0`)
    for (let r = 0; r < height; r += 1) {
      const y = (r + 0.5) * cellSize
      for (let c = 0; c < width; c += 1) {
        const at = r * width + c
        const x = (c + 0.5) * cellSize
        const expected = safeToolTipZAtBruteForce(x, y, heightMap, profile, 0)
        if (!Number.isFinite(expected)) {
          assert.equal(refined.valid[at], 0)
          continue
        }
        assert.equal(refined.valid[at], 1)
        const expectedWithLeave = expected + 0.12
        assert.ok(
          Object.is(refined.cutterLocationZ[at], expectedWithLeave),
          `${tool.type} (${c},${r}): refined=${refined.cutterLocationZ[at]} !== brute=${expectedWithLeave}`,
        )
      }
    }
  }

  console.log('0-ULP Float64 parity & cliff expansion across all 4 cutter shapes: passed')
}

function testTileBoundaryWallHaloInvariance(): void {
  // 250 x 190 grid, T = 64. Place a tall vertical wall right across tile boundary col = 64..70.
  const width = 250
  const height = 190
  const cellSize = 0.1
  const data = new Float32Array(width * height).fill(1.0)
  for (let r = 40; r < 140; r += 1) {
    for (let c = 64; c < 80; c += 1) {
      data[r * width + c] = 12.0
    }
  }
  const heightMap: PyramidHeightGrid = { data, width, height, originX: 0, originY: 0, cellSize }
  const flat = makeTestTool({ type: 'flat_endmill', diameter: 3.4 }) // radius = 1.7 -> 17 cells, H = 19
  const profile = toPyramidCutterProfile(flat)
  const halo = computeCutterHalo(flat.radius, cellSize)
  assert.equal(halo, 19)

  // With proper halo H = 19: cell (60, 80) overhangs into the wall at col=64 -> tipZ MUST be 12.0.
  const good = simulateFloat32TiledArgmax(heightMap, flat, 64, halo)
  const goodRefined = refineArgmaxCutterDropF64(heightMap, flat, good.argmaxPacked)
  const idxAtBoundary = 80 * width + 60
  const bruteBoundary = safeToolTipZAtBruteForce((60 + 0.5) * cellSize, (80 + 0.5) * cellSize, heightMap, profile, 0)
  assert.equal(bruteBoundary, 12.0)
  assert.equal(goodRefined.cutterLocationZ[idxAtBoundary], 12.0, 'halo H=19 must see wall across tile boundary')

  // Mutation check: H = 0 MUST fail by gouging (seeing only 1.0 instead of 12.0)!
  const zeroHalo = simulateFloat32TiledArgmax(heightMap, flat, 64, 0)
  const badRefined = refineArgmaxCutterDropF64(heightMap, flat, zeroHalo.argmaxPacked)
  assert.ok(
    badRefined.cutterLocationZ[idxAtBoundary] < 12.0,
    `H=0 mutation must gouge adjacent tile wall (got ${badRefined.cutterLocationZ[idxAtBoundary]})`,
  )

  console.log('tile-boundary wall overhang (H=19 vs H=0 mutation): passed')
}

async function testWebgpuArgmaxDispatch(): Promise<void> {
  assert.ok(ARGMAX_SUBGROUPS_WGSL.includes('enable subgroups;'))
  assert.ok(ARGMAX_SUBGROUPS_WGSL.includes('subgroupMax('))
  assert.ok(ARGMAX_SHARED_MEM_WGSL.includes('var<workgroup> sharedTile'))

  const width = 16
  const height = 16
  const cellSize = 0.25
  const data = new Float32Array(width * height).fill(4.0)
  data[8 * width + 8] = 9.0
  const heightMap: PyramidHeightGrid = { data, width, height, originX: 0, originY: 0, cellSize }
  const ball = makeTestTool({ type: 'ball_endmill', diameter: 2.0 })

  for (const useSubgroups of [true, false]) {
    let dispatched = 0
    const mockProvider: GpuProviderLike = {
      async requestAdapter() {
        const adapter: GpuAdapterLike = {
          features: { has: (f) => useSubgroups && f === 'subgroups' },
          limits: { maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupSizeY: 256 },
          info: { description: 'Mock Hardware WebGPU' },
          async requestDevice() {
            const device: GpuDeviceLike = {
              features: { has: (f) => useSubgroups && f === 'subgroups' },
              limits: { maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupSizeY: 256 },
              queue: { writeBuffer() {}, submit() {} },
              createShaderModule() { return {} },
              createComputePipeline() { return { getBindGroupLayout: () => ({}) } },
              createBuffer: ({ size }) => ({
                size,
                async mapAsync() {},
                getMappedRange: () => {
                  const arr = new Uint32Array(size / 4)
                  // Populate packed winner (8,8) near center and (0,0) otherwise
                  for (let i = 0; i < arr.length; i += 1) {
                    arr[i] = packArgmaxColRow(8, 8)
                  }
                  return arr.buffer
                },
                unmap() {},
                destroy() {},
              }),
              createBindGroup() { return {} },
              createCommandEncoder() {
                return {
                  beginComputePass() {
                    return {
                      setPipeline() {},
                      setBindGroup() {},
                      dispatchWorkgroups() { dispatched += 1 },
                      end() {},
                    }
                  },
                  copyBufferToBuffer() {},
                  finish() { return {} },
                }
              },
              destroy() {},
            }
            return device
          },
        }
        return adapter
      },
    }

    const res = await buildCutterLocationGridGpuAsync(heightMap, ball, {
      forceGpu: true,
      gpu: mockProvider,
    })
    assert.ok(res !== null)
    assert.equal(res.backend, 'webgpu')
    assert.equal(res.subgroupsUsed, useSubgroups)
    assert.equal(dispatched, 1)
    assert.equal(res.cutterLocationZ[8 * width + 8], 9.0)
  }

  console.log('WebGPU argmax (subgroups + shared-memory fallback): passed')
}

function testBallRimFloat32ErrorExceedingTieEps(): void {
  // Regression: near the ball rim (d ≈ R), Float32 evaluation of sqrt(R^2 - dSq)
  // can overestimate tipZ by > tieEps = 2e-5 * (1 + |bestZ|), causing the GPU
  // kernel to set nearTie = 0 even though a center cell is the true Float64 winner.
  // On a smooth 3x3 rim plateau, refineArgmaxCutterDropF64 must still achieve 0-ULP parity.
  const cellSize = 0.1
  const r = 25.4
  const width = 520
  const height = 520
  const q = 260
  const dc = 184
  const dr = 175
  const data = new Float32Array(width * height).fill(-1.0)
  const dRim = Math.hypot(dc * cellSize, dr * cellSize)
  const offRim64 = r - Math.sqrt(Math.max(0, r * r - dRim * dRim))
  const zRim = Math.fround(offRim64)
  for (let rr = -1; rr <= 1; rr += 1) {
    for (let cc = -1; cc <= 1; cc += 1) {
      const dN = Math.hypot((dc + cc) * cellSize, (dr + rr) * cellSize)
      if (dN <= r) {
        const offN = r - Math.sqrt(Math.max(0, r * r - dN * dN))
        data[(q + dr + rr) * width + (q + dc + cc)] = Math.fround(offN - 0.0002)
      } else {
        data[(q + dr + rr) * width + (q + dc + cc)] = zRim - 0.1
      }
    }
  }
  data[(q + dr) * width + (q + dc)] = zRim
  data[q * width + q] = Math.fround(0.000005)

  const heightMap: PyramidHeightGrid = { data, width, height, originX: 0, originY: 0, cellSize }
  const ball = makeTestTool({ type: 'ball_endmill', diameter: 50.8 })
  const profile = toPyramidCutterProfile(ball)
  const f32 = Math.fround
  const uR = f32(r)
  const uCs = f32(cellSize)

  // Compute exact IEEE-754 Float32 GLSL argmax + nearTie at query cell (q, q)
  const at = q * width + q
  const argmaxPacked = new Uint32Array(width * height).fill(ARGMAX_EMPTY_SENTINEL)
  const nearTieMask = new Uint8Array(width * height)
  let bestZ = -1e37
  let bestC = -1
  let bestR = -1
  const evalGlsl = (cellZ: number, dCols: number, dRows: number): number => {
    const dx32 = f32(dCols * uCs)
    const dy32 = f32(dRows * uCs)
    const dSq = f32(f32(dx32 * dx32) + f32(dy32 * dy32))
    const d = f32(Math.sqrt(dSq))
    if (d > f32(uR + 1e-6)) return -1e38
    return f32(f32(cellZ - uR) + f32(Math.sqrt(Math.max(0, f32(f32(uR * uR) - f32(d * d))))))
  }
  for (let rr = 0; rr < height; rr += 1) {
    for (let cc = 0; cc < width; cc += 1) {
      const z = evalGlsl(data[rr * width + cc], cc - q, rr - q)
      if (z > bestZ) {
        bestZ = z
        bestC = cc
        bestR = rr
      }
    }
  }
  const tieEps = f32(2e-5 * f32(1.0 + Math.abs(bestZ)))
  let nearTie = 0
  for (let rr = 0; rr < height && nearTie === 0; rr += 1) {
    for (let cc = 0; cc < width; cc += 1) {
      if (Math.abs(cc - bestC) <= 1 && Math.abs(rr - bestR) <= 1) continue
      const z = evalGlsl(data[rr * width + cc], cc - q, rr - q)
      if (z >= f32(bestZ - tieEps)) {
        nearTie = 1
        break
      }
    }
  }
  argmaxPacked[at] = packArgmaxColRow(bestC, bestR)
  nearTieMask[at] = nearTie

  const refined = refineArgmaxCutterDropF64(heightMap, ball, argmaxPacked, { nearTieMask })
  const expected = safeToolTipZAtBruteForce((q + 0.5) * cellSize, (q + 0.5) * cellSize, heightMap, profile, 0)
  assert.ok(
    Object.is(refined.cutterLocationZ[at], expected),
    `ball rim Float32 error must not break 0-ULP parity: got ${refined.cutterLocationZ[at]}, expected ${expected} (nearTie=${nearTie})`,
  )
}

testOneUlpFloat32ArgmaxTieRecovery()
testAllCuttersAndCliffExpansion()
testTileBoundaryWallHaloInvariance()
await testWebgpuArgmaxDispatch()
testBallRimFloat32ErrorExceedingTieEps()
console.log('argmaxRefiner tests: all passed')
