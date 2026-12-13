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
 * Unit tests for Seam 5 (`lease.ts` and `tiling.ts`):
 * - Haloed tile planning (`T = 64, H = 19` on `250 x 190` non-multiple grids)
 * - Clamped/empty halo extraction and zero-seam interior stitching
 * - Software renderer rejection (`SwiftShader`, `llvmpipe`, `Microsoft Basic Render Driver`)
 * - Single-lease mutex and `WEBGL_lose_context.loseContext()` in `finally` on throw
 * - WebGPU optional `subgroups` probe and `device.destroy()` cleanup.
 *
 * Run with: npx tsx src/engine/gpuCompute/tiling.test.ts
 */

import assert from 'node:assert/strict'
import {
  isSoftwareRendererName,
  probeWebgl2GpuCapabilities,
  probeWebgpuGpuCapabilities,
  withWebgl2GpuLease,
  withWebgpuGpuLease,
  type GpuAdapterLike,
  type GpuDeviceLike,
  type GpuProviderLike,
  type OffscreenCanvasLike,
} from './lease'
import {
  computeCutterHalo,
  extractHaloTileF32,
  planHaloTiles,
  stitchHaloTile,
} from './tiling'

function testHaloTilePlanningAndStitching(): void {
  const cols = 250
  const rows = 190
  const T = 64
  const H = 19
  assert.equal(computeCutterHalo(1.7, 0.1), 19)

  const plan = planHaloTiles(cols, rows, T, H)
  assert.equal(plan.tileCols, 4)
  assert.equal(plan.tileRows, 3)
  assert.equal(plan.tiles.length, 12)
  assert.equal(plan.maxPaddedWidth, T + 2 * H)
  assert.equal(plan.maxPaddedHeight, T + 2 * H)

  // Corner tile (0,0) has 0 left/top halo and H right/bottom halo.
  const t00 = plan.tiles[0]
  assert.equal(t00.col0, 0)
  assert.equal(t00.row0, 0)
  assert.equal(t00.interiorWidth, 64)
  assert.equal(t00.interiorHeight, 64)
  assert.equal(t00.padLeft, 0)
  assert.equal(t00.padTop, 0)
  assert.equal(t00.padRight, 19)
  assert.equal(t00.padBottom, 19)
  assert.equal(t00.paddedWidth, 83)
  assert.equal(t00.paddedHeight, 83)

  // Bottom-right partial tile: 250 - 192 = 58 cols, 190 - 128 = 62 rows.
  const tLast = plan.tiles[plan.tiles.length - 1]
  assert.equal(tLast.col0, 192)
  assert.equal(tLast.row0, 128)
  assert.equal(tLast.interiorWidth, 58)
  assert.equal(tLast.interiorHeight, 62)
  assert.equal(tLast.padLeft, 19)
  assert.equal(tLast.padTop, 19)
  assert.equal(tLast.padRight, 0)
  assert.equal(tLast.padBottom, 0)

  // Untiled vs tiled 5x5 stencil convolution across seams must agree bit-for-bit.
  const src = new Float32Array(cols * rows)
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      src[r * cols + c] = Math.fround(Math.sin(c * 0.17) * 3.5 + Math.cos(r * 0.23) * 2.1 + (c > 127 ? 5 : 0))
    }
  }

  const expected = new Float32Array(cols * rows)
  const radius = 5
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      let m = Number.NEGATIVE_INFINITY
      for (let dr = -radius; dr <= radius; dr += 1) {
        const nr = r + dr
        if (nr < 0 || nr >= rows) continue
        for (let dc = -radius; dc <= radius; dc += 1) {
          const nc = c + dc
          if (nc < 0 || nc >= cols) continue
          const v = src[nr * cols + nc]
          if (v > m) m = v
        }
      }
      expected[r * cols + c] = m
    }
  }

  const stitched = new Float32Array(cols * rows)
  for (const tile of plan.tiles) {
    const patch = extractHaloTileF32(src, cols, rows, tile, 'clamp-to-grid')
    const outPatch = new Float32Array(tile.paddedWidth * tile.paddedHeight)
    outPatch.fill(Number.NEGATIVE_INFINITY)
    for (let lr = 0; lr < tile.interiorHeight; lr += 1) {
      const prCenter = tile.localRow0 + lr
      for (let lc = 0; lc < tile.interiorWidth; lc += 1) {
        const pcCenter = tile.localCol0 + lc
        let m = Number.NEGATIVE_INFINITY
        for (let dr = -radius; dr <= radius; dr += 1) {
          const pr = prCenter + dr
          if (pr < 0 || pr >= tile.paddedHeight) continue
          for (let dc = -radius; dc <= radius; dc += 1) {
            const pc = pcCenter + dc
            if (pc < 0 || pc >= tile.paddedWidth) continue
            const v = patch[pr * tile.paddedWidth + pc]
            if (v > m) m = v
          }
        }
        outPatch[prCenter * tile.paddedWidth + pcCenter] = m
      }
    }
    stitchHaloTile(stitched, cols, rows, tile, outPatch)
  }

  for (let i = 0; i < expected.length; i += 1) {
    assert.ok(Object.is(stitched[i], expected[i]), `seam mismatch at cell ${i}`)
  }

  // Verify clamp-edge and empty virtual border extraction modes.
  const virtualClamped = extractHaloTileF32(src, cols, rows, t00, 'clamp-edge')
  assert.equal(virtualClamped.length, t00.virtualWidth * t00.virtualHeight)
  assert.equal(virtualClamped[0], src[0])

  const virtualEmpty = extractHaloTileF32(src, cols, rows, t00, 'empty', -999)
  assert.equal(virtualEmpty[0], -999)
  assert.equal(virtualEmpty[H * t00.virtualWidth + H], src[0])

  console.log('halo tiling & zero-seam stitching (250x190, T=64, H=19): passed')
}

interface SpyGlTracker {
  loseCount: number
  deletedBuffers: number
  deletedTextures: number
  deletedFramebuffers: number
  deletedPrograms: number
  deletedShaders: number
  deletedVertexArrays: number
}

function makeSpyCanvasFactory(
  rendererName: string,
  tracker: SpyGlTracker,
  opts: { hasFloatExt?: boolean; hasBlendExt?: boolean; maxTex?: number } = {},
): (w: number, h: number) => OffscreenCanvasLike {
  const hasFloat = opts.hasFloatExt !== false
  const hasBlend = opts.hasBlendExt !== false
  const maxTex = opts.maxTex ?? 4096
  return (w: number, h: number): OffscreenCanvasLike => ({
    width: w,
    height: h,
    getContext(id: 'webgl2') {
      if (id !== 'webgl2') return null
      const gl = {
        FRAMEBUFFER: 0x8d40,
        ARRAY_BUFFER: 0x8892,
        TEXTURE_2D: 0x0de1,
        MAX_TEXTURE_SIZE: 0x0d33,
        RENDERER: 0x1f01,
        getExtension(name: string) {
          if (name === 'EXT_color_buffer_float') return hasFloat ? {} : null
          if (name === 'EXT_blend_minmax') return hasBlend ? { MIN_EXT: 0x8007, MAX_EXT: 0x8008 } : null
          if (name === 'EXT_float_blend') return {}
          if (name === 'WEBGL_debug_renderer_info') return { UNMASKED_VENDOR_WEBGL: 0x9245, UNMASKED_RENDERER_WEBGL: 0x9246 }
          if (name === 'WEBGL_lose_context') {
            return {
              loseContext: () => {
                tracker.loseCount += 1
              },
            }
          }
          return null
        },
        getParameter(pname: number) {
          if (pname === 0x0d33) return maxTex
          if (pname === 0x9246 || pname === 0x1f01) return rendererName
          return null
        },
        bindFramebuffer() {},
        bindBuffer() {},
        bindVertexArray() {},
        bindTexture() {},
        deleteFramebuffer() { tracker.deletedFramebuffers += 1 },
        deleteTexture() { tracker.deletedTextures += 1 },
        deleteBuffer() { tracker.deletedBuffers += 1 },
        deleteVertexArray() { tracker.deletedVertexArrays += 1 },
        deleteProgram() { tracker.deletedPrograms += 1 },
        deleteShader() { tracker.deletedShaders += 1 },
      }
      return gl as unknown as WebGL2RenderingContext
    },
  })
}

function testSoftwareBlacklistAndAbsentFallback(): void {
  assert.equal(isSoftwareRendererName('Google SwiftShader'), true)
  assert.equal(isSoftwareRendererName('llvmpipe (LLVM 15.0.7, 256 bits)'), true)
  assert.equal(isSoftwareRendererName('Microsoft Basic Render Driver'), true)
  assert.equal(isSoftwareRendererName('Apple M3 Max'), false)

  // Node without OffscreenCanvas returns null cleanly (never throws).
  if (typeof OffscreenCanvas === 'undefined') {
    assert.equal(probeWebgl2GpuCapabilities().available, false)
    const result = withWebgl2GpuLease({}, () => 42)
    assert.equal(result, null)
  }

  // Software renderers are rejected and immediately disposed unless forced.
  for (const swName of ['Google SwiftShader', 'llvmpipe', 'Microsoft Basic Render Driver']) {
    const tracker: SpyGlTracker = {
      loseCount: 0,
      deletedBuffers: 0,
      deletedTextures: 0,
      deletedFramebuffers: 0,
      deletedPrograms: 0,
      deletedShaders: 0,
      deletedVertexArrays: 0,
    }
    const factory = makeSpyCanvasFactory(swName, tracker)
    const probe = probeWebgl2GpuCapabilities({ createCanvas: factory })
    assert.equal(probe.available, false)
    assert.equal(probe.isSoftware, true)
    assert.equal(tracker.loseCount, 1, `probe must loseContext on rejected ${swName}`)

    const leaseResult = withWebgl2GpuLease({ createCanvas: factory }, () => 123)
    assert.equal(leaseResult, null)
    assert.equal(tracker.loseCount, 2, `withWebgl2GpuLease must loseContext on rejected ${swName}`)

    const forced = withWebgl2GpuLease({ createCanvas: factory, forceSoftwareGpu: true }, () => 77)
    assert.equal(forced, 77)
    assert.equal(tracker.loseCount, 3)
  }

  console.log('software renderer blacklist & absent fallback: passed')
}

function testSpyLeaseRaiiAndMutex(): void {
  const tracker: SpyGlTracker = {
    loseCount: 0,
    deletedBuffers: 0,
    deletedTextures: 0,
    deletedFramebuffers: 0,
    deletedPrograms: 0,
    deletedShaders: 0,
    deletedVertexArrays: 0,
  }
  const factory = makeSpyCanvasFactory('Apple M3 Pro', tracker)

  // Normal lease + nested single-lease mutex check.
  let innerLeaseResult: number | null = 999
  const ok = withWebgl2GpuLease({ createCanvas: factory }, (lease) => {
    lease.scope.trackFramebuffer({} as WebGLFramebuffer)
    lease.scope.trackTexture({} as WebGLTexture)
    lease.scope.trackBuffer({} as WebGLBuffer)
    lease.scope.trackVertexArray({} as WebGLVertexArrayObject)
    lease.scope.trackProgram({} as WebGLProgram)
    lease.scope.trackShader({} as WebGLShader)

    innerLeaseResult = withWebgl2GpuLease({ createCanvas: factory }, () => 1)
    return 42
  })
  assert.equal(ok, 42)
  assert.equal(innerLeaseResult, null, 'single-lease mutex must refuse nested acquisition')
  assert.equal(tracker.loseCount, 1)
  assert.equal(tracker.deletedFramebuffers, 1)
  assert.equal(tracker.deletedTextures, 1)
  assert.equal(tracker.deletedBuffers, 1)
  assert.equal(tracker.deletedVertexArrays, 1)
  assert.equal(tracker.deletedPrograms, 1)
  assert.equal(tracker.deletedShaders, 1)

  // Throwing mid-tile MUST still delete tracked resources and call loseContext() in finally.
  assert.throws(() => {
    withWebgl2GpuLease({ createCanvas: factory }, (lease) => {
      lease.scope.trackFramebuffer({} as WebGLFramebuffer)
      lease.scope.trackTexture({} as WebGLTexture)
      throw new Error('simulated checkFramebufferStatus failure')
    })
  }, /simulated checkFramebufferStatus failure/)
  assert.equal(tracker.loseCount, 2, 'loseContext MUST execute in finally when callback throws')
  assert.equal(tracker.deletedFramebuffers, 2)
  assert.equal(tracker.deletedTextures, 2)

  // Lock must be released after throw so subsequent lease succeeds.
  const recovered = withWebgl2GpuLease({ createCanvas: factory }, () => 7)
  assert.equal(recovered, 7)
  assert.equal(tracker.loseCount, 3)

  console.log('spy WebGL2 RAII disposal & single-lease mutex: passed')
}

async function testWebgpuLeaseAndSubgroupsProbe(): Promise<void> {
  // Absent navigator.gpu returns null cleanly.
  const noGpu = await probeWebgpuGpuCapabilities()
  assert.equal(noGpu.available, false)
  assert.equal(await withWebgpuGpuLease({}, async () => 1), null)

  let destroyedCount = 0
  const fakeProvider = (subgroups: boolean, fallback: boolean): GpuProviderLike => ({
    async requestAdapter() {
      const adapter: GpuAdapterLike = {
        features: { has: (name: string) => subgroups && name === 'subgroups' },
        limits: { maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupSizeY: 256 },
        info: { description: fallback ? 'SwiftShader WebGPU' : 'Apple M3 GPU' },
        isFallbackAdapter: fallback,
        async requestDevice() {
          const device: GpuDeviceLike = {
            features: { has: (name: string) => subgroups && name === 'subgroups' },
            limits: { maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupSizeY: 256 },
            queue: { writeBuffer() {}, submit() {} },
            createShaderModule() { return {} },
            createComputePipeline() { return { getBindGroupLayout: () => ({}) } },
            createBuffer: ({ size }) => ({
              size,
              async mapAsync() {},
              getMappedRange: () => new ArrayBuffer(size),
              unmap() {},
              destroy() {},
            }),
            createBindGroup() { return {} },
            createCommandEncoder() {
              return {
                beginComputePass() {
                  return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }
                },
                copyBufferToBuffer() {},
                finish() { return {} },
              }
            },
            destroy() { destroyedCount += 1 },
          }
          return device
        },
      }
      return adapter
    },
  })

  const swCap = await probeWebgpuGpuCapabilities({ gpu: fakeProvider(true, true) })
  assert.equal(swCap.available, false)
  assert.equal(swCap.isSoftware, true)

  const hwCap = await probeWebgpuGpuCapabilities({ gpu: fakeProvider(true, false) })
  assert.equal(hwCap.available, true)
  assert.equal(hwCap.hasSubgroups, true)

  const res = await withWebgpuGpuLease({ gpu: fakeProvider(true, false) }, async (lease) => {
    assert.equal(lease.capabilities.hasSubgroups, true)
    return 'ok'
  })
  assert.equal(res, 'ok')
  assert.equal(destroyedCount, 1)

  console.log('WebGPU lease & subgroups probe: passed')
}

testHaloTilePlanningAndStitching()
testSoftwareBlacklistAndAbsentFallback()
testSpyLeaseRaiiAndMutex()
await testWebgpuLeaseAndSubgroupsProbe()
console.log('tiling & lease tests: all passed')
