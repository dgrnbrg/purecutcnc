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
 * Unit, lifecycle, `#1050` thin-fin hybrid, undercut-slab, and worker-graph
 * purity tests for `src/engine/gpuCompute/`.
 *
 * Run with: npx tsx src/engine/gpuCompute/gpuCompute.test.ts
 */

import assert from 'node:assert/strict'
import { readdirSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { defaultTool, newProject } from '../../types/project'
import {
  buildHeightMap,
  buildPeakLimitMap,
  thinFeaturePeakThreshold,
  triangleMaxZInCell,
} from '../toolpaths/finishSurfaceParallel'
import { normalizeToolForProject } from '../toolpaths/geometry'
import {
  packArgmaxColRow,
  tryBuildCutterLocationGridGpu,
} from './argmaxCutterDropGpu'
import {
  HEIGHTMAP_WGSL_SHADER,
  rasterizeHeightMapGpuAsync,
  tryRasterizeHeightMapGpu,
  tryRasterizeUndercutSlabGpu,
  type UndercutSlabTriangle,
} from './heightMapGpu'
import {
  getGpuComputeTelemetry,
  resetGpuComputeTelemetry,
  withWebgl2GpuBatchScope,
  withWebgl2GpuLease,
  type GpuAdapterLike,
  type GpuDeviceLike,
  type GpuProviderLike,
  type OffscreenCanvasLike,
} from './lease'

function makeSpyWebgl2Canvas(opts: {
  throwOnCheckFbo?: boolean
  maxTextureSize?: number
  onLoseContext: () => void
  onGetContext?: () => void
  onCreateProgram?: () => void
  onDrawElements?: (mode: number, count: number, type: number, offset: number) => void
  onReadPixelsHeightMap?: (w: number, h: number, out: Float32Array) => void
  onReadPixelsArgmax?: (w: number, h: number, out: Uint32Array) => void
  onReadPixelsUndercut?: (w: number, h: number, out: Uint8Array) => void
  onTexImage2DF32?: (w: number, h: number, data: Float32Array) => void
  onUniform1i?: (name: string, value: number) => void
}): (w: number, h: number) => OffscreenCanvasLike {
  return (w: number, h: number): OffscreenCanvasLike => {
    const locNames = new WeakMap<object, string>()
    return {
      width: w,
      height: h,
      getContext(id: 'webgl2') {
        if (id !== 'webgl2') return null
        opts.onGetContext?.()
        let boundEbo: object | null = null
        const gl = {
        VERTEX_SHADER: 0x8b31,
        FRAGMENT_SHADER: 0x8b30,
        COMPILE_STATUS: 0x8b81,
        LINK_STATUS: 0x8b82,
        TEXTURE_2D: 0x0de1,
        TEXTURE_MIN_FILTER: 0x2801,
        TEXTURE_MAG_FILTER: 0x2800,
        TEXTURE_WRAP_S: 0x2802,
        TEXTURE_WRAP_T: 0x2803,
        NEAREST: 0x2600,
        CLAMP_TO_EDGE: 0x812f,
        R32F: 0x822e,
        RED: 0x1903,
        RGBA: 0x1908,
        RGBA8: 0x8058,
        RGBA32UI: 0x8d70,
        RGBA_INTEGER: 0x8d99,
        FLOAT: 0x1406,
        UNSIGNED_BYTE: 0x1401,
        UNSIGNED_INT: 0x1405,
        DEPTH_COMPONENT32F: 0x8cac,
        DEPTH_COMPONENT: 0x1902,
        FRAMEBUFFER: 0x8d40,
        COLOR_ATTACHMENT0: 0x8ce0,
        DEPTH_ATTACHMENT: 0x8d00,
        FRAMEBUFFER_COMPLETE: 0x8cd5,
        ARRAY_BUFFER: 0x8892,
        ELEMENT_ARRAY_BUFFER: 0x8893,
        ELEMENT_ARRAY_BUFFER_BINDING: 0x8895,
        STATIC_DRAW: 0x88e4,
        DYNAMIC_DRAW: 0x88e8,
        POINTS: 0x0000,
        LINES: 0x0001,
        TRIANGLES: 0x0004,
        CULL_FACE: 0x0b44,
        DEPTH_TEST: 0x0b71,
        BLEND: 0x0be2,
        ONE: 1,
        GREATER: 0x0204,
        COLOR_BUFFER_BIT: 0x4000,
        DEPTH_BUFFER_BIT: 0x0100,
        UNPACK_ALIGNMENT: 0x0cf5,
        MAX_TEXTURE_SIZE: 0x0d33,
        RENDERER: 0x1f01,
        getExtension(name: string) {
          if (name === 'EXT_color_buffer_float') return {}
          if (name === 'EXT_blend_minmax') return { MIN_EXT: 0x8007, MAX_EXT: 0x8008 }
          if (name === 'EXT_float_blend') return {}
          if (name === 'WEBGL_debug_renderer_info') return { UNMASKED_VENDOR_WEBGL: 0x9245, UNMASKED_RENDERER_WEBGL: 0x9246 }
          if (name === 'WEBGL_lose_context') return { loseContext: opts.onLoseContext }
          return null
        },
        getParameter(pname: number) {
          if (pname === 0x0d33) return opts.maxTextureSize ?? 4096
          if (pname === 0x8895) return boundEbo
          if (pname === 0x9246 || pname === 0x1f01) return 'Apple M3 Pro'
          return 0
        },
        createShader() { return {} },
        shaderSource() {},
        compileShader() {},
        getShaderParameter() { return true },
        getShaderInfoLog() { return '' },
        createProgram() {
          opts.onCreateProgram?.()
          return {}
        },
        attachShader() {},
        linkProgram() {},
        getProgramParameter() { return true },
        getProgramInfoLog() { return '' },
        createFramebuffer() { return {} },
        createBuffer() { return {} },
        createVertexArray() { return {} },
        createTexture() { return {} },
        bindFramebuffer() {},
        bindBuffer(target: number, buf: object | null) {
          if (target === 0x8893) boundEbo = buf
        },
        bindVertexArray() {},
        bindTexture() {},
        activeTexture() {},
        texParameteri() {},
        texImage2D(_t: number, _lvl: number, _ifmt: number, tw: number, th: number, _b: number, _fmt: number, _type: number, src: ArrayBufferView | null) {
          if (src instanceof Float32Array && opts.onTexImage2DF32) {
            opts.onTexImage2DF32(tw, th, src)
          }
        },
        pixelStorei() {},
        framebufferTexture2D() {},
        checkFramebufferStatus() {
          if (opts.throwOnCheckFbo) throw new Error('spy FBO failure mid-tile')
          return 0x8cd5
        },
        disable() {},
        enable() {},
        blendEquation() {},
        blendFunc() {},
        depthMask() {},
        depthFunc() {},
        useProgram() {},
        enableVertexAttribArray() {},
        vertexAttribPointer() {},
        getUniformLocation(_prog: object, name: string) {
          const tok = {}
          locNames.set(tok, name)
          return tok
        },
        uniform1i(loc: object | null, v: number) {
          const name = loc ? locNames.get(loc) : undefined
          if (name && opts.onUniform1i) opts.onUniform1i(name, v)
        },
        uniform1f() {},
        uniform2f() {},
        viewport() {},
        clearColor() {},
        clearDepth() {},
        clear() {},
        bufferData() {},
        drawArrays() {},
        drawElements(mode: number, count: number, type: number, offset: number) {
          opts.onDrawElements?.(mode, count, type, offset)
        },
        readPixels(_x: number, _y: number, rw: number, rh: number, _fmt: number, _type: number, dst: ArrayBufferView) {
          if (dst instanceof Float32Array && opts.onReadPixelsHeightMap) {
            opts.onReadPixelsHeightMap(rw, rh, dst)
          } else if (dst instanceof Uint32Array && opts.onReadPixelsArgmax) {
            opts.onReadPixelsArgmax(rw, rh, dst)
          } else if (dst instanceof Uint8Array && opts.onReadPixelsUndercut) {
            opts.onReadPixelsUndercut(rw, rh, dst)
          }
        },
        deleteFramebuffer() {},
        deleteTexture() {},
        deleteBuffer() {},
        deleteVertexArray() {},
        deleteProgram() {},
        deleteShader() {},
      }
      return gl as unknown as WebGL2RenderingContext
    },
  }
  }
}

function testSpyLoseContextOnMidTileThrow(): void {
  const positions = new Float32Array([0, 0, 1, 10, 0, 1, 10, 10, 1])
  const index = new Uint32Array([0, 1, 2])
  const bbox = { minX: 0, maxX: 10, minY: 0, maxY: 10 }

  let loseCalls = 0
  const failingCanvas = makeSpyWebgl2Canvas({
    throwOnCheckFbo: true,
    onLoseContext: () => { loseCalls += 1 },
  })

  const hm = tryRasterizeHeightMapGpu(positions, index, bbox, 0.1, {
    forceGpu: true,
    createCanvas: failingCanvas,
  })
  assert.equal(hm, null, 'mid-tile throw must fall back cleanly to null')
  assert.equal(loseCalls, 1, 'loseContext() must be called on mid-tile throw in HeightMapGpu')

  const project = newProject('spy', 'mm')
  const tool = normalizeToolForProject({ ...defaultTool('mm', 1), type: 'ball_endmill', diameter: 2 }, project)
  const grid = { data: new Float32Array(100).fill(1), width: 10, height: 10, originX: 0, originY: 0, cellSize: 0.5 }
  const cl = tryBuildCutterLocationGridGpu(grid, tool, {
    forceGpu: true,
    createCanvas: failingCanvas,
  })
  assert.equal(cl, null)
  assert.equal(loseCalls, 2, 'loseContext() must be called on mid-tile throw in ArgmaxCutterDropGpu')

  console.log('spy GL loseContext() on mid-tile throw: passed')
}

function testThinFinHybridPreservation(): void {
  // 20 x 10 base plate at Z=1, plus 0.02 mm wide fin at x=[9.99..10.01] standing at Z=10.
  // On 0.1 mm cells, cell centers sit at 9.95 and 10.05 -> GPU Pass 1 misses the fin completely!
  const positions: number[] = []
  const index: number[] = []
  const pushBox = (x0: number, x1: number, y0: number, y1: number, z0: number, z1: number): void => {
    const base = positions.length / 3
    const verts = [
      [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
      [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ]
    for (const [x, y, z] of verts) positions.push(x, y, z)
    const faces = [
      [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
      [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
      [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ]
    for (const [a, b, c] of faces) index.push(base + a, base + b, base + c)
  }
  pushBox(0, 20, 0, 10, 0, 1)
  pushBox(9.99, 10.01, 0, 10, 1, 10)

  const posF32 = new Float32Array(positions)
  const idxU32 = new Uint32Array(index)
  const bbox = { minX: 0, maxX: 20, minY: 0, maxY: 10 }
  const cpuRef = buildHeightMap(posF32, idxU32, bbox, 0.1)

  let loseCalls = 0
  // Simulate Pass 1 GPU producing only the centre-sampled Z=1 base (missing the 0.02 mm fin).
  const spyCanvas = makeSpyWebgl2Canvas({
    onLoseContext: () => { loseCalls += 1 },
    onReadPixelsHeightMap: (rw, rh, out) => {
      for (let i = 0; i < rw * rh; i += 1) {
        out[i * 4] = 1.0
      }
    },
  })

  const gpuWithHybrid = tryRasterizeHeightMapGpu(posF32, idxU32, bbox, 0.1, {
    forceGpu: true,
    createCanvas: spyCanvas,
    thinFinHooks: { buildPeakLimitMap, triangleMaxZInCell, thinFeaturePeakThreshold },
  })
  assert.ok(gpuWithHybrid !== null)
  assert.equal(loseCalls, 1)
  assert.ok(gpuWithHybrid.thinClipAppliedCount > 0, 'expected #1050 CPU hybrid pass to clip the 0.02 mm fin')

  for (let i = 0; i < cpuRef.data.length; i += 1) {
    assert.equal(gpuWithHybrid.data[i], cpuRef.data[i], `cell ${i} must match CPU buildHeightMap`)
  }

  // Verify Planted Mutation 1: skipping the #1050 hybrid pass drops the fin to base Z=1.
  const gpuNoHybrid = tryRasterizeHeightMapGpu(posF32, idxU32, bbox, 0.1, {
    forceGpu: true,
    skipThinFinHybrid: true,
    createCanvas: spyCanvas,
  })
  assert.ok(gpuNoHybrid !== null)
  const finCol = Math.floor((10.0 - bbox.minX) / 0.1)
  assert.ok(gpuNoHybrid.data[50 * gpuNoHybrid.width + finCol] < 2.0, 'without hybrid pass fin drops to base')

  console.log('#1050 thin-fin hybrid preservation: passed')
}

function testUndercutAndArgmaxSpyWebgl2(): void {
  const triangles: UndercutSlabTriangle[] = [
    {
      p0: { x: 2, y: 2, z: 0 },
      p1: { x: 8, y: 2, z: 5 },
      p2: { x: 8, y: 8, z: 5 },
      minZ: 0,
      maxZ: 5,
    },
  ]
  const cols = 40
  const rows = 40
  const marked = new Uint8Array(cols * rows)
  const rowFirst = new Int32Array(rows).fill(cols)
  const rowLast = new Int32Array(rows).fill(-1)
  const tileCols = (cols + 63) >> 6
  const tileRows = (rows + 63) >> 6
  const activeTiles = new Uint32Array((tileCols * tileRows + 31) >>> 5)

  let loseCalls = 0
  const spyCanvas = makeSpyWebgl2Canvas({
    onLoseContext: () => { loseCalls += 1 },
    onReadPixelsUndercut: (rw, rh, out) => {
      for (let r = 0; r < rh; r += 1) {
        for (let c = 0; c < rw; c += 1) {
          out[(r * rw + c) * 4] = c >= 8 && c <= 20 && r >= 8 && r <= 20 ? 255 : 0
        }
      }
    },
    onReadPixelsArgmax: (rw, rh, out) => {
      const packed = packArgmaxColRow(10, 10)
      for (let i = 0; i < rw * rh; i += 1) {
        out[i * 4] = packed
        out[i * 4 + 1] = 0
      }
    },
  })

  const slab = tryRasterizeUndercutSlabGpu(
    triangles,
    1,
    4,
    0,
    0,
    0.25,
    cols,
    rows,
    marked,
    null,
    rowFirst,
    rowLast,
    activeTiles,
    tileCols,
    { forceGpu: true, createCanvas: spyCanvas },
  )
  assert.ok(slab !== null && slab.any)
  assert.equal(loseCalls, 1)
  assert.equal(marked[10 * cols + 10], 1)

  const project = newProject('argmax-spy', 'mm')
  const tool = normalizeToolForProject({ ...defaultTool('mm', 1), type: 'ball_endmill', diameter: 2 }, project)
  const grid = { data: new Float32Array(20 * 20).fill(5), width: 20, height: 20, originX: 0, originY: 0, cellSize: 0.2 }
  grid.data[10 * 20 + 10] = 8
  const argmax = tryBuildCutterLocationGridGpu(grid, tool, {
    forceGpu: true,
    tileInterior: 16,
    createCanvas: spyCanvas,
  })
  assert.ok(argmax !== null)
  assert.equal(loseCalls, 2)
  assert.equal(argmax.tileCount, 4)
  assert.equal(argmax.cutterLocationZ[10 * 20 + 10], 8)

  console.log('undercut slab & argmax spy WebGL2 lifecycle: passed')
}

function testArgmaxTileBoundaryWallSpyWebgl2(): void {
  // 40 x 30 grid, T = 16 -> wall at col = 16..23 (Z = 12) adjacent to left tile col = 0..15 (Z = 1).
  // Flat cutter diameter = 1.2 mm, cellSize = 0.1 mm -> radius = 0.6 -> reachCells = 6, halo = 8.
  // Cell (13, 15) overhangs col = 16 across the tile boundary: must see Z = 12, NOT 1!
  const width = 40
  const height = 30
  const cellSize = 0.1
  const data = new Float32Array(width * height).fill(1.0)
  for (let r = 8; r < 22; r += 1) {
    for (let c = 16; c < 24; c += 1) {
      data[r * width + c] = 12.0
    }
  }
  const heightMap = { data, width, height, originX: 0, originY: 0, cellSize }
  const project = newProject('argmax-halo-spy', 'mm')
  const tool = normalizeToolForProject({ ...defaultTool('mm', 1), type: 'flat_endmill', diameter: 1.2 }, project)

  let paddedW = 0
  let paddedH = 0
  let paddedCol0 = 0
  let paddedRow0 = 0
  let localCol0 = 0
  let localRow0 = 0
  let patchData = new Float32Array(0)
  let loseCalls = 0

  const spyCanvas = makeSpyWebgl2Canvas({
    onLoseContext: () => { loseCalls += 1 },
    onTexImage2DF32: (tw, th, src) => {
      paddedW = tw
      paddedH = th
      patchData = new Float32Array(src)
    },
    onUniform1i: (name, val) => {
      if (name === 'uPaddedCol0') paddedCol0 = val
      else if (name === 'uPaddedRow0') paddedRow0 = val
      else if (name === 'uLocalCol0') localCol0 = val
      else if (name === 'uLocalRow0') localRow0 = val
    },
    onReadPixelsArgmax: (rw, rh, out) => {
      const reachCells = 6
      for (let ly = 0; ly < rh; ly += 1) {
        const prCenter = localRow0 + ly
        for (let lx = 0; lx < rw; lx += 1) {
          const pcCenter = localCol0 + lx
          let bestZ = -1e37
          let bestPc = pcCenter
          let bestPr = prCenter
          const pr0 = Math.max(0, prCenter - reachCells)
          const pr1 = Math.min(paddedH - 1, prCenter + reachCells)
          const pc0 = Math.max(0, pcCenter - reachCells)
          const pc1 = Math.min(paddedW - 1, pcCenter + reachCells)
          for (let pr = pr0; pr <= pr1; pr += 1) {
            const dy = (pr - prCenter) * cellSize
            for (let pc = pc0; pc <= pc1; pc += 1) {
              const dx = (pc - pcCenter) * cellSize
              if (dx * dx + dy * dy > 0.6 * 0.6 + 1e-6) continue
              const cz = patchData[pr * paddedW + pc]
              if (cz > bestZ) {
                bestZ = cz
                bestPc = pc
                bestPr = pr
              }
            }
          }
          const idx = (ly * rw + lx) * 4
          out[idx] = packArgmaxColRow(paddedCol0 + bestPc, paddedRow0 + bestPr)
          out[idx + 1] = 0
        }
      }
    },
  })

  const res = tryBuildCutterLocationGridGpu(heightMap, tool, {
    forceGpu: true,
    tileInterior: 16,
    createCanvas: spyCanvas,
  })
  assert.ok(res !== null)
  assert.equal(loseCalls, 1)
  assert.equal(res.haloUsed, 8)
  assert.equal(res.cutterLocationZ[15 * width + 13], 12.0, 'halo must prevent tile-boundary wall gouge')

  console.log('argmax tile-boundary halo spy WebGL2: passed')
}

async function testWebgpuHeightMapDispatch(): Promise<void> {
  assert.ok(HEIGHTMAP_WGSL_SHADER.includes('atomicMax('))
  const positions = new Float32Array([0, 0, 3, 10, 0, 3, 10, 10, 3])
  const index = new Uint32Array([0, 1, 2])
  let destroyed = 0

  const mockProvider: GpuProviderLike = {
    async requestAdapter() {
      const adapter: GpuAdapterLike = {
        features: { has: () => false },
        limits: { maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupSizeY: 256 },
        info: { description: 'Mock Hardware WebGPU' },
        async requestDevice() {
          const device: GpuDeviceLike = {
            features: { has: () => false },
            limits: { maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupSizeY: 256 },
            queue: { writeBuffer() {}, submit() {} },
            createShaderModule() { return {} },
            createComputePipeline() { return { getBindGroupLayout: () => ({}) } },
            createBuffer: ({ size }) => ({
              size,
              async mapAsync() {},
              getMappedRange: () => {
                // Sortable encoding of float32(3.0): 0x40400000 ^ 0x80000000 = 0xC0400000
                const buf = new Uint32Array(size / 4)
                buf.fill(0xc0400000)
                return buf.buffer
              },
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
            destroy() { destroyed += 1 },
          }
          return device
        },
      }
      return adapter
    },
  }

  const res = await rasterizeHeightMapGpuAsync(positions, index, { minX: 0, maxX: 10, minY: 0, maxY: 10 }, 1, {
    forceGpu: true,
    gpu: mockProvider,
  })
  assert.ok(res !== null)
  assert.equal(res.backend, 'webgpu')
  assert.equal(destroyed, 1)
  assert.equal(res.data[0], 3.0)

  console.log('WebGPU HeightMap dispatch: passed')
}

function testWorkerGraphPurity(): void {
  const dir = resolve('src/engine/gpuCompute')
  for (const name of readdirSync(dir)) {
    if (!name.endsWith('.ts') || name.endsWith('.test.ts')) continue
    const src = readFileSync(resolve(dir, name), 'utf8')
    const stripped = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '')
    assert.ok(!/[:<]\s*any\b|\bas\s+any\b|\bany\[\]/.test(stripped), `${name}: zero any`)
    assert.ok(!/from\s+['"]three['"]/.test(src), `${name}: must not import three`)
    assert.ok(!/from\s+['"]react/.test(src), `${name}: must not import react`)
    assert.ok(!/(?<![.\w])(window|document|localStorage)\s*\./.test(src), `${name}: zero unguarded DOM globals`)
  }
  console.log('gpuCompute worker purity & zero-any check: passed')
}

function testIndexedHeightMapAndMaxTextureTiling(): void {
  const positions = new Float32Array([
    0, 0, 1, 102.4, 0, 1, 102.4, 102.4, 1,
    0, 0, 1, 102.4, 102.4, 1, 0, 102.4, 1,
    // Diagonal 0.02 mm thin fin along y = x + 0.05 (misses every cell center,
    // yet bbox spans 60x60 cells) standing at Z=10.
    // Must NOT be falsely fast-accepted by Cauchy-Schwarz; must hit thin-fin hybrid clip!
    2, 2.05, 10, 8, 8.05, 10, 8.014, 8.036, 10,
    2, 2.05, 10, 8.014, 8.036, 10, 1.986, 2.064, 10,
  ])
  const index = new Uint32Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
  const bbox = { minX: 0, maxX: 102.4, minY: 0, maxY: 102.4 }

  const drawCounts: number[] = []
  let loseCalls = 0
  const spy1024 = makeSpyWebgl2Canvas({
    maxTextureSize: 4096,
    onLoseContext: () => { loseCalls += 1 },
    onDrawElements: (_mode, count) => { drawCounts.push(count) },
    onReadPixelsHeightMap: (rw, rh, out) => {
      for (let i = 0; i < rw * rh; i += 1) out[i * 4] = 1.0
    },
  })

  // 1024 x 1024 grid on 4096 GPU -> single tile (tileCount === 1) + indexed drawElements(12).
  const full1024 = tryRasterizeHeightMapGpu(positions, index, bbox, 0.1, {
    forceGpu: true,
    createCanvas: spy1024,
    thinFinHooks: { buildPeakLimitMap, triangleMaxZInCell, thinFeaturePeakThreshold },
  })
  assert.ok(full1024 !== null)
  assert.equal(full1024.tileCount, 1, '1024x1024 on maxTextureSize>=1024 must run as 1 tile')
  assert.deepEqual(drawCounts, [12])
  assert.ok(full1024.thinClipAppliedCount > 0, 'diagonal 0.02 mm fin must not be skipped by Cauchy-Schwarz')
  assert.equal(loseCalls, 1)

  // Subset via options.triangles -> drawElements must draw ONLY subset indices (6), never full 12.
  drawCounts.length = 0
  const subset1024 = tryRasterizeHeightMapGpu(positions, index, bbox, 0.1, {
    forceGpu: true,
    triangles: new Uint32Array([0, 3]),
    createCanvas: spy1024,
  })
  assert.ok(subset1024 !== null)
  assert.equal(subset1024.tileCount, 1)
  assert.deepEqual(drawCounts, [6])

  // Device with MAX_TEXTURE_SIZE = 512 must NOT be rejected; must fall back cleanly to 4 tiles.
  const spy512 = makeSpyWebgl2Canvas({
    maxTextureSize: 512,
    onLoseContext: () => { loseCalls += 1 },
    onReadPixelsHeightMap: (rw, rh, out) => {
      for (let i = 0; i < rw * rh; i += 1) out[i * 4] = 1.0
    },
  })
  const fallback512 = tryRasterizeHeightMapGpu(positions, index, bbox, 0.1, {
    forceGpu: true,
    createCanvas: spy512,
  })
  assert.ok(fallback512 !== null, 'MAX_TEXTURE_SIZE=512 device must succeed via 512x512 tiling')
  assert.equal(fallback512.tileCount, 4)

  console.log('indexed HeightMap, 1024 single-tile, subset EBO & Cauchy-Schwarz diagonal fin: passed')
}

function testBatchGpuScopeReuseAndThrowSafety(): void {
  resetGpuComputeTelemetry()
  let contextsCreated = 0
  let loseCalls = 0
  let programsCreated = 0

  const spyCanvas = makeSpyWebgl2Canvas({
    onGetContext: () => { contextsCreated += 1 },
    onLoseContext: () => { loseCalls += 1 },
    onCreateProgram: () => { programsCreated += 1 },
    onReadPixelsHeightMap: (rw, rh, out) => {
      for (let i = 0; i < rw * rh; i += 1) out[i * 4] = 2.0
    },
    onReadPixelsArgmax: (rw, rh, out) => {
      const packed = packArgmaxColRow(5, 5)
      for (let i = 0; i < rw * rh; i += 1) {
        out[i * 4] = packed
        out[i * 4 + 1] = 0
      }
    },
  })

  const positions = new Float32Array([0, 0, 2, 10, 0, 2, 10, 10, 2, 0, 10, 2])
  const index = new Uint32Array([0, 1, 2, 0, 2, 3])
  const bbox = { minX: 0, maxX: 10, minY: 0, maxY: 10 }
  const project = newProject('batch-spy', 'mm')
  const tool = normalizeToolForProject({ ...defaultTool('mm', 1), type: 'ball_endmill', diameter: 2 }, project)

  const batchResult = withWebgl2GpuBatchScope((batch) => {
    const hm1 = tryRasterizeHeightMapGpu(positions, index, bbox, 0.5, {
      forceGpu: true,
      batchScope: batch,
      createCanvas: spyCanvas,
    })
    assert.ok(hm1 !== null)
    const programsAfterHm1 = programsCreated

    // Second HeightMap call in same batch must reuse compiled programs (0 extra program creations).
    const hm2 = tryRasterizeHeightMapGpu(positions, index, bbox, 0.5, {
      forceGpu: true,
      batchScope: batch,
      createCanvas: spyCanvas,
    })
    assert.ok(hm2 !== null)
    assert.equal(programsCreated, programsAfterHm1, 'batchScope must cache compiled WebGLPrograms')

    const cl = tryBuildCutterLocationGridGpu(
      { data: hm2.data, width: hm2.width, height: hm2.height, originX: 0, originY: 0, cellSize: 0.5 },
      tool,
      { forceGpu: true, batchScope: batch, createCanvas: spyCanvas },
    )
    assert.ok(cl !== null)
    assert.equal(contextsCreated, 1, 'batchScope must hold a single WebGL2 context')
    assert.equal(loseCalls, 0, 'context must stay alive until batchScope exits')
    return cl
  })
  assert.ok(batchResult !== null)
  assert.equal(loseCalls, 1, 'batchScope exit must call loseContext() once')
  const t1 = getGpuComputeTelemetry()
  assert.equal(t1.webgl2Acquires, 1)
  assert.equal(t1.webgl2Releases, 1)

  // Throw mid-batch must unconditionally release & loseContext, keeping acquires === releases.
  assert.throws(() => {
    withWebgl2GpuBatchScope((batch) => {
      const hm = tryRasterizeHeightMapGpu(positions, index, bbox, 0.5, {
        forceGpu: true,
        batchScope: batch,
        createCanvas: spyCanvas,
      })
      assert.ok(hm !== null)
      throw new Error('simulated mid-batch throw')
    })
  }, /simulated mid-batch throw/)
  assert.equal(loseCalls, 2)
  const t2 = getGpuComputeTelemetry()
  assert.equal(t2.webgl2Acquires, 2)
  assert.equal(t2.webgl2Releases, 2)

  // Lock must be released cleanly so an ephemeral lease works immediately afterwards.
  const postBatch = withWebgl2GpuLease({ createCanvas: spyCanvas }, () => 'ok')
  assert.equal(postBatch, 'ok')
  assert.equal(loseCalls, 3)

  console.log('batch GPU scope reuse & throw safety: passed')
}

testSpyLoseContextOnMidTileThrow()
testThinFinHybridPreservation()
testUndercutAndArgmaxSpyWebgl2()
testArgmaxTileBoundaryWallSpyWebgl2()
testIndexedHeightMapAndMaxTextureTiling()
testBatchGpuScopeReuseAndThrowSafety()
await testWebgpuHeightMapDispatch()
testWorkerGraphPurity()
console.log('gpuCompute tests: all passed')
