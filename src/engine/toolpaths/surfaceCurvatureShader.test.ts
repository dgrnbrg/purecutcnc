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
 * Tests for `surfaceCurvatureShader.ts`:
 * - `OffscreenCanvas` WebGL2 feature probe (no `document.createElement`)
 * - Scalar GLSL parity via `glslScalar.testSupport.ts` (`compileScalarGlsl`)
 * - `T = 32` tiled halo stitcher parity `< 1e-5` vs synchronous CPU
 * - `H_curv = 0` forced-seam mutation check (MUST fail parity across seams).
 *
 * Run with: npx tsx src/engine/toolpaths/surfaceCurvatureShader.test.ts
 */

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

import { compileScalarGlsl } from '../simulation/glslScalar.testSupport'
import {
  adaptiveScallopSpacing,
  buildSurfaceCurvatureField,
  directionalCurvatureAndCosSlope,
} from './surfaceCurvatureField'
import {
  CURVATURE_SCALAR_GLSL,
  MIN_WEBGL2_TEXTURE_SIZE,
  SHADER_EMPTY_CELL_SENTINEL,
  buildCurvatureFragmentShader,
  buildHorizBlurFragmentShader,
  buildVertBlurFragmentShader,
  probeSurfaceWebGL2Capabilities,
  runCurvatureShaderTiled,
} from './surfaceCurvatureShader'
import type { OffscreenCanvasLike, PaddedCurvatureTile } from './surfaceCurvatureShader'

// ── 1. Hygiene: zero document.createElement / SharedArrayBuffer ────────────

{
  const src = readFileSync(new URL('./surfaceCurvatureShader.ts', import.meta.url), 'utf8')
  const codeOnly = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '')
  assert.ok(!codeOnly.includes('document.createElement'), 'must never call document.createElement')
  assert.ok(!codeOnly.includes('SharedArrayBuffer'), 'must never use SharedArrayBuffer')
  assert.ok(buildHorizBlurFragmentShader().includes('#version 300 es'))
  assert.ok(buildVertBlurFragmentShader().includes('#version 300 es'))
  assert.ok(buildCurvatureFragmentShader().includes('#version 300 es'))
}

// ── 2. OffscreenCanvas WebGL2 feature probe ────────────────────────────────

{
  // In Node, global OffscreenCanvas is absent -> graceful unavailable probe.
  if (typeof OffscreenCanvas === 'undefined') {
    const nodeProbe = probeSurfaceWebGL2Capabilities()
    assert.equal(nodeProbe.available, false)
    assert.equal(nodeProbe.maxTextureSize, 0)
  }

  const mockCanvas = (
    hasWebGL2: boolean,
    hasFloatExt: boolean,
    maxTex: number,
  ): (() => OffscreenCanvasLike) => () => ({
    width: 1,
    height: 1,
    getContext(id: 'webgl2') {
      if (id !== 'webgl2' || !hasWebGL2) return null
      return {
        MAX_TEXTURE_SIZE: 0x0d33,
        getExtension(name: string) {
          return name === 'EXT_color_buffer_float' && hasFloatExt ? {} : null
        },
        getParameter(pname: number) {
          return pname === 0x0d33 ? maxTex : 0
        },
      } as unknown as WebGL2RenderingContext
    },
  })

  assert.equal(probeSurfaceWebGL2Capabilities(mockCanvas(false, true, 4096)).available, false, 'no webgl2')
  assert.equal(probeSurfaceWebGL2Capabilities(mockCanvas(true, false, 4096)).available, false, 'no float ext')
  assert.equal(
    probeSurfaceWebGL2Capabilities(mockCanvas(true, true, MIN_WEBGL2_TEXTURE_SIZE - 1)).available,
    false,
    'maxTextureSize < 2048 rejected',
  )
  const okProbe = probeSurfaceWebGL2Capabilities(mockCanvas(true, true, 4096))
  assert.equal(okProbe.available, true)
  assert.equal(okProbe.maxTextureSize, 4096)
  console.log('WebGL2 feature probe: all branches verified')
}

// ── 3. Scalar GLSL compilation & T = 32 halo stitcher parity ───────────────

function makeGlslScalarTileEvaluator(): (
  patch: PaddedCurvatureTile,
  sigmaCells: number,
  blurRadius: number,
  cellSize: number,
) => ReturnType<typeof runCurvatureShaderTiled>['field'] extends never ? never : {
  x0: number
  y0: number
  tileWidth: number
  tileHeight: number
  smoothedZ: Float32Array
  gradX: Float32Array
  gradY: Float32Array
  kappa1: Float32Array
  kappa2: Float32Array
} {
  let activeWidth = 0
  let activeHeight = 0
  let activeRaw: Float32Array = new Float32Array(0)
  let activeHoriz: Float32Array = new Float32Array(0)
  let activeSmooth: Float32Array = new Float32Array(0)

  const glsl = compileScalarGlsl(CURVATURE_SCALAR_GLSL, {
    exp: Math.exp,
    readTexHeight: (c: number, r: number): number => {
      if (c < 0 || c >= activeWidth || r < 0 || r >= activeHeight) return SHADER_EMPTY_CELL_SENTINEL
      return activeRaw[r * activeWidth + c]
    },
    readTexHoriz: (c: number, r: number): number => {
      if (c < 0 || c >= activeWidth || r < 0 || r >= activeHeight) return SHADER_EMPTY_CELL_SENTINEL
      return activeHoriz[r * activeWidth + c]
    },
    readTexSmoothed: (c: number, r: number): number => {
      if (c < 0 || c >= activeWidth || r < 0 || r >= activeHeight) return SHADER_EMPTY_CELL_SENTINEL
      return activeSmooth[r * activeWidth + c]
    },
  })

  return (patch, sigmaCells, blurRadius, cellSize) => {
    const { tile, pW, pH, localX0, localY0, paddedData } = patch
    activeWidth = pW
    activeHeight = pH
    activeRaw = paddedData
    activeHoriz = new Float32Array(pW * pH)
    activeSmooth = new Float32Array(pW * pH)

    for (let pr = 0; pr < pH; pr += 1) {
      for (let pc = 0; pc < pW; pc += 1) {
        activeHoriz[pr * pW + pc] = glsl.curvatureBlurHoriz(pc, pr, pW, blurRadius, sigmaCells) as number
      }
    }
    for (let pr = 0; pr < pH; pr += 1) {
      for (let pc = 0; pc < pW; pc += 1) {
        activeSmooth[pr * pW + pc] = glsl.curvatureBlurVert(pc, pr, pH, blurRadius, sigmaCells) as number
      }
    }

    const outLen = tile.tileWidth * tile.tileHeight
    const smoothedZ = new Float32Array(outLen)
    const gradX = new Float32Array(outLen)
    const gradY = new Float32Array(outLen)
    const kappa1 = new Float32Array(outLen)
    const kappa2 = new Float32Array(outLen)

    for (let lr = 0; lr < tile.tileHeight; lr += 1) {
      const pr = localY0 + lr
      for (let lc = 0; lc < tile.tileWidth; lc += 1) {
        const pc = localX0 + lc
        const outIdx = lr * tile.tileWidth + lc
        const zc = activeSmooth[pr * pW + pc]
        const valid = glsl.isValidHeight(zc) as boolean
        smoothedZ[outIdx] = valid ? zc : Number.NEGATIVE_INFINITY
        if (!valid) continue

        const zx = glsl.curvatureGradX(pc, pr, pW, cellSize) as number
        const zy = glsl.curvatureGradY(pc, pr, pH, cellSize) as number
        const zxx = glsl.curvatureZxx(pc, pr, pW, cellSize) as number
        const zyy = glsl.curvatureZyy(pc, pr, pH, cellSize) as number
        const zxy = glsl.curvatureZxy(pc, pr, pW, pH, cellSize) as number
        const H = glsl.curvatureMeanH(zx, zy, zxx, zxy, zyy) as number
        const K = glsl.curvatureGaussianK(zx, zy, zxx, zxy, zyy) as number
        gradX[outIdx] = zx
        gradY[outIdx] = zy
        kappa1[outIdx] = glsl.curvatureKappa1(H, K) as number
        kappa2[outIdx] = glsl.curvatureKappa2(H, K) as number
      }
    }

    return {
      x0: tile.x0,
      y0: tile.y0,
      tileWidth: tile.tileWidth,
      tileHeight: tile.tileHeight,
      smoothedZ,
      gradX,
      gradY,
      kappa1,
      kappa2,
    }
  }
}

{
  const width = 96
  const height = 96
  const cellSize = 0.1
  const rTip = 2.0
  const data = new Float32Array(width * height)
  for (let r = 0; r < height; r += 1) {
    const y = (r - height * 0.5) * cellSize
    for (let c = 0; c < width; c += 1) {
      const x = (c - width * 0.5) * cellSize
      // Non-flat curved surface crossing every T = 32 tile boundary with steep slope & curvature.
      const dome = 5.0 * Math.exp(-(x * x + y * y) / 14)
      const wave = 1.2 * Math.sin(0.9 * x + 0.5 * y)
      data[r * width + c] = Math.fround(3.0 + dome + wave)
    }
  }
  const grid = { data, width, height, cellSize }
  const cpuRef = buildSurfaceCurvatureField(grid, rTip)
  const evaluator = makeGlslScalarTileEvaluator()

  // T = 32 with full H_curv halo -> < 1e-5 parity everywhere, including tile seams.
  const tiled = runCurvatureShaderTiled(grid, rTip, {
    tileSize: 32,
    tileEvaluator: evaluator,
  })
  assert.equal(tiled.backend, 'injected-evaluator')
  assert.equal(tiled.tileCount, 9)
  assert.ok(tiled.haloUsed >= 4)

  let maxSmoothDiff = 0
  let maxGradDiff = 0
  let maxKappaDiff = 0
  for (let i = 0; i < data.length; i += 1) {
    maxSmoothDiff = Math.max(maxSmoothDiff, Math.abs(tiled.field.smoothedZ[i] - cpuRef.smoothedZ[i]))
    maxGradDiff = Math.max(
      maxGradDiff,
      Math.abs(tiled.field.gradX[i] - cpuRef.gradX[i]),
      Math.abs(tiled.field.gradY[i] - cpuRef.gradY[i]),
    )
    maxKappaDiff = Math.max(
      maxKappaDiff,
      Math.abs(tiled.field.kappa1[i] - cpuRef.kappa1[i]),
      Math.abs(tiled.field.kappa2[i] - cpuRef.kappa2[i]),
    )
  }
  assert.ok(maxSmoothDiff < 1e-5, `smoothedZ max diff ${maxSmoothDiff} < 1e-5`)
  assert.ok(maxGradDiff < 1e-5, `grad max diff ${maxGradDiff} < 1e-5`)
  assert.ok(maxKappaDiff < 1e-5, `kappa max diff ${maxKappaDiff} < 1e-5`)

  // Also check GLSL directional curvature + adaptive spacing helper parity.
  const glslDirect = compileScalarGlsl(CURVATURE_SCALAR_GLSL, {
    exp: Math.exp,
    readTexHeight: () => 0,
    readTexHoriz: () => 0,
    readTexSmoothed: () => 0,
  })
  const probeIdx = 32 * width + 32
  const zx = cpuRef.gradX[probeIdx]
  const zy = cpuRef.gradY[probeIdx]
  const zxx = (cpuRef.smoothedZ[probeIdx + 1] - 2 * cpuRef.smoothedZ[probeIdx] + cpuRef.smoothedZ[probeIdx - 1]) / (cellSize * cellSize)
  const zyy = (cpuRef.smoothedZ[probeIdx + width] - 2 * cpuRef.smoothedZ[probeIdx] + cpuRef.smoothedZ[probeIdx - width]) / (cellSize * cellSize)
  const zxy = (
    cpuRef.smoothedZ[probeIdx + width + 1]
    - cpuRef.smoothedZ[probeIdx + width - 1]
    - cpuRef.smoothedZ[probeIdx - width + 1]
    + cpuRef.smoothedZ[probeIdx - width - 1]
  ) / (4 * cellSize * cellSize)
  const ux = Math.SQRT1_2
  const uy = Math.SQRT1_2
  const cpuDir = directionalCurvatureAndCosSlope(cpuRef, probeIdx, ux, uy)
  const glslCos = glslDirect.curvatureCosThetaPerp(zx, zy, ux, uy) as number
  const glslKappa = glslDirect.curvatureKappaPerp(zx, zy, zxx, zxy, zyy, ux, uy) as number
  assert.ok(Math.abs(glslCos - cpuDir.cosThetaPerp) < 1e-6)
  assert.ok(Math.abs(glslKappa - cpuDir.kappaPerp) < 1e-6)
  const bounds = { sFlat: 0.5, sMin: 0.2, sMax: 1.8 }
  const cpuSpacing = adaptiveScallopSpacing(0.02, rTip, cpuDir.cosThetaPerp, cpuDir.kappaPerp, bounds)
  const glslSpacing = glslDirect.curvatureAdaptiveSpacing(0.02, rTip, glslCos, glslKappa, bounds.sMin, bounds.sMax) as number
  assert.ok(Math.abs(glslSpacing - cpuSpacing) < 1e-6)

  // ── 4. Forced-seam mutation check: H_curv = 0 MUST fail T = 32 parity ──
  const zeroHalo = runCurvatureShaderTiled(grid, rTip, {
    tileSize: 32,
    haloOverride: 0,
    tileEvaluator: evaluator,
  })
  assert.equal(zeroHalo.haloUsed, 0)
  let maxSeamKappaErr = 0
  for (let r = 0; r < height; r += 1) {
    for (let c = 0; c < width; c += 1) {
      const nearSeam = c === 31 || c === 32 || c === 63 || c === 64 || r === 31 || r === 32 || r === 63 || r === 64
      if (!nearSeam) continue
      const idx = r * width + c
      maxSeamKappaErr = Math.max(
        maxSeamKappaErr,
        Math.abs(zeroHalo.field.kappa1[idx] - cpuRef.kappa1[idx]),
        Math.abs(zeroHalo.field.kappa2[idx] - cpuRef.kappa2[idx]),
      )
    }
  }
  assert.ok(
    maxSeamKappaErr > 0.05,
    `H_curv=0 mutation must fail seam parity across T=32 boundaries (got ${maxSeamKappaErr})`,
  )

  // Also verify cpu-fallback path in Node matches cpuRef cleanly.
  const cpuFallback = runCurvatureShaderTiled(grid, rTip, { tileSize: 32 })
  assert.equal(cpuFallback.backend, 'cpu-fallback')
  assert.deepEqual(cpuFallback.field.kappa1, cpuRef.kappa1)
  console.log(
    `T=32 GLSL parity: maxKappaDiff=${maxKappaDiff.toExponential(2)} (<1e-5); `
    + `H_curv=0 forced seam error=${maxSeamKappaErr.toFixed(4)} (mutation killed)`,
  )
}
