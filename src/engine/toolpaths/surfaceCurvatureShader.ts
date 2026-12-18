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
 * Feature-probed `OffscreenCanvas` WebGL2 tiled curvature & halo stitcher
 * (Contract 02 §2).
 *
 * - Zero `document.createElement`, zero `SharedArrayBuffer`.
 * - Probes `OffscreenCanvas`, `webgl2`, `EXT_color_buffer_float`, and
 *   `MAX_TEXTURE_SIZE >= 2048`.
 * - Processes `T x T` interior tiles (`T = 512` default) with an exact
 *   `H_curv = ceil(3 * sigmaCells) + 1` halo apron and reads back strictly the
 *   interior `T x T` window for zero-seam stitching.
 * - Keeps core curvature math in `CURVATURE_SCALAR_GLSL` within the scalar
 *   subset verified by `glslScalar.testSupport.ts`.
 */

import {
  assembleSurfaceCurvatureFieldFromTiles,
  computeCurvatureSigmaCells,
  computeSurfaceCurvatureTile,
  curvatureHaloCells,
} from './surfaceCurvatureField'
import type { CurvatureTileResult, SurfaceCurvatureField, SurfaceTileBounds } from './surfaceCurvatureField'
import { partitionSurfaceTiles } from './surfaceComputeProtocol'

export const DEFAULT_SHADER_TILE_SIZE = 512
export const MIN_WEBGL2_TEXTURE_SIZE = 2048
export const SHADER_EMPTY_CELL_SENTINEL = -1e38

const SOFTWARE_RENDERER_RE =
  /swiftshader|llvmpipe|microsoft basic render driver|basic render driver|software rasterizer|softpipe/i

export interface WebGL2ProbeResult {
  readonly available: boolean
  readonly maxTextureSize: number
  readonly reason?: string
}

export interface OffscreenCanvasLike {
  width: number
  height: number
  getContext(contextId: 'webgl2', options?: WebGLContextAttributes): WebGL2RenderingContext | null
}

function isSoftwareWebGLRenderer(gl: WebGL2RenderingContext): boolean {
  if (typeof globalThis === 'object' && (globalThis as Record<string, unknown>).__pcForceGpuCompute === true) {
    return false
  }
  const debugInfo = gl.getExtension('WEBGL_debug_renderer_info') as
    | { readonly UNMASKED_RENDERER_WEBGL: number }
    | null
  if (!debugInfo) return false
  const renderer = gl.getParameter(debugInfo.UNMASKED_RENDERER_WEBGL)
  return typeof renderer === 'string' && SOFTWARE_RENDERER_RE.test(renderer)
}

function loseWebGLContext(gl: WebGL2RenderingContext | null): void {
  if (!gl) return
  try {
    const ext = gl.getExtension('WEBGL_lose_context') as { loseContext?: () => void } | null
    ext?.loseContext?.()
  } catch {
    // Best-effort context release against #683 browser limits.
  }
}

/**
 * Probe `OffscreenCanvas` WebGL2 floating-point FBO support without touching
 * `document.createElement`.
 */
export function probeSurfaceWebGL2Capabilities(
  createCanvas?: (width: number, height: number) => OffscreenCanvasLike,
): WebGL2ProbeResult {
  let canvas: OffscreenCanvasLike
  try {
    if (createCanvas !== undefined) {
      canvas = createCanvas(1, 1)
    } else {
      if (typeof OffscreenCanvas === 'undefined') {
        return { available: false, maxTextureSize: 0, reason: 'OffscreenCanvas unavailable' }
      }
      canvas = new OffscreenCanvas(1, 1) as unknown as OffscreenCanvasLike
    }
  } catch (error) {
    return {
      available: false,
      maxTextureSize: 0,
      reason: error instanceof Error ? error.message : String(error),
    }
  }

  const gl = canvas.getContext('webgl2', { powerPreference: 'high-performance' })
  if (gl === null) {
    return { available: false, maxTextureSize: 0, reason: 'webgl2 context unavailable' }
  }
  try {
    if (isSoftwareWebGLRenderer(gl)) {
      return { available: false, maxTextureSize: 0, reason: 'software WebGL2 renderer skipped' }
    }
    const floatExt = gl.getExtension('EXT_color_buffer_float')
    if (floatExt === null) {
      return { available: false, maxTextureSize: 0, reason: 'EXT_color_buffer_float unsupported' }
    }
    const maxTex = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE))
    if (!Number.isFinite(maxTex) || maxTex < MIN_WEBGL2_TEXTURE_SIZE) {
      return {
        available: false,
        maxTextureSize: Number.isFinite(maxTex) ? maxTex : 0,
        reason: `MAX_TEXTURE_SIZE ${maxTex} < ${MIN_WEBGL2_TEXTURE_SIZE}`,
      }
    }
    return { available: true, maxTextureSize: maxTex }
  } finally {
    loseWebGLContext(gl)
  }
}

/**
 * Scalar GLSL functions shared identically between the WebGL2 `#version 300 es`
 * tile shaders and headless Node `compileScalarGlsl` parity tests.
 *
 * Strictly uses `float`/`bool`/`int` scalar operations and callbacks
 * (`readTexHeight`, `readTexHoriz`, `readTexSmoothed`).
 */
export const CURVATURE_SCALAR_GLSL = `
bool isValidHeight(float z) {
  return z > -1e30 && z < 1e30;
}

float curvatureBlurHoriz(int pc, int pr, int pW, int radius, float sigma) {
  float center = readTexHeight(pc, pr);
  if (!isValidHeight(center)) return -1e38;
  float sum = 0.0;
  float wSum = 0.0;
  float invTwoSigmaSq = 0.5 / (sigma * sigma);
  for (int k = -12; k <= 12; k += 1) {
    if (k < -radius || k > radius) continue;
    int tc = pc + k;
    if (tc < 0) tc = 0;
    if (tc >= pW) tc = pW - 1;
    float v = readTexHeight(tc, pr);
    if (!isValidHeight(v)) continue;
    float fk = float(k);
    float w = exp(-(fk * fk) * invTwoSigmaSq);
    sum += w * v;
    wSum += w;
  }
  return wSum > 0.0 ? sum / wSum : -1e38;
}

float curvatureBlurVert(int pc, int pr, int pH, int radius, float sigma) {
  float center = readTexHoriz(pc, pr);
  if (!isValidHeight(center)) return -1e38;
  float sum = 0.0;
  float wSum = 0.0;
  float invTwoSigmaSq = 0.5 / (sigma * sigma);
  for (int k = -12; k <= 12; k += 1) {
    if (k < -radius || k > radius) continue;
    int tr = pr + k;
    if (tr < 0) tr = 0;
    if (tr >= pH) tr = pH - 1;
    float v = readTexHoriz(pc, tr);
    if (!isValidHeight(v)) continue;
    float fk = float(k);
    float w = exp(-(fk * fk) * invTwoSigmaSq);
    sum += w * v;
    wSum += w;
  }
  return wSum > 0.0 ? sum / wSum : -1e38;
}

float curvatureGradX(int pc, int pr, int pW, float cellSize) {
  float zc = readTexSmoothed(pc, pr);
  if (!isValidHeight(zc)) return 0.0;
  float zL = pc > 0 ? readTexSmoothed(pc - 1, pr) : -1e38;
  float zR = pc + 1 < pW ? readTexSmoothed(pc + 1, pr) : -1e38;
  bool hasL = isValidHeight(zL);
  bool hasR = isValidHeight(zR);
  if (hasL && hasR) return (zR - zL) / (2.0 * cellSize);
  if (hasR) return (zR - zc) / cellSize;
  if (hasL) return (zc - zL) / cellSize;
  return 0.0;
}

float curvatureGradY(int pc, int pr, int pH, float cellSize) {
  float zc = readTexSmoothed(pc, pr);
  if (!isValidHeight(zc)) return 0.0;
  float zU = pr > 0 ? readTexSmoothed(pc, pr - 1) : -1e38;
  float zD = pr + 1 < pH ? readTexSmoothed(pc, pr + 1) : -1e38;
  bool hasU = isValidHeight(zU);
  bool hasD = isValidHeight(zD);
  if (hasU && hasD) return (zD - zU) / (2.0 * cellSize);
  if (hasD) return (zD - zc) / cellSize;
  if (hasU) return (zc - zU) / cellSize;
  return 0.0;
}

float curvatureZxx(int pc, int pr, int pW, float cellSize) {
  float zc = readTexSmoothed(pc, pr);
  if (!isValidHeight(zc)) return 0.0;
  float zL = pc > 0 ? readTexSmoothed(pc - 1, pr) : -1e38;
  float zR = pc + 1 < pW ? readTexSmoothed(pc + 1, pr) : -1e38;
  if (!isValidHeight(zL) || !isValidHeight(zR)) return 0.0;
  return (zR - 2.0 * zc + zL) / (cellSize * cellSize);
}

float curvatureZyy(int pc, int pr, int pH, float cellSize) {
  float zc = readTexSmoothed(pc, pr);
  if (!isValidHeight(zc)) return 0.0;
  float zU = pr > 0 ? readTexSmoothed(pc, pr - 1) : -1e38;
  float zD = pr + 1 < pH ? readTexSmoothed(pc, pr + 1) : -1e38;
  if (!isValidHeight(zU) || !isValidHeight(zD)) return 0.0;
  return (zD - 2.0 * zc + zU) / (cellSize * cellSize);
}

float curvatureZxy(int pc, int pr, int pW, int pH, float cellSize) {
  if (pc <= 0 || pc + 1 >= pW || pr <= 0 || pr + 1 >= pH) return 0.0;
  float zUL = readTexSmoothed(pc - 1, pr - 1);
  float zUR = readTexSmoothed(pc + 1, pr - 1);
  float zDL = readTexSmoothed(pc - 1, pr + 1);
  float zDR = readTexSmoothed(pc + 1, pr + 1);
  if (!isValidHeight(zUL) || !isValidHeight(zUR) || !isValidHeight(zDL) || !isValidHeight(zDR)) return 0.0;
  return (zDR - zDL - zUR + zUL) / (4.0 * cellSize * cellSize);
}

float curvatureMeanH(float zx, float zy, float zxx, float zxy, float zyy) {
  float w2 = 1.0 + zx * zx + zy * zy;
  float w = sqrt(w2);
  return -((1.0 + zx * zx) * zyy - 2.0 * zx * zy * zxy + (1.0 + zy * zy) * zxx) / (2.0 * w2 * w);
}

float curvatureGaussianK(float zx, float zy, float zxx, float zxy, float zyy) {
  float w2 = 1.0 + zx * zx + zy * zy;
  return (zxx * zyy - zxy * zxy) / (w2 * w2);
}

float curvatureKappa1(float H, float K) {
  float disc = sqrt(max(0.0, H * H - K));
  return H + disc;
}

float curvatureKappa2(float H, float K) {
  float disc = sqrt(max(0.0, H * H - K));
  return H - disc;
}

float curvatureKappaPerp(float zx, float zy, float zxx, float zxy, float zyy, float ux, float uy) {
  float zu = zx * ux + zy * uy;
  float denom = 1.0 + zu * zu;
  float zuu = zxx * ux * ux + 2.0 * zxy * ux * uy + zyy * uy * uy;
  return -zuu / (denom * sqrt(denom));
}

float curvatureCosThetaPerp(float zx, float zy, float ux, float uy) {
  float zu = zx * ux + zy * uy;
  return 1.0 / sqrt(1.0 + zu * zu);
}

float curvatureAdaptiveSpacing(float hTarget, float rTip, float cosThetaPerp, float kappaPerp, float sMin, float sMax) {
  float invReff = 1.0 / rTip + kappaPerp;
  float rEff = invReff <= 1.0 / (6.0 * rTip) ? 6.0 * rTip : max(0.1 * rTip, 1.0 / invReff);
  float hc = min(hTarget, 0.95 * rEff);
  float s3d = 2.0 * sqrt(max(0.0, 2.0 * rEff * hc - hc * hc));
  return clamp(s3d * clamp(cosThetaPerp, 0.0, 1.0), sMin, sMax);
}
`

const FULLSCREEN_QUAD_VERTEX_SHADER = `#version 300 es
precision highp float;
const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
void main() {
  gl_Position = vec4(POS[gl_VertexID], 0.0, 1.0);
}
`

export function buildHorizBlurFragmentShader(): string {
  return `#version 300 es
precision highp float;
uniform sampler2D uHeightTex;
uniform int uWidth;
uniform int uRadius;
uniform float uSigma;
out vec4 outColor;
float readTexHeight(int c, int r) { return texelFetch(uHeightTex, ivec2(c, r), 0).r; }
float readTexHoriz(int c, int r) { return 0.0; }
float readTexSmoothed(int c, int r) { return 0.0; }
${CURVATURE_SCALAR_GLSL}
void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  float h = curvatureBlurHoriz(coord.x, coord.y, uWidth, uRadius, uSigma);
  outColor = vec4(h, 0.0, 0.0, 1.0);
}
`
}

export function buildVertBlurFragmentShader(): string {
  return `#version 300 es
precision highp float;
uniform sampler2D uHorizTex;
uniform int uHeight;
uniform int uRadius;
uniform float uSigma;
out vec4 outColor;
float readTexHeight(int c, int r) { return 0.0; }
float readTexHoriz(int c, int r) { return texelFetch(uHorizTex, ivec2(c, r), 0).r; }
float readTexSmoothed(int c, int r) { return 0.0; }
${CURVATURE_SCALAR_GLSL}
void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  float s = curvatureBlurVert(coord.x, coord.y, uHeight, uRadius, uSigma);
  outColor = vec4(s, 0.0, 0.0, 1.0);
}
`
}

export function buildCurvatureFragmentShader(): string {
  return `#version 300 es
precision highp float;
uniform sampler2D uSmoothTex;
uniform int uWidth;
uniform int uHeight;
uniform float uCellSize;
out vec4 outColor;
float readTexHeight(int c, int r) { return 0.0; }
float readTexHoriz(int c, int r) { return 0.0; }
float readTexSmoothed(int c, int r) { return texelFetch(uSmoothTex, ivec2(c, r), 0).r; }
${CURVATURE_SCALAR_GLSL}
void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  float zc = readTexSmoothed(coord.x, coord.y);
  if (!isValidHeight(zc)) {
    outColor = vec4(0.0, 0.0, 0.0, 0.0);
    return;
  }
  float zx = curvatureGradX(coord.x, coord.y, uWidth, uCellSize);
  float zy = curvatureGradY(coord.x, coord.y, uHeight, uCellSize);
  float zxx = curvatureZxx(coord.x, coord.y, uWidth, uCellSize);
  float zyy = curvatureZyy(coord.x, coord.y, uHeight, uCellSize);
  float zxy = curvatureZxy(coord.x, coord.y, uWidth, uHeight, uCellSize);
  float H = curvatureMeanH(zx, zy, zxx, zxy, zyy);
  float K = curvatureGaussianK(zx, zy, zxx, zxy, zyy);
  outColor = vec4(zx, zy, curvatureKappa1(H, K), curvatureKappa2(H, K));
}
`
}

export interface PaddedCurvatureTile {
  readonly tile: SurfaceTileBounds
  readonly halo: number
  readonly pX0: number
  readonly pY0: number
  readonly pW: number
  readonly pH: number
  readonly localX0: number
  readonly localY0: number
  readonly paddedData: Float32Array
}

/**
 * Extract the `(tileWidth + 2*halo) x (tileHeight + 2*halo)` padded input
 * patch clamped to grid bounds, mapping non-finite cells to `-1e38`.
 */
export function extractPaddedCurvatureTile(
  grid: { data: Float32Array; width: number; height: number },
  tile: SurfaceTileBounds,
  halo: number,
): PaddedCurvatureTile {
  const safeHalo = Math.max(0, Math.floor(halo))
  const pX0 = Math.max(0, tile.x0 - safeHalo)
  const pY0 = Math.max(0, tile.y0 - safeHalo)
  const pX1 = Math.min(grid.width, tile.x0 + tile.tileWidth + safeHalo)
  const pY1 = Math.min(grid.height, tile.y0 + tile.tileHeight + safeHalo)
  const pW = Math.max(0, pX1 - pX0)
  const pH = Math.max(0, pY1 - pY0)
  const paddedData = new Float32Array(pW * pH)

  for (let pr = 0; pr < pH; pr += 1) {
    const srcRow = (pY0 + pr) * grid.width + pX0
    const dstRow = pr * pW
    for (let pc = 0; pc < pW; pc += 1) {
      const z = grid.data[srcRow + pc]
      paddedData[dstRow + pc] = Number.isFinite(z) && Math.abs(z) < 1e30 ? z : SHADER_EMPTY_CELL_SENTINEL
    }
  }

  return {
    tile,
    halo: safeHalo,
    pX0,
    pY0,
    pW,
    pH,
    localX0: tile.x0 - pX0,
    localY0: tile.y0 - pY0,
    paddedData,
  }
}

export type PaddedTileEvaluator = (
  patch: PaddedCurvatureTile,
  sigmaCells: number,
  blurRadius: number,
  cellSize: number,
) => CurvatureTileResult

function compileProgram(
  gl: WebGL2RenderingContext,
  vertexSrc: string,
  fragmentSrc: string,
): WebGLProgram {
  const vs = gl.createShader(gl.VERTEX_SHADER)
  const fs = gl.createShader(gl.FRAGMENT_SHADER)
  if (!vs || !fs) throw new Error('Failed to create WebGL2 shader')
  gl.shaderSource(vs, vertexSrc)
  gl.compileShader(vs)
  if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
    throw new Error(`Vertex shader compile error: ${gl.getShaderInfoLog(vs) ?? 'unknown'}`)
  }
  gl.shaderSource(fs, fragmentSrc)
  gl.compileShader(fs)
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
    throw new Error(`Fragment shader compile error: ${gl.getShaderInfoLog(fs) ?? 'unknown'}`)
  }
  const program = gl.createProgram()
  if (!program) throw new Error('Failed to create WebGL2 program')
  gl.attachShader(program, vs)
  gl.attachShader(program, fs)
  gl.linkProgram(program)
  gl.deleteShader(vs)
  gl.deleteShader(fs)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(`Shader link error: ${gl.getProgramInfoLog(program) ?? 'unknown'}`)
  }
  return program
}

function createFloatTexture(
  gl: WebGL2RenderingContext,
  width: number,
  height: number,
  data: Float32Array | null,
  rgba = false,
): WebGLTexture {
  const tex = gl.createTexture()
  if (!tex) throw new Error('Failed to create WebGL2 texture')
  gl.bindTexture(gl.TEXTURE_2D, tex)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
  const internalFormat = rgba ? gl.RGBA32F : gl.R32F
  const format = rgba ? gl.RGBA : gl.RED
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, width, height, 0, format, gl.FLOAT, data)
  return tex
}

function runWebGL2PaddedTile(
  gl: WebGL2RenderingContext,
  programs: { horiz: WebGLProgram; vert: WebGLProgram; curv: WebGLProgram },
  patch: PaddedCurvatureTile,
  sigmaCells: number,
  blurRadius: number,
  cellSize: number,
): CurvatureTileResult {
  const { tile, pW, pH, localX0, localY0, paddedData } = patch
  const inputTex = createFloatTexture(gl, pW, pH, paddedData, false)
  const horizTex = createFloatTexture(gl, pW, pH, null, false)
  const smoothTex = createFloatTexture(gl, pW, pH, null, false)
  const curvTex = createFloatTexture(gl, pW, pH, null, true)
  const fbo = gl.createFramebuffer()
  if (!fbo) throw new Error('Failed to create WebGL2 framebuffer')

  try {
    gl.viewport(0, 0, pW, pH)
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)

    // Pass 1: Horizontal Gaussian blur.
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, horizTex, 0)
    gl.useProgram(programs.horiz)
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, inputTex)
    gl.uniform1i(gl.getUniformLocation(programs.horiz, 'uHeightTex'), 0)
    gl.uniform1i(gl.getUniformLocation(programs.horiz, 'uWidth'), pW)
    gl.uniform1i(gl.getUniformLocation(programs.horiz, 'uRadius'), blurRadius)
    gl.uniform1f(gl.getUniformLocation(programs.horiz, 'uSigma'), sigmaCells)
    gl.drawArrays(gl.TRIANGLES, 0, 3)

    // Pass 2: Vertical Gaussian blur.
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, smoothTex, 0)
    gl.useProgram(programs.vert)
    gl.bindTexture(gl.TEXTURE_2D, horizTex)
    gl.uniform1i(gl.getUniformLocation(programs.vert, 'uHorizTex'), 0)
    gl.uniform1i(gl.getUniformLocation(programs.vert, 'uHeight'), pH)
    gl.uniform1i(gl.getUniformLocation(programs.vert, 'uRadius'), blurRadius)
    gl.uniform1f(gl.getUniformLocation(programs.vert, 'uSigma'), sigmaCells)
    gl.drawArrays(gl.TRIANGLES, 0, 3)

    // Read back strictly the interior T x T window of smoothedZ.
    const smoothRgba = new Float32Array(tile.tileWidth * tile.tileHeight * 4)
    gl.readPixels(localX0, localY0, tile.tileWidth, tile.tileHeight, gl.RGBA, gl.FLOAT, smoothRgba)

    // Pass 3: Gradients & principal curvatures.
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, curvTex, 0)
    gl.useProgram(programs.curv)
    gl.bindTexture(gl.TEXTURE_2D, smoothTex)
    gl.uniform1i(gl.getUniformLocation(programs.curv, 'uSmoothTex'), 0)
    gl.uniform1i(gl.getUniformLocation(programs.curv, 'uWidth'), pW)
    gl.uniform1i(gl.getUniformLocation(programs.curv, 'uHeight'), pH)
    gl.uniform1f(gl.getUniformLocation(programs.curv, 'uCellSize'), cellSize)
    gl.drawArrays(gl.TRIANGLES, 0, 3)

    // Read back strictly the interior T x T window of (gradX, gradY, kappa1, kappa2).
    const curvRgba = new Float32Array(tile.tileWidth * tile.tileHeight * 4)
    gl.readPixels(localX0, localY0, tile.tileWidth, tile.tileHeight, gl.RGBA, gl.FLOAT, curvRgba)

    const outLen = tile.tileWidth * tile.tileHeight
    const smoothedZ = new Float32Array(outLen)
    const gradX = new Float32Array(outLen)
    const gradY = new Float32Array(outLen)
    const kappa1 = new Float32Array(outLen)
    const kappa2 = new Float32Array(outLen)
    for (let i = 0; i < outLen; i += 1) {
      const sz = smoothRgba[i * 4]
      smoothedZ[i] = sz > -1e30 && sz < 1e30 ? sz : Number.NEGATIVE_INFINITY
      gradX[i] = curvRgba[i * 4]
      gradY[i] = curvRgba[i * 4 + 1]
      kappa1[i] = curvRgba[i * 4 + 2]
      kappa2[i] = curvRgba[i * 4 + 3]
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
  } finally {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    gl.deleteFramebuffer(fbo)
    gl.deleteTexture(inputTex)
    gl.deleteTexture(horizTex)
    gl.deleteTexture(smoothTex)
    gl.deleteTexture(curvTex)
  }
}

export interface CurvatureShaderRunOptions {
  readonly tileSize?: number
  readonly haloOverride?: number
  readonly createCanvas?: (width: number, height: number) => OffscreenCanvasLike
  readonly tileEvaluator?: PaddedTileEvaluator
}

export interface CurvatureShaderRunResult {
  readonly field: SurfaceCurvatureField
  readonly backend: 'webgl2' | 'injected-evaluator' | 'cpu-fallback'
  readonly tileCount: number
  readonly haloUsed: number
}

/**
 * Run tiled curvature evaluation with exact `H_curv` halo aprons and strict
 * interior `T x T` readback/stitching. Falls back transparently to CPU when
 * WebGL2 `OffscreenCanvas` is unavailable.
 */
export function runCurvatureShaderTiled(
  grid: { data: Float32Array; width: number; height: number; cellSize: number },
  effectiveTipRadius: number,
  options: CurvatureShaderRunOptions = {},
): CurvatureShaderRunResult {
  const { width, height, cellSize } = grid
  const sigmaCells = computeCurvatureSigmaCells(effectiveTipRadius, cellSize)
  const blurRadius = Math.ceil(3 * sigmaCells)
  const halo = options.haloOverride !== undefined
    ? Math.max(0, Math.floor(options.haloOverride))
    : curvatureHaloCells(sigmaCells)
  const tileSize = Math.max(1, Math.floor(options.tileSize ?? DEFAULT_SHADER_TILE_SIZE))
  const jobs = partitionSurfaceTiles(width, height, tileSize)

  if (options.tileEvaluator !== undefined) {
    const results: CurvatureTileResult[] = []
    for (const job of jobs) {
      const patch = extractPaddedCurvatureTile(grid, job, halo)
      results.push(options.tileEvaluator(patch, sigmaCells, blurRadius, cellSize))
    }
    return {
      field: assembleSurfaceCurvatureFieldFromTiles(width, height, cellSize, sigmaCells, results),
      backend: 'injected-evaluator',
      tileCount: jobs.length,
      haloUsed: halo,
    }
  }

  const probe = probeSurfaceWebGL2Capabilities(options.createCanvas)
  if (probe.available && width > 0 && height > 0) {
    const maxPadded = tileSize + 2 * halo
    if (maxPadded <= probe.maxTextureSize) {
      let gl: WebGL2RenderingContext | null = null
      try {
        const canvas = options.createCanvas !== undefined
          ? options.createCanvas(maxPadded, maxPadded)
          : (new OffscreenCanvas(maxPadded, maxPadded) as unknown as OffscreenCanvasLike)
        gl = canvas.getContext('webgl2', { powerPreference: 'high-performance' })
        if (gl !== null && !isSoftwareWebGLRenderer(gl) && gl.getExtension('EXT_color_buffer_float') !== null) {
          let horiz: WebGLProgram | null = null
          let vert: WebGLProgram | null = null
          let curv: WebGLProgram | null = null
          let vao: WebGLVertexArrayObject | null = null
          try {
            horiz = compileProgram(gl, FULLSCREEN_QUAD_VERTEX_SHADER, buildHorizBlurFragmentShader())
            vert = compileProgram(gl, FULLSCREEN_QUAD_VERTEX_SHADER, buildVertBlurFragmentShader())
            curv = compileProgram(gl, FULLSCREEN_QUAD_VERTEX_SHADER, buildCurvatureFragmentShader())
            const programs = { horiz, vert, curv }
            vao = gl.createVertexArray()
            gl.bindVertexArray(vao)
            const results: CurvatureTileResult[] = []
            for (const job of jobs) {
              const patch = extractPaddedCurvatureTile(grid, job, halo)
              results.push(runWebGL2PaddedTile(gl, programs, patch, sigmaCells, blurRadius, cellSize))
            }
            return {
              field: assembleSurfaceCurvatureFieldFromTiles(width, height, cellSize, sigmaCells, results),
              backend: 'webgl2',
              tileCount: jobs.length,
              haloUsed: halo,
            }
          } finally {
            if (vao) gl.deleteVertexArray(vao)
            if (horiz) gl.deleteProgram(horiz)
            if (vert) gl.deleteProgram(vert)
            if (curv) gl.deleteProgram(curv)
          }
        }
      } catch {
        // Any WebGL2 driver/FBO failure falls through transparently to CPU.
      } finally {
        loseWebGLContext(gl)
      }
    }
  }

  const cpuTiles: CurvatureTileResult[] = jobs.map((job) =>
    computeSurfaceCurvatureTile(grid, effectiveTipRadius, job, halo),
  )
  return {
    field: assembleSurfaceCurvatureFieldFromTiles(width, height, cellSize, sigmaCells, cpuTiles),
    backend: 'cpu-fallback',
    tileCount: jobs.length,
    haloUsed: halo,
  }
}
