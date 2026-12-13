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
 * Seam 5: Ephemeral Single-Lease GPU Context Manager & RAII Resource Scope
 * (`#683` iPad 3-WebGL-context safety, `#786` silent null fallback).
 *
 * - Zero DOM (`document`/`window`/`localStorage`), zero React, zero Three.js.
 * - Enforces a strict single-lease mutex so at most one worker/compute GPU
 *   context exists at any instant across WebGL2 (`OffscreenCanvas`) and WebGPU.
 * - Rejects software rasterizers (`SwiftShader`, `llvmpipe`, `Microsoft Basic
 *   Render Driver`) unless `forceSoftwareGpu` is explicitly set (or the test
 *   override `__pcForceGpuCompute` / `PURECUT_FORCE_GPU_COMPUTE=1` is active).
 * - Unconditionally deletes all tracked WebGL2 resources and calls
 *   `WEBGL_lose_context?.loseContext()` in `finally` on every lease exit.
 */

const SOFTWARE_RENDERER_RE =
  /swiftshader|llvmpipe|microsoft basic render driver|basic render driver|software rasterizer|softpipe/i

export const FORCE_GPU_COMPUTE_GLOBAL_FLAG = '__pcForceGpuCompute'
export const DISABLE_GPU_COMPUTE_GLOBAL_FLAG = '__pcDisableGpuCompute'

export const DEFAULT_MIN_WEBGL2_TEXTURE_SIZE = 1024

export const GPU_BUFFER_USAGE = {
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const

export const GPU_MAP_MODE = {
  READ: 0x0001,
  WRITE: 0x0002,
} as const

export interface GpuComputeTelemetry {
  webgl2Acquires: number
  webgl2Releases: number
  webgpuAcquires: number
  webgpuReleases: number
  softwareRejects: number
  unavailableRejects: number
  gpuHeightMaps: number
  gpuArgmaxGrids: number
  gpuUndercutSlabs: number
}

const telemetry: GpuComputeTelemetry = {
  webgl2Acquires: 0,
  webgl2Releases: 0,
  webgpuAcquires: 0,
  webgpuReleases: 0,
  softwareRejects: 0,
  unavailableRejects: 0,
  gpuHeightMaps: 0,
  gpuArgmaxGrids: 0,
  gpuUndercutSlabs: 0,
}

;(globalThis as Record<string, unknown>).__pcGpuComputeTelemetry = telemetry

export function getGpuComputeTelemetry(): GpuComputeTelemetry {
  return { ...telemetry }
}

export function resetGpuComputeTelemetry(): void {
  telemetry.webgl2Acquires = 0
  telemetry.webgl2Releases = 0
  telemetry.webgpuAcquires = 0
  telemetry.webgpuReleases = 0
  telemetry.softwareRejects = 0
  telemetry.unavailableRejects = 0
  telemetry.gpuHeightMaps = 0
  telemetry.gpuArgmaxGrids = 0
  telemetry.gpuUndercutSlabs = 0
}

export function recordGpuKernelDispatch(kind: 'heightMap' | 'argmax' | 'undercut'): void {
  if (kind === 'heightMap') telemetry.gpuHeightMaps += 1
  else if (kind === 'argmax') telemetry.gpuArgmaxGrids += 1
  else telemetry.gpuUndercutSlabs += 1
  const cb = (globalThis as Record<string, unknown>).__pcOnGpuComputeEvent
  if (typeof cb === 'function') {
    ;(cb as (k: string, snap: GpuComputeTelemetry) => void)(kind, { ...telemetry })
  }
}

export function isSoftwareRendererName(renderer: string | null | undefined): boolean {
  if (!renderer) return false
  return SOFTWARE_RENDERER_RE.test(renderer)
}

export function isGpuComputeForceSoftwareEnabled(explicit?: boolean): boolean {
  if (explicit === true) return true
  const g = globalThis as Record<string, unknown>
  if (g[FORCE_GPU_COMPUTE_GLOBAL_FLAG] === true) return true
  if (typeof process !== 'undefined' && process?.env?.PURECUT_FORCE_GPU_COMPUTE === '1') {
    return true
  }
  return false
}

export function isGpuComputeDisabled(): boolean {
  const g = globalThis as Record<string, unknown>
  return g[DISABLE_GPU_COMPUTE_GLOBAL_FLAG] === true
}

export interface OffscreenCanvasLike {
  width: number
  height: number
  getContext(
    contextId: 'webgl2',
    options?: WebGLContextAttributes,
  ): WebGL2RenderingContext | null
}

export interface BlendMinMaxExtensionLike {
  readonly MIN_EXT: number
  readonly MAX_EXT: number
}

export interface WebglDebugRendererInfoLike {
  readonly UNMASKED_VENDOR_WEBGL: number
  readonly UNMASKED_RENDERER_WEBGL: number
}

export interface WebglLoseContextLike {
  loseContext(): void
}

export interface Webgl2Capabilities {
  readonly available: boolean
  readonly hasFloatColorBuffer: boolean
  readonly hasBlendMinMax: boolean
  readonly hasFloatBlend: boolean
  readonly maxTextureSize: number
  readonly renderer: string | null
  readonly isSoftware: boolean
  readonly reason?: string
}

export interface GpuAdapterInfoLike {
  readonly vendor?: string
  readonly architecture?: string
  readonly device?: string
  readonly description?: string
}

export interface GpuAdapterLimitsLike {
  readonly maxComputeWorkgroupSizeX?: number
  readonly maxComputeWorkgroupSizeY?: number
  readonly maxStorageBufferBindingSize?: number
  readonly maxBufferSize?: number
}

export interface GpuFeatureSetLike {
  has(name: string): boolean
}

export interface GpuBufferLike {
  readonly size: number
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>
  getMappedRange(offset?: number, size?: number): ArrayBuffer
  unmap(): void
  destroy(): void
}

export interface GpuShaderModuleLike {
  readonly label?: string
}

export interface GpuBindGroupLayoutLike {
  readonly label?: string
}

export interface GpuBindGroupLike {
  readonly label?: string
}

export interface GpuComputePipelineLike {
  getBindGroupLayout(index: number): GpuBindGroupLayoutLike
}

export interface GpuComputePassEncoderLike {
  setPipeline(pipeline: GpuComputePipelineLike): void
  setBindGroup(index: number, bindGroup: GpuBindGroupLike): void
  dispatchWorkgroups(x: number, y?: number, z?: number): void
  end(): void
}

export interface GpuCommandEncoderLike {
  beginComputePass(descriptor?: { label?: string }): GpuComputePassEncoderLike
  copyBufferToBuffer(
    source: GpuBufferLike,
    sourceOffset: number,
    destination: GpuBufferLike,
    destinationOffset: number,
    size: number,
  ): void
  finish(): unknown
}

export interface GpuQueueLike {
  writeBuffer(
    buffer: GpuBufferLike,
    bufferOffset: number,
    data: ArrayBufferView | ArrayBuffer,
    dataOffset?: number,
    size?: number,
  ): void
  submit(commandBuffers: readonly unknown[]): void
}

export interface GpuDeviceLike {
  readonly features: GpuFeatureSetLike
  readonly limits: GpuAdapterLimitsLike
  readonly queue: GpuQueueLike
  createShaderModule(descriptor: { code: string; label?: string }): GpuShaderModuleLike
  createComputePipeline(descriptor: {
    layout: 'auto' | unknown
    compute: { module: GpuShaderModuleLike; entryPoint: string }
    label?: string
  }): GpuComputePipelineLike
  createBuffer(descriptor: {
    size: number
    usage: number
    mappedAtCreation?: boolean
    label?: string
  }): GpuBufferLike
  createBindGroup(descriptor: {
    layout: GpuBindGroupLayoutLike
    entries: readonly { binding: number; resource: { buffer: GpuBufferLike } }[]
    label?: string
  }): GpuBindGroupLike
  createCommandEncoder(descriptor?: { label?: string }): GpuCommandEncoderLike
  destroy(): void
}

export interface GpuAdapterLike {
  readonly features: GpuFeatureSetLike
  readonly limits: GpuAdapterLimitsLike
  readonly info?: GpuAdapterInfoLike
  readonly isFallbackAdapter?: boolean
  requestDevice(descriptor?: { requiredFeatures?: readonly string[] }): Promise<GpuDeviceLike | null>
}

export interface GpuProviderLike {
  requestAdapter(options?: { powerPreference?: 'high-performance' | 'low-power' }): Promise<GpuAdapterLike | null>
}

export interface GpuNavigatorLike {
  readonly gpu?: GpuProviderLike
}

export interface WebgpuCapabilities {
  readonly available: boolean
  readonly hasSubgroups: boolean
  readonly maxComputeWorkgroupSizeX: number
  readonly maxComputeWorkgroupSizeY: number
  readonly maxStorageBufferBindingSize: number
  readonly renderer: string | null
  readonly isSoftware: boolean
  readonly reason?: string
}

/**
 * Deterministic RAII tracker for WebGL2 GPU objects allocated during a lease.
 */
export class DisposableGpuScope {
  private readonly textures: WebGLTexture[] = []
  private readonly framebuffers: WebGLFramebuffer[] = []
  private readonly buffers: WebGLBuffer[] = []
  private readonly vertexArrays: WebGLVertexArrayObject[] = []
  private readonly programs: WebGLProgram[] = []
  private readonly shaders: WebGLShader[] = []
  private disposed = false

  trackTexture<T extends WebGLTexture>(tex: T): T {
    this.textures.push(tex)
    return tex
  }

  trackFramebuffer<T extends WebGLFramebuffer>(fbo: T): T {
    this.framebuffers.push(fbo)
    return fbo
  }

  trackBuffer<T extends WebGLBuffer>(buf: T): T {
    this.buffers.push(buf)
    return buf
  }

  trackVertexArray<T extends WebGLVertexArrayObject>(vao: T): T {
    this.vertexArrays.push(vao)
    return vao
  }

  trackProgram<T extends WebGLProgram>(program: T): T {
    this.programs.push(program)
    return program
  }

  trackShader<T extends WebGLShader>(shader: T): T {
    this.shaders.push(shader)
    return shader
  }

  disposeAll(gl: WebGL2RenderingContext, loseContext = true): void {
    if (this.disposed) return
    this.disposed = true
    try {
      try {
        gl.bindFramebuffer?.(gl.FRAMEBUFFER, null)
        gl.bindBuffer?.(gl.ARRAY_BUFFER, null)
        if (typeof gl.ELEMENT_ARRAY_BUFFER === 'number') {
          gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, null)
        }
        gl.bindVertexArray?.(null)
        gl.bindTexture?.(gl.TEXTURE_2D, null)
      } catch {
        // Ignore unbind errors on already-lost contexts.
      }
      for (const vao of this.vertexArrays) {
        try { gl.deleteVertexArray?.(vao) } catch { /* ignore */ }
      }
      for (const fbo of this.framebuffers) {
        try { gl.deleteFramebuffer?.(fbo) } catch { /* ignore */ }
      }
      for (const tex of this.textures) {
        try { gl.deleteTexture?.(tex) } catch { /* ignore */ }
      }
      for (const buf of this.buffers) {
        try { gl.deleteBuffer?.(buf) } catch { /* ignore */ }
      }
      for (const program of this.programs) {
        try { gl.deleteProgram?.(program) } catch { /* ignore */ }
      }
      for (const shader of this.shaders) {
        try { gl.deleteShader?.(shader) } catch { /* ignore */ }
      }
    } finally {
      this.vertexArrays.length = 0
      this.framebuffers.length = 0
      this.textures.length = 0
      this.buffers.length = 0
      this.programs.length = 0
      this.shaders.length = 0
      if (loseContext) {
        try {
          const loseExt = gl.getExtension('WEBGL_lose_context') as WebglLoseContextLike | null
          loseExt?.loseContext()
        } catch {
          // Ignore driver errors during forced teardown.
        }
      }
    }
  }
}

export interface Webgl2Lease {
  readonly kind: 'webgl2'
  readonly gl: WebGL2RenderingContext
  readonly canvas: OffscreenCanvasLike
  readonly capabilities: Webgl2Capabilities
  readonly blendMinMaxExt: BlendMinMaxExtensionLike
  readonly scope: DisposableGpuScope
  release(): void
}

export interface WebgpuLease {
  readonly kind: 'webgpu'
  readonly adapter: GpuAdapterLike
  readonly device: GpuDeviceLike
  readonly capabilities: WebgpuCapabilities
  release(): void
}

export interface Webgl2LeaseOptions {
  readonly width?: number
  readonly height?: number
  readonly minTextureSize?: number
  readonly forceSoftwareGpu?: boolean
  readonly requireBlendMinMax?: boolean
  readonly createCanvas?: (width: number, height: number) => OffscreenCanvasLike
}

export interface WebgpuLeaseOptions {
  readonly forceSoftwareGpu?: boolean
  readonly gpu?: GpuProviderLike
}

// Single-lease mutex across synchronous WebGL2 and asynchronous WebGPU compute.
let activeLeaseLock = false
let asyncLeaseChain: Promise<void> = Promise.resolve()

function createOffscreenCanvasSafe(
  width: number,
  height: number,
  createCanvas?: (w: number, h: number) => OffscreenCanvasLike,
): OffscreenCanvasLike | null {
  try {
    if (createCanvas !== undefined) {
      return createCanvas(width, height)
    }
    if (typeof OffscreenCanvas === 'undefined') {
      return null
    }
    return new OffscreenCanvas(width, height) as unknown as OffscreenCanvasLike
  } catch {
    return null
  }
}

function readRendererString(gl: WebGL2RenderingContext): string | null {
  try {
    const dbg = gl.getExtension('WEBGL_debug_renderer_info') as WebglDebugRendererInfoLike | null
    if (dbg !== null) {
      const unmasked = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)
      if (typeof unmasked === 'string' && unmasked.length > 0) return unmasked
    }
    const base = gl.getParameter(gl.RENDERER)
    return typeof base === 'string' && base.length > 0 ? base : null
  } catch {
    return null
  }
}

function releaseGlSilently(gl: WebGL2RenderingContext): void {
  try {
    const loseExt = gl.getExtension('WEBGL_lose_context') as WebglLoseContextLike | null
    loseExt?.loseContext()
  } catch {
    // Ignore errors during rejected-context cleanup.
  }
}

function inspectWebgl2Context(
  gl: WebGL2RenderingContext,
  options: Webgl2LeaseOptions,
): {
  capabilities: Webgl2Capabilities
  blendMinMaxExt: BlendMinMaxExtensionLike | null
} {
  const minTextureSize = options.minTextureSize ?? DEFAULT_MIN_WEBGL2_TEXTURE_SIZE
  const forceSoftware = isGpuComputeForceSoftwareEnabled(options.forceSoftwareGpu)
  const requireBlend = options.requireBlendMinMax !== false

  const floatExt = gl.getExtension('EXT_color_buffer_float')
  const hasFloatColorBuffer = floatExt !== null
  const rawBlendExt = gl.getExtension('EXT_blend_minmax') as BlendMinMaxExtensionLike | null
  const hasCoreBlendMinMax = typeof gl.MIN === 'number' && typeof gl.MAX === 'number'
  const hasBlendMinMax = rawBlendExt !== null || hasCoreBlendMinMax
  const blendExt: BlendMinMaxExtensionLike | null = rawBlendExt
    ?? (hasCoreBlendMinMax ? { MIN_EXT: gl.MIN, MAX_EXT: gl.MAX } : null)
  const hasFloatBlend = gl.getExtension('EXT_float_blend') !== null

  const rawMaxTex = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE))
  const maxTextureSize = Number.isFinite(rawMaxTex) ? rawMaxTex : 0
  const renderer = readRendererString(gl)
  const isSoftware = isSoftwareRendererName(renderer)

  if (!hasFloatColorBuffer) {
    return {
      capabilities: {
        available: false,
        hasFloatColorBuffer,
        hasBlendMinMax,
        hasFloatBlend,
        maxTextureSize,
        renderer,
        isSoftware,
        reason: 'EXT_color_buffer_float unsupported',
      },
      blendMinMaxExt: blendExt,
    }
  }
  if (requireBlend && !hasBlendMinMax) {
    return {
      capabilities: {
        available: false,
        hasFloatColorBuffer,
        hasBlendMinMax,
        hasFloatBlend,
        maxTextureSize,
        renderer,
        isSoftware,
        reason: 'EXT_blend_minmax unsupported',
      },
      blendMinMaxExt: null,
    }
  }
  if (maxTextureSize < minTextureSize) {
    return {
      capabilities: {
        available: false,
        hasFloatColorBuffer,
        hasBlendMinMax,
        hasFloatBlend,
        maxTextureSize,
        renderer,
        isSoftware,
        reason: `MAX_TEXTURE_SIZE ${maxTextureSize} < ${minTextureSize}`,
      },
      blendMinMaxExt: blendExt,
    }
  }
  if (isSoftware && !forceSoftware) {
    telemetry.softwareRejects += 1
    return {
      capabilities: {
        available: false,
        hasFloatColorBuffer,
        hasBlendMinMax,
        hasFloatBlend,
        maxTextureSize,
        renderer,
        isSoftware,
        reason: `Software renderer rejected (${renderer ?? 'unknown'})`,
      },
      blendMinMaxExt: blendExt,
    }
  }

  return {
    capabilities: {
      available: true,
      hasFloatColorBuffer,
      hasBlendMinMax,
      hasFloatBlend,
      maxTextureSize,
      renderer,
      isSoftware,
    },
    blendMinMaxExt: blendExt,
  }
}

/**
 * Probe `OffscreenCanvas` WebGL2 compute support and immediately lose the probe
 * context (`#683` safe). Never throws.
 */
export function probeWebgl2GpuCapabilities(
  options: Webgl2LeaseOptions = {},
): Webgl2Capabilities {
  if (isGpuComputeDisabled()) {
    return {
      available: false,
      hasFloatColorBuffer: false,
      hasBlendMinMax: false,
      hasFloatBlend: false,
      maxTextureSize: 0,
      renderer: null,
      isSoftware: false,
      reason: 'GPU compute disabled by global flag',
    }
  }
  const canvas = createOffscreenCanvasSafe(1, 1, options.createCanvas)
  if (canvas === null) {
    return {
      available: false,
      hasFloatColorBuffer: false,
      hasBlendMinMax: false,
      hasFloatBlend: false,
      maxTextureSize: 0,
      renderer: null,
      isSoftware: false,
      reason: 'OffscreenCanvas unavailable',
    }
  }
  const forceSoftware = isGpuComputeForceSoftwareEnabled(options.forceSoftwareGpu)
  let gl: WebGL2RenderingContext | null = null
  try {
    gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
      failIfMajorPerformanceCaveat: !forceSoftware,
    })
  } catch {
    gl = null
  }
  if (gl === null) {
    return {
      available: false,
      hasFloatColorBuffer: false,
      hasBlendMinMax: false,
      hasFloatBlend: false,
      maxTextureSize: 0,
      renderer: null,
      isSoftware: false,
      reason: 'webgl2 context unavailable',
    }
  }
  try {
    return inspectWebgl2Context(gl, options).capabilities
  } finally {
    releaseGlSilently(gl)
  }
}

export interface Webgl2GpuBatchScope {
  readonly active: boolean
  readonly lease: Webgl2Lease | null
  getOrCreateProgram(key: string, create: (lease: Webgl2Lease) => WebGLProgram): WebGLProgram | null
  runWithLease<T>(options: Webgl2LeaseOptions, fn: (lease: Webgl2Lease) => T): T | null
}

function acquireWebgl2Lease(options: Webgl2LeaseOptions): Webgl2Lease | null {
  if (isGpuComputeDisabled() || activeLeaseLock) {
    telemetry.unavailableRejects += 1
    return null
  }
  const width = Math.max(1, Math.floor(options.width ?? 1))
  const height = Math.max(1, Math.floor(options.height ?? 1))
  const canvas = createOffscreenCanvasSafe(width, height, options.createCanvas)
  if (canvas === null) {
    telemetry.unavailableRejects += 1
    return null
  }

  const forceSoftware = isGpuComputeForceSoftwareEnabled(options.forceSoftwareGpu)
  let gl: WebGL2RenderingContext | null = null
  try {
    gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
      failIfMajorPerformanceCaveat: !forceSoftware,
    })
  } catch {
    gl = null
  }
  if (gl === null) {
    telemetry.unavailableRejects += 1
    return null
  }

  const inspected = inspectWebgl2Context(gl, options)
  if (!inspected.capabilities.available) {
    telemetry.unavailableRejects += 1
    releaseGlSilently(gl)
    return null
  }

  const blendMinMaxExt: BlendMinMaxExtensionLike = inspected.blendMinMaxExt ?? {
    MIN_EXT: 0x8007,
    MAX_EXT: 0x8008,
  }
  const scope = new DisposableGpuScope()
  activeLeaseLock = true
  telemetry.webgl2Acquires += 1
  let released = false
  const lease: Webgl2Lease = {
    kind: 'webgl2',
    gl,
    canvas,
    capabilities: inspected.capabilities,
    blendMinMaxExt,
    scope,
    release: () => {
      if (released) return
      released = true
      try {
        scope.disposeAll(gl, true)
      } finally {
        activeLeaseLock = false
        telemetry.webgl2Releases += 1
      }
    },
  }
  return lease
}

/**
 * Acquire an exclusive synchronous `OffscreenCanvas` WebGL2 compute lease,
 * invoke `fn`, and unconditionally release all tracked GPU objects and call
 * `WEBGL_lose_context.loseContext()` in `finally`.
 *
 * Returns `null` cleanly (never throws) when `OffscreenCanvas` or WebGL2 is
 * unavailable, capabilities are insufficient, a software rasterizer is
 * rejected, or another GPU lease is already active. Errors thrown by `fn`
 * propagate after deterministic `finally` cleanup.
 */
export function withWebgl2GpuLease<T>(
  options: Webgl2LeaseOptions,
  fn: (lease: Webgl2Lease) => T,
): T | null {
  const lease = acquireWebgl2Lease(options)
  if (lease === null) return null
  try {
    return fn(lease)
  } finally {
    lease.release()
  }
}

/**
 * Execute `fn` within an RAII batch scope that holds at most ONE exclusive
 * `OffscreenCanvas` WebGL2 lease across a sequence of compute calls (e.g.
 * HeightMap + Argmax or multi-slab), caching compiled `WebGLProgram`s on that
 * single lease and unconditionally releasing all tracked GPU objects plus
 * `WEBGL_lose_context.loseContext()` on exit (`finally`).
 */
export function withWebgl2GpuBatchScope<T>(fn: (batch: Webgl2GpuBatchScope) => T): T
export function withWebgl2GpuBatchScope<T>(
  options: Webgl2LeaseOptions,
  fn: (batch: Webgl2GpuBatchScope) => T,
): T
export function withWebgl2GpuBatchScope<T>(
  optionsOrFn: Webgl2LeaseOptions | ((batch: Webgl2GpuBatchScope) => T),
  maybeFn?: (batch: Webgl2GpuBatchScope) => T,
): T {
  const baseOptions: Webgl2LeaseOptions = typeof optionsOrFn === 'function' ? {} : optionsOrFn
  const fn = typeof optionsOrFn === 'function' ? optionsOrFn : maybeFn!

  const state: { lease: Webgl2Lease | null; disposed: boolean } = {
    lease: null,
    disposed: false,
  }
  const programCache = new Map<string, WebGLProgram>()

  const batch: Webgl2GpuBatchScope = {
    get active() {
      return !state.disposed
    },
    get lease() {
      return state.lease
    },
    getOrCreateProgram(key: string, create: (lease: Webgl2Lease) => WebGLProgram): WebGLProgram | null {
      if (state.disposed || state.lease === null) return null
      const cached = programCache.get(key)
      if (cached !== undefined) return cached
      const created = create(state.lease)
      programCache.set(key, created)
      return created
    },
    runWithLease<R>(kernelOptions: Webgl2LeaseOptions, kernelFn: (lease: Webgl2Lease) => R): R | null {
      if (state.disposed) {
        telemetry.unavailableRejects += 1
        return null
      }
      if (state.lease === null) {
        const merged: Webgl2LeaseOptions = {
          width: kernelOptions.width ?? baseOptions.width,
          height: kernelOptions.height ?? baseOptions.height,
          minTextureSize: kernelOptions.minTextureSize ?? baseOptions.minTextureSize,
          forceSoftwareGpu: kernelOptions.forceSoftwareGpu ?? baseOptions.forceSoftwareGpu,
          requireBlendMinMax: kernelOptions.requireBlendMinMax ?? baseOptions.requireBlendMinMax,
          createCanvas: kernelOptions.createCanvas ?? baseOptions.createCanvas,
        }
        state.lease = acquireWebgl2Lease(merged)
        if (state.lease === null) return null
      } else {
        if (isGpuComputeDisabled()) {
          telemetry.unavailableRejects += 1
          return null
        }
        if (
          state.lease.capabilities.isSoftware
          && !isGpuComputeForceSoftwareEnabled(kernelOptions.forceSoftwareGpu ?? baseOptions.forceSoftwareGpu)
        ) {
          telemetry.softwareRejects += 1
          return null
        }
        const requireBlend = (kernelOptions.requireBlendMinMax ?? baseOptions.requireBlendMinMax) !== false
        if (requireBlend && !state.lease.capabilities.hasBlendMinMax) {
          telemetry.unavailableRejects += 1
          return null
        }
        const minTex = kernelOptions.minTextureSize ?? baseOptions.minTextureSize ?? DEFAULT_MIN_WEBGL2_TEXTURE_SIZE
        if (state.lease.capabilities.maxTextureSize < minTex) {
          telemetry.unavailableRejects += 1
          return null
        }
      }
      return kernelFn(state.lease)
    },
  }

  try {
    return fn(batch)
  } finally {
    state.disposed = true
    programCache.clear()
    if (state.lease !== null) {
      const leaseToRelease = state.lease
      state.lease = null
      leaseToRelease.release()
    }
  }
}

/**
 * Run `fn` using `batchScope` if provided (reusing its context with a per-call
 * `DisposableGpuScope` that deletes temporary objects without losing context),
 * otherwise acquire and release an ephemeral single-call `Webgl2Lease`.
 */
export function runWithWebgl2Scope<T>(
  batchScope: Webgl2GpuBatchScope | undefined,
  options: Webgl2LeaseOptions,
  fn: (lease: Webgl2Lease, callScope: DisposableGpuScope, batch: Webgl2GpuBatchScope | null) => T,
): T | null {
  if (batchScope !== undefined) {
    return batchScope.runWithLease(options, (lease) => {
      const callScope = new DisposableGpuScope()
      try {
        return fn(lease, callScope, batchScope)
      } finally {
        callScope.disposeAll(lease.gl, false)
      }
    })
  }
  return withWebgl2GpuLease(options, (lease) => fn(lease, lease.scope, null))
}

function getGpuProvider(explicit?: GpuProviderLike): GpuProviderLike | null {
  if (explicit !== undefined) return explicit
  if (typeof navigator === 'undefined') return null
  const nav = navigator as unknown as GpuNavigatorLike
  return nav.gpu ?? null
}

function adapterRendererLabel(adapter: GpuAdapterLike): string | null {
  const parts = [adapter.info?.description, adapter.info?.device, adapter.info?.vendor]
    .filter((s): s is string => typeof s === 'string' && s.length > 0)
  return parts.length > 0 ? parts.join(' ') : null
}

/**
 * Probe WebGPU compute support (including optional `'subgroups'` feature).
 * Never throws.
 */
export async function probeWebgpuGpuCapabilities(
  options: WebgpuLeaseOptions = {},
): Promise<WebgpuCapabilities> {
  if (isGpuComputeDisabled()) {
    return {
      available: false,
      hasSubgroups: false,
      maxComputeWorkgroupSizeX: 0,
      maxComputeWorkgroupSizeY: 0,
      maxStorageBufferBindingSize: 0,
      renderer: null,
      isSoftware: false,
      reason: 'GPU compute disabled by global flag',
    }
  }
  const gpu = getGpuProvider(options.gpu)
  if (gpu === null) {
    return {
      available: false,
      hasSubgroups: false,
      maxComputeWorkgroupSizeX: 0,
      maxComputeWorkgroupSizeY: 0,
      maxStorageBufferBindingSize: 0,
      renderer: null,
      isSoftware: false,
      reason: 'navigator.gpu unavailable',
    }
  }
  let adapter: GpuAdapterLike | null = null
  try {
    adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' })
  } catch {
    adapter = null
  }
  if (adapter === null) {
    return {
      available: false,
      hasSubgroups: false,
      maxComputeWorkgroupSizeX: 0,
      maxComputeWorkgroupSizeY: 0,
      maxStorageBufferBindingSize: 0,
      renderer: null,
      isSoftware: false,
      reason: 'WebGPU adapter unavailable',
    }
  }
  const renderer = adapterRendererLabel(adapter)
  const isSoftware = adapter.isFallbackAdapter === true || isSoftwareRendererName(renderer)
  const forceSoftware = isGpuComputeForceSoftwareEnabled(options.forceSoftwareGpu)
  if (isSoftware && !forceSoftware) {
    telemetry.softwareRejects += 1
    return {
      available: false,
      hasSubgroups: false,
      maxComputeWorkgroupSizeX: 0,
      maxComputeWorkgroupSizeY: 0,
      maxStorageBufferBindingSize: 0,
      renderer,
      isSoftware,
      reason: `Software WebGPU adapter rejected (${renderer ?? 'fallback'})`,
    }
  }

  return {
    available: true,
    hasSubgroups: adapter.features.has('subgroups'),
    maxComputeWorkgroupSizeX: adapter.limits.maxComputeWorkgroupSizeX ?? 256,
    maxComputeWorkgroupSizeY: adapter.limits.maxComputeWorkgroupSizeY ?? 256,
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize ?? 128 * 1024 * 1024,
    renderer,
    isSoftware,
  }
}

/**
 * Acquire an exclusive serialized WebGPU compute lease (`subgroups` probed
 * optionally), execute `fn`, and destroy the device in `finally`.
 * Returns `null` cleanly when WebGPU is unavailable or rejected.
 */
export async function withWebgpuGpuLease<T>(
  options: WebgpuLeaseOptions,
  fn: (lease: WebgpuLease) => Promise<T>,
): Promise<T | null> {
  if (isGpuComputeDisabled()) {
    telemetry.unavailableRejects += 1
    return null
  }
  const gpu = getGpuProvider(options.gpu)
  if (gpu === null) {
    telemetry.unavailableRejects += 1
    return null
  }

  let releaseTurn!: () => void
  const prior = asyncLeaseChain
  asyncLeaseChain = new Promise<void>((resolve) => {
    releaseTurn = resolve
  })
  await prior

  if (activeLeaseLock) {
    releaseTurn()
    telemetry.unavailableRejects += 1
    return null
  }

  activeLeaseLock = true
  let device: GpuDeviceLike | null = null
  try {
    let adapter: GpuAdapterLike | null = null
    try {
      adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' })
    } catch {
      adapter = null
    }
    if (adapter === null) {
      telemetry.unavailableRejects += 1
      return null
    }
    const renderer = adapterRendererLabel(adapter)
    const isSoftware = adapter.isFallbackAdapter === true || isSoftwareRendererName(renderer)
    const forceSoftware = isGpuComputeForceSoftwareEnabled(options.forceSoftwareGpu)
    if (isSoftware && !forceSoftware) {
      telemetry.softwareRejects += 1
      return null
    }

    const hasSubgroups = adapter.features.has('subgroups')
    try {
      device = hasSubgroups
        ? await adapter.requestDevice({ requiredFeatures: ['subgroups'] })
        : await adapter.requestDevice()
    } catch {
      device = null
    }
    if (device === null) {
      telemetry.unavailableRejects += 1
      return null
    }

    const activeDevice = device
    const capabilities: WebgpuCapabilities = {
      available: true,
      hasSubgroups: activeDevice.features.has('subgroups'),
      maxComputeWorkgroupSizeX: adapter.limits.maxComputeWorkgroupSizeX ?? 256,
      maxComputeWorkgroupSizeY: adapter.limits.maxComputeWorkgroupSizeY ?? 256,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize ?? 128 * 1024 * 1024,
      renderer,
      isSoftware,
    }
    telemetry.webgpuAcquires += 1
    let released = false
    const lease: WebgpuLease = {
      kind: 'webgpu',
      adapter,
      device: activeDevice,
      capabilities,
      release: () => {
        if (released) return
        released = true
        try {
          activeDevice.destroy()
        } catch {
          // Ignore errors on already-destroyed device.
        }
        telemetry.webgpuReleases += 1
      },
    }
    try {
      return await fn(lease)
    } finally {
      lease.release()
    }
  } finally {
    activeLeaseLock = false
    releaseTurn()
  }
}
