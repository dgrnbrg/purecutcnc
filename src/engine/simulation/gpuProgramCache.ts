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
 * Per-WebGL2-context GLSL program, uniform-location, and FBO capability cache
 * for GPU heightfield replay and zoom tile stamping.
 *
 * Keeps compiled `WebGLProgram`s alive across detail/mode switches on the same
 * `WebGL2RenderingContext`, immediately detaching and deleting `WebGLShader`
 * objects after linking, while invalidating cleanly on `webglcontextlost` or
 * explicit viewport disposal.
 */

export interface CachedGlProgram {
  readonly program: WebGLProgram
  getUniformLocation(name: string): WebGLUniformLocation | null
}

interface ContextGlCache {
  readonly programs: Map<string, CachedGlProgram>
  readonly verifiedFboConfigs: Set<string>
  zoomTileDepthFormat: number | null
}

const contextCaches = new WeakMap<WebGL2RenderingContext, ContextGlCache>()

function getOrCreateContextCache(gl: WebGL2RenderingContext): ContextGlCache {
  let cache = contextCaches.get(gl)
  if (cache) return cache

  cache = {
    programs: new Map<string, CachedGlProgram>(),
    verifiedFboConfigs: new Set<string>(),
    zoomTileDepthFormat: null,
  }
  contextCaches.set(gl, cache)

  const canvas = gl.canvas as EventTarget | undefined
  if (canvas && typeof canvas.addEventListener === 'function') {
    canvas.addEventListener(
      'webglcontextlost',
      () => {
        disposeCachedGpuReplayResources(gl)
      },
      { once: true },
    )
  }

  return cache
}

export function acquireCachedGlProgram(
  gl: WebGL2RenderingContext,
  vsSrc: string,
  fsSrc: string,
): CachedGlProgram | null {
  if (typeof gl.isContextLost === 'function' && gl.isContextLost()) {
    disposeCachedGpuReplayResources(gl)
    return null
  }

  const cache = getOrCreateContextCache(gl)
  const key = `${vsSrc}\0${fsSrc}`
  const existing = cache.programs.get(key)
  if (existing) {
    if (typeof gl.isProgram !== 'function' || gl.isProgram(existing.program)) {
      return existing
    }
    cache.programs.delete(key)
  }

  const vs = gl.createShader(gl.VERTEX_SHADER)
  const fs = gl.createShader(gl.FRAGMENT_SHADER)
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs)
    if (fs) gl.deleteShader(fs)
    return null
  }

  gl.shaderSource(vs, vsSrc)
  gl.compileShader(vs)
  gl.shaderSource(fs, fsSrc)
  gl.compileShader(fs)

  const program = gl.createProgram()
  if (!program) {
    gl.deleteShader(vs)
    gl.deleteShader(fs)
    return null
  }

  gl.attachShader(program, vs)
  gl.attachShader(program, fs)
  gl.linkProgram(program)

  const linked = Boolean(gl.getProgramParameter(program, gl.LINK_STATUS))
  if (!linked) {
    void gl.getShaderParameter(vs, gl.COMPILE_STATUS)
    void gl.getShaderParameter(fs, gl.COMPILE_STATUS)
    try { gl.detachShader(program, vs) } catch { /* ignore */ }
    try { gl.detachShader(program, fs) } catch { /* ignore */ }
    gl.deleteShader(vs)
    gl.deleteShader(fs)
    gl.deleteProgram(program)
    return null
  }

  try { gl.detachShader(program, vs) } catch { /* ignore */ }
  try { gl.detachShader(program, fs) } catch { /* ignore */ }
  gl.deleteShader(vs)
  gl.deleteShader(fs)

  const uniformLocations = new Map<string, WebGLUniformLocation | null>()
  const cached: CachedGlProgram = {
    program,
    getUniformLocation(name: string): WebGLUniformLocation | null {
      if (uniformLocations.has(name)) {
        return uniformLocations.get(name) ?? null
      }
      const loc = gl.getUniformLocation(program, name)
      uniformLocations.set(name, loc)
      return loc
    },
  }
  cache.programs.set(key, cached)
  return cached
}

export function hasVerifiedFboConfig(gl: WebGL2RenderingContext, key: string): boolean {
  if (typeof gl.isContextLost === 'function' && gl.isContextLost()) {
    return false
  }
  return contextCaches.get(gl)?.verifiedFboConfigs.has(key) ?? false
}

export function markVerifiedFboConfig(gl: WebGL2RenderingContext, key: string): void {
  if (typeof gl.isContextLost === 'function' && gl.isContextLost()) {
    return
  }
  getOrCreateContextCache(gl).verifiedFboConfigs.add(key)
}

export function getCachedZoomDepthFormat(gl: WebGL2RenderingContext): number | null {
  if (typeof gl.isContextLost === 'function' && gl.isContextLost()) {
    return null
  }
  return contextCaches.get(gl)?.zoomTileDepthFormat ?? null
}

export function setCachedZoomDepthFormat(gl: WebGL2RenderingContext, format: number): void {
  if (typeof gl.isContextLost === 'function' && gl.isContextLost()) {
    return
  }
  getOrCreateContextCache(gl).zoomTileDepthFormat = format
}

export function disposeCachedGpuReplayResources(gl: WebGL2RenderingContext | null | undefined): void {
  if (!gl) return
  const cache = contextCaches.get(gl)
  if (!cache) return
  for (const entry of cache.programs.values()) {
    try {
      gl.deleteProgram(entry.program)
    } catch {
      // Context may already be lost.
    }
  }
  cache.programs.clear()
  cache.verifiedFboConfigs.clear()
  cache.zoomTileDepthFormat = null
  contextCaches.delete(gl)
}

export function getCachedGpuReplayProgramCount(gl: WebGL2RenderingContext | null | undefined): number {
  if (!gl) return 0
  return contextCaches.get(gl)?.programs.size ?? 0
}
