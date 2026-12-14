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
 * View-dependent WebGL2 256×256 `gl_FragDepth` zoom tile cache (issue #1208).
 *
 * When a PerspectiveCamera zooms in past `ZOOM_TILE_MIN_PIXELS_PER_CELL` (3)
 * screen pixels per base grid cell on a flat block with a `TileSegmentArena`,
 * visible coarse tiles (`16 × 16` base cells) are lazily stamped on the GPU
 * into a bounded LRU pool (`<= 32` resident `256 × 256` tiles -> `< 16 MiB`
 * VRAM regardless of stock size) using instanced per-move quads over only that
 * tile's `tileSegmentArena` move list + `WINNER_CUT_GLSL` + `GL_LESS`
 * `gl_FragDepth`.
 *
 * Forward playback incrementally stamps only newly reached moves into resident
 * tiles (seeding the shared depth buffer from `R32F`), while backward seeks
 * re-stamp from 0 up to `(uMoveCurrent, uMoveElapsed)`. When zoomed out or
 * when WebGL2 `R32F` rendering is unavailable, `createZoomTileCache` returns
 * `null` or hides all tiles for instant fallback to the `#1209` base mesh.
 */

import * as THREE from 'three'
import { makeNearestExternalTexture } from './gpuMesh'
import {
  acquireCachedGlProgram,
  getCachedZoomDepthFormat,
  setCachedZoomDepthFormat,
} from './gpuProgramCache'
import { MOVE_TABLE_MAX_TOOLS, MOVE_TABLE_STRIDE, WINNER_NONE } from './moveTable'
import type { TileSegmentArena } from './tileSegmentArena'
import type { DirtyRegion, SimulationGrid } from './types'
import { MOVE_TABLE_TEXTURE_MAX_ROWS, MOVE_TABLE_TEXTURE_WIDTH } from './winnerShader'
import { moveToolAuxUniform, moveToolUniform, type WinnerShading } from './winnerShading'
import {
  ZOOM_TILE_CELLS,
  ZOOM_TILE_DEPTH_SEED_FRAGMENT_GLSL,
  ZOOM_TILE_DEPTH_SEED_VERTEX_GLSL,
  ZOOM_TILE_MAX_RESIDENT,
  ZOOM_TILE_MIN_PIXELS_PER_CELL,
  ZOOM_TILE_RESOLUTION,
  ZOOM_TILE_STAMP_FRAGMENT_GLSL,
  ZOOM_TILE_STAMP_VERTEX_GLSL,
  createZoomTileDisplayMaterial,
} from './zoomTileShader'

/**
 * Default resident tile cap: 31 tiles × 512 KiB (`R32F` + `R32UI`) plus 1
 * shared `256 × 256` `DEPTH_COMPONENT32F` buffer (`256 KiB`) = `15.75 MiB`,
 * satisfying both `<= 32` resident tiles and `< 16 MiB` VRAM.
 */
export const DEFAULT_ZOOM_TILE_CACHE_CAPACITY = ZOOM_TILE_MAX_RESIDENT - 1

export interface ZoomTileLruEntry<T> {
  key: string
  tx: number
  ty: number
  stampedMoveIndex: number
  stampedMoveFraction: number
  stampedArenaMoveCount: number
  slot: T
}

/**
 * Bounded LRU pool reusing pre-allocated/pooled tile slots without GPU texture
 * thrashing. Testable in headless Node without WebGL.
 */
export class ZoomTileLruCache<T> {
  readonly capacity: number
  private readonly entries = new Map<string, ZoomTileLruEntry<T>>()
  private readonly onEvict?: (slot: T, evictedKey: string) => void

  constructor(
    capacity = DEFAULT_ZOOM_TILE_CACHE_CAPACITY,
    onEvict?: (slot: T, evictedKey: string) => void,
  ) {
    this.capacity = Math.max(1, Math.min(ZOOM_TILE_MAX_RESIDENT, Math.floor(capacity)))
    this.onEvict = onEvict
  }

  get size(): number {
    return this.entries.size
  }

  has(key: string): boolean {
    return this.entries.has(key)
  }

  peek(key: string): ZoomTileLruEntry<T> | undefined {
    return this.entries.get(key)
  }

  get(key: string): ZoomTileLruEntry<T> | undefined {
    const existing = this.entries.get(key)
    if (!existing) return undefined
    // Move to MRU tail in Map iteration order.
    this.entries.delete(key)
    this.entries.set(key, existing)
    return existing
  }

  acquire(
    key: string,
    tx: number,
    ty: number,
    createSlot: () => T,
  ): { entry: ZoomTileLruEntry<T>; evictedKey: string | null } {
    const hit = this.get(key)
    if (hit) {
      return { entry: hit, evictedKey: null }
    }

    let slot: T
    let evictedKey: string | null = null
    if (this.entries.size >= this.capacity) {
      const oldestKey = this.entries.keys().next().value
      if (oldestKey !== undefined) {
        const oldest = this.entries.get(oldestKey)!
        this.entries.delete(oldestKey)
        evictedKey = oldestKey
        slot = oldest.slot
        this.onEvict?.(slot, oldestKey)
      } else {
        slot = createSlot()
      }
    } else {
      slot = createSlot()
    }

    const entry: ZoomTileLruEntry<T> = {
      key,
      tx,
      ty,
      stampedMoveIndex: -1,
      stampedMoveFraction: 0,
      stampedArenaMoveCount: -1,
      slot,
    }
    this.entries.set(key, entry)
    return { entry, evictedKey }
  }

  invalidateAll(): void {
    for (const entry of this.entries.values()) {
      entry.stampedMoveIndex = -1
      entry.stampedMoveFraction = 0
      entry.stampedArenaMoveCount = -1
    }
  }

  invalidateTile(key: string): void {
    const entry = this.entries.get(key)
    if (entry) {
      entry.stampedMoveIndex = -1
      entry.stampedMoveFraction = 0
      entry.stampedArenaMoveCount = -1
    }
  }

  values(): IterableIterator<ZoomTileLruEntry<T>> {
    return this.entries.values()
  }

  clear(): void {
    this.entries.clear()
  }
}

/** Total GPU texture/renderbuffer bytes for `residentTiles` (`R32F` + `R32UI` + 1 shared depth). */
export function estimateZoomTileVramBytes(residentTiles: number, includeSharedDepth = true): number {
  const texels = ZOOM_TILE_RESOLUTION * ZOOM_TILE_RESOLUTION
  const perTileBytes = texels * 8 // 4B R32F + 4B R32UI
  const sharedDepthBytes = includeSharedDepth ? texels * 4 : 0
  return residentTiles * perTileBytes + sharedDepthBytes
}

export interface VisibleZoomTileCandidate {
  tx: number
  ty: number
  key: string
  x0: number
  y0: number
  activeWidth: number
  activeHeight: number
  dist: number
  pixelsPerCell: number
}

const _projScreenMatrix = new THREE.Matrix4()
const _frustum = new THREE.Frustum()
const _tileBox = new THREE.Box3()

/**
 * Determine which coarse tiles `(tx, ty)` lie inside the camera frustum and
 * exceed `ZOOM_TILE_MIN_PIXELS_PER_CELL`, sorted closest-to-camera first.
 */
export function selectVisibleZoomTiles(
  grid: SimulationGrid,
  arena: TileSegmentArena,
  camera: THREE.PerspectiveCamera,
  viewportHeight: number,
  maxTiles = DEFAULT_ZOOM_TILE_CACHE_CAPACITY,
): VisibleZoomTileCandidate[] {
  if (viewportHeight <= 0 || grid.cellSize <= 0 || arena.tilesX <= 0 || arena.tilesY <= 0) {
    return []
  }

  camera.updateMatrixWorld()
  _projScreenMatrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)
  _frustum.setFromProjectionMatrix(_projScreenMatrix)

  const camX = camera.position.x
  const camY = camera.position.y
  const camZ = camera.position.z
  const tanHalfFov = Math.tan((camera.fov * Math.PI) / 360)
  if (!(tanHalfFov > 0)) return []

  const stockMaxX = grid.originX + grid.cols * grid.cellSize
  const stockMaxY = grid.originY + grid.rows * grid.cellSize
  const nearFloor = Math.max(camera.near, 1e-4)

  const candidates: VisibleZoomTileCandidate[] = []
  for (let ty = 0; ty < arena.tilesY; ty += 1) {
    const y0 = grid.originY + ty * arena.tileWorldSize
    const y1 = Math.min(stockMaxY, y0 + arena.tileWorldSize)
    if (y1 <= y0) continue
    for (let tx = 0; tx < arena.tilesX; tx += 1) {
      const x0 = grid.originX + tx * arena.tileWorldSize
      const x1 = Math.min(stockMaxX, x0 + arena.tileWorldSize)
      if (x1 <= x0) continue

      _tileBox.min.set(x0, grid.stockBottomZ, y0)
      _tileBox.max.set(x1, grid.stockTopZ, y1)
      if (!_frustum.intersectsBox(_tileBox)) continue

      const px = Math.max(x0, Math.min(x1, camX))
      const py = Math.max(grid.stockBottomZ, Math.min(grid.stockTopZ, camY))
      const pz = Math.max(y0, Math.min(y1, camZ))
      const dist = Math.max(nearFloor, Math.hypot(px - camX, py - camY, pz - camZ))
      const worldPerPixel = (2 * dist * tanHalfFov) / viewportHeight
      const pixelsPerCell = grid.cellSize / Math.max(worldPerPixel, 1e-9)
      if (pixelsPerCell < ZOOM_TILE_MIN_PIXELS_PER_CELL) continue

      candidates.push({
        tx,
        ty,
        key: `${tx},${ty}`,
        x0,
        y0,
        activeWidth: x1 - x0,
        activeHeight: y1 - y0,
        dist,
        pixelsPerCell,
      })
    }
  }

  if (candidates.length > 1) {
    candidates.sort((a, b) => a.dist - b.dist)
  }
  if (candidates.length > maxTiles) {
    candidates.length = maxTiles
  }
  return candidates
}

/**
 * Build the shared `256 × 256` tile surface + perimeter-skirt `BufferGeometry`.
 * Vertex `position` encodes `(ix, iy, isSkirt)` where `ix, iy ∈ [0..255]` and
 * `isSkirt` is `0` for the surface mesh and `1` for perimeter skirt bottom vertices.
 */
export function createZoomTileGeometry(resolution = ZOOM_TILE_RESOLUTION): THREE.BufferGeometry {
  const res = Math.max(2, Math.floor(resolution))
  const surfaceVertCount = res * res
  const skirtVertCount = res * 4
  const totalVerts = surfaceVertCount + skirtVertCount

  const positions = new Float32Array(totalVerts * 3)
  let p = 0
  for (let iy = 0; iy < res; iy += 1) {
    for (let ix = 0; ix < res; ix += 1) {
      positions[p] = ix
      positions[p + 1] = iy
      positions[p + 2] = 0
      p += 3
    }
  }

  const northStart = surfaceVertCount
  for (let ix = 0; ix < res; ix += 1) {
    positions[p] = ix
    positions[p + 1] = 0
    positions[p + 2] = 1
    p += 3
  }
  const southStart = northStart + res
  for (let ix = 0; ix < res; ix += 1) {
    positions[p] = ix
    positions[p + 1] = res - 1
    positions[p + 2] = 1
    p += 3
  }
  const westStart = southStart + res
  for (let iy = 0; iy < res; iy += 1) {
    positions[p] = 0
    positions[p + 1] = iy
    positions[p + 2] = 1
    p += 3
  }
  const eastStart = westStart + res
  for (let iy = 0; iy < res; iy += 1) {
    positions[p] = res - 1
    positions[p + 1] = iy
    positions[p + 2] = 1
    p += 3
  }

  const surfaceQuadCount = (res - 1) * (res - 1)
  const skirtQuadCount = (res - 1) * 4
  const indices = new Uint32Array((surfaceQuadCount + skirtQuadCount) * 6)
  let idx = 0

  for (let iy = 0; iy < res - 1; iy += 1) {
    for (let ix = 0; ix < res - 1; ix += 1) {
      const v00 = iy * res + ix
      const v10 = v00 + 1
      const v01 = v00 + res
      const v11 = v01 + 1
      indices[idx] = v00
      indices[idx + 1] = v01
      indices[idx + 2] = v10
      indices[idx + 3] = v10
      indices[idx + 4] = v01
      indices[idx + 5] = v11
      idx += 6
    }
  }

  const appendSkirt = (topOffset: number, topStride: number, botOffset: number): void => {
    for (let i = 0; i < res - 1; i += 1) {
      const t0 = topOffset + i * topStride
      const t1 = t0 + topStride
      const b0 = botOffset + i
      const b1 = b0 + 1
      indices[idx] = t0
      indices[idx + 1] = b0
      indices[idx + 2] = t1
      indices[idx + 3] = t1
      indices[idx + 4] = b0
      indices[idx + 5] = b1
      idx += 6
    }
  }

  appendSkirt(0, 1, northStart)
  appendSkirt((res - 1) * res, 1, southStart)
  appendSkirt(0, res, westStart)
  appendSkirt(res - 1, res, eastStart)

  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  geometry.setIndex(new THREE.BufferAttribute(indices, 1))
  return geometry
}

export interface ZoomTileCacheStats {
  activeTiles: number
  residentTiles: number
  maxTiles: number
  vramBytes: number
}

export interface ZoomTileCache {
  readonly group: THREE.Group
  setProgress(index: number, fraction: number): void
  invalidate(region?: DirtyRegion): void
  update(renderer: THREE.WebGLRenderer, camera: THREE.PerspectiveCamera): void
  getStats(): ZoomTileCacheStats
  dispose(): void
}

export interface ZoomTileCacheOptions {
  maxResidentTiles?: number
  surfaceObject?: THREE.Object3D | null
  winnerShading?: WinnerShading | null
  /** Reuse `GpuReplaySession.moveTableTex` instead of uploading a duplicate `RGBA32F` texture. */
  externalMoveTableGlTex?: WebGLTexture | null
}

/**
 * Probe whether WebGL2 `R32F` + `EXT_color_buffer_float` MRT rendering and the
 * grid's `tileArena` / `moveTable` are available for zoom tile stamping.
 */
export function probeZoomTileSupport(
  renderer: THREE.WebGLRenderer,
  grid: SimulationGrid,
): { gl: WebGL2RenderingContext; arena: TileSegmentArena; tableRows: number } | null {
  const arena = grid.tileArena
  const table = grid.moveTable
  if (!arena || !table || grid.wrap || grid.profiledCutterReplay) {
    return null
  }
  const tableRows = Math.max(1, Math.ceil((table.count * 2) / MOVE_TABLE_TEXTURE_WIDTH))
  if (tableRows > MOVE_TABLE_TEXTURE_MAX_ROWS) {
    return null
  }
  const gl = renderer.getContext()
  if (typeof WebGL2RenderingContext === 'undefined' || !(gl instanceof WebGL2RenderingContext) || gl.isContextLost()) {
    return null
  }
  if (!gl.getExtension('EXT_color_buffer_float')) {
    return null
  }
  const maxTexSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number
  if (!Number.isFinite(maxTexSize) || maxTexSize < MOVE_TABLE_TEXTURE_WIDTH) {
    return null
  }
  return { gl, arena, tableRows }
}

interface TileGpuSlot {
  heightTex: WebGLTexture
  winnerTex: WebGLTexture
  threeHeightTex: THREE.ExternalTexture
  threeWinnerTex: THREE.ExternalTexture
  material: THREE.ShaderMaterial
  mesh: THREE.Mesh
}

interface SurfaceMaskHook {
  material: THREE.ShaderMaterial
  originalFragmentShader: string
  maskData: Uint8Array
  maskTexture: THREE.DataTexture
}

function attachSurfaceTileMask(
  surfaceObject: THREE.Object3D | null | undefined,
  tilesX: number,
  tilesY: number,
): SurfaceMaskHook | null {
  if (!surfaceObject || !(surfaceObject instanceof THREE.Mesh)) return null
  const material = surfaceObject.material
  if (!(material instanceof THREE.ShaderMaterial)) return null
  const frag = material.fragmentShader
  if (!frag.includes('flat in ivec2 vCell;') || !frag.includes('void main() {')) {
    return null
  }

  const maskData = new Uint8Array(Math.max(1, tilesX * tilesY))
  const maskTexture = new THREE.DataTexture(maskData, tilesX, tilesY, THREE.RedFormat, THREE.UnsignedByteType)
  maskTexture.minFilter = THREE.NearestFilter
  maskTexture.magFilter = THREE.NearestFilter
  maskTexture.generateMipmaps = false
  maskTexture.needsUpdate = true

  const patched = frag
    .replace(
      'void main() {',
      `uniform sampler2D uZoomTileMask;\nuniform int uZoomTileCells;\n\nvoid main() {\n  ivec2 ztSize = textureSize(uZoomTileMask, 0);\n  ivec2 ztTile = clamp(vCell / max(uZoomTileCells, 1), ivec2(0), ztSize - ivec2(1));\n  if (texelFetch(uZoomTileMask, ztTile, 0).r > 0.5) {\n    discard;\n  }`,
    )

  material.uniforms.uZoomTileMask = { value: maskTexture }
  material.uniforms.uZoomTileCells = { value: ZOOM_TILE_CELLS }
  material.fragmentShader = patched
  material.needsUpdate = true

  return { material, originalFragmentShader: frag, maskData, maskTexture }
}

/**
 * Create a WebGL2 `256 × 256` `gl_FragDepth` zoom tile cache for a flat block
 * simulation grid. Returns `null` when `grid.tileArena` is absent or WebGL2
 * `EXT_color_buffer_float` `R32F` rendering is unavailable (instant `#1209` fallback).
 */
export function createZoomTileCache(
  renderer: THREE.WebGLRenderer,
  grid: SimulationGrid,
  stockColor: THREE.Color,
  options: ZoomTileCacheOptions = {},
): ZoomTileCache | null {
  const probed = probeZoomTileSupport(renderer, grid)
  if (!probed) return null
  const { gl, arena, tableRows } = probed
  const table = grid.moveTable!

  const maxResident = Math.max(
    1,
    Math.min(ZOOM_TILE_MAX_RESIDENT, Math.floor(options.maxResidentTiles ?? DEFAULT_ZOOM_TILE_CACHE_CAPACITY)),
  )

  const stampProg = acquireCachedGlProgram(gl, ZOOM_TILE_STAMP_VERTEX_GLSL, ZOOM_TILE_STAMP_FRAGMENT_GLSL)
  const seedProg = acquireCachedGlProgram(gl, ZOOM_TILE_DEPTH_SEED_VERTEX_GLSL, ZOOM_TILE_DEPTH_SEED_FRAGMENT_GLSL)
  if (!stampProg || !seedProg) {
    return null
  }
  const stampProgram = stampProg.program
  const seedProgram = seedProg.program

  const fbo = gl.createFramebuffer()
  const sharedDepthRbo = gl.createRenderbuffer()
  const quadVbo = gl.createBuffer()
  const moveIndexVbo = gl.createBuffer()
  const stampVao = gl.createVertexArray()
  const seedVao = gl.createVertexArray()
  const externalMoveTableGlTex = options.externalMoveTableGlTex ?? null
  const ownsMoveTableGlTex = externalMoveTableGlTex === null
  const moveTableGlTex = externalMoveTableGlTex ?? gl.createTexture()

  if (!fbo || !sharedDepthRbo || !quadVbo || !moveIndexVbo || !stampVao || !seedVao || !moveTableGlTex) {
    if (fbo) gl.deleteFramebuffer(fbo)
    if (sharedDepthRbo) gl.deleteRenderbuffer(sharedDepthRbo)
    if (quadVbo) gl.deleteBuffer(quadVbo)
    if (moveIndexVbo) gl.deleteBuffer(moveIndexVbo)
    if (stampVao) gl.deleteVertexArray(stampVao)
    if (seedVao) gl.deleteVertexArray(seedVao)
    if (ownsMoveTableGlTex && moveTableGlTex) gl.deleteTexture(moveTableGlTex)
    return null
  }

  const cleanupInit = (): void => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    gl.bindRenderbuffer(gl.RENDERBUFFER, null)
    gl.bindBuffer(gl.ARRAY_BUFFER, null)
    gl.bindVertexArray(null)
    gl.deleteFramebuffer(fbo)
    gl.deleteRenderbuffer(sharedDepthRbo)
    gl.deleteBuffer(quadVbo)
    gl.deleteBuffer(moveIndexVbo)
    gl.deleteVertexArray(stampVao)
    gl.deleteVertexArray(seedVao)
    if (ownsMoveTableGlTex) gl.deleteTexture(moveTableGlTex)
    renderer.resetState()
  }

  const sharedMoveTableTex = options.winnerShading?.uniforms.uMoveTable?.value as THREE.Texture | undefined
  let tableData: Float32Array | null = null
  const getTableData = (): Float32Array => {
    if (tableData) return tableData
    const neededFloats = tableRows * MOVE_TABLE_TEXTURE_WIDTH * 4
    if (table.data.length >= neededFloats) {
      tableData = table.data.subarray(0, neededFloats)
    } else {
      const padded = new Float32Array(neededFloats)
      padded.set(table.data.subarray(0, table.count * MOVE_TABLE_STRIDE))
      tableData = padded
    }
    return tableData
  }

  if (ownsMoveTableGlTex) {
    const uploadData = getTableData()
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, moveTableGlTex)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, MOVE_TABLE_TEXTURE_WIDTH, tableRows, 0, gl.RGBA, gl.FLOAT, uploadData)
    gl.bindTexture(gl.TEXTURE_2D, null)
  }

  // Three.js texture mirror for display materials (shared with WinnerShading or GpuReplaySession when present).
  const ownedDisplayMoveTable = sharedMoveTableTex
    ? null
    : externalMoveTableGlTex
      ? makeNearestExternalTexture(externalMoveTableGlTex, 'zoomTileMoveTable')
      : (() => {
          const tex = new THREE.DataTexture(getTableData(), MOVE_TABLE_TEXTURE_WIDTH, tableRows, THREE.RGBAFormat, THREE.FloatType)
          tex.minFilter = THREE.NearestFilter
          tex.magFilter = THREE.NearestFilter
          tex.generateMipmaps = false
          tex.needsUpdate = true
          return tex
        })()
  const displayMoveTableTex = sharedMoveTableTex ?? ownedDisplayMoveTable!

  const toolUniforms = Array.from({ length: MOVE_TABLE_MAX_TOOLS }, (_, slot) => moveToolUniform(table.tools[slot]))
  const toolAuxUniforms = Array.from({ length: MOVE_TABLE_MAX_TOOLS }, (_, slot) => moveToolAuxUniform(table.tools[slot]))
  const toolFlatVec4 = new Float32Array(MOVE_TABLE_MAX_TOOLS * 4)
  const toolAuxFlatVec4 = new Float32Array(MOVE_TABLE_MAX_TOOLS * 4)
  for (let i = 0; i < MOVE_TABLE_MAX_TOOLS; i += 1) {
    toolFlatVec4[i * 4] = toolUniforms[i].x
    toolFlatVec4[i * 4 + 1] = toolUniforms[i].y
    toolFlatVec4[i * 4 + 2] = toolUniforms[i].z
    toolFlatVec4[i * 4 + 3] = toolUniforms[i].w
    toolAuxFlatVec4[i * 4] = toolAuxUniforms[i].x
    toolAuxFlatVec4[i * 4 + 1] = toolAuxUniforms[i].y
    toolAuxFlatVec4[i * 4 + 2] = toolAuxUniforms[i].z
    toolAuxFlatVec4[i * 4 + 3] = toolAuxUniforms[i].w
  }

  // Probe FBO completeness with R32F + R32UI + DEPTH_COMPONENT32F (fallback DEPTH_COMPONENT24).
  const allocateTileTextures = (): { heightTex: WebGLTexture; winnerTex: WebGLTexture } | null => {
    const heightTex = gl.createTexture()
    const winnerTex = gl.createTexture()
    if (!heightTex || !winnerTex) {
      if (heightTex) gl.deleteTexture(heightTex)
      if (winnerTex) gl.deleteTexture(winnerTex)
      return null
    }
    gl.bindTexture(gl.TEXTURE_2D, heightTex)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R32F, ZOOM_TILE_RESOLUTION, ZOOM_TILE_RESOLUTION)

    gl.bindTexture(gl.TEXTURE_2D, winnerTex)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R32UI, ZOOM_TILE_RESOLUTION, ZOOM_TILE_RESOLUTION)

    gl.bindTexture(gl.TEXTURE_2D, null)
    return { heightTex, winnerTex }
  }

  const probeTex = allocateTileTextures()
  if (!probeTex) {
    cleanupInit()
    return null
  }

  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)
  gl.bindRenderbuffer(gl.RENDERBUFFER, sharedDepthRbo)
  const cachedDepthFormat = getCachedZoomDepthFormat(gl)
  let fboStatus: number = gl.FRAMEBUFFER_COMPLETE
  if (cachedDepthFormat !== null) {
    gl.renderbufferStorage(gl.RENDERBUFFER, cachedDepthFormat, ZOOM_TILE_RESOLUTION, ZOOM_TILE_RESOLUTION)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, probeTex.heightTex, 0)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, probeTex.winnerTex, 0)
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, sharedDepthRbo)
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1])
  } else {
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT32F, ZOOM_TILE_RESOLUTION, ZOOM_TILE_RESOLUTION)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, probeTex.heightTex, 0)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, probeTex.winnerTex, 0)
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, sharedDepthRbo)
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1])

    fboStatus = gl.checkFramebufferStatus(gl.FRAMEBUFFER)
    if (fboStatus === gl.FRAMEBUFFER_COMPLETE) {
      setCachedZoomDepthFormat(gl, gl.DEPTH_COMPONENT32F)
    } else {
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, ZOOM_TILE_RESOLUTION, ZOOM_TILE_RESOLUTION)
      fboStatus = gl.checkFramebufferStatus(gl.FRAMEBUFFER)
      if (fboStatus === gl.FRAMEBUFFER_COMPLETE) {
        setCachedZoomDepthFormat(gl, gl.DEPTH_COMPONENT24)
      }
    }
  }
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0)
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, null, 0)
  gl.bindFramebuffer(gl.FRAMEBUFFER, null)
  gl.bindRenderbuffer(gl.RENDERBUFFER, null)

  if (fboStatus !== gl.FRAMEBUFFER_COMPLETE) {
    gl.deleteTexture(probeTex.heightTex)
    gl.deleteTexture(probeTex.winnerTex)
    cleanupInit()
    return null
  }

  // Static unit quad VBO + VAOs for stamping & depth seeding.
  const quadCorners = new Float32Array([0, 0, 1, 0, 0, 1, 1, 1])
  gl.bindBuffer(gl.ARRAY_BUFFER, quadVbo)
  gl.bufferData(gl.ARRAY_BUFFER, quadCorners, gl.STATIC_DRAW)

  let moveIndexCapacity = 256
  let moveIndexCpuScratch = new Float32Array(moveIndexCapacity)
  gl.bindBuffer(gl.ARRAY_BUFFER, moveIndexVbo)
  gl.bufferData(gl.ARRAY_BUFFER, moveIndexCapacity * 4, gl.DYNAMIC_DRAW)

  const stampCornerLoc = gl.getAttribLocation(stampProgram, 'aCorner')
  const stampMoveLoc = gl.getAttribLocation(stampProgram, 'aMoveIndex')
  gl.bindVertexArray(stampVao)
  gl.bindBuffer(gl.ARRAY_BUFFER, quadVbo)
  gl.enableVertexAttribArray(stampCornerLoc)
  gl.vertexAttribPointer(stampCornerLoc, 2, gl.FLOAT, false, 0, 0)
  gl.bindBuffer(gl.ARRAY_BUFFER, moveIndexVbo)
  gl.enableVertexAttribArray(stampMoveLoc)
  gl.vertexAttribPointer(stampMoveLoc, 1, gl.FLOAT, false, 0, 0)
  gl.vertexAttribDivisor(stampMoveLoc, 1)

  const seedCornerLoc = gl.getAttribLocation(seedProgram, 'aCorner')
  gl.bindVertexArray(seedVao)
  gl.bindBuffer(gl.ARRAY_BUFFER, quadVbo)
  gl.enableVertexAttribArray(seedCornerLoc)
  gl.vertexAttribPointer(seedCornerLoc, 2, gl.FLOAT, false, 0, 0)

  gl.bindVertexArray(null)
  gl.bindBuffer(gl.ARRAY_BUFFER, null)
  renderer.resetState()

  // Uniform locations for stamper & seed shaders.
  const stampLocs = {
    uMoveTable: stampProg.getUniformLocation('uMoveTable'),
    uMoveTools: stampProg.getUniformLocation('uMoveTools'),
    uMoveToolAux: stampProg.getUniformLocation('uMoveToolAux'),
    uMoveCurrent: stampProg.getUniformLocation('uMoveCurrent'),
    uMoveElapsed: stampProg.getUniformLocation('uMoveElapsed'),
    uTileOrigin: stampProg.getUniformLocation('uTileOrigin'),
    uTileActiveSize: stampProg.getUniformLocation('uTileActiveSize'),
    uTileResolution: stampProg.getUniformLocation('uTileResolution'),
    uStockBottomZ: stampProg.getUniformLocation('uStockBottomZ'),
    uStockTopZ: stampProg.getUniformLocation('uStockTopZ'),
  }
  const seedLocs = {
    uTileHeight: seedProg.getUniformLocation('uTileHeight'),
    uTileResolution: seedProg.getUniformLocation('uTileResolution'),
    uStockBottomZ: seedProg.getUniformLocation('uStockBottomZ'),
    uStockTopZ: seedProg.getUniformLocation('uStockTopZ'),
  }

  const sharedGeometry = createZoomTileGeometry(ZOOM_TILE_RESOLUTION)
  const group = new THREE.Group()
  group.name = 'simulationZoomTiles'
  const allSlots: TileGpuSlot[] = []

  const wrapTexturesIntoSlot = (heightTex: WebGLTexture, winnerTex: WebGLTexture): TileGpuSlot => {
    const threeHeightTex = new THREE.ExternalTexture(heightTex)
    threeHeightTex.minFilter = THREE.NearestFilter
    threeHeightTex.magFilter = THREE.NearestFilter
    threeHeightTex.generateMipmaps = false

    const threeWinnerTex = new THREE.ExternalTexture(winnerTex)
    threeWinnerTex.minFilter = THREE.NearestFilter
    threeWinnerTex.magFilter = THREE.NearestFilter
    threeWinnerTex.generateMipmaps = false

    const material = createZoomTileDisplayMaterial({
      heightTexture: threeHeightTex,
      winnerTexture: threeWinnerTex,
      moveTableTexture: displayMoveTableTex,
      moveTools: toolUniforms,
      moveToolAux: toolAuxUniforms,
      moveCount: table.count,
      stockColor,
      stockBottomZ: grid.stockBottomZ,
      stockTopZ: grid.stockTopZ,
      skirtDepth: grid.cellSize,
    })
    const mesh = new THREE.Mesh(sharedGeometry, material)
    mesh.visible = false
    mesh.frustumCulled = false
    group.add(mesh)

    const slot: TileGpuSlot = { heightTex, winnerTex, threeHeightTex, threeWinnerTex, material, mesh }
    allSlots.push(slot)
    return slot
  }

  let firstSlot: TileGpuSlot | null = wrapTexturesIntoSlot(probeTex.heightTex, probeTex.winnerTex)

  const createSlot = (): TileGpuSlot => {
    if (firstSlot) {
      const reused = firstSlot
      firstSlot = null
      return reused
    }
    const allocated = allocateTileTextures()
    if (!allocated) {
      throw new Error('Failed to allocate GPU zoom tile textures')
    }
    return wrapTexturesIntoSlot(allocated.heightTex, allocated.winnerTex)
  }

  const lru = new ZoomTileLruCache<TileGpuSlot>(maxResident, (evictedSlot) => {
    evictedSlot.mesh.visible = false
  })
  const surfaceMask = attachSurfaceTileMask(options.surfaceObject, arena.tilesX, arena.tilesY)

  let progressIndex = table.count
  let progressFraction = 1
  let activeTileCount = 0
  let prevActiveSignature = ''
  let disposed = false

  const clearHeightVec = new Float32Array([grid.stockTopZ, 0, 0, 1])
  const clearWinnerVec = new Uint32Array([WINNER_NONE, 0, 0, 0])
  const clearDepthVec = new Float32Array([1.0])
  const viewportVec = new THREE.Vector2()

  const collectTileMoves = (tileIndex: number, minMove: number, maxMove: number): number => {
    let count = 0
    let node = arena.tileSegHead[tileIndex]
    while (node >= 0) {
      const moveIdx = arena.nodeMoveIndex[node]
      if (moveIdx >= minMove && moveIdx <= maxMove) {
        if (count >= moveIndexCapacity) {
          moveIndexCapacity *= 2
          const grown = new Float32Array(moveIndexCapacity)
          grown.set(moveIndexCpuScratch)
          moveIndexCpuScratch = grown
          gl.bindBuffer(gl.ARRAY_BUFFER, moveIndexVbo)
          gl.bufferData(gl.ARRAY_BUFFER, moveIndexCapacity * 4, gl.DYNAMIC_DRAW)
        }
        moveIndexCpuScratch[count] = moveIdx
        count += 1
      }
      node = arena.nodeNext[node]
    }
    return count
  }

  const stampEntry = (entry: ZoomTileLruEntry<TileGpuSlot>, cand: VisibleZoomTileCandidate): void => {
    const slot = entry.slot
    const tileIdx = cand.ty * arena.tilesX + cand.tx
    const isIncremental = entry.stampedMoveIndex >= 0
      && (progressIndex > entry.stampedMoveIndex
        || (progressIndex === entry.stampedMoveIndex && progressFraction >= entry.stampedMoveFraction))
    const minMove = isIncremental ? entry.stampedMoveIndex : 0
    const count = collectTileMoves(tileIdx, minMove, progressIndex)

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)
    gl.viewport(0, 0, ZOOM_TILE_RESOLUTION, ZOOM_TILE_RESOLUTION)
    gl.disable(gl.SCISSOR_TEST)
    gl.disable(gl.BLEND)
    gl.disable(gl.CULL_FACE)
    gl.enable(gl.DEPTH_TEST)
    gl.depthMask(true)

    if (!isIncremental) {
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, slot.heightTex, 0)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, slot.winnerTex, 0)
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1])
      gl.colorMask(true, true, true, true)
      gl.clearBufferfv(gl.COLOR, 0, clearHeightVec)
      gl.clearBufferuiv(gl.COLOR, 1, clearWinnerVec)
      gl.clearBufferfv(gl.DEPTH, 0, clearDepthVec)
    } else if (count > 0) {
      // Seed shared depth buffer from resident R32F heights before incremental GL_LESS stamp.
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, null, 0)
      gl.drawBuffers([gl.NONE])
      gl.colorMask(false, false, false, false)
      gl.depthFunc(gl.ALWAYS)

      gl.useProgram(seedProgram)
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, slot.heightTex)
      gl.uniform1i(seedLocs.uTileHeight, 0)
      gl.uniform1i(seedLocs.uTileResolution, ZOOM_TILE_RESOLUTION)
      gl.uniform1f(seedLocs.uStockBottomZ, grid.stockBottomZ)
      gl.uniform1f(seedLocs.uStockTopZ, grid.stockTopZ)

      gl.bindVertexArray(seedVao)
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)

      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, slot.heightTex, 0)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, slot.winnerTex, 0)
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1])
      gl.colorMask(true, true, true, true)
    }

    if (count > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, moveIndexVbo)
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, moveIndexCpuScratch.subarray(0, count))

      gl.depthFunc(gl.LESS)
      gl.useProgram(stampProgram)
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, moveTableGlTex)
      gl.uniform1i(stampLocs.uMoveTable, 0)
      gl.uniform4fv(stampLocs.uMoveTools, toolFlatVec4)
      if (stampLocs.uMoveToolAux) {
        gl.uniform4fv(stampLocs.uMoveToolAux, toolAuxFlatVec4)
      }
      gl.uniform1i(stampLocs.uMoveCurrent, progressIndex)
      gl.uniform1f(stampLocs.uMoveElapsed, progressFraction)
      gl.uniform2f(stampLocs.uTileOrigin, cand.x0, cand.y0)
      gl.uniform2f(stampLocs.uTileActiveSize, cand.activeWidth, cand.activeHeight)
      gl.uniform1i(stampLocs.uTileResolution, ZOOM_TILE_RESOLUTION)
      gl.uniform1f(stampLocs.uStockBottomZ, grid.stockBottomZ)
      gl.uniform1f(stampLocs.uStockTopZ, grid.stockTopZ)

      gl.bindVertexArray(stampVao)
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count)
    }

    entry.stampedMoveIndex = progressIndex
    entry.stampedMoveFraction = progressFraction
    entry.stampedArenaMoveCount = arena.moveCount
  }

  return {
    group,
    setProgress(index: number, fraction: number) {
      const clampedIndex = Math.max(0, Math.min(table.count, index))
      const clampedFraction = Math.max(0, Math.min(1, fraction))
      if (clampedIndex < progressIndex || (clampedIndex === progressIndex && clampedFraction < progressFraction)) {
        // Backward seek: resident tiles ahead of target progress must re-stamp cleanly.
        for (const entry of lru.values()) {
          if (
            entry.stampedMoveIndex > clampedIndex
            || (entry.stampedMoveIndex === clampedIndex && entry.stampedMoveFraction > clampedFraction)
          ) {
            entry.stampedMoveIndex = -1
            entry.stampedMoveFraction = 0
            entry.stampedArenaMoveCount = -1
          }
        }
      }
      progressIndex = clampedIndex
      progressFraction = clampedFraction
    },
    invalidate(region?: DirtyRegion) {
      if (!region) {
        lru.invalidateAll()
        return
      }
      const txMin = Math.max(0, Math.floor(region.colMin / ZOOM_TILE_CELLS))
      const txMax = Math.min(arena.tilesX - 1, Math.floor(region.colMax / ZOOM_TILE_CELLS))
      const tyMin = Math.max(0, Math.floor(region.rowMin / ZOOM_TILE_CELLS))
      const tyMax = Math.min(arena.tilesY - 1, Math.floor(region.rowMax / ZOOM_TILE_CELLS))
      for (let ty = tyMin; ty <= tyMax; ty += 1) {
        for (let tx = txMin; tx <= txMax; tx += 1) {
          lru.invalidateTile(`${tx},${ty}`)
        }
      }
    },
    update(activeRenderer: THREE.WebGLRenderer, camera: THREE.PerspectiveCamera) {
      if (disposed || gl.isContextLost()) return

      activeRenderer.getSize(viewportVec)
      const candidates = selectVisibleZoomTiles(grid, arena, camera, viewportVec.y, maxResident)

      for (const slot of allSlots) {
        slot.mesh.visible = false
      }

      if (candidates.length === 0) {
        activeTileCount = 0
        if (surfaceMask && prevActiveSignature !== '') {
          prevActiveSignature = ''
          surfaceMask.maskData.fill(0)
          surfaceMask.maskTexture.needsUpdate = true
        }
        return
      }

      let stampedAny = false
      let nextSignature = ''

      for (const cand of candidates) {
        nextSignature += `${cand.key};`
        const { entry } = lru.acquire(cand.key, cand.tx, cand.ty, createSlot)
        const needsStamp = entry.stampedMoveIndex !== progressIndex
          || entry.stampedMoveFraction !== progressFraction
          || entry.stampedArenaMoveCount !== arena.moveCount
        if (needsStamp) {
          stampEntry(entry, cand)
          stampedAny = true
        }

        const { material, mesh } = entry.slot
        ;(material.uniforms.uTileOrigin.value as THREE.Vector2).set(cand.x0, cand.y0)
        ;(material.uniforms.uTileActiveSize.value as THREE.Vector2).set(cand.activeWidth, cand.activeHeight)
        material.uniforms.uMoveCurrent.value = progressIndex
        material.uniforms.uMoveElapsed.value = progressFraction
        mesh.visible = true
      }

      activeTileCount = candidates.length
      if (surfaceMask && nextSignature !== prevActiveSignature) {
        prevActiveSignature = nextSignature
        surfaceMask.maskData.fill(0)
        for (const cand of candidates) {
          const idx = cand.ty * arena.tilesX + cand.tx
          if (idx >= 0 && idx < surfaceMask.maskData.length) {
            surfaceMask.maskData[idx] = 255
          }
        }
        surfaceMask.maskTexture.needsUpdate = true
      }
      if (stampedAny) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, null)
        gl.bindTexture(gl.TEXTURE_2D, null)
        gl.bindVertexArray(null)
        gl.bindBuffer(gl.ARRAY_BUFFER, null)
        activeRenderer.resetState()
      }
    },
    getStats(): ZoomTileCacheStats {
      return {
        activeTiles: activeTileCount,
        residentTiles: lru.size,
        maxTiles: lru.capacity,
        vramBytes: estimateZoomTileVramBytes(allSlots.length),
      }
    },
    dispose() {
      if (disposed) return
      disposed = true

      if (surfaceMask) {
        surfaceMask.material.fragmentShader = surfaceMask.originalFragmentShader
        delete surfaceMask.material.uniforms.uZoomTileMask
        delete surfaceMask.material.uniforms.uZoomTileCells
        surfaceMask.material.needsUpdate = true
        surfaceMask.maskTexture.dispose()
      }

      for (const slot of allSlots) {
        slot.mesh.removeFromParent()
        slot.material.dispose()
        slot.threeHeightTex.dispose()
        slot.threeWinnerTex.dispose()
        gl.deleteTexture(slot.heightTex)
        gl.deleteTexture(slot.winnerTex)
      }
      group.removeFromParent()
      allSlots.length = 0
      firstSlot = null
      lru.clear()

      sharedGeometry.dispose()
      ownedDisplayMoveTable?.dispose()

      gl.deleteFramebuffer(fbo)
      gl.deleteRenderbuffer(sharedDepthRbo)
      gl.deleteBuffer(quadVbo)
      gl.deleteBuffer(moveIndexVbo)
      gl.deleteVertexArray(stampVao)
      gl.deleteVertexArray(seedVao)
      if (ownsMoveTableGlTex) gl.deleteTexture(moveTableGlTex)
      renderer.resetState()
    },
  }
}
