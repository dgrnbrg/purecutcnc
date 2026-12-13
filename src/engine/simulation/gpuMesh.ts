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

import * as THREE from 'three'
import type { AroundFrame } from '../aroundFrame'
import { cloneToNonShared, isSharedArrayBufferView } from '../computePool/sharedMemory'
import { aroundBounds } from './aroundWrap'
import { createSimulationGrid } from './grid'
import {
  cellsSweptByCutter,
  classifyModelDeviation,
  modelDeviationRegions,
  releaseScrap,
  type ModelCellAllowances,
  type ModelDeviationClassification,
  type ModelDeviationRegion,
  type ModelDeviationTolerance,
} from './modelDeviation'
import {
  canUseGpuSimulation,
  createGpuPlaybackDriver,
  createGpuReplaySession,
  disposeCachedGpuReplayResources,
  getCachedGpuReplayProgramCount,
  type GpuReplayResourceCounts,
  type GpuReplaySession,
} from './gpuReplay'
import {
  createGpuVerifySession,
  disposeCachedGpuVerifyResources,
  getCachedGpuVerifyResourceCounts,
  rasterModelTargetHeightsGpuAsync,
  runGpuModelVerifyAsync,
  type GpuVerifyContext,
  type GpuVerifySession,
} from './gpuVerify'
import type { OutlineCorners } from './outlineCorners'
import type { DirtyRegion, SimulationGrid, SimulationReplayItem } from './types'
import type { WinnerShading } from './winnerShading'

export {
  canUseGpuSimulation,
  createGpuPlaybackDriver,
  createGpuReplaySession,
  createGpuVerifySession,
  disposeCachedGpuReplayResources,
  disposeCachedGpuVerifyResources,
  getCachedGpuReplayProgramCount,
  getCachedGpuVerifyResourceCounts,
  rasterModelTargetHeightsGpuAsync,
  runGpuModelVerifyAsync,
  type GpuVerifyContext,
}

export const gpuTestCreateSimulationGrid = createSimulationGrid

export function gpuTestCpuVerifyFromTarget(
  grid: SimulationGrid,
  target: Float32Array,
  allowances: ModelCellAllowances,
  tolerance: ModelDeviationTolerance,
  cellOperation: Int32Array,
  operationIds: readonly string[],
  items?: readonly SimulationReplayItem[],
): { classification: ModelDeviationClassification; regions: ModelDeviationRegion[] } {
  const classification = classifyModelDeviation(grid, target, allowances, tolerance)
  if (items && items.length > 0) {
    const swept = cellsSweptByCutter(grid, items)
    releaseScrap(grid, target, classification, cellOperation, swept, tolerance.vertical)
  }
  const regions = modelDeviationRegions(grid, target, classification, cellOperation, operationIds)
  return { classification, regions }
}

/**
 * Build a `DataTexture` backed by the grid's `topZ` Float32Array. The texture
 * uses a single RED channel so each texel stores one height value. The array is
 * shared — mutating `grid.topZ` and calling `texture.needsUpdate = true` (or
 * using `updateHeightfieldRegion`) pushes changes to the GPU.
 */
export function createHeightfieldTexture(grid: SimulationGrid): THREE.DataTexture {
  const initialData = isSharedArrayBufferView(grid.topZ) ? cloneToNonShared(grid.topZ) : grid.topZ
  const texture = new THREE.DataTexture(
    initialData,
    grid.cols,
    grid.rows,
    THREE.RedFormat,
    THREE.FloatType,
  )
  // NearestFilter is required: many mobile GPUs (including iPad) lack
  // OES_texture_float_linear, so LinearFilter on an R32F texture returns
  // garbage in vertex texture fetches. The heightfield is discrete (one
  // Z per cell) and vertices sit on cell corners, so nearest is correct.
  texture.minFilter = THREE.NearestFilter
  texture.magFilter = THREE.NearestFilter
  texture.needsUpdate = true
  return texture
}

/** One flat top quad per heightfield cell, with no shared vertices across cells.
 * A shared corner samples only one neighboring texel; on a one-cell-wide tab
 * it drags the other three corners to cut-through height and paints a false
 * sloped hole. Row instancing keeps the template O(cols) at high detail.
 * position encodes (column, x corner, y corner); gl_InstanceID supplies row.
 */
export function createStockPlaneGeometry(grid: SimulationGrid, frame?: AroundFrame): THREE.InstancedBufferGeometry {
  const geometry = new THREE.InstancedBufferGeometry()
  const positions = new Float32Array(grid.cols * 4 * 3)
  const indices = grid.cols * 4 <= 65535
    ? new Uint16Array(grid.cols * 6)
    : new Uint32Array(grid.cols * 6)
  for (let col = 0; col < grid.cols; col += 1) {
    const vertex = col * 4
    positions.set([
      col, 0, 0,
      col, 1, 0,
      col, 0, 1,
      col, 1, 1,
    ], vertex * 3)
    indices.set([vertex, vertex + 2, vertex + 1, vertex + 1, vertex + 2, vertex + 3], col * 6)
  }
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  geometry.setIndex(new THREE.BufferAttribute(indices, 1))
  geometry.instanceCount = grid.rows
  geometry.boundingBox = new THREE.Box3(
    new THREE.Vector3(grid.originX, grid.stockBottomZ, grid.originY),
    new THREE.Vector3(grid.originX + grid.cols * grid.cellSize, grid.stockTopZ, grid.originY + grid.rows * grid.cellSize),
  )
  // A bar's culling box follows the grid's radial envelope (`stockTopZ`), which
  // is the bar radius for a round blank and the corner radius for a square one;
  // the pivot stays `frame.radius`. A flat grid keeps its box above.
  if (frame) geometry.boundingBox = aroundBounds(grid, frame)
  geometry.boundingSphere = geometry.boundingBox.getBoundingSphere(new THREE.Sphere())
  return geometry
}

export function createStockPlaneGeometries(grid: SimulationGrid, frame?: AroundFrame): THREE.BufferGeometry[] {
  return [createStockPlaneGeometry(grid, frame)]
}

/**
 * Mark the whole heightfield texture as needing re-upload. Fallback path —
 * prefer `uploadHeightfieldRegion` during playback, which pushes only the
 * dirty rectangle.
 */
export function updateHeightfieldTexture(texture: THREE.DataTexture): void {
  texture.needsUpdate = true
}

/**
 * Upload only a dirty sub-rectangle of the heightfield to the GPU via
 * `texSubImage2D`, reading directly out of the shared `grid.topZ` array using
 * WebGL2 UNPACK_ROW_LENGTH / UNPACK_SKIP_* addressing. A full-grid re-upload
 * moves cols×rows×4 bytes every cutting frame (9 MB at detail 1500); the dirty
 * rect during playback is typically just the tool's footprint.
 *
 * Reaches for the renderer's live GL texture handle (`renderer.properties`) —
 * the same handle three uploads into. Returns false when that handle doesn't
 * exist yet (texture not rendered once) or the context is not WebGL2; callers
 * must then fall back to `updateHeightfieldTexture`. GL pixel-store state and
 * the active texture binding are restored before returning, so three's state
 * cache stays valid.
 */
export function uploadHeightfieldRegion(
  renderer: THREE.WebGLRenderer,
  texture: THREE.DataTexture,
  grid: SimulationGrid,
  region: DirtyRegion,
): boolean {
  const gl = renderer.getContext()
  if (!(gl instanceof WebGL2RenderingContext)) return false
  const uploaded = uploadTextureRegion(renderer, texture, grid.cols, grid.rows, region, gl.RED, gl.FLOAT, grid.topZ)
  if (!uploaded && isSharedArrayBufferView(grid.topZ)) {
    const imageData = (texture.image as { data?: unknown } | undefined)?.data
    if (imageData instanceof Float32Array && !isSharedArrayBufferView(imageData) && imageData.length === grid.topZ.length) {
      imageData.set(grid.topZ)
    }
  }
  return uploaded
}

let sharedUploadStagingBuffer = new ArrayBuffer(0)

function acquireNonSharedStagingBytes(neededBytes: number): ArrayBuffer {
  if (sharedUploadStagingBuffer.byteLength < neededBytes) {
    sharedUploadStagingBuffer = new ArrayBuffer(neededBytes)
  }
  return sharedUploadStagingBuffer
}

/**
 * Copy a dirty sub-rectangle from a `SharedArrayBuffer`-backed (or arbitrary)
 * `cols x rows` `ArrayBufferView` into a tightly packed non-shared staging view
 * safe for WebGL2 `texSubImage2D` (which throws `TypeError` on shared views).
 */
export function copyDirtyRectToNonSharedStaging(
  data: ArrayBufferView,
  cols: number,
  rows: number,
  region: DirtyRegion,
): {
  readonly view: ArrayBufferView
  readonly colMin: number
  readonly rowMin: number
  readonly width: number
  readonly height: number
  readonly bytesPerTexel: number
} {
  const colMin = Math.max(0, Math.min(region.colMin, cols - 1))
  const colMax = Math.max(colMin, Math.min(region.colMax, cols - 1))
  const rowMin = Math.max(0, Math.min(region.rowMin, rows - 1))
  const rowMax = Math.max(rowMin, Math.min(region.rowMax, rows - 1))
  const width = colMax - colMin + 1
  const height = rowMax - rowMin + 1
  const totalCells = Math.max(1, cols * rows)
  const bytesPerTexel = Math.max(1, Math.floor(data.byteLength / totalCells))
  const rowBytes = width * bytesPerTexel
  const neededBytes = rowBytes * height
  const stagingBuf = acquireNonSharedStagingBytes(neededBytes)

  if (data instanceof Float32Array) {
    const components = Math.max(1, Math.round(data.length / totalCells))
    const out = new Float32Array(stagingBuf, 0, width * height * components)
    const rowStride = width * components
    for (let r = 0; r < height; r += 1) {
      const srcStart = ((rowMin + r) * cols + colMin) * components
      out.set(data.subarray(srcStart, srcStart + rowStride), r * rowStride)
    }
    return { view: out, colMin, rowMin, width, height, bytesPerTexel }
  }

  if (data instanceof Uint8Array) {
    const components = Math.max(1, Math.round(data.length / totalCells))
    const out = new Uint8Array(stagingBuf, 0, width * height * components)
    const rowStride = width * components
    for (let r = 0; r < height; r += 1) {
      const srcStart = ((rowMin + r) * cols + colMin) * components
      out.set(data.subarray(srcStart, srcStart + rowStride), r * rowStride)
    }
    return { view: out, colMin, rowMin, width, height, bytesPerTexel }
  }

  if (data instanceof Uint32Array) {
    const components = Math.max(1, Math.round(data.length / totalCells))
    const out = new Uint32Array(stagingBuf, 0, width * height * components)
    const rowStride = width * components
    for (let r = 0; r < height; r += 1) {
      const srcStart = ((rowMin + r) * cols + colMin) * components
      out.set(data.subarray(srcStart, srcStart + rowStride), r * rowStride)
    }
    return { view: out, colMin, rowMin, width, height, bytesPerTexel }
  }

  const srcBytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
  const outBytes = new Uint8Array(stagingBuf, 0, neededBytes)
  for (let r = 0; r < height; r += 1) {
    const srcStart = ((rowMin + r) * cols + colMin) * bytesPerTexel
    outBytes.set(srcBytes.subarray(srcStart, srcStart + rowBytes), r * rowBytes)
  }
  return { view: outBytes, colMin, rowMin, width, height, bytesPerTexel }
}

/**
 * Upload a dirty sub-rectangle of any per-cell texture backed by a
 * `cols × rows` array — the heightfield, or a flat grid's edge crossings (RGBA
 * bytes, issue #973) — the same way `uploadHeightfieldRegion` does. Returns
 * false when the GL texture does not exist yet or the context is not WebGL2.
 */
export function uploadTextureRegion(
  renderer: THREE.WebGLRenderer,
  texture: THREE.DataTexture,
  cols: number,
  rows: number,
  region: DirtyRegion,
  format: number,
  type: number,
  data: ArrayBufferView,
): boolean {
  const gl = renderer.getContext()
  if (!(gl instanceof WebGL2RenderingContext) || gl.isContextLost()) {
    return false
  }

  const textureProperties = renderer.properties.get(texture) as { __webglTexture?: WebGLTexture }
  const glTexture = textureProperties.__webglTexture
  if (!glTexture) {
    return false
  }

  const colMin = Math.max(0, Math.min(region.colMin, cols - 1))
  const colMax = Math.max(colMin, Math.min(region.colMax, cols - 1))
  const rowMin = Math.max(0, Math.min(region.rowMin, rows - 1))
  const rowMax = Math.max(rowMin, Math.min(region.rowMax, rows - 1))
  const width = colMax - colMin + 1
  const height = rowMax - rowMin + 1

  const previousBinding = gl.getParameter(gl.TEXTURE_BINDING_2D) as WebGLTexture | null
  gl.bindTexture(gl.TEXTURE_2D, glTexture)
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false)
  if (isSharedArrayBufferView(data)) {
    const staged = copyDirtyRectToNonSharedStaging(data, cols, rows, region)
    const prevAlignment = gl.getParameter(gl.UNPACK_ALIGNMENT) as number
    const needsByteAlign = (staged.width * staged.bytesPerTexel) % 4 !== 0
    if (needsByteAlign) gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
    gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0)
    gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, 0)
    gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0)
    gl.texSubImage2D(gl.TEXTURE_2D, 0, staged.colMin, staged.rowMin, staged.width, staged.height, format, type, staged.view)
    if (needsByteAlign) gl.pixelStorei(gl.UNPACK_ALIGNMENT, prevAlignment)
  } else {
    gl.pixelStorei(gl.UNPACK_ROW_LENGTH, cols)
    gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, colMin)
    gl.pixelStorei(gl.UNPACK_SKIP_ROWS, rowMin)
    gl.texSubImage2D(gl.TEXTURE_2D, 0, colMin, rowMin, width, height, format, type, data)
    gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0)
    gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, 0)
    gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0)
  }
  gl.bindTexture(gl.TEXTURE_2D, previousBinding)
  return true
}

export interface GpuBoundStockTextures {
  readonly heightTexture: THREE.ExternalTexture
  readonly outlineTexture: THREE.ExternalTexture | null
  readonly winnerTexture: THREE.ExternalTexture | null
  readonly moveTableTexture: THREE.ExternalTexture | null
  dispose(): void
}

export function makeNearestExternalTexture(glTex: WebGLTexture, name: string): THREE.ExternalTexture {
  const tex = new THREE.ExternalTexture(glTex)
  tex.minFilter = THREE.NearestFilter
  tex.magFilter = THREE.NearestFilter
  tex.generateMipmaps = false
  tex.name = name
  return tex
}

export function disposeGpuBoundStockTextures(textures: GpuBoundStockTextures | null | undefined): void {
  if (!textures) return
  textures.heightTexture.dispose()
  textures.outlineTexture?.dispose()
  textures.winnerTexture?.dispose()
  textures.moveTableTexture?.dispose()
}

function setUniformOnObject(root: THREE.Object3D, key: string, value: unknown): void {
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh && obj.material instanceof THREE.ShaderMaterial) {
      if (key in obj.material.uniforms) {
        obj.material.uniforms[key].value = value
      }
    }
  })
}

export interface BindableStockScene {
  readonly surface: THREE.Object3D
  readonly boundary: THREE.Object3D
  readonly heightfieldTexture: THREE.Texture
  readonly outline: OutlineCorners | null
  readonly winners: WinnerShading | null
}

/**
 * Bind FBO-produced GPU simulation textures (`topZ`, `winners`, `moveTable`,
 * `outlineCorners`) directly into a `SimulationStockScene` via
 * `THREE.ExternalTexture`, eliminating CPU `texImage2D`/`texSubImage2D` uploads
 * on static builds and incremental forward seeks.
 */
export function bindGpuSimulationTextures(
  scene: BindableStockScene,
  session: GpuReplaySession,
  grid: Pick<SimulationGrid, 'moveTable'>,
): GpuBoundStockTextures {
  const heightTexture = makeNearestExternalTexture(session.topZTex, 'gpuSimTopZ')
  setUniformOnObject(scene.surface, 'uHeightfield', heightTexture)
  setUniformOnObject(scene.boundary, 'uHeightfield', heightTexture)
  scene.heightfieldTexture.dispose()

  let outlineTexture: THREE.ExternalTexture | null = null
  if (session.outlineCornersTex) {
    outlineTexture = makeNearestExternalTexture(session.outlineCornersTex, 'gpuSimOutlineCorners')
    setUniformOnObject(scene.surface, 'uOutlineCorners', outlineTexture)
    setUniformOnObject(scene.boundary, 'uOutlineCorners', outlineTexture)
    scene.outline?.dispose()
  }

  let winnerTexture: THREE.ExternalTexture | null = null
  let moveTableTexture: THREE.ExternalTexture | null = null
  if (scene.winners && session.hasWinners && session.winnersTex && scene.winners.bindExternalTextures) {
    winnerTexture = makeNearestExternalTexture(session.winnersTex, 'gpuSimWinners')
    moveTableTexture = makeNearestExternalTexture(session.moveTableTex, 'gpuSimMoveTable')
    scene.winners.bindExternalTextures(
      winnerTexture,
      moveTableTexture,
      session.moveCount,
      grid.moveTable?.tools,
    )
  }

  return {
    heightTexture,
    outlineTexture,
    winnerTexture,
    moveTableTexture,
    dispose() {
      heightTexture.dispose()
      outlineTexture?.dispose()
      winnerTexture?.dispose()
      moveTableTexture?.dispose()
    },
  }
}

export interface SimulationViewportDebugHooks {
  readonly getRenderer: () => THREE.WebGLRenderer | null
  readonly getStaticSession: () => GpuReplaySession | null
  readonly getPlaybackSession: () => GpuReplaySession | null
  readonly getVerifySession?: () => GpuVerifySession | null
}

export interface SimulationGpuDebugSnapshot {
  readonly rendererTextures: number
  readonly rendererGeometries: number
  readonly staticResources: GpuReplayResourceCounts | null
  readonly playbackResources: GpuReplayResourceCounts | null
  readonly verifyResources: GpuReplayResourceCounts | null
}

let activeViewportDebugHooks: SimulationViewportDebugHooks | null = null

export function registerSimulationViewportDebug(hooks: SimulationViewportDebugHooks | null): void {
  activeViewportDebugHooks = hooks
}

export function getSimulationGpuDebugSnapshot(): SimulationGpuDebugSnapshot | null {
  if (!activeViewportDebugHooks) return null
  const renderer = activeViewportDebugHooks.getRenderer()
  return {
    rendererTextures: renderer ? renderer.info.memory.textures : 0,
    rendererGeometries: renderer ? renderer.info.memory.geometries : 0,
    staticResources: activeViewportDebugHooks.getStaticSession()?.getLiveResourceCounts() ?? null,
    playbackResources: activeViewportDebugHooks.getPlaybackSession()?.getLiveResourceCounts() ?? null,
    verifyResources: activeViewportDebugHooks.getVerifySession?.()?.getLiveResourceCounts() ?? null,
  }
}
