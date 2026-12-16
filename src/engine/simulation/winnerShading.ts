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
 * GPU data for winner-move shading (issue #1209): the per-cell winner texture
 * (R32UI, uploaded with the heightfield's dirty region) and the move table
 * texture (RGBA32F, two texels per move, uploaded once). The surface material
 * reads them through `uniforms`; `winnerShader.ts` holds the GLSL.
 *
 * `createWinnerShading` returns null — and the scene keeps today's shader —
 * when the grid records no winners, or when the table would not fit WebGL2's
 * guaranteed texture size (`MOVE_TABLE_TEXTURE_MAX_ROWS`). The second case is
 * logged once with the move count, so a very long program says why.
 */

import * as THREE from 'three'
import { uploadTextureRegion } from './gpuMesh'
import { MOVE_TABLE_MAX_TOOLS, packMoveTableTextureData, type MoveTableTool } from './moveTable'
import type { DirtyRegion, SimulationGrid } from './types'
import { MOVE_TABLE_TEXTURE_MAX_ROWS, MOVE_TABLE_TEXTURE_WIDTH } from './winnerShader'

export interface WinnerShading {
  /** The surface material's extra uniforms; shared objects, so updates show. */
  uniforms: Record<string, THREE.IUniform>
  /** Mark winners stale after a heightfield upload (the whole grid without a region). */
  invalidate(region?: DirtyRegion): void
  /** Upload stale winners before a draw. */
  update(renderer: THREE.WebGLRenderer): void
  /** Playback progress through the move table (`PlaybackController.getWinnerProgress`). */
  setProgress(index: number, fraction: number): void
  /** Bind GPU-resident winner/move-table textures without CPU uploads (Plan C2). */
  bindExternalTextures?(
    winnerTexture: THREE.Texture,
    moveTableTexture: THREE.Texture,
    moveCount?: number,
    tools?: readonly MoveTableTool[],
  ): void
  dispose(): void
}

export interface CreateWinnerShadingOptions {
  /** Pre-existing GPU-resident `R32UI` winner texture (`THREE.ExternalTexture`). */
  externalWinnerTexture?: THREE.Texture
  /** Pre-existing GPU-resident `RGBA32F` move-table texture (`THREE.ExternalTexture`). */
  externalMoveTableTexture?: THREE.Texture
}

/**
 * Pure numeric tuple for `uMoveTools[slot]`:
 * `[code, radius, invSlope, tipRadius]`. Shared by `moveToolUniform` and
 * `gpuReplay.ts` so cutter uniforms have a single source of truth (Seam 3).
 */
export function packMoveToolUniformTuple(tool: MoveTableTool | undefined): [number, number, number, number] {
  if (!tool) return [0, 0, 0, 0]
  if (tool.toolType === 'tapered_ball_endmill' && tool.taperedBall) {
    return [5, tool.toolRadius, tool.taperedBall.cotBeta, tool.taperedBall.tipRadius]
  }
  const code = tool.toolType === 'ball_endmill' ? 1 : tool.toolType === 'v_bit' ? 2 : tool.toolType === 'plasma' ? 3 : 0
  let invSlope = 0
  if (tool.toolType === 'v_bit') {
    const angle = Math.max(1, Math.min(179, tool.vBitAngle ?? 60))
    const slope = Math.tan((angle * Math.PI) / 360)
    invSlope = slope > 1e-9 ? 1 / slope : 0
  }
  return [code, tool.toolRadius, invSlope, 0]
}

/**
 * Pure numeric tuple for `uMoveToolAux[slot]`:
 * `[cuttingLength, fluteTopRadius, 0, 0]`. Shared by `moveToolAuxUniform`,
 * `gpuReplay.ts`, and `zoomTileCache.ts`.
 */
export function packMoveToolAuxTuple(tool: MoveTableTool | undefined): [number, number, number, number] {
  if (!tool) return [1e30, 0, 0, 0]
  if (tool.toolType === 'tapered_ball_endmill' && tool.taperedBall) {
    return [tool.taperedBall.cuttingLength, tool.taperedBall.fluteTopRadius, 0, 0]
  }
  return [1e30, tool.toolRadius, 0, 0]
}

export function packToolsFlat(tools: readonly MoveTableTool[]): {
  flat: Float32Array
  auxFlat: Float32Array
  maxRadius: number
} {
  const flat = new Float32Array(MOVE_TABLE_MAX_TOOLS * 4)
  const auxFlat = new Float32Array(MOVE_TABLE_MAX_TOOLS * 4)
  let maxRadius = 0
  for (let i = 0; i < MOVE_TABLE_MAX_TOOLS; i += 1) {
    const [c, r, s, tip] = packMoveToolUniformTuple(tools[i])
    flat[i * 4] = c
    flat[i * 4 + 1] = r
    flat[i * 4 + 2] = s
    flat[i * 4 + 3] = tip
    const [cutLen, fluteTop, z, w] = packMoveToolAuxTuple(tools[i])
    auxFlat[i * 4] = cutLen
    auxFlat[i * 4 + 1] = fluteTop
    auxFlat[i * 4 + 2] = z
    auxFlat[i * 4 + 3] = w
    if (r > maxRadius) maxRadius = r
  }
  return { flat, auxFlat, maxRadius: Math.max(maxRadius, 1e-4) }
}

/**
 * The tool slot's shader profile:
 * (code, radius, V-bit/cone inverse slope, tapered-ball tip radius).
 * Existing cutters keep `.w = 0.0`; `tapered_ball_endmill` packs
 * `(5.0, R_shank, cot(beta), r_tip)`.
 */
export function moveToolUniform(tool: MoveTableTool | undefined): THREE.Vector4 {
  const [code, radius, invSlope, tipRadius] = packMoveToolUniformTuple(tool)
  return new THREE.Vector4(code, radius, invSlope, tipRadius)
}

/**
 * The tool slot's auxiliary shader parameters:
 * `(cuttingLength, fluteTopRadius, 0, 0)` for tapered-ball shank shoulder
 * clamping.
 */
export function moveToolAuxUniform(tool: MoveTableTool | undefined): THREE.Vector4 {
  const [cuttingLength, fluteTopRadius, z, w] = packMoveToolAuxTuple(tool)
  return new THREE.Vector4(cuttingLength, fluteTopRadius, z, w)
}

let loggedTooLarge = false

export function createWinnerShading(grid: SimulationGrid, options: CreateWinnerShadingOptions = {}): WinnerShading | null {
  const winners = grid.winners
  const table = grid.moveTable
  if ((!winners && !options.externalWinnerTexture) || !table || grid.wrap || grid.profiledCutterReplay) return null

  const rows = Math.max(1, Math.ceil((table.count * 2) / MOVE_TABLE_TEXTURE_WIDTH))
  if (rows > MOVE_TABLE_TEXTURE_MAX_ROWS) {
    if (!loggedTooLarge) {
      loggedTooLarge = true
      console.info(`Simulation: ${table.count} moves exceed the sub-cell shading table; using cell-sampled shading.`)
    }
    return null
  }

  let tableTexture: THREE.Texture | null = options.externalMoveTableTexture ?? null
  let ownsTableTexture = false
  if (!tableTexture) {
    const { data: tableData } = packMoveTableTextureData(table, MOVE_TABLE_TEXTURE_WIDTH)
    const cpuTableTex = new THREE.DataTexture(tableData, MOVE_TABLE_TEXTURE_WIDTH, rows, THREE.RGBAFormat, THREE.FloatType)
    cpuTableTex.minFilter = THREE.NearestFilter
    cpuTableTex.magFilter = THREE.NearestFilter
    cpuTableTex.name = 'simulationMoveTable'
    cpuTableTex.needsUpdate = true
    tableTexture = cpuTableTex
    ownsTableTexture = true
  }

  let winnerTexture: THREE.Texture | null = options.externalWinnerTexture ?? null
  let ownsWinnerTexture = false
  if (!winnerTexture) {
    if (!winners) return null
    const cpuWinnerTex = new THREE.DataTexture(winners, grid.cols, grid.rows, THREE.RedIntegerFormat, THREE.UnsignedIntType)
    cpuWinnerTex.internalFormat = 'R32UI'
    cpuWinnerTex.minFilter = THREE.NearestFilter
    cpuWinnerTex.magFilter = THREE.NearestFilter
    cpuWinnerTex.name = 'simulationWinners'
    cpuWinnerTex.needsUpdate = true
    winnerTexture = cpuWinnerTex
    ownsWinnerTexture = true
  }

  const tools = Array.from({ length: MOVE_TABLE_MAX_TOOLS }, (_, slot) => moveToolUniform(table.tools[slot]))
  const toolAux = Array.from({ length: MOVE_TABLE_MAX_TOOLS }, (_, slot) => moveToolAuxUniform(table.tools[slot]))
  const uniforms: Record<string, THREE.IUniform> = {
    uWinners: { value: winnerTexture },
    uMoveTable: { value: tableTexture },
    uMoveTools: { value: tools },
    uMoveToolAux: { value: toolAux },
    uMoveCount: { value: table.count },
    uMoveCurrent: { value: table.count },
    uMoveElapsed: { value: 1 },
  }

  let externalBacked = Boolean(options.externalWinnerTexture && options.externalMoveTableTexture)
  let stale: DirtyRegion | null = null
  let whole = false
  return {
    uniforms,
    invalidate(region?: DirtyRegion) {
      if (externalBacked) return
      if (!region) {
        whole = true
        return
      }
      stale = stale
        ? {
            colMin: Math.min(stale.colMin, region.colMin),
            colMax: Math.max(stale.colMax, region.colMax),
            rowMin: Math.min(stale.rowMin, region.rowMin),
            rowMax: Math.max(stale.rowMax, region.rowMax),
          }
        : { ...region }
    },
    update(renderer: THREE.WebGLRenderer) {
      if (externalBacked || (!whole && !stale) || !winners) return
      const gl = renderer.getContext()
      const uploaded = !whole && stale !== null && gl instanceof WebGL2RenderingContext && winnerTexture instanceof THREE.DataTexture && uploadTextureRegion(
        renderer, winnerTexture, grid.cols, grid.rows, stale, gl.RED_INTEGER, gl.UNSIGNED_INT, winners,
      )
      // No GL texture yet, or a whole-grid change: three uploads it all on use.
      if (!uploaded && winnerTexture instanceof THREE.DataTexture) winnerTexture.needsUpdate = true
      stale = null
      whole = false
    },
    setProgress(index: number, fraction: number) {
      uniforms.uMoveCurrent.value = index
      uniforms.uMoveElapsed.value = fraction
    },
    bindExternalTextures(
      nextWinnerTex: THREE.Texture,
      nextMoveTableTex: THREE.Texture,
      moveCount?: number,
      nextTools?: readonly MoveTableTool[],
    ) {
      if (ownsWinnerTexture && winnerTexture && winnerTexture !== nextWinnerTex) {
        winnerTexture.dispose()
        ownsWinnerTexture = false
      }
      if (ownsTableTexture && tableTexture && tableTexture !== nextMoveTableTex) {
        tableTexture.dispose()
        ownsTableTexture = false
      }
      winnerTexture = nextWinnerTex
      tableTexture = nextMoveTableTex
      externalBacked = true
      stale = null
      whole = false
      uniforms.uWinners.value = nextWinnerTex
      uniforms.uMoveTable.value = nextMoveTableTex
      if (moveCount !== undefined) {
        uniforms.uMoveCount.value = moveCount
      }
      if (nextTools) {
        const uniformTools = uniforms.uMoveTools.value as THREE.Vector4[]
        const uniformToolAux = uniforms.uMoveToolAux.value as THREE.Vector4[]
        for (let slot = 0; slot < MOVE_TABLE_MAX_TOOLS; slot += 1) {
          const [code, radius, invSlope, tipRadius] = packMoveToolUniformTuple(nextTools[slot])
          uniformTools[slot].set(code, radius, invSlope, tipRadius)
          const [cuttingLength, fluteTopRadius, z, w] = packMoveToolAuxTuple(nextTools[slot])
          uniformToolAux[slot].set(cuttingLength, fluteTopRadius, z, w)
        }
      }
    },
    dispose() {
      if (ownsWinnerTexture) winnerTexture?.dispose()
      if (ownsTableTexture) tableTexture?.dispose()
    },
  }
}
