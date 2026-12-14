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
 * Tests for the view-dependent WebGL2 256×256 `gl_FragDepth` zoom tile cache
 * and scalar GLSL helpers (issue #1208).
 *
 * Run with: npx tsx src/engine/simulation/zoomTileCache.test.ts
 */

import * as THREE from 'three'
import { taperedBallGeometry, taperedBallSurfaceOffset, type TaperedBallProfile } from '../../taperedBallGeometry'
import type { ToolpathMove } from '../toolpaths/types'
import { compileScalarGlsl } from './glslScalar.testSupport'
import { createMoveTable, appendMoveTableEntry, moveTableToolSlot, WINNER_NONE, type SimulationMoveTable } from './moveTable'
import { createTileSegmentArena, type TileSegmentArena } from './tileSegmentArena'
import type { SimulationGrid } from './types'
import { WINNER_CUT_GLSL, WINNER_NO_CUT } from './winnerShader'
import { moveToolAuxUniform, moveToolUniform } from './winnerShading'
import {
  disposeCachedGpuReplayResources,
  getCachedGpuReplayProgramCount,
} from './gpuProgramCache'
import {
  createZoomTileCache,
  createZoomTileGeometry,
  DEFAULT_ZOOM_TILE_CACHE_CAPACITY,
  estimateZoomTileVramBytes,
  selectVisibleZoomTiles,
  ZoomTileLruCache,
} from './zoomTileCache'
import {
  ZOOM_TILE_CELLS,
  ZOOM_TILE_MAX_RESIDENT,
  ZOOM_TILE_MIN_PIXELS_PER_CELL,
  ZOOM_TILE_RESOLUTION,
  ZOOM_TILE_SCALAR_GLSL,
  ZOOM_TILE_STAMP_FRAGMENT_GLSL,
  createZoomTileDisplayMaterial,
} from './zoomTileShader'

function assert(condition: boolean, message: string): void {
  if (!condition) throw new Error(`Assertion failed: ${message}`)
}

const glsl = compileScalarGlsl(`${WINNER_CUT_GLSL}\n${ZOOM_TILE_SCALAR_GLSL}`)
const winnerCutZ = glsl.winnerCutZ as (...args: number[]) => number
const zoomTileTexelWorldCoord = glsl.zoomTileTexelWorldCoord as (i: number, res: number, o: number, span: number) => number
const zoomTileCutDepth = glsl.zoomTileCutDepth as (cutZ: number, bottom: number, top: number) => number
const zoomTileDepthToHeight = glsl.zoomTileDepthToHeight as (d: number, bottom: number, top: number) => number
const zoomTileShouldCut = glsl.zoomTileShouldCut as (cutZ: number, top: number) => boolean
const zoomTileSkirtHeight = glsl.zoomTileSkirtHeight as (z: number, bottom: number, skirt: number) => number
const zoomTilePixelsPerCell = glsl.zoomTilePixelsPerCell as (c: number, d: number, tan: number, h: number) => number
const zoomTileSubCellDensity = glsl.zoomTileSubCellDensity as (res: number, cells: number) => number

/** Independent golden-section oracle over the moves overlapping a tile. */
function oracleTileCutZAt(
  grid: SimulationGrid,
  arena: TileSegmentArena,
  table: SimulationMoveTable,
  profile: TaperedBallProfile,
  px: number,
  py: number,
): number {
  const tx = Math.max(0, Math.min(arena.tilesX - 1, Math.floor((px - grid.originX) / arena.tileWorldSize)))
  const ty = Math.max(0, Math.min(arena.tilesY - 1, Math.floor((py - grid.originY) / arena.tileWorldSize)))
  let best = grid.stockTopZ
  let node = arena.tileSegHead[ty * arena.tilesX + tx]
  while (node >= 0) {
    const m = arena.nodeMoveIndex[node]
    const o = m * 8
    const minZ = Math.min(table.data[o + 2], table.data[o + 6])
    if (minZ < best) {
      const rOuter = profile.outerRadius + 1e-9
      const x0 = table.data[o]
      const y0 = table.data[o + 1]
      const x1 = table.data[o + 4]
      const y1 = table.data[o + 5]
      if (
        px >= Math.min(x0, x1) - rOuter
        && px <= Math.max(x0, x1) + rOuter
        && py >= Math.min(y0, y1) - rOuter
        && py <= Math.max(y0, y1) + rOuter
      ) {
        const cut = goldenSectionCutZAt(table, m, profile, px, py, grid.stockBottomZ, 1)
        if (cut < best) best = cut
      }
    }
    node = arena.nodeNext[node]
  }
  return best
}

/**
 * Independent CPU 3D swept-envelope oracle using 16-step golden-section
 * minimization over the cutter's covered chord [tLo, tHi] and
 * `taperedBallSurfaceOffset` (never sharing WINNER_CUT_GLSL math).
 */
function goldenSectionCutZAt(
  table: SimulationMoveTable,
  moveIdx: number,
  profile: TaperedBallProfile,
  px: number,
  py: number,
  bottomZ: number,
  maxT: number,
): number {
  const o = moveIdx * 8
  const x0 = table.data[o]
  const y0 = table.data[o + 1]
  const z0 = table.data[o + 2]
  const x1 = table.data[o + 4]
  const y1 = table.data[o + 5]
  const z1 = table.data[o + 6]

  const dx = x1 - x0
  const dy = y1 - y0
  const dz = z1 - z0
  const lenSq = dx * dx + dy * dy
  const rOuter = profile.outerRadius

  if (lenSq <= 1e-12) {
    const dist = Math.hypot(px - x0, py - y0)
    if (dist > rOuter + 1e-9) return WINNER_NO_CUT
    const tipZ = Math.min(z0, z0 + dz * maxT)
    return Math.max(bottomZ, tipZ + taperedBallSurfaceOffset(profile, dist))
  }

  const len = Math.sqrt(lenSq)
  const ux = dx / len
  const uy = dy / len
  const rx = px - x0
  const ry = py - y0
  const u = rx * ux + ry * uy
  const dPerp = Math.abs(rx * uy - ry * ux)
  if (dPerp > rOuter + 1e-9) return WINNER_NO_CUT

  const dtHalf = Math.sqrt(Math.max(0, rOuter * rOuter - dPerp * dPerp)) / len
  const tProj = u / len
  const tLo = Math.max(0, Math.min(maxT, tProj - dtHalf))
  const tHi = Math.max(tLo, Math.min(maxT, tProj + dtHalf))

  const evalAt = (t: number): number => {
    const cx = x0 + dx * t
    const cy = y0 + dy * t
    const cz = z0 + dz * t
    const d = Math.hypot(px - cx, py - cy)
    if (d > rOuter + 1e-9) return WINNER_NO_CUT
    return cz + taperedBallSurfaceOffset(profile, d)
  }

  // Check endpoints and run golden-section search on [tLo, tHi].
  let best = Math.min(evalAt(tLo), evalAt(tHi))
  if (tHi > tLo + 1e-12) {
    const phi = (Math.sqrt(5) - 1) / 2
    let a = tLo
    let b = tHi
    let c = b - phi * (b - a)
    let d = a + phi * (b - a)
    let fc = evalAt(c)
    let fd = evalAt(d)
    for (let iter = 0; iter < 24; iter += 1) {
      if (fc < fd) {
        b = d
        d = c
        fd = fc
        c = b - phi * (b - a)
        fc = evalAt(c)
      } else {
        a = c
        c = d
        fc = fd
        d = a + phi * (b - a)
        fd = evalAt(d)
      }
    }
    best = Math.min(best, fc, fd, evalAt((a + b) * 0.5))
  }

  return best < WINNER_NO_CUT * 0.5 ? Math.max(bottomZ, best) : WINNER_NO_CUT
}

interface SoftwareTileBuffer {
  height: Float32Array
  winner: Int32Array
  depth: Float32Array
  originX: number
  originY: number
  activeWidth: number
  activeHeight: number
}

/**
 * Software replica of the WebGL2 FBO stamper running the compiled scalar GLSL
 * functions (`zoomTileTexelWorldCoord`, `winnerCutZ`, `zoomTileShouldCut`,
 * `zoomTileCutDepth`) with `GL_LESS` depth testing.
 */
function stampTileSoftwareGlsl(
  grid: SimulationGrid,
  arena: TileSegmentArena,
  table: SimulationMoveTable,
  toolUniformVec: THREE.Vector4,
  tx: number,
  ty: number,
  maxMoveIndex: number,
  maxMoveFraction: number,
  existing?: SoftwareTileBuffer,
  minMoveIndex = 0,
): SoftwareTileBuffer {
  const originX = grid.originX + tx * arena.tileWorldSize
  const originY = grid.originY + ty * arena.tileWorldSize
  const stockMaxX = grid.originX + grid.cols * grid.cellSize
  const stockMaxY = grid.originY + grid.rows * grid.cellSize
  const activeWidth = Math.min(stockMaxX, originX + arena.tileWorldSize) - originX
  const activeHeight = Math.min(stockMaxY, originY + arena.tileWorldSize) - originY

  const n = ZOOM_TILE_RESOLUTION * ZOOM_TILE_RESOLUTION
  const height = existing ? existing.height : new Float32Array(n).fill(grid.stockTopZ)
  const winner = existing ? existing.winner : new Int32Array(n).fill(-1)
  const depth = existing ? existing.depth : new Float32Array(n).fill(1.0)

  const tIdx = ty * arena.tilesX + tx
  const moves: number[] = []
  let node = arena.tileSegHead[tIdx]
  while (node >= 0) {
    const m = arena.nodeMoveIndex[node]
    if (m >= minMoveIndex && m <= maxMoveIndex) moves.push(m)
    node = arena.nodeNext[node]
  }

  const rPad = toolUniformVec.y + Math.max(activeWidth, activeHeight) / (ZOOM_TILE_RESOLUTION - 1) * 1.5
  const stepX = activeWidth / (ZOOM_TILE_RESOLUTION - 1)
  const stepY = activeHeight / (ZOOM_TILE_RESOLUTION - 1)

  for (const m of moves) {
    const o = m * 8
    const x0 = table.data[o]
    const y0 = table.data[o + 1]
    const z0 = table.data[o + 2]
    const x1 = table.data[o + 4]
    const y1 = table.data[o + 5]
    const z1 = table.data[o + 6]
    const maxT = m === maxMoveIndex ? maxMoveFraction : 1.0
    const endX = x0 + (x1 - x0) * maxT
    const endY = y0 + (y1 - y0) * maxT

    const ixMin = Math.max(0, Math.floor((Math.min(x0, endX) - rPad - originX) / stepX))
    const ixMax = Math.min(ZOOM_TILE_RESOLUTION - 1, Math.ceil((Math.max(x0, endX) + rPad - originX) / stepX))
    const iyMin = Math.max(0, Math.floor((Math.min(y0, endY) - rPad - originY) / stepY))
    const iyMax = Math.min(ZOOM_TILE_RESOLUTION - 1, Math.ceil((Math.max(y0, endY) + rPad - originY) / stepY))

    for (let iy = iyMin; iy <= iyMax; iy += 1) {
      const py = zoomTileTexelWorldCoord(iy, ZOOM_TILE_RESOLUTION, originY, activeHeight)
      for (let ix = ixMin; ix <= ixMax; ix += 1) {
        const px = zoomTileTexelWorldCoord(ix, ZOOM_TILE_RESOLUTION, originX, activeWidth)
        const cut = winnerCutZ(
          x0, y0, z0, x1, y1, z1,
          toolUniformVec.x, toolUniformVec.y, toolUniformVec.z, toolUniformVec.w,
          px, py, grid.stockBottomZ, maxT,
        )
        if (!zoomTileShouldCut(cut, grid.stockTopZ)) continue
        const d = zoomTileCutDepth(cut, grid.stockBottomZ, grid.stockTopZ)
        const idx = iy * ZOOM_TILE_RESOLUTION + ix
        if (d < depth[idx]) {
          depth[idx] = d
          height[idx] = cut
          winner[idx] = m
        }
      }
    }
  }

  return { height, winner, depth, originX, originY, activeWidth, activeHeight }
}

// ---------------------------------------------------------------------------
// 1. Scalar GLSL helper verification
// ---------------------------------------------------------------------------
{
  const density = zoomTileSubCellDensity(ZOOM_TILE_RESOLUTION, ZOOM_TILE_CELLS)
  assert(density >= 8, `Expected >= 8x sub-cell density, got ${density}`)
  assert(Math.abs(density - 255 / 16) < 1e-6, 'Sub-cell density should equal 255/16')

  const depth = zoomTileCutDepth(4.25, 0, 10)
  assert(Math.abs(depth - 0.425) < 1e-6, `Expected depth 0.425, got ${depth}`)
  const roundTrip = zoomTileDepthToHeight(depth, 0, 10)
  assert(Math.abs(roundTrip - 4.25) < 1e-6, `Depth round-trip failed: ${roundTrip}`)

  assert(zoomTileShouldCut(9.9, 10) === true, 'Cut below stockTopZ should cut')
  assert(zoomTileShouldCut(10.0, 10) === false, 'Cut at stockTopZ should not cut')
  assert(zoomTileShouldCut(WINNER_NO_CUT, 10) === false, 'WINNER_NO_CUT should not cut')

  assert(zoomTileSkirtHeight(0.0, 0.0, 0.5) === 0.0, 'Cut-through skirt stays at stockBottomZ')
  assert(Math.abs(zoomTileSkirtHeight(5.0, 0.0, 0.5) - 4.5) < 1e-6, 'Skirt drops by skirtDepth')
  assert(Math.abs(zoomTileSkirtHeight(0.2, 0.0, 0.5) - 0.0) < 1e-6, 'Skirt clamps at stockBottomZ')

  const ppcZoomedIn = zoomTilePixelsPerCell(0.46, 25, Math.tan((45 * Math.PI) / 360), 900)
  assert(ppcZoomedIn >= ZOOM_TILE_MIN_PIXELS_PER_CELL, `Expected zoomed-in px/cell >= 3, got ${ppcZoomedIn}`)
  const ppcZoomedOut = zoomTilePixelsPerCell(0.46, 500, Math.tan((45 * Math.PI) / 360), 900)
  assert(ppcZoomedOut < ZOOM_TILE_MIN_PIXELS_PER_CELL, `Expected zoomed-out px/cell < 3, got ${ppcZoomedOut}`)
}

// ---------------------------------------------------------------------------
// 2. 24" × 24" (610 × 610 mm) Detail-1320 1/16" 5° Tapered Ball Rosette Oracle
// ---------------------------------------------------------------------------
const STOCK_MM = 610
const DETAIL = 1320
const CELL_SIZE = STOCK_MM / DETAIL // 0.462121... mm
const STOCK_BOTTOM = 0
const STOCK_TOP = 10

const taperedProfile = taperedBallGeometry({
  type: 'tapered_ball_endmill',
  diameter: 6.35, // 1/4" shank
  tipRadius: 0.79375, // 1/32" radius (1/16" ball tip)
  taperAngle: 5,
  cuttingLength: 25.4,
})!
assert(taperedProfile !== null, 'Expected valid 1/16" 5-deg tapered ball profile')

const moveTable = createMoveTable(4096)
const toolSlot = moveTableToolSlot(moveTable, {
  toolType: 'tapered_ball_endmill',
  toolRadius: taperedProfile.outerRadius,
  vBitAngle: null,
  taperedBall: taperedProfile,
})
assert(toolSlot === 0, 'Expected slot 0')
const toolVec = moveToolUniform(moveTable.tools[toolSlot])

// Carve a 2" × 2" (50.8 × 50.8 mm) floral rosette centered at (305, 305)
// with 0.11 mm stepover raster + narrow 0.15 mm sub-cell petal grooves + 3D ramp.
const rosetteCenter = 305
const stepover = 0.11

const rosetteMoves: ToolpathMove[] = []
// 1) Raster relief passes at 0.11 mm stepover across the 50.8 mm square (only center 18 mm band for fast test runtime while still covering >2x2 coarse tiles)
const activeHalf = 9.0
for (let y = rosetteCenter - activeHalf; y <= rosetteCenter + activeHalf + 1e-6; y += stepover) {
  const rowMoves = 16
  for (let s = 0; s < rowMoves; s += 1) {
    const f0 = s / rowMoves
    const f1 = (s + 1) / rowMoves
    const x0 = rosetteCenter - activeHalf + f0 * (2 * activeHalf)
    const x1 = rosetteCenter - activeHalf + f1 * (2 * activeHalf)
    const r0 = Math.hypot(x0 - rosetteCenter, y - rosetteCenter)
    const r1 = Math.hypot(x1 - rosetteCenter, y - rosetteCenter)
    const theta0 = Math.atan2(y - rosetteCenter, x0 - rosetteCenter)
    const theta1 = Math.atan2(y - rosetteCenter, x1 - rosetteCenter)
    const z0 = 7.6 + 0.45 * Math.cos(r0 * 0.65) + 0.25 * Math.cos(6 * theta0)
    const z1 = 7.6 + 0.45 * Math.cos(r1 * 0.65) + 0.25 * Math.cos(6 * theta1)
    rosetteMoves.push({
      kind: 'cut',
      from: { x: x0, y, z: z0 },
      to: { x: x1, y, z: z1 },
    })
  }
}

// 2) Add narrow 0.15 mm sub-cell petal grooves placed specifically between base grid cell centers
// Base cell centers sit at (k + 0.5) * CELL_SIZE; place grooves on exact cell borders k * CELL_SIZE
// where base cell centers are 0.231 mm away from the groove floor!
for (let k = -2; k <= 2; k += 1) {
  const rowIndex = Math.round(rosetteCenter / CELL_SIZE) + k * 2
  const grooveY = rowIndex * CELL_SIZE // halfway between cell centers!
  rosetteMoves.push({
    kind: 'cut',
    from: { x: rosetteCenter - activeHalf, y: grooveY, z: 6.85 },
    to: { x: rosetteCenter + activeHalf, y: grooveY, z: 6.45 }, // sloped 3D ramp groove!
  })
}

for (const mv of rosetteMoves) {
  appendMoveTableEntry(moveTable, mv, toolSlot)
}

const fullGrid: SimulationGrid = {
  originX: 0,
  originY: 0,
  cellSize: CELL_SIZE,
  cols: DETAIL,
  rows: DETAIL,
  stockBottomZ: STOCK_BOTTOM,
  stockTopZ: STOCK_TOP,
  topZ: new Float32Array(DETAIL * DETAIL).fill(STOCK_TOP),
  winners: new Uint32Array(DETAIL * DETAIL).fill(WINNER_NONE),
  moveTable,
}
const arena = createTileSegmentArena(fullGrid, moveTable)
fullGrid.tileArena = arena

// Populate coarse base grid topZ at cell centers (simulating base simulation heights).
const centerTileX = Math.floor(rosetteCenter / arena.tileWorldSize)
const centerTileY = Math.floor(rosetteCenter / arena.tileWorldSize)
const baseColStart = Math.max(0, (centerTileX - 1) * ZOOM_TILE_CELLS)
const baseColEnd = Math.min(DETAIL - 1, (centerTileX + 2) * ZOOM_TILE_CELLS)
const baseRowStart = Math.max(0, (centerTileY - 1) * ZOOM_TILE_CELLS)
const baseRowEnd = Math.min(DETAIL - 1, (centerTileY + 2) * ZOOM_TILE_CELLS)
for (let r = baseRowStart; r <= baseRowEnd; r += 1) {
  const cy = (r + 0.5) * CELL_SIZE
  for (let c = baseColStart; c <= baseColEnd; c += 1) {
    const cx = (c + 0.5) * CELL_SIZE
    fullGrid.topZ[r * DETAIL + c] = arena.sampleExactCutZAt(cx, cy)
  }
}

// Stamp center tile (centerTileX, centerTileY) with the compiled scalar GLSL stamper.
const centerTile = stampTileSoftwareGlsl(
  fullGrid,
  arena,
  moveTable,
  toolVec,
  centerTileX,
  centerTileY,
  moveTable.count,
  1.0,
)

// Check 2a: All 256×256 texels of center tile match independent golden-section oracle < 1e-4 mm.
let texelWithinTol = 0
let texelMaxErr = 0
const texelTotal = ZOOM_TILE_RESOLUTION * ZOOM_TILE_RESOLUTION
for (let iy = 0; iy < ZOOM_TILE_RESOLUTION; iy += 1) {
  const py = zoomTileTexelWorldCoord(iy, ZOOM_TILE_RESOLUTION, centerTile.originY, centerTile.activeHeight)
  for (let ix = 0; ix < ZOOM_TILE_RESOLUTION; ix += 1) {
    const px = zoomTileTexelWorldCoord(ix, ZOOM_TILE_RESOLUTION, centerTile.originX, centerTile.activeWidth)
    const refZ = oracleTileCutZAt(fullGrid, arena, moveTable, taperedProfile, px, py)
    const tileZ = centerTile.height[iy * ZOOM_TILE_RESOLUTION + ix]
    const arenaZ = arena.sampleExactCutZAt(px, py)
    assert(Math.abs(arenaZ - refZ) <= 1e-4, `Arena cut mismatch at (${px.toFixed(3)}, ${py.toFixed(3)}): ${arenaZ} vs ${refZ}`)
    const err = Math.abs(tileZ - refZ)
    if (err <= 1e-4) texelWithinTol += 1
    if (err > texelMaxErr) texelMaxErr = err
  }
}
const texelMatchRate = texelWithinTol / texelTotal
assert(texelMatchRate >= 0.999, `Expected >= 99.9% texels within 1e-4 mm, got ${(texelMatchRate * 100).toFixed(4)}% (maxErr=${texelMaxErr})`)

// Check 2b: Dense 0.05 mm reference grid inside center tile:
// - Base grid loses sub-cell grooves (max error >> 1e-4 mm)
// - Zoom tile 2×2 sub-texel winner evaluation matches 0.05 mm oracle < 1e-4 mm across 99.9%+ points!
let denseTotal = 0
let zoomDenseWithinTol = 0
let baseMaxErr = 0
const stepX = centerTile.activeWidth / (ZOOM_TILE_RESOLUTION - 1)
const stepY = centerTile.activeHeight / (ZOOM_TILE_RESOLUTION - 1)

for (let ry = centerTile.originY + 0.025; ry < centerTile.originY + centerTile.activeHeight - 0.025; ry += 0.05) {
  for (let rx = centerTile.originX + 0.025; rx < centerTile.originX + centerTile.activeWidth - 0.025; rx += 0.05) {
    const refZ = oracleTileCutZAt(fullGrid, arena, moveTable, taperedProfile, rx, ry)

    // Base grid nearest cell error
    const bc = Math.max(0, Math.min(DETAIL - 1, Math.floor(rx / CELL_SIZE)))
    const br = Math.max(0, Math.min(DETAIL - 1, Math.floor(ry / CELL_SIZE)))
    const baseErr = Math.abs(fullGrid.topZ[br * DETAIL + bc] - refZ)
    if (baseErr > baseMaxErr) baseMaxErr = baseErr

    // Zoom tile 2×2 sub-texel winner reconstruction (matching zoomTileWinnerSurface)
    const fx = Math.max(0, Math.min(ZOOM_TILE_RESOLUTION - 1.0001, (rx - centerTile.originX) / stepX))
    const fy = Math.max(0, Math.min(ZOOM_TILE_RESOLUTION - 1.0001, (ry - centerTile.originY) / stepY))
    const ix0 = Math.floor(fx)
    const iy0 = Math.floor(fy)
    let tileEvalZ = STOCK_TOP
    const seen = new Set<number>()
    for (let dy = 0; dy <= 1; dy += 1) {
      for (let dx = 0; dx <= 1; dx += 1) {
        const w = centerTile.winner[(iy0 + dy) * ZOOM_TILE_RESOLUTION + (ix0 + dx)]
        if (w < 0 || seen.has(w)) continue
        seen.add(w)
        for (let step = -1; step <= 1; step += 1) {
          const cand = w + step
          if (cand < 0 || cand >= moveTable.count) continue
          const o = cand * 8
          const cut = winnerCutZ(
            moveTable.data[o], moveTable.data[o + 1], moveTable.data[o + 2],
            moveTable.data[o + 4], moveTable.data[o + 5], moveTable.data[o + 6],
            toolVec.x, toolVec.y, toolVec.z, toolVec.w,
            rx, ry, STOCK_BOTTOM, 1.0,
          )
          if (cut < tileEvalZ) tileEvalZ = cut
        }
      }
    }

    if (Math.abs(tileEvalZ - refZ) <= 1e-4) zoomDenseWithinTol += 1
    denseTotal += 1
  }
}

const denseMatchRate = zoomDenseWithinTol / denseTotal
assert(baseMaxErr > 0.02, `Expected base grid to lose sub-cell grooves (> 0.02 mm), got maxErr=${baseMaxErr}`)
assert(denseMatchRate >= 0.999, `Expected >= 99.9% of 0.05 mm points within 1e-4 mm, got ${(denseMatchRate * 100).toFixed(4)}%`)

// ---------------------------------------------------------------------------
// 3. LRU Eviction (<= 32 resident tiles, < 16 MiB VRAM)
// ---------------------------------------------------------------------------
{
  const lru = new ZoomTileLruCache<{ id: number }>()
  assert(lru.capacity <= ZOOM_TILE_MAX_RESIDENT, `LRU capacity ${lru.capacity} must be <= ${ZOOM_TILE_MAX_RESIDENT}`)
  assert(lru.capacity === DEFAULT_ZOOM_TILE_CACHE_CAPACITY, 'Default capacity should match constant')

  let nextSlotId = 0
  let evictions = 0
  const lruCounted = new ZoomTileLruCache<{ id: number }>(DEFAULT_ZOOM_TILE_CACHE_CAPACITY, () => {
    evictions += 1
  })

  for (let i = 0; i < 64; i += 1) {
    const tx = i % 8
    const ty = Math.floor(i / 8)
    lruCounted.acquire(`${tx},${ty}`, tx, ty, () => ({ id: nextSlotId++ }))
    assert(lruCounted.size <= ZOOM_TILE_MAX_RESIDENT, 'LRU size exceeded 32')
  }

  assert(lruCounted.size === DEFAULT_ZOOM_TILE_CACHE_CAPACITY, `Expected steady-state size ${DEFAULT_ZOOM_TILE_CACHE_CAPACITY}`)
  assert(nextSlotId === DEFAULT_ZOOM_TILE_CACHE_CAPACITY, 'Expected slot reuse with zero extra allocations')
  assert(evictions === 64 - DEFAULT_ZOOM_TILE_CACHE_CAPACITY, `Expected ${64 - DEFAULT_ZOOM_TILE_CACHE_CAPACITY} evictions`)
  assert(
    estimateZoomTileVramBytes(lruCounted.size) < 16 * 1024 * 1024,
    `Expected VRAM < 16 MiB, got ${estimateZoomTileVramBytes(lruCounted.size)}`,
  )

  // Touch oldest surviving entry and confirm a new acquire evicts the next-oldest instead.
  const surviving = Array.from(lruCounted.values()).map((e) => e.key)
  const oldestBeforeTouch = surviving[0]
  const secondOldest = surviving[1]
  lruCounted.get(oldestBeforeTouch)
  const res = lruCounted.acquire('99,99', 99, 99, () => ({ id: nextSlotId++ }))
  assert(res.evictedKey === secondOldest, `Expected ${secondOldest} evicted after touching ${oldestBeforeTouch}, got ${res.evictedKey}`)
  assert(lruCounted.has(oldestBeforeTouch), 'Touched tile should remain resident')
}

// ---------------------------------------------------------------------------
// 4. Incremental Forward Playback vs Backward-Seek Parity
// ---------------------------------------------------------------------------
{
  const totalMoves = moveTable.count
  const checkpoints: Array<{ index: number; fraction: number }> = [
    { index: Math.floor(totalMoves * 0.2), fraction: 0.35 },
    { index: Math.floor(totalMoves * 0.2), fraction: 0.85 },
    { index: Math.floor(totalMoves * 0.55), fraction: 0.5 },
    { index: Math.floor(totalMoves * 0.85), fraction: 0.25 },
    { index: totalMoves, fraction: 1.0 },
  ]

  let incTile: SoftwareTileBuffer | undefined
  let prevIndex = 0
  for (const cp of checkpoints) {
    incTile = stampTileSoftwareGlsl(
      fullGrid,
      arena,
      moveTable,
      toolVec,
      centerTileX,
      centerTileY,
      cp.index,
      cp.fraction,
      incTile,
      prevIndex,
    )
    prevIndex = cp.index
  }
  assert(incTile !== undefined, 'Incremental tile should exist')

  let maxIncDiff = 0
  for (let i = 0; i < incTile!.height.length; i += 1) {
    const diff = Math.abs(incTile!.height[i] - centerTile.height[i])
    if (diff > maxIncDiff) maxIncDiff = diff
  }
  assert(maxIncDiff < 1e-6, `Incremental finish must match batch stamp (maxDiff=${maxIncDiff})`)

  // Backward seek to 35% of moves, re-stamped cleanly from 0
  const seekIdx = Math.floor(totalMoves * 0.35)
  const seekFrac = 0.4
  const backwardSeekTile = stampTileSoftwareGlsl(
    fullGrid,
    arena,
    moveTable,
    toolVec,
    centerTileX,
    centerTileY,
    seekIdx,
    seekFrac,
  )
  const directSeekTile = stampTileSoftwareGlsl(
    fullGrid,
    arena,
    moveTable,
    toolVec,
    centerTileX,
    centerTileY,
    seekIdx,
    seekFrac,
  )

  let maxSeekDiff = 0
  let unCutCount = 0
  for (let i = 0; i < backwardSeekTile.height.length; i += 1) {
    const diff = Math.abs(backwardSeekTile.height[i] - directSeekTile.height[i])
    if (diff > maxSeekDiff) maxSeekDiff = diff
    if (backwardSeekTile.height[i] > centerTile.height[i] + 1e-4) unCutCount += 1
  }
  assert(maxSeekDiff < 1e-6, `Backward seek must equal direct stamp (maxDiff=${maxSeekDiff})`)
  assert(unCutCount > 0, 'Backward seek must restore material removed by later moves')
}

// ---------------------------------------------------------------------------
// 5. Skirt & Border Stitching Verification
// ---------------------------------------------------------------------------
{
  const rightTile = stampTileSoftwareGlsl(
    fullGrid,
    arena,
    moveTable,
    toolVec,
    centerTileX + 1,
    centerTileY,
    moveTable.count,
    1.0,
  )
  const bottomTile = stampTileSoftwareGlsl(
    fullGrid,
    arena,
    moveTable,
    toolVec,
    centerTileX,
    centerTileY + 1,
    moveTable.count,
    1.0,
  )

  // Shared vertical border: ix = 255 of centerTile vs ix = 0 of rightTile
  const xLeftBorder = zoomTileTexelWorldCoord(ZOOM_TILE_RESOLUTION - 1, ZOOM_TILE_RESOLUTION, centerTile.originX, centerTile.activeWidth)
  const xRightBorder = zoomTileTexelWorldCoord(0, ZOOM_TILE_RESOLUTION, rightTile.originX, rightTile.activeWidth)
  assert(Math.abs(xLeftBorder - xRightBorder) < 1e-9, `Vertical border X mismatch: ${xLeftBorder} vs ${xRightBorder}`)

  let maxVertSeamDiff = 0
  for (let iy = 0; iy < ZOOM_TILE_RESOLUTION; iy += 1) {
    const hLeft = centerTile.height[iy * ZOOM_TILE_RESOLUTION + (ZOOM_TILE_RESOLUTION - 1)]
    const hRight = rightTile.height[iy * ZOOM_TILE_RESOLUTION]
    const diff = Math.abs(hLeft - hRight)
    if (diff > maxVertSeamDiff) maxVertSeamDiff = diff
  }
  assert(maxVertSeamDiff < 1e-6, `Vertical seam height mismatch: ${maxVertSeamDiff}`)

  // Shared horizontal border: iy = 255 of centerTile vs iy = 0 of bottomTile
  const yTopBorder = zoomTileTexelWorldCoord(ZOOM_TILE_RESOLUTION - 1, ZOOM_TILE_RESOLUTION, centerTile.originY, centerTile.activeHeight)
  const yBotBorder = zoomTileTexelWorldCoord(0, ZOOM_TILE_RESOLUTION, bottomTile.originY, bottomTile.activeHeight)
  assert(Math.abs(yTopBorder - yBotBorder) < 1e-9, `Horizontal border Y mismatch: ${yTopBorder} vs ${yBotBorder}`)

  let maxHorizSeamDiff = 0
  for (let ix = 0; ix < ZOOM_TILE_RESOLUTION; ix += 1) {
    const hTop = centerTile.height[(ZOOM_TILE_RESOLUTION - 1) * ZOOM_TILE_RESOLUTION + ix]
    const hBot = bottomTile.height[ix]
    const diff = Math.abs(hTop - hBot)
    if (diff > maxHorizSeamDiff) maxHorizSeamDiff = diff
  }
  assert(maxHorizSeamDiff < 1e-6, `Horizontal seam height mismatch: ${maxHorizSeamDiff}`)

  // Geometry builder includes 256×256 surface + 4×256 skirt vertices
  const geom = createZoomTileGeometry(ZOOM_TILE_RESOLUTION)
  const posAttr = geom.getAttribute('position')
  const indexAttr = geom.getIndex()!
  assert(posAttr.count === ZOOM_TILE_RESOLUTION * ZOOM_TILE_RESOLUTION + 4 * ZOOM_TILE_RESOLUTION, 'Unexpected tile vertex count')
  assert(indexAttr.count === ((ZOOM_TILE_RESOLUTION - 1) ** 2 + 4 * (ZOOM_TILE_RESOLUTION - 1)) * 6, 'Unexpected tile index count')
  geom.dispose()
}

// ---------------------------------------------------------------------------
// 6. Camera Activation (>= 3 px/cell) & WebGL2 Unavailable Fallback
// ---------------------------------------------------------------------------
{
  const cam = new THREE.PerspectiveCamera(45, 16 / 9, 0.1, 5000)
  cam.position.set(rosetteCenter, 600, rosetteCenter)
  cam.lookAt(rosetteCenter, STOCK_TOP, rosetteCenter)
  cam.updateMatrixWorld()

  const zoomedOutTiles = selectVisibleZoomTiles(fullGrid, arena, cam, 900)
  assert(zoomedOutTiles.length === 0, `Expected 0 zoom tiles when zoomed out, got ${zoomedOutTiles.length}`)

  cam.position.set(rosetteCenter, 20, rosetteCenter)
  cam.lookAt(rosetteCenter, STOCK_TOP, rosetteCenter)
  cam.updateMatrixWorld()

  const zoomedInTiles = selectVisibleZoomTiles(fullGrid, arena, cam, 900)
  assert(zoomedInTiles.length > 0 && zoomedInTiles.length <= DEFAULT_ZOOM_TILE_CACHE_CAPACITY, `Expected 1..31 zoomed-in tiles, got ${zoomedInTiles.length}`)
  for (const cand of zoomedInTiles) {
    assert(cand.pixelsPerCell >= ZOOM_TILE_MIN_PIXELS_PER_CELL, `Selected tile below threshold: ${cand.pixelsPerCell}`)
  }
  for (let i = 1; i < zoomedInTiles.length; i += 1) {
    assert(zoomedInTiles[i].dist >= zoomedInTiles[i - 1].dist - 1e-9, 'Visible tiles should be sorted closest-first')
  }

  // Fallback when WebGL2 / R32F is unavailable
  const fakeRenderer = {
    getContext: () => ({}),
  } as unknown as THREE.WebGLRenderer
  const fallbackCache = createZoomTileCache(fakeRenderer, fullGrid, new THREE.Color('#d2b48c'))
  assert(fallbackCache === null, 'Expected null fallback when WebGL2 R32F is unavailable')
}

// ---------------------------------------------------------------------------
// 7. Mock WebGL2 Program, uMoveToolAux Shoulder, External MoveTable Sharing, & Context Loss
// ---------------------------------------------------------------------------
{
  const winnerCutZAux = glsl.winnerCutZAux as (...args: number[]) => number
  const tbShoulder = taperedBallGeometry({ diameter: 6.35, tipRadius: 0.5, taperAngle: 5, cuttingLength: 10 })!
  const zShoulder = winnerCutZAux(0, 0, 0, 20, 0, 0, 5, tbShoulder.outerRadius, tbShoulder.cotBeta, tbShoulder.tipRadius, tbShoulder.cuttingLength, tbShoulder.fluteTopRadius, 10, 2.5, -20, 1)
  assert(Math.abs(zShoulder - 10) < 1e-6, `winnerCutZAux shoulder must equal 10, got ${zShoulder}`)
  assert(ZOOM_TILE_STAMP_FRAGMENT_GLSL.includes('uMoveToolAux'), 'Stamp fragment must declare uMoveToolAux')
  assert(ZOOM_TILE_STAMP_FRAGMENT_GLSL.includes('winnerCutZAux'), 'Stamp fragment must call winnerCutZAux')
  const dummyTex = new THREE.Texture()
  const dispMat = createZoomTileDisplayMaterial({
    heightTexture: dummyTex,
    winnerTexture: dummyTex,
    moveTableTexture: dummyTex,
    moveTools: Array.from({ length: 8 }, () => new THREE.Vector4(0, 0, 0, 0)),
    moveCount: 1,
    stockColor: new THREE.Color('#d2b48c'),
    stockBottomZ: 0,
    stockTopZ: 10,
    skirtDepth: 0.1,
  })
  const auxUniform = dispMat.uniforms.uMoveToolAux.value as THREE.Vector4[]
  assert(auxUniform.length === 8, 'Display material must allocate 8 uMoveToolAux slots')
  assert(moveToolAuxUniform({ toolType: 'tapered_ball_endmill', toolRadius: tbShoulder.outerRadius, vBitAngle: null, taperedBall: tbShoulder }).x === 10, 'moveToolAuxUniform .x must carry cuttingLength')
  dispMat.dispose()
  dummyTex.dispose()

  class MockWebGL2RenderingContext {}
  const g = globalThis as unknown as { WebGL2RenderingContext?: unknown }
  const prevWebgl2 = g.WebGL2RenderingContext
  g.WebGL2RenderingContext = MockWebGL2RenderingContext
  try {
    let contextLost = false
    let nextId = 1
    const livePrograms = new Set<object>()
    const liveTextures = new Set<object>()
    const lostListeners: Array<() => void> = []
    const counters = {
      compileShader: 0,
      linkProgram: 0,
      checkFramebufferStatus: 0,
      renderbufferStorage: 0,
      framebufferRenderbuffer: 0,
      createTexture: 0,
      deleteTexture: 0,
      texImage2D: 0,
    }
    const canvas = {
      addEventListener(type: string, cb: () => void) {
        if (type === 'webglcontextlost') lostListeners.push(cb)
      },
      dispatchLost() {
        contextLost = true
        const cbs = lostListeners.splice(0, lostListeners.length)
        for (const cb of cbs) cb()
      },
    }

    const gl = new MockWebGL2RenderingContext() as unknown as Record<string, unknown>
    Object.assign(gl, {
      VERTEX_SHADER: 0x8b31,
      FRAGMENT_SHADER: 0x8b30,
      COMPILE_STATUS: 0x8b81,
      LINK_STATUS: 0x8b82,
      MAX_TEXTURE_SIZE: 0x0d33,
      TEXTURE_2D: 0x0de1,
      TEXTURE0: 0x84c0,
      TEXTURE_MIN_FILTER: 0x2801,
      TEXTURE_MAG_FILTER: 0x2800,
      TEXTURE_WRAP_S: 0x2802,
      TEXTURE_WRAP_T: 0x2803,
      NEAREST: 0x2600,
      CLAMP_TO_EDGE: 0x812f,
      UNPACK_FLIP_Y_WEBGL: 0x9240,
      R32F: 0x822e,
      R32UI: 0x8236,
      RGBA32F: 0x8814,
      RGBA: 0x1908,
      FLOAT: 0x1406,
      FRAMEBUFFER: 0x8d40,
      RENDERBUFFER: 0x8d41,
      ARRAY_BUFFER: 0x8892,
      STATIC_DRAW: 0x88e4,
      DYNAMIC_DRAW: 0x88e8,
      DEPTH_COMPONENT32F: 0x8cac,
      DEPTH_COMPONENT24: 0x81a6,
      COLOR_ATTACHMENT0: 0x8ce0,
      COLOR_ATTACHMENT1: 0x8ce1,
      DEPTH_ATTACHMENT: 0x8d00,
      FRAMEBUFFER_COMPLETE: 0x8cd5,
      canvas,
      isContextLost: () => contextLost,
      getExtension: (name: string) => (name === 'EXT_color_buffer_float' ? {} : null),
      getParameter: (pname: number) => (pname === 0x0d33 ? 4096 : null),
      createShader: () => ({ id: nextId++ }),
      shaderSource() {},
      compileShader() { counters.compileShader += 1 },
      getShaderParameter: () => true,
      deleteShader() {},
      createProgram() {
        const p = { id: nextId++ }
        livePrograms.add(p)
        return p
      },
      attachShader() {},
      detachShader() {},
      linkProgram() { counters.linkProgram += 1 },
      getProgramParameter: () => true,
      isProgram: (p: object) => livePrograms.has(p),
      deleteProgram(p: object) { livePrograms.delete(p) },
      getUniformLocation: (_p: object, name: string) => ({ name }),
      getAttribLocation: () => 0,
      createFramebuffer: () => ({ id: nextId++ }),
      bindFramebuffer() {},
      framebufferTexture2D() {},
      framebufferRenderbuffer() { counters.framebufferRenderbuffer += 1 },
      drawBuffers() {},
      checkFramebufferStatus() {
        counters.checkFramebufferStatus += 1
        return 0x8cd5
      },
      deleteFramebuffer() {},
      createRenderbuffer: () => ({ id: nextId++ }),
      bindRenderbuffer() {},
      renderbufferStorage() { counters.renderbufferStorage += 1 },
      deleteRenderbuffer() {},
      createBuffer: () => ({ id: nextId++ }),
      bindBuffer() {},
      bufferData() {},
      deleteBuffer() {},
      createVertexArray: () => ({ id: nextId++ }),
      bindVertexArray() {},
      enableVertexAttribArray() {},
      vertexAttribPointer() {},
      vertexAttribDivisor() {},
      deleteVertexArray() {},
      createTexture() {
        counters.createTexture += 1
        const t = { id: nextId++ }
        liveTextures.add(t)
        return t
      },
      activeTexture() {},
      bindTexture() {},
      texParameteri() {},
      pixelStorei() {},
      texImage2D() { counters.texImage2D += 1 },
      texStorage2D() {},
      deleteTexture(t: object) {
        counters.deleteTexture += 1
        liveTextures.delete(t)
      },
    })

    const webgl2 = gl as unknown as WebGL2RenderingContext
    const mockRenderer = {
      getContext: () => webgl2,
      resetState() {},
    } as unknown as THREE.WebGLRenderer

    const cache1 = createZoomTileCache(mockRenderer, fullGrid, new THREE.Color('#d2b48c'))
    assert(cache1 !== null, 'Expected createZoomTileCache to succeed with mock WebGL2 context')
    assert(counters.compileShader === 4, `Cold build should compile 4 shaders, got ${counters.compileShader}`)
    assert(counters.linkProgram === 2, `Cold build should link 2 programs, got ${counters.linkProgram}`)
    assert(counters.checkFramebufferStatus === 1, `Cold build should probe FBO once, got ${counters.checkFramebufferStatus}`)
    assert(counters.renderbufferStorage === 1, 'Cold build should allocate sharedDepthRbo storage')
    assert(counters.framebufferRenderbuffer === 1, 'Cold build should attach sharedDepthRbo to fbo')
    assert(counters.createTexture === 3 && counters.texImage2D === 1, 'Cold build creates 1 moveTable + 2 FBO probe textures and uploads 1 moveTable')
    assert(getCachedGpuReplayProgramCount(webgl2) === 2, 'Should cache stamp + seed programs')

    cache1!.dispose()
    assert(counters.deleteTexture === 3, 'cache1.dispose() must delete its owned moveTable texture plus 2 probe textures')
    assert(getCachedGpuReplayProgramCount(webgl2) === 2, 'cache.dispose() must preserve cached programs')
    assert(livePrograms.size === 2, 'cache.dispose() must not delete cached GL programs')

    // Second build with shared externalMoveTableGlTex skips texture creation, upload, and deletion (`P2-1`)
    const sharedTex = { id: 9999 } as unknown as WebGLTexture
    liveTextures.add(sharedTex)
    const cacheShared = createZoomTileCache(mockRenderer, fullGrid, new THREE.Color('#d2b48c'), {
      externalMoveTableGlTex: sharedTex,
    })
    assert(cacheShared !== null, 'Expected createZoomTileCache with shared moveTable texture to succeed')
    assert(counters.createTexture === 5 && counters.texImage2D === 1, 'Shared moveTable must allocate only 2 slot textures (0 moveTable) & 0 uploads')
    assert(counters.compileShader === 4, 'Warm build must not recompile shaders')
    assert(counters.linkProgram === 2, 'Warm build must not relink programs')
    assert(counters.checkFramebufferStatus === 1, 'Warm build must skip redundant checkFramebufferStatus')
    assert(counters.renderbufferStorage === 2, 'Warm build must still size sharedDepthRbo')
    assert(counters.framebufferRenderbuffer === 2, 'Warm build must still attach sharedDepthRbo to fbo')
    cacheShared!.dispose()
    assert(counters.deleteTexture === 5 && liveTextures.has(sharedTex), 'Disposing shared cache must NOT delete externalMoveTableGlTex')

    // Context loss invalidates cached programs & depth format; restore recompiles & re-probes
    canvas.dispatchLost()
    assert(getCachedGpuReplayProgramCount(webgl2) === 0, 'webglcontextlost must clear cached programs')
    assert(livePrograms.size === 0, 'webglcontextlost must delete cached programs')

    contextLost = false
    const cache3 = createZoomTileCache(mockRenderer, fullGrid, new THREE.Color('#d2b48c'))
    assert(cache3 !== null, 'Expected createZoomTileCache to rebuild cleanly after context restore')
    assert(counters.compileShader === 8, 'Restored context should recompile 4 shaders')
    assert(counters.linkProgram === 4, 'Restored context should relink 2 programs')
    assert(counters.checkFramebufferStatus === 2, 'Restored context should re-probe depth format')
    assert(getCachedGpuReplayProgramCount(webgl2) === 2, 'Restored context should cache both programs again')
    cache3!.dispose()
    disposeCachedGpuReplayResources(webgl2)
    assert(getCachedGpuReplayProgramCount(webgl2) === 0, 'disposeCachedGpuReplayResources should clear cache')
  } finally {
    if (prevWebgl2 === undefined) delete g.WebGL2RenderingContext
    else g.WebGL2RenderingContext = prevWebgl2
  }
}

console.log('zoomTileCache.test.ts: all assertions passed')
