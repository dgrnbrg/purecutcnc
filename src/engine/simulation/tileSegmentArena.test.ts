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

import assert from 'node:assert/strict'
import type { BowlTrayGeometry } from '../../bowlTrayGeometry'
import { pointRoundoverSurfaceOffset } from '../../pointRoundoverGeometry'
import { taperedBallGeometry, taperedBallSurfaceOffset, type TaperedBallProfile } from '../../taperedBallGeometry'
import type { ToolType } from '../../types/project'
import type { ToolpathMove } from '../toolpaths/types'
import { EDGE_CROSSING_STRIDE } from './edgeCrossings'
import { createMoveTable, appendMoveTableEntry, moveTableToolSlot } from './moveTable'
import { PlaybackController } from './playback'
import { replayItemsIntoGrid, replayItemsIntoGridChunked } from './replay'
import { createTileSegmentArena, TILE_SEGMENT_ARENA_CELLS, TileSegmentArena } from './tileSegmentArena'
import type { SimulationGrid, SimulationReplayItem } from './types'

function makeFlatBlockGrid(
  originX: number,
  originY: number,
  cellSize: number,
  cols: number,
  rows: number,
  stockBottomZ = 0,
  stockTopZ = 20,
): SimulationGrid {
  const count = cols * rows
  return {
    originX,
    originY,
    cellSize,
    cols,
    rows,
    stockBottomZ,
    stockTopZ,
    topZ: new Float32Array(count).fill(stockTopZ),
    edgeCrossings: new Uint8Array(count * EDGE_CROSSING_STRIDE),
    winners: new Uint32Array(count).fill(0xffffffff),
    moveTable: createMoveTable(),
  }
}

function makeReplayItem(
  toolType: ToolType,
  toolRadius: number,
  moves: ToolpathMove[],
  opts: { vBitAngle?: number | null; bowlTray?: BowlTrayGeometry; taperedBall?: TaperedBallProfile } = {},
): SimulationReplayItem {
  return {
    operationId: `op-${toolType}`,
    operationName: toolType,
    toolRef: `tool-${toolType}`,
    toolType,
    toolRadius,
    vBitAngle: opts.vBitAngle ?? null,
    ...(opts.bowlTray ? { bowlTray: opts.bowlTray } : {}),
    ...(opts.taperedBall ? { taperedBall: opts.taperedBall } : {}),
    toolpath: {
      operationId: `op-${toolType}`,
      moves,
      bounds: { minX: 0, minY: 0, minZ: 0, maxX: 0, maxY: 0, maxZ: 0 },
      warnings: [],
    },
  }
}

function oracleSinglePoseZ(
  x: number,
  y: number,
  cx: number,
  cy: number,
  cz: number,
  toolType: ToolType,
  radius: number,
  vBitAngle: number | null,
  bowlTray: BowlTrayGeometry | undefined,
  taperedBall: TaperedBallProfile | undefined,
  stockBottomZ: number,
): number {
  const d = Math.hypot(x - cx, y - cy)
  if (d > radius + 1e-9) return Infinity
  if (toolType === 'plasma') return stockBottomZ
  const cd = Math.min(radius, d)
  let cutZ = cz
  if (toolType === 'ball_endmill') {
    cutZ = cz + radius - Math.sqrt(Math.max(0, radius * radius - cd * cd))
  } else if (toolType === 'v_bit') {
    const inc = Math.max(1, Math.min(179, vBitAngle ?? 60))
    const invSlope = 1 / Math.tan((inc * Math.PI) / 360)
    cutZ = cz + d * invSlope
  } else if (toolType === 'bowl_tray' && bowlTray) {
    const r = Math.min(bowlTray.radius, d)
    if (r <= bowlTray.flatRadius) {
      cutZ = cz
    } else {
      const dr = r - bowlTray.flatRadius
      const cr = bowlTray.cornerRadius
      cutZ = cz + cr - Math.sqrt(Math.max(0, cr * cr - dr * dr))
    }
  } else if (toolType === 'point_roundover') {
    cutZ = cz + pointRoundoverSurfaceOffset(radius, d)
  } else if (toolType === 'tapered_ball_endmill' && taperedBall) {
    cutZ = cz + taperedBallSurfaceOffset(taperedBall, cd)
  }
  return Math.max(stockBottomZ, cutZ)
}

/** Independent golden-section + dense-pose swept oracle over `[0, maxT]`. */
function oracleSweptMovesZ(
  px: number,
  py: number,
  moves: readonly {
    move: ToolpathMove
    toolType: ToolType
    radius: number
    vBitAngle: number | null
    bowlTray?: BowlTrayGeometry
    taperedBall?: TaperedBallProfile
    maxT: number
  }[],
  stockTopZ: number,
  stockBottomZ: number,
): number {
  let minZ = stockTopZ
  const phi = (Math.sqrt(5) - 1) / 2

  for (const entry of moves) {
    const { move, toolType, radius, vBitAngle, bowlTray, taperedBall, maxT } = entry
    const dx = move.to.x - move.from.x
    const dy = move.to.y - move.from.y
    const dz = move.to.z - move.from.z
    const lenSq = dx * dx + dy * dy
    const isSloped = lenSq > 1e-12 && Math.abs(dz) > 1e-12 && toolType !== 'plasma' && toolType !== 'point_roundover' && !bowlTray

    if (!isSloped) {
      if (lenSq <= 1e-12) {
        const z = oracleSinglePoseZ(
          px, py, move.from.x, move.from.y, Math.min(move.from.z, move.from.z + dz * maxT),
          toolType, radius, vBitAngle, bowlTray, taperedBall, stockBottomZ,
        )
        if (z < minZ) minZ = z
      } else {
        const t = Math.max(0, Math.min(maxT, ((px - move.from.x) * dx + (py - move.from.y) * dy) / lenSq))
        const z = oracleSinglePoseZ(
          px, py, move.from.x + dx * t, move.from.y + dy * t, move.from.z + dz * t,
          toolType, radius, vBitAngle, bowlTray, taperedBall, stockBottomZ,
        )
        if (z < minZ) minZ = z
      }
      continue
    }

    const len = Math.sqrt(lenSq)
    const ux = dx / len
    const uy = dy / len
    const relX = px - move.from.x
    const relY = py - move.from.y
    const u = relX * ux + relY * uy
    const c = relX * uy - relY * ux
    if (Math.abs(c) > radius + 1e-9) continue
    const rSec = Math.sqrt(Math.max(0, radius * radius - c * c))
    const tLo = Math.max(0, (u - rSec) / len)
    const tHi = Math.min(maxT, (u + rSec) / len)
    if (tHi < tLo - 1e-12) continue

    const samples = 256
    let bestT = tLo
    let bestZ = Infinity
    for (let i = 0; i <= samples; i += 1) {
      const t = tLo + ((tHi - tLo) * i) / samples
      const z = oracleSinglePoseZ(
        px, py, move.from.x + dx * t, move.from.y + dy * t, move.from.z + dz * t,
        toolType, radius, vBitAngle, bowlTray, taperedBall, stockBottomZ,
      )
      if (z < bestZ) {
        bestZ = z
        bestT = t
      }
    }
    const step = (tHi - tLo) / samples
    let a = Math.max(tLo, bestT - step)
    let b = Math.min(tHi, bestT + step)
    let x1 = b - phi * (b - a)
    let x2 = a + phi * (b - a)
    let f1 = oracleSinglePoseZ(px, py, move.from.x + dx * x1, move.from.y + dy * x1, move.from.z + dz * x1, toolType, radius, vBitAngle, bowlTray, taperedBall, stockBottomZ)
    let f2 = oracleSinglePoseZ(px, py, move.from.x + dx * x2, move.from.y + dy * x2, move.from.z + dz * x2, toolType, radius, vBitAngle, bowlTray, taperedBall, stockBottomZ)
    for (let iter = 0; iter < 24; iter += 1) {
      if (f1 < f2) {
        b = x2
        x2 = x1
        f2 = f1
        x1 = b - phi * (b - a)
        f1 = oracleSinglePoseZ(px, py, move.from.x + dx * x1, move.from.y + dy * x1, move.from.z + dz * x1, toolType, radius, vBitAngle, bowlTray, taperedBall, stockBottomZ)
      } else {
        a = x1
        x1 = x2
        f1 = f2
        x2 = a + phi * (b - a)
        f2 = oracleSinglePoseZ(px, py, move.from.x + dx * x2, move.from.y + dy * x2, move.from.z + dz * x2, toolType, radius, vBitAngle, bowlTray, taperedBall, stockBottomZ)
      }
    }
    const zMin = Math.min(bestZ, f1, f2)
    if (zMin < minZ) minZ = zMin
  }
  return minZ
}

function testAllProfilesAndSlopedOracle(): void {
  console.log('Testing all cutter profiles + sloped 3D swept envelope oracle...')
  const taperedBall = taperedBallGeometry({
    diameter: 6.35,
    tipRadius: 0.79375,
    taperAngle: 5,
    cuttingLength: 25.4,
  })!
  const bowlTray: BowlTrayGeometry = {
    radius: 6,
    cornerRadius: 2.5,
    cuttingLength: 10,
    flatRadius: 3.5,
  }

  const cases: {
    toolType: ToolType
    radius: number
    vBitAngle: number | null
    bowlTray?: BowlTrayGeometry
    taperedBall?: TaperedBallProfile
    moves: ToolpathMove[]
  }[] = [
    {
      toolType: 'flat_endmill',
      radius: 3,
      vBitAngle: null,
      moves: [
        { kind: 'cut', from: { x: 8, y: 10, z: 14 }, to: { x: 32, y: 18, z: 6 } },
        { kind: 'cut', from: { x: 32, y: 18, z: 6 }, to: { x: 52, y: 12, z: 15 } },
      ],
    },
    {
      toolType: 'drill',
      radius: 2,
      vBitAngle: null,
      moves: [
        { kind: 'plunge', from: { x: 18, y: 24, z: 20 }, to: { x: 18, y: 24, z: 4 } },
        { kind: 'cut', from: { x: 18, y: 24, z: 4 }, to: { x: 38, y: 28, z: 10 } },
      ],
    },
    {
      toolType: 'ball_endmill',
      radius: 3.175,
      vBitAngle: null,
      moves: [
        { kind: 'cut', from: { x: 6, y: 22, z: 15 }, to: { x: 28, y: 34, z: 5 } },
        { kind: 'cut', from: { x: 28, y: 34, z: 5 }, to: { x: 54, y: 26, z: 16 } },
      ],
    },
    {
      toolType: 'v_bit',
      radius: 6,
      vBitAngle: 60,
      moves: [
        { kind: 'cut', from: { x: 10, y: 36, z: 14 }, to: { x: 36, y: 42, z: 7 } },
        { kind: 'cut', from: { x: 36, y: 42, z: 7 }, to: { x: 50, y: 30, z: 18 } },
      ],
    },
    {
      toolType: 'tapered_ball_endmill',
      radius: taperedBall.outerRadius,
      vBitAngle: null,
      taperedBall,
      moves: [
        { kind: 'cut', from: { x: 8, y: 44, z: 14 }, to: { x: 30, y: 50, z: 3 } },
        { kind: 'cut', from: { x: 30, y: 50, z: 3 }, to: { x: 54, y: 44, z: 12 } },
        // Steep move exceeding cot(5°) = 11.43
        { kind: 'cut', from: { x: 24, y: 15, z: 18 }, to: { x: 25, y: 15, z: 4 } },
      ],
    },
    {
      toolType: 'bowl_tray',
      radius: bowlTray.radius,
      vBitAngle: null,
      bowlTray,
      moves: [
        { kind: 'cut', from: { x: 12, y: 52, z: 9 }, to: { x: 46, y: 52, z: 9 } },
      ],
    },
    {
      toolType: 'point_roundover',
      radius: 4,
      vBitAngle: null,
      moves: [
        { kind: 'cut', from: { x: 14, y: 14, z: 11 }, to: { x: 44, y: 14, z: 11 } },
      ],
    },
    {
      toolType: 'plasma',
      radius: 1.5,
      vBitAngle: null,
      moves: [
        { kind: 'cut', from: { x: 48, y: 8, z: 25 }, to: { x: 56, y: 56, z: 25 } },
      ],
    },
  ]

  for (const c of cases) {
    const grid = makeFlatBlockGrid(0, 0, 0.5, 128, 128, 0, 20)
    const item = makeReplayItem(c.toolType, c.radius, c.moves, c)
    replayItemsIntoGrid(grid, [item])
    assert.ok(grid.tileArena instanceof TileSegmentArena, `${c.toolType} should attach tileArena`)
    const arena = grid.tileArena

    const oracleMoves = c.moves.map((move) => ({
      move,
      toolType: c.toolType,
      radius: c.radius,
      vBitAngle: c.vBitAngle,
      bowlTray: c.bowlTray,
      taperedBall: c.taperedBall,
      maxT: 1,
    }))

    // Sample sub-cell points across the grid including near move boundaries
    let maxErr = 0
    for (let i = 0; i < 200; i += 1) {
      const px = 2 + ((i * 37.13) % 60)
      const py = 2 + ((i * 53.79) % 60)
      const got = arena.sampleExactCutZAt(px, py)
      const expected = oracleSweptMovesZ(px, py, oracleMoves, 20, 0)
      const err = Math.abs(got - expected)
      if (err > maxErr) maxErr = err
      assert.ok(
        err < 1e-4,
        `${c.toolType} mismatch at (${px.toFixed(3)}, ${py.toFixed(3)}): got=${got}, expected=${expected}, err=${err}`,
      )
    }
    // Check outside bounds returns stockTopZ
    assert.equal(arena.sampleExactCutZAt(-5, 10), 20)
    assert.equal(arena.sampleExactCutZAt(100, 10), 20)
    console.log(`  ${c.toolType}: PASSED (maxErr=${maxErr.toExponential(2)} mm)`)
  }
}

function testFullPanelMicroGrooveRecoveryOracle(): void {
  console.log('Testing 24" x 24" full panel 0.15 mm floral micro-groove recovery oracle...')
  const panelSizeMm = 610 // 24" x 24"
  const cols = 1320
  const rows = 1320
  const cellSize = panelSizeMm / cols // ~0.4621 mm
  const stockTopZ = 19.05
  const stockBottomZ = 0

  const taperedBall = taperedBallGeometry({
    diameter: 6.35, // 1/4" shank
    tipRadius: 0.79375, // 1/16" ball tip
    taperAngle: 5,
    cuttingLength: 25.4,
  })!

  // Place a 2" x 2" (50.8 x 50.8 mm) floral rosette centered at (305, 305)
  const centerX = 305
  const centerY = 305
  const patchHalf = 22
  const stepover = 0.11
  const moves: ToolpathMove[] = []

  // Background sloped raster relief passes at 0.11 mm stepover (4+ passes per base cell)
  const rasterSpan = 18
  const rasterRows = Math.floor((2 * rasterSpan) / stepover)
  for (let r = 0; r <= rasterRows; r += 1) {
    const y = centerY - rasterSpan + r * stepover
    const forward = r % 2 === 0
    const xStart = forward ? centerX - rasterSpan : centerX + rasterSpan
    const xEnd = forward ? centerX + rasterSpan : centerX - rasterSpan
    const segs = 12
    for (let s = 0; s < segs; s += 1) {
      const f0 = s / segs
      const f1 = (s + 1) / segs
      const x0 = xStart + (xEnd - xStart) * f0
      const x1 = xStart + (xEnd - xStart) * f1
      const z0 = 16.5 + 0.6 * Math.cos((x0 - centerX) * 0.12) * Math.cos((y - centerY) * 0.12)
      const z1 = 16.5 + 0.6 * Math.cos((x1 - centerX) * 0.12) * Math.cos((y - centerY) * 0.12)
      moves.push({ kind: 'cut', from: { x: x0, y, z: z0 }, to: { x: x1, y, z: z1 } })
    }
  }

  // Narrow 0.15 mm-wide petal micro-grooves passing between base cell centers
  // Carve 8 curved floral petals using sloped 3D segments
  const petals = 8
  for (let p = 0; p < petals; p += 1) {
    const baseAngle = (p * 2 * Math.PI) / petals
    const steps = 20
    for (let s = 0; s < steps; s += 1) {
      const t0 = s / steps
      const t1 = (s + 1) / steps
      const r0 = 2.5 + 13.0 * t0
      const r1 = 2.5 + 13.0 * t1
      const a0 = baseAngle + 0.28 * Math.sin(t0 * Math.PI)
      const a1 = baseAngle + 0.28 * Math.sin(t1 * Math.PI)
      const x0 = centerX + r0 * Math.cos(a0)
      const y0 = centerY + r0 * Math.sin(a0)
      const x1 = centerX + r1 * Math.cos(a1)
      const y1 = centerY + r1 * Math.sin(a1)
      const z0 = 15.65 - 0.15 * Math.sin(t0 * Math.PI)
      const z1 = 15.65 - 0.15 * Math.sin(t1 * Math.PI)
      moves.push({ kind: 'cut', from: { x: x0, y: y0, z: z0 }, to: { x: x1, y: y1, z: z1 } })
    }
  }

  const item = makeReplayItem('tapered_ball_endmill', taperedBall.outerRadius, moves, { taperedBall })

  // 1. Coarse full 24" x 24" panel grid (Detail 1320)
  const panelGrid = makeFlatBlockGrid(0, 0, cellSize, cols, rows, stockBottomZ, stockTopZ)
  replayItemsIntoGrid(panelGrid, [item])
  assert.ok(panelGrid.tileArena)
  const arena = panelGrid.tileArena!
  assert.equal(arena.tileCells, TILE_SEGMENT_ARENA_CELLS)

  // 2. Dense 0.05 mm reference oracle over the rosette region
  const denseCell = 0.05
  const denseOriginX = centerX - patchHalf
  const denseOriginY = centerY - patchHalf
  const denseCols = Math.round((2 * patchHalf) / denseCell)
  const denseRows = Math.round((2 * patchHalf) / denseCell)
  const denseGrid = makeFlatBlockGrid(denseOriginX, denseOriginY, denseCell, denseCols, denseRows, stockBottomZ, stockTopZ)
  replayItemsIntoGrid(denseGrid, [item])

  // Compare across the central floral patch (16 x 16 mm -> 320 x 320 = 102,400 dense 0.05 mm points)
  const evalHalf = 8
  const cStart = Math.floor((centerX - evalHalf - denseOriginX) / denseCell)
  const cEnd = Math.ceil((centerX + evalHalf - denseOriginX) / denseCell)
  let totalPoints = 0
  let arenaWithinTol = 0
  let baseGridLostCount = 0
  let arenaMaxErr = 0

  for (let dr = cStart; dr <= cEnd; dr += 1) {
    const py = denseOriginY + (dr + 0.5) * denseCell
    for (let dc = cStart; dc <= cEnd; dc += 1) {
      const px = denseOriginX + (dc + 0.5) * denseCell
      const oracleZ = denseGrid.topZ[dr * denseCols + dc]
      const arenaZ = arena.sampleExactCutZAt(px, py)
      const err = Math.abs(arenaZ - oracleZ)
      if (err <= 1e-4) arenaWithinTol += 1
      if (err > arenaMaxErr) arenaMaxErr = err

      const baseCol = Math.floor(px / cellSize)
      const baseRow = Math.floor(py / cellSize)
      const baseZ = panelGrid.topZ[baseRow * cols + baseCol]
      if (Math.abs(baseZ - oracleZ) > 1e-3) {
        baseGridLostCount += 1
      }
      totalPoints += 1
    }
  }

  const arenaPassRate = arenaWithinTol / totalPoints
  const baseLostRate = baseGridLostCount / totalPoints
  assert.ok(
    baseLostRate > 0.05,
    `Expected coarse base grid alone to lose >5% of sub-cell groove points, got ${(baseLostRate * 100).toFixed(2)}%`,
  )
  assert.ok(
    arenaPassRate >= 0.999,
    `Expected >= 99.9% of points within 1e-4 mm, got ${(arenaPassRate * 100).toFixed(4)}% (maxErr=${arenaMaxErr})`,
  )
  console.log(
    `  24"x24" rosette oracle: PASSED (${totalPoints} points, arena<=1e-4mm=${(arenaPassRate * 100).toFixed(3)}%, maxErr=${arenaMaxErr.toExponential(2)} mm, baseGridLost>1um=${(baseLostRate * 100).toFixed(1)}%)`,
  )
}

function testPlaybackSeeksAndCutoff(): void {
  console.log('Testing maxMoveIndex/maxMoveFraction cutoff & forward/backward seek parity...')
  const taperedBall = taperedBallGeometry({
    diameter: 6.35,
    tipRadius: 0.79375,
    taperAngle: 5,
    cuttingLength: 25.4,
  })!

  const baseMoves: ToolpathMove[] = [
    { kind: 'cut', from: { x: 4, y: 12, z: 16 }, to: { x: 28, y: 12, z: 12 } },
  ]
  const playMoves: ToolpathMove[] = [
    { kind: 'rapid', from: { x: 28, y: 12, z: 19 }, to: { x: 6, y: 16, z: 19 } },
    { kind: 'plunge', from: { x: 6, y: 16, z: 19 }, to: { x: 6, y: 16, z: 11 } },
    { kind: 'cut', from: { x: 6, y: 16, z: 11 }, to: { x: 30, y: 20, z: 7 } },
    { kind: 'cut', from: { x: 30, y: 20, z: 7 }, to: { x: 12, y: 26, z: 13 } },
    { kind: 'rapid', from: { x: 12, y: 26, z: 19 }, to: { x: 12, y: 26, z: 20 } },
  ]

  const baseGrid = makeFlatBlockGrid(0, 0, 0.5, 72, 72, 0, 20)
  replayItemsIntoGrid(baseGrid, [makeReplayItem('flat_endmill', 2.5, baseMoves)])
  const baseTopZSnapshot = new Float32Array(baseGrid.topZ)
  const baseArenaMoveCount = baseGrid.tileArena!.moveCount

  const tool = {
    toolType: 'tapered_ball_endmill' as const,
    toolRadius: taperedBall.outerRadius,
    vBitAngle: null,
    taperedBall,
  }
  const controller = new PlaybackController(baseGrid, playMoves, tool, { maxSegmentLength: 8 })

  // Batch grid containing all pieces from controller so we can test explicit (maxMoveIndex, maxMoveFraction)
  const fullBatch = makeFlatBlockGrid(0, 0, 0.5, 72, 72, 0, 20)
  replayItemsIntoGrid(fullBatch, [
    makeReplayItem('flat_endmill', 2.5, baseMoves),
    makeReplayItem('tapered_ball_endmill', taperedBall.outerRadius, controller.moves, { taperedBall }),
  ])

  const samplePoints: [number, number][] = []
  for (let i = 0; i < 60; i += 1) {
    samplePoints.push([4 + ((i * 9.31) % 28), 8 + ((i * 7.17) % 20)])
  }

  const verifyMatchesCutoff = (label: string): void => {
    const progress = controller.getWinnerProgress()
    for (const [px, py] of samplePoints) {
      const liveDefault = controller.liveGrid.tileArena!.sampleExactCutZAt(px, py)
      const liveExplicit = controller.liveGrid.tileArena!.sampleExactCutZAt(px, py, progress.index, progress.fraction)
      const batchCutoff = fullBatch.tileArena!.sampleExactCutZAt(px, py, progress.index, progress.fraction)
      assert.ok(
        Math.abs(liveDefault - liveExplicit) < 1e-6,
        `${label}: default vs explicit progress mismatch at (${px}, ${py}): ${liveDefault} vs ${liveExplicit}`,
      )
      assert.ok(
        Math.abs(liveDefault - batchCutoff) < 1e-6,
        `${label}: live vs batch cutoff mismatch at (${px}, ${py}): ${liveDefault} vs ${batchCutoff}`,
      )
    }
  }

  // Initial state (fraction 0): only base move active
  verifyMatchesCutoff('initial')
  assert.equal(controller.liveGrid.tileArena!.moveCount, baseArenaMoveCount)

  // Incremental advance steps (partial moves exercise tileLastMove dedup)
  for (let s = 0; s < 5; s += 1) {
    controller.advance(2.5)
    verifyMatchesCutoff(`advance-${s}`)
  }

  // Forward & backward seek sequence
  for (const frac of [0.2, 0.75, 0.35, 0.9, 0.15, 0, 1]) {
    controller.seekToFraction(frac)
    verifyMatchesCutoff(`seek-${frac}`)
  }

  // Base grid remained untouched
  assert.deepEqual(baseGrid.topZ, baseTopZSnapshot)
  assert.equal(baseGrid.tileArena!.moveCount, baseArenaMoveCount)
  console.log('  playback seek & cutoff parity: PASSED')
}

function testZeroGcCapacityGrowthAndDeterminism(): void {
  console.log('Testing zero-GC capacity growth, diagonal tightness, and determinism...')
  const grid = makeFlatBlockGrid(0, 0, 1, 160, 160, 0, 20)
  const table = createMoveTable(32)
  const slot = moveTableToolSlot(table, {
    toolType: 'ball_endmill',
    toolRadius: 2,
    vBitAngle: null,
  })
  const arena = createTileSegmentArena(grid, table, { tileCells: 16, initialNodeCapacity: 16 })
  assert.equal(arena.nodeCapacity, 16)
  assert.equal(arena.tilesX, 10)
  assert.equal(arena.tilesY, 10)
  assert.equal(arena.tileWorldSize, 16)

  // Append a long diagonal move across the 160 x 160 grid: off-diagonal corner tiles must stay empty
  const diagMove: ToolpathMove = { kind: 'cut', from: { x: 8, y: 8, z: 12 }, to: { x: 152, y: 152, z: 12 } }
  const diagIdx = appendMoveTableEntry(table, diagMove, slot)
  arena.appendMove(diagIdx)
  // Deduplication check: appending same move index again must not add nodes
  const nodesAfterDiag = arena.nodeCount
  arena.appendMove(diagIdx)
  assert.equal(arena.nodeCount, nodesAfterDiag)
  assert.equal(arena.tileSegHead[0 * arena.tilesX + 9], -1, 'far top-right tile should not overlap diagonal')
  assert.equal(arena.tileSegHead[9 * arena.tilesX + 0], -1, 'far bottom-left tile should not overlap diagonal')
  assert.ok(arena.tileSegHead[5 * arena.tilesX + 5] >= 0, 'center tile must overlap diagonal')

  // Append many moves to force capacity doubling multiple times (16 -> 32 -> 64 -> 128 -> 256 -> 512)
  for (let i = 0; i < 80; i += 1) {
    const m: ToolpathMove = {
      kind: 'cut',
      from: { x: 20 + (i % 8) * 12, y: 20 + Math.floor(i / 8) * 10, z: 10 },
      to: { x: 40 + (i % 8) * 12, y: 36 + Math.floor(i / 8) * 10, z: 8 },
    }
    const idx = appendMoveTableEntry(table, m, slot)
    arena.appendMove(idx)
  }
  assert.ok(arena.nodeCount > 200, `expected >200 nodes, got ${arena.nodeCount}`)
  assert.ok(arena.nodeCapacity >= arena.nodeCount)
  // Capacity stays power-of-two multiple of initial 16
  assert.equal(arena.nodeCapacity & (arena.nodeCapacity - 1), 0)

  // Verify tileMoveIndices matches direct linked-list traversal
  for (let ty = 0; ty < arena.tilesY; ty += 1) {
    for (let tx = 0; tx < arena.tilesX; tx += 1) {
      const indices = arena.tileMoveIndices(tx, ty)
      const traversed: number[] = []
      let node = arena.tileSegHead[ty * arena.tilesX + tx]
      while (node >= 0) {
        traversed.push(arena.nodeMoveIndex[node])
        node = arena.nodeNext[node]
      }
      assert.deepEqual(Array.from(indices), traversed)
    }
  }

  // Determinism across repeated replay + chunked replay parity
  const items = [
    makeReplayItem('ball_endmill', 2, [
      { kind: 'cut', from: { x: 10, y: 10, z: 14 }, to: { x: 50, y: 42, z: 6 } },
      { kind: 'cut', from: { x: 50, y: 42, z: 6 }, to: { x: 12, y: 60, z: 10 } },
    ]),
  ]
  const g1 = makeFlatBlockGrid(0, 0, 1, 80, 80, 0, 20)
  const g2 = makeFlatBlockGrid(0, 0, 1, 80, 80, 0, 20)
  replayItemsIntoGrid(g1, items)
  replayItemsIntoGrid(g2, items)
  assert.deepEqual(g1.tileArena!.tileSegHead, g2.tileArena!.tileSegHead)
  assert.deepEqual(g1.tileArena!.tileSegTail, g2.tileArena!.tileSegTail)
  assert.deepEqual(
    g1.tileArena!.nodeMoveIndex.subarray(0, g1.tileArena!.nodeCount),
    g2.tileArena!.nodeMoveIndex.subarray(0, g2.tileArena!.nodeCount),
  )
  assert.deepEqual(
    g1.tileArena!.nodeNext.subarray(0, g1.tileArena!.nodeCount),
    g2.tileArena!.nodeNext.subarray(0, g2.tileArena!.nodeCount),
  )

  // Wrapped rotary grid carries no tileArena
  const wrappedGrid: SimulationGrid = {
    originX: 0,
    originY: 0,
    cellSize: 1,
    cols: 32,
    rows: 32,
    stockBottomZ: 0,
    stockTopZ: 20,
    wrap: { axis: 'x', period: 32 },
    topZ: new Float32Array(32 * 32).fill(20),
  }
  replayItemsIntoGrid(wrappedGrid, [makeReplayItem('flat_endmill', 2, [{ kind: 'cut', from: { x: 4, y: 4, z: 12 }, to: { x: 20, y: 4, z: 12 } }])])
  assert.equal(wrappedGrid.tileArena, undefined)
  console.log('  zero-GC growth, diagonal tightness & determinism: PASSED')
}

async function testChunkedReplayParity(): Promise<void> {
  console.log('Testing chunked replay tileArena parity...')
  const moves: ToolpathMove[] = [
    { kind: 'cut', from: { x: 6, y: 6, z: 15 }, to: { x: 42, y: 18, z: 7 } },
    { kind: 'cut', from: { x: 42, y: 18, z: 7 }, to: { x: 20, y: 44, z: 12 } },
  ]
  const items = [makeReplayItem('ball_endmill', 3, moves)]
  const syncGrid = makeFlatBlockGrid(0, 0, 0.5, 96, 96, 0, 20)
  const chunkGrid = makeFlatBlockGrid(0, 0, 0.5, 96, 96, 0, 20)
  replayItemsIntoGrid(syncGrid, items)
  const chunkResult = await replayItemsIntoGridChunked(chunkGrid, items, { sliceMs: 0, yieldToPaint: async () => {} })
  assert.ok(chunkResult !== null)
  assert.ok(chunkGrid.tileArena)
  assert.deepEqual(syncGrid.tileArena!.tileSegHead, chunkGrid.tileArena!.tileSegHead)
  assert.deepEqual(
    syncGrid.tileArena!.nodeMoveIndex.subarray(0, syncGrid.tileArena!.nodeCount),
    chunkGrid.tileArena!.nodeMoveIndex.subarray(0, chunkGrid.tileArena!.nodeCount),
  )
  assert.equal(
    syncGrid.tileArena!.sampleExactCutZAt(24.3, 14.7),
    chunkGrid.tileArena!.sampleExactCutZAt(24.3, 14.7),
  )
  console.log('  chunked replay parity: PASSED')
}

async function main(): Promise<void> {
  testAllProfilesAndSlopedOracle()
  testFullPanelMicroGrooveRecoveryOracle()
  testPlaybackSeeksAndCutoff()
  testZeroGcCapacityGrowthAndDeterminism()
  await testChunkedReplayParity()
  console.log('\nAll TileSegmentArena tests PASSED.')
}

void main()
