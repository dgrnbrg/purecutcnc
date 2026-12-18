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
 * Byte-identical parity and 64x64 active-tile bitset verification for
 * `modelSlabUndercutPaths()` and `rasterOutlineActiveTilePaths()`.
 *
 * Run with: npx tsx src/engine/toolpaths/modelSlabUndercut.test.ts
 */

import assert from 'node:assert/strict'
import { test } from 'node:test'
import type { STLTransformedData } from '../csg'
import { DEFAULT_CLIPPER_SCALE, toClipperPath } from './geometry'
import {
  markConvexPolygonFlat,
  modelSlabUndercutPaths,
  rasterOutlineActiveTilePaths,
  type UndercutRasterScratch,
} from './modelSection'
import { pointInClipperPaths } from './modelProtection'
import { rasterOutlinePaths, type RasterFrame } from './rasterOutline'

const FRAME: RasterFrame = { originX: -3.21234567, originY: 7.65432123, cell: 0.0123456, scale: 10_000 }

function makeActiveRasterFromLines(rows: string[]) {
  const lines = [...rows].reverse()
  const cols = lines[0].length
  const rowCount = lines.length
  const marked = new Uint8Array(cols * rowCount)
  const rowFirst = new Int32Array(rowCount).fill(cols)
  const rowLast = new Int32Array(rowCount).fill(-1)
  const tileCols = (cols + 63) >> 6
  const tileRows = (rowCount + 63) >> 6
  const activeTiles = new Uint32Array((tileCols * tileRows + 31) >>> 5)
  lines.forEach((line, row) => {
    for (let col = 0; col < cols; col += 1) {
      if (line[col] !== '#') continue
      marked[row * cols + col] = 1
      rowFirst[row] = Math.min(rowFirst[row], col)
      rowLast[row] = Math.max(rowLast[row], col)
      const bitIdx = (row >> 6) * tileCols + (col >> 6)
      activeTiles[bitIdx >>> 5] |= 1 << (bitIdx & 31)
    }
  })
  return { marked, cols, rows: rowCount, rowFirst, rowLast, activeTiles, tileCols, tileRows }
}

type Corner = [number, number, number]

function appendHexahedron(vertices: number[], indices: number[], lower: Corner[], upper: Corner[]): void {
  const offset = vertices.length / 3
  for (const corner of [...lower, ...upper]) vertices.push(corner[0], corner[1], corner[2])
  const faces = [
    [0, 2, 1], [0, 3, 2],
    [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4],
    [1, 2, 6], [1, 6, 5],
    [2, 3, 7], [2, 7, 6],
    [3, 0, 4], [3, 4, 7],
  ]
  for (const face of faces) {
    indices.push(offset + face[0], offset + face[1], offset + face[2])
  }
}

function appendBox(
  vertices: number[],
  indices: number[],
  minX: number,
  minY: number,
  maxX: number,
  maxY: number,
  minZ: number,
  maxZ: number,
): void {
  const quad = (z: number): Corner[] => [
    [minX, minY, z],
    [maxX, minY, z],
    [maxX, maxY, z],
    [minX, maxY, z],
  ]
  appendHexahedron(vertices, indices, quad(minZ), quad(maxZ))
}

function makeTransformedMesh(vertices: number[], indices: number[]): STLTransformedData {
  return {
    positions: new Float32Array(vertices),
    index: new Uint32Array(indices),
    rawMinZ: 0,
    meshHeight: 10,
  }
}

test('rasterOutlineActiveTilePaths is byte-identical to rasterOutlinePaths across 64x64 tile boundaries', () => {
  const patterns: string[][] = [
    ['#'],
    ['####', '#..#', '#..#', '####'],
    ['.#', '#.'],
    ['#.#.', '.#.#', '#.#.', '.#.#'],
  ]
  for (const pat of patterns) {
    const r = makeActiveRasterFromLines(pat)
    const legacy = rasterOutlinePaths(r, FRAME)
    const active = rasterOutlineActiveTilePaths(r, FRAME)
    assert.deepEqual(active, legacy)
  }

  // Multi-tile 140x140 raster spanning tile boundaries at col=64, col=128, row=64, row=128
  // with both localized clusters and diagonal islands.
  const size = 140
  const rows = Array.from({ length: size }, (_, row) => {
    const chars = new Array<string>(size).fill('.')
    if (row >= 62 && row <= 66) {
      for (let col = 62; col <= 67; col += 1) chars[col] = '#'
    }
    if (row >= 127 && row <= 132) {
      for (let col = 126; col <= 134; col += 1) chars[col] = '#'
    }
    if (row === 5) chars[135] = '#'
    return chars.join('')
  })
  const multiTile = makeActiveRasterFromLines(rows)
  assert.deepEqual(rasterOutlineActiveTilePaths(multiTile, FRAME), rasterOutlinePaths(multiTile, FRAME))

  // Random multi-tile rasters up to 80x80.
  let seed = 4242
  const rand = (): number => {
    seed = (seed * 1664525 + 1013904223) >>> 0
    return seed / 4294967296
  }
  for (let trial = 0; trial < 25; trial += 1) {
    const w = 1 + Math.floor(rand() * 80)
    const h = 1 + Math.floor(rand() * 80)
    const density = 0.05 + rand() * 0.5
    const gridRows = Array.from({ length: h }, () =>
      Array.from({ length: w }, () => (rand() < density ? '#' : '.')).join(''),
    )
    const r = makeActiveRasterFromLines(gridRows)
    assert.deepEqual(rasterOutlineActiveTilePaths(r, FRAME), rasterOutlinePaths(r, FRAME), `trial ${trial}`)
  }
})

test('modelSlabUndercutPaths returns empty on zero-undercut box and captures localized + tile-boundary overhangs', () => {
  // 1. Zero-undercut box inside keepOut -> empty
  {
    const vertices: number[] = []
    const indices: number[] = []
    appendBox(vertices, indices, 0, 0, 20, 20, 0, 10)
    const model = makeTransformedMesh(vertices, indices)
    const keepOut = [toClipperPath([{ x: 0, y: 0 }, { x: 20, y: 0 }, { x: 20, y: 20 }, { x: 0, y: 20 }], DEFAULT_CLIPPER_SCALE)]
    const scratch: UndercutRasterScratch = { buffers: null }
    const out = modelSlabUndercutPaths(model, 2, 8, keepOut, 0.01, scratch, 'mm')
    assert.equal(out.length, 0)
  }

  // 2. Large 200x200 plate with a tiny localized overhang strictly between Z=3 and Z=7
  //    sitting right at col = 64 boundary (to catch `(col - 1) >> 6` off-by-one tile bitset bugs).
  //    decimationTolerance = 0.2 -> margin = 0.2, cell = 0.1 -> 64 cells = 6.4 mm -> originX = -0.1 -> col=64 at x = 6.3 mm!
  {
    const vertices: number[] = []
    const indices: number[] = []
    // Main base [0..200] x [0..200] at Z=0..10 (inside keepOut)
    appendBox(vertices, indices, 0, 0, 200, 200, 0, 10)
    // Localized overhang lip outside keepOut at X=[6.30..7.50], Y=[10..12], Z=[4.0..6.0]
    // Notice X=6.35 is right on col=64 (with originX = -0.1, cell = 0.1 -> floor((6.35 - (-0.1))/0.1) = 64)!
    // Put the keepOut over [0..6.30] and [7.50..200]? Easier: keepOut is [0..200]x[0..200] MINUS a pocket [6.0..10.0]x[6.0..14.0],
    // OR make base [0..6.2]x[0..200] + [198..200]x[0..200] so overhang at X=[6.2..7.4], Y=[10..12] sits right on col 64!
    const v2: number[] = []
    const i2: number[] = []
    appendBox(v2, i2, 0, 0, 6.2, 200, 0, 10)
    appendBox(v2, i2, 198, 0, 200, 200, 0, 10)
    appendBox(v2, i2, 6.2, 10, 7.4, 12, 4.0, 6.0)
    const model = makeTransformedMesh(v2, i2)
    const keepOut = [
      toClipperPath([{ x: 0, y: 0 }, { x: 6.2, y: 0 }, { x: 6.2, y: 200 }, { x: 0, y: 200 }], DEFAULT_CLIPPER_SCALE),
      toClipperPath([{ x: 198, y: 0 }, { x: 200, y: 0 }, { x: 200, y: 200 }, { x: 198, y: 200 }], DEFAULT_CLIPPER_SCALE),
    ]
    const scratch: UndercutRasterScratch = { buffers: null }
    const undercut = modelSlabUndercutPaths(model, 2, 8, keepOut, 0.2, scratch, 'mm')
    assert(undercut.length > 0, 'boundary overhang across col=64 must produce undercut keep-out')
    assert(
      pointInClipperPaths(undercut, { x: 6.45, y: 11 }),
      'undercut must protect (6.45, 11) in tile col=1 (col=64+)',
    )
    assert(scratch.tileStats !== undefined, 'tileStats must be populated')
    const skipRatio = scratch.tileStats.skippedTiles / scratch.tileStats.totalTiles
    assert(skipRatio > 0.9, `expected >90% skipped tiles on localized overhang, got ${(skipRatio * 100).toFixed(1)}%`)

    // Reusing the same scratch on a second slab produces identical results.
    const scratch2: UndercutRasterScratch = { buffers: null }
    const undercutRepeat = modelSlabUndercutPaths(model, 2, 8, keepOut, 0.2, scratch, 'mm')
    const undercutFresh = modelSlabUndercutPaths(model, 2, 8, keepOut, 0.2, scratch2, 'mm')
    assert.deepEqual(undercutRepeat, undercut)
    assert.deepEqual(undercutFresh, undercut)
  }

  // 3. Direct col = 64 boundary test on markConvexPolygonFlat + rasterOutlineActiveTilePaths
  //    (catches `(col - 1) >> 6` off-by-one tile bitset mutations).
  {
    const cols = 128
    const rows = 64
    const tileCols = (cols + 63) >> 6
    const tileRows = (rows + 63) >> 6
    const marked = new Uint8Array(cols * rows)
    const rowFirst = new Int32Array(rows).fill(cols)
    const rowLast = new Int32Array(rows).fill(-1)
    const activeTiles = new Uint32Array((tileCols * tileRows + 31) >>> 5)
    // Triangle lying strictly inside cell (row=5, col=64) -> [64.2..64.8] x [5.2..5.8]
    const triBuf = new Float64Array(24)
    triBuf.set([64.2, 5.2, 0, 64.8, 5.2, 0, 64.5, 5.8, 0])
    const hit = markConvexPolygonFlat(
      triBuf, 3, 0, 0, 1, cols, rows, marked, null, rowFirst, rowLast, activeTiles, tileCols,
    )
    assert.equal(hit, true)
    const activeOut = rasterOutlineActiveTilePaths(
      { marked, cols, rows, rowFirst, rowLast, activeTiles, tileCols, tileRows },
      { originX: 0, originY: 0, cell: 1, scale: DEFAULT_CLIPPER_SCALE },
    )
    const legacyOut = rasterOutlinePaths(
      { marked, cols, rows, rowFirst, rowLast },
      { originX: 0, originY: 0, cell: 1, scale: DEFAULT_CLIPPER_SCALE },
    )
    assert.equal(activeOut.length, 1, 'col=64 single-tile cell must be traced')
    assert.deepEqual(activeOut, legacyOut)
  }
})
