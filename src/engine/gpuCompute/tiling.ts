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
 * Seam 5: Haloed Tile Planner, Patch Extractor & Interior Stitcher.
 *
 * Partitions arbitrary grids (`1,000 x 1,000` up to `4,000 x 4,000`) into
 * `T x T` interior tiles (`T = 512` default) padded by halo `H`
 * (`H = ceil(R / cellSize) + 2`), keeping every GPU dispatch bounded under
 * `MAX_TEXTURE_SIZE` and GPU TDR limits while guaranteeing zero seam
 * discontinuity on stitched interior outputs.
 */

export const DEFAULT_GPU_TILE_INTERIOR = 512
export const DEFAULT_HALO_MARGIN_CELLS = 2

export type HaloBorderMode = 'clamp-to-grid' | 'clamp-edge' | 'empty'

export interface HaloTile {
  readonly tileIndex: number
  readonly tileCol: number
  readonly tileRow: number
  /** Interior start column in full-grid coordinates. */
  readonly col0: number
  /** Interior start row in full-grid coordinates. */
  readonly row0: number
  /** Interior width (clamped for partial right-edge tiles). */
  readonly interiorWidth: number
  /** Interior height (clamped for partial bottom-edge tiles). */
  readonly interiorHeight: number
  /** Padded start column clamped to `[0, cols)`. */
  readonly paddedCol0: number
  /** Padded start row clamped to `[0, rows)`. */
  readonly paddedRow0: number
  /** Padded width clamped to `[0, cols)`. */
  readonly paddedWidth: number
  /** Padded height clamped to `[0, rows)`. */
  readonly paddedHeight: number
  /** Interior start column inside the clamped padded patch (`col0 - paddedCol0`). */
  readonly localCol0: number
  /** Interior start row inside the clamped padded patch (`row0 - paddedRow0`). */
  readonly localRow0: number
  /** Actual clamped halo cells present on the left/top/right/bottom edges. */
  readonly padLeft: number
  readonly padTop: number
  readonly padRight: number
  readonly padBottom: number
  /** Unclamped virtual padded start column (`col0 - halo`). */
  readonly virtualCol0: number
  /** Unclamped virtual padded start row (`row0 - halo`). */
  readonly virtualRow0: number
  /** Unclamped virtual padded width (`interiorWidth + 2 * halo`). */
  readonly virtualWidth: number
  /** Unclamped virtual padded height (`interiorHeight + 2 * halo`). */
  readonly virtualHeight: number
}

export interface HaloTilePlan {
  readonly cols: number
  readonly rows: number
  readonly tileInterior: number
  readonly halo: number
  readonly tileCols: number
  readonly tileRows: number
  readonly maxPaddedWidth: number
  readonly maxPaddedHeight: number
  readonly tiles: readonly HaloTile[]
}

export interface StitchHaloTileOptions {
  readonly srcStride?: number
  readonly srcOffsetX?: number
  readonly srcOffsetY?: number
}

export type TypedGridArray = Float32Array | Float64Array | Uint32Array | Int32Array | Uint8Array

/**
 * Canonical cutter halo radius in cells (`ceil(outerRadius / cellSize) + 2`).
 */
export function computeCutterHalo(outerRadius: number, cellSize: number): number {
  if (!(cellSize > 0) || !Number.isFinite(outerRadius) || outerRadius <= 0) {
    return 0
  }
  return Math.ceil(outerRadius / cellSize) + DEFAULT_HALO_MARGIN_CELLS
}

/**
 * Plan haloed `tileInterior x tileInterior` tiles over a `cols x rows` grid.
 * Handles partial edge/corner tiles cleanly.
 */
export function planHaloTiles(
  cols: number,
  rows: number,
  tileInterior = DEFAULT_GPU_TILE_INTERIOR,
  halo = 0,
): HaloTilePlan {
  const safeCols = Math.max(0, Math.floor(cols))
  const safeRows = Math.max(0, Math.floor(rows))
  const safeTile = Math.max(1, Math.floor(tileInterior))
  const safeHalo = Math.max(0, Math.floor(halo))

  if (safeCols === 0 || safeRows === 0) {
    return {
      cols: safeCols,
      rows: safeRows,
      tileInterior: safeTile,
      halo: safeHalo,
      tileCols: 0,
      tileRows: 0,
      maxPaddedWidth: 0,
      maxPaddedHeight: 0,
      tiles: [],
    }
  }

  const tileCols = Math.ceil(safeCols / safeTile)
  const tileRows = Math.ceil(safeRows / safeTile)
  const tiles: HaloTile[] = []
  let maxPaddedWidth = 0
  let maxPaddedHeight = 0

  for (let tr = 0; tr < tileRows; tr += 1) {
    const row0 = tr * safeTile
    const interiorHeight = Math.min(safeTile, safeRows - row0)
    const paddedRow0 = Math.max(0, row0 - safeHalo)
    const paddedRow1 = Math.min(safeRows, row0 + interiorHeight + safeHalo)
    const paddedHeight = paddedRow1 - paddedRow0
    const localRow0 = row0 - paddedRow0
    const padTop = localRow0
    const padBottom = paddedRow1 - (row0 + interiorHeight)
    const virtualRow0 = row0 - safeHalo
    const virtualHeight = interiorHeight + 2 * safeHalo
    if (paddedHeight > maxPaddedHeight) maxPaddedHeight = paddedHeight

    for (let tc = 0; tc < tileCols; tc += 1) {
      const col0 = tc * safeTile
      const interiorWidth = Math.min(safeTile, safeCols - col0)
      const paddedCol0 = Math.max(0, col0 - safeHalo)
      const paddedCol1 = Math.min(safeCols, col0 + interiorWidth + safeHalo)
      const paddedWidth = paddedCol1 - paddedCol0
      const localCol0 = col0 - paddedCol0
      const padLeft = localCol0
      const padRight = paddedCol1 - (col0 + interiorWidth)
      const virtualCol0 = col0 - safeHalo
      const virtualWidth = interiorWidth + 2 * safeHalo
      if (paddedWidth > maxPaddedWidth) maxPaddedWidth = paddedWidth

      tiles.push({
        tileIndex: tr * tileCols + tc,
        tileCol: tc,
        tileRow: tr,
        col0,
        row0,
        interiorWidth,
        interiorHeight,
        paddedCol0,
        paddedRow0,
        paddedWidth,
        paddedHeight,
        localCol0,
        localRow0,
        padLeft,
        padTop,
        padRight,
        padBottom,
        virtualCol0,
        virtualRow0,
        virtualWidth,
        virtualHeight,
      })
    }
  }

  return {
    cols: safeCols,
    rows: safeRows,
    tileInterior: safeTile,
    halo: safeHalo,
    tileCols,
    tileRows,
    maxPaddedWidth,
    maxPaddedHeight,
    tiles,
  }
}

/**
 * Extract a `Float32Array` patch for `tile`.
 *
 * - `'clamp-to-grid'` (default): extracts the grid-clamped `paddedWidth x paddedHeight` patch.
 * - `'clamp-edge'`: extracts the full `virtualWidth x virtualHeight` patch clamping OOB borders to edge cells.
 * - `'empty'`: extracts the full `virtualWidth x virtualHeight` patch filling OOB borders with `emptyValue`.
 */
export function extractHaloTileF32(
  src: Float32Array,
  cols: number,
  rows: number,
  tile: HaloTile,
  borderMode: HaloBorderMode = 'clamp-to-grid',
  emptyValue = Number.NEGATIVE_INFINITY,
): Float32Array {
  if (borderMode === 'clamp-to-grid') {
    const out = new Float32Array(tile.paddedWidth * tile.paddedHeight)
    for (let pr = 0; pr < tile.paddedHeight; pr += 1) {
      const srcRowOff = (tile.paddedRow0 + pr) * cols + tile.paddedCol0
      const dstRowOff = pr * tile.paddedWidth
      out.set(src.subarray(srcRowOff, srcRowOff + tile.paddedWidth), dstRowOff)
    }
    return out
  }

  const out = new Float32Array(tile.virtualWidth * tile.virtualHeight)
  const clampEdge = borderMode === 'clamp-edge'
  for (let vr = 0; vr < tile.virtualHeight; vr += 1) {
    const gr = tile.virtualRow0 + vr
    const dstRowOff = vr * tile.virtualWidth
    if (gr < 0 || gr >= rows) {
      if (!clampEdge) {
        out.fill(emptyValue, dstRowOff, dstRowOff + tile.virtualWidth)
        continue
      }
    }
    const clampedR = gr < 0 ? 0 : gr >= rows ? rows - 1 : gr
    const srcRowOff = clampedR * cols
    for (let vc = 0; vc < tile.virtualWidth; vc += 1) {
      const gc = tile.virtualCol0 + vc
      if (gc < 0 || gc >= cols) {
        if (!clampEdge) {
          out[dstRowOff + vc] = emptyValue
        } else {
          const clampedC = gc < 0 ? 0 : cols - 1
          out[dstRowOff + vc] = src[srcRowOff + clampedC]
        }
      } else {
        out[dstRowOff + vc] = src[srcRowOff + gc]
      }
    }
  }
  return out
}

/**
 * Stitch strictly the interior `[0..tile.interiorWidth) x [0..tile.interiorHeight)`
 * region of `tileData` into `dst` (`dstCols x dstRows`).
 *
 * Defaults to clamped padded layout (`srcStride = tile.paddedWidth`,
 * `srcOffsetX = tile.localCol0`, `srcOffsetY = tile.localRow0`).
 */
export function stitchHaloTile<T extends TypedGridArray>(
  dst: T,
  dstCols: number,
  dstRows: number,
  tile: HaloTile,
  tileData: T,
  options?: StitchHaloTileOptions,
): void {
  const srcStride = options?.srcStride ?? tile.paddedWidth
  const srcOffsetX = options?.srcOffsetX ?? tile.localCol0
  const srcOffsetY = options?.srcOffsetY ?? tile.localRow0

  const copyWidth = Math.min(tile.interiorWidth, dstCols - tile.col0)
  const copyHeight = Math.min(tile.interiorHeight, dstRows - tile.row0)
  if (copyWidth <= 0 || copyHeight <= 0) return

  for (let lr = 0; lr < copyHeight; lr += 1) {
    const srcStart = (srcOffsetY + lr) * srcStride + srcOffsetX
    const dstStart = (tile.row0 + lr) * dstCols + tile.col0
    for (let lc = 0; lc < copyWidth; lc += 1) {
      dst[dstStart + lc] = tileData[srcStart + lc]
    }
  }
}
