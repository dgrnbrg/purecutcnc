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
 * Noise-smoothed surface gradient, principal curvatures, directional
 * cross-pass curvature, and closed-form adaptive scallop spacing (Contract 01 §2).
 *
 * Pre-smooths a separate `Float32Array` copy of `HeightMap.data` via separable
 * 3-sigma Gaussian blur (`sigmaCells = clamp((0.15 * r_tip) / cellSize, 1, 4)`)
 * and NEVER mutates the caller's height array.
 */

export interface SurfaceCurvatureField {
  readonly width: number
  readonly height: number
  readonly cellSize: number
  readonly sigmaCells: number
  readonly smoothedZ: Float32Array // Separate copy; NEVER mutates HeightMap.data
  readonly gradX: Float32Array
  readonly gradY: Float32Array
  readonly kappa1: Float32Array
  readonly kappa2: Float32Array
  readonly maxGradBlock: Float32Array
  readonly maxCurvBlock: Float32Array
}

export interface SurfaceTileBounds {
  readonly x0: number
  readonly y0: number
  readonly tileWidth: number
  readonly tileHeight: number
}

export interface CurvatureTileResult {
  readonly x0: number
  readonly y0: number
  readonly tileWidth: number
  readonly tileHeight: number
  readonly smoothedZ: Float32Array
  readonly gradX: Float32Array
  readonly gradY: Float32Array
  readonly kappa1: Float32Array
  readonly kappa2: Float32Array
}

/**
 * Compute Gaussian smoothing radius in grid cells:
 * `sigmaCells = clamp((0.15 * effectiveTipRadius) / cellSize, 1, 4)`.
 */
export function computeCurvatureSigmaCells(
  effectiveTipRadius: number,
  cellSize: number,
): number {
  const safeRadius = Number.isFinite(effectiveTipRadius) && effectiveTipRadius > 0 ? effectiveTipRadius : 0
  const safeCell = Number.isFinite(cellSize) && cellSize > 0 ? cellSize : 1
  const raw = (0.15 * safeRadius) / safeCell
  return Math.min(4, Math.max(1, raw))
}

/**
 * Exact halo apron width `H_curv = ceil(3 * sigmaCells) + 1` required for
 * zero-seam tiled curvature evaluation (Contract 02 §2).
 */
export function curvatureHaloCells(sigmaCells: number): number {
  return Math.ceil(3 * sigmaCells) + 1
}

function gaussianKernel1D(sigmaCells: number, radius: number): Float64Array {
  const weights = new Float64Array(radius * 2 + 1)
  const invTwoSigmaSq = 0.5 / (sigmaCells * sigmaCells)
  for (let k = -radius; k <= radius; k += 1) {
    weights[k + radius] = Math.exp(-(k * k) * invTwoSigmaSq)
  }
  return weights
}

function isFiniteCell(z: number): boolean {
  return Number.isFinite(z) && Math.abs(z) < 1e30
}

/**
 * Compute smoothed Z, gradients, and principal curvatures for a single tile
 * `[x0, x0 + tileWidth) x [y0, y0 + tileHeight)` using a padded window of
 * `halo` cells around the tile.
 */
export function computeSurfaceCurvatureTile(
  grid: { data: Float32Array; width: number; height: number; cellSize: number },
  effectiveTipRadius: number,
  tile: SurfaceTileBounds,
  haloOverride?: number,
): CurvatureTileResult {
  const { data, width, height, cellSize } = grid
  const { x0, y0, tileWidth, tileHeight } = tile
  const sigmaCells = computeCurvatureSigmaCells(effectiveTipRadius, cellSize)
  const blurRadius = Math.ceil(3 * sigmaCells)
  const halo = haloOverride !== undefined ? Math.max(0, Math.floor(haloOverride)) : blurRadius + 1

  const pX0 = Math.max(0, x0 - halo)
  const pY0 = Math.max(0, y0 - halo)
  const pX1 = Math.min(width, x0 + tileWidth + halo)
  const pY1 = Math.min(height, y0 + tileHeight + halo)
  const pW = Math.max(0, pX1 - pX0)
  const pH = Math.max(0, pY1 - pY0)
  const pLen = pW * pH

  const horiz = new Float32Array(pLen)
  const smoothPad = new Float32Array(pLen)
  const weights = gaussianKernel1D(sigmaCells, blurRadius)

  // Pass 1: horizontal 1D Gaussian blur inside padded tile bounds.
  for (let pr = 0; pr < pH; pr += 1) {
    const gr = pY0 + pr
    const gRowOff = gr * width
    const pRowOff = pr * pW
    for (let pc = 0; pc < pW; pc += 1) {
      const gc = pX0 + pc
      const center = data[gRowOff + gc]
      if (!isFiniteCell(center)) {
        horiz[pRowOff + pc] = Number.NEGATIVE_INFINITY
        continue
      }
      let sum = 0
      let wSum = 0
      for (let k = -blurRadius; k <= blurRadius; k += 1) {
        const tc = pc + k < 0 ? 0 : pc + k >= pW ? pW - 1 : pc + k
        const v = data[gRowOff + (pX0 + tc)]
        if (!isFiniteCell(v)) continue
        const w = weights[k + blurRadius]
        sum += w * v
        wSum += w
      }
      horiz[pRowOff + pc] = wSum > 0 ? sum / wSum : Number.NEGATIVE_INFINITY
    }
  }

  // Pass 2: vertical 1D Gaussian blur inside padded tile bounds.
  for (let pr = 0; pr < pH; pr += 1) {
    const pRowOff = pr * pW
    for (let pc = 0; pc < pW; pc += 1) {
      const center = horiz[pRowOff + pc]
      if (!isFiniteCell(center)) {
        smoothPad[pRowOff + pc] = Number.NEGATIVE_INFINITY
        continue
      }
      let sum = 0
      let wSum = 0
      for (let k = -blurRadius; k <= blurRadius; k += 1) {
        const tr = pr + k < 0 ? 0 : pr + k >= pH ? pH - 1 : pr + k
        const v = horiz[tr * pW + pc]
        if (!isFiniteCell(v)) continue
        const w = weights[k + blurRadius]
        sum += w * v
        wSum += w
      }
      smoothPad[pRowOff + pc] = wSum > 0 ? sum / wSum : Number.NEGATIVE_INFINITY
    }
  }

  const outLen = tileWidth * tileHeight
  const smoothedZ = new Float32Array(outLen)
  const gradX = new Float32Array(outLen)
  const gradY = new Float32Array(outLen)
  const kappa1 = new Float32Array(outLen)
  const kappa2 = new Float32Array(outLen)

  const inv2Cs = 0.5 / cellSize
  const invCs = 1 / cellSize
  const invCsSq = 1 / (cellSize * cellSize)
  const inv4CsSq = 0.25 * invCsSq

  for (let lr = 0; lr < tileHeight; lr += 1) {
    const gr = y0 + lr
    const pr = gr - pY0
    const pRow = pr * pW
    const outRow = lr * tileWidth
    for (let lc = 0; lc < tileWidth; lc += 1) {
      const gc = x0 + lc
      const pc = gc - pX0
      const outIdx = outRow + lc
      const zc = smoothPad[pRow + pc]
      smoothedZ[outIdx] = zc
      if (!isFiniteCell(zc)) {
        gradX[outIdx] = 0
        gradY[outIdx] = 0
        kappa1[outIdx] = 0
        kappa2[outIdx] = 0
        continue
      }

      const hasLeft = pc > 0 && isFiniteCell(smoothPad[pRow + pc - 1])
      const hasRight = pc + 1 < pW && isFiniteCell(smoothPad[pRow + pc + 1])
      const hasUp = pr > 0 && isFiniteCell(smoothPad[(pr - 1) * pW + pc])
      const hasDown = pr + 1 < pH && isFiniteCell(smoothPad[(pr + 1) * pW + pc])

      const zL = hasLeft ? smoothPad[pRow + pc - 1] : zc
      const zR = hasRight ? smoothPad[pRow + pc + 1] : zc
      const zU = hasUp ? smoothPad[(pr - 1) * pW + pc] : zc
      const zD = hasDown ? smoothPad[(pr + 1) * pW + pc] : zc

      const zx = hasLeft && hasRight
        ? (zR - zL) * inv2Cs
        : hasRight
          ? (zR - zc) * invCs
          : hasLeft
            ? (zc - zL) * invCs
            : 0
      const zy = hasUp && hasDown
        ? (zD - zU) * inv2Cs
        : hasDown
          ? (zD - zc) * invCs
          : hasUp
            ? (zc - zU) * invCs
            : 0

      const zxx = hasLeft && hasRight ? (zR - 2 * zc + zL) * invCsSq : 0
      const zyy = hasUp && hasDown ? (zD - 2 * zc + zU) * invCsSq : 0

      let zxy = 0
      if (hasLeft && hasRight && hasUp && hasDown) {
        const zUL = smoothPad[(pr - 1) * pW + pc - 1]
        const zUR = smoothPad[(pr - 1) * pW + pc + 1]
        const zDL = smoothPad[(pr + 1) * pW + pc - 1]
        const zDR = smoothPad[(pr + 1) * pW + pc + 1]
        if (isFiniteCell(zUL) && isFiniteCell(zUR) && isFiniteCell(zDL) && isFiniteCell(zDR)) {
          zxy = (zDR - zDL - zUR + zUL) * inv4CsSq
        }
      }

      const w2 = 1 + zx * zx + zy * zy
      const w = Math.sqrt(w2)
      const H = -((1 + zx * zx) * zyy - 2 * zx * zy * zxy + (1 + zy * zy) * zxx) / (2 * w2 * w)
      const K = (zxx * zyy - zxy * zxy) / (w2 * w2)
      const disc = Math.sqrt(Math.max(0, H * H - K))

      gradX[outIdx] = zx
      gradY[outIdx] = zy
      kappa1[outIdx] = H + disc
      kappa2[outIdx] = H - disc
    }
  }

  return { x0, y0, tileWidth, tileHeight, smoothedZ, gradX, gradY, kappa1, kappa2 }
}

/**
 * Build 4x4 block maxima of gradient magnitude `hypot(gradX, gradY)` and
 * absolute principal curvature `max(|kappa1|, |kappa2|)` (Contract 02 §3).
 */
export function buildCurvatureBlockMaxima(
  width: number,
  height: number,
  gradX: Float32Array,
  gradY: Float32Array,
  kappa1: Float32Array,
  kappa2: Float32Array,
): { maxGradBlock: Float32Array; maxCurvBlock: Float32Array } {
  if (width <= 0 || height <= 0) {
    return { maxGradBlock: new Float32Array(0), maxCurvBlock: new Float32Array(0) }
  }
  const bCols = (width + 3) >> 2
  const bRows = (height + 3) >> 2
  const bLen = bCols * bRows
  const maxGradBlock = new Float32Array(bLen)
  const maxCurvBlock = new Float32Array(bLen)

  for (let br = 0; br < bRows; br += 1) {
    const r0 = br << 2
    const r1 = r0 + 4 < height ? r0 + 4 : height
    const bRowOff = br * bCols
    for (let bc = 0; bc < bCols; bc += 1) {
      const c0 = bc << 2
      const c1 = c0 + 4 < width ? c0 + 4 : width
      let maxG = 0
      let maxK = 0
      for (let r = r0; r < r1; r += 1) {
        const rowOff = r * width
        for (let c = c0; c < c1; c += 1) {
          const idx = rowOff + c
          const g = Math.hypot(gradX[idx], gradY[idx])
          if (g > maxG) maxG = g
          const k = Math.max(Math.abs(kappa1[idx]), Math.abs(kappa2[idx]))
          if (k > maxK) maxK = k
        }
      }
      maxGradBlock[bRowOff + bc] = maxG
      maxCurvBlock[bRowOff + bc] = maxK
    }
  }

  return { maxGradBlock, maxCurvBlock }
}

/**
 * Stitch disjoint interior tile results into a complete `SurfaceCurvatureField`
 * and compute 4x4 block maxima.
 */
export function assembleSurfaceCurvatureFieldFromTiles(
  width: number,
  height: number,
  cellSize: number,
  sigmaCells: number,
  tiles: readonly CurvatureTileResult[],
): SurfaceCurvatureField {
  const len = width * height
  const smoothedZ = new Float32Array(len)
  const gradX = new Float32Array(len)
  const gradY = new Float32Array(len)
  const kappa1 = new Float32Array(len)
  const kappa2 = new Float32Array(len)

  for (const tile of tiles) {
    for (let lr = 0; lr < tile.tileHeight; lr += 1) {
      const dstRow = (tile.y0 + lr) * width + tile.x0
      const srcRow = lr * tile.tileWidth
      const srcEnd = srcRow + tile.tileWidth
      smoothedZ.set(tile.smoothedZ.subarray(srcRow, srcEnd), dstRow)
      gradX.set(tile.gradX.subarray(srcRow, srcEnd), dstRow)
      gradY.set(tile.gradY.subarray(srcRow, srcEnd), dstRow)
      kappa1.set(tile.kappa1.subarray(srcRow, srcEnd), dstRow)
      kappa2.set(tile.kappa2.subarray(srcRow, srcEnd), dstRow)
    }
  }

  const { maxGradBlock, maxCurvBlock } = buildCurvatureBlockMaxima(width, height, gradX, gradY, kappa1, kappa2)
  return {
    width,
    height,
    cellSize,
    sigmaCells,
    smoothedZ,
    gradX,
    gradY,
    kappa1,
    kappa2,
    maxGradBlock,
    maxCurvBlock,
  }
}

/**
 * Synchronously build a noise-smoothed curvature field from a height grid.
 * Never mutates `grid.data`.
 */
export function buildSurfaceCurvatureField(
  grid: { data: Float32Array; width: number; height: number; cellSize: number },
  effectiveTipRadius: number,
): SurfaceCurvatureField {
  const { width, height, cellSize } = grid
  const sigmaCells = computeCurvatureSigmaCells(effectiveTipRadius, cellSize)
  if (width <= 0 || height <= 0) {
    return {
      width,
      height,
      cellSize,
      sigmaCells,
      smoothedZ: new Float32Array(0),
      gradX: new Float32Array(0),
      gradY: new Float32Array(0),
      kappa1: new Float32Array(0),
      kappa2: new Float32Array(0),
      maxGradBlock: new Float32Array(0),
      maxCurvBlock: new Float32Array(0),
    }
  }
  const fullTile = computeSurfaceCurvatureTile(grid, effectiveTipRadius, {
    x0: 0,
    y0: 0,
    tileWidth: width,
    tileHeight: height,
  })
  const { maxGradBlock, maxCurvBlock } = buildCurvatureBlockMaxima(
    width,
    height,
    fullTile.gradX,
    fullTile.gradY,
    fullTile.kappa1,
    fullTile.kappa2,
  )
  return {
    width,
    height,
    cellSize,
    sigmaCells,
    smoothedZ: fullTile.smoothedZ,
    gradX: fullTile.gradX,
    gradY: fullTile.gradY,
    kappa1: fullTile.kappa1,
    kappa2: fullTile.kappa2,
    maxGradBlock,
    maxCurvBlock,
  }
}

/**
 * Evaluate cross-pass cosine slope `cosThetaPerp` and directional normal
 * curvature `kappaPerp` along unit XY direction `u = (ux, uy)` at `cellIndex`
 * (Contract 01 §2). Positive `kappaPerp` = convex dome; negative = concave bowl.
 */
export function directionalCurvatureAndCosSlope(
  field: SurfaceCurvatureField,
  cellIndex: number,
  ux: number,
  uy: number,
): { cosThetaPerp: number; kappaPerp: number } {
  const { width, height, cellSize, smoothedZ, gradX, gradY } = field
  const total = width * height
  if (cellIndex < 0 || cellIndex >= total || !isFiniteCell(smoothedZ[cellIndex])) {
    return { cosThetaPerp: 1, kappaPerp: 0 }
  }
  const uLen = Math.hypot(ux, uy)
  if (!Number.isFinite(uLen) || uLen <= 1e-12) {
    return { cosThetaPerp: 1, kappaPerp: 0 }
  }
  const nx = ux / uLen
  const ny = uy / uLen

  const zx = gradX[cellIndex]
  const zy = gradY[cellIndex]
  const zu = zx * nx + zy * ny
  const denom = 1 + zu * zu
  const cosThetaPerp = 1 / Math.sqrt(denom)

  const col = cellIndex % width
  const row = (cellIndex - col) / width
  const zc = smoothedZ[cellIndex]

  const hasLeft = col > 0 && isFiniteCell(smoothedZ[cellIndex - 1])
  const hasRight = col + 1 < width && isFiniteCell(smoothedZ[cellIndex + 1])
  const hasUp = row > 0 && isFiniteCell(smoothedZ[cellIndex - width])
  const hasDown = row + 1 < height && isFiniteCell(smoothedZ[cellIndex + width])

  const invCsSq = 1 / (cellSize * cellSize)
  const zxx = hasLeft && hasRight
    ? (smoothedZ[cellIndex + 1] - 2 * zc + smoothedZ[cellIndex - 1]) * invCsSq
    : 0
  const zyy = hasUp && hasDown
    ? (smoothedZ[cellIndex + width] - 2 * zc + smoothedZ[cellIndex - width]) * invCsSq
    : 0

  let zxy = 0
  if (hasLeft && hasRight && hasUp && hasDown) {
    const zUL = smoothedZ[(row - 1) * width + col - 1]
    const zUR = smoothedZ[(row - 1) * width + col + 1]
    const zDL = smoothedZ[(row + 1) * width + col - 1]
    const zDR = smoothedZ[(row + 1) * width + col + 1]
    if (isFiniteCell(zUL) && isFiniteCell(zUR) && isFiniteCell(zDL) && isFiniteCell(zDR)) {
      zxy = (zDR - zDL - zUR + zUL) * 0.25 * invCsSq
    }
  }

  const zuu = zxx * nx * nx + 2 * zxy * nx * ny + zyy * ny * ny
  const kappaPerp = -zuu / (denom * Math.sqrt(denom))
  return { cosThetaPerp, kappaPerp }
}

/**
 * Closed-form adaptive cross-pass XY scallop spacing `s_xy` (Contract 01 §2).
 *
 * Clamps effective radius to `[0.1 * r_tip, 6 * r_tip]` so concave bowls
 * (`kappaPerp < 0`) widen spacing safely without singularity, and clamps
 * final XY spacing to `[bounds.sMin, bounds.sMax]`.
 */
export function adaptiveScallopSpacing(
  hTarget: number,
  effectiveTipRadius: number,
  cosThetaPerp: number,
  kappaPerp: number,
  bounds: { sFlat: number; sMin: number; sMax: number },
): number {
  const sLo = Math.min(bounds.sMin, bounds.sMax)
  const sHi = Math.max(bounds.sMin, bounds.sMax)
  if (!Number.isFinite(effectiveTipRadius) || effectiveTipRadius <= 0) {
    return Math.min(sHi, Math.max(sLo, bounds.sFlat))
  }
  if (!Number.isFinite(hTarget) || hTarget <= 0) {
    return sLo
  }
  const safeKappa = Number.isFinite(kappaPerp) ? kappaPerp : 0
  const safeCos = Number.isFinite(cosThetaPerp) ? Math.max(0, Math.min(1, cosThetaPerp)) : 1
  const invReff = 1 / effectiveTipRadius + safeKappa
  const rEff = invReff <= 1 / (6 * effectiveTipRadius)
    ? 6 * effectiveTipRadius
    : Math.max(0.1 * effectiveTipRadius, 1 / invReff)
  const hc = Math.min(hTarget, 0.95 * rEff)
  const s3D = 2 * Math.sqrt(Math.max(0, 2 * rEff * hc - hc * hc))
  const sXY = s3D * safeCos
  return Math.min(sHi, Math.max(sLo, sXY))
}
