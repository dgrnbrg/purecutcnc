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
 * Multi-level hierarchical Max-Z mipmap pyramid, O(W·H) separable lower-bound
 * grid seeding, and conservative link-segment culling built atop `surfacePyramid.ts`.
 *
 * All pruning bounds are strictly conservative so point queries, smooth
 * contact queries, and full-grid `buildCutterLocationGrid` produce `0-ULP`
 * `Object.is`-bit-exact `Float64` outputs matching `safeToolTipZAtBruteForce`
 * and `smoothToolTipZAt`.
 */

import {
  ARGMAX_MIN_CELLS,
  tryBuildCutterLocationGridGpu,
} from '../gpuCompute/argmaxCutterDropGpu'
import type { Point } from '../../types/project'
import type { ExactCutterSupport } from './exactCutterSupport'
import {
  getCachedCircularRowChords,
  getCachedHeightBlockPyramid,
  safeToolTipZAtWithPyramid,
  type BlockSummaryPyramid,
  type PyramidCutterProfile,
  type PyramidHeightGrid,
} from './surfacePyramid'
import type { NormalizedTool, ToolpathPoint } from './types'

export interface HeightMapPyramidLevel {
  readonly cols: number
  readonly rows: number
  readonly shift: number
  readonly blockSize: number
  readonly maxZ: Float32Array
}

export interface HeightMapPyramid {
  readonly base: BlockSummaryPyramid
  readonly levels: readonly HeightMapPyramidLevel[]
  readonly width: number
  readonly height: number
}

export interface PyramidQueryStats {
  visitedNodes: number
  visitedCells: number
  prunedNodes: number
}

export interface SmoothContactResult {
  direct: number
  contactCol: number
  contactRow: number
  bestFluteDirect: number
  bestShankDirect: number
}

export interface BuildCutterLocationGridOptions {
  readonly validMask?: Uint8Array
  readonly axialLeave?: number
  readonly cellPad?: number
  readonly onlyFiniteDataCells?: boolean
  readonly stats?: PyramidQueryStats
}

export interface CutterLocationGridResult {
  readonly cutterLocationZ: Float64Array
  readonly valid: Uint8Array
  readonly validCells: number
  readonly seedTipZ: Float64Array
}

const MAX_LEVELS = 12
const MAX_CHILDREN_PER_LEVEL = 16

// Preallocated per-level child sorting scratch for zero-alloc recursion.
// Safe across recursive descent because each level `L` only touches slice `[L*16 .. L*16+15]`.
const scratchNodeRows = new Int32Array(MAX_LEVELS * MAX_CHILDREN_PER_LEVEL)
const scratchNodeCols = new Int32Array(MAX_LEVELS * MAX_CHILDREN_PER_LEVEL)
const scratchNodeUpper = new Float64Array(MAX_LEVELS * MAX_CHILDREN_PER_LEVEL)

const heightMapPyramidCache = new WeakMap<object, HeightMapPyramid>()
const toolProfileCache = new WeakMap<NormalizedTool, PyramidCutterProfile>()

/**
 * Convert a `NormalizedTool` into the canonical `PyramidCutterProfile`, cached
 * weakly by tool reference.
 */
export function toPyramidCutterProfile(tool: NormalizedTool): PyramidCutterProfile {
  const cached = toolProfileCache.get(tool)
  if (cached !== undefined) return cached
  let profile: PyramidCutterProfile
  if (tool.type === 'tapered_ball_endmill' && tool.taperedBall) {
    const tb = tool.taperedBall
    profile = {
      kind: 'tapered_ball',
      shankRadius: tb.outerRadius,
      tipRadius: tb.tipRadius,
      cotTaperAngle: tb.cotBeta,
      cuttingLength: tb.cuttingLength,
      tanRadius: tb.tanRadius,
      fluteTopRadius: tb.fluteTopRadius,
      coneOffset: tb.apexOffset,
    }
  } else if (tool.type === 'ball_endmill') {
    profile = { kind: 'ball', radius: tool.radius }
  } else if (tool.type === 'v_bit' && tool.vBitAngle && tool.vBitAngle > 0) {
    profile = {
      kind: 'v_bit',
      radius: tool.radius,
      cotHalfAngle: 1 / Math.tan(((tool.vBitAngle / 2) * Math.PI) / 180),
    }
  } else {
    profile = { kind: 'flat', radius: tool.radius }
  }
  toolProfileCache.set(tool, profile)
  return profile
}

/**
 * Build a multi-level Max-Z pyramid atop `BlockSummaryPyramid` (`2x2` -> `4x4`
 * shared base -> `16x16` -> `64x64` -> ... until `<= 4x4` root blocks).
 */
export function buildHeightMapPyramid(grid: {
  readonly data: Float32Array
  readonly width: number
  readonly height: number
}): HeightMapPyramid {
  const { data, width, height } = grid
  const base = getCachedHeightBlockPyramid(grid)

  const cols2 = width > 0 ? (width + 1) >> 1 : 0
  const rows2 = height > 0 ? (height + 1) >> 1 : 0
  const max2 = new Float32Array(cols2 * rows2)
  for (let r = 0; r < rows2; r += 1) {
    const r0 = r << 1
    const hasR1 = r0 + 1 < height
    const rowOff0 = r0 * width
    const rowOff1 = rowOff0 + width
    const outOff = r * cols2
    for (let c = 0; c < cols2; c += 1) {
      const c0 = c << 1
      const hasC1 = c0 + 1 < width
      let m = Number.NEGATIVE_INFINITY
      const z00 = data[rowOff0 + c0]
      if (Number.isFinite(z00) && z00 > m) m = z00
      if (hasC1) {
        const z01 = data[rowOff0 + c0 + 1]
        if (Number.isFinite(z01) && z01 > m) m = z01
      }
      if (hasR1) {
        const z10 = data[rowOff1 + c0]
        if (Number.isFinite(z10) && z10 > m) m = z10
        if (hasC1) {
          const z11 = data[rowOff1 + c0 + 1]
          if (Number.isFinite(z11) && z11 > m) m = z11
        }
      }
      max2[outOff + c] = m
    }
  }

  const levels: HeightMapPyramidLevel[] = [
    {
      cols: cols2,
      rows: rows2,
      shift: 1,
      blockSize: 2,
      maxZ: max2,
    },
    {
      cols: base.cols,
      rows: base.rows,
      shift: 2,
      blockSize: 4,
      maxZ: base.maxZ,
    },
  ]

  let prevCols = base.cols
  let prevRows = base.rows
  let prevMax = base.maxZ
  let shift = 2

  while ((prevCols > 4 || prevRows > 4) && levels.length < MAX_LEVELS) {
    shift += 2
    const cols = (prevCols + 3) >> 2
    const rows = (prevRows + 3) >> 2
    const maxZ = new Float32Array(cols * rows)

    for (let r = 0; r < rows; r += 1) {
      const pr0 = r << 2
      const pr1 = pr0 + 4 < prevRows ? pr0 + 4 : prevRows
      const outRowOff = r * cols
      for (let c = 0; c < cols; c += 1) {
        const pc0 = c << 2
        const pc1 = pc0 + 4 < prevCols ? pc0 + 4 : prevCols
        let m = Number.NEGATIVE_INFINITY
        for (let pr = pr0; pr < pr1; pr += 1) {
          const inRowOff = pr * prevCols
          for (let pc = pc0; pc < pc1; pc += 1) {
            const v = prevMax[inRowOff + pc]
            if (v > m) m = v
          }
        }
        maxZ[outRowOff + c] = m
      }
    }

    levels.push({
      cols,
      rows,
      shift,
      blockSize: 1 << shift,
      maxZ,
    })
    prevCols = cols
    prevRows = rows
    prevMax = maxZ
  }

  return {
    base,
    levels,
    width: grid.width,
    height: grid.height,
  }
}

/**
 * WeakMap-cached hierarchical Max-Z pyramid attached lazily to `grid` without
 * adding enumerable properties (`JSON.stringify` / `structuredClone` safe).
 */
export function getCachedHeightMapPyramid(grid: {
  readonly data: Float32Array
  readonly width: number
  readonly height: number
}): HeightMapPyramid {
  const cached = heightMapPyramidCache.get(grid)
  if (cached !== undefined) return cached
  const built = buildHeightMapPyramid(grid)
  heightMapPyramidCache.set(grid, built)
  return built
}

/**
 * Minimum XY Euclidean distance from `(x, y)` to the axis-aligned box
 * `[xLo, xHi] x [yLo, yHi]` (nearest edge or corner, never box center).
 */
export function minDistToNodeBoxXY(
  x: number,
  y: number,
  xLo: number,
  xHi: number,
  yLo: number,
  yHi: number,
): number {
  const dx = x < xLo ? xLo - x : x > xHi ? x - xHi : 0
  const dy = y < yLo ? yLo - y : y > yHi ? y - yHi : 0
  return Math.sqrt(dx * dx + dy * dy)
}

function cutterOuterRadius(cutter: PyramidCutterProfile): number {
  return cutter.kind === 'tapered_ball' ? cutter.shankRadius : cutter.radius
}

function cutterMinOffset(reach: number, cutter: PyramidCutterProfile): number {
  switch (cutter.kind) {
    case 'flat':
      return 0
    case 'ball':
      return cutter.radius - Math.sqrt(Math.max(0, cutter.radius * cutter.radius - reach * reach))
    case 'v_bit':
      return reach * cutter.cotHalfAngle
    case 'tapered_ball': {
      if (reach <= cutter.tanRadius) {
        return cutter.tipRadius - Math.sqrt(Math.max(0, cutter.tipRadius * cutter.tipRadius - reach * reach))
      }
      if (reach <= cutter.fluteTopRadius) {
        return cutter.coneOffset + cutter.cotTaperAngle * reach
      }
      return cutter.cuttingLength
    }
  }
}

function evaluateSmoothCutterCell(
  cellZ: number,
  dSq: number,
  outerRadiusSq: number,
  cutter: PyramidCutterProfile,
): number {
  if (dSq > outerRadiusSq) return Number.NEGATIVE_INFINITY
  switch (cutter.kind) {
    case 'flat':
      return cellZ
    case 'ball':
      return cellZ - cutter.radius + Math.sqrt(outerRadiusSq - dSq)
    case 'v_bit':
      return cutter.cotHalfAngle > 0 ? cellZ - Math.sqrt(dSq) * cutter.cotHalfAngle : cellZ
    case 'tapered_ball': {
      const d = Math.sqrt(dSq)
      if (d <= cutter.fluteTopRadius) {
        const offset = d <= cutter.tanRadius
          ? cutter.tipRadius - Math.sqrt(Math.max(0, cutter.tipRadius * cutter.tipRadius - d * d))
          : Math.min(cutter.cuttingLength, cutter.coneOffset + cutter.cotTaperAngle * d)
        return cellZ - offset
      }
      return cellZ - cutter.cuttingLength
    }
  }
}

function evaluateCutterCell(
  cellZ: number,
  dSq: number,
  pad: number,
  outerRadius: number,
  outerRadiusSq: number,
  cutter: PyramidCutterProfile,
): number {
  if (cutter.kind === 'tapered_ball') {
    const d = pad > 0 ? Math.max(0, Math.sqrt(dSq) - pad) : Math.sqrt(dSq)
    if (d > outerRadius) return Number.NEGATIVE_INFINITY
    const offset = d <= cutter.fluteTopRadius
      ? d <= cutter.tanRadius
        ? cutter.tipRadius - Math.sqrt(Math.max(0, cutter.tipRadius * cutter.tipRadius - d * d))
        : cutter.coneOffset + cutter.cotTaperAngle * d
      : cutter.cuttingLength
    return cellZ - offset
  }
  const reachSq = pad > 0 ? Math.pow(Math.max(0, Math.sqrt(dSq) - pad), 2) : dSq
  if (reachSq > outerRadiusSq) return Number.NEGATIVE_INFINITY
  switch (cutter.kind) {
    case 'flat':
      return cellZ
    case 'ball':
      return cellZ - cutter.radius + Math.sqrt(Math.max(0, outerRadiusSq - reachSq))
    case 'v_bit':
      return cellZ - Math.sqrt(reachSq) * cutter.cotHalfAngle
  }
}

function selectStartLevel(
  levels: readonly HeightMapPyramidLevel[],
  minR: number,
  maxR: number,
  minC: number,
  maxC: number,
): number {
  for (let l = 0; l < levels.length; l += 1) {
    const s = levels[l].shift
    const rSpan = (maxR >> s) - (minR >> s) + 1
    const cSpan = (maxC >> s) - (minC >> s) + 1
    if (rSpan <= 4 && cSpan <= 4) return l
  }
  return levels.length - 1
}

function sortLevelChildrenDesc(baseOff: number, count: number): void {
  for (let i = 1; i < count; i += 1) {
    const r = scratchNodeRows[baseOff + i]
    const c = scratchNodeCols[baseOff + i]
    const u = scratchNodeUpper[baseOff + i]
    let j = i - 1
    while (j >= 0 && scratchNodeUpper[baseOff + j] < u) {
      scratchNodeRows[baseOff + j + 1] = scratchNodeRows[baseOff + j]
      scratchNodeCols[baseOff + j + 1] = scratchNodeCols[baseOff + j]
      scratchNodeUpper[baseOff + j + 1] = scratchNodeUpper[baseOff + j]
      j -= 1
    }
    scratchNodeRows[baseOff + j + 1] = r
    scratchNodeCols[baseOff + j + 1] = c
    scratchNodeUpper[baseOff + j + 1] = u
  }
}

/**
 * Maximum single-sample lattice dip over a cell of `cellSize` for `tool` (#1212).
 */
export function latticeDipBound(cellSize: number, tool: NormalizedTool): number {
  const h = cellSize * Math.SQRT1_2
  if (tool.type === 'ball_endmill') {
    const radius = tool.radius
    return h >= radius ? radius : radius - Math.sqrt(radius * radius - h * h)
  }
  if (tool.type === 'tapered_ball_endmill' && tool.taperedBall) {
    const tb = tool.taperedBall
    const d = Math.min(h, tb.outerRadius)
    if (d <= tb.tanRadius) {
      return tb.tipRadius - Math.sqrt(Math.max(0, tb.tipRadius * tb.tipRadius - d * d))
    }
    return Math.min(tb.cuttingLength, tb.apexOffset + tb.cotBeta * d)
  }
  if (tool.type === 'v_bit' && tool.vBitAngle && tool.vBitAngle > 0) {
    return h / Math.tan(((tool.vBitAngle / 2) * Math.PI) / 180)
  }
  return 0
}

/**
 * Query the minimum safe tool-tip Z at `(x, y)` using the multi-level Max-Z
 * pyramid with center-out evaluation and coarse-to-fine branch-and-bound.
 *
 * Returns `Object.is`-bit-exact `Float64` matching `safeToolTipZAtBruteForce`
 * (`-Infinity` when no finite cell lies within `outerRadius + pad`).
 */
export function queryPyramidToolTipZ(
  x: number,
  y: number,
  grid: PyramidHeightGrid,
  pyramid: HeightMapPyramid,
  cutter: PyramidCutterProfile,
  cellPad = 0,
  stats?: PyramidQueryStats,
  shankTracker?: { hit: boolean },
  seedFloor?: number,
): number {
  const { width, height, originX, originY, cellSize, data, wallCoverage, modelOnly } = grid
  if (width <= 0 || height <= 0 || !(cellSize > 0)) return Number.NEGATIVE_INFINITY

  const outerRadius = cutterOuterRadius(cutter)
  const pad = cellPad > 0 ? cellPad : 0
  const neighbourRadius = outerRadius + pad
  const neighborCells = Math.ceil(neighbourRadius / cellSize)
  const outerRadiusSq = outerRadius * outerRadius
  const col = Math.floor((x - originX) / cellSize)
  const row = Math.floor((y - originY) / cellSize)
  const minC = col - neighborCells > 0 ? col - neighborCells : 0
  const maxC = col + neighborCells < width - 1 ? col + neighborCells : width - 1
  const minR = row - neighborCells > 0 ? row - neighborCells : 0
  const maxR = row + neighborCells < height - 1 ? row + neighborCells : height - 1
  if (minC > maxC || minR > maxR) return Number.NEGATIVE_INFINITY

  const rowChords = getCachedCircularRowChords(neighbourRadius, cellSize)

  if (
    stats === undefined
    && neighborCells < 5
    && seedFloor === undefined
    && shankTracker === undefined
  ) {
    return safeToolTipZAtWithPyramid(x, y, grid, pyramid.base, cutter, pad, rowChords)
  }

  const checkShank = cutter.kind === 'tapered_ball' && cutter.fluteTopRadius < cutter.shankRadius - 1e-12
  const trackShank = shankTracker !== undefined && checkShank
  const eps = 1e-11
  const slackFactor = trackShank ? 1e-9 : eps

  let safeZ = Number.NEGATIVE_INFINITY
  let bestFluteZ = Number.NEGATIVE_INFINITY
  let bestShankZ = Number.NEGATIVE_INFINITY
  let seededCenter = false
  const hasSeedFloor = seedFloor !== undefined && Number.isFinite(seedFloor)
  let pruneFloor = hasSeedFloor ? seedFloor : Number.NEGATIVE_INFINITY

  const evaluateSeedCell = (sr: number, sc: number): void => {
    if (sr < minR || sr > maxR || sc < minC || sc > maxC) return
    if (stats !== undefined) stats.visitedCells += 1
    const idx = sr * width + sc
    let cellZ = data[idx]
    const cx = originX + (sc + 0.5) * cellSize
    const cy = originY + (sr + 0.5) * cellSize
    const dx = cx - x
    const dy = cy - y
    const dSq = dx * dx + dy * dy
    const coverage = wallCoverage?.[idx]
    if (pad > 0 && coverage !== undefined && (coverage & 2) !== 0 && dSq > outerRadiusSq) {
      cellZ = modelOnly?.[idx] ?? Number.NEGATIVE_INFINITY
    }
    if (!Number.isFinite(cellZ)) return
    const z = evaluateCutterCell(cellZ, dSq, pad, outerRadius, outerRadiusSq, cutter)
    if (z > Number.NEGATIVE_INFINITY) {
      if (cutter.kind === 'tapered_ball' && checkShank) {
        const d = pad > 0 ? Math.max(0, Math.sqrt(dSq) - pad) : Math.sqrt(dSq)
        if (d <= cutter.fluteTopRadius) {
          if (z > bestFluteZ) bestFluteZ = z
        } else if (z > bestShankZ) {
          bestShankZ = z
        }
      }
      if (z > safeZ) safeZ = z
      if (safeZ > pruneFloor) pruneFloor = safeZ
    }
  }

  if (row >= minR && row <= maxR && col >= minC && col <= maxC) {
    seededCenter = true
    evaluateSeedCell(row, col)
  }

  // For flat endmills without shank tracking, any finite seedFloor produced by
  // van Herk over the inscribed square is already an exact cell height in the disc.
  if (hasSeedFloor && cutter.kind === 'flat' && !trackShank && seedFloor > safeZ) {
    safeZ = seedFloor
  }

  const levels = pyramid.levels
  const startLevel = selectStartLevel(levels, minR, maxR, minC, maxC)

  const descend = (levelIdx: number, nr0: number, nr1: number, nc0: number, nc1: number): void => {
    const level = levels[levelIdx]
    const lCols = level.cols
    const lMaxZ = level.maxZ
    const shift = level.shift
    const blockSpan = level.blockSize
    const baseOff = levelIdx * MAX_CHILDREN_PER_LEVEL
    let childCount = 0

    for (let nr = nr0; nr <= nr1; nr += 1) {
      const rStart = (nr << shift) > minR ? (nr << shift) : minR
      const rEndRaw = (nr << shift) + blockSpan - 1
      const rEnd = rEndRaw < maxR ? rEndRaw : maxR
      const minDr = row < rStart ? rStart - row : row > rEnd ? row - rEnd : 0
      const maxDc = minDr < rowChords.length ? rowChords[minDr] : -1
      if (maxDc < 0) {
        if (stats !== undefined) stats.prunedNodes += nc1 - nc0 + 1
        continue
      }

      const ncChordLo = (col - maxDc) >> shift
      const ncChordHi = (col + maxDc) >> shift
      const cLo = ncChordLo > nc0 ? ncChordLo : nc0
      const cHi = ncChordHi < nc1 ? ncChordHi : nc1
      if (stats !== undefined) {
        if (cLo > nc0) stats.prunedNodes += (cLo - 1 < nc1 ? cLo - 1 : nc1) - nc0 + 1
        if (cHi < nc1) stats.prunedNodes += nc1 - (cHi + 1 > nc0 ? cHi + 1 : nc0) + 1
      }
      if (cLo > cHi) continue

      const yLo = originY + (rStart + 0.5) * cellSize
      const yHi = originY + (rEnd + 0.5) * cellSize
      const rowOff = nr * lCols

      for (let nc = cLo; nc <= cHi; nc += 1) {
        const nodeMax = lMaxZ[rowOff + nc]
        const epsScale = Number.isFinite(pruneFloor)
          ? slackFactor * (1 + (pruneFloor > 0 ? pruneFloor : -pruneFloor))
          : 0
        if (!Number.isFinite(nodeMax) || (trackShank ? nodeMax <= pruneFloor - epsScale : nodeMax <= pruneFloor)) {
          if (stats !== undefined) stats.prunedNodes += 1
          continue
        }

        const cStart = (nc << shift) > minC ? (nc << shift) : minC
        const cEndRaw = (nc << shift) + blockSpan - 1
        const cEnd = cEndRaw < maxC ? cEndRaw : maxC
        const xLo = originX + (cStart + 0.5) * cellSize
        const xHi = originX + (cEnd + 0.5) * cellSize
        const dMin = minDistToNodeBoxXY(x, y, xLo, xHi, yLo, yHi)

        if (pad === 0) {
          if (dMin * dMin > outerRadiusSq + eps * outerRadiusSq) {
            if (stats !== undefined) stats.prunedNodes += 1
            continue
          }
        } else if (dMin - pad > outerRadius + eps) {
          if (stats !== undefined) stats.prunedNodes += 1
          continue
        }

        const reachMin = pad > 0 ? (dMin > pad ? dMin - pad : 0) : dMin
        const minOffset = cutterMinOffset(reachMin, cutter)
        const upperBound = nodeMax - minOffset
        if (cutter.kind === 'flat' && !trackShank ? upperBound <= pruneFloor : upperBound <= pruneFloor - epsScale) {
          if (stats !== undefined) stats.prunedNodes += 1
          continue
        }

        scratchNodeRows[baseOff + childCount] = nr
        scratchNodeCols[baseOff + childCount] = nc
        scratchNodeUpper[baseOff + childCount] = upperBound
        childCount += 1
      }
    }

    if (childCount === 0) return
    if (childCount > 1) sortLevelChildrenDesc(baseOff, childCount)

    for (let i = 0; i < childCount; i += 1) {
      const epsScale = Number.isFinite(pruneFloor)
        ? slackFactor * (1 + (pruneFloor > 0 ? pruneFloor : -pruneFloor))
        : 0
      if (cutter.kind === 'flat' && !trackShank ? scratchNodeUpper[baseOff + i] <= pruneFloor : scratchNodeUpper[baseOff + i] <= pruneFloor - epsScale) {
        if (stats !== undefined) stats.prunedNodes += childCount - i
        break
      }
      if (stats !== undefined) stats.visitedNodes += 1
      const nr = scratchNodeRows[baseOff + i]
      const nc = scratchNodeCols[baseOff + i]

      if (levelIdx > 0) {
        const prevLevel = levels[levelIdx - 1]
        const prevShift = prevLevel.shift
        const stepShift = shift - prevShift
        const spanMask = (1 << stepShift) - 1
        const crMin = minR >> prevShift
        const crMax = maxR >> prevShift
        const ccMin = minC >> prevShift
        const ccMax = maxC >> prevShift
        const cr0 = (nr << stepShift) > crMin ? (nr << stepShift) : crMin
        const cr1 = (nr << stepShift) + spanMask < crMax ? (nr << stepShift) + spanMask : crMax
        const cc0 = (nc << stepShift) > ccMin ? (nc << stepShift) : ccMin
        const cc1 = (nc << stepShift) + spanMask < ccMax ? (nc << stepShift) + spanMask : ccMax
        if (cr0 <= cr1 && cc0 <= cc1) {
          descend(levelIdx - 1, cr0, cr1, cc0, cc1)
        }
      } else {
        const rStart = (nr << 1) > minR ? (nr << 1) : minR
        const rEnd = (nr << 1) + 1 < maxR ? (nr << 1) + 1 : maxR
        const cStart = (nc << 1) > minC ? (nc << 1) : minC
        const cEnd = (nc << 1) + 1 < maxC ? (nc << 1) + 1 : maxC
        for (let r = rStart; r <= rEnd; r += 1) {
          const dr = r >= row ? r - row : row - r
          const dcMax = dr < rowChords.length ? rowChords[dr] : -1
          if (dcMax < 0) continue
          const ncLo = col - dcMax > cStart ? col - dcMax : cStart
          const ncHi = col + dcMax < cEnd ? col + dcMax : cEnd
          if (ncLo > ncHi) continue
          const cy = originY + (r + 0.5) * cellSize
          const dy = cy - y
          const dySq = dy * dy
          const rowOff = r * width
          for (let c = ncLo; c <= ncHi; c += 1) {
            if (seededCenter && r === row && c === col) continue
            if (stats !== undefined) stats.visitedCells += 1
            const idx = rowOff + c
            let cellZ = data[idx]
            const cx = originX + (c + 0.5) * cellSize
            const dx = cx - x
            const dSq = dx * dx + dySq
            const coverage = wallCoverage?.[idx]
            if (pad > 0 && coverage !== undefined && (coverage & 2) !== 0 && dSq > outerRadiusSq) {
              cellZ = modelOnly?.[idx] ?? Number.NEGATIVE_INFINITY
            }
            const leafEps = Number.isFinite(pruneFloor)
              ? slackFactor * (1 + (pruneFloor > 0 ? pruneFloor : -pruneFloor))
              : 0
            if (!Number.isFinite(cellZ) || (trackShank ? cellZ <= pruneFloor - leafEps : cellZ <= pruneFloor)) continue
            const z = evaluateCutterCell(cellZ, dSq, pad, outerRadius, outerRadiusSq, cutter)
            if (z > Number.NEGATIVE_INFINITY) {
              if (cutter.kind === 'tapered_ball' && checkShank) {
                const d = pad > 0 ? Math.max(0, Math.sqrt(dSq) - pad) : Math.sqrt(dSq)
                if (d <= cutter.fluteTopRadius) {
                  if (z > bestFluteZ) bestFluteZ = z
                } else if (z > bestShankZ) {
                  bestShankZ = z
                }
              }
              if (z > safeZ) {
                safeZ = z
                if (safeZ > pruneFloor) pruneFloor = safeZ
              }
            }
          }
        }
      }
    }
  }

  const rootShift = levels[startLevel].shift
  const rootR0 = minR >> rootShift
  const rootR1 = maxR >> rootShift
  const rootC0 = minC >> rootShift
  const rootC1 = maxC >> rootShift
  descend(startLevel, rootR0, rootR1, rootC0, rootC1)

  if (shankTracker && bestShankZ > bestFluteZ + 1e-9) {
    shankTracker.hit = true
  }
  return safeZ
}

/**
 * Contact-cell variant of {@link queryPyramidToolTipZ} preserving
 * `smoothToolTipZAt`'s deterministic row-major `(contactRow, contactCol)`
 * tie-breaking so the `3x3` bilinear sub-sampler stays `0-ULP` bit-exact.
 */
export function queryPyramidSmoothContact(
  x: number,
  y: number,
  grid: PyramidHeightGrid,
  pyramid: HeightMapPyramid,
  cutter: PyramidCutterProfile,
  shankTracker?: { hit: boolean },
  stats?: PyramidQueryStats,
): SmoothContactResult {
  const { width, height, originX, originY, cellSize, data } = grid
  if (width <= 0 || height <= 0 || !(cellSize > 0)) {
    return {
      direct: Number.NEGATIVE_INFINITY,
      contactCol: -1,
      contactRow: -1,
      bestFluteDirect: Number.NEGATIVE_INFINITY,
      bestShankDirect: Number.NEGATIVE_INFINITY,
    }
  }

  const outerRadius = cutterOuterRadius(cutter)
  const outerRadiusSq = outerRadius * outerRadius
  const reach = Math.ceil(outerRadius / cellSize)
  const col = Math.floor((x - originX) / cellSize)
  const row = Math.floor((y - originY) / cellSize)
  const minR = row - reach > 0 ? row - reach : 0
  const maxR = row + reach < height - 1 ? row + reach : height - 1
  const minC = col - reach > 0 ? col - reach : 0
  const maxC = col + reach < width - 1 ? col + reach : width - 1
  if (minR > maxR || minC > maxC) {
    return {
      direct: Number.NEGATIVE_INFINITY,
      contactCol: -1,
      contactRow: -1,
      bestFluteDirect: Number.NEGATIVE_INFINITY,
      bestShankDirect: Number.NEGATIVE_INFINITY,
    }
  }

  const checkShank = cutter.kind === 'tapered_ball' && cutter.fluteTopRadius < cutter.shankRadius - 1e-12
  const trackShank = shankTracker !== undefined && checkShank
  const fluteTopSq = cutter.kind === 'tapered_ball' ? cutter.fluteTopRadius * cutter.fluteTopRadius : 0
  const eps = 1e-11
  const slackFactor = trackShank ? 1e-9 : eps

  let direct = Number.NEGATIVE_INFINITY
  let bestFluteDirect = Number.NEGATIVE_INFINITY
  let bestShankDirect = Number.NEGATIVE_INFINITY
  let contactCol = -1
  let contactRow = -1
  let seededCenter = false

  const rowChords = getCachedCircularRowChords(outerRadius, cellSize)

  if (row >= minR && row <= maxR && col >= minC && col <= maxC) {
    seededCenter = true
    if (stats !== undefined) stats.visitedCells += 1
    const centerZ = data[row * width + col]
    if (Number.isFinite(centerZ)) {
      const dx = originX + (col + 0.5) * cellSize - x
      const dy = originY + (row + 0.5) * cellSize - y
      const dSq = dx * dx + dy * dy
      if (dSq <= outerRadiusSq) {
        const z = evaluateSmoothCutterCell(centerZ, dSq, outerRadiusSq, cutter)
        if (checkShank) {
          if (dSq > fluteTopSq) {
            bestShankDirect = z
          } else {
            bestFluteDirect = z
          }
        }
        direct = z
        contactCol = col
        contactRow = row
      }
    }
  }

  const levels = pyramid.levels
  const startLevel = selectStartLevel(levels, minR, maxR, minC, maxC)

  const descend = (levelIdx: number, nr0: number, nr1: number, nc0: number, nc1: number): void => {
    const level = levels[levelIdx]
    const lCols = level.cols
    const lMaxZ = level.maxZ
    const shift = level.shift
    const blockSpan = level.blockSize
    const baseOff = levelIdx * MAX_CHILDREN_PER_LEVEL
    let childCount = 0

    for (let nr = nr0; nr <= nr1; nr += 1) {
      const rStart = (nr << shift) > minR ? (nr << shift) : minR
      const rEndRaw = (nr << shift) + blockSpan - 1
      const rEnd = rEndRaw < maxR ? rEndRaw : maxR
      const minDr = row < rStart ? rStart - row : row > rEnd ? row - rEnd : 0
      const maxDc = minDr < rowChords.length ? rowChords[minDr] : -1
      if (maxDc < 0) {
        if (stats !== undefined) stats.prunedNodes += nc1 - nc0 + 1
        continue
      }

      const ncChordLo = (col - maxDc) >> shift
      const ncChordHi = (col + maxDc) >> shift
      const cLo = ncChordLo > nc0 ? ncChordLo : nc0
      const cHi = ncChordHi < nc1 ? ncChordHi : nc1
      if (stats !== undefined) {
        if (cLo > nc0) stats.prunedNodes += (cLo - 1 < nc1 ? cLo - 1 : nc1) - nc0 + 1
        if (cHi < nc1) stats.prunedNodes += nc1 - (cHi + 1 > nc0 ? cHi + 1 : nc0) + 1
      }
      if (cLo > cHi) continue

      const yLo = originY + (rStart + 0.5) * cellSize
      const yHi = originY + (rEnd + 0.5) * cellSize
      const rowOff = nr * lCols

      for (let nc = cLo; nc <= cHi; nc += 1) {
        const nodeMax = lMaxZ[rowOff + nc]
        const epsScale = Number.isFinite(direct)
          ? slackFactor * (1 + (direct > 0 ? direct : -direct))
          : 0
        if (!Number.isFinite(nodeMax) || nodeMax < direct - epsScale) {
          if (stats !== undefined) stats.prunedNodes += 1
          continue
        }

        const cStart = (nc << shift) > minC ? (nc << shift) : minC
        const cEndRaw = (nc << shift) + blockSpan - 1
        const cEnd = cEndRaw < maxC ? cEndRaw : maxC
        const xLo = originX + (cStart + 0.5) * cellSize
        const xHi = originX + (cEnd + 0.5) * cellSize
        const dMin = minDistToNodeBoxXY(x, y, xLo, xHi, yLo, yHi)
        if (dMin * dMin > outerRadiusSq + eps * outerRadiusSq) {
          if (stats !== undefined) stats.prunedNodes += 1
          continue
        }

        const minOffset = cutterMinOffset(dMin, cutter)
        const upperBound = nodeMax - minOffset
        if (upperBound < direct - epsScale) {
          if (stats !== undefined) stats.prunedNodes += 1
          continue
        }

        scratchNodeRows[baseOff + childCount] = nr
        scratchNodeCols[baseOff + childCount] = nc
        scratchNodeUpper[baseOff + childCount] = upperBound
        childCount += 1
      }
    }

    if (childCount === 0) return
    if (childCount > 1) sortLevelChildrenDesc(baseOff, childCount)

    for (let i = 0; i < childCount; i += 1) {
      const epsScale = Number.isFinite(direct)
        ? slackFactor * (1 + (direct > 0 ? direct : -direct))
        : 0
      if (scratchNodeUpper[baseOff + i] < direct - epsScale) {
        if (stats !== undefined) stats.prunedNodes += childCount - i
        break
      }
      if (stats !== undefined) stats.visitedNodes += 1
      const nr = scratchNodeRows[baseOff + i]
      const nc = scratchNodeCols[baseOff + i]

      if (levelIdx > 0) {
        const prevLevel = levels[levelIdx - 1]
        const prevShift = prevLevel.shift
        const stepShift = shift - prevShift
        const spanMask = (1 << stepShift) - 1
        const crMin = minR >> prevShift
        const crMax = maxR >> prevShift
        const ccMin = minC >> prevShift
        const ccMax = maxC >> prevShift
        const cr0 = (nr << stepShift) > crMin ? (nr << stepShift) : crMin
        const cr1 = (nr << stepShift) + spanMask < crMax ? (nr << stepShift) + spanMask : crMax
        const cc0 = (nc << stepShift) > ccMin ? (nc << stepShift) : ccMin
        const cc1 = (nc << stepShift) + spanMask < ccMax ? (nc << stepShift) + spanMask : ccMax
        if (cr0 <= cr1 && cc0 <= cc1) {
          descend(levelIdx - 1, cr0, cr1, cc0, cc1)
        }
      } else {
        const rStart = (nr << 1) > minR ? (nr << 1) : minR
        const rEnd = (nr << 1) + 1 < maxR ? (nr << 1) + 1 : maxR
        const cStart = (nc << 1) > minC ? (nc << 1) : minC
        const cEnd = (nc << 1) + 1 < maxC ? (nc << 1) + 1 : maxC
        for (let r = rStart; r <= rEnd; r += 1) {
          const dr = r >= row ? r - row : row - r
          const dcMax = dr < rowChords.length ? rowChords[dr] : -1
          if (dcMax < 0) continue
          const ncLo = col - dcMax > cStart ? col - dcMax : cStart
          const ncHi = col + dcMax < cEnd ? col + dcMax : cEnd
          if (ncLo > ncHi) continue
          const dy = originY + (r + 0.5) * cellSize - y
          const dySq = dy * dy
          const rowOff = r * width
          for (let c = ncLo; c <= ncHi; c += 1) {
            if (seededCenter && r === row && c === col) continue
            if (stats !== undefined) stats.visitedCells += 1
            const cellZ = data[rowOff + c]
            const leafEps = Number.isFinite(direct)
              ? slackFactor * (1 + (direct > 0 ? direct : -direct))
              : 0
            if (!Number.isFinite(cellZ) || cellZ < direct - leafEps) continue
            const dx = originX + (c + 0.5) * cellSize - x
            const dSq = dx * dx + dySq
            if (dSq > outerRadiusSq) continue
            const z = evaluateSmoothCutterCell(cellZ, dSq, outerRadiusSq, cutter)
            if (checkShank) {
              if (dSq > fluteTopSq) {
                if (z > bestShankDirect) bestShankDirect = z
              } else if (z > bestFluteDirect) {
                bestFluteDirect = z
              }
            }
            if (z > direct || (z === direct && (r < contactRow || (r === contactRow && c < contactCol)))) {
              direct = z
              contactCol = c
              contactRow = r
            }
          }
        }
      }
    }
  }

  const rootShift = levels[startLevel].shift
  descend(startLevel, minR >> rootShift, maxR >> rootShift, minC >> rootShift, maxC >> rootShift)

  return {
    direct,
    contactCol,
    contactRow,
    bestFluteDirect,
    bestShankDirect,
  }
}

// ── Separable O(W·H) Lower-Bound Grid Seeding ───────────────────────────────

function vanHerk1D(
  src: Float64Array,
  srcOffset: number,
  srcStride: number,
  n: number,
  radius: number,
  prefix: Float64Array,
  suffix: Float64Array,
  dst: Float64Array,
  dstOffset: number,
  dstStride: number,
): void {
  if (radius <= 0) {
    for (let i = 0; i < n; i += 1) {
      const v = src[srcOffset + i * srcStride]
      dst[dstOffset + i * dstStride] = Number.isFinite(v) ? v : Number.NEGATIVE_INFINITY
    }
    return
  }
  const w = 2 * radius + 1
  for (let b0 = 0; b0 < n; b0 += w) {
    const b1 = b0 + w - 1 < n - 1 ? b0 + w - 1 : n - 1
    let runMax = Number.NEGATIVE_INFINITY
    for (let i = b0; i <= b1; i += 1) {
      const v = src[srcOffset + i * srcStride]
      if (Number.isFinite(v) && v > runMax) runMax = v
      prefix[i] = runMax
    }
    runMax = Number.NEGATIVE_INFINITY
    for (let i = b1; i >= b0; i -= 1) {
      const v = src[srcOffset + i * srcStride]
      if (Number.isFinite(v) && v > runMax) runMax = v
      suffix[i] = runMax
    }
  }
  for (let i = 0; i < n; i += 1) {
    const left = i - radius > 0 ? i - radius : 0
    const right = i + radius < n - 1 ? i + radius : n - 1
    const leftBlock = Math.floor(left / w)
    const rightBlock = Math.floor(right / w)
    let val: number
    if (leftBlock === rightBlock) {
      val = left === 0 ? prefix[right] : suffix[left]
    } else {
      const s = suffix[left]
      const p = prefix[right]
      val = s > p ? s : p
    }
    dst[dstOffset + i * dstStride] = val
  }
}

function coneEnvelope1D(
  src: Float64Array,
  srcOffset: number,
  srcStride: number,
  n: number,
  radius: number,
  stepCost: number,
  qIdx: Int32Array,
  qKey: Float64Array,
  leftOut: Float64Array,
  dst: Float64Array,
  dstOffset: number,
  dstStride: number,
): void {
  if (radius <= 0) {
    for (let i = 0; i < n; i += 1) {
      const v = src[srcOffset + i * srcStride]
      dst[dstOffset + i * dstStride] = Number.isFinite(v) ? v : Number.NEGATIVE_INFINITY
    }
    return
  }

  let head = 0
  let tail = 0
  for (let i = 0; i < n; i += 1) {
    while (head < tail && qIdx[head] < i - radius) head += 1
    const val = src[srcOffset + i * srcStride]
    if (Number.isFinite(val)) {
      const key = val + i * stepCost
      while (head < tail && qKey[tail - 1] <= key) tail -= 1
      qIdx[tail] = i
      qKey[tail] = key
      tail += 1
    }
    if (head < tail) {
      const bestIdx = qIdx[head]
      leftOut[i] = src[srcOffset + bestIdx * srcStride] - (i - bestIdx) * stepCost
    } else {
      leftOut[i] = Number.NEGATIVE_INFINITY
    }
  }

  head = 0
  tail = 0
  for (let i = n - 1; i >= 0; i -= 1) {
    while (head < tail && qIdx[head] > i + radius) head += 1
    const val = src[srcOffset + i * srcStride]
    if (Number.isFinite(val)) {
      const key = val - i * stepCost
      while (head < tail && qKey[tail - 1] <= key) tail -= 1
      qIdx[tail] = i
      qKey[tail] = key
      tail += 1
    }
    let rightVal = Number.NEGATIVE_INFINITY
    if (head < tail) {
      const bestIdx = qIdx[head]
      rightVal = src[srcOffset + bestIdx * srcStride] - (bestIdx - i) * stepCost
    }
    const lv = leftOut[i]
    dst[dstOffset + i * dstStride] = lv > rightVal ? lv : rightVal
  }
}

function parabolaEnvelope1D(
  src: Float64Array,
  srcOffset: number,
  srcStride: number,
  n: number,
  radius: number,
  alpha: number,
  qIdx: Int32Array,
  leftOut: Float64Array,
  dst: Float64Array,
  dstOffset: number,
  dstStride: number,
): void {
  if (radius <= 0 || !(alpha > 0)) {
    for (let i = 0; i < n; i += 1) {
      const v = src[srcOffset + i * srcStride]
      dst[dstOffset + i * dstStride] = Number.isFinite(v) ? v : Number.NEGATIVE_INFINITY
    }
    return
  }

  // Forward pass: max_{j in [i - radius .. i]} (f[j] - alpha * (i - j)^2)
  let head = 0
  let tail = 0
  for (let i = 0; i < n; i += 1) {
    while (head < tail && qIdx[head] < i - radius) head += 1
    const val = src[srcOffset + i * srcStride]
    if (Number.isFinite(val)) {
      while (tail - head >= 2) {
        const j1 = qIdx[tail - 2]
        const j2 = qIdx[tail - 1]
        const f1 = src[srcOffset + j1 * srcStride]
        const f2 = src[srcOffset + j2 * srcStride]
        const s12 = ((f1 - alpha * j1 * j1) - (f2 - alpha * j2 * j2)) / (2 * alpha * (j2 - j1))
        const s23 = ((f2 - alpha * j2 * j2) - (val - alpha * i * i)) / (2 * alpha * (i - j2))
        if (s23 <= s12) tail -= 1
        else break
      }
      if (tail - head === 1) {
        const j1 = qIdx[head]
        const f1 = src[srcOffset + j1 * srcStride]
        const s12 = ((f1 - alpha * j1 * j1) - (val - alpha * i * i)) / (2 * alpha * (i - j1))
        if (s12 <= i - radius) head += 1
      }
      qIdx[tail++] = i
    }
    while (head + 1 < tail) {
      const j1 = qIdx[head]
      const j2 = qIdx[head + 1]
      const f1 = src[srcOffset + j1 * srcStride]
      const f2 = src[srcOffset + j2 * srcStride]
      const s12 = ((f1 - alpha * j1 * j1) - (f2 - alpha * j2 * j2)) / (2 * alpha * (j2 - j1))
      if (s12 <= i) head += 1
      else break
    }
    if (head < tail) {
      const j = qIdx[head]
      const d = i - j
      leftOut[i] = src[srcOffset + j * srcStride] - alpha * d * d
    } else {
      leftOut[i] = Number.NEGATIVE_INFINITY
    }
  }

  // Backward pass (mirrored index u = n - 1 - i): max_{j in [i .. i + radius]} (f[j] - alpha * (j - i)^2)
  head = 0
  tail = 0
  for (let u = 0; u < n; u += 1) {
    const i = n - 1 - u
    while (head < tail && qIdx[head] < u - radius) head += 1
    const val = src[srcOffset + i * srcStride]
    if (Number.isFinite(val)) {
      while (tail - head >= 2) {
        const u1 = qIdx[tail - 2]
        const u2 = qIdx[tail - 1]
        const f1 = src[srcOffset + (n - 1 - u1) * srcStride]
        const f2 = src[srcOffset + (n - 1 - u2) * srcStride]
        const s12 = ((f1 - alpha * u1 * u1) - (f2 - alpha * u2 * u2)) / (2 * alpha * (u2 - u1))
        const s23 = ((f2 - alpha * u2 * u2) - (val - alpha * u * u)) / (2 * alpha * (u - u2))
        if (s23 <= s12) tail -= 1
        else break
      }
      if (tail - head === 1) {
        const u1 = qIdx[head]
        const f1 = src[srcOffset + (n - 1 - u1) * srcStride]
        const s12 = ((f1 - alpha * u1 * u1) - (val - alpha * u * u)) / (2 * alpha * (u - u1))
        if (s12 <= u - radius) head += 1
      }
      qIdx[tail++] = u
    }
    while (head + 1 < tail) {
      const u1 = qIdx[head]
      const u2 = qIdx[head + 1]
      const f1 = src[srcOffset + (n - 1 - u1) * srcStride]
      const f2 = src[srcOffset + (n - 1 - u2) * srcStride]
      const s12 = ((f1 - alpha * u1 * u1) - (f2 - alpha * u2 * u2)) / (2 * alpha * (u2 - u1))
      if (s12 <= u) head += 1
      else break
    }
    let rightVal = Number.NEGATIVE_INFINITY
    if (head < tail) {
      const uBest = qIdx[head]
      const d = u - uBest
      rightVal = src[srcOffset + (n - 1 - uBest) * srcStride] - alpha * d * d
    }
    const lv = leftOut[i]
    dst[dstOffset + i * dstStride] = lv > rightVal ? lv : rightVal
  }
}

function computeSeparableLowerBoundSeed(
  data: Float32Array,
  width: number,
  height: number,
  cellSize: number,
  cutter: PyramidCutterProfile,
): Float64Array {
  const cellCount = width * height
  const seedTipZ = new Float64Array(cellCount)
  const srcF64 = new Float64Array(cellCount)
  for (let i = 0; i < cellCount; i += 1) {
    const v = data[i]
    srcF64[i] = Number.isFinite(v) ? v : Number.NEGATIVE_INFINITY
  }

  const outerRadius = cutterOuterRadius(cutter)
  const k = Math.max(0, Math.floor((outerRadius / cellSize) * Math.SQRT1_2 * (1 - 1e-12)))
  if (k === 0 || !(outerRadius > 0)) {
    seedTipZ.set(srcF64)
    return seedTipZ
  }

  const maxDim = width > height ? width : height
  const tmpGrid = new Float64Array(cellCount)

  if (cutter.kind === 'flat') {
    const prefix = new Float64Array(maxDim)
    const suffix = new Float64Array(maxDim)
    for (let r = 0; r < height; r += 1) {
      vanHerk1D(srcF64, r * width, 1, width, k, prefix, suffix, tmpGrid, r * width, 1)
    }
    for (let c = 0; c < width; c += 1) {
      vanHerk1D(tmpGrid, c, width, height, k, prefix, suffix, seedTipZ, c, width)
    }
    return seedTipZ
  }

  if (cutter.kind === 'ball') {
    const alpha = ((cellSize * cellSize) / cutter.radius) * (1 + 1e-12)
    const qIdx = new Int32Array(maxDim)
    const leftOut = new Float64Array(maxDim)
    for (let r = 0; r < height; r += 1) {
      parabolaEnvelope1D(srcF64, r * width, 1, width, k, alpha, qIdx, leftOut, tmpGrid, r * width, 1)
    }
    for (let c = 0; c < width; c += 1) {
      parabolaEnvelope1D(tmpGrid, c, width, height, k, alpha, qIdx, leftOut, seedTipZ, c, width)
    }
    return seedTipZ
  }

  if (cutter.kind === 'v_bit') {
    const stepCost = cellSize * cutter.cotHalfAngle * (1 + 1e-12)
    const qIdx = new Int32Array(maxDim)
    const qKey = new Float64Array(maxDim)
    const leftOut = new Float64Array(maxDim)
    for (let r = 0; r < height; r += 1) {
      coneEnvelope1D(srcF64, r * width, 1, width, k, stepCost, qIdx, qKey, leftOut, tmpGrid, r * width, 1)
    }
    for (let c = 0; c < width; c += 1) {
      coneEnvelope1D(tmpGrid, c, width, height, k, stepCost, qIdx, qKey, leftOut, seedTipZ, c, width)
    }
    return seedTipZ
  }

  // tapered_ball: conservative cone envelope (cotTaperAngle) + short-flute flat cap.
  const stepCost = cellSize * cutter.cotTaperAngle * (1 + 1e-12)
  const qIdx = new Int32Array(maxDim)
  const qKey = new Float64Array(maxDim)
  const leftOut = new Float64Array(maxDim)
  for (let r = 0; r < height; r += 1) {
    coneEnvelope1D(srcF64, r * width, 1, width, k, stepCost, qIdx, qKey, leftOut, tmpGrid, r * width, 1)
  }
  for (let c = 0; c < width; c += 1) {
    coneEnvelope1D(tmpGrid, c, width, height, k, stepCost, qIdx, qKey, leftOut, seedTipZ, c, width)
  }

  if (cutter.fluteTopRadius < cutter.shankRadius - 1e-12) {
    const prefix = new Float64Array(maxDim)
    const suffix = new Float64Array(maxDim)
    const flatTmp = new Float64Array(cellCount)
    const flatMax = new Float64Array(cellCount)
    for (let r = 0; r < height; r += 1) {
      vanHerk1D(srcF64, r * width, 1, width, k, prefix, suffix, flatTmp, r * width, 1)
    }
    for (let c = 0; c < width; c += 1) {
      vanHerk1D(flatTmp, c, width, height, k, prefix, suffix, flatMax, c, width)
    }
    for (let i = 0; i < cellCount; i += 1) {
      const f = flatMax[i]
      if (Number.isFinite(f)) {
        const shankBound = f - cutter.cuttingLength
        if (shankBound > seedTipZ[i]) seedTipZ[i] = shankBound
      }
    }
  }

  return seedTipZ
}

/**
 * Compute the exact cutter-location Z grid over `heightMap` using a two-pass
 * `O(W·H)` separable lower-bound seed followed by hierarchical pyramid
 * verification (`0-ULP` bit-exact `Float64` matching `safeToolTipZAtBruteForce`).
 */
export function buildCutterLocationGrid(
  heightMap: PyramidHeightGrid,
  tool: NormalizedTool,
  options?: BuildCutterLocationGridOptions,
): CutterLocationGridResult {
  const { width, height, originX, originY, cellSize, data } = heightMap
  const cellCount = width * height
  if (width <= 0 || height <= 0 || !(cellSize > 0)) {
    return {
      cutterLocationZ: new Float64Array(0),
      valid: new Uint8Array(0),
      validCells: 0,
      seedTipZ: new Float64Array(0),
    }
  }

  const axialLeave = options?.axialLeave ?? 0
  const pad = options?.cellPad && options.cellPad > 0 ? options.cellPad : 0
  const onlyFinite = options?.onlyFiniteDataCells ?? false
  const mask = options?.validMask
  const cutter = toPyramidCutterProfile(tool)

  if (
    cellCount >= ARGMAX_MIN_CELLS
    && options?.stats === undefined
    && heightMap.wallCoverage === undefined
  ) {
    const pyramid = getCachedHeightMapPyramid(heightMap)
    const gpuResult = tryBuildCutterLocationGridGpu(heightMap, tool, {
      validMask: mask,
      axialLeave,
      cellPad: pad,
      onlyFiniteDataCells: onlyFinite,
      fallbackQuery: (x, y, seedFloor) =>
        queryPyramidToolTipZ(x, y, heightMap, pyramid, cutter, pad, undefined, undefined, seedFloor),
    })
    if (gpuResult !== null) {
      return {
        cutterLocationZ: gpuResult.cutterLocationZ,
        valid: gpuResult.valid,
        validCells: gpuResult.validCells,
        seedTipZ: gpuResult.seedTipZ,
      }
    }
  }

  const pyramid = getCachedHeightMapPyramid(heightMap)
  const valid = mask ? new Uint8Array(mask) : new Uint8Array(cellCount)
  if (!mask) {
    for (let i = 0; i < cellCount; i += 1) {
      valid[i] = onlyFinite ? (Number.isFinite(data[i]) ? 1 : 0) : 1
    }
  }

  const seedTipZ = computeSeparableLowerBoundSeed(data, width, height, cellSize, cutter)
  const cutterLocationZ = new Float64Array(cellCount)
  cutterLocationZ.fill(Number.NaN)
  const stats = options?.stats
  let validCells = 0

  for (let row = 0; row < height; row += 1) {
    const y = originY + (row + 0.5) * cellSize
    const rowOff = row * width
    for (let col = 0; col < width; col += 1) {
      const at = rowOff + col
      if (valid[at] === 0) continue
      if (onlyFinite && !Number.isFinite(data[at])) {
        valid[at] = 0
        continue
      }
      const x = originX + (col + 0.5) * cellSize
      const seed = seedTipZ[at]
      const z = queryPyramidToolTipZ(
        x,
        y,
        heightMap,
        pyramid,
        cutter,
        pad,
        stats,
        undefined,
        Number.isFinite(seed) ? seed : undefined,
      )
      if (!Number.isFinite(z)) {
        valid[at] = 0
        continue
      }
      cutterLocationZ[at] = axialLeave !== 0 ? z + axialLeave : z
      validCells += 1
    }
  }

  return {
    cutterLocationZ,
    valid,
    validCells,
    seedTipZ,
  }
}

/**
 * Sound hierarchical link-segment clearance check over `heightMap`.
 *
 * Returns `true` only when every safety invariant holds:
 * 1. The segment XY bbox padded by `outerRadius + 1.5 * cellSize` clears
 *    `minSegZ >= nodeMaxZ + latticeDipBound(cellSize, tool) + axialLeave`.
 * 2. When `support !== null && support !== undefined`,
 *    `support.canExceedOnSegment?.(from.x, from.y, to.x, to.y, minSegZ - axialLeave) === false`.
 * 3. When `minCutZAtPoint !== undefined`, every half-cell interior step satisfies
 *    `chordZ >= minCutZAtPoint({ x, y })`.
 *
 * Otherwise returns `false` so the caller delegates to the exact half-cell loop.
 */
export function segmentClearsPyramid(
  from: ToolpathPoint,
  to: ToolpathPoint,
  heightMap: PyramidHeightGrid,
  pyramid: HeightMapPyramid,
  tool: NormalizedTool,
  axialLeave: number,
  support?: ExactCutterSupport | null,
  minCutZAtPoint?: (point: Point) => number,
): boolean {
  const { width, height, originX, originY, cellSize, data } = heightMap
  if (width <= 0 || height <= 0 || !(cellSize > 0)) return false

  const minSegZ = from.z < to.z ? from.z : to.z
  if (!Number.isFinite(minSegZ)) return false

  if (support !== null && support !== undefined) {
    if (typeof support.canExceedOnSegment !== 'function') return false
    const supportLimit = minSegZ - axialLeave - 1e-12 * (1 + Math.abs(minSegZ))
    if (support.canExceedOnSegment(from.x, from.y, to.x, to.y, supportLimit) !== false) {
      return false
    }
  }

  const outerRadius = tool.type === 'tapered_ball_endmill' && tool.taperedBall
    ? tool.taperedBall.outerRadius
    : tool.radius
  const padXY = outerRadius + 1.5 * cellSize
  const xLo = (from.x < to.x ? from.x : to.x) - padXY
  const xHi = (from.x > to.x ? from.x : to.x) + padXY
  const yLo = (from.y < to.y ? from.y : to.y) - padXY
  const yHi = (from.y > to.y ? from.y : to.y) + padXY

  const minC = Math.max(0, Math.floor((xLo - originX) / cellSize))
  const maxC = Math.min(width - 1, Math.floor((xHi - originX) / cellSize))
  const minR = Math.max(0, Math.floor((yLo - originY) / cellSize))
  const maxR = Math.min(height - 1, Math.floor((yHi - originY) / cellSize))

  if (minC <= maxC && minR <= maxR) {
    const dipPlusLeave = latticeDipBound(cellSize, tool) + axialLeave
    const levels = pyramid.levels

    const checkNode = (levelIdx: number, nr: number, nc: number): boolean => {
      const level = levels[levelIdx]
      const nodeMax = level.maxZ[nr * level.cols + nc]
      if (!Number.isFinite(nodeMax)) return true
      if (minSegZ >= nodeMax + dipPlusLeave) return true

      if (levelIdx > 0) {
        const prevLevel = levels[levelIdx - 1]
        const prevShift = prevLevel.shift
        const stepShift = level.shift - prevShift
        const spanMask = (1 << stepShift) - 1
        const crMin = minR >> prevShift
        const crMax = maxR >> prevShift
        const ccMin = minC >> prevShift
        const ccMax = maxC >> prevShift
        const cr0 = (nr << stepShift) > crMin ? (nr << stepShift) : crMin
        const cr1 = (nr << stepShift) + spanMask < crMax ? (nr << stepShift) + spanMask : crMax
        const cc0 = (nc << stepShift) > ccMin ? (nc << stepShift) : ccMin
        const cc1 = (nc << stepShift) + spanMask < ccMax ? (nc << stepShift) + spanMask : ccMax
        for (let cr = cr0; cr <= cr1; cr += 1) {
          for (let cc = cc0; cc <= cc1; cc += 1) {
            if (!checkNode(levelIdx - 1, cr, cc)) return false
          }
        }
        return true
      }

      const rStart = (nr << 1) > minR ? (nr << 1) : minR
      const rEnd = (nr << 1) + 1 < maxR ? (nr << 1) + 1 : maxR
      const cStart = (nc << 1) > minC ? (nc << 1) : minC
      const cEnd = (nc << 1) + 1 < maxC ? (nc << 1) + 1 : maxC
      for (let r = rStart; r <= rEnd; r += 1) {
        const rowOff = r * width
        for (let c = cStart; c <= cEnd; c += 1) {
          const cellZ = data[rowOff + c]
          if (Number.isFinite(cellZ) && minSegZ < cellZ + dipPlusLeave) {
            return false
          }
        }
      }
      return true
    }

    const startLevel = selectStartLevel(levels, minR, maxR, minC, maxC)
    const rootShift = levels[startLevel].shift
    const r0 = minR >> rootShift
    const r1 = maxR >> rootShift
    const c0 = minC >> rootShift
    const c1 = maxC >> rootShift
    for (let nr = r0; nr <= r1; nr += 1) {
      for (let nc = c0; nc <= c1; nc += 1) {
        if (!checkNode(startLevel, nr, nc)) return false
      }
    }
  }

  if (minCutZAtPoint !== undefined) {
    const dx = to.x - from.x
    const dy = to.y - from.y
    const dz = to.z - from.z
    const length = Math.hypot(dx, dy)
    if (length > 0) {
      const steps = Math.max(2, Math.ceil(length / (cellSize * 0.5)))
      for (let i = 1; i < steps; i += 1) {
        const t = i / steps
        const chordZ = from.z + dz * t
        const floorZ = minCutZAtPoint({ x: from.x + dx * t, y: from.y + dy * t })
        if (Number.isFinite(floorZ) && chordZ < floorZ) return false
      }
    }
  }

  return true
}
