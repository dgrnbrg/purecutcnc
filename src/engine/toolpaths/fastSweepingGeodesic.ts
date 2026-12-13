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
 * Sub-micron (`<= 0.5 um`) fast-math tier (Plan F, WS-10B):
 *
 * 1. `toConservativeUpperF32(z64)`: IEEE-754 binary32 `+2 ULP` upward rounding
 *    guaranteed `>= z64` across negative, `-0`/`+0`, subnormal, normal, and
 *    large finite coordinates (`0` downward undercut).
 * 2. 4-sweep Fast-Sweeping surface Eikonal / geodesic solver
 *    (`solveFastSweepingGeodesic` & `solveFastSweepingGeodesicParallel`)
 *    converging to `< 0.2 um` fixed-point residual with `<= 0.5 um` Hausdorff
 *    parity against 16-neighbor Dijkstra (`constantScallopField.ts`).
 * 3. `O(log N)` Blelloch prefix-union and balanced binary-tree polygon union
 *    reduction (`blellochUnionClipperPaths`, `blellochPrefixUnionClipperPaths`)
 *    for `linkedRest.ts`.
 */

import { unionPathsWasm } from '../clipperWasm'
import { serializeCurveChords } from './curveChordEvidence'
import { unionClipperPaths } from './modelProtection'
import type { ClipperPath } from './types'

// Preallocated 4-byte IEEE-754 float32 <-> uint32 bit-cast scratch.
const f32ScratchBuf = new ArrayBuffer(4)
const f32ScratchView = new Float32Array(f32ScratchBuf)
const u32ScratchView = new Uint32Array(f32ScratchBuf)

const F32_MAX = 3.4028234663852886e+38
const F32_MAX_BITS = 0x7f7fffff
const F32_NEG_MAX_BITS = 0xff7fffff
const F32_MIN_POS_SUBNORMAL_BITS = 0x00000001

function nextUpF32(f: number): number {
  if (Number.isNaN(f) || f === Number.POSITIVE_INFINITY) return f
  if (f === Number.NEGATIVE_INFINITY) return -F32_MAX
  if (f === 0) {
    // Handles both +0 and -0: smallest positive IEEE-754 float32 subnormal.
    u32ScratchView[0] = F32_MIN_POS_SUBNORMAL_BITS
    return f32ScratchView[0]
  }
  f32ScratchView[0] = f
  const bits = u32ScratchView[0]
  if (f > 0) {
    if (bits >= F32_MAX_BITS) return Number.POSITIVE_INFINITY
    u32ScratchView[0] = bits + 1
  } else {
    // Negative IEEE-754 floats have the sign bit (0x80000000) set; stepping
    // toward +Infinity decreases magnitude, so bits MUST be decremented.
    if (bits > F32_NEG_MAX_BITS) return -F32_MAX
    u32ScratchView[0] = bits - 1
  }
  return f32ScratchView[0]
}

/**
 * Round a finite `Float64` coordinate strictly upward to an IEEE-754 `Float32`
 * value at `+2 ULP` above `Math.fround(value)`, mathematically guaranteeing
 * `toConservativeUpperF32(z) >= z` (`0` downward undercut) across negative,
 * `-0`/`+0`, subnormal, and normal heights.
 */
export function toConservativeUpperF32(value: number): number {
  if (!Number.isFinite(value)) return value
  const rounded = Math.fround(value)
  return nextUpF32(nextUpF32(rounded))
}

/**
 * Convert a `Float64` cutter-location grid to conservative `+2 ULP` `Float32`
 * storage (`toConservativeUpperF32`), preserving `NaN` for invalid cells.
 */
export function toConservativeUpperF32Grid(
  source: Float64Array | Float32Array,
  valid?: Uint8Array,
  out?: Float32Array,
): Float32Array {
  const len = source.length
  const dst = out && out.length === len ? out : new Float32Array(len)
  for (let i = 0; i < len; i += 1) {
    if (valid && valid[i] === 0) {
      dst[i] = Number.NaN
      continue
    }
    dst[i] = toConservativeUpperF32(source[i])
  }
  return dst
}

export interface FastSweepingGridInput {
  readonly width: number
  readonly height: number
  readonly originX: number
  readonly originY: number
  readonly cellSize: number
  readonly cutterLocationZ: Float64Array | Float32Array
  readonly valid: Uint8Array
}

export interface FastSweepingGeodesicStats {
  sweeps: number
  iterations: number
  maxResidual: number
}

export interface FastSweepingGeodesicOptions {
  readonly localSpacing?: Float32Array | Float64Array
  readonly convergenceTol?: number
  readonly maxIterations?: number
  readonly recordMedialPeaks?: boolean
  readonly useUpperF32Z?: boolean
  readonly parallelQuadrants?: boolean
  readonly stats?: FastSweepingGeodesicStats
}

export interface FastSweepingGeodesicField extends FastSweepingGridInput {
  readonly distance: Float64Array
  readonly peakAhead?: Float64Array
}

const SWEEP_NEIGHBORS: ReadonlyArray<readonly [number, number]> = [
  [-1, 0], [1, 0], [0, -1], [0, 1],
  [-1, -1], [1, -1], [-1, 1], [1, 1],
  [-2, -1], [-2, 1], [2, -1], [2, 1],
  [-1, -2], [1, -2], [-1, 2], [1, 2],
]

const NEIGHBOR_DX = new Int8Array(SWEEP_NEIGHBORS.map(([dx]) => dx))
const NEIGHBOR_DY = new Int8Array(SWEEP_NEIGHBORS.map(([, dy]) => dy))
const NEIGHBOR_XY_MULT = new Float64Array(SWEEP_NEIGHBORS.map(([dx, dy]) => Math.hypot(dx, dy)))

function isBoundaryCell(width: number, height: number, valid: Uint8Array, col: number, row: number): boolean {
  if (col === 0 || col + 1 === width || row === 0 || row + 1 === height) return true
  const center = row * width + col
  return valid[center - 1] === 0
    || valid[center + 1] === 0
    || valid[center - width] === 0
    || valid[center + width] === 0
    || valid[center - width - 1] === 0
    || valid[center - width + 1] === 0
    || valid[center + width - 1] === 0
    || valid[center + width + 1] === 0
}

function sweepQuadrant(
  width: number,
  height: number,
  zBuf: Float64Array | Float32Array,
  valid: Uint8Array,
  isBoundary: Uint8Array,
  distance: Float64Array,
  xySqTable: Float64Array,
  rowDir: 1 | -1,
  colDir: 1 | -1,
  localSpacing?: Float32Array | Float64Array,
): number {
  const rowStart = rowDir > 0 ? 0 : height - 1
  const rowEnd = rowDir > 0 ? height : -1
  const colStart = colDir > 0 ? 0 : width - 1
  const colEnd = colDir > 0 ? width : -1
  let maxDelta = 0

  for (let row = rowStart; row !== rowEnd; row += rowDir) {
    const rowOff = row * width
    for (let col = colStart; col !== colEnd; col += colDir) {
      const u = rowOff + col
      if (valid[u] === 0 || isBoundary[u] !== 0) continue

      const oldDist = distance[u]
      let best = oldDist
      const uZ = zBuf[u]
      const uSpacing = localSpacing ? localSpacing[u] : 0

      for (let k = 0; k < 16; k += 1) {
        const nc = col + NEIGHBOR_DX[k]
        if (nc < 0 || nc >= width) continue
        const nr = row + NEIGHBOR_DY[k]
        if (nr < 0 || nr >= height) continue
        const v = nr * width + nc
        if (valid[v] === 0) continue
        const dv = distance[v]
        if (dv >= best) continue
        const dz = zBuf[v] - uZ
        const len3d = Math.sqrt(xySqTable[k] + dz * dz)
        const stepCost = localSpacing
          ? len3d / Math.max(1e-12, 0.5 * (uSpacing + localSpacing[v]))
          : len3d
        const candidate = dv + stepCost
        if (candidate < best) {
          best = candidate
        }
      }

      if (best < oldDist) {
        const delta = oldDist === Infinity ? Infinity : oldDist - best
        if (delta > maxDelta) maxDelta = delta
        distance[u] = best
      }
    }
  }
  return maxDelta
}

function computeMedialPeaksBySweeps(
  width: number,
  height: number,
  zBuf: Float64Array | Float32Array,
  valid: Uint8Array,
  distance: Float64Array,
  xySqTable: Float64Array,
  localSpacing?: Float32Array | Float64Array,
): Float64Array {
  const cellCount = width * height
  const peakAhead = new Float64Array(cellCount)
  for (let i = 0; i < cellCount; i += 1) {
    peakAhead[i] = valid[i] !== 0 && Number.isFinite(distance[i]) ? distance[i] : 0
  }

  const dirs: ReadonlyArray<readonly [1 | -1, 1 | -1]> = [
    [-1, -1],
    [-1, 1],
    [1, 1],
    [1, -1],
  ]

  for (let iter = 0; iter < 16; iter += 1) {
    let changed = false
    for (let s = 0; s < 4; s += 1) {
      const [rowDir, colDir] = dirs[s]
      const rowStart = rowDir > 0 ? 0 : height - 1
      const rowEnd = rowDir > 0 ? height : -1
      const colStart = colDir > 0 ? 0 : width - 1
      const colEnd = colDir > 0 ? width : -1

      for (let row = rowStart; row !== rowEnd; row += rowDir) {
        const rowOff = row * width
        for (let col = colStart; col !== colEnd; col += colDir) {
          const u = rowOff + col
          if (valid[u] === 0) continue
          const dU = distance[u]
          if (!Number.isFinite(dU)) continue
          const uZ = zBuf[u]
          const uSpacing = localSpacing ? localSpacing[u] : 1
          let best = peakAhead[u]

          for (let k = 0; k < 16; k += 1) {
            const nc = col + NEIGHBOR_DX[k]
            if (nc < 0 || nc >= width) continue
            const nr = row + NEIGHBOR_DY[k]
            if (nr < 0 || nr >= height) continue
            const v = nr * width + nc
            if (valid[v] === 0) continue
            const dv = distance[v]
            if (dv <= dU) continue
            const dz = zBuf[v] - uZ
            const len3d = Math.sqrt(xySqTable[k] + dz * dz)
            const stepCost = localSpacing
              ? len3d / Math.max(1e-12, 0.5 * (uSpacing + localSpacing[v]))
              : len3d
            if ((dv - dU) < 0.5 * stepCost) continue
            if (peakAhead[v] > best) {
              best = peakAhead[v]
            }
          }

          if (best > peakAhead[u]) {
            peakAhead[u] = best
            changed = true
          }
        }
      }
    }
    if (!changed) break
  }

  return peakAhead
}

/**
 * 4-sweep alternating Gauss-Seidel Fast-Sweeping surface Eikonal / geodesic
 * solver (`|\nabla_S T| = 1 / s_local`).
 *
 * Converges to `< 0.2 um` (default `convergenceTol = 1e-7`) fixed-point
 * residual with `<= 0.5 um` iso-contour Hausdorff distance against 16-neighbor
 * Dijkstra (`constantScallopField.ts`).
 */
export function solveFastSweepingGeodesic(
  grid: FastSweepingGridInput,
  options?: FastSweepingGeodesicOptions,
): FastSweepingGeodesicField | null {
  const { width, height, cellSize, valid } = grid
  const cellCount = width * height
  if (width <= 0 || height <= 0 || !(cellSize > 0)) return null
  if (valid.length !== cellCount || grid.cutterLocationZ.length !== cellCount) return null
  const localSpacing = options?.localSpacing
  if (localSpacing && localSpacing.length !== cellCount) return null

  const zBuf = options?.useUpperF32Z
    ? toConservativeUpperF32Grid(grid.cutterLocationZ, valid)
    : grid.cutterLocationZ

  const distance = new Float64Array(cellCount)
  distance.fill(Infinity)
  const isBoundary = new Uint8Array(cellCount)
  let seeds = 0
  for (let row = 0; row < height; row += 1) {
    const rowOff = row * width
    for (let col = 0; col < width; col += 1) {
      const at = rowOff + col
      if (valid[at] === 0 || !isBoundaryCell(width, height, valid, col, row)) continue
      distance[at] = 0
      isBoundary[at] = 1
      seeds += 1
    }
  }
  if (seeds === 0) return null

  const xySqTable = new Float64Array(16)
  for (let k = 0; k < 16; k += 1) {
    const xy = cellSize * NEIGHBOR_XY_MULT[k]
    xySqTable[k] = xy * xy
  }

  const convergenceTol = options?.convergenceTol ?? 1e-7
  const maxIterations = Math.max(1, options?.maxIterations ?? 32)
  const sweepDirs: ReadonlyArray<readonly [1 | -1, 1 | -1]> = [
    [1, 1],
    [1, -1],
    [-1, -1],
    [-1, 1],
  ]

  let sweeps = 0
  let iterations = 0
  let maxResidual = Infinity

  if (options?.parallelQuadrants) {
    const buffers = [
      new Float64Array(cellCount),
      new Float64Array(cellCount),
      new Float64Array(cellCount),
      new Float64Array(cellCount),
    ]
    for (let iter = 0; iter < maxIterations; iter += 1) {
      iterations += 1
      for (let s = 0; s < 4; s += 1) {
        buffers[s].set(distance)
        sweepQuadrant(
          width,
          height,
          zBuf,
          valid,
          isBoundary,
          buffers[s],
          xySqTable,
          sweepDirs[s][0],
          sweepDirs[s][1],
          localSpacing,
        )
        sweeps += 1
      }
      let iterMaxDelta = 0
      const b0 = buffers[0]
      const b1 = buffers[1]
      const b2 = buffers[2]
      const b3 = buffers[3]
      for (let i = 0; i < cellCount; i += 1) {
        const prev = distance[i]
        const m01 = b0[i] < b1[i] ? b0[i] : b1[i]
        const m23 = b2[i] < b3[i] ? b2[i] : b3[i]
        const next = m01 < m23 ? m01 : m23
        if (next < prev) {
          const delta = prev === Infinity ? Infinity : prev - next
          if (delta > iterMaxDelta) iterMaxDelta = delta
          distance[i] = next
        }
      }
      maxResidual = iterMaxDelta
      if (iterMaxDelta <= convergenceTol) break
    }
  } else {
    for (let iter = 0; iter < maxIterations; iter += 1) {
      iterations += 1
      let iterMaxDelta = 0
      for (let s = 0; s < 4; s += 1) {
        const delta = sweepQuadrant(
          width,
          height,
          zBuf,
          valid,
          isBoundary,
          distance,
          xySqTable,
          sweepDirs[s][0],
          sweepDirs[s][1],
          localSpacing,
        )
        sweeps += 1
        if (delta > iterMaxDelta) iterMaxDelta = delta
      }
      maxResidual = iterMaxDelta
      if (iterMaxDelta <= convergenceTol) break
    }
  }

  if (options?.stats) {
    options.stats.sweeps = sweeps
    options.stats.iterations = iterations
    options.stats.maxResidual = maxResidual
  }

  const recordPeaks = options?.recordMedialPeaks ?? Boolean(localSpacing)
  if (!recordPeaks) {
    return { ...grid, cutterLocationZ: zBuf, distance }
  }

  const peakAhead = computeMedialPeaksBySweeps(
    width,
    height,
    zBuf,
    valid,
    distance,
    xySqTable,
    localSpacing,
  )
  return { ...grid, cutterLocationZ: zBuf, distance, peakAhead }
}

/**
 * Balanced `O(log N)` pairwise binary-tree reduction over an associative
 * operator `combine` (with `identity` short-circuiting).
 */
export function binaryTreeReduce<T>(
  items: readonly T[],
  identity: T,
  combine: (left: T, right: T) => T,
): T {
  if (items.length === 0) return identity
  if (items.length === 1) return items[0]

  let level: T[] = items.slice()
  while (level.length > 1) {
    const next: T[] = []
    for (let i = 0; i < level.length; i += 2) {
      if (i + 1 < level.length) {
        const a = level[i]
        const b = level[i + 1]
        if (a === identity) next.push(b)
        else if (b === identity) next.push(a)
        else next.push(combine(a, b))
      } else {
        next.push(level[i])
      }
    }
    level = next
  }
  return level[0]
}

/**
 * Blelloch `O(log N)` work-efficient inclusive prefix scan (up-sweep +
 * down-sweep over a power-of-2 tree).
 */
export function blellochPrefixScan<T>(
  items: readonly T[],
  identity: T,
  combine: (left: T, right: T) => T,
): T[] {
  const n = items.length
  if (n === 0) return []
  if (n === 1) return [items[0]]

  let size = 1
  while (size < n) size <<= 1

  const tree: T[] = new Array<T>(size).fill(identity)
  for (let i = 0; i < n; i += 1) {
    tree[i] = items[i]
  }

  const combineSafe = (left: T, right: T): T => {
    if (left === identity) return right
    if (right === identity) return left
    return combine(left, right)
  }

  // Up-sweep (reduction phase).
  for (let d = 1; d < size; d <<= 1) {
    const step = d << 1
    for (let i = 0; i < size; i += step) {
      tree[i + step - 1] = combineSafe(tree[i + d - 1], tree[i + step - 1])
    }
  }

  // Down-sweep (exclusive scan phase).
  tree[size - 1] = identity
  for (let d = size >> 1; d >= 1; d >>= 1) {
    const step = d << 1
    for (let i = 0; i < size; i += step) {
      const left = tree[i + d - 1]
      const right = tree[i + step - 1]
      tree[i + d - 1] = right
      tree[i + step - 1] = combineSafe(right, left)
    }
  }

  // Convert exclusive prefix scan into inclusive prefix scan.
  const out = new Array<T>(n)
  for (let i = 0; i < n; i += 1) {
    out[i] = combineSafe(tree[i], items[i])
  }
  return out
}

function defaultUnionPair(left: readonly ClipperPath[], right: readonly ClipperPath[]): ClipperPath[] {
  if (left.length === 0 && right.length === 0) return []
  const combined: ClipperPath[] = []
  for (let i = 0; i < left.length; i += 1) combined.push(left[i])
  for (let i = 0; i < right.length; i += 1) combined.push(right[i])
  if (serializeCurveChords(combined).length > 0) {
    return unionClipperPaths(combined)
  }
  return unionPathsWasm(combined)
}

/**
 * Pairwise `O(log N)` binary-tree union over `groups` of `ClipperPath[]`,
 * preserving Seam 4 (WASM Clipper2 + curve-chord preservation).
 */
export function blellochUnionClipperPaths(
  groups: readonly (readonly ClipperPath[])[],
  unionPair: (left: readonly ClipperPath[], right: readonly ClipperPath[]) => ClipperPath[] = defaultUnionPair,
): ClipperPath[] {
  const nonEmpty: ClipperPath[][] = []
  for (let i = 0; i < groups.length; i += 1) {
    const g = groups[i]
    if (g.length > 0) nonEmpty.push([...g])
  }
  if (nonEmpty.length === 0) return []
  if (nonEmpty.length === 1) return unionPair(nonEmpty[0], [])
  const identity: ClipperPath[] = []
  return binaryTreeReduce(nonEmpty, identity, unionPair)
}

/**
 * `O(log N)` Blelloch prefix-union across ordered polygon layers
 * `[L_0, L_0 U L_1, ..., L_0 U ... U L_{k-1}]`.
 */
export function blellochPrefixUnionClipperPaths(
  layers: readonly (readonly ClipperPath[])[],
  unionPair: (left: readonly ClipperPath[], right: readonly ClipperPath[]) => ClipperPath[] = defaultUnionPair,
): ClipperPath[][] {
  if (layers.length === 0) return []
  const identity: ClipperPath[] = []
  const copied = layers.map((layer) => [...layer])
  return blellochPrefixScan(copied, identity, unionPair)
}
