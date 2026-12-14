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
 * Strip-tiled Verify kernels: model-target height rasterization,
 * model-deviation cell classification, and strip-local component extraction.
 */

import type { ComputeJob, ComputeJobResult, ComputeKernel, ComputePoolOptions, ComputeWorkerSource } from '../computePool/pool'
import { registerComputeKernel } from '../computePool/protocol'
import {
  MODEL_DEVIATION_CLASSIFY_KERNEL_ID, MODEL_DEVIATION_REGIONS_KERNEL_ID, MODEL_TARGET_STRIP_KERNEL_ID,
  getDefaultSimulationWorkerSource, hashMixNumber, hashMixTypedArray, planStripPartitions, runSimulationTiledBatch,
} from './simulationPoolHost'
import type { SimulationGrid } from './types'

function validStripMeta(
  result: ComputeJobResult<{ stripIndex: number; rowStart: number; rowEnd: number }> | null | undefined,
  expectedJob: ComputeJob<{ stripIndex: number; rowStart: number; rowEnd: number }> | null | undefined,
): number {
  if (!result || !expectedJob || result.jobIndex !== expectedJob.jobIndex) return -1
  const p = expectedJob.payload
  const r = result.payload
  if (!p || !r || typeof r !== 'object') return -1
  if (r.stripIndex !== p.stripIndex || r.rowStart !== p.rowStart || r.rowEnd !== p.rowEnd) return -1
  const stripRows = p.rowEnd - p.rowStart + 1
  return stripRows > 0 ? stripRows : -1
}

function matchesStripLength(len: number, stripRows: number, cols?: number): boolean {
  return cols !== undefined ? len === stripRows * cols : (len > 0 && len % stripRows === 0)
}

// ── Tiled Model Target Rasterization (Pure Typed Arrays) ────────────────────

export interface ModelTargetMeshBuffer { readonly positions: Float32Array; readonly stride: number; readonly index: Uint32Array }
export interface ModelTargetStripSetup {
  readonly originX: number; readonly originY: number; readonly cellSize: number
  readonly cols: number; readonly rows: number; readonly stockBottomZ: number
  readonly meshes: readonly ModelTargetMeshBuffer[]
}
export interface ModelTargetStripJob { readonly stripIndex: number; readonly rowStart: number; readonly rowEnd: number }
export interface ModelTargetStripResult { readonly stripIndex: number; readonly rowStart: number; readonly rowEnd: number; readonly heights: Float32Array }

function resolveVerifySourceAndPartitions(
  cols: number,
  rows: number,
  options: { readonly stripCount?: number; readonly workerSource?: ComputeWorkerSource<unknown, unknown, unknown> | null },
) {
  const source = options.workerSource !== undefined ? options.workerSource : getDefaultSimulationWorkerSource()
  const parallelCeiling = source?.availableParallelism ? Math.max(1, Math.min(8, source.availableParallelism - 2)) : 1
  const stripCount = options.stripCount ?? Math.max(1, Math.min(rows, parallelCeiling))
  return { source, partitions: planStripPartitions(cols, rows, 'rows', stripCount, 0) }
}

export function rasterTrianglesWindow(
  heights: Float32Array,
  grid: Pick<SimulationGrid, 'originX' | 'originY' | 'cellSize' | 'cols' | 'rows'>,
  positions: ArrayLike<number>,
  stride: number,
  index: ArrayLike<number>,
  winRowStart: number,
  winRowEnd: number,
): void {
  const { originX, originY, cellSize, cols } = grid
  for (let t = 0; t + 2 < index.length; t += 3) {
    const a = index[t] * stride
    const b = index[t + 1] * stride
    const c = index[t + 2] * stride
    const x0 = positions[a], y0 = positions[a + 1], z0 = positions[a + 2]
    const x1 = positions[b], y1 = positions[b + 1], z1 = positions[b + 2]
    const x2 = positions[c], y2 = positions[c + 1], z2 = positions[c + 2]
    const area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    if (Math.abs(area) <= 1e-12) continue
    const inv = 1 / area
    const eps = 1e-9
    const colStart = Math.max(0, Math.ceil((Math.min(x0, x1, x2) - originX) / cellSize - 0.5))
    const colEnd = Math.min(cols - 1, Math.floor((Math.max(x0, x1, x2) - originX) / cellSize - 0.5))
    if (colStart > colEnd) continue
    const rowStart = Math.max(winRowStart, Math.ceil((Math.min(y0, y1, y2) - originY) / cellSize - 0.5))
    const rowEnd = Math.min(winRowEnd, Math.floor((Math.max(y0, y1, y2) - originY) / cellSize - 0.5))
    if (rowStart > rowEnd) continue
    for (let row = rowStart; row <= rowEnd; row += 1) {
      const py = originY + (row + 0.5) * cellSize
      const localRowBase = (row - winRowStart) * cols
      for (let col = colStart; col <= colEnd; col += 1) {
        const px = originX + (col + 0.5) * cellSize
        const w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv
        const w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv
        const w2 = 1 - w0 - w1
        if (w0 < -eps || w1 < -eps || w2 < -eps) continue
        const z = w0 * z0 + w1 * z1 + w2 * z2
        const cell = localRowBase + col
        if (z > heights[cell]) heights[cell] = z
      }
    }
  }
}

export const MODEL_TARGET_STRIP_KERNEL: ComputeKernel<
  ModelTargetStripSetup, ModelTargetStripJob, ModelTargetStripResult
> = {
  kernelId: MODEL_TARGET_STRIP_KERNEL_ID,

  estimateSetupBytes(setup) {
    let total = 0
    for (let i = 0; i < setup.meshes.length; i += 1) {
      total += setup.meshes[i].positions.byteLength + setup.meshes[i].index.byteLength
    }
    return total
  },

  resultTransfer(results) {
    return results.map((r) => r.payload.heights.buffer as ArrayBuffer)
  },

  validateResult(result, expectedJob, setup?: ModelTargetStripSetup) {
    const stripRows = validStripMeta(result, expectedJob)
    if (stripRows <= 0) return false
    const heights = result.payload.heights
    return (heights instanceof Float32Array || Array.isArray(heights))
      && matchesStripLength(heights.length, stripRows, setup?.cols)
  },

  create(setup) {
    return {
      run(jobs) {
        const out: ComputeJobResult<ModelTargetStripResult>[] = []
        for (let i = 0; i < jobs.length; i += 1) {
          const job = jobs[i]
          const p = job.payload
          const stripRows = p.rowEnd - p.rowStart + 1
          const heights = new Float32Array(setup.cols * stripRows).fill(Number.NEGATIVE_INFINITY)
          for (let m = 0; m < setup.meshes.length; m += 1) {
            const mesh = setup.meshes[m]
            rasterTrianglesWindow(
              heights, setup, mesh.positions, mesh.stride, mesh.index, p.rowStart, p.rowEnd,
            )
          }
          for (let cell = 0; cell < heights.length; cell += 1) {
            if (heights[cell] < setup.stockBottomZ) heights[cell] = setup.stockBottomZ
          }
          out.push({
            jobIndex: job.jobIndex,
            payload: { stripIndex: p.stripIndex, rowStart: p.rowStart, rowEnd: p.rowEnd, heights },
          })
        }
        return out
      },
    }
  },
}

registerComputeKernel(MODEL_TARGET_STRIP_KERNEL)

function modelTargetContextKey(
  setup: ModelTargetStripSetup,
  stripCount: number,
  explicitKey?: string,
): string {
  if (explicitKey !== undefined) return `${MODEL_TARGET_STRIP_KERNEL_ID}:${explicitKey}`
  let h = 0x811c9dc5
  h = hashMixNumber(h, setup.originX)
  h = hashMixNumber(h, setup.originY)
  h = hashMixNumber(h, setup.cellSize)
  h = hashMixNumber(h, setup.cols)
  h = hashMixNumber(h, setup.rows)
  h = hashMixNumber(h, setup.stockBottomZ)
  h = hashMixNumber(h, stripCount)
  h = hashMixNumber(h, setup.meshes.length)
  for (let i = 0; i < setup.meshes.length; i += 1) {
    const m = setup.meshes[i]
    h = hashMixNumber(h, m.stride)
    h = hashMixTypedArray(h, m.positions)
    h = hashMixTypedArray(h, m.index)
  }
  return `${MODEL_TARGET_STRIP_KERNEL_ID}:${setup.cols}x${setup.rows}:${stripCount}:${h.toString(16)}`
}

export async function rasterModelTargetMeshesTiledAsync(
  grid: Pick<SimulationGrid, 'originX' | 'originY' | 'cellSize' | 'cols' | 'rows' | 'stockBottomZ'>,
  meshes: readonly ModelTargetMeshBuffer[],
  options: {
    readonly stripCount?: number; readonly workerSource?: ComputeWorkerSource<unknown, unknown, unknown> | null
    readonly poolOptions?: ComputePoolOptions; readonly contextKey?: string; readonly signal?: AbortSignal
  } = {},
): Promise<Float32Array> {
  const { source, partitions } = resolveVerifySourceAndPartitions(grid.cols, grid.rows, options)
  const setup: ModelTargetStripSetup = {
    originX: grid.originX, originY: grid.originY, cellSize: grid.cellSize,
    cols: grid.cols, rows: grid.rows, stockBottomZ: grid.stockBottomZ, meshes,
  }
  const jobs: ComputeJob<ModelTargetStripJob>[] = partitions.map((p, idx) => ({
    jobIndex: idx,
    payload: { stripIndex: p.stripIndex, rowStart: p.intRowStart, rowEnd: p.intRowEnd },
  }))

  const heights = new Float32Array(grid.cols * grid.rows)
  if (partitions.length <= 1 && !source) {
    const instance = MODEL_TARGET_STRIP_KERNEL.create(setup)
    try {
      heights.set(instance.run(jobs)[0].payload.heights, 0)
      return heights
    } finally {
      instance.dispose?.()
    }
  }

  const contextKey = modelTargetContextKey(setup, partitions.length, options.contextKey)
  const results = await runSimulationTiledBatch<ModelTargetStripJob, ModelTargetStripResult>(
    source, options.poolOptions, { subKernelId: MODEL_TARGET_STRIP_KERNEL_ID, subSetup: setup },
    jobs, { contextKey, signal: options.signal },
  )
  for (let i = 0; i < results.length; i += 1) {
    const r = results[i].payload
    heights.set(r.heights, r.rowStart * grid.cols)
  }
  return heights
}

// ── Tiled ModelDeviation Classification & Strip Component Extraction ──────────

export const DEV_OK = 0
export const DEV_GOUGE = 1
export const DEV_INTENDED = 2
export const DEV_UNINTENDED = 3

const MAX_DEV_NEIGHBOURHOOD = 64
const DEV_WALL_SLOPE = Math.tan((60 * Math.PI) / 180)

function dilateWindowMask(
  mask: Uint8Array,
  cols: number,
  rowCount: number,
  radius: number,
): Uint8Array {
  if (radius <= 0) return mask
  const count = cols * rowCount
  const across = new Uint8Array(count)
  for (let row = 0; row < rowCount; row += 1) {
    let inWindow = 0
    const base = row * cols
    for (let col = 0; col < Math.min(cols, radius); col += 1) inWindow += mask[base + col]
    for (let col = 0; col < cols; col += 1) {
      if (col + radius < cols) inWindow += mask[base + col + radius]
      if (col - radius - 1 >= 0) inWindow -= mask[base + col - radius - 1]
      across[base + col] = inWindow > 0 ? 1 : 0
    }
  }
  const near = new Uint8Array(count)
  for (let col = 0; col < cols; col += 1) {
    let inWindow = 0
    for (let row = 0; row < Math.min(rowCount, radius); row += 1) inWindow += across[row * cols + col]
    for (let row = 0; row < rowCount; row += 1) {
      if (row + radius < rowCount) inWindow += across[(row + radius) * cols + col]
      if (row - radius - 1 >= 0) inWindow -= across[(row - radius - 1) * cols + col]
      near[row * cols + col] = inWindow > 0 ? 1 : 0
    }
  }
  return near
}

function windowWallReach(
  surfaces: readonly Float32Array[],
  cols: number,
  fullRows: number,
  cellSize: number,
  reach: number,
  extStart: number,
  extEnd: number,
  rWall: number,
): Uint8Array {
  const dilateStart = Math.max(0, extStart - rWall)
  const dilateEnd = Math.min(fullRows - 1, extEnd + rWall)
  const rowCount = dilateEnd - dilateStart + 1
  const wall = new Uint8Array(cols * rowCount)
  const step = cellSize * DEV_WALL_SLOPE

  for (let s = 0; s < surfaces.length; s += 1) {
    const heights = surfaces[s]
    for (let row = dilateStart; row <= dilateEnd; row += 1) {
      const localBase = (row - dilateStart) * cols
      const fullBase = row * cols
      for (let col = 0; col < cols; col += 1) {
        const cell = fullBase + col
        const localCell = localBase + col
        if (col + 1 < cols && Math.abs(heights[cell + 1] - heights[cell]) > step) {
          wall[localCell] = 1
          wall[localCell + 1] = 1
        }
        if (row + 1 < fullRows && Math.abs(heights[cell + cols] - heights[cell]) > step) {
          wall[localCell] = 1
          if (row + 1 <= dilateEnd) wall[localCell + cols] = 1
        }
        if (row === dilateStart && row > 0 && Math.abs(heights[cell] - heights[cell - cols]) > step) {
          wall[localCell] = 1
        }
      }
    }
  }

  const radius = Math.min(MAX_DEV_NEIGHBOURHOOD, Math.ceil(reach / cellSize))
  const dilated = dilateWindowMask(wall, cols, rowCount, radius)
  const extRows = extEnd - extStart + 1
  const startOff = (extStart - dilateStart) * cols
  return dilated.subarray(startOff, startOff + extRows * cols)
}

function devOffsetAbove(
  target: Float32Array, cols: number, rows: number, cellSize: number,
  col: number, row: number, radial: number, axial: number,
): number {
  const reach = Math.min(MAX_DEV_NEIGHBOURHOOD, Math.floor(radial / cellSize))
  const radialSq = radial * radial
  let best = target[row * cols + col] + axial
  for (let dr = -reach; dr <= reach; dr += 1) {
    const r = row + dr
    if (r < 0 || r >= rows) continue
    for (let dc = -reach; dc <= reach; dc += 1) {
      const c = col + dc
      if (c < 0 || c >= cols || (dr === 0 && dc === 0)) continue
      const distSq = (dc * dc + dr * dr) * cellSize * cellSize
      if (distSq > radialSq) continue
      const height = target[r * cols + c] + axial * Math.sqrt(1 - distSq / radialSq)
      if (height > best) best = height
    }
  }
  return best
}

function devModelReachesDownTo(
  target: Float32Array, cols: number, rows: number, cellSize: number,
  col: number, row: number, sideways: number, s: number, vert: number,
): boolean {
  const reach = Math.min(MAX_DEV_NEIGHBOURHOOD, Math.floor(sideways / cellSize))
  const reachSq = sideways * sideways
  for (let dr = -reach; dr <= reach; dr += 1) {
    const r = row + dr
    if (r < 0 || r >= rows) continue
    for (let dc = -reach; dc <= reach; dc += 1) {
      const c = col + dc
      if (c < 0 || c >= cols) continue
      if ((dc * dc + dr * dr) * cellSize * cellSize > reachSq) continue
      if (target[r * cols + c] <= s + vert) return true
    }
  }
  return false
}

function devMatchesNearbyModelLevel(
  target: Float32Array, cols: number, rows: number, cellSize: number,
  col: number, row: number, sideways: number, s: number, t: number, vert: number,
): boolean {
  const reach = Math.min(MAX_DEV_NEIGHBOURHOOD, Math.floor(sideways / cellSize))
  const reachSq = sideways * sideways
  for (let dr = -reach; dr <= reach; dr += 1) {
    const r = row + dr
    if (r < 0 || r >= rows) continue
    for (let dc = -reach; dc <= reach; dc += 1) {
      const c = col + dc
      if (c < 0 || c >= cols) continue
      if ((dc * dc + dr * dr) * cellSize * cellSize > reachSq) continue
      const level = target[r * cols + c]
      if (Math.abs(level - t) <= vert) continue
      const above = s - level
      if (above >= -vert && above <= vert) return true
    }
  }
  return false
}

export function classifyModelDeviationWindow(
  cols: number, rows: number, cellSize: number, lat: number, vert: number,
  topZ: Float32Array, target: Float32Array, radialAllowance: Float32Array, axialAllowance: Float32Array,
  intendedCeilings: Float32Array | undefined, rowStart: number, rowEnd: number,
): { readonly cellClasses: Uint8Array; readonly deviation: Float32Array } {
  const rWall = Math.min(MAX_DEV_NEIGHBOURHOOD, Math.ceil(lat / cellSize))
  const extStart = Math.max(0, rowStart - rWall)
  const extEnd = Math.min(rows - 1, rowEnd + rWall)
  const extRows = extEnd - extStart + 1
  const extCount = cols * extRows

  const nearWall = windowWallReach([target, topZ], cols, rows, cellSize, lat, extStart, extEnd, rWall)
  const nearModelWall = windowWallReach([target], cols, rows, cellSize, lat, extStart, extEnd, rWall)
  const shifted = new Uint8Array(extCount)
  const extClasses = new Uint8Array(extCount)

  const stripRows = rowEnd - rowStart + 1
  const stripDeviation = new Float32Array(cols * stripRows)

  for (let row = extStart; row <= extEnd; row += 1) {
    const extRowBase = (row - extStart) * cols
    const fullRowBase = row * cols
    const inInterior = row >= rowStart && row <= rowEnd
    const stripRowBase = (row - rowStart) * cols
    for (let col = 0; col < cols; col += 1) {
      const cell = fullRowBase + col
      const extCell = extRowBase + col
      const s = topZ[cell]
      const t = target[cell]
      if (inInterior) stripDeviation[stripRowBase + col] = s - t
      const sideways = nearWall[extCell] ? lat : 0
      if (s >= t - vert && s <= t + vert) continue
      const radial = radialAllowance[cell]
      const axial = axialAllowance[cell]
      if (s < t - vert) {
        if (nearModelWall[extCell] && devModelReachesDownTo(target, cols, rows, cellSize, col, row, lat, s, vert)) {
          shifted[extCell] = 1
        } else {
          extClasses[extCell] = DEV_GOUGE
        }
        continue
      }
      if (intendedCeilings && s <= intendedCeilings[cell] + vert) {
        extClasses[extCell] = DEV_INTENDED
      } else if ((radial > 0 || axial > 0)
        && s <= devOffsetAbove(target, cols, rows, cellSize, col, row, radial + sideways, axial + vert)) {
        extClasses[extCell] = DEV_INTENDED
      } else if (sideways > 0 && devMatchesNearbyModelLevel(target, cols, rows, cellSize, col, row, sideways, s, t, vert)) {
        shifted[extCell] = 1
      } else {
        extClasses[extCell] = DEV_UNINTENDED
      }
    }
  }

  const wallStep = cellSize * DEV_WALL_SLOPE
  for (let step = 0; step < rWall; step += 1) {
    const adoptedCells: number[] = []
    const adoptedCodes: number[] = []
    for (let row = extStart; row <= extEnd; row += 1) {
      const extRowBase = (row - extStart) * cols
      const fullRowBase = row * cols
      for (let col = 0; col < cols; col += 1) {
        const extCell = extRowBase + col
        if (!shifted[extCell] || extClasses[extCell] !== DEV_OK) continue
        const fullCell = fullRowBase + col
        const z = topZ[fullCell]
        let code = DEV_OK
        if (col > 0 && extClasses[extCell - 1] !== DEV_OK && Math.abs(topZ[fullCell - 1] - z) <= wallStep) {
          code = extClasses[extCell - 1]
        } else if (col + 1 < cols && extClasses[extCell + 1] !== DEV_OK && Math.abs(topZ[fullCell + 1] - z) <= wallStep) {
          code = extClasses[extCell + 1]
        } else if (row > extStart && extClasses[extCell - cols] !== DEV_OK && Math.abs(topZ[fullCell - cols] - z) <= wallStep) {
          code = extClasses[extCell - cols]
        } else if (row < extEnd && extClasses[extCell + cols] !== DEV_OK && Math.abs(topZ[fullCell + cols] - z) <= wallStep) {
          code = extClasses[extCell + cols]
        }
        if (code !== DEV_OK) {
          adoptedCells.push(extCell)
          adoptedCodes.push(code)
        }
      }
    }
    if (adoptedCells.length === 0) break
    for (let i = 0; i < adoptedCells.length; i += 1) {
      extClasses[adoptedCells[i]] = adoptedCodes[i]
    }
  }

  const startOff = (rowStart - extStart) * cols
  const cellClasses = extClasses.slice(startOff, startOff + cols * stripRows)
  return { cellClasses, deviation: stripDeviation }
}

export interface ModelDeviationClassifySetup {
  readonly cols: number
  readonly rows: number
  readonly cellSize: number
  readonly lat: number
  readonly vert: number
  readonly topZ: Float32Array
  readonly target: Float32Array
  readonly radialAllowance: Float32Array
  readonly axialAllowance: Float32Array
  readonly intendedCeilings?: Float32Array
}

export interface ModelDeviationClassifyJob {
  readonly stripIndex: number
  readonly rowStart: number
  readonly rowEnd: number
}

export interface ModelDeviationClassifyResult {
  readonly stripIndex: number
  readonly rowStart: number
  readonly rowEnd: number
  readonly cellClasses: Uint8Array
  readonly deviation: Float32Array
}

export const MODEL_DEVIATION_CLASSIFY_KERNEL: ComputeKernel<
  ModelDeviationClassifySetup, ModelDeviationClassifyJob, ModelDeviationClassifyResult
> = {
  kernelId: MODEL_DEVIATION_CLASSIFY_KERNEL_ID,

  estimateSetupBytes(setup) {
    return setup.topZ.byteLength + setup.target.byteLength + setup.radialAllowance.byteLength
      + setup.axialAllowance.byteLength + (setup.intendedCeilings?.byteLength ?? 0)
  },

  resultTransfer(results) {
    const buffers: ArrayBuffer[] = []
    for (let i = 0; i < results.length; i += 1) {
      buffers.push(results[i].payload.cellClasses.buffer as ArrayBuffer, results[i].payload.deviation.buffer as ArrayBuffer)
    }
    return buffers
  },

  validateResult(result, expectedJob, setup?: ModelDeviationClassifySetup) {
    const stripRows = validStripMeta(result, expectedJob)
    if (stripRows <= 0) return false
    const { cellClasses, deviation } = result.payload
    const okClasses = cellClasses instanceof Uint8Array || Array.isArray(cellClasses)
    const okDev = deviation instanceof Float32Array || Array.isArray(deviation)
    return okClasses && okDev && cellClasses.length === deviation.length
      && matchesStripLength(cellClasses.length, stripRows, setup?.cols)
  },

  create(setup) {
    return {
      run(jobs) {
        const out: ComputeJobResult<ModelDeviationClassifyResult>[] = []
        for (let i = 0; i < jobs.length; i += 1) {
          const job = jobs[i]
          const p = job.payload
          const res = classifyModelDeviationWindow(
            setup.cols, setup.rows, setup.cellSize, setup.lat, setup.vert,
            setup.topZ, setup.target, setup.radialAllowance, setup.axialAllowance,
            setup.intendedCeilings, p.rowStart, p.rowEnd,
          )
          out.push({
            jobIndex: job.jobIndex,
            payload: {
              stripIndex: p.stripIndex, rowStart: p.rowStart, rowEnd: p.rowEnd,
              cellClasses: res.cellClasses, deviation: res.deviation,
            },
          })
        }
        return out
      },
    }
  },
}

registerComputeKernel(MODEL_DEVIATION_CLASSIFY_KERNEL)

function classifyContextKey(
  setup: ModelDeviationClassifySetup,
  stripCount: number,
  explicitKey?: string,
): string {
  if (explicitKey !== undefined) return `${MODEL_DEVIATION_CLASSIFY_KERNEL_ID}:${explicitKey}`
  let h = 0x811c9dc5
  h = hashMixNumber(h, setup.cols)
  h = hashMixNumber(h, setup.rows)
  h = hashMixNumber(h, setup.cellSize)
  h = hashMixNumber(h, setup.lat)
  h = hashMixNumber(h, setup.vert)
  h = hashMixNumber(h, stripCount)
  h = hashMixTypedArray(h, setup.topZ)
  h = hashMixTypedArray(h, setup.target)
  h = hashMixTypedArray(h, setup.radialAllowance)
  h = hashMixTypedArray(h, setup.axialAllowance)
  if (setup.intendedCeilings) h = hashMixTypedArray(h, setup.intendedCeilings)
  return `${MODEL_DEVIATION_CLASSIFY_KERNEL_ID}:${setup.cols}x${setup.rows}:${stripCount}:${h.toString(16)}`
}

export async function classifyModelDeviationTiledAsync(
  cols: number, rows: number, cellSize: number, lat: number, vert: number,
  topZ: Float32Array, target: Float32Array, radialAllowance: Float32Array, axialAllowance: Float32Array,
  intendedCeilings: Float32Array | undefined,
  options: {
    readonly stripCount?: number; readonly workerSource?: ComputeWorkerSource<unknown, unknown, unknown> | null
    readonly poolOptions?: ComputePoolOptions; readonly contextKey?: string; readonly signal?: AbortSignal
  } = {},
): Promise<{ readonly cellClasses: Uint8Array; readonly deviation: Float32Array }> {
  const { source, partitions } = resolveVerifySourceAndPartitions(cols, rows, options)
  const setup: ModelDeviationClassifySetup = {
    cols, rows, cellSize, lat, vert, topZ, target, radialAllowance, axialAllowance,
    ...(intendedCeilings ? { intendedCeilings } : {}),
  }
  const jobs: ComputeJob<ModelDeviationClassifyJob>[] = partitions.map((p, idx) => ({
    jobIndex: idx,
    payload: { stripIndex: p.stripIndex, rowStart: p.intRowStart, rowEnd: p.intRowEnd },
  }))

  const cellClasses = new Uint8Array(cols * rows)
  const deviation = new Float32Array(cols * rows)
  if (partitions.length <= 1 && !source) {
    const instance = MODEL_DEVIATION_CLASSIFY_KERNEL.create(setup)
    try {
      const res = instance.run(jobs)[0].payload
      cellClasses.set(res.cellClasses, 0)
      deviation.set(res.deviation, 0)
      return { cellClasses, deviation }
    } finally {
      instance.dispose?.()
    }
  }

  const contextKey = classifyContextKey(setup, partitions.length, options.contextKey)
  const results = await runSimulationTiledBatch<ModelDeviationClassifyJob, ModelDeviationClassifyResult>(
    source, options.poolOptions, { subKernelId: MODEL_DEVIATION_CLASSIFY_KERNEL_ID, subSetup: setup },
    jobs, { contextKey, signal: options.signal },
  )
  for (let i = 0; i < results.length; i += 1) {
    const r = results[i].payload
    const off = r.rowStart * cols
    cellClasses.set(r.cellClasses, off)
    deviation.set(r.deviation, off)
  }
  return { cellClasses, deviation }
}

// ── Strip-Local Deviation Component Extraction (for Seam Union-Find) ────────

export interface StripDeviationComponent {
  readonly code: number
  readonly cellCount: number
  readonly minCol: number
  readonly maxCol: number
  readonly minRow: number
  readonly maxRow: number
  readonly sumCol: number
  readonly sumRow: number
  readonly maxDeviation: number
  readonly maxCell: number
  readonly minZ: number
  readonly maxZ: number
  readonly votes: readonly (readonly [number, number])[]
  readonly borderVotes: readonly (readonly [number, number])[]
}

export interface ModelDeviationRegionsSetup {
  readonly cols: number
  readonly rows: number
  readonly cellSize: number
  readonly topZ: Float32Array
  readonly target: Float32Array
  readonly cellClasses: Uint8Array
  readonly deviation: Float32Array
  readonly cellOperation: Int32Array
}

export interface ModelDeviationRegionsJob {
  readonly stripIndex: number
  readonly rowStart: number
  readonly rowEnd: number
}

export interface ModelDeviationRegionsResult {
  readonly stripIndex: number
  readonly rowStart: number
  readonly rowEnd: number
  readonly stripLabels: Int32Array
  readonly components: readonly StripDeviationComponent[]
}

function devGougeDepth(
  target: Float32Array, topZ: Float32Array, cols: number, rows: number,
  cellSize: number, col: number, row: number,
): number {
  const cell = row * cols + col
  const cut = topZ[cell]
  let best = Math.max(0, target[cell] - cut)
  const rings = Math.min(MAX_DEV_NEIGHBOURHOOD, Math.ceil(best / cellSize))
  for (let ring = 1; ring <= rings && ring * cellSize < best; ring += 1) {
    for (let dr = -ring; dr <= ring; dr += 1) {
      const r = row + dr
      if (r < 0 || r >= rows) continue
      const edge = dr === -ring || dr === ring
      for (let dc = -ring; dc <= ring; dc += edge ? 1 : 2 * ring) {
        const c = col + dc
        if (c < 0 || c >= cols) continue
        if (target[r * cols + c] > cut) continue
        const distance = Math.hypot(dc, dr) * cellSize
        if (distance < best) best = distance
      }
    }
  }
  return best
}

export function extractStripDeviationComponents(
  setup: ModelDeviationRegionsSetup,
  rowStart: number,
  rowEnd: number,
): { readonly stripLabels: Int32Array; readonly components: readonly StripDeviationComponent[] } {
  const { cols, rows, cellSize, topZ, target, cellClasses, deviation, cellOperation } = setup
  const stripRows = rowEnd - rowStart + 1
  const stripLabels = new Int32Array(cols * stripRows).fill(-1)
  const components: StripDeviationComponent[] = []
  const stack: number[] = []
  const stripStartCell = rowStart * cols
  const stripEndCell = (rowEnd + 1) * cols

  for (let start = stripStartCell; start < stripEndCell; start += 1) {
    const code = cellClasses[start]
    if (code === DEV_OK) continue
    const startLocal = start - stripStartCell
    if (stripLabels[startLocal] >= 0) continue

    const compId = components.length
    stripLabels[startLocal] = compId
    stack.push(start)

    let cellCount = 0
    let minCol = cols
    let maxCol = -1
    let minRow = rows
    let maxRow = -1
    let sumCol = 0
    let sumRow = 0
    let maxDeviation = -1
    let maxCell = start
    let minZ = Infinity
    let maxZ = -Infinity
    const votes = new Map<number, number>()
    const borderVotes = new Map<number, number>()

    const visitNeighbor = (next: number, canFlood: boolean): void => {
      if (cellClasses[next] !== code) {
        const b = cellOperation[next]
        if (b >= 0) borderVotes.set(b, (borderVotes.get(b) ?? 0) + 1)
      } else if (canFlood && stripLabels[next - stripStartCell] < 0) {
        stripLabels[next - stripStartCell] = compId
        stack.push(next)
      }
    }

    while (stack.length > 0) {
      const cell = stack.pop()!
      const col = cell % cols
      const row = (cell - col) / cols
      cellCount += 1

      const tz = topZ[cell]
      if (Number.isFinite(tz)) {
        if (tz < minZ) minZ = tz
        if (tz > maxZ) maxZ = tz
      }
      const tg = target[cell]
      if (Number.isFinite(tg)) {
        if (tg < minZ) minZ = tg
        if (tg > maxZ) maxZ = tg
      }

      sumCol += col
      sumRow += row
      if (col < minCol) minCol = col
      if (col > maxCol) maxCol = col
      if (row < minRow) minRow = row
      if (row > maxRow) maxRow = row

      const size = code === DEV_GOUGE
        ? devGougeDepth(target, topZ, cols, rows, cellSize, col, row)
        : Math.abs(deviation[cell])
      if (size > maxDeviation || (size === maxDeviation && cell < maxCell)) {
        maxDeviation = size
        maxCell = cell
      }

      const op = cellOperation[cell]
      if (op >= 0) votes.set(op, (votes.get(op) ?? 0) + 1)

      if (col > 0) visitNeighbor(cell - 1, true)
      if (col < cols - 1) visitNeighbor(cell + 1, true)
      if (row > 0) visitNeighbor(cell - cols, row - 1 >= rowStart)
      if (row < rows - 1) visitNeighbor(cell + cols, row + 1 <= rowEnd)
    }

    components.push({
      code, cellCount, minCol, maxCol, minRow, maxRow, sumCol, sumRow,
      maxDeviation, maxCell, minZ, maxZ,
      votes: [...votes.entries()],
      borderVotes: [...borderVotes.entries()],
    })
  }

  return { stripLabels, components }
}

export const MODEL_DEVIATION_REGIONS_KERNEL: ComputeKernel<
  ModelDeviationRegionsSetup, ModelDeviationRegionsJob, ModelDeviationRegionsResult
> = {
  kernelId: MODEL_DEVIATION_REGIONS_KERNEL_ID,

  estimateSetupBytes(setup) {
    return setup.topZ.byteLength + setup.target.byteLength + setup.cellClasses.byteLength
      + setup.deviation.byteLength + setup.cellOperation.byteLength
  },

  resultTransfer(results) {
    return results.map((r) => r.payload.stripLabels.buffer as ArrayBuffer)
  },

  validateResult(result, expectedJob, setup?: ModelDeviationRegionsSetup) {
    const stripRows = validStripMeta(result, expectedJob)
    if (stripRows <= 0) return false
    const { stripLabels, components } = result.payload
    if (!(stripLabels instanceof Int32Array || Array.isArray(stripLabels))) return false
    if (!matchesStripLength(stripLabels.length, stripRows, setup?.cols) || !Array.isArray(components)) return false
    for (let i = 0; i < components.length; i += 1) {
      const c = components[i]
      if (!c || typeof c !== 'object' || !Number.isFinite(c.code) || !Number.isFinite(c.cellCount) || c.cellCount <= 0) {
        return false
      }
      if (!Array.isArray(c.votes) || !Array.isArray(c.borderVotes)) return false
    }
    return true
  },

  create(setup) {
    return {
      run(jobs) {
        const out: ComputeJobResult<ModelDeviationRegionsResult>[] = []
        for (let i = 0; i < jobs.length; i += 1) {
          const job = jobs[i]
          const p = job.payload
          const extracted = extractStripDeviationComponents(setup, p.rowStart, p.rowEnd)
          out.push({
            jobIndex: job.jobIndex,
            payload: {
              stripIndex: p.stripIndex, rowStart: p.rowStart, rowEnd: p.rowEnd,
              stripLabels: extracted.stripLabels, components: extracted.components,
            },
          })
        }
        return out
      },
    }
  },
}

registerComputeKernel(MODEL_DEVIATION_REGIONS_KERNEL)

function regionsContextKey(
  setup: ModelDeviationRegionsSetup,
  stripCount: number,
  explicitKey?: string,
): string {
  if (explicitKey !== undefined) return `${MODEL_DEVIATION_REGIONS_KERNEL_ID}:${explicitKey}`
  let h = 0x811c9dc5
  h = hashMixNumber(h, setup.cols)
  h = hashMixNumber(h, setup.rows)
  h = hashMixNumber(h, setup.cellSize)
  h = hashMixNumber(h, stripCount)
  h = hashMixTypedArray(h, setup.topZ)
  h = hashMixTypedArray(h, setup.target)
  h = hashMixTypedArray(h, setup.cellClasses)
  h = hashMixTypedArray(h, setup.deviation)
  h = hashMixTypedArray(h, setup.cellOperation)
  return `${MODEL_DEVIATION_REGIONS_KERNEL_ID}:${setup.cols}x${setup.rows}:${stripCount}:${h.toString(16)}`
}

export async function extractDeviationStripComponentsAsync(
  setup: ModelDeviationRegionsSetup,
  options: {
    readonly stripCount?: number; readonly workerSource?: ComputeWorkerSource<unknown, unknown, unknown> | null
    readonly poolOptions?: ComputePoolOptions; readonly contextKey?: string; readonly signal?: AbortSignal
  } = {},
): Promise<readonly ModelDeviationRegionsResult[]> {
  const { source, partitions } = resolveVerifySourceAndPartitions(setup.cols, setup.rows, options)
  const jobs: ComputeJob<ModelDeviationRegionsJob>[] = partitions.map((p, idx) => ({
    jobIndex: idx,
    payload: { stripIndex: p.stripIndex, rowStart: p.intRowStart, rowEnd: p.intRowEnd },
  }))

  if (partitions.length <= 1 && !source) {
    const instance = MODEL_DEVIATION_REGIONS_KERNEL.create(setup)
    try {
      return instance.run(jobs).map((r) => r.payload)
    } finally {
      instance.dispose?.()
    }
  }

  const contextKey = regionsContextKey(setup, partitions.length, options.contextKey)
  const results = await runSimulationTiledBatch<ModelDeviationRegionsJob, ModelDeviationRegionsResult>(
    source, options.poolOptions, { subKernelId: MODEL_DEVIATION_REGIONS_KERNEL_ID, subSetup: setup },
    jobs, { contextKey, signal: options.signal },
  )
  return results.map((r) => r.payload)
}
