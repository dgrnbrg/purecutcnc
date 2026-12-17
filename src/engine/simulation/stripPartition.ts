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
 * Pure grid strip partitioning, halo wrapping, slice extraction, FNV-1a
 * context-key hashing, strip envelope validation, and transferable/stitch
 * helpers shared by tiled simulation replay and tiled Verify kernels.
 */

import { createHash64, mixTypedViewHash } from '../bufferHash'
import { MAX_COMPUTE_POOL_WORKERS } from '../computePool/protocol'
import type { ComputeJob, ComputeJobResult, ComputeWorkerSource } from '../computePool/pool'
import { moveIsMaterialRemoving } from './replayKernel'
import type { SimulationGrid, SimulationReplayItem } from './types'

export const DEFAULT_REPLAY_HALO_CELLS = 1

export type StripSplitAxis = 'rows' | 'cols'

export interface StripPartition {
  readonly stripIndex: number
  readonly axis: StripSplitAxis
  readonly intColStart: number
  readonly intColEnd: number
  readonly intRowStart: number
  readonly intRowEnd: number
  readonly winColStart: number
  readonly winColEnd: number
  readonly winRowStart: number
  readonly winRowEnd: number
}

export function chooseStripSplitAxis(items: readonly SimulationReplayItem[]): StripSplitAxis {
  let sumAbsDx = 0
  let sumAbsDy = 0
  for (let i = 0; i < items.length; i += 1) {
    const moves = items[i].toolpath.moves
    for (let j = 0; j < moves.length; j += 1) {
      const move = moves[j]
      if (!moveIsMaterialRemoving(move)) continue
      sumAbsDx += Math.abs(move.to.x - move.from.x)
      sumAbsDy += Math.abs(move.to.y - move.from.y)
    }
  }
  return sumAbsDx >= sumAbsDy ? 'rows' : 'cols'
}

export function resolveDefaultStripCount(
  axisLength: number,
  requestedStripCount: number | undefined,
  workerSource: ComputeWorkerSource<unknown, unknown, unknown> | null | undefined,
): number {
  const parallelCeiling = workerSource?.availableParallelism
    ? Math.max(1, Math.min(MAX_COMPUTE_POOL_WORKERS, workerSource.availableParallelism - 2))
    : 1
  return requestedStripCount ?? Math.max(1, Math.min(axisLength, parallelCeiling))
}

export function wrapGridIndex(index: number, count: number, periodic: boolean): number {
  if (count <= 0) return 0
  if (periodic) {
    const mod = index % count
    return mod < 0 ? mod + count : mod
  }
  return index < 0 ? 0 : index >= count ? count - 1 : index
}

export function readHaloCellHeight(
  topZ: Float32Array,
  cols: number,
  rows: number,
  col: number,
  row: number,
  wrap?: SimulationGrid['wrap'],
): number {
  const c = wrapGridIndex(col, cols, wrap?.axis === 'x')
  const r = wrapGridIndex(row, rows, wrap?.axis === 'y')
  return topZ[r * cols + c]
}

export function planStripPartitions(
  cols: number,
  rows: number,
  axis: StripSplitAxis,
  requestedStrips: number,
  haloCells: number = DEFAULT_REPLAY_HALO_CELLS,
): readonly StripPartition[] {
  const axisLen = axis === 'rows' ? rows : cols
  const stripCount = Math.max(1, Math.min(axisLen, Math.floor(requestedStrips)))
  const halo = Math.max(0, Math.floor(haloCells))
  const baseSize = Math.floor(axisLen / stripCount)
  const remainder = axisLen % stripCount
  const partitions: StripPartition[] = []
  let cursor = 0

  for (let stripIndex = 0; stripIndex < stripCount; stripIndex += 1) {
    const span = baseSize + (stripIndex < remainder ? 1 : 0)
    const intStart = cursor
    const intEnd = cursor + span - 1
    cursor += span
    const winStart = Math.max(0, intStart - halo)
    const winEnd = Math.min(axisLen - 1, intEnd + halo)
    const byRows = axis === 'rows'
    partitions.push({
      stripIndex,
      axis,
      intColStart: byRows ? 0 : intStart,
      intColEnd: byRows ? cols - 1 : intEnd,
      intRowStart: byRows ? intStart : 0,
      intRowEnd: byRows ? intEnd : rows - 1,
      winColStart: byRows ? 0 : winStart,
      winColEnd: byRows ? cols - 1 : winEnd,
      winRowStart: byRows ? winStart : 0,
      winRowEnd: byRows ? winEnd : rows - 1,
    })
  }
  return partitions
}

export function hashMixNumber(hash: number, value: number): number {
  const intVal = Number.isFinite(value) ? Math.imul(Math.floor(value * 1e6) | 0, 1) : 0x7f7f7f7f
  hash ^= intVal & 0xffff
  hash = Math.imul(hash, 0x01000193)
  hash ^= (intVal >>> 16) & 0xffff
  return Math.imul(hash, 0x01000193)
}

export function hashMixTypedArray(hash: number, view: ArrayBufferView): number {
  const state = createHash64(hashMixNumber(hash, view.byteLength), hash ^ 0x9e3779b9)
  mixTypedViewHash(state, view)
  return (state.h1 ^ state.h2) >>> 0
}

export function buildKernelContextKey(
  kernelId: string,
  cols: number,
  rows: number,
  stripCount: number,
  scalars: readonly number[],
  typedArrays: readonly (ArrayBufferView | undefined)[],
  extraTag?: string,
  explicitKey?: string,
): string {
  if (explicitKey !== undefined) return `${kernelId}:${explicitKey}`
  let h = 0x811c9dc5
  h = hashMixNumber(h, cols)
  h = hashMixNumber(h, rows)
  for (let i = 0; i < scalars.length; i += 1) {
    h = hashMixNumber(h, scalars[i])
  }
  h = hashMixNumber(h, stripCount)
  for (let i = 0; i < typedArrays.length; i += 1) {
    const view = typedArrays[i]
    if (view !== undefined) h = hashMixTypedArray(h, view)
  }
  const tagPart = extraTag !== undefined && extraTag.length > 0 ? `${extraTag}:` : ''
  return `${kernelId}:${cols}x${rows}:${tagPart}${stripCount}:${h.toString(16)}`
}

export interface TypedArraySliceable<T> {
  readonly length: number
  subarray(start?: number, end?: number): T
  slice(start?: number, end?: number): T
  set(array: T, offset?: number): void
}

export function extractWindowSlice<T extends TypedArraySliceable<T>>(
  src: T,
  fullCols: number,
  winColStart: number,
  winColEnd: number,
  winRowStart: number,
  winRowEnd: number,
  ctor: new (length: number) => T,
): T {
  const winCols = winColEnd - winColStart + 1
  const winRows = winRowEnd - winRowStart + 1
  if (winColStart === 0 && winCols === fullCols) {
    return src.slice(winRowStart * fullCols, (winRowEnd + 1) * fullCols)
  }
  const out = new ctor(winCols * winRows)
  for (let r = 0; r < winRows; r += 1) {
    const srcStart = (winRowStart + r) * fullCols + winColStart
    out.set(src.subarray(srcStart, srcStart + winCols), r * winCols)
  }
  return out
}

export function sliceInterior<T extends TypedArraySliceable<T>>(
  winBuf: T,
  winColStart: number,
  winRowStart: number,
  winStride: number,
  intColStart: number,
  intColEnd: number,
  intRowStart: number,
  intRowEnd: number,
  strideScale: number,
  ctor: new (length: number) => T,
): T {
  const intCols = intColEnd - intColStart + 1
  const intRows = intRowEnd - intRowStart + 1
  const out = new ctor(intCols * intRows * strideScale)
  if (intColStart === winColStart && intCols === winStride) {
    const srcStart = (intRowStart - winRowStart) * winStride * strideScale
    out.set(winBuf.subarray(srcStart, srcStart + intCols * intRows * strideScale))
    return out
  }
  for (let r = 0; r < intRows; r += 1) {
    const srcRow = intRowStart + r - winRowStart
    const srcOff = (srcRow * winStride + (intColStart - winColStart)) * strideScale
    out.set(winBuf.subarray(srcOff, srcOff + intCols * strideScale), r * intCols * strideScale)
  }
  return out
}

export interface StripBufferCheck {
  readonly value: unknown
  readonly Ctor: { new (length: number): ArrayBufferView & { readonly length: number } }
  readonly length: number
  readonly optional?: boolean
  readonly required?: boolean
}

export function isSizedTypedBuffer(
  v: unknown,
  Ctor: { new (length: number): ArrayBufferView & { readonly length: number } },
  expectedLength: number,
): boolean {
  return (v instanceof Ctor || Array.isArray(v)) && (v as { readonly length: number }).length === expectedLength
}

export function validateStripEnvelope(
  result: ComputeJobResult<unknown> | null | undefined,
  expectedJob: ComputeJob<unknown> | null | undefined,
  boundsMode: 'rect' | 'rows',
  cols: number | undefined,
  buildChecks: (stripUnits: number) => readonly StripBufferCheck[],
): boolean {
  if (!result || !expectedJob || result.jobIndex !== expectedJob.jobIndex) return false
  const p = expectedJob.payload as Record<string, unknown> | null | undefined
  const r = result.payload as Record<string, unknown> | null | undefined
  if (!p || !r || typeof r !== 'object') return false
  if (r.stripIndex !== p.stripIndex) return false

  let stripRows: number
  let stripUnits: number
  if (boundsMode === 'rect') {
    if (
      r.intColStart !== p.intColStart || r.intColEnd !== p.intColEnd
      || r.intRowStart !== p.intRowStart || r.intRowEnd !== p.intRowEnd
    ) return false
    const stripCols = Number(p.intColEnd) - Number(p.intColStart) + 1
    stripRows = Number(p.intRowEnd) - Number(p.intRowStart) + 1
    if (stripCols <= 0 || stripRows <= 0) return false
    stripUnits = stripCols * stripRows
  } else {
    if (r.rowStart !== p.rowStart || r.rowEnd !== p.rowEnd) return false
    stripRows = Number(p.rowEnd) - Number(p.rowStart) + 1
    if (stripRows <= 0) return false
    stripUnits = stripRows
  }

  const checks = buildChecks(stripUnits)
  for (let i = 0; i < checks.length; i += 1) {
    const c = checks[i]
    if (c.optional) {
      if (c.required === true) {
        if (!isSizedTypedBuffer(c.value, c.Ctor, c.length)) return false
      } else if (c.required === false) {
        if (c.value !== undefined) return false
      } else if (c.value !== undefined && !isSizedTypedBuffer(c.value, c.Ctor, c.length)) {
        return false
      }
      continue
    }
    if (boundsMode === 'rows' && cols === undefined) {
      const okType = c.value instanceof c.Ctor || Array.isArray(c.value)
      const len = (c.value as { readonly length?: number } | undefined)?.length
      if (!okType || typeof len !== 'number' || len <= 0 || len % stripRows !== 0) return false
    } else if (!isSizedTypedBuffer(c.value, c.Ctor, c.length)) {
      return false
    }
  }
  return true
}

export function collectTypedArrayBuffers<T>(
  results: readonly ComputeJobResult<T>[],
  pick: (payload: T) => readonly (ArrayBufferView | undefined)[],
): ArrayBuffer[] {
  const buffers: ArrayBuffer[] = []
  for (let i = 0; i < results.length; i += 1) {
    const views = pick(results[i].payload)
    for (let j = 0; j < views.length; j += 1) {
      const view = views[j]
      if (view !== undefined) buffers.push(view.buffer as ArrayBuffer)
    }
  }
  return buffers
}

export function stitchRowStrips<T extends { readonly rowStart: number }>(
  results: readonly ComputeJobResult<T>[],
  cols: number,
  copyStrip: (payload: T, dstOffset: number) => void,
): void {
  for (let i = 0; i < results.length; i += 1) {
    const payload = results[i].payload
    copyStrip(payload, payload.rowStart * cols)
  }
}
