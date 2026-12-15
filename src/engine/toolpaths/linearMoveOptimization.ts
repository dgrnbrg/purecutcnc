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

import type { ComputeJob, ComputeJobResult, ComputeKernelInstance } from '../computePool/protocol'
import {
  SURFACE_KERNEL_IDS,
  runSurfaceKernelBatch,
  type SurfaceComputePoolProvider,
} from './surfaceParallelKernels'
import type { ToolpathBounds, ToolpathMove, ToolpathMoveKind, ToolpathResult } from './types'

const EPSILON = 1e-9

export const LINEAR_MOVE_OPTIMIZE_PARALLEL_THRESHOLD = 16_384

export interface OptimizeLinearMovesAsyncOptions {
  readonly surfaceBatchPool?: SurfaceComputePoolProvider
  readonly contextKey?: string
  readonly signal?: AbortSignal
}

export interface LinearMoveOptimizeSetup {
  readonly version: 1
}

export interface LinearMoveOptimizeJob {
  readonly startIndex: number
  readonly count: number
  readonly coords: Float64Array
  readonly kinds: Uint8Array
  readonly feedScales: Float64Array | null
  readonly feedScalePresent: Uint8Array | null
  readonly sourceIds: Int32Array | null
  readonly rotaryA: Float64Array | null
  readonly rotaryAPresent: Uint8Array | null
}

export interface LinearMoveOptimizeResult {
  readonly startIndex: number
  readonly keptFromIdx: Int32Array
  readonly keptToIdx: Int32Array
  readonly mergedAny: boolean
  readonly droppedAny: boolean
  readonly hasBounds: boolean
  readonly minX: number
  readonly minY: number
  readonly minZ: number
  readonly maxX: number
  readonly maxY: number
  readonly maxZ: number
}

function encodeMoveKind(kind: ToolpathMoveKind): number {
  switch (kind) {
    case 'rapid':
      return 0
    case 'plunge':
      return 1
    case 'cut':
      return 2
    case 'lead_in':
      return 3
    case 'lead_out':
      return 4
    default:
      return 5
  }
}

function isPackedZeroLength(
  coords: Float64Array,
  rotaryA: Float64Array | null,
  rotaryAPresent: Uint8Array | null,
  idx: number,
): boolean {
  if (rotaryA !== null && rotaryAPresent !== null) {
    const mask = rotaryAPresent[idx]
    const hasFrom = (mask & 1) !== 0
    const hasTo = (mask & 2) !== 0
    if (hasFrom !== hasTo) return false
    if (hasFrom && rotaryA[idx * 2] !== rotaryA[idx * 2 + 1]) return false
  }
  const off = idx * 6
  return (
    Math.abs(coords[off + 3] - coords[off]) < EPSILON &&
    Math.abs(coords[off + 4] - coords[off + 1]) < EPSILON &&
    Math.abs(coords[off + 5] - coords[off + 2]) < EPSILON
  )
}

function canMergePacked(
  coords: Float64Array,
  kinds: Uint8Array,
  feedScales: Float64Array | null,
  feedScalePresent: Uint8Array | null,
  sourceIds: Int32Array | null,
  rotaryA: Float64Array | null,
  rotaryAPresent: Uint8Array | null,
  prevFromLocal: number,
  prevToLocal: number,
  nextLocal: number,
): boolean {
  const pToOff = prevToLocal * 6
  const nOff = nextLocal * 6
  if (
    Math.abs(coords[pToOff + 3] - coords[nOff]) >= EPSILON ||
    Math.abs(coords[pToOff + 4] - coords[nOff + 1]) >= EPSILON ||
    Math.abs(coords[pToOff + 5] - coords[nOff + 2]) >= EPSILON
  ) {
    return false
  }
  if (kinds[prevFromLocal] !== kinds[nextLocal]) return false
  if (sourceIds !== null && sourceIds[prevFromLocal] !== sourceIds[nextLocal]) return false
  if (feedScales !== null && feedScalePresent !== null) {
    const pA = feedScalePresent[prevFromLocal]
    const pB = feedScalePresent[nextLocal]
    if (pA !== pB) return false
    if (pA !== 0 && feedScales[prevFromLocal] !== feedScales[nextLocal]) return false
  }
  if (rotaryA !== null && rotaryAPresent !== null) {
    const afHas = (rotaryAPresent[prevFromLocal] & 1) !== 0
    const atHas = (rotaryAPresent[prevToLocal] & 2) !== 0
    const bfHas = (rotaryAPresent[nextLocal] & 1) !== 0
    const btHas = (rotaryAPresent[nextLocal] & 2) !== 0
    if (afHas !== atHas || bfHas !== btHas || atHas !== bfHas) return false
    if (afHas) {
      const aFromA = rotaryA[prevFromLocal * 2]
      const aToA = rotaryA[prevToLocal * 2 + 1]
      const bFromA = rotaryA[nextLocal * 2]
      const bToA = rotaryA[nextLocal * 2 + 1]
      if (aFromA !== aToA || bFromA !== bToA || aToA !== bFromA) return false
    }
  }

  const pFromOff = prevFromLocal * 6
  const aFromZ = coords[pFromOff + 2]
  const aToZ = coords[pToOff + 5]
  const bFromZ = coords[nOff + 2]
  const bToZ = coords[nOff + 5]
  if (Math.abs(aToZ - aFromZ) >= EPSILON || Math.abs(bToZ - bFromZ) >= EPSILON) return false
  if (Math.abs(aFromZ - bFromZ) > EPSILON) return false

  const dxA = coords[pToOff + 3] - coords[pFromOff]
  const dyA = coords[pToOff + 4] - coords[pFromOff + 1]
  const dxB = coords[nOff + 3] - coords[nOff]
  const dyB = coords[nOff + 4] - coords[nOff + 1]
  const lenA2 = dxA * dxA + dyA * dyA
  const lenB2 = dxB * dxB + dyB * dyB
  if (lenA2 < EPSILON * EPSILON || lenB2 < EPSILON * EPSILON) return false
  const dot = dxA * dxB + dyA * dyB
  if (dot <= 0) return false
  const cross = dxA * dyB - dyA * dxB
  const tol2 = EPSILON * EPSILON * lenA2 * lenB2
  return cross * cross < tol2
}

export function createLinearMoveOptimizeKernelInstance(
  setup: LinearMoveOptimizeSetup,
): ComputeKernelInstance<LinearMoveOptimizeJob, LinearMoveOptimizeResult> {
  void setup
  return {
    run(jobs: readonly ComputeJob<LinearMoveOptimizeJob>[]): ComputeJobResult<LinearMoveOptimizeResult>[] {
      return jobs.map((job) => {
        const {
          startIndex,
          count,
          coords,
          kinds,
          feedScales,
          feedScalePresent,
          sourceIds,
          rotaryA,
          rotaryAPresent,
        } = job.payload
        const outFrom = new Int32Array(count)
        const outTo = new Int32Array(count)
        let outLen = 0
        let mergedAny = false
        let droppedAny = false

        for (let i = 0; i < count; i += 1) {
          if (kinds[i] !== 0 && isPackedZeroLength(coords, rotaryA, rotaryAPresent, i)) {
            droppedAny = true
            continue
          }
          if (outLen === 0) {
            outFrom[0] = i
            outTo[0] = i
            outLen = 1
            continue
          }
          const prevFrom = outFrom[outLen - 1]
          const prevTo = outTo[outLen - 1]
          if (
            canMergePacked(
              coords,
              kinds,
              feedScales,
              feedScalePresent,
              sourceIds,
              rotaryA,
              rotaryAPresent,
              prevFrom,
              prevTo,
              i,
            )
          ) {
            outTo[outLen - 1] = i
            mergedAny = true
          } else {
            outFrom[outLen] = i
            outTo[outLen] = i
            outLen += 1
          }
        }

        let hasBounds = false
        let minX = Infinity
        let minY = Infinity
        let minZ = Infinity
        let maxX = -Infinity
        let maxY = -Infinity
        let maxZ = -Infinity
        const keptFromIdx = new Int32Array(outLen)
        const keptToIdx = new Int32Array(outLen)
        if (outLen > 0) {
          hasBounds = true
          for (let k = 0; k < outLen; k += 1) {
            const lf = outFrom[k]
            const lt = outTo[k]
            keptFromIdx[k] = startIndex + lf
            keptToIdx[k] = startIndex + lt
            const fOff = lf * 6
            const tOff = lt * 6
            const fx = coords[fOff]
            const fy = coords[fOff + 1]
            const fz = coords[fOff + 2]
            const tx = coords[tOff + 3]
            const ty = coords[tOff + 4]
            const tz = coords[tOff + 5]
            if (fx < minX) minX = fx
            if (fy < minY) minY = fy
            if (fz < minZ) minZ = fz
            if (fx > maxX) maxX = fx
            if (fy > maxY) maxY = fy
            if (fz > maxZ) maxZ = fz
            if (tx < minX) minX = tx
            if (ty < minY) minY = ty
            if (tz < minZ) minZ = tz
            if (tx > maxX) maxX = tx
            if (ty > maxY) maxY = ty
            if (tz > maxZ) maxZ = tz
          }
        }

        return {
          jobIndex: job.jobIndex,
          payload: {
            startIndex,
            keptFromIdx,
            keptToIdx,
            mergedAny,
            droppedAny,
            hasBounds,
            minX: hasBounds ? minX : 0,
            minY: hasBounds ? minY : 0,
            minZ: hasBounds ? minZ : 0,
            maxX: hasBounds ? maxX : 0,
            maxY: hasBounds ? maxY : 0,
            maxZ: hasBounds ? maxZ : 0,
          },
        }
      })
    },
  }
}

export async function optimizeLinearMovesAsync(
  result: ToolpathResult,
  options?: OptimizeLinearMovesAsyncOptions,
): Promise<ToolpathResult> {
  if (options?.signal?.aborted) {
    const err = new Error('Linear move optimization aborted')
    err.name = 'AbortError'
    throw err
  }
  const moves = result.moves
  const total = moves.length
  if (total === 0) return result
  if (!options?.surfaceBatchPool || total < LINEAR_MOVE_OPTIMIZE_PARALLEL_THRESHOLD) {
    return optimizeLinearMoves(result)
  }

  let hasFeedScale = false
  let hasSource = false
  let hasRotaryA = false
  for (let i = 0; i < total; i += 1) {
    const m = moves[i]
    if (!hasFeedScale && m.feedScale !== undefined) hasFeedScale = true
    if (!hasSource && m.source !== undefined) hasSource = true
    if (!hasRotaryA && (m.from.a !== undefined || m.to.a !== undefined)) hasRotaryA = true
    if (hasFeedScale && hasSource && hasRotaryA) break
  }

  const sourceMap = hasSource ? new Map<string, number>() : null
  let nextSourceId = 1
  const targetChunks = Math.min(24, Math.max(2, Math.ceil(total / 16_384)))
  const baseChunk = Math.ceil(total / targetChunks)
  const snapRadius = Math.min(2048, Math.floor(baseChunk * 0.25))

  // A boundary at `idx` is guaranteed non-mergeable across chunks when
  // `moves[idx]` will not be dropped and cannot merge with ANY preceding move
  // (e.g. non-constant Z, rotary turn, or a non-dropped predecessor whose kind,
  // point, source, or feedScale differs).
  const isGuaranteedMergeBreak = (idx: number): boolean => {
    const curr = moves[idx]
    if (isZeroLength(curr) && !isPositioningDirective(curr)) return false
    if (!sameZ(curr) || curr.from.a !== curr.to.a) return true
    const prev = moves[idx - 1]
    if (isZeroLength(prev) && !isPositioningDirective(prev)) return false
    return (
      prev.kind !== curr.kind
      || !samePoint(prev.to, curr.from)
      || prev.source !== curr.source
      || prev.feedScale !== curr.feedScale
    )
  }

  const boundaries: number[] = [0]
  const boundaryGuaranteedBreak: boolean[] = [true]
  let cursor = 0
  while (cursor < total) {
    let next = Math.min(total, cursor + baseChunk)
    let guaranteed = true
    if (next < total) {
      let snapped = -1
      for (let d = 0; d <= snapRadius; d += 1) {
        if (next + d < total && isGuaranteedMergeBreak(next + d)) {
          snapped = next + d
          break
        }
        if (d > 0 && next - d > cursor && isGuaranteedMergeBreak(next - d)) {
          snapped = next - d
          break
        }
      }
      if (snapped > cursor) {
        next = snapped
        guaranteed = true
      } else {
        guaranteed = false
      }
    }
    boundaries.push(next)
    boundaryGuaranteedBreak.push(guaranteed)
    cursor = next
  }

  const jobs: ComputeJob<LinearMoveOptimizeJob>[] = []
  for (let b = 0; b < boundaries.length - 1; b += 1) {
    const start = boundaries[b]
    const end = boundaries[b + 1]
    const count = end - start
    const coords = new Float64Array(count * 6)
    const kinds = new Uint8Array(count)
    const feedScales = hasFeedScale ? new Float64Array(count) : null
    const feedScalePresent = hasFeedScale ? new Uint8Array(count) : null
    const sourceIds = hasSource ? new Int32Array(count) : null
    const rotaryA = hasRotaryA ? new Float64Array(count * 2) : null
    const rotaryAPresent = hasRotaryA ? new Uint8Array(count) : null

    for (let i = 0; i < count; i += 1) {
      const m = moves[start + i]
      const off = i * 6
      coords[off] = m.from.x
      coords[off + 1] = m.from.y
      coords[off + 2] = m.from.z
      coords[off + 3] = m.to.x
      coords[off + 4] = m.to.y
      coords[off + 5] = m.to.z
      kinds[i] = encodeMoveKind(m.kind)
      if (feedScales !== null && feedScalePresent !== null) {
        if (m.feedScale === undefined) {
          feedScalePresent[i] = 0
          feedScales[i] = 0
        } else {
          feedScalePresent[i] = 1
          feedScales[i] = m.feedScale
        }
      }
      if (sourceIds !== null && sourceMap !== null) {
        if (m.source === undefined) {
          sourceIds[i] = 0
        } else {
          let sid = sourceMap.get(m.source)
          if (sid === undefined) {
            sid = nextSourceId++
            sourceMap.set(m.source, sid)
          }
          sourceIds[i] = sid
        }
      }
      if (rotaryA !== null && rotaryAPresent !== null) {
        let mask = 0
        if (m.from.a !== undefined) {
          mask |= 1
          rotaryA[i * 2] = m.from.a
        } else {
          rotaryA[i * 2] = 0
        }
        if (m.to.a !== undefined) {
          mask |= 2
          rotaryA[i * 2 + 1] = m.to.a
        } else {
          rotaryA[i * 2 + 1] = 0
        }
        rotaryAPresent[i] = mask
      }
    }

    jobs.push({
      jobIndex: jobs.length,
      payload: {
        startIndex: start,
        count,
        coords,
        kinds,
        feedScales,
        feedScalePresent,
        sourceIds,
        rotaryA,
        rotaryAPresent,
      },
    })
  }

  const chunkResults = await runSurfaceKernelBatch<LinearMoveOptimizeSetup, LinearMoveOptimizeJob, LinearMoveOptimizeResult>(
    options.surfaceBatchPool,
    SURFACE_KERNEL_IDS.linearMoveOptimize,
    { version: 1 },
    jobs,
    createLinearMoveOptimizeKernelInstance,
    { contextKey: 'linear-move-optimize:v1', signal: options.signal },
  )

  const optimized: ToolpathMove[] = []
  let hasBounds = false
  let minX = Infinity
  let minY = Infinity
  let minZ = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  let maxZ = -Infinity
  let needsBoundsRecompute = false

  for (let c = 0; c < chunkResults.length; c += 1) {
    const res = chunkResults[c].payload
    const keptFrom = res.keptFromIdx
    const keptTo = res.keptToIdx
    const len = keptFrom.length
    const chunkStart = boundaries[c]
    const chunkEnd = boundaries[c + 1]

    if (boundaryGuaranteedBreak[c]) {
      if (len === 0) continue
      if (res.hasBounds && !needsBoundsRecompute) {
        if (!hasBounds) {
          hasBounds = true
          minX = res.minX
          minY = res.minY
          minZ = res.minZ
          maxX = res.maxX
          maxY = res.maxY
          maxZ = res.maxZ
        } else {
          if (res.minX < minX) minX = res.minX
          if (res.minY < minY) minY = res.minY
          if (res.minZ < minZ) minZ = res.minZ
          if (res.maxX > maxX) maxX = res.maxX
          if (res.maxY > maxY) maxY = res.maxY
          if (res.maxZ > maxZ) maxZ = res.maxZ
        }
      }
      for (let k = 0; k < len; k += 1) {
        const fIdx = keptFrom[k]
        const tIdx = keptTo[k]
        if (fIdx === tIdx) {
          optimized.push(moves[fIdx])
        } else {
          const merged = { ...moves[fIdx], to: moves[tIdx].to }
          delete merged.arcChordError
          optimized.push(merged)
        }
      }
      continue
    }

    // Unsnapped chunk boundary: replay sequentially from `chunkStart` until we
    // reach a chunk segment `keptFrom[chunkCursor]` that starts fresh in both
    // serial and chunk `c`, guaranteeing exact left-to-right parity even across
    // non-associative gentle curves or sub-epsilon Z ramps.
    needsBoundsRecompute = true
    let chunkCursor = 0
    let synced = false
    for (let mIdx = chunkStart; mIdx < chunkEnd; mIdx += 1) {
      while (chunkCursor < len && keptTo[chunkCursor] < mIdx) {
        chunkCursor += 1
      }
      const move = moves[mIdx]
      if (
        chunkCursor < len
        && mIdx === keptFrom[chunkCursor]
        && (optimized.length === 0 || !canMerge(optimized[optimized.length - 1], move))
      ) {
        synced = true
        break
      }
      if (isZeroLength(move) && !isPositioningDirective(move)) {
        continue
      }
      if (optimized.length === 0) {
        optimized.push(move)
        continue
      }
      const prev = optimized[optimized.length - 1]
      if (canMerge(prev, move)) {
        const merged = { ...prev, to: move.to }
        delete merged.arcChordError
        optimized[optimized.length - 1] = merged
      } else {
        optimized.push(move)
      }
    }

    if (synced) {
      for (let k = chunkCursor; k < len; k += 1) {
        const fIdx = keptFrom[k]
        const tIdx = keptTo[k]
        if (fIdx === tIdx) {
          optimized.push(moves[fIdx])
        } else {
          const merged = { ...moves[fIdx], to: moves[tIdx].to }
          delete merged.arcChordError
          optimized.push(merged)
        }
      }
    }
  }

  if (optimized.length === total) {
    return result
  }

  return {
    ...result,
    moves: optimized,
    bounds: needsBoundsRecompute
      ? computeBounds(optimized)
      : (hasBounds ? { minX, minY, minZ, maxX, maxY, maxZ } : null),
  }
}

/**
 * Pure finalizer that removes zero-length duplicate moves and merges
 * contiguous, direction-preserving, collinear XY moves.
 *
 * Applied after tab transformations but before clamp warnings so collision
 * move indices refer to the final (optimized) move array.
 *
 * Preserves every {@link ToolpathResult} property by spreading the input and
 * replacing only `moves` and recomputed `bounds`.
 */
export function optimizeLinearMoves(result: ToolpathResult): ToolpathResult {
  if (result.moves.length === 0) {
    return result
  }

  const optimized: ToolpathMove[] = []

  for (const move of result.moves) {
    if (isZeroLength(move) && !isPositioningDirective(move)) {
      continue
    }

    if (optimized.length === 0) {
      optimized.push(move)
      continue
    }

    const prev = optimized[optimized.length - 1]
    if (canMerge(prev, move)) {
      const merged = { ...prev, to: move.to }
      // Neither sample describes the new, longer chord.
      delete merged.arcChordError
      optimized[optimized.length - 1] = merged
    } else {
      optimized.push(move)
    }
  }

  if (optimized.length === result.moves.length) {
    return result
  }

  return {
    ...result,
    moves: optimized,
    bounds: computeBounds(optimized),
  }
}

/**
 * A zero-length rapid is a positioning directive, never noise.
 *
 * Generators open an operation with `from === null` — nothing is known about
 * where the machine is — and mark the entry point with a rapid whose `from`
 * equals its `to` at safe Z (`pushRapidAndPlunge` in `pocket.ts`,
 * `rapidToEntryStart` and `emitCenterLockedCircularBore` in `entry.ts`). The
 * postprocessor reads that marker and emits G0 to safe Z, then G0 to the entry
 * XY, before the plunge descends.
 *
 * Dropping it as a duplicate left the first fed move of every operation to do
 * the travelling: one `G1 X Y Z` at plunge feed, diagonally across the
 * workpiece while descending, cutting the stock wherever it crossed the
 * surface (issue #467). Keeping it costs one move per operation and nothing
 * downstream — `emitRapid` compares against its own tracked machine position
 * and emits only the axes that actually change, or no line at all.
 *
 * Zero-length `cut` / `plunge` / `lead_in` moves carry no such meaning and are
 * still removed.
 */
function isPositioningDirective(move: ToolpathMove): boolean {
  return move.kind === 'rapid'
}

function isZeroLength(move: ToolpathMove): boolean {
  // A rotation-only move travels nowhere but turns the stock, so it is not
  // zero-length (issue #393); dropping it would silently lose the turn. An
  // absent angle equals only another absent one, so a toolpath with no `a` is
  // optimized exactly as before.
  if (move.from.a !== move.to.a) return false
  return (
    Math.abs(move.to.x - move.from.x) < EPSILON &&
    Math.abs(move.to.y - move.from.y) < EPSILON &&
    Math.abs(move.to.z - move.from.z) < EPSILON
  )
}

function canMerge(a: ToolpathMove, b: ToolpathMove): boolean {
  // Must be contiguous — a's endpoint must meet b's start point
  if (!samePoint(a.to, b.from)) return false

  if (a.kind !== b.kind) return false
  if (a.source !== b.source) return false
  if (a.feedScale !== b.feedScale) return false

  // A move that turns the stock is never merged (issue #393): the merged move
  // would keep only one endpoint's angle, and the middle angle would be lost.
  // Two moves merge only when neither turns and they are at the same angle;
  // an absent angle counts as an angle of its own.
  if (a.from.a !== a.to.a || b.from.a !== b.to.a) return false
  if (a.to.a !== b.from.a) return false

  // Both moves must be constant-Z and at the same Z
  if (!sameZ(a) || !sameZ(b)) return false
  if (Math.abs(a.from.z - b.from.z) > EPSILON) return false

  // Must be direction-preserving and collinear in XY
  return sameDirectionXY(a, b)
}

function samePoint(a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }): boolean {
  return (
    Math.abs(a.x - b.x) < EPSILON &&
    Math.abs(a.y - b.y) < EPSILON &&
    Math.abs(a.z - b.z) < EPSILON
  )
}

function sameZ(move: ToolpathMove): boolean {
  return Math.abs(move.to.z - move.from.z) < EPSILON
}

/**
 * Returns true when `a` and `b` are collinear in the XY plane and travel in
 * the same direction (no reversal).
 */
function sameDirectionXY(a: ToolpathMove, b: ToolpathMove): boolean {
  const dxA = a.to.x - a.from.x
  const dyA = a.to.y - a.from.y
  const dxB = b.to.x - b.from.x
  const dyB = b.to.y - b.from.y

  const lenA2 = dxA * dxA + dyA * dyA
  const lenB2 = dxB * dxB + dyB * dyB

  if (lenA2 < EPSILON * EPSILON || lenB2 < EPSILON * EPSILON) {
    return false
  }

  const dot = dxA * dxB + dyA * dyB
  if (dot <= 0) return false

  const cross = dxA * dyB - dyA * dxB
  const tol2 = EPSILON * EPSILON * lenA2 * lenB2
  return cross * cross < tol2
}

function computeBounds(moves: ToolpathMove[]): ToolpathBounds | null {
  if (moves.length === 0) return null

  let minX = moves[0].from.x
  let minY = moves[0].from.y
  let minZ = moves[0].from.z
  let maxX = minX
  let maxY = minY
  let maxZ = minZ

  for (let i = 0; i < moves.length; i += 1) {
    const { from, to } = moves[i]
    if (from.x < minX) minX = from.x
    if (from.y < minY) minY = from.y
    if (from.z < minZ) minZ = from.z
    if (from.x > maxX) maxX = from.x
    if (from.y > maxY) maxY = from.y
    if (from.z > maxZ) maxZ = from.z
    if (to.x < minX) minX = to.x
    if (to.y < minY) minY = to.y
    if (to.z < minZ) minZ = to.z
    if (to.x > maxX) maxX = to.x
    if (to.y > maxY) maxY = to.y
    if (to.z > maxZ) maxZ = to.z
  }

  return { minX, minY, minZ, maxX, maxY, maxZ }
}
