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

import type { ToolpathMove, ToolpathMoveKind } from './types'

const PACKED_MOVE_KINDS: readonly ToolpathMoveKind[] = ['rapid', 'plunge', 'cut', 'lead_in', 'lead_out']

function moveKindToCode(kind: ToolpathMoveKind): number {
  switch (kind) {
    case 'rapid': return 0
    case 'plunge': return 1
    case 'cut': return 2
    case 'lead_in': return 3
    case 'lead_out': return 4
  }
}

export interface PackedToolpathMoves {
  readonly packedKinds: Uint8Array
  readonly packedCoords: Float64Array
  readonly moveSources?: Array<readonly [number, string]>
}

function writePackedMoveCoords6(
  out: Float64Array,
  slot: number,
  m: ToolpathMove,
): void {
  const off = slot * 6
  out[off] = m.from.x
  out[off + 1] = m.from.y
  out[off + 2] = m.from.z
  out[off + 3] = m.to.x
  out[off + 4] = m.to.y
  out[off + 5] = m.to.z
}

/**
 * Pack `ToolpathMove[]` (or `[startIndex, endIndex)` slice) into compact stride-6
 * `(from.xyz, to.xyz)` buffers for worker transfer when moves carry no per-move
 * feedScale/arcChordError.
 */
export function packToolpathMoves6(
  moves: readonly ToolpathMove[],
  startIndex = 0,
  endIndex = moves.length,
): {
  readonly packedKinds: Uint8Array
  readonly packedCoords: Float64Array
} {
  const n = Math.max(0, endIndex - startIndex)
  const packedKinds = new Uint8Array(n)
  const packedCoords = new Float64Array(n * 6)
  for (let i = 0; i < n; i += 1) {
    const m = moves[startIndex + i]
    packedKinds[i] = moveKindToCode(m.kind)
    writePackedMoveCoords6(packedCoords, i, m)
  }
  return { packedKinds, packedCoords }
}

/**
 * Pack stride-6 `(from.xyz, to.xyz)` coordinates for selected indices in `moves`.
 */
export function packToolpathCoords6(
  moves: readonly ToolpathMove[],
  indices: readonly number[],
): Float64Array {
  const coords = new Float64Array(indices.length * 6)
  for (let k = 0; k < indices.length; k += 1) {
    writePackedMoveCoords6(coords, k, moves[indices[k]])
  }
  return coords
}

/**
 * Unpack stride-6 `(from.xyz, to.xyz)` buffers back into `ToolpathMove[]`.
 */
export function unpackToolpathMoves6(
  packedKinds: Uint8Array,
  packedCoords: Float64Array,
  sourceTag?: string,
): ToolpathMove[] {
  const n = packedKinds.length
  const moves = new Array<ToolpathMove>(n)
  for (let i = 0; i < n; i += 1) {
    const kind = PACKED_MOVE_KINDS[packedKinds[i]] ?? 'cut'
    const off = i * 6
    const from = { x: packedCoords[off], y: packedCoords[off + 1], z: packedCoords[off + 2] }
    const to = { x: packedCoords[off + 3], y: packedCoords[off + 4], z: packedCoords[off + 5] }
    moves[i] = sourceTag ? { kind, from, to, source: sourceTag } : { kind, from, to }
  }
  return moves
}

/**
 * Pack `ToolpathMove[]` into stride-8 `(from.xyz, to.xyz, feedScale, arcChordError)`
 * buffers plus sparse `(index, source)` tags for roughing worker transfers.
 */
export function packToolpathMoves8(moves: readonly ToolpathMove[]): PackedToolpathMoves {
  const n = moves.length
  const packedKinds = new Uint8Array(n)
  const packedCoords = new Float64Array(n * 8)
  let moveSources: Array<readonly [number, string]> | undefined
  for (let i = 0; i < n; i += 1) {
    const m = moves[i]
    packedKinds[i] = moveKindToCode(m.kind)
    const off = i * 8
    packedCoords[off] = m.from.x
    packedCoords[off + 1] = m.from.y
    packedCoords[off + 2] = m.from.z
    packedCoords[off + 3] = m.to.x
    packedCoords[off + 4] = m.to.y
    packedCoords[off + 5] = m.to.z
    packedCoords[off + 6] = m.feedScale !== undefined ? m.feedScale : -1
    packedCoords[off + 7] = m.arcChordError !== undefined ? m.arcChordError : -1
    if (m.source !== undefined) {
      if (!moveSources) moveSources = []
      moveSources.push([i, m.source])
    }
  }
  return {
    packedKinds,
    packedCoords,
    ...(moveSources ? { moveSources } : {}),
  }
}

/**
 * Unpack stride-8 buffers back into `ToolpathMove[]`.
 */
export function unpackToolpathMoves8(
  packedKinds: Uint8Array,
  packedCoords: Float64Array,
  moveSources?: ReadonlyArray<readonly [number, string]>,
): ToolpathMove[] {
  const n = packedKinds.length
  const moves = new Array<ToolpathMove>(n)
  for (let i = 0; i < n; i += 1) {
    const off = i * 8
    const feedScale = packedCoords[off + 6]
    const arcChordError = packedCoords[off + 7]
    const move: ToolpathMove = {
      kind: PACKED_MOVE_KINDS[packedKinds[i]] ?? 'cut',
      from: { x: packedCoords[off], y: packedCoords[off + 1], z: packedCoords[off + 2] },
      to: { x: packedCoords[off + 3], y: packedCoords[off + 4], z: packedCoords[off + 5] },
    }
    if (feedScale >= 0) move.feedScale = feedScale
    if (arcChordError >= 0) move.arcChordError = arcChordError
    moves[i] = move
  }
  if (moveSources) {
    for (let s = 0; s < moveSources.length; s += 1) {
      const [idx, src] = moveSources[s]
      if (idx >= 0 && idx < n) moves[idx].source = src
    }
  }
  return moves
}
