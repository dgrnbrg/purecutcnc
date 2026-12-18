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

export interface Hash64State {
  h1: number
  h2: number
}

const FNV_PRIME_1 = 0x01000193
const FNV_PRIME_2 = 0x85ebca6b
const F64_SCRATCH = new Float64Array(1)
const U32_SCRATCH = new Uint32Array(F64_SCRATCH.buffer)

export function createHash64(seed1 = 0x811c9dc5, seed2 = 0x9e3779b9): Hash64State {
  return { h1: seed1 | 0, h2: seed2 | 0 }
}

export function mixU32Hash(state: Hash64State, word: number, salt = 0): void {
  state.h1 = Math.imul(state.h1 ^ (word | 0), FNV_PRIME_1)
  state.h2 = Math.imul(state.h2 ^ ((word + salt) | 0), FNV_PRIME_2)
}

export function mixFloat64Hash(state: Hash64State, value: number): void {
  F64_SCRATCH[0] = value
  state.h1 = Math.imul(state.h1 ^ U32_SCRATCH[0], FNV_PRIME_1)
  state.h2 = Math.imul(state.h2 ^ U32_SCRATCH[1], FNV_PRIME_2)
}

/**
 * Exact full-buffer 64-bit dual-FNV-1a mix over every byte of an `ArrayBufferView`.
 * Uses aligned `Uint32Array` loads when `byteOffset` is 4-byte aligned, and packs
 * identical little-endian 32-bit words when unaligned so byte-identical views
 * always produce the exact same hash regardless of `byteOffset % 4`.
 */
export function mixTypedViewHash(state: Hash64State, view: ArrayBufferView): void {
  const byteLen = view.byteLength
  let h1 = state.h1
  let h2 = state.h2
  const wordLen = byteLen >>> 2
  const tailStart = wordLen << 2
  if ((view.byteOffset & 3) === 0) {
    if (wordLen > 0) {
      const words = new Uint32Array(view.buffer, view.byteOffset, wordLen)
      for (let i = 0; i < wordLen; i += 1) {
        const w = words[i]
        h1 = Math.imul(h1 ^ w, FNV_PRIME_1)
        h2 = Math.imul(h2 ^ (w + i), FNV_PRIME_2)
      }
    }
    if (tailStart < byteLen) {
      const tail = new Uint8Array(view.buffer, view.byteOffset + tailStart, byteLen - tailStart)
      for (let i = 0; i < tail.length; i += 1) {
        const b = tail[i]
        h1 = Math.imul(h1 ^ b, FNV_PRIME_1)
        h2 = Math.imul(h2 ^ (b + tailStart + i), FNV_PRIME_2)
      }
    }
  } else {
    const bytes = new Uint8Array(view.buffer, view.byteOffset, byteLen)
    for (let i = 0; i < wordLen; i += 1) {
      const o = i << 2
      const w = (bytes[o] | (bytes[o + 1] << 8) | (bytes[o + 2] << 16) | (bytes[o + 3] << 24)) >>> 0
      h1 = Math.imul(h1 ^ w, FNV_PRIME_1)
      h2 = Math.imul(h2 ^ (w + i), FNV_PRIME_2)
    }
    for (let i = tailStart; i < byteLen; i += 1) {
      const b = bytes[i]
      h1 = Math.imul(h1 ^ b, FNV_PRIME_1)
      h2 = Math.imul(h2 ^ (b + i), FNV_PRIME_2)
    }
  }
  state.h1 = h1
  state.h2 = h2
}

export function formatHash64(state: Hash64State): string {
  return `${(state.h1 >>> 0).toString(16)}-${(state.h2 >>> 0).toString(16)}`
}

/**
 * Exact, deterministic full-buffer signature for any TypedArray or DataView.
 */
export function exactTypedViewSignature(view: ArrayBufferView): string {
  const byteLen = view.byteLength
  if (byteLen === 0) return '0'
  const state = createHash64(0x811c9dc5 ^ byteLen, 0x9e3779b9 ^ byteLen)
  mixTypedViewHash(state, view)
  return `${byteLen}:${formatHash64(state)}`
}
