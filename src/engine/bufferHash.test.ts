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

import assert from 'node:assert/strict'
import {
  createHash64,
  exactTypedViewSignature,
  formatHash64,
  mixFloat64Hash,
  mixTypedViewHash,
  mixU32Hash,
} from './bufferHash'

// 1. Empty view returns '0'
assert.equal(exactTypedViewSignature(new Uint8Array(0)), '0')
assert.equal(exactTypedViewSignature(new Float32Array(0)), '0')

// 2. Alignment invariance: byteOffset % 4 in {0, 1, 2, 3} must yield identical signatures
for (const len of [1, 2, 3, 4, 5, 6, 7, 8, 13, 64, 65]) {
  const payload = new Uint8Array(len)
  for (let i = 0; i < len; i += 1) {
    payload[i] = (i * 37 + 19) & 0xff
  }
  const expected = exactTypedViewSignature(payload)
  for (const offset of [0, 1, 2, 3]) {
    const backing = new Uint8Array(len + 8)
    backing.fill(0xaa)
    backing.set(payload, offset)
    const slice = backing.subarray(offset, offset + len)
    assert.equal(
      exactTypedViewSignature(slice),
      expected,
      `alignment mismatch for len=${len}, offset=${offset}`,
    )
    const dv = new DataView(backing.buffer, offset, len)
    assert.equal(
      exactTypedViewSignature(dv),
      expected,
      `DataView alignment mismatch for len=${len}, offset=${offset}`,
    )
  }
}

// 3. Single-bit flip sensitivity across head, middle, and odd tail bytes
const baseBytes = new Uint8Array(19)
for (let i = 0; i < baseBytes.length; i += 1) baseBytes[i] = i + 1
const baseSig = exactTypedViewSignature(baseBytes)
for (const idx of [0, 3, 4, 15, 16, 17, 18]) {
  const mutated = baseBytes.slice()
  mutated[idx] ^= 0x01
  assert.notEqual(
    exactTypedViewSignature(mutated),
    baseSig,
    `single-bit flip at byte ${idx} must change signature`,
  )
}

// 4. Float32Array and Uint32Array views over same bytes match
const f32 = new Float32Array([0, -0, 1.5, -42.25, 1e-6])
const u8OfF32 = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength)
assert.equal(exactTypedViewSignature(f32), exactTypedViewSignature(u8OfF32))

// 5. Incremental hash state helpers (mixU32Hash, mixFloat64Hash, mixTypedViewHash)
const s1 = createHash64()
mixU32Hash(s1, 42, 1)
mixFloat64Hash(s1, 3.141592653589793)
mixTypedViewHash(s1, f32)

const s2 = createHash64()
mixU32Hash(s2, 42, 1)
mixFloat64Hash(s2, 3.141592653589793)
mixTypedViewHash(s2, u8OfF32)
assert.equal(formatHash64(s1), formatHash64(s2))

const s3 = createHash64()
mixU32Hash(s3, 42, 2)
mixFloat64Hash(s3, 3.141592653589793)
mixTypedViewHash(s3, f32)
assert.notEqual(formatHash64(s1), formatHash64(s3))

console.log('bufferHash.test.ts: PASS')
