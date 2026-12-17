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
  packToolpathMoves6,
  packToolpathMoves8,
  unpackToolpathMoves6,
  unpackToolpathMoves8,
} from './packedMoveBuffers'
import type { ToolpathMove } from './types'

const sampleMoves: ToolpathMove[] = [
  { kind: 'rapid', from: { x: 0, y: 0, z: 5 }, to: { x: 10, y: 20, z: 5 } },
  { kind: 'plunge', from: { x: 10, y: 20, z: 5 }, to: { x: 10, y: 20, z: -2 }, feedScale: 0 },
  { kind: 'lead_in', from: { x: 10, y: 20, z: -2 }, to: { x: 12, y: 20, z: -2 }, feedScale: 0.75, source: 'ramp' },
  { kind: 'cut', from: { x: 12, y: 20, z: -2 }, to: { x: 30, y: 40, z: -3.5 }, arcChordError: 0 },
  { kind: 'lead_out', from: { x: 30, y: 40, z: -3.5 }, to: { x: 31, y: 41, z: -3.5 }, arcChordError: 0.0125, source: 'exit' },
]

// 1. Stride-6 round-trip (without and with sourceTag)
const p6 = packToolpathMoves6(sampleMoves)
assert.equal(p6.packedKinds.length, sampleMoves.length)
assert.equal(p6.packedCoords.length, sampleMoves.length * 6)
const u6 = unpackToolpathMoves6(p6.packedKinds, p6.packedCoords)
assert.equal(u6.length, sampleMoves.length)
for (let i = 0; i < sampleMoves.length; i += 1) {
  assert.equal(u6[i].kind, sampleMoves[i].kind)
  assert.deepEqual(u6[i].from, sampleMoves[i].from)
  assert.deepEqual(u6[i].to, sampleMoves[i].to)
  assert.equal(u6[i].source, undefined)
}

const u6Tagged = unpackToolpathMoves6(p6.packedKinds, p6.packedCoords, 'peel_layer_0')
for (const m of u6Tagged) {
  assert.equal(m.source, 'peel_layer_0')
}

// 2. Stride-8 round-trip preserves feedScale=0, arcChordError=0, undefineds, and sparse moveSources
const p8 = packToolpathMoves8(sampleMoves)
assert.equal(p8.packedKinds.length, sampleMoves.length)
assert.equal(p8.packedCoords.length, sampleMoves.length * 8)
assert.deepEqual(p8.moveSources, [[2, 'ramp'], [4, 'exit']])
const u8 = unpackToolpathMoves8(p8.packedKinds, p8.packedCoords, p8.moveSources)
assert.deepEqual(u8, sampleMoves)

// 3. Empty array round-trip
const empty6 = packToolpathMoves6([])
assert.deepEqual(unpackToolpathMoves6(empty6.packedKinds, empty6.packedCoords), [])
const empty8 = packToolpathMoves8([])
assert.equal(empty8.moveSources, undefined)
assert.deepEqual(unpackToolpathMoves8(empty8.packedKinds, empty8.packedCoords, empty8.moveSources), [])

console.log('packedMoveBuffers.test.ts: PASS')
