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

// `offsetPathsWithCurves` hooks private ClipperOffset internals. Its guards
// skip the hooks silently, so a clipper-lib change would drop every offset
// chord's evidence and quietly turn offset arcs back into G1 moves. These
// checks fail loudly instead (#1253 review).

import assert from 'node:assert/strict'
import ClipperLib from 'clipper-lib'
import { circleProfile, rectProfile } from '../../types/project'
import type { Point } from '../../types/project'
import { initClipper2Wasm, setClipper2WasmDisabledForTest } from '../clipper2Wasm'
import { createCurveClipper, curveChordError, offsetPathsWithCurves } from './curveChordEvidence'
import { DEFAULT_CLIPPER_SCALE, flattenProfile, fromClipperPath, toClipperPath } from './geometry'

const prototype = ClipperLib.ClipperOffset.prototype as unknown as Record<string, unknown>
for (const method of ['OffsetPoint', 'DoRound']) {
  assert.equal(typeof prototype[method], 'function', `ClipperOffset.${method} is gone; update offsetPathsWithCurves`)
}
const instance = new ClipperLib.ClipperOffset() as unknown as Record<string, unknown>
for (const field of ['m_srcPoly', 'm_destPoly', 'm_normals']) {
  assert(Array.isArray(instance[field]), `ClipperOffset.${field} is gone; update offsetPathsWithCurves`)
}
assert.equal(typeof instance.m_delta, 'number', 'ClipperOffset.m_delta is gone; update offsetPathsWithCurves')

function evidenced(points: Point[]): Array<{ from: Point; to: Point; error: number }> {
  const chords = []
  for (let i = 0; i < points.length; i++) {
    const from = points[i], to = points[(i + 1) % points.length]
    const error = curveChordError(from, to)
    if (error !== undefined) chords.push({ from, to, error })
  }
  return chords
}

function offset(points: Point[], delta: number, joinType: number, useClipper2Wasm = true): Point[] {
  const paths = offsetPathsWithCurves([toClipperPath(points)], delta * DEFAULT_CLIPPER_SCALE, joinType,
    0.01 * DEFAULT_CLIPPER_SCALE, useClipper2Wasm ? { useClipper2Wasm: true } : undefined)
  assert.equal(paths.length, 1)
  return fromClipperPath(paths[0])
}

async function runSuite(): Promise<void> {
  const wasmReady = await initClipper2Wasm()
  assert(wasmReady, 'Clipper2 WASM should initialize in Node')

  for (const disabled of [false, true]) {
    setClipper2WasmDisabledForTest(disabled)

    // DoRound: an outward round offset of a square records its four corner joins.
    const square = flattenProfile(rectProfile(0, 0, 40, 40)).points
    assert.equal(evidenced(square).length, 0, 'an authored square has no curve evidence')
    const rounded = offset(square, 3, ClipperLib.JoinType.jtRound)
    const joins = evidenced(rounded)
    assert(joins.length >= 8, `round joins must carry evidence (got ${joins.length} chords, disabled=${disabled})`)
    for (const { from, to } of joins) {
      const inside = (p: Point): boolean => p.x > 0 && p.x < 40 && p.y > 0 && p.y < 40
      assert(!inside(from) && !inside(to), 'join chords lie outside the square')
    }
    const straightSides = rounded.length - joins.length
    assert(straightSides >= 4, 'the shifted straight sides must stay unevidenced')

    // OffsetPoint: an inward offset of a sampled circle keeps its source chords.
    const circle = flattenProfile(circleProfile(0, 0, 20)).points
    assert.equal(evidenced(circle).length, circle.length)
    for (const joinType of [ClipperLib.JoinType.jtRound, ClipperLib.JoinType.jtMiter]) {
      const inner = offset(circle, -2, joinType)
      const chords = evidenced(inner)
      assert(chords.length >= inner.length * 0.9,
        `shifted circle chords must carry evidence (${chords.length} of ${inner.length}, join ${joinType}, disabled=${disabled})`)
    }

    // createCurveClipper with useClipper2Wasm: true keeps circle chord evidence across booleans.
    const hole = flattenProfile(circleProfile(0, 0, 8)).points
    const clipper = createCurveClipper({ useClipper2Wasm: true })
    clipper.AddPaths([toClipperPath(circle)], ClipperLib.PolyType.ptSubject, true)
    clipper.AddPaths([toClipperPath(hole)], ClipperLib.PolyType.ptClip, true)
    const clipped = new ClipperLib.Paths()
    assert(clipper.Execute(
      ClipperLib.ClipType.ctDifference,
      clipped,
      ClipperLib.PolyFillType.pftNonZero,
      ClipperLib.PolyFillType.pftNonZero,
    ))
    assert.equal(clipped.length, 2, `difference with circle hole emits 2 contours (disabled=${disabled})`)
    for (const path of clipped as Array<Array<{ X: number; Y: number }>>) {
      const pts = fromClipperPath(path)
      const chords = evidenced(pts)
      assert(chords.length >= pts.length * 0.9,
        `boolean circle contour must retain curve chords (${chords.length} of ${pts.length}, disabled=${disabled})`)
    }
  }
  setClipper2WasmDisabledForTest(false)

  // Default (omitted useClipper2Wasm) stays on JS clipper-lib regardless of WASM readiness.
  const defaultSquare = flattenProfile(rectProfile(0, 0, 40, 40)).points
  const defaultRounded = offset(defaultSquare, 3, ClipperLib.JoinType.jtRound, false)
  assert(evidenced(defaultRounded).length >= 8, 'default JS offset path preserves round-join chords')
}

await runSuite()

console.log('Offset hooks record round joins and shifted curve chords: PASSED')
