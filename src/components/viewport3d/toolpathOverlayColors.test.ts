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
import * as THREE from 'three'
import { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js'
import { LineSegments2 } from 'three/examples/jsm/lines/LineSegments2.js'
import { LineSegmentsGeometry } from 'three/examples/jsm/lines/LineSegmentsGeometry.js'
import type { BallContactTelemetry, ToolpathResult } from '../../engine/toolpaths/types'
import { THEME_PALETTES } from '../../theme/palette'
import { bestCpuMs, runPerfGate } from '../../test/cpuRatio'
import {
  ALL_TOOLPATH_INSPECTION_MODES,
  LUT_TOTAL_FLOATS,
  RAPID_SENTINEL,
  applyToolpathInspectionMode,
  availableToolpathOverlayModes,
  buildInspectionLut,
  fillIndexedSegmentColorsFromLut,
  fillMoveColorsFromLut,
  inspectionPaletteStops,
  resolveToolpathOverlayMode,
  type ToolpathOverlaySegmentMeta,
} from './toolpathOverlayColors'

function makeTelemetry(overrides: Partial<BallContactTelemetry> = {}): BallContactTelemetry {
  return {
    latitudeBins: [10, 0, 0, 0, 0, 0, 0, 0, 0],
    taperFlankDistance: 0,
    totalCutDistance: 10,
    deadTipDistanceRatio: 1,
    downhillDistanceRatio: 0,
    climbDistanceRatio: 0.5,
    conventionalDistanceRatio: 0.5,
    wearUniformityIndex: 0,
    advisories: [],
    moveContactAngles: new Uint8Array([0, 127, 254, RAPID_SENTINEL]),
    ...overrides,
  }
}

function makeToolpath(id: string, telemetry?: BallContactTelemetry): ToolpathResult {
  return {
    operationId: id,
    moves: [],
    warnings: [],
    bounds: null,
    ballContactTelemetry: telemetry,
  }
}

function testLutStopsAndRapidSentinel(): void {
  for (const themeName of ['dark', 'light'] as const) {
    const palette = THEME_PALETTES[themeName].three
    const expectedRapid = new THREE.Color(palette.toolpathRapid)

    for (const mode of ALL_TOOLPATH_INSPECTION_MODES) {
      const lut = buildInspectionLut(mode, palette)
      assert.equal(lut.length, LUT_TOTAL_FLOATS, `LUT length must be 768 for ${themeName}:${mode}`)
      assert.equal(buildInspectionLut(mode, palette), lut, 'LUT must be cached per palette and mode')

      const stops = inspectionPaletteStops(mode, palette)
      const firstStop = new THREE.Color(stops[0])
      const lastStop = new THREE.Color(stops[stops.length - 1])

      assert.ok(Math.abs(lut[0] - firstStop.r) < 1e-6)
      assert.ok(Math.abs(lut[1] - firstStop.g) < 1e-6)
      assert.ok(Math.abs(lut[2] - firstStop.b) < 1e-6)

      const endBase = (RAPID_SENTINEL - 1) * 3
      assert.ok(Math.abs(lut[endBase] - lastStop.r) < 1e-6)
      assert.ok(Math.abs(lut[endBase + 1] - lastStop.g) < 1e-6)
      assert.ok(Math.abs(lut[endBase + 2] - lastStop.b) < 1e-6)

      const rapidBase = RAPID_SENTINEL * 3
      assert.ok(Math.abs(lut[rapidBase] - expectedRapid.r) < 1e-6)
      assert.ok(Math.abs(lut[rapidBase + 1] - expectedRapid.g) < 1e-6)
      assert.ok(Math.abs(lut[rapidBase + 2] - expectedRapid.b) < 1e-6)
    }
  }
}

function testAvailableModesHidesUnpopulatedBuffers(): void {
  const plainToolpath = makeToolpath('op-plain')
  assert.deepEqual(availableToolpathOverlayModes([plainToolpath]), ['default'])

  const contactOnly = makeToolpath('op-contact', makeTelemetry())
  assert.deepEqual(availableToolpathOverlayModes([plainToolpath, contactOnly]), [
    'default',
    'contact_angle',
  ])
  assert.equal(
    resolveToolpathOverlayMode('stepover_ratio', availableToolpathOverlayModes([contactOnly])),
    'default',
    'unpopulated mode must resolve back to default',
  )

  const emptyOptionalBuffers = makeToolpath(
    'op-empty-opt',
    makeTelemetry({
      moveStepoverRatio: new Uint8Array(0),
      moveChipLoadRatio: new Uint8Array(0),
      moveRemainingStockRatio: new Uint8Array([10, 20]),
    }),
  )
  assert.deepEqual(availableToolpathOverlayModes([emptyOptionalBuffers]), [
    'default',
    'contact_angle',
    'remaining_stock',
  ])

  const allPopulated = makeToolpath(
    'op-all',
    makeTelemetry({
      moveStepoverRatio: new Uint8Array([10]),
      moveChipLoadRatio: new Uint8Array([20]),
      moveRemainingStockRatio: new Uint8Array([30]),
    }),
  )
  assert.deepEqual(availableToolpathOverlayModes([allPopulated]), [
    'default',
    ...ALL_TOOLPATH_INSPECTION_MODES,
  ])
}

function testInPlaceThreeBufferAttributeReuse(): void {
  const palette = THEME_PALETTES.dark.three
  const baseColor = palette.toolpathCut
  const segmentCount = 4

  const geometry = new LineSegmentsGeometry()
  geometry.setPositions(
    new Float32Array([
      0, 0, 0, 1, 0, 0,
      1, 0, 0, 2, 0, 0,
      2, 0, 0, 3, 0, 0,
      3, 0, 0, 4, 0, 0,
    ]),
  )
  const positionsAttr = geometry.getAttribute('instanceStart')

  const material = new LineMaterial({ color: baseColor, linewidth: 2 })
  const mesh = new LineSegments2(geometry, material)
  const meta: ToolpathOverlaySegmentMeta = {
    operationId: 'op-finish',
    layerKey: 'cuts',
    baseColor,
    segmentCount,
    moveIndices: new Uint32Array([0, 1, 2, 3]),
  }
  mesh.userData.toolpathOverlayMeta = meta

  const telemetry = makeTelemetry({
    moveContactAngles: new Uint8Array([0, 127, 254, RAPID_SENTINEL]),
    moveRemainingStockRatio: new Uint8Array([254, 127, 0, RAPID_SENTINEL]),
  })
  const toolpathsById = new Map<string, ToolpathResult>([
    ['op-finish', makeToolpath('op-finish', telemetry)],
  ])

  // Switch to contact_angle: allocates and populates instanceColorStart/End
  applyToolpathInspectionMode([mesh], toolpathsById, 'contact_angle', palette)
  assert.equal(material.vertexColors, true)
  const firstColorAttr = geometry.getAttribute('instanceColorStart') as THREE.InterleavedBufferAttribute
  assert.ok(firstColorAttr, 'instanceColorStart must be attached')
  const firstBufferArray = firstColorAttr.data.array as Float32Array
  assert.equal(firstBufferArray.length, segmentCount * 6)
  assert.equal(geometry.getAttribute('instanceStart'), positionsAttr, 'positions buffer must not be rebuilt')

  const contactLut = buildInspectionLut('contact_angle', palette)
  assert.ok(Math.abs(firstBufferArray[0] - contactLut[0]) < 1e-6)
  assert.ok(Math.abs(firstBufferArray[18] - contactLut[RAPID_SENTINEL * 3]) < 1e-6)

  // Switch to remaining_stock: MUST reuse the exact same Float32Array instance in-place
  applyToolpathInspectionMode([mesh], toolpathsById, 'remaining_stock', palette)
  const secondColorAttr = geometry.getAttribute('instanceColorStart') as THREE.InterleavedBufferAttribute
  assert.equal(
    secondColorAttr.data.array,
    firstBufferArray,
    'switching inspection mode must reuse existing color buffer in-place',
  )
  const stockLut = buildInspectionLut('remaining_stock', palette)
  assert.ok(Math.abs(firstBufferArray[0] - stockLut[254 * 3]) < 1e-6)
  assert.ok(Math.abs(firstBufferArray[12] - stockLut[0]) < 1e-6)

  // Switch back to default: restores baseColor and disables vertexColors
  applyToolpathInspectionMode([mesh], toolpathsById, 'default', palette)
  assert.equal(material.vertexColors, false)
  assert.equal(material.color.getHex(), baseColor)

  geometry.dispose()
  material.dispose()
}

function testDirectAndIndexedLutParity(): void {
  const palette = THEME_PALETTES.light.three
  const lut = buildInspectionLut('contact_angle', palette)
  const quantized = new Uint8Array([0, 64, 128, 254, RAPID_SENTINEL])
  const direct = new Float32Array(quantized.length * 6)
  const indexed = new Float32Array(quantized.length * 6)
  const indices = new Uint32Array([0, 1, 2, 3, 4])

  fillMoveColorsFromLut(quantized, lut, direct)
  fillIndexedSegmentColorsFromLut(quantized, indices, lut, indexed)
  assert.deepEqual(indexed, direct)
}

function test200kMovesThroughput(): void {
  const moveCount = 200_000
  const palette = THEME_PALETTES.dark.three
  const lut = buildInspectionLut('contact_angle', palette)
  const quantized = new Uint8Array(moveCount)
  const moveIndices = new Uint32Array(moveCount)
  for (let i = 0; i < moveCount; i += 1) {
    quantized[i] = i % 256
    moveIndices[i] = i
  }
  const outColors = new Float32Array(moveCount * 6)

  // Unconditional deterministic functional & buffer-count check
  fillIndexedSegmentColorsFromLut(quantized, moveIndices, lut, outColors)
  assert.equal(outColors.length, moveCount * 6)
  assert.ok(Math.abs(outColors[(RAPID_SENTINEL * 6)] - lut[RAPID_SENTINEL * 3]) < 1e-6)

  runPerfGate('200k-move-lut-vs-color-allocation', () => {
    const tmpColor = new THREE.Color()
    const stops = inspectionPaletteStops('contact_angle', palette).map((h) => new THREE.Color(h))

    // Warm JIT
    fillIndexedSegmentColorsFromLut(quantized, moveIndices, lut, outColors)

    const lutMs = bestCpuMs({
      reps: 5,
      run: () => {
        fillIndexedSegmentColorsFromLut(quantized, moveIndices, lut, outColors)
      },
    })

    const naiveMs = bestCpuMs({
      reps: 5,
      run: () => {
        let out = 0
        for (let i = 0; i < moveCount; i += 1) {
          const q = quantized[i]
          if (q === RAPID_SENTINEL) {
            tmpColor.setHex(palette.toolpathRapid)
          } else {
            const t = (q / 254) * (stops.length - 1)
            const idx = Math.min(stops.length - 2, Math.floor(t))
            tmpColor.copy(stops[idx]).lerp(stops[idx + 1], t - idx)
          }
          outColors[out] = tmpColor.r
          outColors[out + 1] = tmpColor.g
          outColors[out + 2] = tmpColor.b
          outColors[out + 3] = tmpColor.r
          outColors[out + 4] = tmpColor.g
          outColors[out + 5] = tmpColor.b
          out += 6
        }
      },
    })

    assert.ok(
      lutMs < naiveMs,
      `expected LUT fill (${lutMs.toFixed(2)}ms) to beat per-move lerp (${naiveMs.toFixed(2)}ms)`,
    )
  })
}

testLutStopsAndRapidSentinel()
testAvailableModesHidesUnpopulatedBuffers()
testInPlaceThreeBufferAttributeReuse()
testDirectAndIndexedLutParity()
test200kMovesThroughput()

console.log('toolpathOverlayColors.test.ts: PASS')
