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

import * as THREE from 'three'
import type { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js'
import { LineSegments2 } from 'three/examples/jsm/lines/LineSegments2.js'
import type { LineSegmentsGeometry } from 'three/examples/jsm/lines/LineSegmentsGeometry.js'
import type { BallContactTelemetry, ToolpathResult } from '../../engine/toolpaths/types'
import type { ThreeThemePalette } from '../../theme/palette'
import type { ToolpathOverlayLayerKey } from './toolpathOverlay'

/** Quantized sentinel value reserved for rapid / non-contact moves (entry 255 in the LUT). */
export const RAPID_SENTINEL = 255
export const LUT_ENTRY_COUNT = 256
export const LUT_FLOAT_STRIDE = 3
export const LUT_TOTAL_FLOATS = LUT_ENTRY_COUNT * LUT_FLOAT_STRIDE

export type ToolpathOverlayColorMode =
  | 'default'
  | 'contact_angle'
  | 'stepover_ratio'
  | 'chip_load'
  | 'remaining_stock'

export type ToolpathInspectionMode = Exclude<ToolpathOverlayColorMode, 'default'>

export const ALL_TOOLPATH_INSPECTION_MODES: readonly ToolpathInspectionMode[] = [
  'contact_angle',
  'stepover_ratio',
  'chip_load',
  'remaining_stock',
]

export interface ToolpathOverlaySegmentMeta {
  readonly operationId: string
  readonly layerKey: ToolpathOverlayLayerKey
  readonly baseColor: number
  readonly segmentCount: number
  readonly moveIndices: Uint32Array
}

export function getTelemetryBuffer(
  telemetry: BallContactTelemetry | undefined,
  mode: ToolpathInspectionMode,
): Uint8Array | null {
  if (!telemetry) return null
  let buffer: Uint8Array | undefined
  switch (mode) {
    case 'contact_angle':
      buffer = telemetry.moveContactAngles
      break
    case 'stepover_ratio':
      buffer = telemetry.moveStepoverRatio
      break
    case 'chip_load':
      buffer = telemetry.moveChipLoadRatio
      break
    case 'remaining_stock':
      buffer = telemetry.moveRemainingStockRatio
      break
  }
  return buffer && buffer.length > 0 ? buffer : null
}

/**
 * Returns the color modes available across the currently visible toolpaths.
 * `'default'` is always present; inspection modes appear only when at least one
 * toolpath carries a populated quantized buffer for that mode.
 */
export function availableToolpathOverlayModes(
  toolpaths: readonly ToolpathResult[],
): ToolpathOverlayColorMode[] {
  const modes: ToolpathOverlayColorMode[] = ['default']
  for (const mode of ALL_TOOLPATH_INSPECTION_MODES) {
    if (toolpaths.some((toolpath) => getTelemetryBuffer(toolpath.ballContactTelemetry, mode) !== null)) {
      modes.push(mode)
    }
  }
  return modes
}

export function resolveToolpathOverlayMode(
  requested: ToolpathOverlayColorMode,
  available: readonly ToolpathOverlayColorMode[],
): ToolpathOverlayColorMode {
  return available.includes(requested) ? requested : 'default'
}

export function inspectionPaletteStops(
  mode: ToolpathInspectionMode,
  palette: ThreeThemePalette,
): readonly number[] {
  switch (mode) {
    case 'contact_angle':
      return [
        palette.verifyGouge,
        palette.verifyUnintendedLeftover,
        palette.originAxisY,
        palette.verifyIntendedLeftover,
      ]
    case 'stepover_ratio':
      return [
        palette.originAxisY,
        palette.verifyUnintendedLeftover,
        palette.verifyGouge,
      ]
    case 'chip_load':
      return [
        palette.verifyIntendedLeftover,
        palette.originAxisY,
        palette.verifyUnintendedLeftover,
        palette.verifyGouge,
      ]
    case 'remaining_stock':
      return [
        palette.originAxisY,
        palette.verifyUnintendedLeftover,
        palette.verifyGouge,
      ]
  }
}

export function threeHexToCssRgb(hex: number): string {
  const r = (hex >>> 16) & 255
  const g = (hex >>> 8) & 255
  const b = hex & 255
  return `rgb(${r}, ${g}, ${b})`
}

const lutCache = new WeakMap<ThreeThemePalette, Partial<Record<ToolpathInspectionMode, Float32Array>>>()

/**
 * Builds (and caches per palette + mode) a 256-entry linear RGB lookup table
 * (`Float32Array` of 768 floats). Entries 0..254 interpolate across the
 * mode's theme palette stops; entry 255 (`RAPID_SENTINEL`) maps to `toolpathRapid`.
 */
export function buildInspectionLut(
  mode: ToolpathInspectionMode,
  palette: ThreeThemePalette,
): Float32Array {
  let byMode = lutCache.get(palette)
  const cached = byMode?.[mode]
  if (cached) return cached

  const stopHexes = inspectionPaletteStops(mode, palette)
  const stopColors = stopHexes.map((hex) => new THREE.Color(hex))
  const lut = new Float32Array(LUT_TOTAL_FLOATS)
  const spanCount = Math.max(1, stopColors.length - 1)

  for (let entry = 0; entry < RAPID_SENTINEL; entry += 1) {
    const normalized = entry / (RAPID_SENTINEL - 1)
    const scaled = normalized * spanCount
    const idx = Math.min(spanCount - 1, Math.floor(scaled))
    const frac = scaled - idx
    const a = stopColors[idx]
    const b = stopColors[idx + 1] ?? a
    const base = entry * LUT_FLOAT_STRIDE
    lut[base] = a.r + (b.r - a.r) * frac
    lut[base + 1] = a.g + (b.g - a.g) * frac
    lut[base + 2] = a.b + (b.b - a.b) * frac
  }

  const rapidColor = new THREE.Color(palette.toolpathRapid)
  const rapidBase = RAPID_SENTINEL * LUT_FLOAT_STRIDE
  lut[rapidBase] = rapidColor.r
  lut[rapidBase + 1] = rapidColor.g
  lut[rapidBase + 2] = rapidColor.b

  if (!byMode) {
    byMode = {}
    lutCache.set(palette, byMode)
  }
  byMode[mode] = lut
  return lut
}

/**
 * Fills a contiguous `LineSegmentsGeometry` interleaved RGB color buffer
 * (`segmentCount * 6` floats: start RGB + end RGB per segment) directly from
 * a quantized 0..255 buffer using the 256-entry RGB LUT.
 */
export function fillMoveColorsFromLut(
  quantized: Uint8Array,
  lutRgb: Float32Array,
  outColors: Float32Array,
  segmentCount = quantized.length,
): void {
  let outOffset = 0
  for (let i = 0; i < segmentCount; i += 1) {
    const lutOffset = quantized[i] * LUT_FLOAT_STRIDE
    const r = lutRgb[lutOffset]
    const g = lutRgb[lutOffset + 1]
    const b = lutRgb[lutOffset + 2]
    outColors[outOffset] = r
    outColors[outOffset + 1] = g
    outColors[outOffset + 2] = b
    outColors[outOffset + 3] = r
    outColors[outOffset + 4] = g
    outColors[outOffset + 5] = b
    outOffset += 6
  }
}

/**
 * Fills a chunk's interleaved RGB color buffer (`moveIndices.length * 6` floats)
 * via an indirection table from drawn segment index to generated move index.
 */
export function fillIndexedSegmentColorsFromLut(
  quantized: Uint8Array,
  moveIndices: Uint32Array,
  lutRgb: Float32Array,
  outColors: Float32Array,
): void {
  const count = moveIndices.length
  const qLen = quantized.length
  let outOffset = 0
  for (let i = 0; i < count; i += 1) {
    const moveIndex = moveIndices[i]
    const q = moveIndex < qLen ? quantized[moveIndex] : RAPID_SENTINEL
    const lutOffset = q * LUT_FLOAT_STRIDE
    const r = lutRgb[lutOffset]
    const g = lutRgb[lutOffset + 1]
    const b = lutRgb[lutOffset + 2]
    outColors[outOffset] = r
    outColors[outOffset + 1] = g
    outColors[outOffset + 2] = b
    outColors[outOffset + 3] = r
    outColors[outOffset + 4] = g
    outColors[outOffset + 5] = b
    outOffset += 6
  }
}

/**
 * Updates `LineSegments2` toolpath overlay objects in-place for the requested
 * inspection mode without rebuilding geometry or positions.
 */
export function applyToolpathInspectionMode(
  objects: readonly THREE.Object3D[],
  toolpathsById: ReadonlyMap<string, ToolpathResult>,
  mode: ToolpathOverlayColorMode,
  palette: ThreeThemePalette,
): void {
  const lut = mode === 'default' ? null : buildInspectionLut(mode, palette)

  for (const object of objects) {
    if (!(object instanceof LineSegments2)) continue
    const meta = object.userData.toolpathOverlayMeta as ToolpathOverlaySegmentMeta | undefined
    if (!meta) continue

    const material = object.material as LineMaterial
    const buffer =
      mode === 'default'
        ? null
        : getTelemetryBuffer(toolpathsById.get(meta.operationId)?.ballContactTelemetry, mode)

    if (buffer === null || lut === null) {
      if (material.vertexColors) {
        material.vertexColors = false
        material.color.setHex(meta.baseColor)
        material.needsUpdate = true
      } else if (material.color.getHex() !== meta.baseColor) {
        material.color.setHex(meta.baseColor)
      }
      continue
    }

    const geometry = object.geometry as LineSegmentsGeometry
    const requiredLength = meta.segmentCount * 6
    const existingAttr = geometry.getAttribute('instanceColorStart')

    if (
      existingAttr instanceof THREE.InterleavedBufferAttribute &&
      existingAttr.data instanceof THREE.InstancedInterleavedBuffer &&
      existingAttr.data.array instanceof Float32Array &&
      existingAttr.data.array.length === requiredLength
    ) {
      fillIndexedSegmentColorsFromLut(buffer, meta.moveIndices, lut, existingAttr.data.array)
      existingAttr.data.needsUpdate = true
    } else {
      const colors = new Float32Array(requiredLength)
      fillIndexedSegmentColorsFromLut(buffer, meta.moveIndices, lut, colors)
      geometry.setColors(colors)
    }

    if (!material.vertexColors) {
      material.vertexColors = true
      material.color.setRGB(1, 1, 1)
      material.needsUpdate = true
    }
  }
}
