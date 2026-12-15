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

import type { Point } from '../../types/project'
import {
  buildExpandedTabFootprints,
  safeSubtractBottomZAtPoint,
  tabTopZAtPoint,
  unionClipperPaths,
} from './modelProtection'
import {
  buildRetainedMaterialCheck,
  type RetainedMaterial,
  type RetainedMaterialBand,
  type RetainedMaterialCheck,
} from './retainedMaterial'
import type { ClipperPath, NormalizedTool } from './types'

export type ExpandedTabFootprint = ReturnType<typeof buildExpandedTabFootprints>[number]

export interface RelatedSubtractFloorSpan {
  readonly paths: ClipperPath[]
  readonly bottomZ: number
  readonly clearancePaths?: ClipperPath[]
}

export interface SurfaceFloorConstraintContext {
  readonly stockFloor: number
  readonly effectiveBottom: number
  readonly tabFootprints: readonly ExpandedTabFootprint[]
  readonly relatedSubtracts: readonly RelatedSubtractFloorSpan[]
}

const UNMACHINABLE_SURFACE_EPSILON = 1e-6
const RETAINED_BAND_Z_EPSILON = 1e-9

export interface SurfaceFloorPredicates {
  readonly subtractFloorAtPoint: (point: Point) => number
  readonly minCutZAtPoint: (point: Point) => number
  readonly hasMachinableSurface: (point: Point, liftedSurfaceZ: number) => boolean
}

export function buildSurfaceFloorPredicates(ctx: SurfaceFloorConstraintContext): SurfaceFloorPredicates {
  const tabs = ctx.tabFootprints as ExpandedTabFootprint[]
  const subtracts = ctx.relatedSubtracts as Array<{
    paths: ClipperPath[]
    bottomZ: number
    clearancePaths?: ClipperPath[]
  }>
  const subtractFloorAtPoint = (point: Point): number =>
    Math.max(ctx.stockFloor, safeSubtractBottomZAtPoint(subtracts, point) ?? ctx.effectiveBottom)
  const minCutZAtPoint = (point: Point): number => {
    const floor = subtractFloorAtPoint(point)
    const tabTop = tabTopZAtPoint(tabs, point)
    return tabTop !== null ? Math.max(floor, tabTop) : floor
  }
  const hasMachinableSurface = (point: Point, liftedSurfaceZ: number): boolean =>
    tabTopZAtPoint(tabs, point) !== null
    || liftedSurfaceZ >= subtractFloorAtPoint(point) - UNMACHINABLE_SURFACE_EPSILON
  return { subtractFloorAtPoint, minCutZAtPoint, hasMachinableSurface }
}

export function reconstructRetainedMaterial(
  bands: readonly RetainedMaterialBand[] | null | undefined,
): RetainedMaterial | null {
  if (!bands || bands.length === 0) return null
  const mutableBands = bands.map((band) => ({
    bottomZ: band.bottomZ,
    topZ: band.topZ,
    paths: band.paths,
  }))
  const byTop = [...mutableBands].sort((a, b) => b.topZ - a.topZ)
  const above: ClipperPath[][] = []
  let accumulated: ClipperPath[] = []
  for (const band of byTop) {
    accumulated = unionClipperPaths([...accumulated, ...band.paths])
    above.push(accumulated)
  }
  return {
    bands: mutableBands,
    footprintAbove(z: number): ClipperPath[] {
      let count = 0
      while (count < byTop.length && byTop[count].topZ > z + RETAINED_BAND_Z_EPSILON) count += 1
      return count === 0 ? [] : above[count - 1]
    },
  }
}

export function reconstructRetainedMaterialCheck(
  bands: readonly RetainedMaterialBand[] | null | undefined,
  tool: NormalizedTool,
  axialLeave: number,
): RetainedMaterialCheck | null {
  const material = reconstructRetainedMaterial(bands)
  return material ? buildRetainedMaterialCheck(material, tool, axialLeave) : null
}
