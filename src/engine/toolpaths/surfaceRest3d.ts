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

import { effectiveToolTipRadius } from '../../taperedBallGeometry'
import type { Operation, Point } from '../../types/project'
import type { Units } from '../../utils/units'
import type { HeightMap } from './finishSurfaceParallel'
import { DEFAULT_CLIPPER_SCALE, fromClipperPath } from './geometry'
import { intersectClipperPaths, unionClipperPaths } from './modelProtection'
import { finishScallopSpacing, spacingToScallopHeight } from './scallopHeight'
import type { SurfaceInProcessStockMap } from './surfaceStockMap'
import { planSurfaceRest3dPeel, type SurfaceRest3dPeelPlan } from './surfaceRest3dPeel'
import type { ClipperPath, NormalizedTool } from './types'

export interface SurfaceRest3DPlan {
  readonly restRegions: Point[][]
  readonly maxResidualDepth: number
  readonly peelPassCount: number
  readonly autoBlendOverlap: number
}

export interface SurfaceRest3DPlanWithPaths extends SurfaceRest3DPlan {
  readonly restClipperPaths: ClipperPath[]
  readonly peelPlan?: SurfaceRest3dPeelPlan
}

export interface AutoBlendOverlapParams {
  readonly prevTipRadius: number
  readonly detailTipRadius: number
  readonly detailMaxStepover: number
  readonly effectiveScallopHeight: number
  readonly cellSize: number
  readonly units: Units
}

export interface AutoBlendOverlapMetrics {
  readonly restMinResidual: number
  readonly wedgeWidth: number
  readonly autoBlendOverlap: number
}

export interface PlanSurfaceRest3DParams {
  readonly heightMap: HeightMap
  readonly stockMap: SurfaceInProcessStockMap
  readonly detailTool: NormalizedTool
  readonly prevToolTipRadius: number
  readonly operation: Operation
  readonly units: Units
  readonly machinableDomain: ClipperPath[]
  readonly finalCutZAt: (x: number, y: number) => number
  readonly prevOperation?: Operation
  readonly prevTool?: NormalizedTool
  readonly effectiveScallopHeight?: number
  readonly minCutZAtPoint?: (point: Point) => number
}

const MIN_RESIDUAL_MM = 0.05

export function operationEffectiveScallopHeight(
  operation: Pick<Operation, 'stepover' | 'finishScallopHeight'>,
  tool: NormalizedTool,
): number {
  if (tool.type !== 'ball_endmill' && tool.type !== 'tapered_ball_endmill') return 0
  const tipRadius = effectiveToolTipRadius(tool)
  if (!(tipRadius > 0)) return 0
  if (operation.finishScallopHeight !== undefined && operation.finishScallopHeight > 0) {
    return operation.finishScallopHeight
  }
  return spacingToScallopHeight(tipRadius, Math.max(0, operation.stepover) * tipRadius * 2) ?? 0
}

export function computeAutoBlendOverlap(params: AutoBlendOverlapParams): AutoBlendOverlapMetrics {
  const {
    prevTipRadius,
    detailTipRadius,
    detailMaxStepover,
    effectiveScallopHeight,
    cellSize,
    units,
  } = params
  const minFloor = units === 'inch' ? MIN_RESIDUAL_MM / 25.4 : MIN_RESIDUAL_MM
  const restMinResidual = Math.max(2 * Math.max(0, effectiveScallopHeight), minFloor)
  const wedgeWidth = Math.sqrt(Math.max(0, 2 * Math.max(0, prevTipRadius) * restMinResidual))
  const rawOverlap = Math.max(1.5 * detailTipRadius, 2.0 * detailMaxStepover, 0.5 * wedgeWidth)
  const minOverlap = 2.0 * cellSize
  const autoBlendOverlap = Math.min(prevTipRadius, Math.max(minOverlap, rawOverlap))
  return { restMinResidual, wedgeWidth, autoBlendOverlap }
}

function rowIntersections(paths: ClipperPath[], y: number): number[] {
  const intersections: number[] = []
  const scaledY = y * DEFAULT_CLIPPER_SCALE
  for (const path of paths) {
    for (let index = 0; index < path.length; index += 1) {
      const a = path[index]
      const b = path[(index + 1) % path.length]
      if (a.Y === b.Y) continue
      const crosses = (a.Y <= scaledY && b.Y > scaledY) || (b.Y <= scaledY && a.Y > scaledY)
      if (!crosses) continue
      const t = (scaledY - a.Y) / (b.Y - a.Y)
      intersections.push((a.X + (b.X - a.X) * t) / DEFAULT_CLIPPER_SCALE)
    }
  }
  return intersections.sort((left, right) => left - right)
}

function markDomainMask(
  mask: Uint8Array,
  width: number,
  height: number,
  originX: number,
  originY: number,
  cellSize: number,
  domain: ClipperPath[],
): void {
  for (let row = 0; row < height; row += 1) {
    const y = originY + (row + 0.5) * cellSize
    const intersections = rowIntersections(domain, y)
    const rowBase = row * width
    for (let index = 0; index + 1 < intersections.length; index += 2) {
      const first = Math.max(0, Math.ceil((intersections[index] - originX) / cellSize - 0.5))
      const last = Math.min(
        width - 1,
        Math.floor((intersections[index + 1] - originX) / cellSize - 0.5),
      )
      for (let col = first; col <= last; col += 1) {
        mask[rowBase + col] = 1
      }
    }
  }
}

/** 1-cell morphological opening (3x3 erosion followed by 3x3 dilation). */
function morphologicalOpen1Cell(mask: Uint8Array, width: number, height: number): Uint8Array {
  const eroded = new Uint8Array(width * height)
  for (let row = 1; row < height - 1; row += 1) {
    const rowBase = row * width
    const prevBase = rowBase - width
    const nextBase = rowBase + width
    for (let col = 1; col < width - 1; col += 1) {
      if (
        mask[prevBase + col - 1] === 1
        && mask[prevBase + col] === 1
        && mask[prevBase + col + 1] === 1
        && mask[rowBase + col - 1] === 1
        && mask[rowBase + col] === 1
        && mask[rowBase + col + 1] === 1
        && mask[nextBase + col - 1] === 1
        && mask[nextBase + col] === 1
        && mask[nextBase + col + 1] === 1
      ) {
        eroded[rowBase + col] = 1
      }
    }
  }

  const opened = new Uint8Array(width * height)
  for (let row = 1; row < height - 1; row += 1) {
    const rowBase = row * width
    const prevBase = rowBase - width
    const nextBase = rowBase + width
    for (let col = 1; col < width - 1; col += 1) {
      if (eroded[rowBase + col] === 0) continue
      opened[prevBase + col - 1] = 1
      opened[prevBase + col] = 1
      opened[prevBase + col + 1] = 1
      opened[rowBase + col - 1] = 1
      opened[rowBase + col] = 1
      opened[rowBase + col + 1] = 1
      opened[nextBase + col - 1] = 1
      opened[nextBase + col] = 1
      opened[nextBase + col + 1] = 1
    }
  }
  return opened
}

/** Exact Euclidean disk dilation by `radiusCells` in O(width * height) via 2-pass 1D EDT. */
function dilateMaskByRadiusCells(
  mask: Uint8Array,
  width: number,
  height: number,
  radiusCells: number,
): Uint8Array {
  const dilated = new Uint8Array(width * height)
  if (!(radiusCells > 0)) {
    dilated.set(mask)
    return dilated
  }

  const infDist = width + height + 1
  const colSq = new Float64Array(width * height)
  const colDist = new Float64Array(height)

  for (let col = 0; col < width; col += 1) {
    let d = infDist
    for (let row = 0; row < height; row += 1) {
      if (mask[row * width + col] === 1) d = 0
      else if (d < infDist) d += 1
      colDist[row] = d
    }
    d = infDist
    for (let row = height - 1; row >= 0; row -= 1) {
      if (d < infDist) d += 1
      const best = Math.min(colDist[row], d)
      d = best
      colSq[row * width + col] = best * best
    }
  }

  const thresholdSq = radiusCells * radiusCells + 1e-9
  const v = new Int32Array(width)
  const z = new Float64Array(width + 1)

  for (let row = 0; row < height; row += 1) {
    const rowOff = row * width
    let k = 0
    v[0] = 0
    z[0] = Number.NEGATIVE_INFINITY
    z[1] = Number.POSITIVE_INFINITY

    for (let q = 1; q < width; q += 1) {
      const fq = colSq[rowOff + q]
      let s = ((fq + q * q) - (colSq[rowOff + v[k]] + v[k] * v[k])) / (2 * (q - v[k]))
      while (s <= z[k]) {
        k -= 1
        s = ((fq + q * q) - (colSq[rowOff + v[k]] + v[k] * v[k])) / (2 * (q - v[k]))
      }
      k += 1
      v[k] = q
      z[k] = s
      z[k + 1] = Number.POSITIVE_INFINITY
    }

    k = 0
    for (let q = 0; q < width; q += 1) {
      while (z[k + 1] < q) k += 1
      const dx = q - v[k]
      const distSq = dx * dx + colSq[rowOff + v[k]]
      if (distSq <= thresholdSq) {
        dilated[rowOff + q] = 1
      }
    }
  }

  return dilated
}

function maskToClipperPaths(
  mask: Uint8Array,
  width: number,
  height: number,
  originX: number,
  originY: number,
  cellSize: number,
): ClipperPath[] {
  const rectangles: ClipperPath[] = []
  let previous = new Map<string, ClipperPath>()
  const sx = (col: number): number => Math.round((originX + col * cellSize) * DEFAULT_CLIPPER_SCALE)
  const sy = (row: number): number => Math.round((originY + row * cellSize) * DEFAULT_CLIPPER_SCALE)

  for (let row = 0; row < height; row += 1) {
    const rowBase = row * width
    const next = new Map<string, ClipperPath>()
    for (let col = 0; col < width;) {
      if (mask[rowBase + col] === 0) {
        col += 1
        continue
      }
      const start = col
      while (col < width && mask[rowBase + col] === 1) col += 1
      const key = `${start}:${col}`
      const prior = previous.get(key)
      if (prior) {
        prior[2].Y = sy(row + 1)
        prior[3].Y = sy(row + 1)
        next.set(key, prior)
      } else {
        const path: ClipperPath = [
          { X: sx(start), Y: sy(row) },
          { X: sx(col), Y: sy(row) },
          { X: sx(col), Y: sy(row + 1) },
          { X: sx(start), Y: sy(row + 1) },
        ]
        rectangles.push(path)
        next.set(key, path)
      }
    }
    previous = next
  }

  return unionClipperPaths(rectangles)
}

export function planSurfaceRest3d(params: PlanSurfaceRest3DParams): SurfaceRest3DPlanWithPaths {
  const {
    heightMap,
    stockMap,
    detailTool,
    prevToolTipRadius,
    operation,
    units,
    machinableDomain,
    finalCutZAt,
    prevOperation,
    prevTool,
    effectiveScallopHeight: explicitScallopHeight,
    minCutZAtPoint,
  } = params

  const { width, height, originX, originY, cellSize } = heightMap
  const rDetail = effectiveToolTipRadius(detailTool)
  const sFlatDetail = finishScallopSpacing(operation, detailTool)
    ?? Math.max(1e-3, (operation.stepover ?? 0.5) * (2 * rDetail))
  const sMaxDetail = Math.min(0.90 * rDetail, 3.0 * sFlatDetail)

  const detailScallop = operationEffectiveScallopHeight(operation, detailTool)
  const prevScallop = prevOperation && prevTool
    ? operationEffectiveScallopHeight(prevOperation, prevTool)
    : 0
  const effectiveScallopHeight = explicitScallopHeight ?? Math.max(detailScallop, prevScallop)

  const { restMinResidual, autoBlendOverlap } = computeAutoBlendOverlap({
    prevTipRadius: prevToolTipRadius,
    detailTipRadius: rDetail,
    detailMaxStepover: sMaxDetail,
    effectiveScallopHeight,
    cellSize,
    units,
  })

  if (machinableDomain.length === 0 || width <= 0 || height <= 0) {
    return {
      restRegions: [],
      restClipperPaths: [],
      maxResidualDepth: 0,
      peelPassCount: 1,
      autoBlendOverlap,
    }
  }

  const domainMask = new Uint8Array(width * height)
  markDomainMask(domainMask, width, height, originX, originY, cellSize, machinableDomain)

  const rawMask = new Uint8Array(width * height)
  let maxResidualDepth = 0
  let rawCount = 0

  for (let row = 0; row < height; row += 1) {
    const y = originY + (row + 0.5) * cellSize
    const rowBase = row * width
    for (let col = 0; col < width; col += 1) {
      const idx = rowBase + col
      if (domainMask[idx] === 0) continue
      const surfaceRawZ = heightMap.data[idx]
      const stockZ = stockMap.stockZ[idx]
      if (Number.isFinite(surfaceRawZ) && stockZ - surfaceRawZ <= restMinResidual) {
        continue
      }
      const x = originX + (col + 0.5) * cellSize
      const cutZ = finalCutZAt(x, y)
      if (!Number.isFinite(cutZ)) continue
      const residual = stockZ - cutZ
      if (residual > maxResidualDepth) maxResidualDepth = residual
      if (residual > restMinResidual) {
        rawMask[idx] = 1
        rawCount += 1
      }
    }
  }

  if (rawCount === 0) {
    return {
      restRegions: [],
      restClipperPaths: [],
      maxResidualDepth,
      peelPassCount: 1,
      autoBlendOverlap,
    }
  }

  const opened = morphologicalOpen1Cell(rawMask, width, height)
  let openedCount = 0
  for (let i = 0; i < opened.length; i += 1) {
    if (opened[i] === 1) openedCount += 1
  }
  if (openedCount === 0) {
    return {
      restRegions: [],
      restClipperPaths: [],
      maxResidualDepth,
      peelPassCount: 1,
      autoBlendOverlap,
    }
  }

  const dilated = dilateMaskByRadiusCells(opened, width, height, autoBlendOverlap / cellSize)
  const dilatedPaths = maskToClipperPaths(dilated, width, height, originX, originY, cellSize)
  const restClipperPaths = intersectClipperPaths(dilatedPaths, machinableDomain)
    .filter((path) => path.length >= 3)
  const restRegions = restClipperPaths.map((path) => fromClipperPath(path))
  const peelPlan = planSurfaceRest3dPeel({
    stockMap,
    finalCutZ: finalCutZAt,
    tool: detailTool,
    operation,
    spacing: Math.max(sFlatDetail, 1e-3),
    regions: restRegions,
    minCutZAtPoint,
  })

  return {
    restRegions,
    restClipperPaths,
    maxResidualDepth: peelPlan.maxResidualDepth > 0 ? peelPlan.maxResidualDepth : maxResidualDepth,
    peelPassCount: peelPlan.peelPassCount,
    autoBlendOverlap,
    peelPlan,
  }
}
