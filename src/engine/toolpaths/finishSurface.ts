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
 *
 * Finish Surface Operation orchestrator.
 *
 * Strategy implementations live in:
 * - finishSurfaceParallel.ts
 * - finishSurfaceWaterline.ts
 * - finishSurfaceConstantScallop.ts
 */

import ClipperLib from 'clipper-lib'
import { findOperationTool } from '../../toolPolicy'
import { effectiveToolTipRadius } from '../../taperedBallGeometry'
import { isBarStock } from '../../types/barStock'
import { convertLength, convertToolUnits } from '../../utils/units'
import { getActiveMachineDefinition } from '../gcode/definitions'
import type { MachineDefinition } from '../gcode/types'
import { buildSurfaceSlopeDomain, intersectSurfaceSlopeDomain, surfaceSlopeRange } from './finishSurfaceSlope'
import { getProfileBounds, polygonProfile, type Operation, type Point, type Project, type SketchFeature } from '../../types/project'
import type { ToolpathWarning } from './warningCodes'
import type { ClipperPath, NormalizedTool, PocketToolpathResult, ToolpathBounds, ToolpathMove } from './types'
import { fromClipperPath, getOperationSafeZ, normalizeToolForProject } from './geometry'
import { generateStepLevels, retractToSafe } from './pocket'
import { resolveFinishModelSurface } from './finishModelSurface'
import { buildProtectedFootprintPaths, differenceClipperPaths, unionClipperPaths } from './modelProtection'
import { buildRegionMask, splitFeatureTargets } from './regions'
import { resolveRegionDomainCentre } from './regionDomain'
import {
  buildExpandedTabFootprints,
  offsetClipperPaths,
  relatedIntersectingAddFeatures,
  relatedSubtractFeatures,
} from './modelProtection'
import {
  chooseHeightMapCellSize,
  computeXYBounds,
  generateFinishSurfaceParallel,
  generateFinishSurfaceParallelAsync,
  getCachedHeightMap,
  getCachedHeightMapAsync,
  modelSilhouettePathsForFinishSurface,
  queryHeightMapTopZ,
  safeToolTipZAt,
  type FinishSurfaceParallelCacheHost,
  type FinishSurfaceParallelResult,
  type HeightMap,
} from './finishSurfaceParallel'
import {
  generateFinishSurfaceWaterline,
  generateFinishSurfaceWaterlineAsync,
} from './finishSurfaceWaterline'
import {
  generateFinishSurfaceConstantScallop,
  generateFinishSurfaceConstantScallopAsync,
} from './finishSurfaceConstantScallop'
import {
  buildSurfaceFloorPredicates,
  type SurfaceComputePoolProvider,
  type SurfaceFloorConstraintContext,
} from './surfaceParallelKernels'
import { buildRetainedMaterial, buildRetainedMaterialCheck, containingAddFeatures } from './retainedMaterial'
import { buildExactCutterSupport, type ExactCutterSupport } from './exactCutterSupport'
import { effectivePocketPattern } from './pocketPatterns'
import {
  finishScallopHeightIsValid,
  finishScallopSpacing,
  finishScallopWaterlineStepdown,
  hasConfiguredFinishScallopHeight,
} from './scallopHeight'
import { appendAll } from './appendAll'
import {
  analyzeBallContact,
  analyzeBallContactAsync,
  ballContactAdvisoriesToWarnings,
  isBallContactSupportedTool,
  type BallContactSurfaceMeshInput,
  type BallContactAnalysisInput,
  type BallContactTelemetry,
} from './ballContactAnalyzer'
import type { SurfaceCurvatureField } from './surfaceCurvatureField'
import {
  buildSurfaceInProcessStockMap,
  buildSurfaceInProcessStockMapAsync,
  precedingSurfaceStockOperations,
  type SurfaceInProcessStockMap,
  type SurfaceStockSourcePass,
} from './surfaceStockMap'
import { planSurfaceRest3d, planSurfaceRest3dAsync } from './surfaceRest3d'
import {
  computeConvexRefineEpsilon,
  generateSurfaceRest3dPeelMoves,
  generateSurfaceRest3dPeelMovesAsync,
  liftPeelMovesWithSupportBatch,
  refineConvexToolpathMoves,
  resolveEffectiveMaxStepdown,
} from './surfaceRest3dPeel'
import {
  applyFinishSurfaceChipLoadFeed,
  CHIP_LOAD_MAX_RADIAL_BOOST,
  resolveChipLoadBaseFeed,
} from './chipLoadFeed'
import { generateRoughSurfaceToolpath, generateRoughSurfaceToolpathAsync } from './roughSurface'
import { generateSurfaceCleanToolpath } from './surface'

export { maxContourGap } from './finishSurfaceWaterline'

export interface SurfaceRestInput {
  readonly priorPasses: readonly SurfaceStockSourcePass[]
  readonly previousPass: {
    readonly operation: Operation
    readonly tool: NormalizedTool
  }
}

export interface FinishSurfaceOptions {
  /**
   * Optional precomputed curvature field (S4b async pre-compute hook).
   * When omitted, `generateFinishSurfaceToolpath` stays 100% synchronous
   * and byte-identical to its legacy behavior.
   */
  readonly precomputedCurvature?: SurfaceCurvatureField
  /** Optional explicit machine definition for `chip_load` max-feed clamping. */
  readonly machine?: Pick<MachineDefinition, 'feedSpeed'> | null
  /** Optional precomputed preceding rough/clean passes for unchained `ap_local` tracking. */
  readonly priorPasses?: readonly SurfaceStockSourcePass[]
  /** Optional axial stock-to-leave from the preceding roughing pass. */
  readonly precedingStockToLeaveAxial?: number
  /** Optional bounded multi-worker compute pool (Seam 1). */
  readonly surfaceBatchPool?: SurfaceComputePoolProvider
  /** Optional pool context key for residency reuse across sibling batches. */
  readonly contextKey?: string
  /** Optional cooperative abort signal. */
  readonly signal?: AbortSignal
  /**
   * Internal pipeline hook: defer `analyzeBallContactAsync` until after
   * `optimizeLinearMoves` + `applyClampWarnings` in `generateOperation.ts`
   * so ball-contact telemetry is computed once on the final moves.
   */
  readonly onDeferBallContactInput?: (
    input: BallContactAnalysisInput,
    effectiveTipRadius: number,
  ) => void
}

export interface FinishSurfaceCurvatureGridInput {
  readonly heightMap: HeightMap
  readonly effectiveTipRadius: number
}

function computeRegionBoundsForCurvature(
  regionFeatures: SketchFeature[],
): { minX: number; maxX: number; minY: number; maxY: number } | null {
  if (regionFeatures.length === 0) return null
  let minX = Infinity
  let maxX = -Infinity
  let minY = Infinity
  let maxY = -Infinity
  for (const region of regionFeatures) {
    const bounds = getProfileBounds(region.sketch.profile)
    if (bounds.minX < minX) minX = bounds.minX
    if (bounds.maxX > maxX) maxX = bounds.maxX
    if (bounds.minY < minY) minY = bounds.minY
    if (bounds.maxY > maxY) maxY = bounds.maxY
  }
  return Number.isFinite(minX) && Number.isFinite(maxX) && Number.isFinite(minY) && Number.isFinite(maxY)
    ? { minX, maxX, minY, maxY }
    : null
}

function clampExpandedBoundsToModelForCurvature(
  bounds: { minX: number; maxX: number; minY: number; maxY: number },
  modelBounds: { minX: number; maxX: number; minY: number; maxY: number },
  padding: number,
): { minX: number; maxX: number; minY: number; maxY: number } {
  const expanded = {
    minX: Math.max(modelBounds.minX, bounds.minX - padding),
    maxX: Math.min(modelBounds.maxX, bounds.maxX + padding),
    minY: Math.max(modelBounds.minY, bounds.minY - padding),
    maxY: Math.min(modelBounds.maxY, bounds.maxY + padding),
  }
  return expanded.maxX > expanded.minX && expanded.maxY > expanded.minY
    ? expanded
    : modelBounds
}

function findFinestCachedHeightMap(host: FinishSurfaceParallelCacheHost): HeightMap | undefined {
  const cache = host.finishHeightMapCache
  if (!cache || cache.size === 0) return undefined
  let best: HeightMap | undefined
  for (const candidate of cache.values()) {
    if (!best || candidate.cellSize < best.cellSize) {
      best = candidate
    }
  }
  return best
}

/**
 * Resolve the exact height-map grid and tip radius used by `finish_surface`
 * curvature analysis so async pre-computation (`ComputeOperationAsyncOptions`)
 * matches the grid dimensions consumed by `ballContactAnalyzer`.
 */
export function resolveFinishSurfaceCurvatureGrid(
  project: Project,
  operation: Operation,
  isRestOperation = false,
): FinishSurfaceCurvatureGridInput | null {
  if (operation.kind !== 'finish_surface') return null
  if (surfaceSlopeRange(operation) === 'invalid') return null
  const target = operation.target
  if (target.source !== 'features' || target.featureIds.length === 0) return null

  const splitTargets = splitFeatureTargets(project, target.featureIds)
  if (splitTargets.missingFeatureIds.length > 0) return null

  const modelFeatures = splitTargets.machiningFeatures.filter((f) => f.operation === 'model' && f.kind === 'stl')
  if (modelFeatures.length === 0) return null
  const regionFeatures = splitTargets.regionFeatures.filter((f) => f.sketch.profile.closed)

  const toolRecord = findOperationTool(project, operation)
  if (!toolRecord) return null
  const tool = normalizeToolForProject(toolRecord, project)
  if (!(tool.diameter > 0) || (tool.type === 'tapered_ball_endmill' && !tool.taperedBall)) return null
  if (!isBallContactSupportedTool(tool)) return null

  const surface = resolveFinishModelSurface(project, modelFeatures)
  if (!surface) return null
  const { positions: transformedPos, index } = surface.mesh
  if (transformedPos.length === 0 || index.length === 0) return null

  const effectivePattern = effectivePocketPattern(operation.kind, operation.pocketPattern)
  const isWaterline = effectivePattern === 'waterline'
  const isConstantScallop = effectivePattern === 'constant_scallop'
  const modelBbox = computeXYBounds(transformedPos)
  const tipRadius = effectiveToolTipRadius(tool)
  const stepoverRatio = operation.stepover ?? 0.5
  const spacing = Math.max(
    finishScallopSpacing(operation, tool) ?? stepoverRatio * (2 * tipRadius),
    1e-3,
  )

  let bbox = modelBbox
  let requestedCellSize: number
  if (isRestOperation) {
    requestedCellSize = isConstantScallop
      ? Math.max(1e-6, Math.min(tipRadius / 5, spacing))
      : Math.max(1e-6, Math.min(tipRadius / 3, spacing * 0.5))
  } else if (isWaterline) {
    requestedCellSize = Math.max(1e-3, tipRadius / 3)
  } else if (isConstantScallop) {
    requestedCellSize = Math.max(1e-6, Math.min(tipRadius / 5, spacing))
  } else {
    const regionMask = buildRegionMask(regionFeatures)
    const regionBounds = regionMask && !regionMask.baseIncludesSubject
      ? computeRegionBoundsForCurvature(regionFeatures)
      : null
    bbox = regionBounds
      ? clampExpandedBoundsToModelForCurvature(regionBounds, modelBbox, tool.radius)
      : modelBbox
    const adaptiveSpacing = hasConfiguredFinishScallopHeight(operation)
      ? finishScallopSpacing(operation, tool)
      : null
    requestedCellSize = adaptiveSpacing !== null
      ? Math.min(tipRadius / 3, spacing * 0.5, Math.max(0.03 * tipRadius, spacing * 0.125))
      : Math.min(tipRadius / 3, spacing * 0.5)
  }

  const cellSize = chooseHeightMapCellSize(bbox, requestedCellSize, [])
  const heightMap = getCachedHeightMap(
    surface.mesh as FinishSurfaceParallelCacheHost,
    transformedPos,
    index,
    bbox,
    cellSize,
  )
  return { heightMap, effectiveTipRadius: tipRadius }
}

const FLOOR_Z_TOLERANCE = 1e-6

/**
 * Zs a waterline pass takes as critical floor levels: those carrying horizontal
 * model surface the cutter can actually reach (issue #685).
 *
 * Every distinct Z with a horizontal triangle used to qualify. That is right for
 * a genuine floor and catastrophic for a quantized depth map, where every grey
 * step is a plateau: the 291k-triangle relief behind #673 carried 431 of them a
 * median 4.5 um apart, so 431 critical levels joined 7 real stepdowns and the
 * whole per-level pipeline — mesh slice, even-odd union, shadow union, ring
 * offset — ran 438 times.
 *
 * This is #682's rule reaching waterline, which does not go through
 * `resolve3DSurfaceStepdown` and so never inherited it.
 */
export function criticalWaterlineFloorZs(
  transformedPositions: Float32Array,
  index: Uint32Array,
  toolRadius: number,
): Set<number> {
  const flatAreaByZ = new Map<number, number>()
  for (let i = 0; i < index.length; i += 3) {
    const a = index[i] * 3
    const b = index[i + 1] * 3
    const c = index[i + 2] * 3
    const z0 = transformedPositions[a + 2]
    const z1 = transformedPositions[b + 2]
    const z2 = transformedPositions[c + 2]
    if (Math.abs(z0 - z1) >= FLOOR_Z_TOLERANCE || Math.abs(z1 - z2) >= FLOOR_Z_TOLERANCE) continue
    // Projected area, which for a horizontal triangle is its true area, in
    // project units — the positions are already transformed.
    const area = Math.abs(
      (transformedPositions[b] - transformedPositions[a]) * (transformedPositions[c + 1] - transformedPositions[a + 1])
      - (transformedPositions[c] - transformedPositions[a]) * (transformedPositions[b + 1] - transformedPositions[a + 1]),
    ) / 2
    flatAreaByZ.set(z0, (flatAreaByZ.get(z0) ?? 0) + area)
  }

  const floorZs = new Set<number>()
  const minimum = minReachableFloorArea(toolRadius)
  for (const { z, area } of mergeFlatAreasDescending(flatAreaByZ)) {
    if (area >= minimum) floorZs.add(z)
  }
  return floorZs
}

/**
 * Smallest flat area at one Z that the cutter can reach, and so the smallest
 * one worth a critical waterline level (issue #685).
 *
 * The tool tip can only sit at Z where a disc of the tool's own radius is clear
 * of material standing above Z, and a connected region containing a disc of
 * radius `R` has area at least `PI * R^2`. A plateau under that bound is
 * therefore surrounded, within a tool radius, by material higher than itself:
 * the cutter rides on the neighbours and never touches the plateau, so a ring
 * at its Z machines nothing that the ring above it did not already machine.
 *
 * Deliberately *necessary* and not *sufficient*, exactly as in #682. The sum is
 * over disconnected regions, so it keeps at least as many levels as a
 * connected-component test would; a long thin sliver that clears the bound is
 * left to the rest of the pipeline to produce nothing from. It is also measured
 * against the tool's own radius rather than `tool.radius + stockToLeaveRadial`,
 * which is the choice that keeps the *most* levels of the two.
 *
 * Dropping a level can only remove cutting motion, never add it, so this can
 * only ever leave more material — it cannot move a contour toward the model. A
 * Z that loses its critical level is left exactly as covered as any Z the mesh
 * happens to carry no horizontal triangle at: by the evenly spaced stepdown
 * ladder and by adaptive refinement.
 */
function minReachableFloorArea(toolRadius: number): number {
  return Math.PI * toolRadius * toolRadius
}

/**
 * Flat area per Z, merged on the same tolerance the horizontal-triangle test
 * uses, so a plateau whose vertices differ in the last bits is not split across
 * two buckets and dropped twice for being small.
 */
function mergeFlatAreasDescending(areaByZ: Map<number, number>): Array<{ z: number; area: number }> {
  const sorted = [...areaByZ.entries()].sort((a, b) => b[0] - a[0])
  const merged: Array<{ z: number; area: number }> = []
  for (const [z, area] of sorted) {
    const previous = merged[merged.length - 1]
    if (previous !== undefined && Math.abs(previous.z - z) <= FLOOR_Z_TOLERANCE) {
      previous.z = Math.min(previous.z, z)
      previous.area += area
      continue
    }
    merged.push({ z, area })
  }
  return merged
}

function restRegionFeaturesFromPaths(
  paths: ClipperPath[],
  project: Project,
): SketchFeature[] {
  const outers: ClipperPath[] = []
  const holes: ClipperPath[] = []
  for (const path of paths) {
    if (path.length < 3) continue
    const area = ClipperLib.Clipper.Area(path)
    if (area > 0) outers.push(path)
    else if (area < 0) holes.push(path)
  }

  const features: SketchFeature[] = []
  let index = 0
  const pushFeature = (pts: Point[], mode: 'include' | 'exclude'): void => {
    index += 1
    features.push({
      id: `__surface_rest_region_${index}`,
      name: `Surface Rest Region ${index}`,
      kind: 'polygon',
      folderId: null,
      operation: 'region',
      regionMaskMode: mode,
      z_top: project.stock.thickness,
      z_bottom: 0,
      visible: true,
      locked: false,
      sketch: {
        profile: polygonProfile(pts),
        origin: { x: 0, y: 0 },
        orientationAngle: 0,
        dimensions: [],
        constraints: [],
      },
    })
  }

  const pointInClipper = ClipperLib.Clipper as unknown as {
    PointInPolygon(pt: { X: number; Y: number }, path: ClipperPath): number
  }
  const assignedHole = new Uint8Array(holes.length)
  for (const outer of outers) {
    const outerPts = fromClipperPath(outer)
    if (outerPts.length < 3) continue
    pushFeature(outerPts, 'include')
    for (let h = 0; h < holes.length; h += 1) {
      if (assignedHole[h]) continue
      const hole = holes[h]
      if (pointInClipper.PointInPolygon(hole[0], outer) > 0) {
        assignedHole[h] = 1
        const holePts = fromClipperPath(hole)
        if (holePts.length >= 3) pushFeature(holePts, 'exclude')
      }
    }
  }
  for (let h = 0; h < holes.length; h += 1) {
    if (assignedHole[h]) continue
    const holePts = fromClipperPath(holes[h])
    if (holePts.length >= 3) pushFeature(holePts, 'exclude')
  }
  return features
}

export function generateFinishSurfaceToolpath(
  project: Project,
  operation: Operation,
  surfaceRest?: SurfaceRestInput,
  options?: FinishSurfaceOptions,
): PocketToolpathResult {
  return runFinishSurfaceToolpathPipeline(
    project,
    operation,
    surfaceRest,
    options,
    false,
  ) as PocketToolpathResult
}

export async function generateFinishSurfaceToolpathAsync(
  project: Project,
  operation: Operation,
  surfaceRest?: SurfaceRestInput,
  options?: FinishSurfaceOptions,
): Promise<PocketToolpathResult> {
  if (!options?.surfaceBatchPool) {
    return generateFinishSurfaceToolpath(project, operation, surfaceRest, options)
  }
  return await (runFinishSurfaceToolpathPipeline(
    project,
    operation,
    surfaceRest,
    options,
    true,
  ) as Promise<PocketToolpathResult>)
}

function runFinishSurfaceToolpathPipeline(
  project: Project,
  operation: Operation,
  surfaceRest: SurfaceRestInput | undefined,
  options: FinishSurfaceOptions | undefined,
  runAsync: boolean,
): PocketToolpathResult | Promise<PocketToolpathResult> {
  if (surfaceSlopeRange(operation) === 'invalid') {
    return { operationId: operation.id, moves: [], warnings: [{ code: 'finishSlopeInvalid' }], bounds: null, stepLevels: [] }
  }
  // The strategy this kind runs for the stored pattern (issues #609/#705).
  // Legacy stored values remain mapped to parallel in the central support
  // table; constant scallop is reachable only when explicitly selected.
  const effectivePattern = effectivePocketPattern(operation.kind, operation.pocketPattern)
  const isWaterline = effectivePattern === 'waterline'
  const isConstantScallop = effectivePattern === 'constant_scallop'
  const target = operation.target
  if (target.source !== 'features' || target.featureIds.length === 0) {
    return {
      operationId: operation.id,
      moves: [],
      warnings: [{ code: 'finishNeedsModel' }],
      bounds: null,
      stepLevels: [],
    }
  }

  const splitTargets = splitFeatureTargets(project, target.featureIds)
  if (splitTargets.missingFeatureIds.length > 0) {
    return {
      operationId: operation.id,
      moves: [],
      warnings: [{ code: 'targetsNotFound' }],
      bounds: null,
      stepLevels: [],
    }
  }

  // Every target model, finished as one surface (issue #934).
  const modelFeatures = splitTargets.machiningFeatures.filter((f) => f.operation === 'model' && f.kind === 'stl')
  const regionFeatures = splitTargets.regionFeatures.filter((f) => f.sketch.profile.closed)

  if (modelFeatures.length === 0) {
    return {
      operationId: operation.id,
      moves: [],
      warnings: [{ code: 'finishNotMesh' }],
      bounds: null,
      stepLevels: [],
    }
  }

  const foundToolRecord = findOperationTool(project, operation)
  if (!foundToolRecord) {
    return {
      operationId: operation.id,
      moves: [],
      warnings: [{ code: 'noToolAssigned' }],
      bounds: null,
      stepLevels: [],
    }
  }
  const toolRecord = foundToolRecord
  const tool = normalizeToolForProject(toolRecord, project)
  if (!(tool.diameter > 0) || (tool.type === 'tapered_ball_endmill' && !tool.taperedBall)) {
    return {
      operationId: operation.id,
      moves: [],
      warnings: [{ code: 'toolDiameterPositive' }],
      bounds: null,
      stepLevels: [],
    }
  }
  const feedMode = operation.finishFeedMode === 'chip_load' ? 'chip_load' : 'fixed'
  const toolDefaultChipLoad = toolRecord.defaultChipLoad !== undefined && toolRecord.defaultChipLoad > 0
    ? convertLength(toolRecord.defaultChipLoad, toolRecord.units, project.meta.units)
    : undefined
  if (feedMode === 'chip_load') {
    const baseCheck = resolveChipLoadBaseFeed(operation, tool, toolDefaultChipLoad)
    if (!baseCheck.valid) {
      return {
        operationId: operation.id,
        moves: [],
        warnings: [{ code: 'finishChipLoadInvalid' }],
        bounds: null,
        stepLevels: [],
      }
    }
  }
  if (hasConfiguredFinishScallopHeight(operation) && !finishScallopHeightIsValid(operation, tool)) {
    return {
      operationId: operation.id,
      moves: [],
      warnings: [{ code: 'finishScallopHeightOutOfRange' }],
      bounds: null,
      stepLevels: [],
    }
  }
  const waterlineStepdown = isWaterline
    ? finishScallopWaterlineStepdown(operation, tool) ?? operation.stepdown
    : operation.stepdown
  if ((isWaterline || (!isConstantScallop && !surfaceRest)) && (!(waterlineStepdown > 0) || !Number.isFinite(waterlineStepdown))) {
    return {
      operationId: operation.id,
      moves: [],
      warnings: [{ code: 'stepdownPositive' }],
      bounds: null,
      stepLevels: [],
    }
  }

  const resolvedSurface = resolveFinishModelSurface(project, modelFeatures)
  if (!resolvedSurface) {
    return {
      operationId: operation.id,
      moves: [],
      warnings: [{ code: 'surface3dLoadFailed' }],
      bounds: null,
      stepLevels: [],
    }
  }
  const surface = resolvedSurface

  const { positions: transformedPos, index } = surface.mesh

  let modelTopZ = -Infinity
  let modelBottomZ = Infinity
  for (let i = 0; i < transformedPos.length; i += 3) {
    const z = transformedPos[i + 2]
    if (z > modelTopZ) modelTopZ = z
    if (z < modelBottomZ) modelBottomZ = z
  }

  // Surface generators run in setup coordinates, with the flat stock base at Z zero.
  const stockFloor = modelBottomZ < 0 && !isBarStock(project.stock) ? 0 : -Infinity
  if (modelTopZ <= stockFloor) {
    return {
      operationId: operation.id,
      moves: [],
      warnings: [{ code: 'surface3dModelBelowStock' }],
      bounds: null,
      stepLevels: [],
    }
  }

  // Detect horizontal model surfaces (triangles whose three vertices share Z).
  // For waterline these become "critical" levels — the contour right at the
  // floor of a bump or the top of a pocket has to be included as a stepdown,
  // otherwise a thin ring of material is left between the lowest evenly-spaced
  // stepdown and the actual floor.
  //
  // A flat region only earns one if the cutter can actually reach it
  // (issue #685). This is #682's rule, arriving at waterline through its own
  // copy of the critical-floor scan rather than through
  // `resolve3DSurfaceStepdown`: on a quantized depth map every grey step is a
  // plateau, and the reporter's 291k-triangle relief carried 431 of them a
  // median 4.5 um apart — 431 critical levels added to 7 real stepdowns, each
  // one paying a full mesh slice, shadow union and ring offset.
  const horizontalFloorZs = isWaterline
    ? criticalWaterlineFloorZs(transformedPos, index, effectiveToolTipRadius(tool))
    : new Set<number>()

  const axialLeave = Math.max(0, operation.stockToLeaveAxial)
  let effectiveBottom = Math.max(stockFloor, modelBottomZ + axialLeave)
  if (effectiveBottom >= modelTopZ) {
    return {
      operationId: operation.id,
      moves: [],
      warnings: [{ code: 'surface3dStockToLeaveTooLarge' }],
      bounds: null,
      stepLevels: [],
    }
  }

  const modelSilhouettePaths = modelFeatures.length === 1
    ? modelSilhouettePathsForFinishSurface(modelFeatures[0])
    : unionClipperPaths(modelFeatures.flatMap((feature) => modelSilhouettePathsForFinishSurface(feature)))
  const intersectingAdds = relatedIntersectingAddFeatures(
    project,
    new Set(target.featureIds),
    modelSilhouettePaths,
    { excludeContainingAddFeatures: isWaterline },
  )
  const intersectingAddTopMax = intersectingAdds.length === 0
    ? -Infinity
    : intersectingAdds.reduce((m, a) => Math.max(m, a.topZ), -Infinity)

  const relatedSubtracts = relatedSubtractFeatures(
    project,
    new Set(target.featureIds),
    modelSilhouettePaths,
  ).map((subtract) => ({
    ...subtract,
    clearancePaths: offsetClipperPaths(subtract.paths, -tool.radius),
  }))
  if (relatedSubtracts.length > 0) {
    const deepestRelatedBottom = relatedSubtracts.reduce((min, subtract) => Math.min(min, subtract.bottomZ), Infinity)
    effectiveBottom = Math.max(effectiveBottom, deepestRelatedBottom)
    if (effectiveBottom >= modelTopZ) {
      return {
        operationId: operation.id,
        moves: [],
        warnings: [{ code: 'finishNoDepthInPocket' }],
        bounds: null,
        stepLevels: [],
      }
    }
  }

  // Waterline must reach above modelTopZ when an intersecting add feature
  // pokes higher than the mesh — those exposed walls live above the model
  // surface and need finishing too. For other strategies, keep modelTopZ as
  // the upper bound (parallel finish samples the model surface only).
  const stepLevelTopZ = isWaterline
    ? Math.max(modelTopZ, intersectingAddTopMax)
    : modelTopZ
  // Constant scallop follows the surface directly and never consumes Z levels.
  let stepLevels = isConstantScallop ? [] : generateStepLevels(stepLevelTopZ, effectiveBottom, waterlineStepdown)
  if (isWaterline) {
    // Insert stepLevelTopZ, modelTopZ, and horizontal floor Zs within the
    // effective range as additional waterline rings. The floor levels are
    // critical to leave a clean foot at the base of bumps (and a clean top at
    // the rim of pockets) — without them the lowest ring sits one stepdown
    // above the floor and leaves a small unmachined band.
    const merged = new Set<number>(stepLevels)
    if (stepLevelTopZ > effectiveBottom + 1e-9) merged.add(stepLevelTopZ)
    if (modelTopZ > effectiveBottom + 1e-9 && modelTopZ <= stepLevelTopZ + 1e-9) {
      merged.add(modelTopZ)
    }
    for (const z of horizontalFloorZs) {
      if (z > effectiveBottom + 1e-9 && z <= stepLevelTopZ + 1e-9) {
        merged.add(z)
      }
    }
    stepLevels = [...merged].sort((a, b) => b - a)
  }

  if (!isConstantScallop && stepLevels.length === 0) {
    return {
      operationId: operation.id,
      moves: [],
      warnings: [{ code: 'surface3dNoStepLevels' }],
      bounds: null,
      stepLevels: [],
    }
  }

  const safeZ = getOperationSafeZ(project)
  const warnings: ToolpathWarning[] = []
  // Tabs constrain the parallel-finish cut Z per-point: at any XY inside an
  // expanded tab footprint, the cutter tip must stay at or above tab.z_top so
  // the tab material from z_bottom..z_top is preserved. Tabs whose top sits
  // below the surface being cut still get clamped, but the natural surface Z
  // is already higher and the clamp is a no-op — i.e., the toolpath sweeps
  // over deep tabs normally rather than skipping their XY footprint.
  const tabFootprints = buildExpandedTabFootprints(project, tool.radius)
  const floorContext: SurfaceFloorConstraintContext = {
    stockFloor,
    effectiveBottom,
    tabFootprints,
    relatedSubtracts: relatedSubtracts.map((sub) => ({
      paths: sub.paths,
      bottomZ: sub.bottomZ,
      clearancePaths: sub.clearancePaths,
    })),
  }
  const { minCutZAtPoint, hasMachinableSurface } = buildSurfaceFloorPredicates(floorContext)

  // The adds each strategy's own containment test drops as base geometry — a
  // plate under the model, or the plate a pocket is sunk into — were ignored
  // outright, so the finish cut through the plate and gouged the pocket walls
  // wherever the silhouette crossed them (issue #773). The expansion is the one
  // that strategy's test uses: parallel and constant scallop grow the add by the
  // centre inset before asking, waterline's `excludeContainingAddFeatures` does
  // not. Every emitted pass and every keep-down link is then held clear of what
  // is left standing, and a pass breaks where it is not — the #711 rule, applied
  // to the cutter body rather than to the tool centre.
  const retainedTargetIds = new Set(target.featureIds)
  const retainedMaterial = buildRetainedMaterial(
    project,
    retainedTargetIds,
    containingAddFeatures(
      project,
      retainedTargetIds,
      modelSilhouettePaths,
      isWaterline ? 0 : tool.radius + Math.max(0, operation.stockToLeaveRadial),
    ),
  )
  const retainedCheck = retainedMaterial ? buildRetainedMaterialCheck(retainedMaterial, tool, axialLeave) : null

  let peelMoves: ToolpathMove[] = []
  let peelStepLevels = new Set<number>()
  let effectiveRegionFeatures = regionFeatures
  let restDomainPaths: ClipperPath[] | null = null
  let generatedRestRegions: PocketToolpathResult['generatedRestRegions']
  let restHeightMap: HeightMap | undefined
  let restStockMap: SurfaceInProcessStockMap | undefined
  let restMinCutZWithRetained: ((point: Point) => number) | undefined
  let getRestExactSupport: (() => ExactCutterSupport | null) | undefined
  let restAxialLeave = axialLeave

  if (surfaceRest) {
    const modelBbox = computeXYBounds(transformedPos)
    const tipRadius = effectiveToolTipRadius(tool)
    const stepoverRatio = operation.stepover ?? 0.5
    const spacing = Math.max(
      finishScallopSpacing(operation, tool) ?? stepoverRatio * (2 * tipRadius),
      1e-3,
    )
    const requestedCellSize = isConstantScallop
      ? Math.max(1e-6, Math.min(tipRadius / 5, spacing))
      : Math.max(1e-6, Math.min(tipRadius / 3, spacing * 0.5))
    const cellSize = chooseHeightMapCellSize(modelBbox, requestedCellSize, [])

    const runRestWithHeightMap = (heightMap: HeightMap): PocketToolpathResult | Promise<PocketToolpathResult> | null => {

    const regionMask = buildRegionMask(regionFeatures)
    const centreInset = tool.radius + Math.max(0, operation.stockToLeaveRadial ?? 0)
    let machinableDomain = resolveRegionDomainCentre(modelSilhouettePaths, regionMask, centreInset)
    const slopeWarnings: ToolpathWarning[] = []
    const slopeDomain = buildSurfaceSlopeDomain(
      operation,
      heightMap,
      (x, y) => safeToolTipZAt(x, y, heightMap, tool),
      slopeWarnings,
      tool,
    )
    if (slopeDomain !== null) {
      if (slopeDomain.length === 0) {
        appendAll(warnings, slopeWarnings)
        return {
          operationId: operation.id,
          moves: [],
          warnings,
          bounds: null,
          stepLevels: [],
          generatedRestRegions: [],
        }
      }
      machinableDomain = intersectSurfaceSlopeDomain(machinableDomain, slopeDomain)
    }
    const protectedPaths = buildProtectedFootprintPaths(project, {
      targetFeatureIds: new Set(target.featureIds),
      featureExpansion: centreInset,
      clampExpansion: tool.radius,
      includeTabs: false,
      machiningEnvelopePaths: modelSilhouettePaths,
    })
    machinableDomain = differenceClipperPaths(machinableDomain, protectedPaths)
    if (machinableDomain.length === 0) {
      return {
        operationId: operation.id,
        moves: [],
        warnings,
        bounds: null,
        stepLevels: [],
        generatedRestRegions: [],
      }
    }

    const initialStockZ = !isBarStock(project.stock) && project.stock.thickness > 0
      ? project.stock.thickness
      : modelTopZ
    const stockMapArgs = {
      heightMap,
      initialStockZ,
      passes: surfaceRest.priorPasses,
      stockFloorZ: Number.isFinite(stockFloor) ? stockFloor : Number.NEGATIVE_INFINITY,
    }
    restHeightMap = heightMap
    let supportCached: ExactCutterSupport | null | undefined
    const getSupport = (): ExactCutterSupport | null => {
      if (supportCached === undefined) {
        supportCached = buildExactCutterSupport(surface.mesh, heightMap, tool)
      }
      return supportCached
    }
    const hmWidth = heightMap.width
    const hmHeight = heightMap.height
    const hmOriginX = heightMap.originX
    const hmOriginY = heightMap.originY
    const hmCellSize = heightMap.cellSize
    const cellSurfaceZCache = new Float64Array(hmWidth * hmHeight)
    cellSurfaceZCache.fill(Number.NaN)

    const cachedCellSurfaceZ = (col: number, row: number): number => {
      const idx = row * hmWidth + col
      const cached = cellSurfaceZCache[idx]
      if (!Number.isNaN(cached)) return cached
      const cx = hmOriginX + (col + 0.5) * hmCellSize
      const cy = hmOriginY + (row + 0.5) * hmCellSize
      if (queryHeightMapTopZ(heightMap, cx, cy) === null) {
        cellSurfaceZCache[idx] = Number.NEGATIVE_INFINITY
        return Number.NEGATIVE_INFINITY
      }
      const mapped = safeToolTipZAt(cx, cy, heightMap, tool)
      const support = getSupport()
      const val = support ? support.tipZAt(cx, cy, mapped) : mapped
      cellSurfaceZCache[idx] = val
      return val
    }

    const cachedSurfaceZAt = (x: number, y: number): number => {
      if (hmWidth <= 0 || hmHeight <= 0) return Number.NEGATIVE_INFINITY
      const gx = (x - hmOriginX) / hmCellSize - 0.5
      const gy = (y - hmOriginY) / hmCellSize - 0.5
      const nearestCol = Math.round(gx)
      const nearestRow = Math.round(gy)
      if (
        nearestCol >= 0 && nearestCol < hmWidth
        && nearestRow >= 0 && nearestRow < hmHeight
        && Math.abs(gx - nearestCol) < 1e-6
        && Math.abs(gy - nearestRow) < 1e-6
      ) {
        return cachedCellSurfaceZ(nearestCol, nearestRow)
      }
      const c0 = Math.max(0, Math.min(hmWidth - 1, Math.floor(gx)))
      const r0 = Math.max(0, Math.min(hmHeight - 1, Math.floor(gy)))
      const c1 = Math.min(hmWidth - 1, c0 + 1)
      const r1 = Math.min(hmHeight - 1, r0 + 1)
      const tx = Math.max(0, Math.min(1, gx - c0))
      const ty = Math.max(0, Math.min(1, gy - r0))

      const z00 = cachedCellSurfaceZ(c0, r0)
      const z10 = cachedCellSurfaceZ(c1, r0)
      const z01 = cachedCellSurfaceZ(c0, r1)
      const z11 = cachedCellSurfaceZ(c1, r1)

      let wSum = 0
      let sum = 0
      const w00 = (1 - tx) * (1 - ty)
      const w10 = tx * (1 - ty)
      const w01 = (1 - tx) * ty
      const w11 = tx * ty
      if (w00 > 1e-12 && Number.isFinite(z00)) { sum += w00 * z00; wSum += w00 }
      if (w10 > 1e-12 && Number.isFinite(z10)) { sum += w10 * z10; wSum += w10 }
      if (w01 > 1e-12 && Number.isFinite(z01)) { sum += w01 * z01; wSum += w01 }
      if (w11 > 1e-12 && Number.isFinite(z11)) { sum += w11 * z11; wSum += w11 }
      return wSum > 1e-12 ? sum / wSum : Number.NEGATIVE_INFINITY
    }
    const minCutZWithRetained = (point: Point): number => {
      const floor = minCutZAtPoint(point)
      return retainedCheck ? Math.max(floor, retainedCheck.requiredTipZ(point.x, point.y)) : floor
    }
    const finalCutZAt = (x: number, y: number): number => {
      const surfaceZ = cachedSurfaceZAt(x, y)
      if (!Number.isFinite(surfaceZ)) return Number.NEGATIVE_INFINITY
      const lifted = surfaceZ + axialLeave
      if (!hasMachinableSurface({ x, y }, lifted)) return Number.NEGATIVE_INFINITY
      return Math.max(lifted, minCutZWithRetained({ x, y }))
    }
    restMinCutZWithRetained = minCutZWithRetained
    getRestExactSupport = getSupport
    restAxialLeave = axialLeave

    const applyRestPlan = (
      stockMap: SurfaceInProcessStockMap,
      restPlan: ReturnType<typeof planSurfaceRest3d>,
      peelResult: ReturnType<typeof generateSurfaceRest3dPeelMoves> | null,
    ): PocketToolpathResult | null => {
      restStockMap = stockMap
      if (restPlan.restRegions.length === 0) {
        return {
          operationId: operation.id,
          moves: [],
          warnings,
          bounds: null,
          stepLevels: [],
          generatedRestRegions: [],
        }
      }
      if (peelResult) {
        peelMoves = peelResult.moves
        peelStepLevels = peelResult.stepLevels
        if (!peelResult.alreadySupportLifted && peelMoves.length > 0) {
          const support = getSupport()
          if (support) {
            liftPeelMovesWithSupportBatch(peelMoves, support, axialLeave, minCutZWithRetained, peelStepLevels)
          }
        }
      }
      generatedRestRegions = [{ z: effectiveBottom, loops: restPlan.restRegions }]
      const syntheticRegions = restRegionFeaturesFromPaths(restPlan.restClipperPaths, project)
      if (syntheticRegions.length > 0) {
        effectiveRegionFeatures = syntheticRegions
      }
      restDomainPaths = restPlan.restClipperPaths
      return null
    }

    if (runAsync && options?.surfaceBatchPool) {
      const pool = options.surfaceBatchPool
      const batchContextKey = options.contextKey
      const batchSignal = options.signal
      const executeRestAndStrategyAsync = async (): Promise<PocketToolpathResult> => {
        const stockMap = await buildSurfaceInProcessStockMapAsync({
          ...stockMapArgs,
          surfaceBatchPool: pool,
          contextKey: batchContextKey,
          signal: batchSignal,
        })
        const restPlan = await planSurfaceRest3dAsync(
          {
            heightMap,
            stockMap,
            detailTool: tool,
            prevToolTipRadius: effectiveToolTipRadius(surfaceRest.previousPass.tool),
            operation,
            units: project.meta.units,
            machinableDomain,
            finalCutZAt,
            prevOperation: surfaceRest.previousPass.operation,
            prevTool: surfaceRest.previousPass.tool,
            minCutZAtPoint: minCutZWithRetained,
          },
          {
            surfaceBatchPool: pool,
            surfaceMesh: { positions: transformedPos, index },
            axialLeave,
            floor: floorContext,
            retainedBands: retainedMaterial?.bands ?? null,
            contextKey: batchContextKey,
            signal: batchSignal,
          },
        )
        if (restPlan.cellSurfaceZ) {
          const copyLen = Math.min(cellSurfaceZCache.length, restPlan.cellSurfaceZ.length)
          for (let i = 0; i < copyLen; i += 1) {
            if (!Number.isNaN(restPlan.cellSurfaceZ[i])) {
              cellSurfaceZCache[i] = restPlan.cellSurfaceZ[i]
            }
          }
        }
        let peelResult: ReturnType<typeof generateSurfaceRest3dPeelMoves> | null = null
        if (restPlan.restRegions.length > 0 && restPlan.peelPassCount > 1) {
          peelResult = await generateSurfaceRest3dPeelMovesAsync(
            {
              stockMap,
              finalCutZ: finalCutZAt,
              tool,
              operation,
              units: project.meta.units,
              effectiveMaxStepdown: restPlan.peelPlan?.effectiveMaxStepdown,
              spacing,
              regions: restPlan.restRegions,
              rasterMask: restPlan.rasterMask,
              precomputedCellFinal: restPlan.cellCutZ,
              precomputedCellSurfaceZ: restPlan.cellSurfaceZ,
              safeZ,
              angleDeg: operation.pocketAngle ?? 0,
              minCutZAtPoint: minCutZWithRetained,
              maxResidualDepth: restPlan.maxResidualDepth,
              includeFinalPass: false,
            },
            {
              surfaceBatchPool: pool,
              surfaceMesh: { positions: transformedPos, index },
              heightMap,
              getSupport,
              axialLeave,
              floor: floorContext,
              retainedBands: retainedMaterial?.bands ?? null,
              contextKey: batchContextKey,
              signal: batchSignal,
            },
          )
        }
        const earlyEmpty = applyRestPlan(stockMap, restPlan, peelResult)
        if (earlyEmpty) return earlyEmpty
        return await runStrategyAndFinalizeAsync()
      }

      const runStrategyAndFinalizeAsync = async (): Promise<PocketToolpathResult> => {
        return await runAsyncPhase(pool, batchContextKey, batchSignal)
      }
      return executeRestAndStrategyAsync()
    }

    const stockMap = buildSurfaceInProcessStockMap(stockMapArgs)
    const restPlan = planSurfaceRest3d({
      heightMap,
      stockMap,
      detailTool: tool,
      prevToolTipRadius: effectiveToolTipRadius(surfaceRest.previousPass.tool),
      operation,
      units: project.meta.units,
      machinableDomain,
      finalCutZAt,
      prevOperation: surfaceRest.previousPass.operation,
      prevTool: surfaceRest.previousPass.tool,
      minCutZAtPoint: minCutZWithRetained,
    })
    const peelResult = restPlan.restRegions.length > 0 && restPlan.peelPassCount > 1
      ? generateSurfaceRest3dPeelMoves({
          stockMap,
          finalCutZ: finalCutZAt,
          tool,
          operation,
          units: project.meta.units,
          effectiveMaxStepdown: restPlan.peelPlan?.effectiveMaxStepdown,
          spacing,
          regions: restPlan.restRegions,
          rasterMask: restPlan.rasterMask,
          safeZ,
          angleDeg: operation.pocketAngle ?? 0,
          minCutZAtPoint: minCutZWithRetained,
          maxResidualDepth: restPlan.maxResidualDepth,
          includeFinalPass: false,
        })
      : null
    const earlyEmpty = applyRestPlan(stockMap, restPlan, peelResult)
    if (earlyEmpty) return earlyEmpty
    return null
    }

    if (runAsync && options?.surfaceBatchPool) {
      return getCachedHeightMapAsync(
        surface.mesh as FinishSurfaceParallelCacheHost,
        transformedPos,
        index,
        modelBbox,
        cellSize,
        {
          surfaceBatchPool: options.surfaceBatchPool,
          contextKey: options.contextKey,
          signal: options.signal,
        },
      ).then((hm) => runRestWithHeightMap(hm) as Promise<PocketToolpathResult>)
    }
    const syncHeightMap = getCachedHeightMap(
      surface.mesh as FinishSurfaceParallelCacheHost,
      transformedPos,
      index,
      modelBbox,
      cellSize,
    )
    const restEarlyReturn = runRestWithHeightMap(syncHeightMap)
    if (restEarlyReturn !== null) return restEarlyReturn
  }

  function buildFeedInputs(
    parallelStepoverRatioAtMove: ((move: ToolpathMove) => number | undefined) | undefined,
  ): {
    feedHeightMap: HeightMap | undefined
    precedingAxialLeave: number | undefined
    nominalSpacing: number
    aeAtMove: ((move: ToolpathMove) => number | undefined) | undefined
    precedingOpsForFeed: Operation[]
  } {
    const tipRadius = effectiveToolTipRadius(tool)
    const tipDiameter = 2 * tipRadius
    const nominalSpacing = Math.max(
      finishScallopSpacing(operation, tool) ?? (operation.stepover ?? 0.5) * tipDiameter,
      1e-3,
    )
    const feedHeightMap = restHeightMap ?? findFinestCachedHeightMap(surface.mesh as FinishSurfaceParallelCacheHost)
    const precedingOpsForFeed = feedMode !== 'fixed' && !surfaceRest
      ? precedingSurfaceStockOperations(project, operation)
      : []
    let precedingAxialLeave = surfaceRest
      ? (surfaceRest.previousPass.operation.stockToLeaveAxial > 0
          ? surfaceRest.previousPass.operation.stockToLeaveAxial
          : undefined)
      : options?.precedingStockToLeaveAxial
    if (!surfaceRest && precedingAxialLeave === undefined && precedingOpsForFeed.length > 0) {
      for (let i = precedingOpsForFeed.length - 1; i >= 0; i -= 1) {
        if (precedingOpsForFeed[i].stockToLeaveAxial > 0) {
          precedingAxialLeave = precedingOpsForFeed[i].stockToLeaveAxial
          break
        }
      }
    }
    const aeAtMove = parallelStepoverRatioAtMove
      ? (move: ToolpathMove): number | undefined => {
          const ratio = parallelStepoverRatioAtMove(move)
          return ratio !== undefined && Number.isFinite(ratio) ? ratio * tipDiameter : undefined
        }
      : undefined
    return {
      feedHeightMap,
      precedingAxialLeave,
      nominalSpacing,
      aeAtMove,
      precedingOpsForFeed,
    }
  }

  function resolveFeedHeightMapFallbackParams() {
    const tipRadius = effectiveToolTipRadius(tool)
    const fallbackBbox = computeXYBounds(transformedPos)
    const fallbackCellSize = chooseHeightMapCellSize(fallbackBbox, Math.max(1e-3, tipRadius / 3), [])
    return { fallbackBbox, fallbackCellSize }
  }

  function assembleFeedStockMapInputs(
    resolvedPriorPasses: readonly SurfaceStockSourcePass[],
    feedHeightMap: HeightMap,
  ) {
    const initialStockZ = !isBarStock(project.stock) && project.stock.thickness > 0
      ? project.stock.thickness
      : modelTopZ
    return {
      heightMap: feedHeightMap,
      initialStockZ,
      passes: resolvedPriorPasses,
      stockFloorZ: Number.isFinite(stockFloor) ? stockFloor : Number.NEGATIVE_INFINITY,
    }
  }

  function resolveFeedStockMapInputs(
    resolvedPriorPasses: readonly SurfaceStockSourcePass[] | undefined,
    existingHeightMap: HeightMap | undefined,
  ): {
    heightMap: HeightMap
    initialStockZ: number
    passes: readonly SurfaceStockSourcePass[]
    stockFloorZ: number
  } | null {
    if (!resolvedPriorPasses || resolvedPriorPasses.length === 0) return null
    let feedHeightMap = existingHeightMap
    if (!feedHeightMap) {
      const { fallbackBbox, fallbackCellSize } = resolveFeedHeightMapFallbackParams()
      feedHeightMap = getCachedHeightMap(
        surface.mesh as FinishSurfaceParallelCacheHost,
        transformedPos,
        index,
        fallbackBbox,
        fallbackCellSize,
      )
    }
    return assembleFeedStockMapInputs(resolvedPriorPasses, feedHeightMap)
  }

  async function resolveFeedStockMapInputsAsync(
    resolvedPriorPasses: readonly SurfaceStockSourcePass[] | undefined,
    existingHeightMap: HeightMap | undefined,
    batchOptions: {
      readonly surfaceBatchPool: SurfaceComputePoolProvider
      readonly contextKey?: string
      readonly signal?: AbortSignal
    },
  ): Promise<{
    heightMap: HeightMap
    initialStockZ: number
    passes: readonly SurfaceStockSourcePass[]
    stockFloorZ: number
  } | null> {
    if (!resolvedPriorPasses || resolvedPriorPasses.length === 0) return null
    let feedHeightMap = existingHeightMap
    if (!feedHeightMap) {
      const { fallbackBbox, fallbackCellSize } = resolveFeedHeightMapFallbackParams()
      feedHeightMap = await getCachedHeightMapAsync(
        surface.mesh as FinishSurfaceParallelCacheHost,
        transformedPos,
        index,
        fallbackBbox,
        fallbackCellSize,
        batchOptions,
      )
    }
    return assembleFeedStockMapInputs(resolvedPriorPasses, feedHeightMap)
  }

  function buildBallContactInput(
    finalMoves: ToolpathMove[],
    parallelStepoverRatioAtMove: ((move: ToolpathMove) => number | undefined) | undefined,
    chipLoadRatioBuffer: Uint8Array | undefined,
  ) {
    const stockTopZ = !isBarStock(project.stock) && project.stock.thickness > 0
      ? project.stock.thickness
      : modelTopZ
    const contactCuttingLength = tool.cuttingLength
      ?? (toolRecord.cuttingLength !== undefined && toolRecord.cuttingLength > 0
        ? convertToolUnits(toolRecord, project.meta.units).cuttingLength
        : undefined)
    const contactTool = contactCuttingLength !== undefined && tool.cuttingLength === undefined
      ? { ...tool, cuttingLength: contactCuttingLength }
      : tool
    let matchingPrecomputedCurvature: SurfaceCurvatureField | undefined
    if (options?.precomputedCurvature !== undefined) {
      const pre = options.precomputedCurvature
      const targetHm = restHeightMap ?? findFinestCachedHeightMap(surface.mesh as FinishSurfaceParallelCacheHost)
      if (targetHm !== undefined) {
        if (
          pre.width === targetHm.width
          && pre.height === targetHm.height
          && Math.abs(pre.cellSize - targetHm.cellSize) <= 1e-9
        ) {
          matchingPrecomputedCurvature = pre
        }
      } else {
        const fallbackBbox = computeXYBounds(transformedPos)
        const fallbackRTip = Math.max(1e-3, effectiveToolTipRadius(contactTool))
        const fallbackCellSize = chooseHeightMapCellSize(fallbackBbox, Math.max(1e-3, fallbackRTip / 3), [])
        const fallbackWidth = Math.max(1, Math.ceil((fallbackBbox.maxX - fallbackBbox.minX) / fallbackCellSize))
        const fallbackHeight = Math.max(1, Math.ceil((fallbackBbox.maxY - fallbackBbox.minY) / fallbackCellSize))
        if (
          pre.width === fallbackWidth
          && pre.height === fallbackHeight
          && Math.abs(pre.cellSize - fallbackCellSize) <= 1e-9
        ) {
          matchingPrecomputedCurvature = pre
        }
      }
    }
    return {
      moves: finalMoves,
      tool: contactTool,
      heightMap: restHeightMap,
      surfaceMesh: surface.mesh as BallContactSurfaceMeshInput,
      units: project.meta.units,
      modelTopZ,
      effectiveBottom,
      stockTopZ,
      priorStockMap: restStockMap?.stockZ,
      isRestOperation: Boolean(surfaceRest),
      hasPrecedingRough: precedingSurfaceStockOperations(project, operation).length > 0,
      shankClearanceHit: warnings.some((w) => w.code === 'taperedBallShankClearance'),
      ...(parallelStepoverRatioAtMove !== undefined
        ? { stepoverRatioAtMove: parallelStepoverRatioAtMove }
        : {}),
      ...(chipLoadRatioBuffer !== undefined
        ? {
            moveChipLoadRatio: chipLoadRatioBuffer,
            chipLoadMaxBoostScale: CHIP_LOAD_MAX_RADIAL_BOOST,
          }
        : {}),
      ...(matchingPrecomputedCurvature !== undefined
        ? { precomputedCurvature: matchingPrecomputedCurvature }
        : {}),
    }
  }

  function mergeAndRetractMoves(strategyMoves: ToolpathMove[]): ToolpathMove[] {
    const finalMoves: ToolpathMove[] = []
    if (peelMoves.length > 0) {
      appendAll(finalMoves, peelMoves)
    }
    const restSupport = surfaceRest && isConstantScallop && restHeightMap && restMinCutZWithRetained
      ? getRestExactSupport?.() ?? null
      : null
    const refinedStrategyMoves = restSupport && restHeightMap && restMinCutZWithRetained
      ? refineConvexToolpathMoves(
          strategyMoves,
          (x, y, atLeast) => {
            const surfaceZ = restSupport.tipZAt(x, y, atLeast - restAxialLeave)
            const minZ = Number.isFinite(surfaceZ)
              ? Math.max(surfaceZ + restAxialLeave, restMinCutZWithRetained!({ x, y }))
              : Number.NEGATIVE_INFINITY
            return minZ > atLeast ? minZ : atLeast
          },
          computeConvexRefineEpsilon(
            restHeightMap.cellSize,
            resolveEffectiveMaxStepdown(operation, tool),
            project.meta.units,
          ),
          restSupport.canExceedOnSegment
            ? (ax, ay, bx, by, minZLimit) =>
                restSupport.canExceedOnSegment!(ax, ay, bx, by, minZLimit - restAxialLeave)
            : undefined,
          peelStepLevels,
        )
      : strategyMoves
    appendAll(finalMoves, refinedStrategyMoves)
    const lastMove = finalMoves[finalMoves.length - 1]
    if (lastMove && lastMove.to.z !== safeZ) {
      retractToSafe(finalMoves, lastMove.to, safeZ)
    }
    return finalMoves
  }

  function finishOutput(
    finalMoves: ToolpathMove[],
    strategyStepLevels: Set<number>,
    ballContactTelemetry: BallContactTelemetry | undefined,
  ): PocketToolpathResult {
    let bounds: ToolpathBounds | null = null
    if (finalMoves.length > 0) {
      let minX = finalMoves[0].from.x
      let minY = finalMoves[0].from.y
      let minZ = finalMoves[0].from.z
      let maxX = minX
      let maxY = minY
      let maxZ = minZ
      for (let i = 0; i < finalMoves.length; i += 1) {
        const { from, to } = finalMoves[i]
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
      bounds = { minX, minY, minZ, maxX, maxY, maxZ }
    }
    const combinedStepLevels = new Set<number>(strategyStepLevels)
    for (const z of peelStepLevels) {
      combinedStepLevels.add(z)
    }
    if (ballContactTelemetry !== undefined) {
      appendAll(
        warnings,
        ballContactAdvisoriesToWarnings(
          ballContactTelemetry,
          project.meta.units,
          effectiveToolTipRadius(tool),
        ),
      )
    }
    return {
      operationId: operation.id,
      moves: finalMoves,
      warnings,
      bounds,
      stepLevels: [...combinedStepLevels].sort((a, b) => b - a),
      ...(generatedRestRegions !== undefined ? { generatedRestRegions } : {}),
      ...(ballContactTelemetry !== undefined ? { ballContactTelemetry } : {}),
    }
  }

  function applyChipLoadTail(
    initialMoves: ToolpathMove[],
    feedInputs: ReturnType<typeof buildFeedInputs>,
    feedHeightMap: HeightMap | null | undefined,
    feedStockMap: SurfaceInProcessStockMap | null | undefined,
  ):
    | { readonly aborted: PocketToolpathResult }
    | { readonly aborted?: undefined; readonly moves: ToolpathMove[]; readonly chipLoadRatioBuffer: Uint8Array | undefined } {
    const machineForFeed = options?.machine !== undefined
      ? options.machine
      : getActiveMachineDefinition(project)
    let precedingRoughStepdown = 0
    for (const precedingOp of feedInputs.precedingOpsForFeed) {
      if (precedingOp.kind !== 'rough_surface' && precedingOp.kind !== 'surface_clean') continue
      if (Number.isFinite(precedingOp.stepdown) && precedingOp.stepdown > precedingRoughStepdown) {
        precedingRoughStepdown = precedingOp.stepdown
      }
    }
    const chipLoadRes = applyFinishSurfaceChipLoadFeed({
      moves: initialMoves,
      operation,
      tool,
      toolDefaultChipLoad,
      units: project.meta.units,
      machine: machineForFeed,
      heightMap: feedHeightMap ?? undefined,
      stockMap: feedStockMap ?? undefined,
      precedingStockToLeaveAxial: feedInputs.precedingAxialLeave,
      precedingRoughStepdown,
      nominalStepover: feedInputs.nominalSpacing,
      aeAtMove: feedInputs.aeAtMove,
    })
    appendAll(warnings, chipLoadRes.warnings)
    if (!chipLoadRes.valid) {
      return {
        aborted: {
          operationId: operation.id,
          moves: [],
          warnings,
          bounds: null,
          stepLevels: [],
        },
      }
    }
    return { moves: chipLoadRes.moves, chipLoadRatioBuffer: chipLoadRes.moveChipLoadRatio }
  }

  function resolvePrecedingPassTools(precedingOps: readonly Operation[]) {
    const resolved: Array<{ readonly op: Operation; readonly tool: NormalizedTool }> = []
    for (const precedingOp of precedingOps) {
      const precedingToolRecord = findOperationTool(project, precedingOp)
      if (!precedingToolRecord) continue
      resolved.push({ op: precedingOp, tool: normalizeToolForProject(precedingToolRecord, project) })
    }
    return resolved
  }

  async function runAsyncPhase(
    pool: SurfaceComputePoolProvider,
    batchContextKey: string | undefined,
    batchSignal: AbortSignal | undefined,
  ): Promise<PocketToolpathResult> {
    const parallelConvexRefineEpsilon = surfaceRest && !isWaterline && !isConstantScallop && restHeightMap
      ? computeConvexRefineEpsilon(restHeightMap.cellSize, resolveEffectiveMaxStepdown(operation, tool), project.meta.units)
      : undefined
    const strategyResult = isWaterline
      ? await generateFinishSurfaceWaterlineAsync(
        project,
        operation,
        effectiveRegionFeatures,
        tool,
        stepLevels,
        surface,
        safeZ,
        effectiveBottom,
        modelTopZ,
        warnings,
        intersectingAdds,
        modelSilhouettePaths,
        relatedSubtracts,
        horizontalFloorZs,
        retainedCheck,
        stockFloor,
        restDomainPaths,
        { surfaceBatchPool: pool, contextKey: batchContextKey, signal: batchSignal },
      )
      : isConstantScallop
        ? await generateFinishSurfaceConstantScallopAsync(
          project,
          operation,
          modelFeatures,
          effectiveRegionFeatures,
          tool,
          surface,
          safeZ,
          minCutZAtPoint,
          hasMachinableSurface,
          warnings,
          retainedCheck,
          restDomainPaths,
          {
            surfaceBatchPool: pool,
            floorContext,
            retainedBands: retainedMaterial?.bands ?? null,
            contextKey: batchContextKey,
            signal: batchSignal,
          },
        )
        : await generateFinishSurfaceParallelAsync(
          project,
          operation,
          modelFeatures,
          effectiveRegionFeatures,
          tool,
          surface,
          safeZ,
          minCutZAtPoint,
          hasMachinableSurface,
          warnings,
          retainedCheck,
          restDomainPaths,
          options?.precomputedCurvature,
          {
            surfaceBatchPool: pool,
            floorContext,
            retainedBands: retainedMaterial?.bands ?? null,
            contextKey: batchContextKey,
            signal: batchSignal,
            convexRefineEpsilon: parallelConvexRefineEpsilon,
          },
        )

    let finalMoves = mergeAndRetractMoves(strategyResult.moves)
    const parallelStepoverRatioAtMove = !isWaterline && !isConstantScallop
      ? (strategyResult as FinishSurfaceParallelResult).stepoverRatioAtMove
      : undefined

    let chipLoadRatioBuffer: Uint8Array | undefined
    if (feedMode !== 'fixed' && finalMoves.length > 0) {
      const feedInputs = buildFeedInputs(parallelStepoverRatioAtMove)
      let feedHeightMap = feedInputs.feedHeightMap
      let feedStockMap = restStockMap
      if (!surfaceRest) {
        let resolvedPriorPasses = options?.priorPasses
        if (resolvedPriorPasses === undefined && feedInputs.precedingOpsForFeed.length > 0) {
          const built: SurfaceStockSourcePass[] = []
          for (const { op: precedingOp, tool: precedingTool } of resolvePrecedingPassTools(feedInputs.precedingOpsForFeed)) {
            const precedingResult = precedingOp.kind === 'rough_surface'
              ? await generateRoughSurfaceToolpathAsync(project, precedingOp, undefined, undefined, {
                  surfaceBatchPool: pool,
                  contextKey: batchContextKey,
                  signal: batchSignal,
                })
              : generateSurfaceCleanToolpath(project, precedingOp)
            if (precedingResult.moves.length > 0) {
              built.push({ tool: precedingTool, moves: precedingResult.moves })
            }
          }
          resolvedPriorPasses = built
        }
        const stockInputs = await resolveFeedStockMapInputsAsync(resolvedPriorPasses, feedHeightMap, {
          surfaceBatchPool: pool,
          contextKey: batchContextKey,
          signal: batchSignal,
        })
        if (stockInputs) {
          feedHeightMap = stockInputs.heightMap
          feedStockMap = await buildSurfaceInProcessStockMapAsync({
            ...stockInputs,
            surfaceBatchPool: pool,
            contextKey: batchContextKey,
            signal: batchSignal,
          })
        }
      }

      const chipLoadOutcome = applyChipLoadTail(finalMoves, feedInputs, feedHeightMap, feedStockMap)
      if (chipLoadOutcome.aborted) return chipLoadOutcome.aborted
      finalMoves = chipLoadOutcome.moves
      chipLoadRatioBuffer = chipLoadOutcome.chipLoadRatioBuffer
    }

    let ballContactTelemetry: BallContactTelemetry | undefined
    if (isBallContactSupportedTool(tool) && finalMoves.length > 0) {
      const ballContactInput = buildBallContactInput(finalMoves, parallelStepoverRatioAtMove, chipLoadRatioBuffer)
      if (options?.onDeferBallContactInput) {
        options.onDeferBallContactInput(ballContactInput, effectiveToolTipRadius(tool))
      } else {
        ballContactTelemetry = await analyzeBallContactAsync(
          ballContactInput,
          { surfaceBatchPool: pool, contextKey: batchContextKey, signal: batchSignal },
        )
      }
    }
    return finishOutput(finalMoves, strategyResult.stepLevels, ballContactTelemetry)
  }

  if (runAsync && options?.surfaceBatchPool) {
    return runAsyncPhase(options.surfaceBatchPool, options.contextKey, options.signal)
  }

  const parallelConvexRefineEpsilon = surfaceRest && !isWaterline && !isConstantScallop && restHeightMap
    ? computeConvexRefineEpsilon(restHeightMap.cellSize, resolveEffectiveMaxStepdown(operation, tool), project.meta.units)
    : undefined
  const strategyResult = isWaterline
    ? generateFinishSurfaceWaterline(
      project,
      operation,
      effectiveRegionFeatures,
      tool,
      stepLevels,
      surface,
      safeZ,
      effectiveBottom,
      modelTopZ,
      warnings,
      intersectingAdds,
      modelSilhouettePaths,
      relatedSubtracts,
      horizontalFloorZs,
      retainedCheck,
      stockFloor,
      restDomainPaths,
    )
    : isConstantScallop
      ? generateFinishSurfaceConstantScallop(
        project,
        operation,
        modelFeatures,
        effectiveRegionFeatures,
        tool,
        surface,
        safeZ,
        minCutZAtPoint,
        hasMachinableSurface,
        warnings,
        retainedCheck,
        restDomainPaths,
      )
      : generateFinishSurfaceParallel(
        project,
        operation,
        modelFeatures,
        effectiveRegionFeatures,
        tool,
        surface,
        safeZ,
        minCutZAtPoint,
        hasMachinableSurface,
        warnings,
        retainedCheck,
        restDomainPaths,
        options?.precomputedCurvature,
        parallelConvexRefineEpsilon,
      )

  let finalMoves = mergeAndRetractMoves(strategyResult.moves)
  const parallelStepoverRatioAtMove = !isWaterline && !isConstantScallop
    ? (strategyResult as FinishSurfaceParallelResult).stepoverRatioAtMove
    : undefined

  let chipLoadRatioBuffer: Uint8Array | undefined
  if (feedMode !== 'fixed' && finalMoves.length > 0) {
    const feedInputs = buildFeedInputs(parallelStepoverRatioAtMove)
    let feedHeightMap = feedInputs.feedHeightMap
    let feedStockMap = restStockMap
    if (!surfaceRest) {
      let resolvedPriorPasses = options?.priorPasses
      if (resolvedPriorPasses === undefined && feedInputs.precedingOpsForFeed.length > 0) {
        const built: SurfaceStockSourcePass[] = []
        for (const { op: precedingOp, tool: precedingTool } of resolvePrecedingPassTools(feedInputs.precedingOpsForFeed)) {
          const precedingResult = precedingOp.kind === 'rough_surface'
            ? generateRoughSurfaceToolpath(project, precedingOp)
            : generateSurfaceCleanToolpath(project, precedingOp)
          if (precedingResult.moves.length > 0) {
            built.push({ tool: precedingTool, moves: precedingResult.moves })
          }
        }
        resolvedPriorPasses = built
      }
      const stockInputs = resolveFeedStockMapInputs(resolvedPriorPasses, feedHeightMap)
      if (stockInputs) {
        feedHeightMap = stockInputs.heightMap
        feedStockMap = buildSurfaceInProcessStockMap(stockInputs)
      }
    }

    const chipLoadOutcome = applyChipLoadTail(finalMoves, feedInputs, feedHeightMap, feedStockMap)
    if (chipLoadOutcome.aborted) return chipLoadOutcome.aborted
    finalMoves = chipLoadOutcome.moves
    chipLoadRatioBuffer = chipLoadOutcome.chipLoadRatioBuffer
  }

  let ballContactTelemetry: BallContactTelemetry | undefined
  if (isBallContactSupportedTool(tool) && finalMoves.length > 0) {
    const ballContactInput = buildBallContactInput(finalMoves, parallelStepoverRatioAtMove, chipLoadRatioBuffer)
    if (options?.onDeferBallContactInput) {
      options.onDeferBallContactInput(ballContactInput, effectiveToolTipRadius(tool))
    } else {
      ballContactTelemetry = analyzeBallContact(ballContactInput)
    }
  }

  return finishOutput(finalMoves, strategyResult.stepLevels, ballContactTelemetry)
}
