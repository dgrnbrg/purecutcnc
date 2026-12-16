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

import ClipperLib from 'clipper-lib'
import type { Point, Project } from '../../types/project'
import type { Operation } from '../../types/project'
import type { ClipperPath, PocketToolpathResult, ResolvedPocketRegion, ToolpathBounds, ToolpathMove, ToolpathPoint } from './types'
import { packToolpathMoves8, unpackToolpathMoves8 } from './packedMoveBuffers'
import type { ToolpathWarning } from './warningCodes'
import { createEntryPolicy, withEntryStartZ, withEntryHandoffFeedScale } from './entry'
import {
  appendResidualCoreGuides,
  applyLevelFeed,
  createPocketTrochoidalBudget,
  buildContourLoops,
  buildInsetRegions,
  buildOffsetRegionTree,
  buildPocketParallelSegments,
  contourStartPoint,
  cutOffsetRegionNode,
  engagementRadialDepth,
  hasFatalPocketTrochoidalWarning,
  orderClosedContoursGreedy,
  orderOpenSegmentsGreedy,
  orderRegionsGreedy,
  resolveSlotFeedScale,
  resolveTrochoidalClearing,
  retractToSafe,
  rotateContourToNearestEntry,
  toClosedCutMoves,
  toOpenCutMoves,
  transitionToCutEntry,
  updateBounds,
  SLOT_FEED_ADJACENCY_FACTOR,
  SLOT_FEED_ENGAGEMENT_FACTOR,
  SLOT_FEED_OWN_TRAIL_FACTOR,
  type OffsetRegionNode,
} from './pocket'
import { cornerSmoothingRadius } from './offsetSmoothing'
import { offsetClipperPaths, segmentInsideClipperPaths } from './modelProtection'
import {
  collectPocketRegionContours,
  resolve3DSurfaceStepdown,
  resolve3DSurfaceStepdownAsync,
  type Resolved3DSurfaceStepdown,
} from './surfaceStepdown3d'
import { restoreCurveChords, serializeCurveChords, type CurveClipperOptions, type SerializedCurveChord } from './curveChordEvidence'

const ROUGH_CLIPPER_OPTIONS: CurveClipperOptions = { useClipper2Wasm: true }
import type { ComputeJob, ComputeKernelInstance } from '../computePool/protocol'
import {
  SURFACE_KERNEL_IDS,
  createChunkedSurfaceJobs,
  runSurfaceKernelBatch,
  type SurfaceComputePoolProvider,
} from './surfaceParallelKernels'
import type { TrochoidalOperationBudget } from './trochoidalPath'
import { areaCoverage, effectivePocketPattern, usesTangentLinks } from './pocketPatterns'
import { pocketTangentLinkOptions } from './tangentLink'
import {
  beginXyLeadLevel,
  resolveXyLeadOptions,
  roughingRingIsTheFinishedWall,
  warnXyLeadDeclined,
} from './xyLead'
import { planSeedCircles, seedCircleContours, seedStartRadius } from './seedClearing'
import { applyContourDirection, DEFAULT_CLIPPER_SCALE, getOperationClearance } from './geometry'
import { EngagementTelemetryAccumulator, nominalEngagement } from './engagement'
import { appendUniqueWarning } from './warningDedup'
import { isFeatureFirst, perFeatureOperations, mergePocketToolpathResults } from './multiFeature'
import { createSharedEngagementTelemetry } from './pocket'
import { resolvedFeatureMap } from '../../store/helpers/resolveFeatures'
import { clearingControlApplies } from './clearingControls'
import { appendAll } from './appendAll'
import { barEntryStartZ } from './barSection'

/** Every closed loop of a region set, for the bar section's own tests. */
function roughRegionLoops(regions: readonly ResolvedPocketRegion[]): Point[][] {
  return regions.flatMap((region) => [region.outer, ...region.islands])
}

/**
 * Whether every part of a per-feature split would still carry a mesh to rough.
 *
 * This kind's target validity is `.some(model)` among its machining features
 * (`operationDefaults.ts:189`), so a target of one STL model plus an `add`
 * feature is legal and has always roughed as a single operation. Splitting it
 * hands one part the model and the other nothing to slice, and that part
 * resolves to `surface3dNotMesh` — a warning on an operation that plainly has
 * a mesh, raised on saved projects because `machiningOrder` is stored
 * `feature_first` by default (`operationDefaults.ts:350`).
 *
 * Region features never reach this question: `perFeatureOperations` carries
 * them into every part rather than splitting on them.
 */
function everyPartKeepsAMesh(project: Project, parts: Operation[]): boolean {
  const featuresById = resolvedFeatureMap(project)
  return parts.every((part) => part.target.source === 'features'
    && part.target.featureIds.some((featureId) => {
      const feature = featuresById.get(featureId)
      return feature?.operation === 'model' && feature.kind === 'stl'
    }))
}

export interface RoughLevelWorkerSetup {
  readonly toolRadius: number
  readonly toolDiameter: number
  readonly effectiveStepover: number
  readonly islandJoinType: number
  readonly radialLeave: number
  readonly seedStart: number
  readonly seedCircles: boolean
  readonly rasterSegments: boolean
  readonly trochoidal: boolean
  readonly pocketAngle: number
  readonly direction: 'climb' | 'conventional' | 'either'
  readonly emitMovesInWorker?: boolean
  readonly operation?: Operation
  readonly safeZ?: number
  readonly maxLinkDistance?: number
  readonly regionMasked?: boolean
  readonly smoothRadius?: number
  readonly slotScale?: number | null
  readonly slotDistance?: number
  readonly ownTrailTolerance?: number
  readonly collectEngagementSamples?: boolean
  readonly nominalEngagementRad?: number
}

interface RoughLevelWorkerItem {
  readonly levelIndex: number
  readonly z?: number
  readonly startAnchor?: Point | null
  readonly rasterEntryStartZ?: number
  readonly regionEntryStartZs?: readonly number[]
  readonly clearablePaths: ClipperPath[]
  readonly clearableChords?: SerializedCurveChord[]
  readonly insetRegions: ResolvedPocketRegion[]
  readonly insetRegionChords?: SerializedCurveChord[]
}

export interface RoughLevelWorkerJob {
  readonly items: readonly RoughLevelWorkerItem[]
}

interface RoughRegionOffsetPlan {
  readonly baseTree: OffsetRegionNode | null
  readonly baseTreeChords?: SerializedCurveChord[]
  readonly seedStacks: Array<{
    readonly island: Point[]
    readonly circles: Point[][]
  }>
  readonly seedStackChords?: SerializedCurveChord[]
  readonly seededChildren: OffsetRegionNode['children'] | null
  readonly seededChildrenChords?: SerializedCurveChord[]
  readonly rasterBoundaryContours?: Point[][]
  readonly rasterBoundaryChords?: SerializedCurveChord[]
  readonly rasterSegments?: Point[][]
}

interface RoughLevelPlanOutput {
  readonly levelIndex: number
  readonly safeLinkPaths: ClipperPath[]
  readonly safeLinkChords?: SerializedCurveChord[]
  readonly regionPlans: RoughRegionOffsetPlan[]
  readonly directMoves?: ToolpathMove[]
  readonly packedKinds?: Uint8Array
  readonly packedCoords?: Float64Array
  readonly moveSources?: ReadonlyArray<readonly [number, string]>
  readonly warnings?: ToolpathWarning[]
  readonly engagementSamples?: Float64Array
}

export interface RoughLevelWorkerResult {
  readonly items: RoughLevelPlanOutput[]
}

function collectOffsetTreeContours(nodes: readonly OffsetRegionNode[], out: object[][] = []): object[][] {
  for (let i = 0; i < nodes.length; i += 1) {
    const node = nodes[i]
    out.push(node.region.outer)
    appendAll(out, node.region.islands)
    if (node.children.length > 0) collectOffsetTreeContours(node.children, out)
  }
  return out
}

function collectSeedStacksContours(
  stacks: readonly { readonly island: Point[]; readonly circles: Point[][] }[],
): object[][] {
  const out: object[][] = []
  for (let i = 0; i < stacks.length; i += 1) {
    out.push(stacks[i].island)
    appendAll(out, stacks[i].circles)
  }
  return out
}

function computeRoughLevelPlan(
  item: RoughLevelWorkerItem,
  setup: RoughLevelWorkerSetup,
  serializeChords = false,
): RoughLevelPlanOutput {
  const safeLinkPaths = offsetClipperPaths(item.clearablePaths, -setup.toolRadius, ROUGH_CLIPPER_OPTIONS)
  const regionPlans: RoughRegionOffsetPlan[] = []
  if (setup.rasterSegments && !setup.trochoidal) {
    for (let ri = 0; ri < item.insetRegions.length; ri += 1) {
      const region = item.insetRegions[ri]
      const rasterBoundaryContours = applyContourDirection(buildContourLoops([region]), setup.direction)
      const rasterBoundaryChords = serializeChords ? serializeCurveChords(rasterBoundaryContours) : undefined
      const rasterSegments = buildPocketParallelSegments([region], setup.effectiveStepover, setup.pocketAngle)
      regionPlans.push({
        baseTree: null,
        seedStacks: [],
        seededChildren: null,
        rasterBoundaryContours,
        ...(rasterBoundaryChords && rasterBoundaryChords.length > 0 ? { rasterBoundaryChords } : {}),
        rasterSegments,
      })
    }
  } else if (!setup.rasterSegments && !setup.trochoidal) {
    for (let ri = 0; ri < item.insetRegions.length; ri += 1) {
      const region = item.insetRegions[ri]
      const plans = setup.seedCircles && setup.seedStart > 0
        ? planSeedCircles(region, setup.seedStart, setup.effectiveStepover, setup.toolDiameter, setup.radialLeave)
        : []
      if (plans.length === 0) {
        const baseTree = buildOffsetRegionTree(region, setup.effectiveStepover, setup.islandJoinType, ROUGH_CLIPPER_OPTIONS)
        const baseTreeChords = serializeChords ? serializeCurveChords(collectOffsetTreeContours([baseTree])) : undefined
        regionPlans.push({
          baseTree,
          ...(baseTreeChords && baseTreeChords.length > 0 ? { baseTreeChords } : {}),
          seedStacks: [],
          seededChildren: null,
        })
      } else {
        const seedStacks = plans.map((plan) => ({
          island: plan.island,
          circles: applyContourDirection(
            seedCircleContours(plan, setup.effectiveStepover),
            setup.direction,
          ),
        }))
        const seededTree = buildOffsetRegionTree(
          { ...region, islands: [...region.islands, ...plans.map((plan) => plan.island)] },
          setup.effectiveStepover,
          setup.islandJoinType,
          ROUGH_CLIPPER_OPTIONS,
        )
        const seedStackChords = serializeChords ? serializeCurveChords(collectSeedStacksContours(seedStacks)) : undefined
        const seededChildrenChords = serializeChords
          ? serializeCurveChords(collectOffsetTreeContours(seededTree.children))
          : undefined
        regionPlans.push({
          baseTree: null,
          seedStacks,
          ...(seedStackChords && seedStackChords.length > 0 ? { seedStackChords } : {}),
          seededChildren: seededTree.children,
          ...(seededChildrenChords && seededChildrenChords.length > 0 ? { seededChildrenChords } : {}),
        })
      }
    }
  }
  const safeLinkChords = serializeChords ? serializeCurveChords(safeLinkPaths) : undefined
  return {
    levelIndex: item.levelIndex,
    safeLinkPaths,
    ...(safeLinkChords && safeLinkChords.length > 0 ? { safeLinkChords } : {}),
    regionPlans,
  }
}

function prepareRoughLevelContext(
  operation: Operation,
  toolRadius: number,
  toolDiameter: number,
  effectiveStepover: number,
  regionMasked: boolean,
  insetRegions: ResolvedPocketRegion[],
  safeLinkPaths: ClipperPath[],
  currentPosition: ToolpathPoint | null,
  warnings: ToolpathWarning[],
) {
  const safeLinkSampleSpacing = Math.max(toolRadius * 0.5, effectiveStepover * 0.25)
  const safeLinkCheck = safeLinkPaths.length > 0
    ? (from: ToolpathPoint, to: ToolpathPoint): boolean =>
        segmentInsideClipperPaths(safeLinkPaths, from, to, safeLinkSampleSpacing)
    : undefined
  const regionIndexByRef = new Map<ResolvedPocketRegion, number>()
  for (let ri = 0; ri < insetRegions.length; ri += 1) regionIndexByRef.set(insetRegions[ri], ri)
  const orderedRegions = orderRegionsGreedy(insetRegions, currentPosition ? { x: currentPosition.x, y: currentPosition.y } : null)
  const levelTangentLink = usesTangentLinks(operation.kind, operation.pocketPattern) && operation.roundLinkCorners
    ? pocketTangentLinkOptions(operation.roundLinkCorners, toolDiameter, insetRegions)
    : undefined
  const warn = (warning: ToolpathWarning): void => appendUniqueWarning(warnings, warning)
  const levelXyLead = !roughingRingIsTheFinishedWall(operation)
    ? undefined
    : beginXyLeadLevel(resolveXyLeadOptions(operation, toolDiameter, insetRegions, regionMasked, warn), warn)
  return { safeLinkCheck, regionIndexByRef, orderedRegions, levelTangentLink, levelXyLead }
}

function makeRoughWallCleanup(operation: Operation, toolRadius: number, warnings: ToolpathWarning[]) {
  const wallCleanup = clearingControlApplies(operation.kind, 'cleanWallCorners')
    && operation.roundOutsideCorners && operation.cleanWallCorners === true
    ? { enabled: true as const, onFallback: (): void => appendUniqueWarning(warnings, { code: 'pocketWallCornerCleanupFallback' }) }
    : undefined
  return { wallCleanup, wallCleanupToolRadius: wallCleanup ? toolRadius : undefined }
}

function makeRoughEntryPolicy(
  operation: Operation,
  toolDiameter: number,
  regions: ResolvedPocketRegion[],
  slotScale: number | null,
  entryStartZ: number,
  warnings: ToolpathWarning[],
) {
  return withEntryStartZ(
    withEntryHandoffFeedScale(
      createEntryPolicy(operation, toolDiameter, regions, (w) => appendUniqueWarning(warnings, w)),
      slotScale,
    ),
    entryStartZ,
  )
}

function emitRoughRasterRegions(
  moves: ToolpathMove[],
  startPosition: ToolpathPoint | null,
  levelZ: number,
  safeZ: number,
  maxLinkDistance: number,
  setup: Pick<RoughLevelWorkerSetup, 'toolDiameter' | 'effectiveStepover' | 'pocketAngle' | 'direction'>,
  regionMasked: boolean,
  operation: Operation,
  slotScale: number | null,
  entryStartZ: number,
  ctx: ReturnType<typeof prepareRoughLevelContext>,
  regionPlans: readonly RoughRegionOffsetPlan[],
  warnings: ToolpathWarning[],
): { readonly position: ToolpathPoint | null; readonly emitted: boolean } {
  let currentPosition = startPosition
  const boundaryContours: Point[][] = []
  const segments: Point[][] = []
  for (let orderedIdx = 0; orderedIdx < ctx.orderedRegions.length; orderedIdx += 1) {
    const region = ctx.orderedRegions[orderedIdx]
    const regionPlan = regionPlans[ctx.regionIndexByRef.get(region) ?? 0]
    appendAll(
      boundaryContours,
      regionPlan?.rasterBoundaryContours ?? applyContourDirection(buildContourLoops([region]), setup.direction),
    )
    const regionSegs = regionPlan?.rasterSegments
      ?? buildPocketParallelSegments([region], setup.effectiveStepover, setup.pocketAngle)
    const flipParity = orderedIdx % 2 === 1
    for (let si = 0; si < regionSegs.length; si += 1) {
      segments.push(flipParity ? [...regionSegs[si]].reverse() : regionSegs[si])
    }
  }
  if (boundaryContours.length === 0 && segments.length === 0) return { position: currentPosition, emitted: false }
  const entryPolicy = makeRoughEntryPolicy(operation, setup.toolDiameter, [...ctx.orderedRegions], slotScale, entryStartZ, warnings)
  warnXyLeadDeclined(operation, false, regionMasked, (w) => appendUniqueWarning(warnings, w))

  for (const contour of orderClosedContoursGreedy(boundaryContours, currentPosition ? { x: currentPosition.x, y: currentPosition.y } : null)) {
    currentPosition = transitionToCutEntry(moves, currentPosition, contourStartPoint(contour, levelZ), safeZ, maxLinkDistance, ctx.safeLinkCheck, entryPolicy)
    const cutMoves = toClosedCutMoves(contour, levelZ)
    appendAll(moves, cutMoves)
    currentPosition = cutMoves.at(-1)?.to ?? currentPosition
  }
  for (const segment of orderOpenSegmentsGreedy(segments, currentPosition ? { x: currentPosition.x, y: currentPosition.y } : null)) {
    currentPosition = transitionToCutEntry(moves, currentPosition, contourStartPoint(segment, levelZ), safeZ, maxLinkDistance, ctx.safeLinkCheck, entryPolicy)
    const cutMoves = toOpenCutMoves(segment, levelZ)
    appendAll(moves, cutMoves)
    currentPosition = cutMoves.at(-1)?.to ?? currentPosition
  }
  return { position: currentPosition, emitted: true }
}

function emitRoughOffsetOrSeededRegion(
  moves: ToolpathMove[],
  startPosition: ToolpathPoint | null,
  region: ResolvedPocketRegion,
  regionPlan: RoughRegionOffsetPlan,
  levelZ: number,
  safeZ: number,
  maxLinkDistance: number,
  setup: Pick<RoughLevelWorkerSetup, 'effectiveStepover' | 'islandJoinType' | 'direction' | 'smoothRadius' | 'seedCircles' | 'seedStart'>,
  ctx: ReturnType<typeof prepareRoughLevelContext>,
  entryPolicy: ReturnType<typeof withEntryStartZ>,
  wallCleanup: { readonly enabled: true; readonly onFallback: () => void } | undefined,
  wallCleanupToolRadius: number | undefined,
): ToolpathPoint | null {
  let currentPosition = startPosition
  const nodeOptions = {
    direction: setup.direction,
    safeLinkCheck: ctx.safeLinkCheck,
    loops: 'all' as const,
    smoothRadius: setup.smoothRadius,
    depth: 0,
    entryPolicy,
    tangentLink: ctx.levelTangentLink,
    wallCleanup,
    toolRadius: wallCleanupToolRadius,
    xyLead: ctx.levelXyLead,
  }
  const seedStacks = setup.seedCircles && setup.seedStart > 0 ? regionPlan.seedStacks : []
  if (seedStacks.length === 0) {
    return cutOffsetRegionNode(
      moves,
      regionPlan.baseTree ?? buildOffsetRegionTree(region, setup.effectiveStepover, setup.islandJoinType, ROUGH_CLIPPER_OPTIONS),
      levelZ, safeZ, maxLinkDistance, currentPosition, 'outer-first', nodeOptions,
    )
  }
  for (const stack of seedStacks) {
    currentPosition = retractToSafe(moves, currentPosition, safeZ)
    let previousCircleEnd: ToolpathPoint | null = null
    for (const baseCircle of stack.circles) {
      const circle = rotateContourToNearestEntry(baseCircle, previousCircleEnd ?? currentPosition)
      currentPosition = transitionToCutEntry(moves, currentPosition, contourStartPoint(circle, levelZ), safeZ, maxLinkDistance, undefined, entryPolicy)
      const circleMoves = toClosedCutMoves(circle, levelZ)
      appendAll(moves, circleMoves)
      currentPosition = circleMoves.at(-1)?.to ?? currentPosition
      previousCircleEnd = currentPosition
    }
  }
  return cutOffsetRegionNode(moves, { region, children: regionPlan.seededChildren ?? [] }, levelZ, safeZ, maxLinkDistance, currentPosition, 'outer-first', nodeOptions)
}

function emitNonTrochoidalRoughLevel(
  item: RoughLevelWorkerItem,
  setup: RoughLevelWorkerSetup,
  packMoves = true,
): RoughLevelPlanOutput {
  const operation = setup.operation!
  const safeZ = setup.safeZ!
  const maxLinkDistance = setup.maxLinkDistance!
  const regionMasked = setup.regionMasked ?? false
  const slotScale = setup.slotScale ?? null
  const slotDistance = setup.slotDistance ?? 0
  const ownTrailTolerance = setup.ownTrailTolerance ?? 0
  const levelZ = item.z ?? 0
  const levelPlan = computeRoughLevelPlan(item, setup, false)
  const levelMoves: ToolpathMove[] = []
  const levelWarnings: ToolpathWarning[] = []
  const levelTelemetry = setup.collectEngagementSamples
    ? new EngagementTelemetryAccumulator(setup.nominalEngagementRad ?? Math.PI)
    : null
  const { wallCleanup, wallCleanupToolRadius } = makeRoughWallCleanup(operation, setup.toolRadius, levelWarnings)
  let currentPosition: ToolpathPoint | null = item.startAnchor ? { x: item.startAnchor.x, y: item.startAnchor.y, z: safeZ } : null
  const ctx = prepareRoughLevelContext(
    operation, setup.toolRadius, setup.toolDiameter, setup.effectiveStepover,
    regionMasked, item.insetRegions, levelPlan.safeLinkPaths, currentPosition, levelWarnings,
  )

  if (setup.rasterSegments) {
    const rasterResult = emitRoughRasterRegions(
      levelMoves, currentPosition, levelZ, safeZ, maxLinkDistance, setup, regionMasked,
      operation, slotScale, item.rasterEntryStartZ ?? safeZ, ctx, levelPlan.regionPlans, levelWarnings,
    )
    currentPosition = rasterResult.position
    if (rasterResult.emitted) {
      applyLevelFeed(levelMoves, 0, operation, slotScale, slotDistance, ownTrailTolerance, setup.toolDiameter, setup.effectiveStepover, levelTelemetry)
    }
  } else {
    for (const region of ctx.orderedRegions) {
      const origRegionIdx = ctx.regionIndexByRef.get(region) ?? 0
      const entryPolicy = makeRoughEntryPolicy(
        operation, setup.toolDiameter, [region], slotScale, item.regionEntryStartZs?.[origRegionIdx] ?? safeZ, levelWarnings,
      )
      currentPosition = emitRoughOffsetOrSeededRegion(
        levelMoves, currentPosition, region, levelPlan.regionPlans[origRegionIdx], levelZ, safeZ, maxLinkDistance,
        setup, ctx, entryPolicy, wallCleanup, wallCleanupToolRadius,
      )
    }
    if (levelMoves.length > 0) {
      applyLevelFeed(levelMoves, 0, operation, slotScale, slotDistance, ownTrailTolerance, setup.toolDiameter, setup.effectiveStepover, levelTelemetry)
    }
  }

  const engagementSamples = levelTelemetry ? levelTelemetry.exportPackedSamples() : undefined
  if (!packMoves) {
    return {
      levelIndex: item.levelIndex,
      safeLinkPaths: [],
      regionPlans: [],
      directMoves: levelMoves,
      warnings: levelWarnings,
      ...(engagementSamples && engagementSamples.length > 0 ? { engagementSamples } : {}),
    }
  }
  const packed = packToolpathMoves8(levelMoves)
  return {
    levelIndex: item.levelIndex,
    safeLinkPaths: [],
    regionPlans: [],
    packedKinds: packed.packedKinds,
    packedCoords: packed.packedCoords,
    ...(packed.moveSources ? { moveSources: packed.moveSources } : {}),
    warnings: levelWarnings,
    ...(engagementSamples && engagementSamples.length > 0 ? { engagementSamples } : {}),
  }
}

export function createRoughLevelKernelInstance(
  setup: RoughLevelWorkerSetup,
): ComputeKernelInstance<RoughLevelWorkerJob, RoughLevelWorkerResult> {
  return {
    run(jobs) {
      return jobs.map((job) => ({
        jobIndex: job.jobIndex,
        payload: {
          items: job.payload.items.map((item) => {
            restoreCurveChords(item.clearablePaths, item.clearableChords)
            restoreCurveChords(collectPocketRegionContours(item.insetRegions), item.insetRegionChords)
            if (setup.emitMovesInWorker && !setup.trochoidal) {
              return emitNonTrochoidalRoughLevel(item, setup)
            }
            return computeRoughLevelPlan(item, setup, true)
          }),
        },
      }))
    },
  }
}

function batchRoughLevelJobs(
  items: readonly RoughLevelWorkerItem[],
): ComputeJob<RoughLevelWorkerJob>[] {
  return createChunkedSurfaceJobs(items, 24, (chunk) => ({ items: chunk }))
}

interface RoughSurfaceAsyncOptions {
  readonly surfaceBatchPool?: SurfaceComputePoolProvider
  readonly contextKey?: string
  readonly signal?: AbortSignal
}

function finalizeMultiFeatureRough(
  operationId: string,
  results: readonly PocketToolpathResult[],
  isTrochoidal: boolean,
  sharedTelemetry: EngagementTelemetryAccumulator | null,
): PocketToolpathResult {
  // A target that failed closed must not be silently skipped while its
  // neighbours are cut; multi-target trochoidal stays atomic.
  if (isTrochoidal && results.some((part) => hasFatalPocketTrochoidalWarning(part.warnings))) {
    return {
      operationId,
      moves: [],
      warnings: results.flatMap((part) => part.warnings),
      bounds: null,
      stepLevels: [],
      ...(sharedTelemetry ? { engagementTelemetry: sharedTelemetry.toTelemetry() } : {}),
    }
  }
  const merged = mergePocketToolpathResults(operationId, [...results], { orderBlocks: 'nearest' })
  return sharedTelemetry
    ? { ...merged, engagementTelemetry: sharedTelemetry.toTelemetry() }
    : merged
}

export function generateRoughSurfaceToolpath(
  project: Project,
  operation: Operation,
): PocketToolpathResult {
  const featureFirstParts = isFeatureFirst(operation, project)
    ? perFeatureOperations(operation, project)
    : []
  const isTrochoidal = areaCoverage(effectivePocketPattern(operation.kind, operation.pocketPattern)).trochoidal
  if (featureFirstParts.length > 1 && everyPartKeepsAMesh(project, featureFirstParts)) {
    const sharedTelemetry = createSharedEngagementTelemetry(project, operation)
    // One ceiling per operation, drawn on by every target — the reason
    // planning/TROCHOIDAL_EDGE_DESIGN.md § Machining order gives.
    const sharedTrochoidalBudget = isTrochoidal ? createPocketTrochoidalBudget() : null
    const results = featureFirstParts.map((subOp) =>
      generateRoughSurfaceToolpathSingle(project, subOp, sharedTelemetry, sharedTrochoidalBudget))
    return finalizeMultiFeatureRough(operation.id, results, isTrochoidal, sharedTelemetry)
  }
  return generateRoughSurfaceToolpathSingle(
    project,
    operation,
    undefined,
    isTrochoidal ? createPocketTrochoidalBudget() : null,
  )
}

export async function generateRoughSurfaceToolpathAsync(
  project: Project,
  operation: Operation,
  sharedTelemetry?: EngagementTelemetryAccumulator | null,
  trochoidalBudget: TrochoidalOperationBudget | null = null,
  options?: RoughSurfaceAsyncOptions,
): Promise<PocketToolpathResult> {
  if (!options?.surfaceBatchPool) {
    return sharedTelemetry !== undefined || trochoidalBudget !== null
      ? generateRoughSurfaceToolpathSingle(project, operation, sharedTelemetry, trochoidalBudget)
      : generateRoughSurfaceToolpath(project, operation)
  }
  const featureFirstParts = sharedTelemetry === undefined && trochoidalBudget === null
    && isFeatureFirst(operation, project)
    ? perFeatureOperations(operation, project)
    : []
  const isTrochoidal = areaCoverage(effectivePocketPattern(operation.kind, operation.pocketPattern)).trochoidal
  if (featureFirstParts.length > 1 && everyPartKeepsAMesh(project, featureFirstParts)) {
    const opTelemetry = createSharedEngagementTelemetry(project, operation)
    const sharedTrochoidalBudget = isTrochoidal ? createPocketTrochoidalBudget() : null
    const results: PocketToolpathResult[] = []
    for (const subOp of featureFirstParts) {
      results.push(await generateRoughSurfaceToolpathSingleAsync(
        project,
        subOp,
        opTelemetry,
        sharedTrochoidalBudget,
        options,
      ))
    }
    return finalizeMultiFeatureRough(operation.id, results, isTrochoidal, opTelemetry)
  }
  return generateRoughSurfaceToolpathSingleAsync(
    project,
    operation,
    sharedTelemetry,
    trochoidalBudget ?? (isTrochoidal ? createPocketTrochoidalBudget() : null),
    options,
  )
}

function generateRoughSurfaceToolpathSingle(
  project: Project,
  operation: Operation,
  sharedTelemetry?: EngagementTelemetryAccumulator | null,
  trochoidalBudget: TrochoidalOperationBudget | null = null,
): PocketToolpathResult {
  return runRoughSurfaceSinglePipeline(
    project,
    operation,
    sharedTelemetry,
    trochoidalBudget,
    false,
    undefined,
  ) as PocketToolpathResult
}

async function generateRoughSurfaceToolpathSingleAsync(
  project: Project,
  operation: Operation,
  sharedTelemetry: EngagementTelemetryAccumulator | null | undefined,
  trochoidalBudget: TrochoidalOperationBudget | null,
  options: RoughSurfaceAsyncOptions,
): Promise<PocketToolpathResult> {
  return await (runRoughSurfaceSinglePipeline(
    project,
    operation,
    sharedTelemetry,
    trochoidalBudget,
    true,
    options,
  ) as Promise<PocketToolpathResult>)
}

function runRoughSurfaceSinglePipeline(
  project: Project,
  operation: Operation,
  sharedTelemetry: EngagementTelemetryAccumulator | null | undefined,
  trochoidalBudget: TrochoidalOperationBudget | null,
  runAsync: boolean,
  options: RoughSurfaceAsyncOptions | undefined,
): PocketToolpathResult | Promise<PocketToolpathResult> {
  const surfaceBatchPool = options?.surfaceBatchPool
  const stepdownOptions = {
    operationLabel: 'Rough surface',
    surfaceBatchPool,
    contextKey: options?.contextKey,
    signal: options?.signal,
  }
  const continueAfterStepdown = (
    resolvedResult: Awaited<ReturnType<typeof resolve3DSurfaceStepdownAsync>>,
  ): PocketToolpathResult | Promise<PocketToolpathResult> => {
    if (!resolvedResult.ok) {
      return resolvedResult.result
    }
    const { resolved } = resolvedResult
    const coverage = areaCoverage(effectivePocketPattern(operation.kind, operation.pocketPattern))
    const radialLeave = Math.max(0, operation.stockToLeaveRadial)
    const seedStart = coverage.seedCircles ? seedStartRadius(operation, resolved.tool.radius) : 0
    const islandJoinType = operation.roundOutsideCorners
      ? ClipperLib.JoinType.jtRound
      : ClipperLib.JoinType.jtMiter
    const smoothRadius = cornerSmoothingRadius(
      operation.roundOutsideCorners,
      resolved.tool.radius,
      resolved.effectiveStepover,
    )
    const slotScale = resolveSlotFeedScale(operation)
    const slotDistance = Math.max(
      resolved.tool.diameter * SLOT_FEED_ENGAGEMENT_FACTOR,
      resolved.effectiveStepover * SLOT_FEED_ADJACENCY_FACTOR,
    )
    const ownTrailTolerance = resolved.effectiveStepover * SLOT_FEED_OWN_TRAIL_FACTOR
    const nominalEngagementRad = nominalEngagement(
      Math.max(engagementRadialDepth(operation, resolved.tool.diameter), 1 / DEFAULT_CLIPPER_SCALE),
      resolved.tool.radius,
    )
    const collectEngagementSamples = sharedTelemetry !== undefined
      ? sharedTelemetry !== null
      : operation.pocketFeedReduction === 'engagement'
    const emitMovesInWorker = !coverage.trochoidal

    const levelSetup: RoughLevelWorkerSetup = {
      toolRadius: resolved.tool.radius,
      toolDiameter: resolved.tool.diameter,
      effectiveStepover: resolved.effectiveStepover,
      islandJoinType,
      radialLeave,
      seedStart,
      seedCircles: coverage.seedCircles,
      rasterSegments: coverage.rasterSegments,
      trochoidal: coverage.trochoidal,
      pocketAngle: operation.pocketAngle,
      direction: resolved.direction,
      emitMovesInWorker,
      ...(emitMovesInWorker ? {
        operation,
        safeZ: resolved.safeZ,
        maxLinkDistance: resolved.maxLinkDistance,
        regionMasked: resolved.regionMasked,
        smoothRadius,
        slotScale,
        slotDistance,
        ownTrailTolerance,
        collectEngagementSamples,
        nominalEngagementRad,
      } : {}),
    }

    const dispatchRoughLevelsToWorkers =
      Boolean(runAsync && surfaceBatchPool)
      && resolved.levels.length >= 2

    const clearance = emitMovesInWorker ? getOperationClearance(project) : 0
    let anchorHint: Point | null = null
    const levelWorkItems: RoughLevelWorkerItem[] = resolved.levels.map((level, levelIndex) => {
      const startAnchor = anchorHint
      let rasterEntryStartZ: number | undefined
      let regionEntryStartZs: number[] | undefined
      if (emitMovesInWorker) {
        const orderedForAnchor = orderRegionsGreedy(level.insetRegions, startAnchor)
        if (coverage.rasterSegments && orderedForAnchor.length > 0) {
          rasterEntryStartZ = barEntryStartZ(
            project,
            level.z,
            roughRegionLoops(orderedForAnchor),
            clearance,
            resolved.safeZ,
            resolved.tool.diameter / 2,
          )
        } else if (!coverage.rasterSegments && level.insetRegions.length > 0) {
          regionEntryStartZs = level.insetRegions.map((reg) =>
            barEntryStartZ(
              project,
              level.z,
              roughRegionLoops([reg]),
              clearance,
              resolved.safeZ,
              resolved.tool.diameter / 2,
            ),
          )
        }
        if (orderedForAnchor.length > 0) {
          const lastOuter = orderedForAnchor[orderedForAnchor.length - 1].outer
          if (lastOuter.length > 0) {
            anchorHint = { x: lastOuter[0].x, y: lastOuter[0].y }
          }
        }
      }

      if (!dispatchRoughLevelsToWorkers) {
        return {
          levelIndex,
          z: level.z,
          startAnchor,
          ...(rasterEntryStartZ !== undefined ? { rasterEntryStartZ } : {}),
          ...(regionEntryStartZs !== undefined ? { regionEntryStartZs } : {}),
          clearablePaths: level.clearablePaths,
          insetRegions: level.insetRegions,
        }
      }
      const clearableChords = serializeCurveChords(level.clearablePaths)
      const insetRegionChords = serializeCurveChords(collectPocketRegionContours(level.insetRegions))
      return {
        levelIndex,
        z: level.z,
        startAnchor,
        ...(rasterEntryStartZ !== undefined ? { rasterEntryStartZ } : {}),
        ...(regionEntryStartZs !== undefined ? { regionEntryStartZs } : {}),
        clearablePaths: level.clearablePaths,
        ...(clearableChords.length > 0 ? { clearableChords } : {}),
        insetRegions: level.insetRegions,
        ...(insetRegionChords.length > 0 ? { insetRegionChords } : {}),
      }
    })

    if (dispatchRoughLevelsToWorkers && surfaceBatchPool) {
      const jobs = batchRoughLevelJobs(levelWorkItems)
      const opSig = emitMovesInWorker
        ? `|em=1|sz=${resolved.safeZ}|ml=${resolved.maxLinkDistance}|rm=${resolved.regionMasked ? 1 : 0}|sr=${smoothRadius ?? 0}|sl=${slotScale ?? 'n'}|sd=${slotDistance}|ot=${ownTrailTolerance}|ce=${collectEngagementSamples ? 1 : 0}|ne=${nominalEngagementRad}|es=${operation.entryStrategy ?? ''}|era=${operation.entryRampAngle ?? ''}|ehd=${operation.entryHelixDiameterPercent ?? ''}|rlc=${operation.roundLinkCorners ? 1 : 0}|cwc=${operation.cleanWallCorners ? 1 : 0}|xyl=${operation.xyLeadStrategy ?? ''}|pfr=${operation.pocketFeedReduction ?? ''}|cf=${operation.feed ?? ''}|pf=${operation.plungeFeed ?? ''}`
        : ''
      const roughContextKey = `${options?.contextKey ?? operation.id}|rough|r=${levelSetup.toolRadius}|d=${levelSetup.toolDiameter}|so=${levelSetup.effectiveStepover}|jt=${levelSetup.islandJoinType}|rl=${levelSetup.radialLeave}|ss=${levelSetup.seedStart}|sc=${levelSetup.seedCircles ? 1 : 0}|rs=${levelSetup.rasterSegments ? 1 : 0}|tr=${levelSetup.trochoidal ? 1 : 0}|pa=${levelSetup.pocketAngle}|dir=${levelSetup.direction}${opSig}`
      return runSurfaceKernelBatch(
        surfaceBatchPool,
        SURFACE_KERNEL_IDS.roughLevelClear,
        levelSetup,
        jobs,
        createRoughLevelKernelInstance,
        { contextKey: roughContextKey, signal: options?.signal },
      ).then((jobResults) => {
        if (emitMovesInWorker) {
          const orderedOutputs = new Array<RoughLevelPlanOutput>(resolved.levels.length)
          for (let i = 0; i < jobResults.length; i += 1) {
            for (const plan of jobResults[i].payload.items) {
              orderedOutputs[plan.levelIndex] = plan
            }
          }
          return stitchEmittedRoughLevels(resolved, orderedOutputs, sharedTelemetry, collectEngagementSamples, nominalEngagementRad)
        }
        const levelPlans = new Array<RoughLevelPlanOutput>(resolved.levels.length)
        for (let i = 0; i < jobResults.length; i += 1) {
          for (const plan of jobResults[i].payload.items) {
            restoreCurveChords(plan.safeLinkPaths, plan.safeLinkChords)
            for (const rp of plan.regionPlans) {
              if (rp.baseTree && rp.baseTreeChords) {
                restoreCurveChords(collectOffsetTreeContours([rp.baseTree]), rp.baseTreeChords)
              }
              if (rp.seedStacks.length > 0 && rp.seedStackChords) {
                restoreCurveChords(collectSeedStacksContours(rp.seedStacks), rp.seedStackChords)
              }
              if (rp.seededChildren && rp.seededChildrenChords) {
                restoreCurveChords(collectOffsetTreeContours(rp.seededChildren), rp.seededChildrenChords)
              }
              if (rp.rasterBoundaryContours && rp.rasterBoundaryChords) {
                restoreCurveChords(rp.rasterBoundaryContours, rp.rasterBoundaryChords)
              }
            }
            levelPlans[plan.levelIndex] = plan
          }
        }
        return emitRoughSurfaceFromPlans(project, operation, resolved, levelPlans, sharedTelemetry, trochoidalBudget)
      })
    }
    if (emitMovesInWorker) {
      const emittedOutputs = levelWorkItems.map((item) => emitNonTrochoidalRoughLevel(item, levelSetup, false))
      return stitchEmittedRoughLevels(resolved, emittedOutputs, sharedTelemetry, collectEngagementSamples, nominalEngagementRad)
    }
    const levelPlans = levelWorkItems.map((item) => computeRoughLevelPlan(item, levelSetup))
    return emitRoughSurfaceFromPlans(project, operation, resolved, levelPlans, sharedTelemetry, trochoidalBudget)
  }

  if (runAsync && surfaceBatchPool) {
    return resolve3DSurfaceStepdownAsync(project, operation, stepdownOptions).then(continueAfterStepdown)
  }
  return continueAfterStepdown(resolve3DSurfaceStepdown(project, operation, stepdownOptions))
}

function stitchEmittedRoughLevels(
  resolved: Resolved3DSurfaceStepdown,
  levelOutputs: readonly RoughLevelPlanOutput[],
  sharedTelemetry: EngagementTelemetryAccumulator | null | undefined,
  collectEngagementSamples: boolean,
  nominalEngagementRad: number,
): PocketToolpathResult {
  const allMoves: ToolpathMove[] = []
  const allStepLevels = new Set<number>()
  const warnings = [...resolved.warnings]
  const telemetry = sharedTelemetry !== undefined
    ? sharedTelemetry
    : collectEngagementSamples
      ? new EngagementTelemetryAccumulator(nominalEngagementRad)
      : null
  const safeZ = resolved.safeZ
  let currentPosition: ToolpathPoint | null = null

  for (let levelIdx = 0; levelIdx < resolved.levels.length; levelIdx += 1) {
    const level = resolved.levels[levelIdx]
    const out = levelOutputs[levelIdx]
    allStepLevels.add(level.z)
    if (!out) continue
    if (out.warnings) {
      for (let w = 0; w < out.warnings.length; w += 1) {
        appendUniqueWarning(warnings, out.warnings[w])
      }
    }
    if (telemetry && out.engagementSamples && out.engagementSamples.length > 0) {
      telemetry.appendPackedSamples(out.engagementSamples)
    }
    const levelMoves = out.directMoves
      ?? (out.packedKinds && out.packedCoords && out.packedKinds.length > 0
        ? unpackToolpathMoves8(out.packedKinds, out.packedCoords, out.moveSources)
        : null)
    if (!levelMoves || levelMoves.length === 0) continue

    const first = levelMoves[0]
    let safeTarget: ToolpathPoint
    let sliceStart: number
    if (
      first.kind === 'rapid'
      && Math.abs(first.from.z - safeZ) <= 1e-9
      && Math.abs(first.to.z - safeZ) <= 1e-9
    ) {
      safeTarget = first.to
      sliceStart = 1
    } else {
      safeTarget = first.from
      sliceStart = 0
    }

    if (currentPosition === null) {
      allMoves.push({ kind: 'rapid', from: safeTarget, to: safeTarget })
    } else {
      const retracted = retractToSafe(allMoves, currentPosition, safeZ)!
      if (
        Math.abs(retracted.x - safeTarget.x) > 1e-9
        || Math.abs(retracted.y - safeTarget.y) > 1e-9
        || Math.abs(retracted.z - safeTarget.z) > 1e-9
      ) {
        allMoves.push({ kind: 'rapid', from: retracted, to: safeTarget })
      }
    }

    for (let mi = sliceStart; mi < levelMoves.length; mi += 1) {
      allMoves.push(levelMoves[mi])
    }
    currentPosition = allMoves[allMoves.length - 1].to
  }

  if (currentPosition && currentPosition.z !== safeZ) {
    retractToSafe(allMoves, currentPosition, safeZ)
  }

  let bounds: ToolpathBounds | null = null
  for (let i = 0; i < allMoves.length; i += 1) {
    bounds = updateBounds(bounds, allMoves[i].from)
    bounds = updateBounds(bounds, allMoves[i].to)
  }

  return {
    operationId: resolved.operationId,
    moves: allMoves,
    warnings,
    bounds,
    stepLevels: [...allStepLevels].sort((a, b) => b - a),
    ...(!sharedTelemetry && telemetry ? { engagementTelemetry: telemetry.toTelemetry() } : {}),
  }
}

function emitRoughSurfaceFromPlans(
  project: Project,
  operation: Operation,
  resolved: Resolved3DSurfaceStepdown,
  levelPlans: readonly RoughLevelPlanOutput[],
  sharedTelemetry: EngagementTelemetryAccumulator | null | undefined,
  trochoidalBudget: TrochoidalOperationBudget | null,
): PocketToolpathResult {
  const allMoves: ToolpathMove[] = []
  const allStepLevels = new Set<number>()
  const warnings = [...resolved.warnings]
  const smoothRadius = cornerSmoothingRadius(
    operation.roundOutsideCorners,
    resolved.tool.radius,
    resolved.effectiveStepover,
  )
  const islandJoinType = operation.roundOutsideCorners
    ? ClipperLib.JoinType.jtRound
    : ClipperLib.JoinType.jtMiter
  // What the stored pattern clears with (issue #618). The declared table is the
  // only gate; before it this generator hard-coded concentric rings no matter
  // what was stored — the exact panel-offers/generator-ignores split #609
  // shipped three times elsewhere.
  const coverage = areaCoverage(effectivePocketPattern(operation.kind, operation.pocketPattern))
  const radialLeave = Math.max(0, operation.stockToLeaveRadial)
  const seedStart = coverage.seedCircles ? seedStartRadius(operation, resolved.tool.radius) : 0
  // Feed reduction (issue #619). The declaration decides whether this kind
  // offers the control at all; `resolveSlotFeedScale` reads it, so there is no
  // kind test here. Both the slot classifier and the engagement quantizer live
  // in `applyLevelFeed`, applied once per cleared level over that level's own
  // moves — the same shape `surface.ts` uses.
  const slotScale = resolveSlotFeedScale(operation)
  const slotDistance = Math.max(
    resolved.tool.diameter * SLOT_FEED_ENGAGEMENT_FACTOR,
    resolved.effectiveStepover * SLOT_FEED_ADJACENCY_FACTOR,
  )
  const ownTrailTolerance = resolved.effectiveStepover * SLOT_FEED_OWN_TRAIL_FACTOR
  // Same bar as the feed decision and the feature-first path (issue #789):
  // identical to `resolved.effectiveStepover` for a contour pattern, the
  // orbit's advance for a trochoidal one.
  const telemetry = sharedTelemetry !== undefined
    ? sharedTelemetry
    : operation.pocketFeedReduction === 'engagement'
      ? new EngagementTelemetryAccumulator(nominalEngagement(
        Math.max(engagementRadialDepth(operation, resolved.tool.diameter), 1 / DEFAULT_CLIPPER_SCALE),
        resolved.tool.radius,
      ))
    : null
  const applyFeedForLevel = (startIndex: number): void => {
    applyLevelFeed(
      allMoves,
      startIndex,
      operation,
      slotScale,
      slotDistance,
      ownTrailTolerance,
      resolved.tool.diameter,
      resolved.effectiveStepover,
      telemetry,
    )
  }
  let currentPosition: ToolpathPoint | null = null

  // Wall-corner cleanup (issue #633) and redundant-loop prune gate (`pocket.ts:2044`).
  const { wallCleanup, wallCleanupToolRadius } = makeRoughWallCleanup(operation, resolved.tool.radius, warnings)
  const emitSetup = {
    toolDiameter: resolved.tool.diameter,
    effectiveStepover: resolved.effectiveStepover,
    pocketAngle: operation.pocketAngle,
    islandJoinType,
    direction: resolved.direction,
    smoothRadius,
    seedCircles: coverage.seedCircles,
    seedStart,
  }

  for (let levelIdx = 0; levelIdx < resolved.levels.length; levelIdx += 1) {
    const level = resolved.levels[levelIdx]
    const levelPlan = levelPlans[levelIdx]
    const levelStartIndex = allMoves.length
    allStepLevels.add(level.z)
    const ctx = prepareRoughLevelContext(
      operation, resolved.tool.radius, resolved.tool.diameter, resolved.effectiveStepover,
      resolved.regionMasked, level.insetRegions, levelPlan.safeLinkPaths, currentPosition, warnings,
    )

    if (coverage.rasterSegments) {
      const rasterResult = emitRoughRasterRegions(
        allMoves, currentPosition, level.z, resolved.safeZ, resolved.maxLinkDistance, emitSetup, resolved.regionMasked,
        operation, slotScale,
        barEntryStartZ(project, level.z, roughRegionLoops(ctx.orderedRegions), getOperationClearance(project), resolved.safeZ, resolved.tool.diameter / 2),
        ctx, levelPlan.regionPlans, warnings,
      )
      currentPosition = rasterResult.position
      if (!rasterResult.emitted) continue
      applyFeedForLevel(levelStartIndex)
      continue
    }

    const levelTrochoidalPlan = coverage.trochoidal
      ? resolveTrochoidalClearing({
        operation,
        toolRadius: resolved.tool.radius,
        radialLeave,
        regions: level.insetRegions,
        regionsInsetBy: resolved.tool.radius + radialLeave,
        budget: trochoidalBudget,
        warnings,
      })
      : null
    if (coverage.trochoidal && !levelTrochoidalPlan) break

    for (const region of ctx.orderedRegions) {
      const entryPolicy = makeRoughEntryPolicy(
        operation, resolved.tool.diameter, [region], slotScale,
        barEntryStartZ(project, level.z, roughRegionLoops([region]), getOperationClearance(project), resolved.safeZ, resolved.tool.diameter / 2),
        warnings,
      )
      const regionPlan = levelPlan.regionPlans[ctx.regionIndexByRef.get(region) ?? 0]

      if (levelTrochoidalPlan) {
        for (const guideRegion of buildInsetRegions(
          region,
          levelTrochoidalPlan.inset,
          ClipperLib.JoinType.jtMiter,
          islandJoinType,
          ROUGH_CLIPPER_OPTIONS,
        )) {
          const tree = buildOffsetRegionTree(guideRegion, levelTrochoidalPlan.stepover, islandJoinType, ROUGH_CLIPPER_OPTIONS)
          appendResidualCoreGuides(
            tree,
            levelTrochoidalPlan.channelWidth,
            resolved.tool.diameter,
            islandJoinType,
            ROUGH_CLIPPER_OPTIONS,
          )
          currentPosition = cutOffsetRegionNode(
            allMoves,
            tree,
            level.z,
            resolved.safeZ,
            resolved.maxLinkDistance,
            currentPosition,
            'outer-first',
            {
              direction: resolved.direction,
              safeLinkCheck: ctx.safeLinkCheck,
              loops: 'all',
              depth: 0,
              entryPolicy,
              toolRadius: wallCleanupToolRadius,
              trochoidal: levelTrochoidalPlan.ringOptions,
            },
            warnings,
          )
        }
        continue
      }

      currentPosition = emitRoughOffsetOrSeededRegion(
        allMoves, currentPosition, region, regionPlan, level.z, resolved.safeZ, resolved.maxLinkDistance,
        emitSetup, ctx, entryPolicy, wallCleanup, wallCleanupToolRadius,
      )
    }

    // After every region on this level, never per region: the classifier reads
    // the level's whole move range to decide what was already cleared.
    applyFeedForLevel(levelStartIndex)
  }

  // Fail closed. A trochoidal level that could not emit every ring has left
  // channels full, and the level below would descend into stock no orbit has
  // opened.
  if (trochoidalBudget && hasFatalPocketTrochoidalWarning(warnings)) {
    return {
      operationId: resolved.operationId,
      moves: [],
      warnings,
      bounds: null,
      stepLevels: [],
      ...(!sharedTelemetry && telemetry ? { engagementTelemetry: telemetry.toTelemetry() } : {}),
    }
  }

  if (currentPosition && currentPosition.z !== resolved.safeZ) {
    retractToSafe(allMoves, currentPosition, resolved.safeZ)
  }

  let bounds: ToolpathBounds | null = null
  for (const move of allMoves) {
    bounds = updateBounds(bounds, move.from)
    bounds = updateBounds(bounds, move.to)
  }

  return {
    operationId: resolved.operationId,
    moves: allMoves,
    warnings,
    bounds,
    stepLevels: [...allStepLevels].sort((a, b) => b - a),
    ...(!sharedTelemetry && telemetry ? { engagementTelemetry: telemetry.toTelemetry() } : {}),
  }
}
