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

import { findOperationTool } from '../../toolPolicy'
import { isBarStock } from '../../types/barStock'
import type { CutDirection, Operation, Project, SketchFeature } from '../../types/project'
import type { ClipperPath, NormalizedTool, PocketToolpathResult, ResolvedPocketRegion } from './types'
import type { ToolpathWarning } from './warningCodes'
import {
  DEFAULT_CLIPPER_SCALE,
  checkMaxCutDepthWarning,
  getOperationSafeZ,
  normalizeToolForProject,
  resolveFeatureZSpan,
} from './geometry'
import {
  buildInsetRegions,
  executeDifference,
  generateStepLevels,
  polyTreeToRegions,
} from './pocket'
import { loadSTLTransformedGeometry, type STLTransformedData } from '../csg'
import { resolvedProjectFeatures } from '../../store/helpers/resolveFeatures'
import { buildRegionMask, splitFeatureTargets } from './regions'
import { resolveRegionDomainArea } from './regionDomain'
import {
  finishModelSlabUndercutFromShadow,
  getCachedModelSliceIndex,
  modelMayHaveUndercut,
  modelSilhouetteClipperPaths,
  modelSlabUndercutShadowPaths,
  resolveClosedModelSection,
  sliceDecimationTolerance,
  type CumulativeModelKeepOutPlan,
  type ModelSection,
  type SlabUndercutShadow,
  type UndercutRasterScratch,
} from './modelSection'
import { sliceMeshAtLevelsBatch, type MeshSliceIndexHost } from './meshSlicing'
import { exactMeshBufferFingerprint } from './workerGeometryCache'
import {
  appendClampBlockedWarnings,
  buildProtectedFootprintPaths,
  calculateClipperArea,
  clampsBlockingArea,
  differenceClipperPaths,
  intersectClipperPaths,
  offsetClipperPaths,
  relatedSubtractFeatures,
  unionClipperPaths,
} from './modelProtection'
import { addFeatureTopZs, buildRetainedMaterial, containingAddFeatures, type RetainedMaterial } from './retainedMaterial'
import { appendAll } from './appendAll'
import { barSectionAtZ, clipPathsToBarSection, type BarSection } from './barSection'
import { appendUniqueWarning } from './warningDedup'
import {
  restoreCurveChords,
  serializeCurveChords,
  type CurveClipperOptions,
  type SerializedCurveChord,
} from './curveChordEvidence'

const STEPDOWN_CLIPPER_OPTIONS: CurveClipperOptions = { useClipper2Wasm: true }
import type { ComputeJob, ComputeKernelInstance } from '../computePool/protocol'
import {
  SURFACE_KERNEL_IDS,
  runSurfaceKernelBatch,
  type SurfaceComputePoolProvider,
} from './surfaceParallelKernels'

export interface Resolved3DSurfaceLevel {
  z: number
  clearablePaths: ClipperPath[]
  baseRegions: ResolvedPocketRegion[]
  insetRegions: ResolvedPocketRegion[]
  isCriticalFloorLevel: boolean
}

export interface Resolved3DSurfaceStepdown {
  operationId: string
  safeZ: number
  tool: NormalizedTool
  direction: CutDirection
  effectiveStepover: number
  maxLinkDistance: number
  /**
   * How far the level contours were pulled back from the true cross-section to
   * pay for decimation (issue #674). Consumers that measure a distance from a
   * level contour *to the model* have to add it: the contours in `levels` sit
   * that much further from the mesh than it actually is. Consumers that only
   * need containment can ignore it — the pull-back is always away from the
   * model, so anything derived by shrinking these paths is already
   * conservative.
   */
  decimationTolerance: number
  /** True when a region mask narrowed the clearable domain. Consumers that
   *  emit motion the mask's own clipping seam would discard — XY leads
   *  (issue #695) — must stand down while it is set. */
  regionMasked: boolean
  levels: Resolved3DSurfaceLevel[]
  warnings: ToolpathWarning[]
}

export type Resolve3DSurfaceStepdownResult =
  | { ok: true; resolved: Resolved3DSurfaceStepdown }
  | { ok: false; result: PocketToolpathResult }

interface Resolve3DSurfaceStepdownOptions {
  operationLabel?: string
  resolveStepdown?: (context: {
    project: Project
    operation: Operation
    tool: NormalizedTool
    stockTop: number
    modelTopZ: number
    modelBottomZ: number
    effectiveBottom: number
  }) => number
  surfaceBatchPool?: SurfaceComputePoolProvider
  contextKey?: string
  signal?: AbortSignal
}

export interface StepdownSliceModelSpec {
  readonly featureId: string
  readonly positions: Float32Array
  readonly index: Uint32Array
  readonly meshHash?: string
  readonly decimationTolerance: number
  readonly units: Project['meta']['units']
  readonly computeUndercut: boolean
  readonly role?: 'target' | 'neighbour'
}

export interface StepdownSliceWorkerSetup {
  readonly models: readonly StepdownSliceModelSpec[]
  readonly protectionLevels: readonly number[]
}

export interface StepdownSliceWorkerJob {
  readonly levelIndex: number
  readonly phase?: 'sections' | 'undercuts'
  readonly activeModelIndices?: readonly number[]
  readonly targetKeepOut?: ClipperPath[] | null
  readonly neighbourKeepOut?: ClipperPath[] | null
}

export function collectPocketRegionContours(regions: readonly ResolvedPocketRegion[]): object[][] {
  const out: object[][] = []
  for (let i = 0; i < regions.length; i += 1) {
    out.push(regions[i].outer)
    appendAll(out, regions[i].islands)
  }
  return out
}

export interface StepdownModelSliceOutput {
  readonly section: ModelSection
  readonly sectionChords?: SerializedCurveChord[]
  readonly undercutShadow: SlabUndercutShadow | null
  readonly undercutShadowChords?: SerializedCurveChord[]
}

export interface StepdownSliceWorkerResult {
  readonly levelIndex: number
  readonly models: StepdownModelSliceOutput[]
}

export interface StepdownLevelWorkerSetup {
  readonly cleanupEpsilon: number
}

export interface StepdownLevelWorkItem {
  readonly levelIndex: number
  readonly z: number
  readonly protectionZ: number
  readonly levelOutlinePaths: ClipperPath[]
  readonly levelOutlineChords?: SerializedCurveChord[]
  readonly protectedAtLevel: ClipperPath[]
  readonly protectedAtLevelChords?: SerializedCurveChord[]
  readonly appliedDecimation: number
  readonly initialInset: number
  readonly barSection: BarSection | null
  readonly isCriticalFloorLevel: boolean
  readonly sliceArea: number
  readonly protectedAboveCount: number
}

export interface StepdownLevelWorkerJob {
  readonly items: readonly StepdownLevelWorkItem[]
}

export interface StepdownLevelWorkerOutput {
  readonly levelIndex: number
  readonly z: number
  readonly protectionZ: number
  readonly clearablePaths: ClipperPath[]
  readonly clearableChords?: SerializedCurveChord[]
  readonly baseRegions: ResolvedPocketRegion[]
  readonly baseRegionChords?: SerializedCurveChord[]
  readonly insetRegions: ResolvedPocketRegion[]
  readonly insetRegionChords?: SerializedCurveChord[]
  readonly isCriticalFloorLevel: boolean
  readonly sliceArea: number
  readonly protectedAboveCount: number
}

export interface StepdownLevelWorkerResult {
  readonly items: StepdownLevelWorkerOutput[]
}

const EMPTY_STEPDOWN_SECTION: ModelSection = {
  paths: [],
  deviation: 0,
  openChainCount: 0,
}

export interface StepdownLocalKernelOptions {
  readonly hosts?: readonly MeshSliceIndexHost[]
  readonly skipChordSerialization?: boolean
}

export function createStepdownSliceKernelInstance(
  setup: StepdownSliceWorkerSetup,
  localOptions?: readonly MeshSliceIndexHost[] | StepdownLocalKernelOptions,
): ComputeKernelInstance<StepdownSliceWorkerJob, StepdownSliceWorkerResult> {
  const scratch: UndercutRasterScratch = { buffers: null }
  const isHostArray = Array.isArray(localOptions)
  const localKernelOptions = isHostArray ? undefined : (localOptions as StepdownLocalKernelOptions | undefined)
  const localHosts = isHostArray ? (localOptions as readonly MeshSliceIndexHost[]) : localKernelOptions?.hosts
  const skipChordSerialization = isHostArray
    ? (localOptions as readonly MeshSliceIndexHost[]).length > 0
    : (localKernelOptions?.skipChordSerialization ?? Boolean(localHosts))
  const modelStates = setup.models.map((spec, idx) => {
    const meshHash = spec.meshHash ?? exactMeshBufferFingerprint(spec.positions, spec.index)
    const localHost = localHosts?.[idx]
    const geometry: MeshSliceIndexHost = localHost ?? {
      positions: spec.positions,
      index: spec.index,
    }
    if (!geometry.sliceIndex) {
      const sliceIndex = getCachedModelSliceIndex(geometry, meshHash)
      if (!Object.isFrozen(geometry)) {
        geometry.sliceIndex = sliceIndex
      }
    }
    return { spec, meshHash, geometry }
  })
  return {
    run(jobs) {
      if (jobs.length > 1) {
        let hasSectionPhase = false
        for (let j = 0; j < jobs.length; j += 1) {
          if (jobs[j].payload.phase !== 'undercuts') {
            hasSectionPhase = true
            break
          }
        }
        if (hasSectionPhase) {
          for (let m = 0; m < modelStates.length; m += 1) {
            const { geometry, meshHash } = modelStates[m]
            const index = geometry.sliceIndex ?? getCachedModelSliceIndex(geometry, meshHash)
            const sampleEpsilon = Math.max(Math.abs(index.maxZ - index.minZ) * 1e-6, 1e-6)
            const sampleZs: number[] = []
            for (let j = 0; j < jobs.length; j += 1) {
              if (jobs[j].payload.phase === 'undercuts') continue
              const z = setup.protectionLevels[jobs[j].payload.levelIndex]
              if (z <= index.maxZ - sampleEpsilon && z >= index.minZ - sampleEpsilon) {
                sampleZs.push(Math.min(
                  index.maxZ - sampleEpsilon,
                  Math.max(index.minZ + sampleEpsilon, z + sampleEpsilon),
                ))
              }
            }
            if (sampleZs.length > 0) {
              sliceMeshAtLevelsBatch(index, sampleZs)
            }
          }
        }
      }
      return jobs.map((job) => {
        const i = job.payload.levelIndex
        const phase = job.payload.phase
        const z = setup.protectionLevels[i]
        const zHigh = i > 0 ? setup.protectionLevels[i - 1] : Number.POSITIVE_INFINITY
        if (phase === 'sections') {
          const outputs: StepdownModelSliceOutput[] = new Array(modelStates.length)
          for (let m = 0; m < modelStates.length; m += 1) {
            const { spec, meshHash, geometry } = modelStates[m]
            const section = resolveClosedModelSection(geometry, z, spec.decimationTolerance, meshHash)
            const sectionChords = skipChordSerialization ? undefined : serializeCurveChords(section.paths)
            outputs[m] = {
              section,
              ...(sectionChords && sectionChords.length > 0 ? { sectionChords } : {}),
              undercutShadow: null,
            }
          }
          return {
            jobIndex: job.jobIndex,
            payload: { levelIndex: i, models: outputs },
          }
        }
        if (phase === 'undercuts') {
          const targetKeepOut = job.payload.targetKeepOut ?? null
          const neighbourKeepOut = job.payload.neighbourKeepOut ?? null
          const activeIndices = job.payload.activeModelIndices
          const outputs: StepdownModelSliceOutput[] = new Array(modelStates.length)
          for (let m = 0; m < modelStates.length; m += 1) {
            const active = activeIndices
              ? activeIndices.includes(m)
              : modelStates[m].spec.computeUndercut
            if (!active) {
              outputs[m] = { section: EMPTY_STEPDOWN_SECTION, undercutShadow: null }
              continue
            }
            const { spec, meshHash, geometry } = modelStates[m]
            const keepOut = spec.role === 'neighbour' ? neighbourKeepOut : targetKeepOut
            const mayUndercut = modelMayHaveUndercut(geometry, z, meshHash)
            const undercutShadow = mayUndercut
              ? modelSlabUndercutShadowPaths(
                geometry,
                z,
                zHigh,
                spec.decimationTolerance,
                scratch,
                spec.units,
                keepOut,
                meshHash,
              )
              : null
            const undercutShadowChords = !skipChordSerialization && undercutShadow && undercutShadow.shadow.length > 0
              ? serializeCurveChords(undercutShadow.shadow)
              : undefined
            outputs[m] = {
              section: EMPTY_STEPDOWN_SECTION,
              undercutShadow,
              ...(undercutShadowChords && undercutShadowChords.length > 0 ? { undercutShadowChords } : {}),
            }
          }
          return {
            jobIndex: job.jobIndex,
            payload: { levelIndex: i, models: outputs },
          }
        }
        const outputs: StepdownModelSliceOutput[] = new Array(modelStates.length)
        for (let m = 0; m < modelStates.length; m += 1) {
          const { spec, meshHash, geometry } = modelStates[m]
          const section = resolveClosedModelSection(geometry, z, spec.decimationTolerance, meshHash)
          const mayUndercut = spec.computeUndercut
            && !(section.paths.length === 0 && section.openChainCount > 0)
            && modelMayHaveUndercut(geometry, z, meshHash)
          const keepOut = spec.role === 'neighbour'
            ? (job.payload.neighbourKeepOut ?? null)
            : (job.payload.targetKeepOut ?? null)
          const undercutShadow = mayUndercut
            ? modelSlabUndercutShadowPaths(
              geometry,
              z,
              zHigh,
              spec.decimationTolerance,
              scratch,
              spec.units,
              keepOut,
              meshHash,
            )
            : null
          const sectionChords = skipChordSerialization ? undefined : serializeCurveChords(section.paths)
          const undercutShadowChords = !skipChordSerialization && undercutShadow && undercutShadow.shadow.length > 0
            ? serializeCurveChords(undercutShadow.shadow)
            : undefined
          outputs[m] = {
            section,
            ...(sectionChords && sectionChords.length > 0 ? { sectionChords } : {}),
            undercutShadow,
            ...(undercutShadowChords && undercutShadowChords.length > 0 ? { undercutShadowChords } : {}),
          }
        }
        return {
          jobIndex: job.jobIndex,
          payload: { levelIndex: i, models: outputs },
        }
      })
    },
  }
}

export function createStepdownLevelKernelInstance(
  setup: StepdownLevelWorkerSetup,
): ComputeKernelInstance<StepdownLevelWorkerJob, StepdownLevelWorkerResult> {
  return {
    run(jobs) {
      return jobs.map((job) => {
        const items: StepdownLevelWorkerOutput[] = []
        for (let idx = 0; idx < job.payload.items.length; idx += 1) {
          const item = job.payload.items[idx]
          restoreCurveChords(item.levelOutlinePaths, item.levelOutlineChords)
          restoreCurveChords(item.protectedAtLevel, item.protectedAtLevelChords)
          let clearablePaths = differenceClipperPaths(item.levelOutlinePaths, item.protectedAtLevel, STEPDOWN_CLIPPER_OPTIONS)
          if (clearablePaths.length > 0) {
            clearablePaths = offsetClipperPaths(
              offsetClipperPaths(
                clearablePaths,
                -(setup.cleanupEpsilon + item.appliedDecimation),
                STEPDOWN_CLIPPER_OPTIONS,
              ),
              setup.cleanupEpsilon,
              STEPDOWN_CLIPPER_OPTIONS,
            )
            if (item.barSection) {
              clearablePaths = item.barSection.halfWidth <= 0
                ? []
                : clipPathsToBarSection(item.barSection, clearablePaths)
            }
          }
          let baseRegions: ResolvedPocketRegion[] = []
          let insetRegions: ResolvedPocketRegion[] = []
          if (clearablePaths.length > 0) {
            baseRegions = polyTreeToRegions(executeDifference(clearablePaths, [], STEPDOWN_CLIPPER_OPTIONS), [], [])
            insetRegions = baseRegions.flatMap((baseRegion) =>
              buildInsetRegions(baseRegion, item.initialInset, undefined, undefined, STEPDOWN_CLIPPER_OPTIONS))
          }
          const clearableChords = serializeCurveChords(clearablePaths)
          const baseRegionChords = serializeCurveChords(collectPocketRegionContours(baseRegions))
          const insetRegionChords = serializeCurveChords(collectPocketRegionContours(insetRegions))
          items.push({
            levelIndex: item.levelIndex,
            z: item.z,
            protectionZ: item.protectionZ,
            clearablePaths,
            ...(clearableChords.length > 0 ? { clearableChords } : {}),
            baseRegions,
            ...(baseRegionChords.length > 0 ? { baseRegionChords } : {}),
            insetRegions,
            ...(insetRegionChords.length > 0 ? { insetRegionChords } : {}),
            isCriticalFloorLevel: item.isCriticalFloorLevel,
            sliceArea: item.sliceArea,
            protectedAboveCount: item.protectedAboveCount,
          })
        }
        return {
          jobIndex: job.jobIndex,
          payload: { items },
        }
      })
    },
  }
}

function batchStepdownLevelJobs(
  items: readonly StepdownLevelWorkItem[],
): ComputeJob<StepdownLevelWorkerJob>[] {
  if (items.length === 0) return []
  const batchSize = Math.max(1, Math.ceil(items.length / 24))
  const jobs: ComputeJob<StepdownLevelWorkerJob>[] = []
  for (let start = 0; start < items.length; start += batchSize) {
    jobs.push({
      jobIndex: jobs.length,
      payload: { items: items.slice(start, start + batchSize) },
    })
  }
  return jobs
}

const Z_TOLERANCE = 1e-6
const OUTER_WALL_MARGIN = 1e-3

/**
 * Mesh-slice decimation tolerance, as a fraction of tool radius, clamped into
 * an absolute band converted into the project's units (issues #674, #1378).
 *
 * `sliceMeshAtZDetailed` emits one contour vertex per triangle-edge crossing
 * and nothing downstream thinned it: `cleanClipperPath(path, 1.0)` in
 * `pocket.ts` drops vertices closer than 0.1 um at `DEFAULT_CLIPPER_SCALE`,
 * which is nothing for a real mesh. Every one of those vertices then entered a
 * single `ClipperOffset.Execute` per Z level, whose cost is superlinear in the
 * total — measured at roughly 4.7x per 2x vertices on #674's harness.
 *
 * Both finish strategies sample the mesh on a height-map cell of
 * `min(tool.radius / 3, stepover / 2)` (`finishSurfaceParallel.ts`,
 * `finishSurfaceWaterline.ts`), so 1% of tool radius sits about two orders of
 * magnitude below what the finish pass can resolve and cannot be the binding
 * fidelity limit. It is deliberately not scaled off `stockToLeaveRadial`, whose
 * default is 0: the model-section resolver re-expands the keep-out by what
 * thinning actually cost, so roughing leaves *extra* stock against the model and
 * never less — safe at zero stock-to-leave by construction.
 *
 * This is a ceiling on the error, not the error itself. What any given contour
 * is charged is measured, and is usually far below it.
 */
/**
 * Contour vertices one Z level may hand to Clipper, counting this level's
 * decimated slice, the protection accumulated from the levels above, and the
 * surrounding 2D protection.
 *
 * Decimation buys a large constant factor but does not change the complexity
 * class, so this is the backstop for a mesh dense enough to blow through it —
 * at half a million contour vertices the operation runs for minutes.
 *
 * **Sized against whole-operation cost on real relief meshes, deliberately not
 * against #674's island-offset harness.** That harness measured one
 * `ClipperOffset.Execute` over 1 600 synthetic islands (20 000 vertices in
 * 2 081 ms, 40 000 in 8 970 ms), and islands arranged that way self-intersect
 * far more per vertex than an actual relief contour does, so its numbers do not
 * transfer. Taking them at face value gave a 20 000 budget that refused meshes
 * which resolve fine today. Measured instead on generated 101.6 x 76.2 mm
 * relief plaques through this whole resolver, with decimation and this budget
 * both disabled, node v26.0.0 on an i7-8850H:
 *
 *      26 092 counted vertices ->  3.0 s CPU / 2.0 s wall   (usable)
 *     108 922 counted vertices -> 45.5 s CPU / 40.8 s wall  (not usable)
 *
 * 50 000 is about the geometric mid-point of those two and interpolates to
 * roughly ten seconds, which is also about where a browser's slow-script
 * watchdog starts complaining. It refuses what is genuinely unusable and allows
 * what merely takes a moment.
 *
 * The freeze itself is #675's to remove; this only bounds it.
 */
export const DEFAULT_SURFACE_3D_SLICE_VERTEX_BUDGET = 50_000

export { sliceDecimationTolerance } from './modelSection'

function countPathVertices(paths: ClipperPath[]): number {
  let total = 0
  for (const path of paths) total += path.length
  return total
}

function emptyResult(operation: Operation, warning: ToolpathWarning): PocketToolpathResult {
  return {
    operationId: operation.id,
    moves: [],
    warnings: [warning],
    bounds: null,
    stepLevels: [],
  }
}

function sameZ(left: number, right: number): boolean {
  return Math.abs(left - right) <= Z_TOLERANCE
}

function dedupeZLevelsDescending(levels: number[]): number[] {
  const sorted = [...levels].sort((a, b) => b - a)
  const deduped: number[] = []
  for (const z of sorted) {
    const previous = deduped[deduped.length - 1]
    if (previous !== undefined && sameZ(previous, z)) {
      deduped[deduped.length - 1] = Math.min(previous, z)
      continue
    }
    deduped.push(z)
  }
  return deduped
}

/**
 * Smallest flat area at one Z that could hold the cutter, given the inset the
 * level is about to be charged (issue #682).
 *
 * A connected region containing a disc of radius `R` has area at least
 * `PI * R^2`, so a plateau under this bound provably cannot survive
 * `buildInsetRegions(baseRegion, initialInset)` — the level would be built,
 * sliced, offset and unioned only to produce nothing. It is a *necessary*
 * condition, never a sufficient one: a long thin sliver can clear the bound and
 * still admit no disc, and that case is left to the inset itself to reject.
 */
function minMachinableFloorArea(initialInset: number): number {
  return Math.PI * initialInset * initialInset
}

/**
 * Flat area per Z, merged on exactly the tolerance `dedupeZLevelsDescending`
 * merges levels on.
 *
 * The merge matters because the filter is a threshold on the summed area: a
 * plateau whose vertices differ in the last bits would otherwise land in two
 * buckets, and both halves could fall under the bound that the whole clears.
 * The Z that survives a merge is the same one `dedupeZLevelsDescending` would
 * keep, so this changes which levels *exist* not at all — only which of them
 * are worth machining.
 */
function dedupeFloorAreasDescending(areaByZ: Map<number, number>): Array<{ z: number; area: number }> {
  const sorted = [...areaByZ.entries()].sort((a, b) => b[0] - a[0])
  const merged: Array<{ z: number; area: number }> = []
  for (const [z, area] of sorted) {
    const previous = merged[merged.length - 1]
    if (previous !== undefined && sameZ(previous.z, z)) {
      previous.z = Math.min(previous.z, z)
      previous.area += area
      continue
    }
    merged.push({ z, area })
  }
  return merged
}

interface ClipperFrame { minX: number; minY: number; maxX: number; maxY: number }

/** The box round `paths`, grown by `reach` project units; null when empty. */
function clipperFrame(paths: ClipperPath[], reach: number): ClipperFrame | null {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity
  for (const path of paths) {
    for (const point of path) {
      if (point.X < minX) minX = point.X
      if (point.X > maxX) maxX = point.X
      if (point.Y < minY) minY = point.Y
      if (point.Y > maxY) maxY = point.Y
    }
  }
  if (!(minX <= maxX)) return null
  const grow = reach * DEFAULT_CLIPPER_SCALE
  return { minX: minX - grow, minY: minY - grow, maxX: maxX + grow, maxY: maxY + grow }
}

function framesOverlap(a: ClipperFrame, b: ClipperFrame): boolean {
  return a.minX <= b.maxX && a.maxX >= b.minX && a.minY <= b.maxY && a.maxY >= b.minY
}

/**
 * What the imported models an operation does not target occupy, cumulative
 * from the top down, at each protection level (issue #933).
 *
 * Only a model whose outline reaches the machining envelope is sliced: the
 * envelope is where the cutter can go, so a model outside it can change no
 * level, and a project of many models pays only for its neighbours. `reach`
 * covers the envelope growing to pay for decimation as the levels go down.
 */
interface NeighbourModelDescriptor {
  readonly featureId: string
  readonly geometry: STLTransformedData | null
  readonly silhouettePaths: ClipperPath[]
  readonly decimationTolerance: number
  readonly units: Project['meta']['units']
}

function collectNeighbourModelDescriptors(
  project: Project,
  targetFeatureIds: Set<string>,
  envelopePaths: ClipperPath[],
  reach: number,
  decimationTolerance: number,
): NeighbourModelDescriptor[] {
  const envelope = clipperFrame(envelopePaths, reach)
  if (envelope === null) return []
  return resolvedProjectFeatures(project)
    .filter((feature) => feature.operation === 'model' && feature.kind === 'stl' && !targetFeatureIds.has(feature.id))
    .map((feature) => ({ feature, silhouettePaths: modelSilhouetteClipperPaths(feature) }))
    .filter(({ silhouettePaths }) => {
      const frame = clipperFrame(silhouettePaths, 0)
      return frame !== null && framesOverlap(frame, envelope)
    })
    .map(({ feature, silhouettePaths }) => ({
      featureId: feature.id,
      geometry: loadSTLTransformedGeometry(feature, project),
      silhouettePaths,
      decimationTolerance,
      units: project.meta.units,
    }))
}

export function resolve3DSurfaceStepdown(
  project: Project,
  operation: Operation,
  options?: Resolve3DSurfaceStepdownOptions,
): Resolve3DSurfaceStepdownResult {
  return runResolve3DSurfaceStepdownPipeline(project, operation, options, false) as Resolve3DSurfaceStepdownResult
}

export async function resolve3DSurfaceStepdownAsync(
  project: Project,
  operation: Operation,
  options?: Resolve3DSurfaceStepdownOptions,
): Promise<Resolve3DSurfaceStepdownResult> {
  if (!options?.surfaceBatchPool) {
    return resolve3DSurfaceStepdown(project, operation, options)
  }
  return await (runResolve3DSurfaceStepdownPipeline(
    project,
    operation,
    options,
    true,
  ) as Promise<Resolve3DSurfaceStepdownResult>)
}

function runResolve3DSurfaceStepdownPipeline(
  project: Project,
  operation: Operation,
  options: Resolve3DSurfaceStepdownOptions | undefined,
  runAsync: boolean,
): Resolve3DSurfaceStepdownResult | Promise<Resolve3DSurfaceStepdownResult> {
  const operationLabel = options?.operationLabel ?? '3D surface operation'
  const target = operation.target
  if (target.source !== 'features' || target.featureIds.length === 0) {
    return {
      ok: false,
      result: emptyResult(operation, { code: 'surface3dNeedsModel', params: { operation: operationLabel } }),
    }
  }

  const splitTargets = splitFeatureTargets(project, target.featureIds)
  if (splitTargets.missingFeatureIds.length > 0) {
    return {
      ok: false,
      result: emptyResult(operation, { code: 'targetsNotFound' }),
    }
  }

  // Every target model, roughed as one surface (issue #933). Taking only the
  // first left the others neither roughed nor protected, since protection
  // skips targets: they were cut straight through.
  const modelFeatures = splitTargets.machiningFeatures.filter(
    (feature) => feature.operation === 'model' && feature.kind === 'stl',
  )
  const regionFeatures = splitTargets.regionFeatures.filter((feature) => feature.sketch.profile.closed)
  const regionMask = buildRegionMask(regionFeatures)
  if (modelFeatures.length === 0 || modelFeatures.some((feature) => (
    !feature.stl?.meshAssetId || !project.modelAssets?.[feature.stl.meshAssetId]
  ))) {
    return {
      ok: false,
      result: emptyResult(operation, { code: 'surface3dNotMesh' }),
    }
  }

  const toolRecord = findOperationTool(project, operation)
  if (!toolRecord) {
    return {
      ok: false,
      result: emptyResult(operation, { code: 'noToolAssigned' }),
    }
  }

  const tool = normalizeToolForProject(toolRecord, project)
  if (!(tool.diameter > 0)) {
    return {
      ok: false,
      result: emptyResult(operation, { code: 'toolDiameterPositive' }),
    }
  }

  const stepoverRatio = operation.stepover
  if (!(stepoverRatio > 0 && stepoverRatio <= 1)) {
    return {
      ok: false,
      result: emptyResult(operation, { code: 'stepoverRatioRange' }),
    }
  }

  const targetModels: Array<{ feature: SketchFeature; geometry: STLTransformedData }> = []
  for (const feature of modelFeatures) {
    const geometry = loadSTLTransformedGeometry(feature, project)
    if (!geometry) {
      return {
        ok: false,
        result: emptyResult(operation, { code: 'surface3dLoadFailed' }),
      }
    }
    targetModels.push({ feature, geometry })
  }

  let modelTopZ = -Infinity
  let modelBottomZ = Infinity
  // Flat-triangle area per Z, accumulated here because this is the one loop
  // that already visits every triangle (issue #682). It is what decides which
  // flat regions earn their own rough level further down; anywhere else it
  // would be a second pass over the whole mesh. Positions are transformed, so
  // the area is in final project mm^2 and comparable to the tool's own disc.
  const floorAreaByZ = new Map<number, number>()
  let triangleCount = 0

  for (const { geometry: { positions: transformedPos, index } } of targetModels) {
    triangleCount += index.length / 3
    for (let i = 0; i < index.length; i += 3) {
      const i1 = index[i] * 3
      const i2 = index[i + 1] * 3
      const i3 = index[i + 2] * 3

      const z1 = transformedPos[i1 + 2]
      const z2 = transformedPos[i2 + 2]
      const z3 = transformedPos[i3 + 2]

      if (z1 > modelTopZ) modelTopZ = z1
      if (z2 > modelTopZ) modelTopZ = z2
      if (z3 > modelTopZ) modelTopZ = z3

      if (z1 < modelBottomZ) modelBottomZ = z1
      if (z2 < modelBottomZ) modelBottomZ = z2
      if (z3 < modelBottomZ) modelBottomZ = z3

      if (Math.abs(z1 - z2) < 1e-6 && Math.abs(z2 - z3) < 1e-6) {
        const area = Math.abs(
          (transformedPos[i2] - transformedPos[i1]) * (transformedPos[i3 + 1] - transformedPos[i1 + 1])
          - (transformedPos[i3] - transformedPos[i1]) * (transformedPos[i2 + 1] - transformedPos[i1 + 1]),
        ) / 2
        floorAreaByZ.set(z1, (floorAreaByZ.get(z1) ?? 0) + area)
      }
    }
  }

  // Roughing and cleanup share setup coordinates and the same stock base.
  const stockFloor = modelBottomZ < 0 && !isBarStock(project.stock) ? 0 : -Infinity
  if (modelTopZ <= stockFloor) {
    return {
      ok: false,
      result: emptyResult(operation, { code: 'surface3dModelBelowStock' }),
    }
  }

  const radialLeave = Math.max(0, operation.stockToLeaveRadial)
  const axialLeave = Math.max(0, operation.stockToLeaveAxial)
  let effectiveBottom = Math.max(stockFloor, modelBottomZ + axialLeave)
  if (effectiveBottom > modelTopZ + 1e-6) {
    return {
      ok: false,
      result: emptyResult(operation, { code: 'surface3dStockToLeaveTooLarge' }),
    }
  }

  const safeZ = getOperationSafeZ(project)
  const stepoverDistance = tool.diameter * stepoverRatio
  const maxLinkDistance = stepoverDistance * 1.5
  const direction: CutDirection = operation.cutDirection ?? 'conventional'
  const initialInset = tool.radius + radialLeave
  const decimationTolerance = sliceDecimationTolerance(tool.radius, project.meta.units)
  const minStepover = 1 / DEFAULT_CLIPPER_SCALE
  const effectiveStepover = Math.max(stepoverDistance, minStepover)

  const modelSilhouettePaths = targetModels.flatMap(({ feature }) => modelSilhouetteClipperPaths(feature))
  const silhouetteArea = calculateClipperArea(modelSilhouettePaths, STEPDOWN_CLIPPER_OPTIONS)
  // Keep the tool-center envelope tight to the model outer wall. Rough/cleanup
  // only need enough radial band to retain a machinable outer-wall pass; they
  // should not create an extra floor-width pocket around the model.
  //
  // The envelope has to move out to pay for the decimation margin, because a
  // flat-bottomed model has a slice equal to its own silhouette: the margin then
  // eats straight into the outer-wall band, and `OUTER_WALL_MARGIN` is a single
  // micron. Without this the level collapses and reports
  // `surface3dFloorCollapsed`.
  //
  // The shift is **twice** the margin because the margin is applied by eroding
  // `clearablePaths`, and an erosion takes the band in from both sides at once —
  // the outer boundary moves in by `m` and the model island grows out by `m`, so
  // a band that started `2m` wider comes out exactly its original width. Net
  // effect on the cut: the outer wall keeps `stockToLeaveRadial + m` instead of
  // `stockToLeaveRadial`, the conservative direction and well inside what the
  // finish pass removes.
  //
  // Cached by shift so a mesh that never thins (shift 0, the overwhelmingly
  // common case) builds exactly one envelope, identical to the pre-#674 one.
  // The shift only ever grows as levels are processed, so a level is never
  // measured against an envelope narrower than the protection reaching it.
  const silhouetteUnion = unionClipperPaths(modelSilhouettePaths, STEPDOWN_CLIPPER_OPTIONS)
  const baseSilhouetteOffset = 2 * initialInset + Math.max(minStepover, OUTER_WALL_MARGIN)
  const outlineForFootprint = (footprintPaths: ClipperPath[], shift: number): ClipperPath[] => {
    let paths = offsetClipperPaths(footprintPaths, baseSilhouetteOffset + shift, STEPDOWN_CLIPPER_OPTIONS)
    if (regionMask) {
      paths = resolveRegionDomainArea(paths, regionMask, initialInset)
    }
    return paths
  }
  const outlineCache = new Map<number, ClipperPath[]>()
  const outlineForShift = (shift: number): ClipperPath[] => {
    // Quantized to the Clipper unit the offset would round to anyway, so near
    // identical shifts share one envelope.
    const key = Math.round(shift * DEFAULT_CLIPPER_SCALE)
    const cached = outlineCache.get(key)
    if (cached) return cached
    const paths = outlineForFootprint(silhouetteUnion, key / DEFAULT_CLIPPER_SCALE)
    outlineCache.set(key, paths)
    return paths
  }

  if (outlineForShift(0).length === 0) {
    return {
      ok: false,
      result: emptyResult(operation, { code: 'surface3dDegenerateBoundary' }),
    }
  }

  const modelFootprintPaths = unionClipperPaths(modelSilhouettePaths, STEPDOWN_CLIPPER_OPTIONS)
  const targetFeatureIds = new Set(target.featureIds)
  const relatedSubtracts = relatedSubtractFeatures(
    project,
    targetFeatureIds,
    modelFootprintPaths,
    STEPDOWN_CLIPPER_OPTIONS,
  )
  // A model can be embedded directly in a containing Add instead of a 2D
  // subtract pocket. That Add's exposed top is the same lower machining bound
  // as a pocket floor: mesh below it is buried material, not a roughing target.
  // Only use an Add that spans the model's own bottom and stops below its top;
  // a full-height base remains the established free-standing-model path.
  const containingAddFloorZ = relatedSubtracts.length === 0
    ? containingAddFeatures(project, targetFeatureIds, modelFootprintPaths, 0).reduce((floorZ, feature) => {
      const span = resolveFeatureZSpan(project, feature)
      return span.min <= modelBottomZ + Z_TOLERANCE
        && span.max > modelBottomZ + Z_TOLERANCE
        && span.max < modelTopZ - Z_TOLERANCE
        ? Math.max(floorZ, span.max)
        : floorZ
    }, -Infinity)
    : -Infinity
  const modelFloorZ = relatedSubtracts.length > 0
    ? relatedSubtracts.reduce((min, subtract) => Math.min(min, subtract.bottomZ), Infinity)
    : containingAddFloorZ
  if (Number.isFinite(modelFloorZ)) {
    effectiveBottom = Math.max(effectiveBottom, modelFloorZ + axialLeave)
    if (effectiveBottom > modelTopZ + 1e-6) {
      return {
        ok: false,
        result: emptyResult(operation, { code: 'surface3dNoDepthInPocket' }),
      }
    }
  }

  const stockTop = Math.max(modelTopZ, project.stock.thickness)
  const resolvedStepdown = options?.resolveStepdown?.({
    project,
    operation,
    tool,
    stockTop,
    modelTopZ,
    modelBottomZ,
    effectiveBottom,
  }) ?? operation.stepdown
  if (!(resolvedStepdown > 0)) {
    return {
      ok: false,
      result: emptyResult(operation, { code: 'stepdownPositive' }),
    }
  }

  const stepLevels = generateStepLevels(stockTop, effectiveBottom, resolvedStepdown)
  const subtractFloorLevels = relatedSubtracts.map((subtract) => subtract.bottomZ + axialLeave)
  // A flat region earns its own level only when the cutter could sit on it
  // (issue #682). Without this every distinct horizontal Z became a level, and
  // a quantized depth map has one per grey step: the reporter's 291k-triangle
  // relief carried 431 of them, spaced 18 um apart under a 3.175 mm cutter,
  // and the whole per-level pipeline ran 431 extra times to emit 431 skim
  // passes no machine needs. Dropping a level can only leave more material for
  // the finish pass, never less, so nothing here can move a contour toward the
  // model.
  //
  // `subtractFloorLevels` are exempt: those are the bottoms of 2D subtract
  // features, real machining floors that exist whether or not the mesh has a
  // plateau there.
  const floorAreaThreshold = minMachinableFloorArea(initialInset)
  const mergedFloorAreas = dedupeFloorAreasDescending(floorAreaByZ)
  const machinableFloorLevels = mergedFloorAreas.filter((entry) => entry.area >= floorAreaThreshold)
  // A plate top is a machining floor just as a subtract's bottom is (issue #773):
  // a stepdown that does not land on it leaves up to a whole stepdown standing on
  // the plate. Exempt from the area bound for the same reason as those floors. A
  // top at the stock top would be a level that cuts nothing.
  const addTopLevels = addFeatureTopZs(project, new Set(target.featureIds), outlineForShift(0))
    .map((top) => top + axialLeave)
    .filter((z) => z < stockTop - Z_TOLERANCE)
  const criticalLevels = dedupeZLevelsDescending([
    ...machinableFloorLevels.map((entry) => entry.z + axialLeave),
    ...subtractFloorLevels,
    ...addTopLevels,
  ])
  const roughLevels = dedupeZLevelsDescending([...stepLevels, ...criticalLevels].filter((z) => z >= stockFloor))
    .filter((z) => z <= stockTop + 1e-9 && z >= effectiveBottom - 1e-9)

  if (roughLevels.length === 0) {
    return {
      ok: false,
      result: emptyResult(operation, { code: 'surface3dNoStepLevels' }),
    }
  }

  const warnings: ToolpathWarning[] = []
  // The model's cutting envelope is its own outline, read off the mesh from the
  // related pocket's floor upward, and then bounded by that pocket. Two things
  // follow from that pair, and both are the point:
  //
  //  * The stored silhouette is an import-time outline and is only an
  //    approximation, so it cannot be the boundary the cutter approaches. The
  //    cumulative section is what Pocket and Surface Clean protect with
  //    (`buildCumulativeModelKeepOuts`), and it is taken from the floor up so
  //    mesh buried *below* the floor — which is stock, not model — cannot widen
  //    the envelope into a flat pass over ground the model never occupies.
  //  * The envelope is one footprint for the whole operation, not one per level.
  //    A per-level footprint collapses the envelope onto the model's own section
  //    at that Z, which rings a model that narrows with height and leaves the
  //    stock standing over its lower parts with no pass at all (issue #821).
  //
  // A model with no related subtract keeps its established outer-wall band: that
  // band is the whole domain, and it carries the pass along the outside wall.
  const useModelFloorEnvelope = operation.kind === 'rough_surface' && Number.isFinite(modelFloorZ)
  // A free-standing model takes the cumulative keep-out too when it can have an
  // undercut. The level loop below protects with the sections sampled at the
  // rough levels alone, and a lip those samples miss, lying wholly between two
  // of them or above the first one, is in none: a free-standing model was
  // roughed straight under its own undercuts, at every level below them. The
  // plan adds each slab's shadow, the first slab reaching up to the model's
  // top. A model that cannot have one skips the plan and its slab raster, and
  // resolves exactly as before.
  const lowestProtectionZ = roughLevels[roughLevels.length - 1] - axialLeave
  const targetModelHashes = targetModels.map(({ geometry }) =>
    exactMeshBufferFingerprint(geometry.positions, geometry.index),
  )
  const targetHasCachedSliceIndex = targetModels.every(
    ({ geometry }) => (geometry as MeshSliceIndexHost).sliceIndex !== undefined,
  )
  const targetModelMayUndercut = operation.kind === 'rough_surface'
    ? targetModels.map(({ geometry }, t) => {
      const sliceIndex = getCachedModelSliceIndex(geometry, targetModelHashes[t])
      if (!Object.isFrozen(geometry) && !(geometry as MeshSliceIndexHost).sliceIndex) {
        (geometry as MeshSliceIndexHost).sliceIndex = sliceIndex
      }
      const host: MeshSliceIndexHost = {
        positions: geometry.positions,
        index: geometry.index,
        sliceIndex,
      }
      return modelMayHaveUndercut(host, lowestProtectionZ, targetModelHashes[t])
    })
    : targetModels.map(() => false)
  const protectsTargetUndercuts = operation.kind === 'rough_surface' && (
    useModelFloorEnvelope
    || targetModelMayUndercut.some(Boolean)
  )
  const envelopeProtectionLevels = roughLevels.map((z) => z - axialLeave)
  const targetFeatureIdsSet = new Set(target.featureIds)
  const protectsNeighbourMeshes = operation.kind === 'rough_surface' || operation.kind === 'finish_surface_cleanup'
  const neighbourDescriptors = protectsNeighbourMeshes
    ? collectNeighbourModelDescriptors(project, targetFeatureIdsSet, outlineForShift(0), tool.diameter, decimationTolerance)
    : []
  const neighbourHasCachedSliceIndex = neighbourDescriptors.every(
    (desc) => !desc.geometry || (desc.geometry as MeshSliceIndexHost).sliceIndex !== undefined,
  )

  const sliceModelSpecs: StepdownSliceModelSpec[] = []
  const localSliceHosts: MeshSliceIndexHost[] = []
  const targetModelSliceIndex = new Map<string, number>()
  for (let t = 0; t < targetModels.length; t += 1) {
    const { feature, geometry } = targetModels[t]
    targetModelSliceIndex.set(feature.id, sliceModelSpecs.length)
    localSliceHosts.push(geometry as MeshSliceIndexHost)
    sliceModelSpecs.push({
      featureId: feature.id,
      positions: geometry.positions,
      index: geometry.index,
      meshHash: targetModelHashes[t],
      decimationTolerance,
      units: project.meta.units,
      computeUndercut: protectsTargetUndercuts && targetModelMayUndercut[t],
      role: 'target',
    })
  }
  const neighbourSliceIndex = new Map<string, number>()
  for (let n = 0; n < neighbourDescriptors.length; n += 1) {
    const desc = neighbourDescriptors[n]
    if (!desc.geometry) continue
    const neighbourHash = exactMeshBufferFingerprint(desc.geometry.positions, desc.geometry.index)
    const sliceIndex = getCachedModelSliceIndex(desc.geometry, neighbourHash)
    if (!Object.isFrozen(desc.geometry) && !(desc.geometry as MeshSliceIndexHost).sliceIndex) {
      (desc.geometry as MeshSliceIndexHost).sliceIndex = sliceIndex
    }
    const host: MeshSliceIndexHost = {
      positions: desc.geometry.positions,
      index: desc.geometry.index,
      sliceIndex,
    }
    const neighbourMayUndercut = modelMayHaveUndercut(host, lowestProtectionZ, neighbourHash)
    neighbourSliceIndex.set(desc.featureId, sliceModelSpecs.length)
    localSliceHosts.push(desc.geometry as MeshSliceIndexHost)
    sliceModelSpecs.push({
      featureId: desc.featureId,
      positions: desc.geometry.positions,
      index: desc.geometry.index,
      meshHash: neighbourHash,
      decimationTolerance: desc.decimationTolerance,
      units: desc.units,
      computeUndercut: neighbourMayUndercut,
      role: 'neighbour',
    })
  }

  const prepareUndercutPhaseJobs = (
    sectionOutputs: readonly StepdownSliceWorkerResult[],
  ): {
    undercutJobs: ComputeJob<StepdownSliceWorkerJob>[]
    targetSectionKeepOuts: ClipperPath[][]
    neighbourSectionKeepOuts: ClipperPath[][]
  } => {
    const hasActiveUndercutModel = sliceModelSpecs.some((spec) => spec.computeUndercut)
    const targetSectionKeepOuts: ClipperPath[][] = []
    const neighbourSectionKeepOuts: ClipperPath[][] = []
    if (!hasActiveUndercutModel) {
      return { undercutJobs: [], targetSectionKeepOuts, neighbourSectionKeepOuts }
    }

    if (protectsTargetUndercuts) {
      let cumulativeTargetSections: ClipperPath[] = []
      for (let li = 0; li < envelopeProtectionLevels.length; li += 1) {
        const levelResult = sectionOutputs[li]
        const pathsAtLevel: ClipperPath[] = []
        for (const { feature } of targetModels) {
          const mIdx = targetModelSliceIndex.get(feature.id)!
          const section = levelResult.models[mIdx].section
          if (section.paths.length > 0) {
            appendAll(pathsAtLevel, section.paths)
          } else if (section.openChainCount > 0) {
            const sil = modelSilhouetteClipperPaths(feature)
            for (const p of sil) pathsAtLevel.push([...p].reverse())
          }
        }
        if (pathsAtLevel.length > 0) {
          cumulativeTargetSections = unionClipperPaths([...cumulativeTargetSections, ...pathsAtLevel], STEPDOWN_CLIPPER_OPTIONS)
        }
        targetSectionKeepOuts.push(cumulativeTargetSections)
      }
    }

    if (neighbourDescriptors.length > 0) {
      let cumulativeNeighbourSections: ClipperPath[] = []
      for (let li = 0; li < envelopeProtectionLevels.length; li += 1) {
        const levelResult = sectionOutputs[li]
        const pathsAtLevel: ClipperPath[] = []
        for (const desc of neighbourDescriptors) {
          const cumSil = desc.silhouettePaths.map((p) => [...p].reverse())
          const mIdx = neighbourSliceIndex.get(desc.featureId)
          if (mIdx === undefined) {
            appendAll(pathsAtLevel, cumSil)
            continue
          }
          const section = levelResult.models[mIdx].section
          if (section.paths.length > 0) {
            if (section.deviation > 0) {
              appendAll(pathsAtLevel, offsetClipperPaths(section.paths, section.deviation, STEPDOWN_CLIPPER_OPTIONS))
            } else {
              appendAll(pathsAtLevel, section.paths)
            }
          } else if (section.openChainCount > 0) {
            appendAll(pathsAtLevel, cumSil)
          }
        }
        if (pathsAtLevel.length > 0) {
          cumulativeNeighbourSections = unionClipperPaths([...cumulativeNeighbourSections, ...pathsAtLevel], STEPDOWN_CLIPPER_OPTIONS)
        }
        neighbourSectionKeepOuts.push(cumulativeNeighbourSections)
      }
    }

    const undercutJobs: ComputeJob<StepdownSliceWorkerJob>[] = []
    for (let li = 0; li < envelopeProtectionLevels.length; li += 1) {
      const levelResult = sectionOutputs[li]
      const activeModelIndices: number[] = []
      for (let m = 0; m < sliceModelSpecs.length; m += 1) {
        if (!sliceModelSpecs[m].computeUndercut) continue
        const section = levelResult.models[m].section
        if (section.paths.length === 0 && section.openChainCount > 0) continue
        activeModelIndices.push(m)
      }
      if (activeModelIndices.length > 0) {
        undercutJobs.push({
          jobIndex: undercutJobs.length,
          payload: {
            levelIndex: li,
            phase: 'undercuts',
            activeModelIndices,
            targetKeepOut: targetSectionKeepOuts[li] ?? null,
            neighbourKeepOut: neighbourSectionKeepOuts[li] ?? null,
          },
        })
      }
    }
    return { undercutJobs, targetSectionKeepOuts, neighbourSectionKeepOuts }
  }

  const mergeUndercutPhaseOutputs = (
    sectionOutputs: StepdownSliceWorkerResult[],
    undercutOutputs: readonly StepdownSliceWorkerResult[],
  ): void => {
    for (let i = 0; i < undercutOutputs.length; i += 1) {
      const undercutResult = undercutOutputs[i]
      const targetModelsOut = sectionOutputs[undercutResult.levelIndex].models
      for (let m = 0; m < undercutResult.models.length; m += 1) {
        const undercutShadow = undercutResult.models[m].undercutShadow
        if (undercutShadow) {
          targetModelsOut[m] = {
            ...targetModelsOut[m],
            undercutShadow,
          }
        }
      }
    }
  }

  const foldSliceResultsAndBuildWork = (
    sliceOutputs: readonly StepdownSliceWorkerResult[],
    targetSectionKeepOuts: readonly ClipperPath[][] = [],
    neighbourSectionKeepOuts: readonly ClipperPath[][] = [],
  ): {
    aborted?: Resolve3DSurfaceStepdownResult
    workItems: StepdownLevelWorkItem[]
    finalDecimation: number
  } => {
    let modelSectionPlan: CumulativeModelKeepOutPlan | null = null
    if (protectsTargetUndercuts) {
      const keepOutsByLevel = new Map<number, ClipperPath[]>()
      const sectionsByLevel = new Map<number, ReadonlyMap<string, ModelSection>>()
      const undercutPaths: ClipperPath[] = []
      let cumulativeTargetAbove: ClipperPath[] = []
      for (let li = 0; li < envelopeProtectionLevels.length; li += 1) {
        const pz = envelopeProtectionLevels[li]
        const levelResult = sliceOutputs[li]
        const sectionsAtLevel = new Map<string, ModelSection>()
        const pathsAtLevel: ClipperPath[] = []
        let hasOpenFallback = false
        for (const { feature } of targetModels) {
          const mIdx = targetModelSliceIndex.get(feature.id)!
          const section = levelResult.models[mIdx].section
          sectionsAtLevel.set(feature.id, section)
          if (section.paths.length > 0) {
            appendAll(pathsAtLevel, section.paths)
          } else if (section.openChainCount > 0) {
            hasOpenFallback = true
            const sil = modelSilhouetteClipperPaths(feature)
            if (sil.length > 0) appendUniqueWarning(warnings, { code: 'surface3dOpenMesh' })
            for (const p of sil) pathsAtLevel.push([...p].reverse())
          }
        }
        if (undercutPaths.length === 0 && !hasOpenFallback && targetSectionKeepOuts[li] !== undefined) {
          cumulativeTargetAbove = targetSectionKeepOuts[li]
        } else if (pathsAtLevel.length > 0) {
          cumulativeTargetAbove = unionClipperPaths([...cumulativeTargetAbove, ...pathsAtLevel], STEPDOWN_CLIPPER_OPTIONS)
        }
        const undercuts: ClipperPath[] = []
        for (const { feature } of targetModels) {
          const mIdx = targetModelSliceIndex.get(feature.id)!
          const shadow = levelResult.models[mIdx].undercutShadow
          if (shadow && shadow.shadow.length > 0) {
            appendAll(undercuts, finishModelSlabUndercutFromShadow(shadow.shadow, cumulativeTargetAbove, shadow.margin))
          }
        }
        if (undercuts.length > 0) {
          cumulativeTargetAbove = unionClipperPaths([...cumulativeTargetAbove, ...undercuts], STEPDOWN_CLIPPER_OPTIONS)
          appendAll(undercutPaths, undercuts)
        }
        keepOutsByLevel.set(pz, cumulativeTargetAbove)
        sectionsByLevel.set(pz, sectionsAtLevel)
      }
      modelSectionPlan = { keepOutsByLevel, sectionsByLevel, undercutPaths }
    }

    let neighbourPlan: CumulativeModelKeepOutPlan | null = null
    if (neighbourDescriptors.length > 0) {
      const keepOutsByLevel = new Map<number, ClipperPath[]>()
      const sectionsByLevel = new Map<number, ReadonlyMap<string, ModelSection>>()
      const undercutPaths: ClipperPath[] = []
      let cumulativeNeighbourAbove: ClipperPath[] = []
      for (let li = 0; li < envelopeProtectionLevels.length; li += 1) {
        const pz = envelopeProtectionLevels[li]
        const levelResult = sliceOutputs[li]
        const sectionsAtLevel = new Map<string, ModelSection>()
        const pathsAtLevel: ClipperPath[] = []
        let hasWarningPath = false
        for (const desc of neighbourDescriptors) {
          const cumSil = desc.silhouettePaths.map((p) => [...p].reverse())
          const mIdx = neighbourSliceIndex.get(desc.featureId)
          if (mIdx === undefined) {
            hasWarningPath = true
            if (desc.silhouettePaths.length > 0) appendUniqueWarning(warnings, { code: 'surface3dLoadFailed' })
            appendAll(pathsAtLevel, cumSil)
            continue
          }
          const section = levelResult.models[mIdx].section
          sectionsAtLevel.set(desc.featureId, section)
          if (section.paths.length > 0) {
            if (section.deviation > 0) {
              appendAll(pathsAtLevel, offsetClipperPaths(section.paths, section.deviation, STEPDOWN_CLIPPER_OPTIONS))
            } else {
              appendAll(pathsAtLevel, section.paths)
            }
          } else if (section.openChainCount > 0) {
            hasWarningPath = true
            if (desc.silhouettePaths.length > 0) appendUniqueWarning(warnings, { code: 'surface3dOpenMesh' })
            appendAll(pathsAtLevel, cumSil)
          }
        }
        if (undercutPaths.length === 0 && !hasWarningPath && neighbourSectionKeepOuts[li] !== undefined) {
          cumulativeNeighbourAbove = neighbourSectionKeepOuts[li]
        } else if (pathsAtLevel.length > 0) {
          cumulativeNeighbourAbove = unionClipperPaths([...cumulativeNeighbourAbove, ...pathsAtLevel], STEPDOWN_CLIPPER_OPTIONS)
        }
        const undercuts: ClipperPath[] = []
        for (const desc of neighbourDescriptors) {
          const mIdx = neighbourSliceIndex.get(desc.featureId)
          if (mIdx === undefined) continue
          const shadow = levelResult.models[mIdx].undercutShadow
          if (shadow && shadow.shadow.length > 0) {
            appendAll(undercuts, finishModelSlabUndercutFromShadow(shadow.shadow, cumulativeNeighbourAbove, shadow.margin))
          }
        }
        if (undercuts.length > 0) {
          cumulativeNeighbourAbove = unionClipperPaths([...cumulativeNeighbourAbove, ...undercuts], STEPDOWN_CLIPPER_OPTIONS)
          appendAll(undercutPaths, undercuts)
        }
        keepOutsByLevel.set(pz, cumulativeNeighbourAbove)
        sectionsByLevel.set(pz, sectionsAtLevel)
      }
      neighbourPlan = { keepOutsByLevel, sectionsByLevel, undercutPaths }
    }

    const modelKeepOutsByLevel = modelSectionPlan?.keepOutsByLevel
    const undercutPaths = modelSectionPlan?.undercutPaths ?? []
    const floorFootprintPaths = useModelFloorEnvelope
      ? modelKeepOutsByLevel?.get(envelopeProtectionLevels[envelopeProtectionLevels.length - 1]) ?? []
      : undercutPaths.length > 0
        ? unionClipperPaths([...silhouetteUnion, ...undercutPaths], STEPDOWN_CLIPPER_OPTIONS)
        : []
    const pocketEnvelopeCache = new Map<number, ClipperPath[]>()
    const pocketEnvelopeForShift = (shift: number): ClipperPath[] => {
      const key = Math.round(shift * DEFAULT_CLIPPER_SCALE)
      const cached = pocketEnvelopeCache.get(key)
      if (cached) return cached
      const paths = outlineForFootprint(floorFootprintPaths, key / DEFAULT_CLIPPER_SCALE)
      pocketEnvelopeCache.set(key, paths)
      return paths
    }

    const depthWarning = checkMaxCutDepthWarning(tool, Math.abs(stockTop - effectiveBottom))
    if (depthWarning) {
      warnings.push(depthWarning)
    }

    if (operation.debugToolpath) {
      warnings.push({ code: 'debug', params: { text: `Debug: Z range ${stockTop.toFixed(4)} -> ${modelBottomZ.toFixed(4)}, bottom ${effectiveBottom.toFixed(4)}` } })
      warnings.push({ code: 'debug', params: { text: `Debug: silhouette area = ${silhouetteArea.toFixed(4)}` } })
      warnings.push({ code: 'debug', params: { text: `Debug: flat Zs = ${mergedFloorAreas.length}, machinable at >= ${floorAreaThreshold.toFixed(4)} mm^2 = ${machinableFloorLevels.length}` } })
      warnings.push({ code: 'debug', params: { text: `Debug: floor candidate Zs = ${machinableFloorLevels.map((entry) => entry.z.toFixed(4)).join(', ')}` } })
      warnings.push({ code: 'debug', params: { text: `Debug: rough levels = ${roughLevels.map((z) => z.toFixed(4)).join(', ')}` } })
      warnings.push({ code: 'debug', params: { text: `Debug: mesh triangles = ${triangleCount}` } })
      warnings.push({ code: 'debug', params: { text: `Debug: initialInset=${initialInset.toFixed(4)} stepover=${effectiveStepover.toFixed(4)} stepdown=${resolvedStepdown.toFixed(4)}` } })
    }

    const retainedTargetIds = new Set(target.featureIds)
    const retainedByAddSet = new Map<string, RetainedMaterial | null>()
    const retainedPathsAtLevel = (protectionZ: number, envelopePaths: ClipperPath[]): ClipperPath[] => {
      const adds = containingAddFeatures(project, retainedTargetIds, envelopePaths, 0)
      if (adds.length === 0) return []
      const key = adds.map((feature) => feature.id).join('|')
      let material = retainedByAddSet.get(key)
      if (material === undefined) {
        material = buildRetainedMaterial(project, retainedTargetIds, adds)
        retainedByAddSet.set(key, material)
      }
      const footprint = material?.footprintAbove(protectionZ) ?? []
      return footprint.length > 0 && intersectClipperPaths(footprint, envelopePaths, STEPDOWN_CLIPPER_OPTIONS).length > 0 ? footprint : []
    }

    const targetSectionAt = (levelIdx: number): ModelSection => {
      const levelOut = sliceOutputs[levelIdx]
      const sections = targetModels.map(({ feature }) => {
        const mIdx = targetModelSliceIndex.get(feature.id)!
        return {
          feature,
          section: levelOut.models[mIdx].section,
        }
      })
      if (sections.length === 1) return sections[0].section
      const paths: ClipperPath[] = []
      let deviation = 0
      for (const { feature, section } of sections) {
        if (section.deviation > deviation) deviation = section.deviation
        if (section.paths.length > 0) {
          appendAll(paths, section.paths)
        } else if (section.openChainCount > 0) {
          appendAll(paths, modelSilhouetteClipperPaths(feature).map((path) => [...path].reverse()))
          appendUniqueWarning(warnings, { code: 'surface3dOpenMesh' })
        }
      }
      return { paths: unionClipperPaths(paths, STEPDOWN_CLIPPER_OPTIONS), deviation, openChainCount: 0 }
    }

    const workItems: StepdownLevelWorkItem[] = []
    let protectedAbovePaths: ClipperPath[] = []
    let usedOpenSliceFallback = false
    let appliedDecimation = 0

    for (let li = 0; li < roughLevels.length; li += 1) {
      const z = roughLevels[li]
      const protectionZ = z - axialLeave
      const modelSection = targetSectionAt(li)
      const slicePaths = modelSection.paths
      if (modelSection.deviation > appliedDecimation) {
        appliedDecimation = modelSection.deviation
      }
      for (const section of neighbourPlan?.sectionsByLevel.get(protectionZ)?.values() ?? []) {
        if (section.deviation > appliedDecimation) appliedDecimation = section.deviation
      }
      const neighbourKeepOutPaths = neighbourPlan?.keepOutsByLevel.get(protectionZ) ?? []
      const activeSubtractPaths = relatedSubtracts.length > 0
        ? unionClipperPaths(
          relatedSubtracts
            .filter((subtract) => z >= subtract.bottomZ - 1e-9)
            .flatMap((subtract) => subtract.paths),
          STEPDOWN_CLIPPER_OPTIONS,
        )
        : []
      const outlinePaths = floorFootprintPaths.length > 0
        ? pocketEnvelopeForShift(2 * appliedDecimation)
        : outlineForShift(2 * appliedDecimation)
      const levelOutlinePaths = relatedSubtracts.length > 0
        ? intersectClipperPaths(outlinePaths, activeSubtractPaths, STEPDOWN_CLIPPER_OPTIONS)
        : outlinePaths

      if (levelOutlinePaths.length === 0) {
        if (operation.debugToolpath) {
          warnings.push({ code: 'debug', params: { text: `Debug: Z=${z.toFixed(4)} outside active subtract pocket depth` } })
        }
        continue
      }

      const modelKeepOutPaths = modelKeepOutsByLevel?.get(protectionZ) ?? []
      appendClampBlockedWarnings(
        warnings,
        clampsBlockingArea(project, levelOutlinePaths, { z, expansion: initialInset, useClipper2Wasm: true }),
      )
      const surroundingProtectedPaths = buildProtectedFootprintPaths(project, {
        targetFeatureIds: new Set(target.featureIds),
        z,
        featureClearanceZ: protectionZ,
        featureExpansion: 0,
        tabExpansion: 0,
        clampExpansion: 0,
        machiningEnvelopePaths: levelOutlinePaths,
        excludeModels: protectsNeighbourMeshes,
        protectBelowBottom: protectsNeighbourMeshes,
        useClipper2Wasm: true,
      })
      const retainedPaths = retainedPathsAtLevel(protectionZ, levelOutlinePaths)

      const levelVertexCount = countPathVertices(slicePaths)
        + countPathVertices(protectedAbovePaths)
        + countPathVertices(surroundingProtectedPaths)
        + countPathVertices(retainedPaths)
        + countPathVertices(neighbourKeepOutPaths)
      if (levelVertexCount > DEFAULT_SURFACE_3D_SLICE_VERTEX_BUDGET) {
        return {
          aborted: {
            ok: false,
            result: emptyResult(operation, {
              code: 'surface3dMeshTooDense',
              params: {
                z: z.toFixed(4),
                vertices: levelVertexCount,
                budget: DEFAULT_SURFACE_3D_SLICE_VERTEX_BUDGET,
              },
            }),
          },
          workItems: [],
          finalDecimation: appliedDecimation,
        }
      }

      let protectedAtLevel = unionClipperPaths([
        ...protectedAbovePaths,
        ...slicePaths,
        ...modelKeepOutPaths,
        ...surroundingProtectedPaths,
        ...retainedPaths,
        ...neighbourKeepOutPaths,
      ], STEPDOWN_CLIPPER_OPTIONS)

      if (modelSection.openChainCount > 0 && slicePaths.length === 0) {
        protectedAtLevel = unionClipperPaths([
          ...protectedAtLevel,
          ...modelFootprintPaths,
        ], STEPDOWN_CLIPPER_OPTIONS)
        if (!usedOpenSliceFallback) {
          warnings.push({ code: 'surface3dOpenMesh' })
          usedOpenSliceFallback = true
        }
      }

      const sliceArea = calculateClipperArea(slicePaths, STEPDOWN_CLIPPER_OPTIONS)
      const isCriticalFloorLevel = criticalLevels.some((criticalLevel) => sameZ(criticalLevel, z))
      const levelOutlineChords = serializeCurveChords(levelOutlinePaths)
      const protectedAtLevelChords = serializeCurveChords(protectedAtLevel)
      workItems.push({
        levelIndex: li,
        z,
        protectionZ,
        levelOutlinePaths,
        ...(levelOutlineChords.length > 0 ? { levelOutlineChords } : {}),
        protectedAtLevel,
        ...(protectedAtLevelChords.length > 0 ? { protectedAtLevelChords } : {}),
        appliedDecimation,
        initialInset,
        barSection: barSectionAtZ(project, z),
        isCriticalFloorLevel,
        sliceArea,
        protectedAboveCount: protectedAbovePaths.length,
      })

      const isSolidFloor = sliceArea > 0.95 * silhouetteArea
      if (isSolidFloor || (modelSection.openChainCount > 0 && slicePaths.length === 0)) {
        const solidFloorPaths = useModelFloorEnvelope && slicePaths.length > 0 && modelKeepOutPaths.length > 0
          ? modelKeepOutPaths
          : modelFootprintPaths
        protectedAbovePaths = unionClipperPaths([
          ...protectedAbovePaths,
          ...solidFloorPaths,
        ], STEPDOWN_CLIPPER_OPTIONS)
      } else if (slicePaths.length > 0) {
        if (
          modelKeepOutPaths.length === 0
          && surroundingProtectedPaths.length === 0
          && retainedPaths.length === 0
          && neighbourKeepOutPaths.length === 0
        ) {
          protectedAbovePaths = protectedAtLevel
        } else {
          protectedAbovePaths = unionClipperPaths([
            ...protectedAbovePaths,
            ...slicePaths,
          ], STEPDOWN_CLIPPER_OPTIONS)
        }
      }
    }

    return { workItems, finalDecimation: appliedDecimation }
  }

  const assembleResolvedStepdown = (
    outputs: readonly StepdownLevelWorkerOutput[],
    finalDecimation: number,
  ): Resolve3DSurfaceStepdownResult => {
    const levels: Resolved3DSurfaceLevel[] = []
    for (let i = 0; i < outputs.length; i += 1) {
      const out = outputs[i]
      if (operation.debugToolpath) {
        warnings.push({ code: 'debug', params: { text: `Debug: Z=${out.z.toFixed(4)} protectionZ=${out.protectionZ.toFixed(4)} sliceArea=${out.sliceArea.toFixed(4)} protectedAbovePaths=${out.protectedAboveCount} clearable=${out.clearablePaths.length}` } })
      }
      if (out.clearablePaths.length > 0) {
        if (out.insetRegions.length === 0) {
          if (out.isCriticalFloorLevel) {
            warnings.push({ code: 'surface3dFloorCollapsed', params: { z: out.z.toFixed(4) } })
          }
          if (operation.debugToolpath) {
            warnings.push({ code: 'debug', params: { text: `Debug: Z=${out.z.toFixed(4)} no machinable region after initial inset` } })
          }
        } else {
          levels.push({
            z: out.z,
            clearablePaths: out.clearablePaths,
            baseRegions: out.baseRegions,
            insetRegions: out.insetRegions,
            isCriticalFloorLevel: out.isCriticalFloorLevel,
          })
        }
      } else if (operation.debugToolpath) {
        warnings.push({ code: 'debug', params: { text: `Debug: Z=${out.z.toFixed(4)} fully protected — no clearance area` } })
      }
    }

    if (levels.length === 0) {
      warnings.push({ code: 'surface3dNoLevels' })
    }

    return {
      ok: true,
      resolved: {
        operationId: operation.id,
        safeZ,
        tool,
        direction,
        effectiveStepover,
        maxLinkDistance,
        decimationTolerance: finalDecimation,
        regionMasked: regionMask !== null,
        levels,
        warnings,
      },
    }
  }

  const sliceSetup: StepdownSliceWorkerSetup = {
    models: sliceModelSpecs,
    protectionLevels: envelopeProtectionLevels,
  }
  const sectionJobs: ComputeJob<StepdownSliceWorkerJob>[] = envelopeProtectionLevels.map((_, idx) => ({
    jobIndex: idx,
    payload: { levelIndex: idx, phase: 'sections' },
  }))
  const levelSetup: StepdownLevelWorkerSetup = { cleanupEpsilon: 1e-3 }

  const hasAnyUndercutModel = sliceModelSpecs.some((spec) => spec.computeUndercut)
  const allModelsHaveCachedSliceIndex = targetHasCachedSliceIndex && neighbourHasCachedSliceIndex
  const sliceLocallyInOneSweep =
    envelopeProtectionLevels.length < 8
    || (allModelsHaveCachedSliceIndex && !hasAnyUndercutModel && envelopeProtectionLevels.length <= 16)

  if (runAsync && options?.surfaceBatchPool) {
    const pool = options.surfaceBatchPool
    const baseContextKey = options.contextKey ?? operation.id
    const modelsKey = sliceModelSpecs
      .map((m) => `${m.featureId}:${m.meshHash ?? ''}:${m.decimationTolerance}:${m.units}:${m.computeUndercut ? 1 : 0}:${m.role ?? ''}`)
      .join(',')
    const levelsKey = envelopeProtectionLevels.map((z) => z.toFixed(6)).join(',')
    const sliceContextKey = `${baseContextKey}|sd-slice|${modelsKey}|${levelsKey}`
    const levelContextKey = `${baseContextKey}|sd-level|eps=${levelSetup.cleanupEpsilon}`
    const signal = options.signal

    return (async (): Promise<Resolve3DSurfaceStepdownResult> => {
      let sliceOutputs: StepdownSliceWorkerResult[]
      let targetSectionKeepOuts: ClipperPath[][]
      let neighbourSectionKeepOuts: ClipperPath[][]

      if (sliceLocallyInOneSweep) {
        const localSliceInstance = createStepdownSliceKernelInstance(sliceSetup, {
          hosts: localSliceHosts,
          skipChordSerialization: true,
        })
        sliceOutputs = localSliceInstance.run(sectionJobs).map((res) => res.payload)
        const prepared = prepareUndercutPhaseJobs(sliceOutputs)
        targetSectionKeepOuts = prepared.targetSectionKeepOuts
        neighbourSectionKeepOuts = prepared.neighbourSectionKeepOuts
        if (prepared.undercutJobs.length > 0) {
          const undercutOutputs = localSliceInstance.run(prepared.undercutJobs).map((res) => res.payload)
          mergeUndercutPhaseOutputs(sliceOutputs, undercutOutputs)
        }
        localSliceInstance.dispose?.()
      } else {
        const sectionJobResults = await runSurfaceKernelBatch(
          pool,
          SURFACE_KERNEL_IDS.stepdownSlices,
          sliceSetup,
          sectionJobs,
          createStepdownSliceKernelInstance,
          { contextKey: sliceContextKey, signal },
        )
        sliceOutputs = sectionJobResults.map((res) => {
          const payload = res.payload
          for (let m = 0; m < payload.models.length; m += 1) {
            const modelOut = payload.models[m]
            restoreCurveChords(modelOut.section.paths, modelOut.sectionChords)
          }
          return payload
        })
        const prepared = prepareUndercutPhaseJobs(sliceOutputs)
        targetSectionKeepOuts = prepared.targetSectionKeepOuts
        neighbourSectionKeepOuts = prepared.neighbourSectionKeepOuts
        if (prepared.undercutJobs.length > 0) {
          const undercutJobResults = await runSurfaceKernelBatch(
            pool,
            SURFACE_KERNEL_IDS.stepdownSlices,
            sliceSetup,
            prepared.undercutJobs,
            createStepdownSliceKernelInstance,
            { contextKey: sliceContextKey, signal },
          )
          const undercutOutputs = undercutJobResults.map((res) => {
            const payload = res.payload
            for (let m = 0; m < payload.models.length; m += 1) {
              const modelOut = payload.models[m]
              if (modelOut.undercutShadow) {
                restoreCurveChords(modelOut.undercutShadow.shadow, modelOut.undercutShadowChords)
              }
            }
            return payload
          })
          mergeUndercutPhaseOutputs(sliceOutputs, undercutOutputs)
        }
      }

      const folded = foldSliceResultsAndBuildWork(sliceOutputs, targetSectionKeepOuts, neighbourSectionKeepOuts)
      if (folded.aborted) return folded.aborted

      let totalWorkContourPoints = 0
      for (let wi = 0; wi < folded.workItems.length; wi += 1) {
        const item = folded.workItems[wi]
        totalWorkContourPoints += countPathVertices(item.levelOutlinePaths) + countPathVertices(item.protectedAtLevel)
      }
      const dispatchStepdownLevelsToWorkers =
        folded.workItems.length >= 6 || totalWorkContourPoints >= 4000

      if (!dispatchStepdownLevelsToWorkers) {
        const localLevelInstance = createStepdownLevelKernelInstance(levelSetup)
        const levelOutputs = folded.workItems.length > 0
          ? localLevelInstance.run([{ jobIndex: 0, payload: { items: folded.workItems } }])[0].payload.items
          : []
        localLevelInstance.dispose?.()
        return assembleResolvedStepdown(levelOutputs, folded.finalDecimation)
      }

      const levelJobs = batchStepdownLevelJobs(folded.workItems)
      const levelJobResults = await runSurfaceKernelBatch(
        pool,
        SURFACE_KERNEL_IDS.stepdownLevels,
        levelSetup,
        levelJobs,
        createStepdownLevelKernelInstance,
        { contextKey: levelContextKey, signal },
      )
      const outputs: StepdownLevelWorkerOutput[] = []
      for (let i = 0; i < levelJobResults.length; i += 1) {
        for (const item of levelJobResults[i].payload.items) {
          restoreCurveChords(item.clearablePaths, item.clearableChords)
          restoreCurveChords(collectPocketRegionContours(item.baseRegions), item.baseRegionChords)
          restoreCurveChords(collectPocketRegionContours(item.insetRegions), item.insetRegionChords)
          outputs.push(item)
        }
      }
      return assembleResolvedStepdown(outputs, folded.finalDecimation)
    })()
  }

  const sliceInstance = createStepdownSliceKernelInstance(sliceSetup, {
    hosts: localSliceHosts,
    skipChordSerialization: true,
  })
  const sliceOutputs = sliceInstance.run(sectionJobs).map((res) => res.payload)
  const { undercutJobs, targetSectionKeepOuts, neighbourSectionKeepOuts } = prepareUndercutPhaseJobs(sliceOutputs)
  if (undercutJobs.length > 0) {
    const undercutOutputs = sliceInstance.run(undercutJobs).map((res) => res.payload)
    mergeUndercutPhaseOutputs(sliceOutputs, undercutOutputs)
  }
  sliceInstance.dispose?.()
  const folded = foldSliceResultsAndBuildWork(sliceOutputs, targetSectionKeepOuts, neighbourSectionKeepOuts)
  if (folded.aborted) return folded.aborted
  const levelInstance = createStepdownLevelKernelInstance(levelSetup)
  const levelOutputs = folded.workItems.length > 0
    ? levelInstance.run([{ jobIndex: 0, payload: { items: folded.workItems } }])[0].payload.items
    : []
  levelInstance.dispose?.()
  return assembleResolvedStepdown(levelOutputs, folded.finalDecimation)
}
