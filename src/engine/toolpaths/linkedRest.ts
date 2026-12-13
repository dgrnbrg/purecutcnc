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
import type { Operation, Point, Project } from '../../types/project'
import { findOperationTool } from '../../toolPolicy'
import { bowlTrayReach } from '../../bowlTrayGeometry'
import { effectiveToolTipRadius, taperedBallReach } from '../../taperedBallGeometry'
import { cutterSurfaceZ } from '../simulation/tools'
import { isRestSource, linkedRestSettings } from '../operations/operationChains'
import type { SurfaceRestInput } from './finishSurface'
import { DEFAULT_CLIPPER_SCALE, fromClipperPath, normalizeToolForProject, resolveFeatureZSpan, toClipperPath } from './geometry'
import type { ClosedGuideFragment } from './guideFragments'
import { differenceClipperPaths, intersectClipperPaths, unionClipperPaths } from './modelProtection'
import { appendAll } from './appendAll'
import { serializeCurveChords } from './curveChordEvidence'
import { blellochUnionClipperPaths, toConservativeUpperF32 } from './fastSweepingGeodesic'
import {
  CLIPPER_WASM_END_TYPE,
  CLIPPER_WASM_JOIN_TYPE,
  differencePathsWasm,
  intersectPathsWasm,
  offsetPolygons,
  runRestCoveragePipelineWasm,
  runSweptUnionWasm,
  unionPathsWasm,
  type ClipperEndType,
} from '../clipperWasm'
import { buildMaskFromClipperPaths } from './regions'
import { resolveRegionDomainCurve } from './regionDomain'
import { precedingSurfaceStockOperations, type SurfaceStockSourcePass } from './surfaceStockMap'
import type { ClipperPath, GeneratedRestRegion, NormalizedTool, ToolpathMove, ToolpathResult } from './types'
import type { ToolpathWarning } from './warningCodes'
import { warningSeverity } from './warningCodes'
import { resolvedFeatureMap } from '../../store/helpers/resolveFeatures'
import { generateStepLevels } from './pocket'
import type { ComputeJob, ComputeKernelInstance } from '../computePool/protocol'
import {
  SURFACE_KERNEL_IDS,
  runSurfaceKernelBatch,
  type SurfaceComputePoolProvider,
} from './surfaceParallelKernels'

const GRID = 1 / DEFAULT_CLIPPER_SCALE
const SWEEP_TOLERANCE = 4 * GRID

type RestPathGenerator = (operation: Operation, domain?: LinkedRestDomain) => ToolpathResult | null
type AsyncRestPathGenerator = (
  operation: Operation,
  domain?: LinkedRestDomain,
) => Promise<ToolpathResult | null>

interface CutCoverage {
  radius: number
  readonly byDepth: Map<number, ClipperPath[]>
  readonly moves: readonly ToolpathMove[]
  readonly tool: NormalizedTool
  atDepth(z: number): ClipperPath[]
}

export interface LinkedRestSweepSetup {
  readonly priorPasses: ReadonlyArray<{
    readonly moves: readonly ToolpathMove[]
    readonly tool: NormalizedTool
  }>
}

export interface LinkedRestSweepJob {
  readonly priorPassIndex: number
  readonly z: number
}

export interface LinkedRestSweepResult {
  readonly priorPassIndex: number
  readonly z: number
  readonly swept: ClipperPath[]
}

export function createLinkedRestSweepKernelInstance(
  setup: LinkedRestSweepSetup,
): ComputeKernelInstance<LinkedRestSweepJob, LinkedRestSweepResult> {
  return {
    run(jobs) {
      return jobs.map((job) => {
        const { priorPassIndex, z } = job.payload
        const pass = setup.priorPasses[priorPassIndex]
        const swept = pass ? sweptMovesAtDepth(pass.moves, pass.tool, z) : []
        return {
          jobIndex: job.jobIndex,
          payload: { priorPassIndex, z, swept },
        }
      })
    },
  }
}

function toWasmEndType(end: number): ClipperEndType {
  if (end === ClipperLib.EndType.etOpenSquare) return CLIPPER_WASM_END_TYPE.OpenSquare
  if (end === ClipperLib.EndType.etOpenRound) return CLIPPER_WASM_END_TYPE.OpenRound
  return CLIPPER_WASM_END_TYPE.ClosedPolygon
}

function offset(paths: ClipperPath[], radius: number, end: number): ClipperPath[] {
  if (paths.length === 0 || radius <= GRID) return []
  return offsetPolygons(
    paths,
    radius * DEFAULT_CLIPPER_SCALE,
    CLIPPER_WASM_JOIN_TYPE.Round,
    toWasmEndType(end),
    2,
    1,
  )
}

export function profileRadius(tool: NormalizedTool, tipZ: number, z: number): number {
  if (tipZ > z + GRID / 10) return 0
  const dz = Math.max(0, z - tipZ)
  if (tool.bowlTray) return bowlTrayReach(tool.bowlTray, dz)
  if (tool.taperedBall) {
    return dz >= tool.taperedBall.cuttingLength - GRID / 10
      ? tool.taperedBall.outerRadius
      : taperedBallReach(tool.taperedBall, dz)
  }
  const r = tool.radius
  if (tool.type === 'flat_endmill' || tool.type === 'drill') {
    return r
  }
  if (tool.type === 'ball_endmill') {
    return dz >= r ? r : Math.sqrt(Math.max(0, 2 * r * dz - dz * dz))
  }
  if (tool.type === 'v_bit') {
    const includedAngle = Math.max(1, Math.min(179, tool.vBitAngle ?? 60))
    const slope = Math.tan((includedAngle * Math.PI) / 360)
    return slope <= 1e-9 ? r : Math.min(r, dz * slope)
  }
  const heightAt = (radius: number) =>
    cutterSurfaceZ(tool.type, r, tipZ, radius, tool.vBitAngle, tool.taperedBall ?? undefined)
  const outer = heightAt(r)
  if (outer === null) return 0
  if (outer <= z + GRID / 10) return r
  let lower = 0
  let upper = r
  while (upper - lower > GRID) {
    const mid = (upper + lower) / 2
    if ((heightAt(mid) ?? Infinity) <= z) lower = mid
    else upper = mid
  }
  return lower
}

/** Dual-32-bit FNV-1a hash folded into an exact 53-bit safe integer key. */
export function hashClipperPath(path: ClipperPath): number {
  let h1 = 0x811c9dc5 | 0
  let h2 = 0x811c9dc5 | 0
  const len = path.length
  h1 = Math.imul(h1 ^ len, 0x01000193)
  h2 = Math.imul(h2 ^ Math.imul(len, 0x9e3779b1 | 0), 0x01000193)
  for (let i = 0; i < len; i += 1) {
    const pt = path[i]
    const x = pt.X | 0
    const y = pt.Y | 0
    h1 = Math.imul(h1 ^ x, 0x01000193)
    h1 = Math.imul(h1 ^ y, 0x01000193)
    h2 = Math.imul(h2 ^ (x + (0x9e3779b9 | 0)), 0x01000193)
    h2 = Math.imul(h2 ^ (y + (0x85ebca6b | 0)), 0x01000193)
  }
  return ((h1 & ((1 << 21) - 1)) * 4294967296) + (h2 >>> 0)
}

function clipperPathsEqual(a: ClipperPath, b: ClipperPath): boolean {
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i += 1) {
    if (a[i].X !== b[i].X || a[i].Y !== b[i].Y) return false
  }
  return true
}

/** Deduplicate XY Clipper paths using a 53-bit integer hash + exact coordinate equality. */
export function dedupeSweepPaths(
  paths: readonly ClipperPath[],
  hashFn: (path: ClipperPath) => number = hashClipperPath,
): ClipperPath[] {
  const buckets = new Map<number, ClipperPath[]>()
  const unique: ClipperPath[] = []
  for (let i = 0; i < paths.length; i += 1) {
    const path = paths[i]
    const hash = hashFn(path)
    let bucket = buckets.get(hash)
    if (!bucket) {
      bucket = [path]
      buckets.set(hash, bucket)
      unique.push(path)
      continue
    }
    let duplicate = false
    for (let j = 0; j < bucket.length; j += 1) {
      if (clipperPathsEqual(bucket[j], path)) {
        duplicate = true
        break
      }
    }
    if (!duplicate) {
      bucket.push(path)
      unique.push(path)
    }
  }
  return unique
}

/** Sweep a conservative cutter cross section over the part of a cut that reaches z. */
export function sweptMovesAtDepth(moves: readonly ToolpathMove[], tool: NormalizedTool, z: number): ClipperPath[] {
  const pathsByRadius = new Map<number, ClipperPath[]>()
  let active: { radius: number; points: ClipperPath } | undefined
  for (const move of moves) {
    if (move.kind === 'rapid' || move.kind === 'plunge'
      || (move.from.x === move.to.x && move.from.y === move.to.y)
      || Math.min(move.from.z, move.to.z) > z + GRID / 10) {
      active = undefined
      continue
    }
    let { from, to } = move
    if (Math.max(from.z, to.z) > z + GRID / 10) {
      const t = (z - from.z) / (to.z - from.z)
      const atDepth = { x: from.x + t * (to.x - from.x), y: from.y + t * (to.y - from.y), z }
      if (from.z > z) from = atDepth
      else to = atDepth
    }
    const rawTipZ = Math.max(from.z, to.z)
    const upperTipZ = toConservativeUpperF32(rawTipZ)
    const tipZ = rawTipZ <= z
      ? Math.min(z, upperTipZ)
      : Math.min(z + GRID / 10, upperTipZ)
    const radius = Math.floor(profileRadius(tool, tipZ, z) / GRID) * GRID
    if (radius <= GRID) {
      active = undefined
      continue
    }
    const [first, last] = toClipperPath([from, to])
    const tail = active?.points.at(-1)
    if (active?.radius === radius && tail?.X === first.X && tail.Y === first.Y) {
      active.points.push(last)
    } else {
      const points = [first, last]
      const paths = pathsByRadius.get(radius)
      if (paths) paths.push(points)
      else pathsByRadius.set(radius, [points])
      active = { radius, points }
    }
  }
  if (pathsByRadius.size === 0) return []
  const groups = [...pathsByRadius.entries()].map(([radius, paths]) => ({
    radiusScaled: radius * DEFAULT_CLIPPER_SCALE,
    paths: dedupeSweepPaths(paths),
  }))
  return runSweptUnionWasm(groups, 1.0)
}

/**
 * Pairwise `O(log N)` Blelloch binary-tree polygon union for `linkedRest.ts`,
 * preserving Seam 4 WASM Clipper2 + curve-chord handling.
 */
export function parallelUnionClipperPaths(groups: readonly (readonly ClipperPath[])[]): ClipperPath[] {
  return blellochUnionClipperPaths(groups, (left, right) => {
    const combined: ClipperPath[] = []
    appendAll(combined, left)
    appendAll(combined, right)
    return serializeCurveChords(combined).length > 0
      ? unionClipperPaths(combined)
      : unionPathsWasm(combined)
  })
}

function coverageFor(result: ToolpathResult, tool: NormalizedTool): CutCoverage {
  const byDepth = new Map<number, ClipperPath[]>()
  return {
    radius: tool.radius,
    byDepth,
    moves: result.moves,
    tool,
    atDepth(z) {
      const cached = byDepth.get(z)
      if (cached) return cached
      const covered = sweptMovesAtDepth(result.moves, tool, z)
      byDepth.set(z, covered)
      return covered
    },
  }
}

function collectWarmSweepDepths(
  project: Project,
  settings: Operation,
  priorCoverages: readonly CutCoverage[],
): number[] {
  const zSet = new Set<number>()
  const featuresById = resolvedFeatureMap(project)
  if (settings.target.source === 'features' && settings.stepdown > 0) {
    for (const id of settings.target.featureIds) {
      const feature = featuresById.get(id)
      if (!feature) continue
      const span = resolveFeatureZSpan(project, feature)
      if (span.max > span.min) {
        for (const z of generateStepLevels(span.max, span.min, settings.stepdown)) {
          zSet.add(z)
        }
      }
    }
  }
  for (const cov of priorCoverages) {
    for (const m of cov.moves) {
      if (m.kind === 'cut') {
        zSet.add(m.to.z)
      }
    }
  }
  return [...zSet]
}

export async function warmLinkedRestCoverageAsync(
  coverages: readonly CutCoverage[],
  zLevels: readonly number[],
  surfaceBatchPool?: SurfaceComputePoolProvider,
): Promise<void> {
  if (!surfaceBatchPool || coverages.length === 0 || zLevels.length === 0) return
  const setup: LinkedRestSweepSetup = {
    priorPasses: coverages.map((cov) => ({ moves: cov.moves, tool: cov.tool })),
  }
  const jobs: ComputeJob<LinkedRestSweepJob>[] = []
  for (let priorPassIndex = 0; priorPassIndex < coverages.length; priorPassIndex += 1) {
    const cov = coverages[priorPassIndex]
    for (const z of zLevels) {
      if (cov.byDepth.has(z)) continue
      jobs.push({ jobIndex: jobs.length, payload: { priorPassIndex, z } })
    }
  }
  if (jobs.length < 2) return
  const results = await runSurfaceKernelBatch(
    surfaceBatchPool,
    SURFACE_KERNEL_IDS.linkedRestSweep,
    setup,
    jobs,
    createLinkedRestSweepKernelInstance,
  )
  for (let i = 0; i < results.length; i += 1) {
    const { priorPassIndex, z, swept } = results[i].payload
    coverages[priorPassIndex]?.byDepth.set(z, swept)
  }
}

export interface LinkedRestDomain {
  area(z: number, eligible: ClipperPath[], centres: ClipperPath[]): ClipperPath[]
  curves(z: number, fragments: ClosedGuideFragment[]): ClosedGuideFragment[]
  surfaceRest?: SurfaceRestInput
}

function remainingAreas(
  previous: readonly CutCoverage[],
  toolRadius: number,
  generated: Map<number, ClipperPath[]>,
): LinkedRestDomain {
  const coveredUnionByLevel = new Map<number, ClipperPath[]>()
  const coveredByLevel = new Map<number, ClipperPath[]>()
  const unionPaths = (paths: ClipperPath[]): ClipperPath[] => (
    serializeCurveChords(paths).length > 0 ? unionClipperPaths(paths) : unionPathsWasm(paths)
  )
  const differencePaths = (subject: ClipperPath[], clip: ClipperPath[]): ClipperPath[] => (
    serializeCurveChords(subject).length > 0 || serializeCurveChords(clip).length > 0
      ? differenceClipperPaths(subject, clip)
      : differencePathsWasm(subject, clip)
  )
  const intersectPaths = (subject: ClipperPath[], clip: ClipperPath[]): ClipperPath[] => (
    serializeCurveChords(subject).length > 0 || serializeCurveChords(clip).length > 0
      ? intersectClipperPaths(subject, clip)
      : intersectPathsWasm(subject, clip)
  )
  const ensureCoveredUnion = (z: number): ClipperPath[] => {
    let union = coveredUnionByLevel.get(z)
    if (!union) {
      const perPass = previous.map((pass) => pass.atDepth(z)).filter((paths) => paths.length > 0)
      union = perPass.length === 0
        ? []
        : perPass.length === 1
          ? unionPathsWasm(perPass[0])
          : blellochUnionClipperPaths(perPass, (left, right) => {
              const combined: ClipperPath[] = []
              appendAll(combined, left)
              appendAll(combined, right)
              return unionPathsWasm(combined)
            })
      coveredUnionByLevel.set(z, union)
    }
    return union
  }
  const remaining = (z: number, eligible: ClipperPath[]): ClipperPath[] => {
    let covered = coveredByLevel.get(z)
    if (!covered) {
      const union = ensureCoveredUnion(z)
      // Suppress integer-grid and tessellation crumbs. The overlap below
      // still brings the cutter into the previous pass at a real handoff.
      covered = offset(union, SWEEP_TOLERANCE, ClipperLib.EndType.etClosedPolygon)
      coveredByLevel.set(z, covered)
    }
    return differencePaths(eligible, covered)
  }
  const remember = (z: number, paths: ClipperPath[]) => {
    if (paths.length === 0) return
    generated.set(z, unionPaths([...(generated.get(z) ?? []), ...paths]))
  }
  return {
    area(z, eligible, centres) {
      if (centres.length === 0) return []
      if (serializeCurveChords(eligible).length === 0 && serializeCurveChords(centres).length === 0) {
        const coveredUnion = ensureCoveredUnion(z)
        const { allowed, remember: reached } = runRestCoveragePipelineWasm({
          prevSwept: coveredUnion,
          eligible,
          centres,
          toolRadiusScaled: toolRadius * DEFAULT_CLIPPER_SCALE,
          sweepToleranceScaled: SWEEP_TOLERANCE * DEFAULT_CLIPPER_SCALE,
        })
        if (reached.length > 0) {
          remember(z, reached)
        }
        return allowed
      }
      const residual = remaining(z, eligible)
      const search = offset(residual, toolRadius + SWEEP_TOLERANCE, ClipperLib.EndType.etClosedPolygon)
      const allowed = intersectPaths(centres, search)
      if (allowed.length > 0) {
        const reachable = offset(allowed, toolRadius, ClipperLib.EndType.etClosedPolygon)
        remember(z, intersectPaths(residual, reachable))
      }
      return allowed
    },
    curves(z, fragments) {
      const guidePaths = fragments.map(({ points, closed }) => (
        toClipperPath(closed ? [...points, points[0]] : points)
      ))
      // The edge generators already account for the wall, manual Regions,
      // and obstacles. Only the swept corridor of their legal guide is eligible.
      const eligible = offset(guidePaths, toolRadius, ClipperLib.EndType.etOpenRound)
      const residual = remaining(z, eligible)
      const allowed = offset(residual, toolRadius + SWEEP_TOLERANCE, ClipperLib.EndType.etClosedPolygon)
      const mask = buildMaskFromClipperPaths(allowed)
      if (!mask) return []
      const clipped = fragments.flatMap(({ points, closed }) => resolveRegionDomainCurve(points, closed, mask, 0))
      if (clipped.length > 0) remember(z, residual)
      return clipped
    },
  }
}

function blocked(operation: Operation, warning: ToolpathWarning): ToolpathResult {
  return { operationId: operation.id, moves: [], warnings: [warning], bounds: null }
}

function hasCut(result: ToolpathResult): boolean {
  return result.moves.some(({ kind, from, to }) => kind === 'cut' && (from.x !== to.x || from.y !== to.y))
}

function generatedRegions(levels: Map<number, ClipperPath[]>): GeneratedRestRegion[] {
  return [...levels.entries()].sort(([a], [b]) => b - a).map(([z, paths]) => ({
    z,
    loops: paths.map((path): Point[] => fromClipperPath(path)),
  }))
}

export interface LinkedRestAsyncOptions {
  readonly surfaceBatchPool?: SurfaceComputePoolProvider
}

/** Resolve the prefix once in the same top-down setup frame as the requested pass. */
export function generateLinkedRest(
  project: Project,
  operation: Operation,
  prefix: readonly Operation[],
  generate: RestPathGenerator,
): ToolpathResult {
  return runGenerateLinkedRestPipeline(project, operation, prefix, generate, false, undefined) as ToolpathResult
}

export async function generateLinkedRestAsync(
  project: Project,
  operation: Operation,
  prefix: readonly Operation[],
  generateAsync: AsyncRestPathGenerator,
  options?: LinkedRestAsyncOptions,
): Promise<ToolpathResult> {
  return await (runGenerateLinkedRestPipeline(
    project,
    operation,
    prefix,
    generateAsync,
    true,
    options?.surfaceBatchPool,
  ) as Promise<ToolpathResult>)
}

function runGenerateLinkedRestPipeline(
  project: Project,
  operation: Operation,
  prefix: readonly Operation[],
  generate: RestPathGenerator | AsyncRestPathGenerator,
  runAsync: boolean,
  surfaceBatchPool: SurfaceComputePoolProvider | undefined,
): ToolpathResult | Promise<ToolpathResult> {
  const root = prefix[0]
  const invalid = (name: string) => blocked(operation, {
    code: 'restChainInvalidPass',
    params: { operation: name },
  })
  if (!root || !isRestSource(root)
    || (root.kind !== 'pocket' && root.kind !== 'finish_surface' && root.edgeStrategy === 'trochoidal')) {
    return invalid(root?.name ?? operation.name)
  }

  const isSurfaceChain = root.kind === 'finish_surface'

  const runPassLoop = async (): Promise<ToolpathResult> => {
    const priorSurfacePasses: SurfaceStockSourcePass[] = []
    if (isSurfaceChain) {
      for (const precedingOp of precedingSurfaceStockOperations(project, operation)) {
        const precedingToolRecord = findOperationTool(project, precedingOp)
        if (!precedingToolRecord) continue
        const precedingTool = normalizeToolForProject(precedingToolRecord, project)
        const precedingResult = await generate(precedingOp)
        if (precedingResult && precedingResult.moves.length > 0) {
          priorSurfacePasses.push({ tool: precedingTool, moves: precedingResult.moves })
        }
      }
    }

    const previous: CutCoverage[] = []
    let previousTipRadius: number | undefined
    let previousSurfacePass: { operation: Operation; tool: NormalizedTool } | undefined
    for (const pass of [...prefix, operation]) {
      const toolRecord = findOperationTool(project, pass)
      if (!toolRecord) return pass === operation ? blocked(operation, { code: 'noToolAssigned' }) : invalid(pass.name)
      const tool = normalizeToolForProject(toolRecord, project)
      const tipRadius = effectiveToolTipRadius(tool)
      if (!Number.isFinite(tool.radius) || tool.radius <= GRID
        || !Number.isFinite(tipRadius) || tipRadius <= GRID || tool.type === 'drill') {
        return invalid(pass.name)
      }
      if (pass !== root && (pass.chainLink?.role !== 'rest' || pass.kind !== root.kind)) return invalid(pass.name)
      if (previousTipRadius !== undefined && tipRadius >= previousTipRadius) {
        return blocked(operation, { code: 'restChainSmallerTool', params: { operation: pass.name } })
      }
      const settings = pass === root ? pass : linkedRestSettings(root, pass)
      const levels = new Map<number, ClipperPath[]>()
      if (!isSurfaceChain && pass !== root && surfaceBatchPool && previous.length > 0) {
        await warmLinkedRestCoverageAsync(
          previous,
          collectWarmSweepDepths(project, settings, previous),
          surfaceBatchPool,
        )
      }
      const domain: LinkedRestDomain | undefined = pass === root
        ? undefined
        : isSurfaceChain
          ? {
              area: () => [],
              curves: () => [],
              surfaceRest: {
                priorPasses: [...priorSurfacePasses],
                previousPass: previousSurfacePass!,
              },
            }
          : remainingAreas(previous, tool.bowlTray?.flatRadius ?? tool.radius, levels)
      const result = await generate(settings, domain)
      if (!result || (pass === root && !hasCut(result))) return invalid(pass.name)
      if (pass !== operation && result.collidingMoveIndices?.length) return invalid(pass.name)
      if (result.warnings.some((warning) => warningSeverity(warning.code) === 'error'
        || warning.code === 'noToolAssigned' || warning.code === 'stepdownPositive'
        || warning.code === 'operationStepoverRatioRange' || warning.code === 'toolDiameterPositive')) {
        return pass === operation ? result : invalid(pass.name)
      }
      if (pass === operation) {
        return isSurfaceChain ? result : { ...result, generatedRestRegions: generatedRegions(levels) }
      }
      previousTipRadius = tipRadius
      if (isSurfaceChain) {
        priorSurfacePasses.push({ tool, moves: result.moves })
        previousSurfacePass = { operation: settings, tool }
      } else {
        previous.push(coverageFor(result, tool))
      }
    }
    return invalid(operation.name)
  }

  if (runAsync) {
    return runPassLoop()
  }

  const syncGen = generate as RestPathGenerator
  const priorSurfacePasses: SurfaceStockSourcePass[] = []
  if (isSurfaceChain) {
    for (const precedingOp of precedingSurfaceStockOperations(project, operation)) {
      const precedingToolRecord = findOperationTool(project, precedingOp)
      if (!precedingToolRecord) continue
      const precedingTool = normalizeToolForProject(precedingToolRecord, project)
      const precedingResult = syncGen(precedingOp)
      if (precedingResult && precedingResult.moves.length > 0) {
        priorSurfacePasses.push({ tool: precedingTool, moves: precedingResult.moves })
      }
    }
  }

  const previous: CutCoverage[] = []
  let previousTipRadius: number | undefined
  let previousSurfacePass: { operation: Operation; tool: NormalizedTool } | undefined
  for (const pass of [...prefix, operation]) {
    const toolRecord = findOperationTool(project, pass)
    if (!toolRecord) return pass === operation ? blocked(operation, { code: 'noToolAssigned' }) : invalid(pass.name)
    const tool = normalizeToolForProject(toolRecord, project)
    const tipRadius = effectiveToolTipRadius(tool)
    if (!Number.isFinite(tool.radius) || tool.radius <= GRID
      || !Number.isFinite(tipRadius) || tipRadius <= GRID || tool.type === 'drill') {
      return invalid(pass.name)
    }
    if (pass !== root && (pass.chainLink?.role !== 'rest' || pass.kind !== root.kind)) return invalid(pass.name)
    if (previousTipRadius !== undefined && tipRadius >= previousTipRadius) {
      return blocked(operation, { code: 'restChainSmallerTool', params: { operation: pass.name } })
    }
    const settings = pass === root ? pass : linkedRestSettings(root, pass)
    const levels = new Map<number, ClipperPath[]>()
    const domain: LinkedRestDomain | undefined = pass === root
      ? undefined
      : isSurfaceChain
        ? {
            area: () => [],
            curves: () => [],
            surfaceRest: {
              priorPasses: [...priorSurfacePasses],
              previousPass: previousSurfacePass!,
            },
          }
        : remainingAreas(previous, tool.bowlTray?.flatRadius ?? tool.radius, levels)
    const result = syncGen(settings, domain)
    if (!result || (pass === root && !hasCut(result))) return invalid(pass.name)
    if (pass !== operation && result.collidingMoveIndices?.length) return invalid(pass.name)
    if (result.warnings.some((warning) => warningSeverity(warning.code) === 'error'
      || warning.code === 'noToolAssigned' || warning.code === 'stepdownPositive'
      || warning.code === 'operationStepoverRatioRange' || warning.code === 'toolDiameterPositive')) {
      return pass === operation ? result : invalid(pass.name)
    }
    if (pass === operation) {
      return isSurfaceChain ? result : { ...result, generatedRestRegions: generatedRegions(levels) }
    }
    previousTipRadius = tipRadius
    if (isSurfaceChain) {
      priorSurfacePasses.push({ tool, moves: result.moves })
      previousSurfacePass = { operation: settings, tool }
    } else {
      previous.push(coverageFor(result, tool))
    }
  }
  return invalid(operation.name)
}
