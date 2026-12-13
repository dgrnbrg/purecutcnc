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

/**
 * The combined model as a simulation-grid height raster (issue #1268).
 *
 * The model is the solid the viewport already folds (`buildCombinedModelSolid`
 * in `csg.ts`, hidden features included — visibility is a view setting), plus the imported models a flat fold leaves out because the
 * viewport draws them as their own mesh. Seen from a setup's face it is that
 * project turned into the setup's frame (`projectInSetupFrame`, the same turn
 * the simulation runs on), with the other face's blind subtracts removed
 * exactly as generation removes them (`withoutUnreachableSubtracts`). Its top
 * surface is sampled at every grid cell centre: the highest model triangle over
 * that point, or the stock bottom where the model has no material.
 *
 * A heightfield only sees the topmost surface, so an undercut reads as solid
 * down to the stock bottom; that is the same limit the simulation itself has.
 */

import type { Manifold as ManifoldSolid, ManifoldToplevel } from 'manifold-3d'
import { flatFaceProject } from '../aroundFrame'
import { barStockSolid, buildCombinedModelSolid, getManifoldModule, loadSTLTransformedGeometry, ROUND_BAR_SEGMENTS } from '../csg'
import { DEFAULT_ARC_STEP_RADIANS } from '../profilePolyline'
import { projectInSetupFrame } from '../setupFrameProject'
import { setupFace, setupFrame, type SetupFrame } from '../setupOrientation'
import { withoutUnreachableSubtracts } from '../setupTargets'
import { modelFeatures } from '../../store/helpers/featureRoles'
import { barSeedsModel } from '../../store/helpers/projectType'
import { resolvedProjectFeatures } from '../../store/helpers/resolveFeatures'
import { barMaxRadius, isBarStock } from '../../types/barStock'
import { bezierPoint, type MachiningSetup, type Point, type Project, type SetupFace, type SketchProfile } from '../../types/project'
import type { ComputeWorkerSource } from '../computePool/pool'
import {
  rasterModelTargetMeshesTiledAsync,
  rasterTrianglesWindow,
  type ModelTargetMeshBuffer,
} from './tiledReplay'
import type { SimulationGrid } from './types'

/** A flat setup's view of the project: the turn the simulation runs on. */
export interface ModelSetupView {
  /** The project turned into the setup's frame; the same object for Top. */
  localProject: Project
  /** The rotation frame, or undefined for Top. */
  frame: SetupFrame | undefined
  face: Exclude<SetupFace, 'around'>
}

/**
 * The setup-local project a flat (Top/Bottom) setup simulates and verifies
 * against. Around features are dropped (`flatFaceProject`), as the per-setup
 * simulation drops them. Throws for an Around setup or an orientation this
 * build cannot machine (`setupFrame`).
 */
export function modelSetupView(project: Project, setup?: Pick<MachiningSetup, 'orientation' | 'kind'>): ModelSetupView {
  if (setup?.kind === 'around') throw new RangeError('model verification: an Around setup has no flat frame')
  const face = setup ? setupFace(setup) : 'top'
  const frame = setup && setup.orientation.angleDeg !== 0 ? setupFrame(setup.orientation, project.stock) : undefined
  return {
    localProject: projectInSetupFrame(flatFaceProject(project), frame),
    frame,
    face: face === 'bottom' ? 'bottom' : 'top',
  }
}

/**
 * How far the tessellated model can stand from the true one, in project
 * units: the largest chord error the fold's curve step leaves on the stock's
 * and the model features' own curves, and for a bar the sagitta of its
 * faceted cylinder.
 */
export function modelTessellationTolerance(project: Project): number {
  const { lateral, vertical } = modelTessellationTolerances(project)
  return Math.max(lateral, vertical)
}

/**
 * The largest chord error the profile flattening (`profileToPolygon`, the
 * curve step the model is built with) leaves on `profile`: an arc's sagitta at
 * its actual step, a Bézier's worst midpoint gap from its chords. 0 for a
 * profile of straight lines.
 */
export function profileChordError(profile: SketchProfile, arcStepRadians: number = DEFAULT_ARC_STEP_RADIANS): number {
  const bezierSegments = Math.max(8, Math.round(BEZIER_SEGMENTS * (DEFAULT_ARC_STEP_RADIANS / arcStepRadians)))
  let error = 0
  let current: Point = profile.start
  for (const segment of profile.segments) {
    if (segment.type === 'arc' || segment.type === 'circle') {
      const radius = Math.hypot(current.x - segment.center.x, current.y - segment.center.y)
      let sweep = Math.atan2(segment.to.y - segment.center.y, segment.to.x - segment.center.x)
        - Math.atan2(current.y - segment.center.y, current.x - segment.center.x)
      if (segment.type === 'circle') sweep = Math.PI * 2
      else if (segment.clockwise && sweep > 0) sweep -= Math.PI * 2
      else if (!segment.clockwise && sweep < 0) sweep += Math.PI * 2
      const step = Math.abs(sweep) / Math.max(8, Math.ceil(Math.abs(sweep) / arcStepRadians))
      error = Math.max(error, radius * (1 - Math.cos(step / 2)))
    } else if (segment.type === 'bezier') {
      let previous = current
      for (let index = 1; index <= bezierSegments; index += 1) {
        const next = bezierPoint(current, segment.control1, segment.control2, segment.to, index / bezierSegments)
        const middle = bezierPoint(current, segment.control1, segment.control2, segment.to, (index - 0.5) / bezierSegments)
        const dx = next.x - previous.x
        const dy = next.y - previous.y
        const length = Math.hypot(dx, dy)
        const gap = length > 0
          ? Math.abs((middle.x - previous.x) * dy - (middle.y - previous.y) * dx) / length
          : Math.hypot(middle.x - previous.x, middle.y - previous.y)
        error = Math.max(error, gap)
        previous = next
      }
    }
    current = segment.to
  }
  return error
}

/** Bézier sub-segments `profileToPolygon` uses at the default curve step. */
const BEZIER_SEGMENTS = 18

/**
 * {@link modelTessellationTolerance} split by direction (issue #1269). The
 * profile chord error moves a wall sideways, never a floor up or down; a bar's
 * faceted cylinder moves its top surface up and down. Comparing the two
 * separately keeps the plan-curve error out of the vertical check that has to
 * resolve a scallop. The sideways part is measured on the stock's and the
 * model features' own curves, so a model of straight lines adds none.
 */
export function modelTessellationTolerances(project: Project): { lateral: number; vertical: number } {
  let lateral = profileChordError(project.stock.profile)
  for (const feature of modelFeatures(resolvedProjectFeatures(project))) {
    if (feature.operation === 'region') continue
    lateral = Math.max(lateral, profileChordError(feature.sketch.profile))
  }
  const vertical = isBarStock(project.stock)
    ? barMaxRadius(project.stock) * (1 - Math.cos(Math.PI / ROUND_BAR_SEGMENTS))
    : 0
  return { lateral: Math.max(lateral, vertical), vertical }
}

/**
 * Raise `heights` to every triangle's height at each cell centre it covers.
 * `stride` is the number of floats per vertex in `positions`.
 */
function rasterTriangles(
  heights: Float32Array,
  grid: Pick<SimulationGrid, 'originX' | 'originY' | 'cellSize' | 'cols' | 'rows'>,
  positions: ArrayLike<number>,
  stride: number,
  index: ArrayLike<number>,
): void {
  rasterTrianglesWindow(heights, grid, positions, stride, index, 0, grid.rows - 1)
}

export function collectModelTargetMeshes(
  module: ManifoldToplevel,
  project: Project,
  setup?: Pick<MachiningSetup, 'orientation' | 'kind'>,
): ModelTargetMeshBuffer[] | null {
  const view = modelSetupView(project, setup)
  const modelProject = withoutUnreachableSubtracts(view.localProject, view.face)
  const meshes: ModelTargetMeshBuffer[] = []
  let rastered = false

  const barModel = barSeedsModel(modelProject) && isBarStock(modelProject.stock)
  let solid: ManifoldSolid | null = buildCombinedModelSolid(module, modelProject, { includeHidden: true })
  if (!solid && barModel && isBarStock(modelProject.stock)) solid = barStockSolid(module, modelProject.stock)
  if (solid) {
    try {
      const mesh = solid.getMesh()
      meshes.push({
        positions: Float32Array.from(mesh.vertProperties),
        stride: mesh.numProp,
        index: Uint32Array.from(mesh.triVerts),
      })
      rastered = true
    } finally {
      solid.delete()
    }
  }

  if (!barModel) {
    const features = modelFeatures(resolvedProjectFeatures(modelProject))
    for (const feature of features) {
      if (feature.kind !== 'stl' || feature.operation !== 'model') continue
      const data = loadSTLTransformedGeometry(feature, modelProject)
      if (!data) continue
      meshes.push({
        positions: Float32Array.from(data.positions),
        stride: 3,
        index: Uint32Array.from(data.index),
      })
      rastered = true
    }
  }

  return rastered ? meshes : null
}

/**
 * The combined model's top surface at `grid`'s cell centres, as seen from the
 * setup's face (issue #1268). `project` is the canonical (stock-space) project
 * and `grid` must be built from `modelSetupView(project, setup).localProject`,
 * which `verifyAgainstModel` does. Cells with no model material read the
 * grid's stock bottom. Synchronous: the caller hands in the loaded Manifold
 * module. `null` when the project has no model to compare against.
 */
export function rasterModelTargetHeights(
  module: ManifoldToplevel,
  grid: SimulationGrid,
  project: Project,
  setup?: Pick<MachiningSetup, 'orientation' | 'kind'>,
): Float32Array | null {
  const view = modelSetupView(project, setup)
  const modelProject = withoutUnreachableSubtracts(view.localProject, view.face)
  const heights = new Float32Array(grid.cols * grid.rows).fill(Number.NEGATIVE_INFINITY)
  let rastered = false

  const barModel = barSeedsModel(modelProject) && isBarStock(modelProject.stock)
  // Every feature, hidden ones included (issue #1269): hiding a feature in the
  // viewport does not stop it being machined.
  let solid: ManifoldSolid | null = buildCombinedModelSolid(module, modelProject, { includeHidden: true })
  // A bar fold that changes nothing returns no solid: the model is the bar.
  if (!solid && barModel && isBarStock(modelProject.stock)) solid = barStockSolid(module, modelProject.stock)
  if (solid) {
    try {
      const mesh = solid.getMesh()
      rasterTriangles(heights, grid, mesh.vertProperties, mesh.numProp, mesh.triVerts)
      rastered = true
    } finally {
      solid.delete()
    }
  }

  // The flat fold leaves imported models out (the viewport draws their own
  // mesh); their material is part of the part all the same. A bar fold already
  // carries its models.
  if (!barModel) {
    const features = modelFeatures(resolvedProjectFeatures(modelProject))
    for (const feature of features) {
      if (feature.kind !== 'stl' || feature.operation !== 'model') continue
      const data = loadSTLTransformedGeometry(feature, modelProject)
      if (!data) continue
      rasterTriangles(heights, grid, data.positions, 3, data.index)
      rastered = true
    }
  }

  if (!rastered) return null
  for (let cell = 0; cell < heights.length; cell += 1) {
    if (heights[cell] < grid.stockBottomZ) heights[cell] = grid.stockBottomZ
  }
  return heights
}

export interface ModelTargetTiledOptions {
  readonly stripCount?: number
  readonly workerSource?: ComputeWorkerSource<unknown, unknown, unknown> | null
  readonly gpuTargetRasterizer?: (
    grid: SimulationGrid,
    meshes: readonly ModelTargetMeshBuffer[],
  ) => Promise<Float32Array | null>
}

/**
 * Strip-windowed parallel counterpart of {@link rasterModelTargetHeights}
 * driven through `ComputePool` (`MODEL_TARGET_STRIP_KERNEL`), or an optional
 * GPU target rasterizer with transparent CPU/worker fallback.
 */
export async function rasterModelTargetHeightsTiled(
  module: ManifoldToplevel,
  grid: SimulationGrid,
  project: Project,
  setup?: Pick<MachiningSetup, 'orientation' | 'kind'>,
  options: ModelTargetTiledOptions = {},
): Promise<Float32Array | null> {
  const meshes = collectModelTargetMeshes(module, project, setup)
  if (!meshes) return null
  if (options.gpuTargetRasterizer) {
    const gpuHeights = await options.gpuTargetRasterizer(grid, meshes)
    if (gpuHeights) return gpuHeights
  }
  return rasterModelTargetMeshesTiledAsync(grid, meshes, options)
}

/**
 * {@link rasterModelTargetHeights} with the Manifold module loaded first, so
 * it can run in a worker or a test without a viewport having loaded it.
 */
export async function buildModelTargetHeights(
  grid: SimulationGrid,
  project: Project,
  setup?: Pick<MachiningSetup, 'orientation' | 'kind'>,
): Promise<Float32Array | null> {
  const module = await getManifoldModule()
  return rasterModelTargetHeights(module, grid, project, setup)
}

/**
 * Parallel strip-windowed {@link buildModelTargetHeights} preserving exact
 * polygon-to-cell clipping across strips.
 */
export async function buildModelTargetHeightfield(
  grid: SimulationGrid,
  project: Project,
  setup?: Pick<MachiningSetup, 'orientation' | 'kind'>,
  options: ModelTargetTiledOptions = {},
): Promise<Float32Array | null> {
  const module = await getManifoldModule()
  return rasterModelTargetHeightsTiled(module, grid, project, setup, options)
}
