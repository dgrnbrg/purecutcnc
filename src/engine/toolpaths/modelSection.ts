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

import {
  GPU_HEIGHTMAP_MIN_CELLS,
  tryRasterizeUndercutSlabGpu,
} from '../gpuCompute/heightMapGpu'
import type { SketchFeature } from '../../types/project'
import { convertLength, type Units } from '../../utils/units'
import type { STLTransformedData } from '../csg'
import type { ClipperPath } from './types'
import type { ToolpathWarning } from './warningCodes'
import { appendAll } from './appendAll'
import { appendUniqueWarning } from './warningDedup'
import {
  DEFAULT_CLIPPER_SCALE,
  flattenProfile,
  normalizeWinding,
  toClipperPath,
} from './geometry'
import { simplifyClosedRing } from './arcReconstruction'
import { buildMeshSliceIndex, sliceMeshAtZDetailed, type MeshSliceIndex, type MeshSliceIndexHost } from './meshSlicing'
import {
  buildWorkerGeometryCacheKey,
  getOrBuildCachedArtifact,
} from './workerGeometryCache'
import {
  CLIPPER_WASM_END_TYPE,
  CLIPPER_WASM_JOIN_TYPE,
  differencePathsWasm,
  offsetPolygons,
} from '../clipperWasm'
import { serializeCurveChords } from './curveChordEvidence'
import { differenceClipperPaths, offsetClipperPaths, unionClipperPaths, unionClipperPathsEvenOdd } from './modelProtection'
import { significantSilhouettePaths } from './silhouette'

export interface ModelSection {
  paths: ClipperPath[]
  /** Greatest contour deviation introduced by decimation. */
  deviation: number
  /** Unclosed chains at the requested section, if any. */
  openChainCount: number
}

/** Imported-model data needed to protect 2.5D clearing at individual Z levels. */
export interface ImportedModelSection {
  featureId: string
  geometry: STLTransformedData | null
  silhouettePaths: ClipperPath[]
  decimationTolerance: number
  units?: Units
}

/**
 * One top-down model-section pass. Consumers that need the raw section as
 * well as its cumulative keep-out share the same mesh slice rather than
 * resolving it twice.
 */
export interface CumulativeModelKeepOutPlan {
  keepOutsByLevel: ReadonlyMap<number, ClipperPath[]>
  sectionsByLevel: ReadonlyMap<number, ReadonlyMap<string, ModelSection>>
  /**
   * Every slab undercut the keep-outs took in, as added: grown past the true
   * shadow. Empty for a model without one. A consumer that measures a band
   * from an outline of its own widens that outline by these, or the growth
   * comes out of the band.
   */
  undercutPaths: ClipperPath[]
}

const EMPTY_MODEL_SECTION: ModelSection = {
  paths: [],
  deviation: 0,
  openChainCount: 0,
}

/** Mesh-slice decimation bound shared by model-protection consumers (issue #1378). */
const SLICE_DECIMATION_TOLERANCE_FRACTION = 0.01
const MIN_SLICE_DECIMATION_TOLERANCE_MM = 0.002
const MAX_SLICE_DECIMATION_TOLERANCE_MM = 0.02

export function sliceDecimationTolerance(toolRadius: number, units: Units = 'mm'): number {
  const minTolerance = convertLength(MIN_SLICE_DECIMATION_TOLERANCE_MM, 'mm', units)
  const maxTolerance = convertLength(MAX_SLICE_DECIMATION_TOLERANCE_MM, 'mm', units)
  if (!Number.isFinite(toolRadius) || toolRadius <= 0) {
    return minTolerance
  }
  return Math.min(
    maxTolerance,
    Math.max(minTolerance, toolRadius * SLICE_DECIMATION_TOLERANCE_FRACTION),
  )
}

/**
 * Converts a model silhouette into a Clipper keep-out. A model without an
 * imported silhouette retains the legacy sketch-profile fallback.
 */
export function modelSilhouetteClipperPaths(modelFeature: SketchFeature): ClipperPath[] {
  if (modelFeature.kind === 'stl' && modelFeature.stl?.silhouettePaths?.length) {
    return significantSilhouettePaths(modelFeature.stl.silhouettePaths)
      .map((path) => toClipperPath(normalizeWinding(path, true), DEFAULT_CLIPPER_SCALE))
  }

  const modelProfile = flattenProfile(modelFeature.sketch.profile)
  return [toClipperPath(modelProfile.points)]
}

/**
 * Resolves the closed part of one transformed model section.  A sample just
 * above the requested level avoids horizontal triangle degeneracies while
 * retaining the section's true Z semantics. Open chains deliberately remain
 * separate from closed paths so callers can fall back to the whole silhouette
 * only when no usable cross-section exists (issue #781).
 */
const IDENTITY_SECTION_MATRIX = { a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 } as const

function estimateSliceIndexBytes(index: MeshSliceIndex): number {
  let bucketBytes = 64
  for (let i = 0; i < index.buckets.length; i += 1) {
    bucketBytes += 32 + index.buckets[i].length * 8
  }
  return 256 + index.triangles.length * 192 + bucketBytes + index.wideTriangles.length * 8
}

function estimateModelSectionBytes(section: ModelSection): number {
  let bytes = 96
  for (let i = 0; i < section.paths.length; i += 1) {
    bytes += 32 + section.paths[i].length * 32
  }
  return bytes
}

export function exactMeshBufferFingerprint(positions: Float32Array, index: Uint32Array): string {
  let h1 = 0x811c9dc5 | 0
  let h2 = 0x811c9dc5 | 0
  h1 = Math.imul(h1 ^ positions.length, 0x01000193)
  h2 = Math.imul(h2 ^ index.length, 0x01000193)
  const posBits = new Uint32Array(positions.buffer, positions.byteOffset, positions.length)
  for (let i = 0; i < posBits.length; i += 1) {
    const bits = posBits[i]
    h1 = Math.imul(h1 ^ bits, 0x01000193)
    h2 = Math.imul(h2 ^ (i + bits), 0x01000193)
  }
  for (let i = 0; i < index.length; i += 1) {
    const idx = index[i] | 0
    h1 = Math.imul(h1 ^ idx, 0x01000193)
    h2 = Math.imul(h2 ^ (i ^ idx), 0x01000193)
  }
  return `${positions.length}:${index.length}:${(h1 >>> 0).toString(16)}-${(h2 >>> 0).toString(16)}`
}

export function getCachedModelSliceIndex(model: MeshSliceIndexHost, meshHash?: string): MeshSliceIndex {
  if (model.sliceIndex) return model.sliceIndex
  const resolvedMeshHash = meshHash ?? exactMeshBufferFingerprint(model.positions, model.index)
  const workerKey = buildWorkerGeometryCacheKey({
    kind: 'meshBuckets',
    definitionId: 'model-slice-index',
    meshHash: resolvedMeshHash,
    transform: IDENTITY_SECTION_MATRIX,
    zTop: 0,
    zBottom: 0,
  })
  return getOrBuildCachedArtifact(
    workerKey,
    () => buildMeshSliceIndex(model.positions, model.index),
    { estimateBytes: estimateSliceIndexBytes, freeze: false },
  )
}

export function resolveClosedModelSection(
  model: MeshSliceIndexHost,
  z: number,
  decimationTolerance: number,
  meshHash?: string,
): ModelSection {
  const resolvedMeshHash = meshHash ?? exactMeshBufferFingerprint(model.positions, model.index)
  const workerKey = buildWorkerGeometryCacheKey({
    kind: 'zSliceContours',
    definitionId: 'model-section',
    meshHash: resolvedMeshHash,
    transform: IDENTITY_SECTION_MATRIX,
    zTop: 0,
    zBottom: 0,
    query: { zLevel: z, decimationTolerance },
  })
  return getOrBuildCachedArtifact(
    workerKey,
    () => {
      const index = getCachedModelSliceIndex(model, resolvedMeshHash)
      const sampleEpsilon = Math.max(Math.abs(index.maxZ - index.minZ) * 1e-6, 1e-6)
      const withinModel = z <= index.maxZ - sampleEpsilon && z >= index.minZ - sampleEpsilon
      if (!withinModel) return EMPTY_MODEL_SECTION

      const sampleZ = Math.min(
        index.maxZ - sampleEpsilon,
        Math.max(index.minZ + sampleEpsilon, z + sampleEpsilon),
      )
      const slice = sliceMeshAtZDetailed(index, sampleZ)
      let deviation = 0
      const paths = slice.polygons
        .filter((polygon) => polygon.length >= 3)
        .map((polygon) => {
          const simplified = simplifyClosedRing(polygon.map(([x, y]) => ({ x, y })), decimationTolerance)
          if (simplified.deviation > deviation) deviation = simplified.deviation
          return toClipperPath(normalizeWinding(simplified.points, false), DEFAULT_CLIPPER_SCALE)
        })

      return {
        paths: unionClipperPathsEvenOdd(paths),
        deviation,
        openChainCount: slice.openChainCount,
      }
    },
    { estimateBytes: estimateModelSectionBytes },
  )
}

/**
 * Returns one imported-model section at a machining level. Only an unresolved
 * open slice uses the conservative whole silhouette.
 */
function modelPathsAtLevel(
  modelSections: readonly ImportedModelSection[],
  z: number,
  warnings: ToolpathWarning[],
  sectionsByFeatureId?: Map<string, ModelSection>,
  growByDeviation = false,
  modelHosts?: ReadonlyMap<string, { host: MeshSliceIndexHost; meshHash: string }>,
): ClipperPath[] {
  return modelSections.flatMap(({ featureId, geometry, silhouettePaths, decimationTolerance }) => {
    // `modelSilhouetteClipperPaths` normalizes outlines clockwise for direct
    // offsetting. The cumulative union keeps outer rings counter-clockwise;
    // mixing those orientations cancels a repeated fallback silhouette under
    // Clipper's non-zero fill rule.
    const cumulativeSilhouettePaths = silhouettePaths.map((path) => [...path].reverse())
    if (!geometry) {
      if (silhouettePaths.length > 0) {
        appendUniqueWarning(warnings, { code: 'surface3dLoadFailed' })
      }
      return cumulativeSilhouettePaths
    }

    const cached = modelHosts?.get(featureId)
    const section = resolveClosedModelSection(
      cached?.host ?? geometry,
      z,
      decimationTolerance,
      cached?.meshHash,
    )
    sectionsByFeatureId?.set(featureId, section)
    if (section.paths.length > 0) {
      // The simplified ring lies within `deviation` of the exact one on either
      // side; grown by it, it contains the exact section (issue #1307).
      return growByDeviation && section.deviation > 0
        ? offsetClipperPaths(section.paths, section.deviation)
        : section.paths
    }
    if (section.openChainCount > 0) {
      if (silhouettePaths.length > 0) {
        appendUniqueWarning(warnings, { code: 'surface3dOpenMesh' })
      }
      return cumulativeSilhouettePaths
    }
    return []
  })
}

/** Least margin in mm for {@link modelSlabUndercutPaths}, when sections are not decimated. */
const MIN_UNDERCUT_MARGIN_MM = 0.001
/**
 * Floor in integer Clipper units for {@link modelSlabUndercutPaths}. Converting
 * `MIN_UNDERCUT_MARGIN_MM` to inches falls below a single Clipper grid unit at
 * `DEFAULT_CLIPPER_SCALE`, where the keep-out grow and `-margin / 2` opening
 * round to zero and leave phantom 1-unit undercut rings on vertical/tapered walls
 * (issue #1378).
 */
const MIN_UNDERCUT_CLIPPER_UNITS = 4
/** Most raster cells one slab may use; past it the cells grow to fit. */
const MAX_UNDERCUT_RASTER_CELLS = 16_000_000

/** Active 64x64 tile summary recorded on {@link UndercutRasterScratch}. */
export interface UndercutTileStats {
  totalTiles: number
  activeTiles: number
  skippedTiles: number
}

/**
 * The two rasters a slab marks, reused by the slabs of one keep-out plan: a
 * slab of a large model rasterises up to {@link MAX_UNDERCUT_RASTER_CELLS}
 * cells, and allocating two of them per slab per model is mostly garbage
 * collection. The plan owns it, so it is released with the plan rather than
 * held for the life of the worker.
 */
export interface UndercutRasterScratch {
  buffers: {
    marked: Uint8Array
    covered: Uint8Array
    rowFirst?: Int32Array
    rowLast?: Int32Array
    activeTiles?: Uint32Array
  } | null
  tileStats?: UndercutTileStats
}

const SLAB_CLIP_STRIDE = 3
const slabClipA = new Float64Array(8 * SLAB_CLIP_STRIDE)
const slabClipB = new Float64Array(8 * SLAB_CLIP_STRIDE)

/** Two zeroed rasters + row/tile metadata from `scratch`, grown when too small. */
function rasterBuffers(
  scratch: UndercutRasterScratch,
  cells: number,
  rows: number,
  cols: number,
  tileWords: number,
): {
  marked: Uint8Array
  covered: Uint8Array
  rowFirst: Int32Array
  rowLast: Int32Array
  activeTiles: Uint32Array
} {
  const held = scratch.buffers
  if (!held || held.marked.length < cells) {
    const rowFirst = new Int32Array(rows)
    const rowLast = new Int32Array(rows)
    const activeTiles = new Uint32Array(tileWords)
    rowFirst.fill(cols, 0, rows)
    rowLast.fill(-1, 0, rows)
    const created = {
      marked: new Uint8Array(cells),
      covered: new Uint8Array(cells),
      rowFirst,
      rowLast,
      activeTiles,
    }
    scratch.buffers = created
    return created
  }
  held.marked.fill(0, 0, cells)
  held.covered.fill(0, 0, cells)
  const rowFirst = held.rowFirst && held.rowFirst.length >= rows ? held.rowFirst : new Int32Array(rows)
  const rowLast = held.rowLast && held.rowLast.length >= rows ? held.rowLast : new Int32Array(rows)
  const activeTiles = held.activeTiles && held.activeTiles.length >= tileWords
    ? held.activeTiles
    : new Uint32Array(tileWords)
  held.rowFirst = rowFirst
  held.rowLast = rowLast
  held.activeTiles = activeTiles
  activeTiles.fill(0, 0, tileWords)
  rowFirst.fill(cols, 0, rows)
  rowLast.fill(-1, 0, rows)
  return {
    marked: held.marked,
    covered: held.covered,
    rowFirst,
    rowLast,
    activeTiles,
  }
}

const modelPlanBounds = new WeakMap<MeshSliceIndexHost, { minX: number; minY: number; maxX: number; maxY: number }>()

function planBounds(model: MeshSliceIndexHost): { minX: number; minY: number; maxX: number; maxY: number } {
  let bounds = modelPlanBounds.get(model)
  if (!bounds) {
    bounds = { minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity }
    const { positions } = model
    for (let i = 0; i < positions.length; i += 3) {
      if (positions[i] < bounds.minX) bounds.minX = positions[i]
      if (positions[i] > bounds.maxX) bounds.maxX = positions[i]
      if (positions[i + 1] < bounds.minY) bounds.minY = positions[i + 1]
      if (positions[i + 1] > bounds.maxY) bounds.maxY = positions[i + 1]
    }
    modelPlanBounds.set(model, bounds)
  }
  return bounds
}

/**
 * What a slab of the model adds to `keepOut` (issue #1292): the plan shadow of
 * the model's material strictly above `zLow` and up to `zHigh`, where it lies
 * beyond the keep-out — an undercut lip — grown outward by `margin`.
 *
 * The sections at the two levels bound only material that crosses a level; a
 * lip lying wholly between them is in neither, yet a flat endmill at `zLow`
 * would pass under it and cut it away. A column of material that starts and
 * ends inside the slab is bounded by triangles inside it, so their projection
 * covers it whatever the mesh's winding or closure.
 *
 * The shadow is rasterised conservatively at half of `margin` per cell — every
 * cell a clipped triangle touches — so a slab of a large mesh is not a union of
 * thousands of triangles. A cell whose centre the keep-out already holds lies
 * within a third of `margin` of it and is skipped: everything within `margin`
 * of the keep-out is discarded below anyway. What is left is opened by half the
 * margin, which drops slivers thinner than the sections place their own outline
 * to, then grown by one and a half, so it stays outside the true shadow. Where
 * the model has no undercut nothing is left and the keep-out is unchanged.
 */
export interface SlabUndercutShadow {
  shadow: ClipperPath[]
  margin: number
}

function modelSectionOffset(paths: ClipperPath[], delta: number): ClipperPath[] {
  if (paths.length === 0) return []
  if (Math.abs(delta) <= 1e-9) return paths
  if (serializeCurveChords(paths).length > 0) return offsetClipperPaths(paths, delta)
  return offsetPolygons(
    paths,
    Math.round(delta * DEFAULT_CLIPPER_SCALE),
    CLIPPER_WASM_JOIN_TYPE.Miter,
    CLIPPER_WASM_END_TYPE.ClosedPolygon,
    2,
    0.25,
  )
}

function modelSectionDifference(subject: ClipperPath[], clip: ClipperPath[]): ClipperPath[] {
  if (subject.length === 0 || clip.length === 0) return subject
  if (serializeCurveChords(subject).length > 0 || serializeCurveChords(clip).length > 0) {
    return differenceClipperPaths(subject, clip)
  }
  return differencePathsWasm(subject, clip)
}

export function finishModelSlabUndercutFromShadow(
  shadow: ClipperPath[],
  keepOut: ClipperPath[],
  margin: number,
): ClipperPath[] {
  if (shadow.length === 0) return []
  const outside = keepOut.length > 0
    ? modelSectionDifference(shadow, modelSectionOffset(keepOut, margin))
    : shadow
  if (outside.length === 0) return []
  const opened = modelSectionOffset(outside, -margin / 2)
  return opened.length > 0 ? modelSectionOffset(opened, margin * 1.5) : []
}

export function modelSlabUndercutShadowPaths(
  model: MeshSliceIndexHost,
  zLow: number,
  zHigh: number,
  decimationTolerance: number,
  scratch: UndercutRasterScratch = { buffers: null },
  units: Units = 'mm',
  keepOut: ClipperPath[] | null = null,
  meshHash?: string,
): SlabUndercutShadow {
  return rasterizeSlabUndercutShadow(model, zLow, zHigh, keepOut, decimationTolerance, scratch, units, meshHash)
}

export function modelSlabUndercutPaths(
  model: MeshSliceIndexHost,
  zLow: number,
  zHigh: number,
  keepOut: ClipperPath[],
  decimationTolerance: number,
  scratch: UndercutRasterScratch = { buffers: null },
  units: Units = 'mm',
  meshHash?: string,
): ClipperPath[] {
  const { shadow, margin } = rasterizeSlabUndercutShadow(model, zLow, zHigh, keepOut, decimationTolerance, scratch, units, meshHash)
  return finishModelSlabUndercutFromShadow(shadow, keepOut, margin)
}

function rasterizeSlabUndercutShadow(
  model: MeshSliceIndexHost,
  zLow: number,
  zHigh: number,
  keepOut: ClipperPath[] | null,
  decimationTolerance: number,
  scratch: UndercutRasterScratch = { buffers: null },
  units: Units = 'mm',
  meshHash?: string,
): SlabUndercutShadow {
  const index = getCachedModelSliceIndex(model, meshHash)
  const epsilon = Math.max(Math.abs(index.maxZ - index.minZ) * 1e-6, 1e-6)
  const low = zLow + epsilon
  const high = Math.min(zHigh, index.maxZ)
  if (!(high > low)) return { shadow: [], margin: 0 }
  const minMargin = Math.max(
    convertLength(MIN_UNDERCUT_MARGIN_MM, 'mm', units),
    MIN_UNDERCUT_CLIPPER_UNITS / DEFAULT_CLIPPER_SCALE,
  )
  let margin = Math.max(minMargin, decimationTolerance)
  const bounds = planBounds(model)
  const spanX = bounds.maxX - bounds.minX
  const spanY = bounds.maxY - bounds.minY
  let cell = margin / 2
  if (((spanX / cell) + 2) * ((spanY / cell) + 2) > MAX_UNDERCUT_RASTER_CELLS) {
    cell = Math.sqrt(((spanX + 2 * cell) * (spanY + 2 * cell)) / MAX_UNDERCUT_RASTER_CELLS)
    // Keep the half-margin cell invariant when the cell cap coarsens the grid;
    // otherwise boundary cells exceed `margin` and survive subtraction and
    // opening as phantom staircase rings (issue #1378).
    margin = Math.max(margin, cell * 2)
  }
  const originX = bounds.minX - cell
  const originY = bounds.minY - cell
  const cols = Math.ceil(spanX / cell) + 3
  const rows = Math.ceil(spanY / cell) + 3
  const scale = DEFAULT_CLIPPER_SCALE

  const tileCols = (cols + 63) >> 6
  const tileRows = (rows + 63) >> 6
  const tileWords = (tileCols * tileRows + 31) >>> 5

  // The keep-out's cells (centre inside, non-zero), skipped only while a cell
  // is small enough to lie within `margin` of it.
  const { marked, covered: coveredBuffer, rowFirst, rowLast, activeTiles } = rasterBuffers(
    scratch,
    cols * rows,
    rows,
    cols,
    tileWords,
  )
  const covered = keepOut !== null && keepOut.length > 0 && cell * Math.SQRT1_2 < margin
    ? rasterCellCentres(keepOut, originX, originY, cell, cols, rows, coveredBuffer)
    : null
  let any = false
  const gpuSlab = cols * rows >= GPU_HEIGHTMAP_MIN_CELLS
    ? tryRasterizeUndercutSlabGpu(
        index.triangles,
        low,
        high,
        originX,
        originY,
        cell,
        cols,
        rows,
        marked,
        covered,
        rowFirst,
        rowLast,
        activeTiles,
        tileCols,
      )
    : null
  if (gpuSlab !== null) {
    any = gpuSlab.any
  } else {
    const processTriangle = (triangle: MeshSliceIndex['triangles'][number]): void => {
      if (triangle.maxZ <= low || triangle.minZ >= high) return
      let buf = slabClipA
      let other = slabClipB
      const { p0, p1, p2 } = triangle
      buf[0] = p0.x
      buf[1] = p0.y
      buf[2] = p0.z
      buf[3] = p1.x
      buf[4] = p1.y
      buf[5] = p1.z
      buf[6] = p2.x
      buf[7] = p2.y
      buf[8] = p2.z
      let count = 3
      if (triangle.minZ < low) {
        count = clipPolygonAtZFlat(buf, count, other, low, true)
        const tmp = buf
        buf = other
        other = tmp
      }
      if (count >= 3 && triangle.maxZ > high) {
        count = clipPolygonAtZFlat(buf, count, other, high, false)
        const tmp = buf
        buf = other
        other = tmp
      }
      if (count < 3) return
      if (markConvexPolygonFlat(
        buf,
        count,
        originX,
        originY,
        cell,
        cols,
        rows,
        marked,
        covered,
        rowFirst,
        rowLast,
        activeTiles,
        tileCols,
      )) {
        any = true
      }
    }
    if (index.bucketStep > 0 && index.buckets.length > 0) {
      const bucketCount = index.buckets.length
      const firstBucket = Math.max(0, Math.min(bucketCount - 1, Math.floor((low - index.minZ) / index.bucketStep)))
      const lastBucket = Math.max(0, Math.min(bucketCount - 1, Math.floor((high - index.minZ) / index.bucketStep)))
      for (let b = firstBucket; b <= lastBucket; b += 1) {
        const bucket = index.buckets[b]
        for (let i = 0; i < bucket.length; i += 1) {
          const tri = bucket[i]
          if (b > firstBucket) {
            const startBucket = Math.max(0, Math.min(bucketCount - 1, Math.floor((tri.minZ - index.minZ) / index.bucketStep)))
            if (startBucket < b) continue
          }
          processTriangle(tri)
        }
      }
      for (let i = 0; i < index.wideTriangles.length; i += 1) {
        processTriangle(index.wideTriangles[i])
      }
    } else {
      for (let i = 0; i < index.triangles.length; i += 1) {
        processTriangle(index.triangles[i])
      }
    }
  }
  const totalTiles = tileCols * tileRows
  if (!any) {
    scratch.tileStats = { totalTiles, activeTiles: 0, skippedTiles: totalTiles }
    return { shadow: [], margin }
  }

  let activeTileCount = 0
  for (let w = 0; w < tileWords; w += 1) {
    let word = activeTiles[w]
    while (word !== 0) {
      word &= word - 1
      activeTileCount += 1
    }
  }
  scratch.tileStats = {
    totalTiles,
    activeTiles: activeTileCount,
    skippedTiles: totalTiles - activeTileCount,
  }

  // The outline of the marked cells, traced along their edges (the same
  // region as a union of one rectangle per cell, without the polygon sweep),
  // using the 64x64 active-tile bitset + rowFirst/rowLast to skip empty blocks,
  // then the staircase of cell edges straightened within half the margin: the
  // growth below keeps the result outside the true shadow all the same.
  const outline = rasterOutlineActiveTilePaths(
    { marked, cols, rows, rowFirst, rowLast, activeTiles, tileCols, tileRows },
    { originX, originY, cell, scale },
  )
  const shadow = smoothRings(outline, margin / 2)
  return { shadow, margin }
}

/** Each ring simplified within `tolerance` (model units), its winding kept. */
function smoothRings(paths: ClipperPath[], tolerance: number): ClipperPath[] {
  const scale = DEFAULT_CLIPPER_SCALE
  return paths.flatMap((path) => {
    const ring = simplifyClosedRing(path.map(({ X, Y }) => ({ x: X / scale, y: Y / scale })), tolerance).points
    return ring.length >= 3 ? [ring.map(({ x, y }) => ({ X: Math.round(x * scale), Y: Math.round(y * scale) }))] : []
  })
}

/** Per cell, 1 when its centre is inside `paths` (Clipper units, non-zero). */
function rasterCellCentres(
  paths: ClipperPath[], originX: number, originY: number, cell: number, cols: number, rows: number,
  inside: Uint8Array,
): Uint8Array {
  const scale = DEFAULT_CLIPPER_SCALE
  const crossings: Array<Array<[number, number]>> = Array.from({ length: rows }, () => [])
  for (const path of paths) {
    for (let i = 0, j = path.length - 1; i < path.length; j = i, i += 1) {
      const ay = path[j].Y / scale, by = path[i].Y / scale
      if (ay === by) continue
      const ax = path[j].X / scale, bx = path[i].X / scale
      const direction = by > ay ? 1 : -1
      const first = Math.max(0, Math.ceil((Math.min(ay, by) - originY) / cell - 0.5))
      const last = Math.min(rows - 1, Math.ceil((Math.max(ay, by) - originY) / cell - 0.5) - 1)
      for (let row = first; row <= last; row += 1) {
        const y = originY + (row + 0.5) * cell
        crossings[row].push([ax + (bx - ax) * (y - ay) / (by - ay), direction])
      }
    }
  }
  for (let row = 0; row < rows; row += 1) {
    const list = crossings[row].sort((p, q) => p[0] - q[0])
    let winding = 0
    for (let k = 0; k < list.length - 1; k += 1) {
      winding += list[k][1]
      if (winding === 0) continue
      const from = Math.max(0, Math.ceil((list[k][0] - originX) / cell - 0.5))
      const to = Math.min(cols - 1, Math.ceil((list[k + 1][0] - originX) / cell - 0.5) - 1)
      if (to >= from) inside.fill(1, row * cols + from, row * cols + to + 1)
    }
  }
  return inside
}

export interface ActiveTileMarkedRaster {
  marked: Uint8Array
  cols: number
  rows: number
  rowFirst: Int32Array
  rowLast: Int32Array
  activeTiles: Uint32Array
  tileCols: number
  tileRows: number
}

const OUTLINE_EAST = 0
const OUTLINE_NORTH = 1
const OUTLINE_WEST = 2
const OUTLINE_SOUTH = 3

/**
 * Byte-identical to `rasterOutlinePaths`, skipping empty 64x64 tiles via
 * `activeTiles` alongside `rowFirst`/`rowLast`.
 */
export function rasterOutlineActiveTilePaths(
  raster: ActiveTileMarkedRaster,
  frame: { originX: number; originY: number; cell: number; scale: number },
): ClipperPath[] {
  const { marked, cols, rows, rowFirst, rowLast, activeTiles, tileCols, tileRows } = raster
  const { originX, originY, cell, scale } = frame
  const isMarked = (row: number, col: number): boolean =>
    row >= 0 && row < rows && col >= 0 && col < cols && marked[row * cols + col] !== 0

  const leaving = (x: number, y: number, incoming: number): number => {
    const upperRight = isMarked(y, x)
    const upperLeft = isMarked(y, x - 1)
    const lowerRight = isMarked(y - 1, x)
    const lowerLeft = isMarked(y - 1, x - 1)
    const east = upperRight && !lowerRight
    const north = upperLeft && !upperRight
    const west = lowerLeft && !upperLeft
    const south = lowerRight && !lowerLeft
    if ((east && west) || (north && south)) return (incoming + 1) % 4
    if (east) return OUTLINE_EAST
    if (north) return OUTLINE_NORTH
    if (west) return OUTLINE_WEST
    return OUTLINE_SOUTH
  }

  const tracedEast = new Set<number>()
  const paths: ClipperPath[] = []

  const traceRing = (startX: number, startY: number): ClipperPath => {
    const ring: ClipperPath = []
    let x = startX
    let y = startY
    let direction = OUTLINE_EAST
    do {
      if (direction === OUTLINE_EAST) tracedEast.add(y * cols + x)
      if (direction === OUTLINE_EAST) x += 1
      else if (direction === OUTLINE_NORTH) y += 1
      else if (direction === OUTLINE_WEST) x -= 1
      else y -= 1
      const next = leaving(x, y, direction)
      if (next !== direction) {
        const vertical = direction === OUTLINE_NORTH || direction === OUTLINE_SOUTH ? direction : next
        const horizontal = direction === OUTLINE_EAST || direction === OUTLINE_WEST ? direction : next
        const gridX = (originX + x * cell) * scale
        const gridY = (originY + y * cell) * scale
        ring.push({
          X: vertical === OUTLINE_NORTH ? Math.ceil(gridX) : Math.floor(gridX),
          Y: horizontal === OUTLINE_EAST ? Math.floor(gridY) : Math.ceil(gridY),
        })
      }
      direction = next
    } while (x !== startX || y !== startY || direction !== OUTLINE_EAST)
    return ring
  }

  for (let tileRow = 0; tileRow < tileRows; tileRow += 1) {
    const tileRowBase = tileRow * tileCols
    let tileRowHasActive = false
    for (let tc = 0; tc < tileCols; tc += 1) {
      const bitIdx = tileRowBase + tc
      if ((activeTiles[bitIdx >>> 5] & (1 << (bitIdx & 31))) !== 0) {
        tileRowHasActive = true
        break
      }
    }
    if (!tileRowHasActive) continue
    const rowStart = tileRow << 6
    const rowEnd = Math.min(rows - 1, rowStart + 63)
    for (let row = rowStart; row <= rowEnd; row += 1) {
      const rf = rowFirst[row]
      const rl = rowLast[row]
      if (rf > rl) continue
      const firstTileCol = rf >> 6
      const lastTileCol = rl >> 6
      for (let tileCol = firstTileCol; tileCol <= lastTileCol; tileCol += 1) {
        const bitIdx = tileRowBase + tileCol
        if ((activeTiles[bitIdx >>> 5] & (1 << (bitIdx & 31))) === 0) continue
        const colStart = Math.max(rf, tileCol << 6)
        const colEnd = Math.min(rl, (tileCol << 6) + 63)
        for (let col = colStart; col <= colEnd; col += 1) {
          if (!isMarked(row, col) || isMarked(row - 1, col) || tracedEast.has(row * cols + col)) continue
          paths.push(traceRing(col, row))
        }
      }
    }
  }
  return paths
}

/**
 * Mark every cell a convex flat `Float64Array(24)` polygon touches, skipping
 * cells already held in `covered`, and updating `rowFirst`, `rowLast`, and the
 * `64x64` `activeTiles` bitset. Returns whether any cell was marked.
 */
export function markConvexPolygonFlat(
  buf: Float64Array,
  count: number,
  originX: number,
  originY: number,
  cell: number,
  cols: number,
  rows: number,
  marked: Uint8Array,
  covered: Uint8Array | null,
  rowFirst: Int32Array,
  rowLast: Int32Array,
  activeTiles: Uint32Array,
  tileCols: number,
): boolean {
  let minY = Infinity
  let maxY = -Infinity
  for (let i = 0; i < count; i += 1) {
    const y = buf[i * SLAB_CLIP_STRIDE + 1]
    if (y < minY) minY = y
    if (y > maxY) maxY = y
  }
  const firstRow = Math.max(0, Math.floor((minY - originY) / cell))
  const lastRow = Math.min(rows - 1, Math.floor((maxY - originY) / cell))
  let any = false
  for (let row = firstRow; row <= lastRow; row += 1) {
    const y0 = Math.max(minY, originY + row * cell)
    const y1 = Math.min(maxY, originY + (row + 1) * cell)
    let minX = Infinity
    let maxX = -Infinity
    for (let i = 0; i < count; i += 1) {
      const nextIdx = i + 1 < count ? i + 1 : 0
      const ai = i * SLAB_CLIP_STRIDE
      const bi = nextIdx * SLAB_CLIP_STRIDE
      const ax = buf[ai]
      const ay = buf[ai + 1]
      const bx = buf[bi]
      const by = buf[bi + 1]
      if (ay >= y0 && ay <= y1) {
        if (ax < minX) minX = ax
        if (ax > maxX) maxX = ax
      }
      if ((ay - y0) * (by - y0) < 0) {
        const x = ax + (bx - ax) * (y0 - ay) / (by - ay)
        if (x < minX) minX = x
        if (x > maxX) maxX = x
      }
      if ((ay - y1) * (by - y1) < 0) {
        const x = ax + (bx - ax) * (y1 - ay) / (by - ay)
        if (x < minX) minX = x
        if (x > maxX) maxX = x
      }
    }
    if (!(maxX >= minX)) continue
    const firstCol = Math.max(0, Math.floor((minX - originX) / cell))
    const lastCol = Math.min(cols - 1, Math.floor((maxX - originX) / cell))
    const tileRowOffset = (row >> 6) * tileCols
    const rowBase = row * cols
    for (let col = firstCol; col <= lastCol; col += 1) {
      const at = rowBase + col
      if (covered && covered[at]) continue
      marked[at] = 1
      if (col < rowFirst[row]) rowFirst[row] = col
      if (col > rowLast[row]) rowLast[row] = col
      const bitIdx = tileRowOffset + (col >> 6)
      activeTiles[bitIdx >>> 5] |= 1 << (bitIdx & 31)
      any = true
    }
  }
  return any
}

const modelUndercutChecks = new WeakMap<MeshSliceIndexHost, boolean>()

/**
 * Whether `model` can have an undercut above `floorZ`: material with air under
 * it, which the sections at a set of levels can miss and only
 * {@link modelSlabUndercutPaths} finds. That raster is not free, so a consumer
 * that otherwise protects with sections alone asks this first.
 *
 * Every vertical line through a closed mesh that passes through material leaves
 * it through at least one face that is not on the model's bottom plane, so the
 * plan area of those faces, taken without sign, is at least the area of the
 * model's shadow, and equals the area of the section resting on the bottom
 * exactly when every column of material is one run standing on it. A lip, a
 * slot cut in from below or a chamfered bottom edge each put two more faces
 * over their own shadow. Neither figure depends on the winding. The slack is
 * one Clipper unit along the section's outline, which is what rounding that
 * section can cost; an undercut whose shadow is smaller than half of that is
 * below what the keep-outs resolve anyway.
 *
 * A model that floats above `floorZ` has air under all of it. A mesh that is
 * not closed is only caught when its undercuts outweigh its missing faces: a
 * tube with no caps reads as having none, which is the protection it had
 * before.
 */
export function modelMayHaveUndercut(
  model: MeshSliceIndexHost,
  floorZ: number,
  meshHash?: string,
): boolean {
  const index = getCachedModelSliceIndex(model, meshHash)
  const epsilon = Math.max(Math.abs(index.maxZ - index.minZ) * 1e-6, 1e-6)
  if (index.minZ > floorZ + epsilon) return true
  const cached = modelUndercutChecks.get(model)
  if (cached !== undefined) return cached

  let raisedFaceArea = 0
  for (const { p0, p1, p2, maxZ } of index.triangles) {
    if (maxZ <= index.minZ + epsilon) continue
    raisedFaceArea += Math.abs((p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y)) / 2
  }
  const slice = sliceMeshAtZDetailed(index, Math.min(index.maxZ - epsilon, index.minZ + epsilon))
  const base = unionClipperPathsEvenOdd(slice.polygons
    .filter((polygon) => polygon.length >= 3)
    .map((polygon) => toClipperPath(polygon.map(([x, y]) => ({ x, y })), DEFAULT_CLIPPER_SCALE)))
  let twiceBaseArea = 0
  let baseOutline = 0
  for (const path of base) {
    for (let i = 0, j = path.length - 1; i < path.length; j = i, i += 1) {
      twiceBaseArea += path[j].X * path[i].Y - path[i].X * path[j].Y
      baseOutline += Math.hypot(path[i].X - path[j].X, path[i].Y - path[j].Y)
    }
  }
  const scale = DEFAULT_CLIPPER_SCALE
  const baseArea = Math.abs(twiceBaseArea) / 2 / (scale * scale)
  const slack = baseOutline / (scale * scale)
  const mayHaveUndercut = slice.openChainCount > 0 || raisedFaceArea > baseArea + slack
  modelUndercutChecks.set(model, mayHaveUndercut)
  return mayHaveUndercut
}

/** Flat `Float64Array(24)` Sutherland-Hodgman Z-slab clipper (`above` or below `level`). */
function clipPolygonAtZFlat(
  src: Float64Array,
  count: number,
  dst: Float64Array,
  level: number,
  above: boolean,
): number {
  let outCount = 0
  for (let i = 0; i < count; i += 1) {
    const nextIdx = i + 1 < count ? i + 1 : 0
    const ci = i * SLAB_CLIP_STRIDE
    const ni = nextIdx * SLAB_CLIP_STRIDE
    const cz = src[ci + 2]
    const nz = src[ni + 2]
    const currentIn = above ? cz >= level : cz <= level
    if (currentIn) {
      const oi = outCount * SLAB_CLIP_STRIDE
      dst[oi] = src[ci]
      dst[oi + 1] = src[ci + 1]
      dst[oi + 2] = cz
      outCount += 1
    }
    const nextIn = above ? nz >= level : nz <= level
    if (currentIn !== nextIn) {
      const t = (level - cz) / (nz - cz)
      const oi = outCount * SLAB_CLIP_STRIDE
      dst[oi] = src[ci] + (src[ni] - src[ci]) * t
      dst[oi + 1] = src[ci + 1] + (src[ni + 1] - src[ci + 1]) * t
      dst[oi + 2] = level
      outCount += 1
    }
  }
  return outCount
}

/**
 * A flat endmill removes a vertical column above its tip, so a cut at a lower
 * Z must avoid every model section already encountered above it — and, since
 * the sections are only samples, the shadow of the model between them
 * ({@link modelSlabUndercutPaths}, issue #1292). The levels arrive
 * top-to-bottom, matching the 3D surface generators' cumulative protection
 * invariant.
 *
 * Each section is simplified (#674), which can pull its outline inside the
 * model by up to the measured deviation. With `growByDeviation` each section is
 * grown by its own deviation first, so the keep-out contains the exact section
 * (issue #1307). The 3D rough calls this directly without it: it re-expands its
 * own keep-out by the measured deviation (`appliedDecimation`).
 */
export function buildCumulativeModelKeepOutPlan(
  modelSections: readonly ImportedModelSection[],
  levels: readonly number[],
  warnings: ToolpathWarning[],
  growByDeviation = false,
): CumulativeModelKeepOutPlan {
  const keepOutsByLevel = new Map<number, ClipperPath[]>()
  const sectionsByLevel = new Map<number, ReadonlyMap<string, ModelSection>>()
  const undercutPaths: ClipperPath[] = []
  let protectedAbovePaths: ClipperPath[] = []
  let previousZ = Number.POSITIVE_INFINITY
  const rasterScratch: UndercutRasterScratch = { buffers: null }
  const modelHosts = new Map<string, { host: MeshSliceIndexHost; meshHash: string }>()
  for (const { featureId, geometry } of modelSections) {
    if (!geometry) continue
    const meshHash = exactMeshBufferFingerprint(geometry.positions, geometry.index)
    const host: MeshSliceIndexHost = { positions: geometry.positions, index: geometry.index }
    host.sliceIndex = getCachedModelSliceIndex(host, meshHash)
    modelHosts.set(featureId, { host, meshHash })
  }

  for (const z of levels) {
    const sectionsAtLevel = new Map<string, ModelSection>()
    const pathsAtLevel = modelPathsAtLevel(modelSections, z, warnings, sectionsAtLevel, growByDeviation, modelHosts)
    if (pathsAtLevel.length > 0) {
      protectedAbovePaths = unionClipperPaths([
        ...protectedAbovePaths,
        ...pathsAtLevel,
      ])
    }
    const undercuts = modelSections.flatMap(({ featureId, geometry, decimationTolerance, units }) => {
      const section = sectionsAtLevel.get(featureId)
      // A model that fell back to its whole silhouette is already fully covered,
      // and a model with no undercut above `z` cannot add anything outside its
      // own section at `z`.
      if (!geometry || !section || (section.paths.length === 0 && section.openChainCount > 0)) return []
      const cached = modelHosts.get(featureId)
      const host = cached?.host ?? geometry
      const meshHash = cached?.meshHash
      if (!modelMayHaveUndercut(host, z, meshHash)) return []
      const zHigh = previousZ > z ? previousZ : Number.POSITIVE_INFINITY
      return modelSlabUndercutPaths(host, z, zHigh, protectedAbovePaths, decimationTolerance, rasterScratch, units ?? 'mm', meshHash)
    })
    previousZ = z
    if (undercuts.length > 0) {
      protectedAbovePaths = unionClipperPaths([...protectedAbovePaths, ...undercuts])
      appendAll(undercutPaths, undercuts)
    }
    keepOutsByLevel.set(z, protectedAbovePaths)
    sectionsByLevel.set(z, sectionsAtLevel)
  }

  return { keepOutsByLevel, sectionsByLevel, undercutPaths }
}

/**
 * A flat endmill removes a vertical column above its tip, so a cut at a lower
 * Z must avoid every model section already encountered above it. Surface clean
 * and pocket around a model protect with this directly, so each section is
 * grown by its simplification deviation (issue #1307).
 */
export function buildCumulativeModelKeepOuts(
  modelSections: readonly ImportedModelSection[],
  levels: readonly number[],
  warnings: ToolpathWarning[],
): ReadonlyMap<number, ClipperPath[]> {
  return buildCumulativeModelKeepOutPlan(modelSections, levels, warnings, true).keepOutsByLevel
}
