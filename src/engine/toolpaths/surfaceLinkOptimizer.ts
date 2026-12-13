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
 * Spatial-hash island clustering and bounded 2-Opt link optimizer for 3D
 * surface infill strips and split scanline runs.
 *
 * Design:
 * - Hashes segment endpoints into a 2D `4 * s_max` spatial grid (`O(N)` build).
 * - Clusters endpoint-connected strips into local islands via Disjoint-Set.
 * - Orders strips within each island (and across islands) via spatial-hash
 *   nearest-neighbor pickup with keep-down link preference and deterministic
 *   geometric tie-breaking.
 * - Polishes the tour with bounded 2-Opt (`<= Math.min(2 * N, 400)` swaps,
 *   spatial-hash-accelerated for large `N`).
 * - Gates every emitted keep-down transition through `#1377`'s unified
 *   `liftedLink.ts` / `buildStraightSurfaceLinkCheck` validators, falling back
 *   to a Safe-Z retract + rapid + plunge whenever an obstacle, tab, wall,
 *   domain boundary, or distance limit blocks keeping down.
 */

import { appendAll } from './appendAll'
import { buildLiftedLink, liftedLinkMoves, type LiftedLinkOptions } from './liftedLink'
import { retractToSafe, transitionToCutEntry } from './pocket'
import type { RetainedMaterialCheck } from './retainedMaterial'
import type { ToolpathMove, ToolpathPoint } from './types'

const XY_ALIGN_EPS = 1e-5
const TIE_EPS = 1e-12
const IMPROVE_EPS = 1e-9
const MIN_GRID_CELL = 1e-4
const MAX_LOCAL_LINK_PROBES = 8
const SMALL_N_FULL_2OPT = 250
const LOCAL_2OPT_WINDOW = 16
const MAX_CELL_PROBE_2OPT = 64
const MAX_2OPT_PASSES = 20
const MAX_HARD_SWAPS = 400
const PACK_OFFSET = 1_048_576
const PACK_STRIDE = 2_097_152
const PACK_LIMIT = 1_000_000

export interface SurfaceLinkOptimizerOptions {
  /** Open polyline segments (each with `>= 2` points) to order and link. */
  segments: ReadonlyArray<ReadonlyArray<ToolpathPoint>>
  /** Maximum adaptive stepover `s_max` (defines the `4 * s_max` spatial hash cell size). */
  maxStepover: number
  /** Maximum XY distance allowed for keep-down links before Safe-Z retract. */
  maxLinkDistance: number
  /** Safe retract Z height for non-linkable transitions. */
  safeZ: number
  /** Optional starting tool position before the first segment. */
  startPoint?: ToolpathPoint | null
  /** Optional `#1377` lifted-link function (`buildLiftedLink(...)`). */
  liftedLink?: ((from: ToolpathPoint, to: ToolpathPoint) => ToolpathPoint[] | null) | null
  /** Optional `#1377` lifted-link options used if `liftedLink` is omitted. */
  liftedLinkOptions?: LiftedLinkOptions | null
  /** Optional `#1377` straight-link validator (`buildStraightSurfaceLinkCheck(...)`). */
  straightLinkCheck?: ((from: ToolpathPoint, to: ToolpathPoint) => boolean) | null
  /** Optional retained-material clearance check enforced before straight links. */
  retainedCheck?: RetainedMaterialCheck | null
  /** Optional clustering radius override; defaults to `4 * maxStepover`. */
  clusterRadius?: number
}

export interface OrderedSurfaceSegment {
  /** Index of the segment in the input `segments` array. */
  sourceIndex: number
  /** True when the segment is traversed from its last point to its first. */
  reversed: boolean
  /** Spatial island identifier assigned on the `4 * s_max` grid. */
  islandId: number
  /** Oriented points for this segment. */
  points: ToolpathPoint[]
}

export interface SurfaceLinkOptimizerStats {
  /** Count of valid input segments (`length >= 2`). */
  segmentCount: number
  /** Number of endpoint-connected islands formed on the `4 * s_max` grid. */
  islandCount: number
  /** Spatial hash cell size (`4 * s_max`). */
  gridCellSize: number
  /** Number of 2-Opt swaps actually performed (`<= twoOptSwapLimit`). */
  twoOptSwaps: number
  /** Maximum permitted 2-Opt swaps (`Math.min(2 * N, 400)`). */
  twoOptSwapLimit: number
  /** Total XY rapid distance across inter-segment retract transitions. */
  rapidDistance: number
  /** Total XY distance across keep-down links (lifted + straight). */
  keepDownLinkDistance: number
  /** Transitions routed via `#1377` `liftedLink`. */
  liftedLinkCount: number
  /** Transitions routed via straight keep-down `cut`. */
  straightLinkCount: number
  /** Safe-Z retract transitions between segments. */
  retractCount: number
  /** Deterministic counted work: endpoint candidate evaluations during ordering + 2-Opt. */
  candidateChecks: number
}

export interface SurfaceLinkOptimizerResult {
  orderedSegments: OrderedSurfaceSegment[]
  moves: ToolpathMove[]
  endPoint: ToolpathPoint | null
  stats: SurfaceLinkOptimizerStats
}

type GridKey = number | string

function makeGridKey(gx: number, gy: number): GridKey {
  if (
    gx >= -PACK_LIMIT && gx <= PACK_LIMIT
    && gy >= -PACK_LIMIT && gy <= PACK_LIMIT
  ) {
    return (gx + PACK_OFFSET) * PACK_STRIDE + (gy + PACK_OFFSET)
  }
  return `${gx}:${gy}`
}

class DisjointSet {
  readonly parent: Int32Array
  readonly rank: Uint8Array

  constructor(size: number) {
    this.parent = new Int32Array(size)
    this.rank = new Uint8Array(size)
    for (let i = 0; i < size; i += 1) {
      this.parent[i] = i
    }
  }

  find(x: number): number {
    let root = x
    while (this.parent[root] !== root) {
      root = this.parent[root]
    }
    let curr = x
    while (curr !== root) {
      const next = this.parent[curr]
      this.parent[curr] = root
      curr = next
    }
    return root
  }

  union(a: number, b: number): void {
    const ra = this.find(a)
    const rb = this.find(b)
    if (ra === rb) return
    if (this.rank[ra] < this.rank[rb]) {
      this.parent[ra] = rb
    } else if (this.rank[ra] > this.rank[rb]) {
      this.parent[rb] = ra
    } else {
      this.parent[rb] = ra
      this.rank[ra] += 1
    }
  }
}

function isFinitePoint(p: ToolpathPoint): boolean {
  return Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z)
}

function buildFallbackStraightCheck(
  liftedLinkOptions: LiftedLinkOptions | null,
  retainedCheck: RetainedMaterialCheck | null,
): ((from: ToolpathPoint, to: ToolpathPoint) => boolean) {
  if (!liftedLinkOptions) {
    return () => false
  }
  const { surfaceTipZ, spacing, linkInside, safeZ, maxDistance } = liftedLinkOptions
  const effectiveRetained = liftedLinkOptions.retainedCheck ?? retainedCheck
  const sampleStep = Math.max(spacing, 1e-6)
  return (from: ToolpathPoint, to: ToolpathPoint): boolean => {
    const dx = to.x - from.x
    const dy = to.y - from.y
    const length = Math.hypot(dx, dy)
    if (length > maxDistance) return false
    if (!linkInside(from, to)) return false
    if (effectiveRetained !== null && !effectiveRetained.segmentIsClear(from, to)) return false
    if (length === 0) return true
    const dz = to.z - from.z
    const steps = Math.max(2, Math.ceil(length / sampleStep))
    for (let i = 1; i < steps; i += 1) {
      const t = i / steps
      const x = from.x + dx * t
      const y = from.y + dy * t
      const chordZ = from.z + dz * t
      if (chordZ >= safeZ) return false
      const required = surfaceTipZ(x, y)
      if (!Number.isFinite(required)) return false
      if (chordZ < required) return false
    }
    return true
  }
}

function comparePointsDeterministic(
  ax: number, ay: number, az: number, aSeg: number, aEnd: number,
  bx: number, by: number, bz: number, bSeg: number, bEnd: number,
): number {
  if (Math.abs(ay - by) > TIE_EPS) return ay - by
  if (Math.abs(ax - bx) > TIE_EPS) return ax - bx
  if (Math.abs(az - bz) > TIE_EPS) return az - bz
  if (aSeg !== bSeg) return aSeg - bSeg
  return aEnd - bEnd
}

/**
 * Order and link open 3D surface segments using a `4 * s_max` spatial hash grid,
 * island clustering, nearest-neighbor pickup, and bounded 2-Opt (`<= min(2N, 400)`),
 * routing every keep-down link through `#1377`'s `liftedLink` / `straightLinkCheck`.
 */
export function optimizeSurfaceLinks(options: SurfaceLinkOptimizerOptions): SurfaceLinkOptimizerResult {
  const {
    segments,
    maxStepover,
    maxLinkDistance,
    safeZ,
    startPoint = null,
    liftedLink: providedLiftedLink = null,
    liftedLinkOptions = null,
    straightLinkCheck: providedStraightCheck = null,
    retainedCheck: providedRetainedCheck = null,
    clusterRadius: providedClusterRadius,
  } = options

  const gridCellSize = Number.isFinite(maxStepover) && maxStepover > 0
    ? Math.max(4 * maxStepover, MIN_GRID_CELL)
    : Math.max(Number.isFinite(maxLinkDistance) && maxLinkDistance > 0 ? maxLinkDistance : 1, MIN_GRID_CELL)
  const effectiveMaxLinkDist = Number.isFinite(maxLinkDistance) && maxLinkDistance > 0
    ? maxLinkDistance
    : 0
  const maxLinkDistSq = effectiveMaxLinkDist * effectiveMaxLinkDist
  const effectiveClusterRadius = Number.isFinite(providedClusterRadius) && (providedClusterRadius ?? 0) > 0
    ? (providedClusterRadius as number)
    : gridCellSize
  const clusterRadiusSq = effectiveClusterRadius * effectiveClusterRadius

  // Collect valid segments (>= 2 finite endpoints).
  const validSourceIndices: number[] = []
  const validSegments: Array<ReadonlyArray<ToolpathPoint>> = []
  for (let i = 0; i < segments.length; i += 1) {
    const seg = segments[i]
    if (seg.length >= 2 && isFinitePoint(seg[0]) && isFinitePoint(seg[seg.length - 1])) {
      validSourceIndices.push(i)
      validSegments.push(seg)
    }
  }

  const n = validSegments.length
  const twoOptSwapLimit = Math.min(2 * n, MAX_HARD_SWAPS)

  if (n === 0) {
    return {
      orderedSegments: [],
      moves: [],
      endPoint: startPoint ?? null,
      stats: {
        segmentCount: 0,
        islandCount: 0,
        gridCellSize,
        twoOptSwaps: 0,
        twoOptSwapLimit,
        rapidDistance: 0,
        keepDownLinkDistance: 0,
        liftedLinkCount: 0,
        straightLinkCount: 0,
        retractCount: 0,
        candidateChecks: 0,
      },
    }
  }

  const liftedLink = providedLiftedLink ?? (liftedLinkOptions ? buildLiftedLink(liftedLinkOptions) : null)
  const retainedCheck = providedRetainedCheck ?? liftedLinkOptions?.retainedCheck ?? null
  const straightCheck = providedStraightCheck ?? buildFallbackStraightCheck(liftedLinkOptions, retainedCheck)

  const startX = new Float64Array(n)
  const startY = new Float64Array(n)
  const startZ = new Float64Array(n)
  const endX = new Float64Array(n)
  const endY = new Float64Array(n)
  const endZ = new Float64Array(n)

  for (let i = 0; i < n; i += 1) {
    const seg = validSegments[i]
    const first = seg[0]
    const last = seg[seg.length - 1]
    startX[i] = first.x
    startY[i] = first.y
    startZ[i] = first.z
    endX[i] = last.x
    endY[i] = last.y
    endZ[i] = last.z
  }

  // 1. Build 2D spatial hash grid of size `4 * s_max`.
  // Each endpoint gets an integer ID `ep = (segIdx << 1) | isEnd` (`isEnd` in {0, 1}).
  const grid = new Map<GridKey, number[]>()
  const insertEndpoint = (x: number, y: number, epId: number): void => {
    const gx = Math.floor(x / gridCellSize)
    const gy = Math.floor(y / gridCellSize)
    const key = makeGridKey(gx, gy)
    let bucket = grid.get(key)
    if (!bucket) {
      bucket = []
      grid.set(key, bucket)
    }
    bucket.push(epId)
  }
  for (let i = 0; i < n; i += 1) {
    insertEndpoint(startX[i], startY[i], i << 1)
    insertEndpoint(endX[i], endY[i], (i << 1) | 1)
  }

  // 2. Endpoint-proximity island clustering via Disjoint-Set on the spatial hash grid.
  const clusterCells = Math.min(4, Math.max(1, Math.ceil(effectiveClusterRadius / gridCellSize)))
  const dsu = new DisjointSet(n)
  let candidateChecks = 0

  for (let i = 0; i < n; i += 1) {
    for (let isEnd = 0; isEnd <= 1; isEnd += 1) {
      const ax = isEnd === 0 ? startX[i] : endX[i]
      const ay = isEnd === 0 ? startY[i] : endY[i]
      const gx = Math.floor(ax / gridCellSize)
      const gy = Math.floor(ay / gridCellSize)
      for (let dy = -clusterCells; dy <= clusterCells; dy += 1) {
        for (let dx = -clusterCells; dx <= clusterCells; dx += 1) {
          const bucket = grid.get(makeGridKey(gx + dx, gy + dy))
          if (!bucket) continue
          for (let b = 0; b < bucket.length; b += 1) {
            const epB = bucket[b]
            const j = epB >>> 1
            if (dsu.find(i) === dsu.find(j)) continue
            const bEnd = epB & 1
            const bx = bEnd === 0 ? startX[j] : endX[j]
            const by = bEnd === 0 ? startY[j] : endY[j]
            candidateChecks += 1
            const d2 = (bx - ax) * (bx - ax) + (by - ay) * (by - ay)
            if (d2 <= clusterRadiusSq) {
              dsu.union(i, j)
            }
          }
        }
      }
    }
  }

  // Assign deterministic sequential island IDs in segment order and group members.
  const rootToIsland = new Int32Array(n).fill(-1)
  const islandOf = new Int32Array(n)
  const islandMembers: number[][] = []
  for (let i = 0; i < n; i += 1) {
    const root = dsu.find(i)
    let id = rootToIsland[root]
    if (id < 0) {
      id = islandMembers.length
      rootToIsland[root] = id
      islandMembers.push([])
    }
    islandOf[i] = id
    islandMembers[id].push(i)
  }
  const islandCount = islandMembers.length

  const endpointPoint = (segIdx: number, isEnd: number): ToolpathPoint => {
    const seg = validSegments[segIdx]
    return isEnd === 0 ? seg[0] : seg[seg.length - 1]
  }

  const canKeepDown = (from: ToolpathPoint, to: ToolpathPoint): boolean => {
    const d2 = (to.x - from.x) * (to.x - from.x) + (to.y - from.y) * (to.y - from.y)
    if (d2 > maxLinkDistSq) return false
    if (liftedLink !== null && liftedLink(from, to) !== null) return true
    if (retainedCheck !== null && !retainedCheck.segmentIsClear(from, to)) return false
    return straightCheck(from, to)
  }

  // 3. Spatial-hash nearest-neighbor pickup, finishing each island before jumping.
  const linkCells = effectiveMaxLinkDist > 0
    ? Math.min(8, Math.max(1, Math.ceil(effectiveMaxLinkDist / gridCellSize)))
    : 1
  const coarseCellSize = gridCellSize * 8
  const coarseGrid = islandCount > 32 ? new Map<GridKey, number[]>() : null
  if (coarseGrid !== null) {
    for (let i = 0; i < n; i += 1) {
      for (let isEnd = 0; isEnd <= 1; isEnd += 1) {
        const x = isEnd === 0 ? startX[i] : endX[i]
        const y = isEnd === 0 ? startY[i] : endY[i]
        const key = makeGridKey(Math.floor(x / coarseCellSize), Math.floor(y / coarseCellSize))
        let bucket = coarseGrid.get(key)
        if (!bucket) {
          bucket = []
          coarseGrid.set(key, bucket)
        }
        bucket.push((i << 1) | isEnd)
      }
    }
  }
  const visited = new Uint8Array(n)
  const order = new Int32Array(n)
  const reversed = new Uint8Array(n)
  const slotOfSeg = new Int32Array(n)

  // Compact list of remaining unvisited segment indices per island for O(1) swap-pop.
  const islandRemaining: number[][] = islandMembers.map((members) => [...members])
  const unvisitedIslands: number[] = []
  for (let id = 0; id < islandCount; id += 1) unvisitedIslands.push(id)

  const pickCanonicalStart = (): { segIdx: number; rev: number } => {
    let bestSeg = 0
    let bestEnd = 0
    let bestX = startX[0]
    let bestY = startY[0]
    let bestZ = startZ[0]
    for (let i = 0; i < n; i += 1) {
      for (let isEnd = 0; isEnd <= 1; isEnd += 1) {
        const x = isEnd === 0 ? startX[i] : endX[i]
        const y = isEnd === 0 ? startY[i] : endY[i]
        const z = isEnd === 0 ? startZ[i] : endZ[i]
        candidateChecks += 1
        if (comparePointsDeterministic(x, y, z, i, isEnd, bestX, bestY, bestZ, bestSeg, bestEnd) < 0) {
          bestSeg = i
          bestEnd = isEnd
          bestX = x
          bestY = y
          bestZ = z
        }
      }
    }
    return { segIdx: bestSeg, rev: bestEnd }
  }

  const pickNearestInList = (
    px: number, py: number,
    segIndices: number[],
  ): { segIdx: number; rev: number; distSq: number } => {
    let bestSeg = -1
    let bestEnd = 0
    let bestDistSq = Number.POSITIVE_INFINITY
    let bestX = 0
    let bestY = 0
    let bestZ = 0

    for (let idx = 0; idx < segIndices.length; idx += 1) {
      const i = segIndices[idx]
      if (visited[i]) continue
      for (let isEnd = 0; isEnd <= 1; isEnd += 1) {
        const x = isEnd === 0 ? startX[i] : endX[i]
        const y = isEnd === 0 ? startY[i] : endY[i]
        const z = isEnd === 0 ? startZ[i] : endZ[i]
        candidateChecks += 1
        const d2 = (x - px) * (x - px) + (y - py) * (y - py)
        const scale = bestSeg < 0 ? 1 : Math.max(1, bestDistSq, d2)
        if (
          bestSeg < 0
          || d2 + TIE_EPS * scale < bestDistSq
          || (Math.abs(d2 - bestDistSq) <= TIE_EPS * scale
            && comparePointsDeterministic(x, y, z, i, isEnd, bestX, bestY, bestZ, bestSeg, bestEnd) < 0)
        ) {
          bestDistSq = d2
          bestSeg = i
          bestEnd = isEnd
          bestX = x
          bestY = y
          bestZ = z
        }
      }
    }
    return { segIdx: bestSeg, rev: bestEnd, distSq: bestDistSq }
  }

  interface GridCand {
    segIdx: number
    isEnd: number
    distSq: number
    x: number
    y: number
    z: number
  }

  const pickFromGrid = (
    pos: ToolpathPoint,
    targetIsland: number | null,
  ): { segIdx: number; rev: number } | null => {
    const gx = Math.floor(pos.x / gridCellSize)
    const gy = Math.floor(pos.y / gridCellSize)
    const linkCandidates: GridCand[] = []
    let bestSeg = -1
    let bestEnd = 0
    let bestDistSq = Number.POSITIVE_INFINITY
    let bestX = 0
    let bestY = 0
    let bestZ = 0

    const radius = Math.max(linkCells, 1)
    for (let dy = -radius; dy <= radius; dy += 1) {
      for (let dx = -radius; dx <= radius; dx += 1) {
        const bucket = grid.get(makeGridKey(gx + dx, gy + dy))
        if (!bucket) continue
        for (let b = 0; b < bucket.length; b += 1) {
          const ep = bucket[b]
          const segIdx = ep >>> 1
          if (visited[segIdx]) continue
          if (targetIsland !== null && islandOf[segIdx] !== targetIsland) continue
          const isEnd = ep & 1
          const x = isEnd === 0 ? startX[segIdx] : endX[segIdx]
          const y = isEnd === 0 ? startY[segIdx] : endY[segIdx]
          const z = isEnd === 0 ? startZ[segIdx] : endZ[segIdx]
          candidateChecks += 1
          const d2 = (x - pos.x) * (x - pos.x) + (y - pos.y) * (y - pos.y)
          if (pos.z < safeZ && d2 <= maxLinkDistSq) {
            linkCandidates.push({ segIdx, isEnd, distSq: d2, x, y, z })
          }
          const scale = bestSeg < 0 ? 1 : Math.max(1, bestDistSq, d2)
          if (
            bestSeg < 0
            || d2 + TIE_EPS * scale < bestDistSq
            || (Math.abs(d2 - bestDistSq) <= TIE_EPS * scale
              && comparePointsDeterministic(x, y, z, segIdx, isEnd, bestX, bestY, bestZ, bestSeg, bestEnd) < 0)
          ) {
            bestDistSq = d2
            bestSeg = segIdx
            bestEnd = isEnd
            bestX = x
            bestY = y
            bestZ = z
          }
        }
      }
    }

    if (linkCandidates.length === 1) {
      const cand = linkCandidates[0]
      if (canKeepDown(pos, endpointPoint(cand.segIdx, cand.isEnd))) {
        return { segIdx: cand.segIdx, rev: cand.isEnd }
      }
    } else if (linkCandidates.length > 1) {
      linkCandidates.sort((a, b) => {
        const scale = Math.max(1, a.distSq, b.distSq)
        if (Math.abs(a.distSq - b.distSq) > TIE_EPS * scale) {
          return a.distSq - b.distSq
        }
        return comparePointsDeterministic(a.x, a.y, a.z, a.segIdx, a.isEnd, b.x, b.y, b.z, b.segIdx, b.isEnd)
      })
      const probeLimit = Math.min(linkCandidates.length, MAX_LOCAL_LINK_PROBES)
      for (let k = 0; k < probeLimit; k += 1) {
        const cand = linkCandidates[k]
        if (canKeepDown(pos, endpointPoint(cand.segIdx, cand.isEnd))) {
          return { segIdx: cand.segIdx, rev: cand.isEnd }
        }
      }
    }

    return bestSeg >= 0 ? { segIdx: bestSeg, rev: bestEnd } : null
  }

  let currentPos: ToolpathPoint | null = startPoint
  let currentIsland = -1

  for (let step = 0; step < n; step += 1) {
    let chosenSeg = -1
    let chosenRev = 0

    if (currentPos === null) {
      const startChoice = pickCanonicalStart()
      chosenSeg = startChoice.segIdx
      chosenRev = startChoice.rev
      currentIsland = islandOf[chosenSeg]
    } else {
      // First look inside the current island if it still has unvisited segments.
      if (currentIsland >= 0 && islandRemaining[currentIsland].length > 0) {
        const gridPick = pickFromGrid(currentPos, currentIsland)
        if (gridPick !== null) {
          chosenSeg = gridPick.segIdx
          chosenRev = gridPick.rev
        } else {
          const fallbackPick = pickNearestInList(
            currentPos.x, currentPos.y,
            islandRemaining[currentIsland],
          )
          chosenSeg = fallbackPick.segIdx
          chosenRev = fallbackPick.rev
        }
      }

      // If current island is finished, pick the nearest unvisited island.
      if (chosenSeg < 0) {
        const anyGridPick = pickFromGrid(currentPos, null)
        if (anyGridPick !== null) {
          chosenSeg = anyGridPick.segIdx
          chosenRev = anyGridPick.rev
          currentIsland = islandOf[chosenSeg]
        } else {
          if (coarseGrid !== null) {
            const cgx = Math.floor(currentPos.x / coarseCellSize)
            const cgy = Math.floor(currentPos.y / coarseCellSize)
            let cBestSeg = -1
            let cBestEnd = 0
            let cBestDistSq = Number.POSITIVE_INFINITY
            let cBestX = 0
            let cBestY = 0
            let cBestZ = 0
            for (let dy = -1; dy <= 1; dy += 1) {
              for (let dx = -1; dx <= 1; dx += 1) {
                const bucket = coarseGrid.get(makeGridKey(cgx + dx, cgy + dy))
                if (!bucket) continue
                for (let b = 0; b < bucket.length; b += 1) {
                  const ep = bucket[b]
                  const segIdx = ep >>> 1
                  if (visited[segIdx]) continue
                  const isEnd = ep & 1
                  const x = isEnd === 0 ? startX[segIdx] : endX[segIdx]
                  const y = isEnd === 0 ? startY[segIdx] : endY[segIdx]
                  const z = isEnd === 0 ? startZ[segIdx] : endZ[segIdx]
                  candidateChecks += 1
                  const d2 = (x - currentPos.x) * (x - currentPos.x) + (y - currentPos.y) * (y - currentPos.y)
                  const scale = cBestSeg < 0 ? 1 : Math.max(1, cBestDistSq, d2)
                  if (
                    cBestSeg < 0
                    || d2 + TIE_EPS * scale < cBestDistSq
                    || (Math.abs(d2 - cBestDistSq) <= TIE_EPS * scale
                      && comparePointsDeterministic(x, y, z, segIdx, isEnd, cBestX, cBestY, cBestZ, cBestSeg, cBestEnd) < 0)
                  ) {
                    cBestDistSq = d2
                    cBestSeg = segIdx
                    cBestEnd = isEnd
                    cBestX = x
                    cBestY = y
                    cBestZ = z
                  }
                }
              }
            }
            if (cBestSeg >= 0 && cBestDistSq <= coarseCellSize * coarseCellSize) {
              chosenSeg = cBestSeg
              chosenRev = cBestEnd
              currentIsland = islandOf[chosenSeg]
            }
          }

          if (chosenSeg < 0) {
            let bestDistSq = Number.POSITIVE_INFINITY
            let bestEnd = 0
            let bestX = 0
            let bestY = 0
            let bestZ = 0
            for (let ui = 0; ui < unvisitedIslands.length; ui += 1) {
              const isl = unvisitedIslands[ui]
              const members = islandRemaining[isl]
              const pick = pickNearestInList(currentPos.x, currentPos.y, members)
              if (pick.segIdx < 0) continue
              const x = pick.rev === 0 ? startX[pick.segIdx] : endX[pick.segIdx]
              const y = pick.rev === 0 ? startY[pick.segIdx] : endY[pick.segIdx]
              const z = pick.rev === 0 ? startZ[pick.segIdx] : endZ[pick.segIdx]
              const scale = chosenSeg < 0 ? 1 : Math.max(1, bestDistSq, pick.distSq)
              if (
                chosenSeg < 0
                || pick.distSq + TIE_EPS * scale < bestDistSq
                || (Math.abs(pick.distSq - bestDistSq) <= TIE_EPS * scale
                  && comparePointsDeterministic(x, y, z, pick.segIdx, pick.rev, bestX, bestY, bestZ, chosenSeg, bestEnd) < 0)
              ) {
                bestDistSq = pick.distSq
                chosenSeg = pick.segIdx
                bestEnd = pick.rev
                chosenRev = pick.rev
                bestX = x
                bestY = y
                bestZ = z
                currentIsland = isl
              }
            }
          }
        }
      }
    }

    visited[chosenSeg] = 1
    order[step] = chosenSeg
    reversed[step] = chosenRev
    slotOfSeg[chosenSeg] = step

    // Remove chosenSeg from its island's remaining list in O(1) swap-pop.
    const rem = islandRemaining[currentIsland]
    for (let r = 0; r < rem.length; r += 1) {
      if (rem[r] === chosenSeg) {
        rem[r] = rem[rem.length - 1]
        rem.pop()
        break
      }
    }
    if (rem.length === 0) {
      const uiIdx = unvisitedIslands.indexOf(currentIsland)
      if (uiIdx >= 0) {
        unvisitedIslands[uiIdx] = unvisitedIslands[unvisitedIslands.length - 1]
        unvisitedIslands.pop()
      }
    }

    // Current tool position after traversing `chosenSeg` in `chosenRev` direction.
    currentPos = endpointPoint(chosenSeg, chosenRev ^ 1)
  }

  // 4. Bounded 2-Opt refinement (`<= Math.min(2 * N, 400)` swaps).
  // Symmetric transition cost (XY distance + retract overhead beyond `maxLinkDistance`)
  // preserves exact internal cost invariance when reversing any sub-tour `[i..j]`.
  const retractOverhead = Math.max(effectiveMaxLinkDist, gridCellSize * 0.5, 1)
  const transitionCost = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
  ): number => {
    const dx = bx - ax
    const dy = by - ay
    const d = Math.sqrt(dx * dx + dy * dy)
    if (d <= effectiveMaxLinkDist) return d
    const retractZ = Math.max(0, safeZ - az) + Math.max(0, safeZ - bz)
    return d + retractOverhead + retractZ
  }

  const slotEntryX = (slot: number): number => {
    const s = order[slot]
    return reversed[slot] ? endX[s] : startX[s]
  }
  const slotEntryY = (slot: number): number => {
    const s = order[slot]
    return reversed[slot] ? endY[s] : startY[s]
  }
  const slotEntryZ = (slot: number): number => {
    const s = order[slot]
    return reversed[slot] ? endZ[s] : startZ[s]
  }
  const slotExitX = (slot: number): number => {
    const s = order[slot]
    return reversed[slot] ? startX[s] : endX[s]
  }
  const slotExitY = (slot: number): number => {
    const s = order[slot]
    return reversed[slot] ? startY[s] : endY[s]
  }
  const slotExitZ = (slot: number): number => {
    const s = order[slot]
    return reversed[slot] ? startZ[s] : endZ[s]
  }

  const reverseTourRange = (i: number, j: number): void => {
    let left = i
    let right = j
    while (left < right) {
      const segL = order[left]
      const segR = order[right]
      order[left] = segR
      order[right] = segL
      const revL = reversed[left] ^ 1
      reversed[left] = reversed[right] ^ 1
      reversed[right] = revL
      slotOfSeg[segR] = left
      slotOfSeg[segL] = right
      left += 1
      right -= 1
    }
    if (left === right) {
      reversed[left] ^= 1
    }
  }

  let twoOptSwaps = 0
  if (n >= 2 && twoOptSwapLimit > 0) {
    const seenStamp = new Int32Array(n)
    const dontLook = new Uint8Array(n)
    let stamp = 0

    for (let pass = 0; pass < MAX_2OPT_PASSES && twoOptSwaps < twoOptSwapLimit; pass += 1) {
      let improvedInPass = false

      // Collect slots with long outgoing edges (`> gridCellSize`) for O(N) large-N 2-Opt.
      const longOutSlots: number[] = []
      if (n > SMALL_N_FULL_2OPT) {
        const gridCellSq = gridCellSize * gridCellSize
        for (let k = 0; k < n - 1; k += 1) {
          const dx = slotEntryX(k + 1) - slotExitX(k)
          const dy = slotEntryY(k + 1) - slotExitY(k)
          if (dx * dx + dy * dy > gridCellSq) {
            longOutSlots.push(k)
          }
        }
      }

      for (let i = 0; i < n && twoOptSwaps < twoOptSwapLimit; i += 1) {
        if (dontLook[i]) continue
        const hasPrev = i > 0 || startPoint !== null
        const prevX = i > 0 ? slotExitX(i - 1) : (startPoint ? startPoint.x : 0)
        const prevY = i > 0 ? slotExitY(i - 1) : (startPoint ? startPoint.y : 0)
        const prevZ = i > 0 ? slotExitZ(i - 1) : (startPoint ? startPoint.z : 0)

        const eIX = slotEntryX(i)
        const eIY = slotEntryY(i)
        const eIZ = slotEntryZ(i)
        const oldIn = hasPrev ? transitionCost(prevX, prevY, prevZ, eIX, eIY, eIZ) : 0

        let bestJ = -1
        let bestDelta = 0

        const evaluateJ = (j: number): void => {
          if (j < i || j >= n) return
          const hasNext = j + 1 < n
          const nextX = hasNext ? slotEntryX(j + 1) : 0
          const nextY = hasNext ? slotEntryY(j + 1) : 0
          const nextZ = hasNext ? slotEntryZ(j + 1) : 0

          const xJX = slotExitX(j)
          const xJY = slotExitY(j)
          const xJZ = slotExitZ(j)

          const oldOut = hasNext ? transitionCost(xJX, xJY, xJZ, nextX, nextY, nextZ) : 0
          const oldCost = oldIn + oldOut

          const newIn = hasPrev ? transitionCost(prevX, prevY, prevZ, xJX, xJY, xJZ) : 0
          const newOut = hasNext ? transitionCost(eIX, eIY, eIZ, nextX, nextY, nextZ) : 0
          const newCost = newIn + newOut

          candidateChecks += 1
          const delta = newCost - oldCost
          const threshold = -IMPROVE_EPS * Math.max(1, oldCost)
          if (delta < threshold && (bestJ < 0 || delta < bestDelta - TIE_EPS || (Math.abs(delta - bestDelta) <= TIE_EPS && j < bestJ))) {
            bestDelta = delta
            bestJ = j
          }
        }

        if (n <= SMALL_N_FULL_2OPT) {
          for (let j = i; j < n; j += 1) {
            evaluateJ(j)
          }
        } else {
          stamp += 1
          // 1-opt flip + local window
          const winEnd = Math.min(n - 1, i + LOCAL_2OPT_WINDOW)
          for (let j = i; j <= winEnd; j += 1) {
            seenStamp[j] = stamp
            evaluateJ(j)
          }

          // Spatial hash neighbors of `prev` (targets `exit(j)` for shorter `newIn`).
          if (hasPrev) {
            const pgx = Math.floor(prevX / gridCellSize)
            const pgy = Math.floor(prevY / gridCellSize)
            for (let dy = -1; dy <= 1; dy += 1) {
              for (let dx = -1; dx <= 1; dx += 1) {
                const bucket = grid.get(makeGridKey(pgx + dx, pgy + dy))
                if (!bucket) continue
                const cap = Math.min(bucket.length, MAX_CELL_PROBE_2OPT)
                for (let b = 0; b < cap; b += 1) {
                  const j = slotOfSeg[bucket[b] >>> 1]
                  if (j > i && seenStamp[j] !== stamp) {
                    seenStamp[j] = stamp
                    evaluateJ(j)
                  }
                }
              }
            }
          }

          // Spatial hash neighbors of `entry(i)` (targets `entry(j + 1)` for shorter `newOut`).
          const egx = Math.floor(eIX / gridCellSize)
          const egy = Math.floor(eIY / gridCellSize)
          for (let dy = -1; dy <= 1; dy += 1) {
            for (let dx = -1; dx <= 1; dx += 1) {
              const bucket = grid.get(makeGridKey(egx + dx, egy + dy))
              if (!bucket) continue
              const cap = Math.min(bucket.length, MAX_CELL_PROBE_2OPT)
              for (let b = 0; b < cap; b += 1) {
                const s = slotOfSeg[bucket[b] >>> 1]
                const jPrev = s - 1
                if (jPrev > i && seenStamp[jPrev] !== stamp) {
                  seenStamp[jPrev] = stamp
                  evaluateJ(jPrev)
                }
                if (s > i && seenStamp[s] !== stamp) {
                  seenStamp[s] = stamp
                  evaluateJ(s)
                }
              }
            }
          }

          // Long outgoing edges (`> gridCellSize`): scan directly when sparse (`<= 64`),
          // or probe the coarse spatial hash grid (`3x3`) only when `oldIn` exceeds
          // `gridCellSize` or near the tour end.
          if (longOutSlots.length <= 64) {
            for (let l = 0; l < longOutSlots.length; l += 1) {
              const j = longOutSlots[l]
              if (j > i && seenStamp[j] !== stamp) {
                seenStamp[j] = stamp
                evaluateJ(j)
              }
            }
          } else if (coarseGrid !== null && oldIn > gridCellSize) {
            if (hasPrev) {
              const cpgx = Math.floor(prevX / coarseCellSize)
              const cpgy = Math.floor(prevY / coarseCellSize)
              for (let dy = -1; dy <= 1; dy += 1) {
                for (let dx = -1; dx <= 1; dx += 1) {
                  const bucket = coarseGrid.get(makeGridKey(cpgx + dx, cpgy + dy))
                  if (!bucket) continue
                  const cap = Math.min(bucket.length, 8)
                  for (let b = 0; b < cap; b += 1) {
                    const j = slotOfSeg[bucket[b] >>> 1]
                    if (j > i && seenStamp[j] !== stamp) {
                      seenStamp[j] = stamp
                      evaluateJ(j)
                    }
                  }
                }
              }
            }
            const cegx = Math.floor(eIX / coarseCellSize)
            const cegy = Math.floor(eIY / coarseCellSize)
            for (let dy = -1; dy <= 1; dy += 1) {
              for (let dx = -1; dx <= 1; dx += 1) {
                const bucket = coarseGrid.get(makeGridKey(cegx + dx, cegy + dy))
                if (!bucket) continue
                const cap = Math.min(bucket.length, 8)
                for (let b = 0; b < cap; b += 1) {
                  const s = slotOfSeg[bucket[b] >>> 1]
                  const jPrev = s - 1
                  if (jPrev > i && seenStamp[jPrev] !== stamp) {
                    seenStamp[jPrev] = stamp
                    evaluateJ(jPrev)
                  }
                  if (s > i && seenStamp[s] !== stamp) {
                    seenStamp[s] = stamp
                    evaluateJ(s)
                  }
                }
              }
            }
          }
          // Also check the final segment (`j = n - 1`, which has `oldOut = 0`).
          if (n - 1 > i && seenStamp[n - 1] !== stamp) {
            seenStamp[n - 1] = stamp
            evaluateJ(n - 1)
          }
        }

        if (bestJ >= 0) {
          reverseTourRange(i, bestJ)
          twoOptSwaps += 1
          improvedInPass = true
          // Re-enable don't-look bits around the modified boundary edges.
          if (i > 0) dontLook[i - 1] = 0
          dontLook[i] = 0
          if (i + 1 < n) dontLook[i + 1] = 0
          if (bestJ > 0) dontLook[bestJ - 1] = 0
          dontLook[bestJ] = 0
          if (bestJ + 1 < n) dontLook[bestJ + 1] = 0
        } else {
          dontLook[i] = 1
        }
      }

      if (!improvedInPass) break
    }
  }

  // 5. Emit ordered segments and `#1377`-validated link / Safe-Z retract moves.
  const orderedSegments: OrderedSurfaceSegment[] = new Array(n)
  const moves: ToolpathMove[] = []
  let pos: ToolpathPoint | null = startPoint
  let rapidDistance = 0
  let keepDownLinkDistance = 0
  let liftedLinkCount = 0
  let straightLinkCount = 0
  let retractCount = 0

  for (let slot = 0; slot < n; slot += 1) {
    const segIdx = order[slot]
    const isRev = reversed[slot] === 1
    const rawSeg = validSegments[segIdx]
    const points = isRev ? [...rawSeg].reverse() : [...rawSeg]

    orderedSegments[slot] = {
      sourceIndex: validSourceIndices[segIdx],
      reversed: isRev,
      islandId: islandOf[segIdx],
      points,
    }

    const entryPoint = points[0]
    if (pos === null) {
      pos = transitionToCutEntry(moves, null, entryPoint, safeZ, effectiveMaxLinkDist, straightCheck)
    } else {
      const dx = entryPoint.x - pos.x
      const dy = entryPoint.y - pos.y
      const distXY = Math.hypot(dx, dy)
      const dz = Math.abs(entryPoint.z - pos.z)

      if (distXY <= XY_ALIGN_EPS && dz <= XY_ALIGN_EPS) {
        pos = entryPoint
      } else {
        let linked = false

        if (pos.z < safeZ && distXY <= effectiveMaxLinkDist) {
          const lifted = liftedLink !== null ? liftedLink(pos, entryPoint) : null
          if (lifted && lifted.length >= 2) {
            appendAll(moves, liftedLinkMoves(lifted))
            keepDownLinkDistance += distXY
            liftedLinkCount += 1
            pos = lifted[lifted.length - 1]
            linked = true
          } else {
            const retainedOk = retainedCheck === null || retainedCheck.segmentIsClear(pos, entryPoint)
            if (retainedOk && straightCheck(pos, entryPoint)) {
              if (distXY <= XY_ALIGN_EPS) {
                pos = transitionToCutEntry(moves, pos, entryPoint, safeZ, effectiveMaxLinkDist, straightCheck)
              } else {
                moves.push({ kind: 'cut', from: pos, to: entryPoint })
                keepDownLinkDistance += distXY
                straightLinkCount += 1
                pos = entryPoint
              }
              linked = true
            }
          }
        }

        if (!linked) {
          if (pos.z < safeZ) {
            pos = retractToSafe(moves, pos, safeZ)
          }
          pos = transitionToCutEntry(moves, pos, entryPoint, safeZ, effectiveMaxLinkDist, straightCheck)
          rapidDistance += distXY
          retractCount += 1
        }
      }
    }

    for (let k = 0; k < points.length - 1; k += 1) {
      moves.push({
        kind: 'cut',
        from: points[k],
        to: points[k + 1],
      })
    }
    pos = points[points.length - 1]
  }

  return {
    orderedSegments,
    moves,
    endPoint: pos,
    stats: {
      segmentCount: n,
      islandCount,
      gridCellSize,
      twoOptSwaps,
      twoOptSwapLimit,
      rapidDistance,
      keepDownLinkDistance,
      liftedLinkCount,
      straightLinkCount,
      retractCount,
      candidateChecks,
    },
  }
}
