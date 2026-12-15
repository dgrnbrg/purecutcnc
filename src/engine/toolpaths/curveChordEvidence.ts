/**
 * Copyright 2026 Franja (Frank) Povazanj
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import ClipperLib from 'clipper-lib'
import {
  executeClipperBooleanPolyTreeWasm,
  executeClipperBooleanWasm,
  executeClipperOffsetWasm,
  isClipper2WasmReady,
  type ClipperPolyTreeNode,
} from '../clipper2Wasm'
import type { Point } from '../../types/project'
import type { ClipperPath, ToolpathMove } from './types'

type IntPoint = ClipperPath[number]

interface CurveChord {
  to: object
  center: Point
}

// Proof belongs to the pair, so reversing or reseaming a contour keeps its
// original chords. A new connector between two sampled vertices has no proof.
const outgoing = new WeakMap<object, CurveChord[]>()

export function markCurveChord(from: object, to: object, center: Point): void {
  const chords = outgoing.get(from)
  if (chords) {
    if (!chords.some(chord => chord.to === to)) chords.push({ to, center })
  } else {
    outgoing.set(from, [{ to, center }])
  }
}

export type SerializedCurveChord = readonly [
  contourIndex: number,
  edgeIndex: number,
  centerX: number,
  centerY: number,
]

function chordCenter(from: object, to: object): Point | undefined {
  return outgoing.get(from)?.find(chord => chord.to === to)?.center
    ?? outgoing.get(to)?.find(chord => chord.to === from)?.center
}

/**
 * Snapshot curve-chord proof attached to `contours` into structured-cloneable
 * `[contourIndex, edgeIndex, centerX, centerY]` tuples for worker boundaries.
 */
export function serializeCurveChords(
  contours: readonly (readonly object[])[],
): SerializedCurveChord[] {
  const result: SerializedCurveChord[] = []
  for (let contourIndex = 0; contourIndex < contours.length; contourIndex += 1) {
    const contour = contours[contourIndex]
    const len = contour.length
    if (len < 2) continue
    for (let edgeIndex = 0; edgeIndex < len; edgeIndex += 1) {
      const center = chordCenter(contour[edgeIndex], contour[(edgeIndex + 1) % len])
      if (center !== undefined) {
        result.push([contourIndex, edgeIndex, center.x, center.y])
      }
    }
  }
  return result
}

/** Reattach serialized curve-chord proof onto contours after `postMessage`. */
export function restoreCurveChords(
  contours: readonly (readonly object[])[],
  chords: readonly SerializedCurveChord[] | undefined,
): void {
  if (!chords || chords.length === 0) return
  for (let i = 0; i < chords.length; i += 1) {
    const [contourIndex, edgeIndex, centerX, centerY] = chords[i]
    const contour = contours[contourIndex]
    if (!contour || contour.length < 2) continue
    if (edgeIndex < 0 || edgeIndex >= contour.length) continue
    markCurveChord(contour[edgeIndex], contour[(edgeIndex + 1) % contour.length], { x: centerX, y: centerY })
  }
}

export function splitCurveChord(from: Point, to: Point, split: Point): void {
  const center = chordCenter(from, to)
  if (!center) return
  markCurveChord(from, split, center)
  markCurveChord(split, to, center)
}

/**
 * Give `copyFrom`-`copyTo` the evidence of the source chord `from`-`to`. The
 * copy may be a sub-span on that chord, which bows no more than the chord.
 */
export function copyCurveChord(from: object, to: object, copyFrom: object, copyTo: object): void {
  const center = chordCenter(from, to)
  if (center) markCurveChord(copyFrom, copyTo, center)
}

/**
 * Give a copied chord the evidence of the source chord it replaces, where
 * each end stands for a run of duplicate source points. The latest pair wins.
 */
export function mergeCurveChord(
  fromRun: readonly object[],
  toRun: readonly object[],
  copyFrom: object,
  copyTo: object,
): void {
  for (let i = fromRun.length - 1; i >= 0; i--) {
    for (const to of toRun) {
      const center = chordCenter(fromRun[i], to)
      if (center) {
        markCurveChord(copyFrom, copyTo, center)
        return
      }
    }
  }
}

/** Carry evidence between copies made in contour order, with optional closure. */
export function copyCurveChords(
  source: readonly object[],
  copy: readonly object[],
  centerInCopy: (center: Point) => Point = center => center,
): void {
  const centers = new Map<Point, Point>()
  for (let i = 0; i < copy.length; i++) {
    const j = (i + 1) % copy.length
    const sourceEnd = j === 0 && source.length === copy.length + 1 ? source.length - 1 : j % source.length
    const center = chordCenter(source[i % source.length], source[sourceEnd])
    if (center === undefined) continue
    let converted = centers.get(center)
    if (converted === undefined) {
      converted = centerInCopy(center)
      centers.set(center, converted)
    }
    markCurveChord(copy[i], copy[j], converted)
  }
}

export function curveChordError(from: Point, to: Point): number | undefined {
  const center = chordCenter(from, to)
  if (!center) return undefined
  const ax = from.x - center.x, ay = from.y - center.y
  const bx = to.x - center.x, by = to.y - center.y
  const dx = bx - ax, dy = by - ay
  const lengthSquared = dx * dx + dy * dy
  if (!(lengthSquared > 0)) return undefined
  const nearest = Math.max(0, Math.min(1, -(ax * dx + ay * dy) / lengthSquared))
  const endpointRadius = Math.min(Math.hypot(ax, ay), Math.hypot(bx, by))
  const error = endpointRadius - Math.hypot(ax + nearest * dx, ay + nearest * dy)
  return error > 0 ? error : undefined
}

export function sampledCutMove(from: Point, to: Point, z: number): ToolpathMove {
  const move: ToolpathMove = {
    kind: 'cut',
    from: { x: from.x, y: from.y, z },
    to: { x: to.x, y: to.y, z },
  }
  const chordError = curveChordError(from, to)
  if (chordError !== undefined) move.arcChordError = chordError
  return move
}

interface IntChord {
  from: IntPoint
  to: IntPoint
  center: Point
  /** Supporting line of a shifted source chord, before intersection rounding. */
  offsetLine?: { point: IntPoint; normal: IntPoint }
}

function clipperChords(paths: readonly ClipperPath[]): IntChord[] {
  const chords: IntChord[] = []
  for (const path of paths) {
    for (let i = 0; i < path.length; i++) {
      const from = path[i]
      const to = path[(i + 1) % path.length]
      const center = chordCenter(from, to)
      if (center) chords.push({ from, to, center })
    }
  }
  return chords
}

// Clipper creates new point objects. Reattach only an observed source chord
// (in either direction), never extrapolate across two sampled chords.
function matchClipperChords(paths: ClipperPath[], chords: IntChord[], gridTolerance = 0): void {
  if (chords.length === 0) return
  const width = Math.max(gridTolerance, 1)
  // A colliding cell only adds candidates, which the endpoint check rejects.
  const buckets = new Map<number, IntChord[]>()
  const key = (x: number, y: number): number => Math.imul(x, 73856093) ^ Math.imul(y, 19349663)
  for (const chord of chords) {
    for (const directed of [chord, { ...chord, from: chord.to, to: chord.from }]) {
      const cell = key(Math.floor(directed.from.X / width), Math.floor(directed.from.Y / width))
      const bucket = buckets.get(cell)
      if (bucket) bucket.push(directed)
      else buckets.set(cell, [directed])
    }
  }
  const range = gridTolerance > 0 ? 1 : 0
  for (const path of paths) {
    for (let i = 0; i < path.length; i++) {
      const from = path[i]
      const to = path[(i + 1) % path.length]
      const ix = Math.floor(from.X / width), iy = Math.floor(from.Y / width)
      let best: IntChord | undefined
      let bestError = Infinity
      for (let x = ix - range; x <= ix + range; x++) {
        for (let y = iy - range; y <= iy + range; y++) {
          const bucket = buckets.get(key(x, y))
          if (!bucket) continue
          for (const candidate of bucket) {
            const error = Math.max(
              Math.abs(candidate.from.X - from.X), Math.abs(candidate.from.Y - from.Y),
              Math.abs(candidate.to.X - to.X), Math.abs(candidate.to.Y - to.Y),
            )
            if (error > gridTolerance || error > bestError) continue
            const line = candidate.offsetLine
            if (line) {
              // The intersection can move along a shallow chord, but both
              // endpoints must still lie on the same shifted source edge.
              const gap = (point: IntPoint): number => Math.abs(
                (point.X - line.point.X) * line.normal.X + (point.Y - line.point.Y) * line.normal.Y,
              )
              const span = Math.hypot(candidate.to.X - candidate.from.X, candidate.to.Y - candidate.from.Y)
              if (gap(from) > 2 || gap(to) > 2 || error > span / 32) continue
            }
            if (error < bestError) {
              best = candidate
              bestError = error
            } else if (best && (best.center.x !== candidate.center.x || best.center.y !== candidate.center.y)) {
              best = undefined
            }
          }
        }
      }
      if (best) markCurveChord(from, to, best.center)
    }
  }
}

interface ClosedNode {
  Contour(): ClipperPath
  Childs?(): ClosedNode[]
  m_Childs?: ClosedNode[]
}

function treePaths(node: ClosedNode, paths: ClipperPath[]): void {
  paths.push(node.Contour())
  for (const child of node.Childs?.() ?? node.m_Childs ?? []) treePaths(child, paths)
}

function copyWasmTreeIntoPolyTree(
  src: ClipperPolyTreeNode,
  dst: ClosedNode & {
    Clear?: () => void
    AddChild?: (child: unknown) => void
    m_AllPolys?: unknown[]
  },
  collectedPaths: ClipperPath[],
): void {
  dst.Clear?.()
  const visit = (
    srcNode: ClipperPolyTreeNode,
    dstParent: { AddChild?: (child: unknown) => void },
  ): void => {
    const children = srcNode.Childs()
    for (let i = 0; i < children.length; i += 1) {
      const child = children[i]
      const polyNode = new (ClipperLib as unknown as {
        PolyNode: new () => { m_polygon: ClipperPath; AddChild: (c: unknown) => void }
      }).PolyNode()
      const contour = child.Contour()
      polyNode.m_polygon = contour
      collectedPaths.push(contour)
      dstParent.AddChild?.(polyNode)
      dst.m_AllPolys?.push(polyNode)
      visit(child, polyNode)
    }
  }
  visit(src, dst)
}

export interface CurveClipperOptions {
  readonly useClipper2Wasm?: boolean
}

/** The shared closed-path Clipper adapter keeps evidence through boolean folds. */
export function createCurveClipper(options?: CurveClipperOptions): InstanceType<typeof ClipperLib.Clipper> {
  const useWasm = options?.useClipper2Wasm === true
  const chords: IntChord[] = []
  const bufferedCalls: Array<{ paths: ClipperPath[]; type: number; closed: boolean }> = []
  const subjPaths: ClipperPath[] = []
  const clipPaths: ClipperPath[] = []
  let hasOpen = false
  let strictlySimple = false

  const adapter = {
    get StrictlySimple(): boolean {
      return strictlySimple
    },
    set StrictlySimple(value: boolean) {
      strictlySimple = value
    },
    AddPaths(paths: ClipperPath[], type: number, closed: boolean): void {
      bufferedCalls.push({ paths, type, closed })
      if (closed) {
        for (const chord of clipperChords(paths)) chords.push(chord)
        if (type === ClipperLib.PolyType.ptSubject) {
          for (let i = 0; i < paths.length; i += 1) subjPaths.push(paths[i])
        } else {
          for (let i = 0; i < paths.length; i += 1) clipPaths.push(paths[i])
        }
      } else {
        hasOpen = true
      }
    },
    Execute(operation: number, solution: unknown, subjectFill?: number, clipFill?: number): boolean {
      const subFill = subjectFill ?? ClipperLib.PolyFillType.pftNonZero
      const clpFill = clipFill ?? subFill
      if (useWasm && isClipper2WasmReady() && !hasOpen && !strictlySimple) {
        if (Array.isArray(solution)) {
          const res = executeClipperBooleanWasm(subjPaths, clipPaths, operation, subFill, clpFill)
          const solPaths = solution as ClipperPath[]
          solPaths.length = 0
          for (let i = 0; i < res.length; i += 1) solPaths.push(res[i])
          if (chords.length > 0) {
            matchClipperChords(solPaths, chords)
          }
          return true
        }
        const tree = executeClipperBooleanPolyTreeWasm(subjPaths, clipPaths, operation, subFill, clpFill)
        const paths: ClipperPath[] = []
        copyWasmTreeIntoPolyTree(tree, solution as ClosedNode, paths)
        if (chords.length > 0) {
          matchClipperChords(paths, chords)
        }
        return true
      }

      const clipper = new ClipperLib.Clipper()
      clipper.StrictlySimple = strictlySimple
      for (let i = 0; i < bufferedCalls.length; i += 1) {
        const call = bufferedCalls[i]
        clipper.AddPaths(call.paths, call.type, call.closed)
      }
      const result = clipper.Execute(operation, solution, subFill, clpFill)
      if (result && chords.length > 0) {
        if (Array.isArray(solution)) {
          matchClipperChords(solution as ClipperPath[], chords)
        } else {
          const paths: ClipperPath[] = []
          treePaths(solution as ClosedNode, paths)
          matchClipperChords(paths, chords)
        }
      }
      return result
    },
  }
  return adapter as unknown as InstanceType<typeof ClipperLib.Clipper>
}

// The bundled ClipperOffset emits raw offset points before a boolean cleanup.
// Observe those primitives on this instance so we can record actual round
// joins, plus exact analytic shifts of chords that already have curve proof.
interface OffsetSampling {
  m_srcPoly: ClipperPath
  m_destPoly: ClipperPath
  m_normals: IntPoint[]
  m_delta: number
  OffsetPoint(j: number, k: number, joinType: number): number
  DoRound(j: number, k: number): void
}

function roundInt(value: number): number {
  return value < 0 ? -Math.round(-value) : Math.round(value)
}

function shifted(point: IntPoint, normal: IntPoint, delta: number): IntPoint {
  return { X: roundInt(point.X + delta * normal.X), Y: roundInt(point.Y + delta * normal.Y) }
}

function mitered(point: IntPoint, incoming: IntPoint, outgoing: IntPoint, delta: number): IntPoint | undefined {
  const denom = 1 + incoming.X * outgoing.X + incoming.Y * outgoing.Y
  if (denom < 0.5) return undefined
  return shifted(point, { X: incoming.X + outgoing.X, Y: incoming.Y + outgoing.Y }, delta / denom)
}

function offsetCurveChords(source: ClipperPath, normals: IntPoint[], delta: number, chords: IntChord[]): void {
  for (let i = 0; i < source.length; i++) {
    const j = (i + 1) % source.length
    const from = source[i], to = source[j]
    const center = chordCenter(from, to)
    if (!center) continue
    const normal = normals[i]
    const radial = (from.X - center.x) * normal.X + (from.Y - center.y) * normal.Y
    if (radial * (radial + delta) <= 0) continue // the offset crosses the curve centre
    const offsetFrom = shifted(from, normal, delta)
    const offsetLine = { point: offsetFrom, normal }
    chords.push({ from: offsetFrom, to: shifted(to, normal, delta), center, offsetLine })
    const miterFrom = mitered(from, normals[(i + source.length - 1) % source.length], normal, delta)
    const miterTo = mitered(to, normal, normals[j], delta)
    if (miterFrom && miterTo) chords.push({ from: miterFrom, to: miterTo, center, offsetLine })
  }
}

interface CleanedOffsetSource {
  rawPath: ClipperPath
  points: ClipperPath
  normals: IntPoint[]
  lowestY: number
  lowestX: number
  signedArea: number
}

function stripDuplicateOffsetVertices(path: ClipperPath): ClipperPath {
  if (path.length === 0) return []
  const cleaned: ClipperPath = [path[0]]
  for (let i = 1; i < path.length; i += 1) {
    const prev = cleaned[cleaned.length - 1]
    const cur = path[i]
    if (cur.X !== prev.X || cur.Y !== prev.Y) {
      cleaned.push(cur)
    }
  }
  while (cleaned.length > 1) {
    const first = cleaned[0]
    const last = cleaned[cleaned.length - 1]
    if (last.X === first.X && last.Y === first.Y) {
      cleaned.pop()
    } else {
      break
    }
  }
  return cleaned
}

function buildOffsetNormals(cleaned: ClipperPath): IntPoint[] {
  const len = cleaned.length
  const normals: IntPoint[] = new Array(len)
  for (let i = 0; i < len; i += 1) {
    const p1 = cleaned[i]
    const p2 = cleaned[(i + 1) % len]
    if (p1.X === p2.X && p1.Y === p2.Y) {
      normals[i] = { X: 0, Y: 0 }
    } else {
      const dx = p2.X - p1.X
      const dy = p2.Y - p1.Y
      const inv = 1 / Math.hypot(dx, dy)
      normals[i] = { X: dy * inv, Y: -dx * inv }
    }
  }
  return normals
}

function signedPolygonArea(path: ClipperPath): number {
  const n = path.length
  if (n < 3) return 0
  let sum = 0
  for (let i = 0, j = n - 1; i < n; j = i, i += 1) {
    sum += (path[j].Y + path[i].Y) * (path[j].X - path[i].X)
  }
  return sum * 0.5
}

function analyzeOffsetSources(paths: readonly ClipperPath[]): {
  sources: CleanedOffsetSource[]
  isReversed: boolean
} {
  const sources: CleanedOffsetSource[] = []
  let bestY = -Infinity
  let bestX = Infinity
  let lowestNegArea = false

  for (let p = 0; p < paths.length; p += 1) {
    const cleaned = stripDuplicateOffsetVertices(paths[p])
    if (cleaned.length < 3) continue
    const normals = buildOffsetNormals(cleaned)
    let lowestY = -Infinity
    let lowestX = Infinity
    for (let i = 0; i < cleaned.length; i += 1) {
      const pt = cleaned[i]
      if (pt.Y > lowestY || (pt.Y === lowestY && pt.X < lowestX)) {
        lowestY = pt.Y
        lowestX = pt.X
      }
    }
    const area = signedPolygonArea(cleaned)
    if (area !== 0 && (lowestY > bestY || (lowestY === bestY && lowestX < bestX))) {
      bestY = lowestY
      bestX = lowestX
      lowestNegArea = area < 0
    }
    sources.push({ rawPath: paths[p], points: cleaned, normals, lowestY, lowestX, signedArea: area })
  }

  return { sources, isReversed: lowestNegArea }
}

function collectCleanedOffsetChords(
  rawPath: ClipperPath,
  cleaned: ClipperPath,
  normals: IntPoint[],
  effectiveDelta: number,
  shiftedChords: IntChord[],
): void {
  // Re-establish chords across the stripped closing seam (toClipperPath attaches
  // the last chord onto (path[n-2], path[n-1]) where path[n-1] duplicates path[0]).
  if (rawPath.length === cleaned.length + 1) {
    const seamCenter = chordCenter(rawPath[rawPath.length - 2], rawPath[rawPath.length - 1])
    if (seamCenter) {
      markCurveChord(cleaned[cleaned.length - 1], cleaned[0], seamCenter)
    }
  }
  offsetCurveChords(cleaned, normals, effectiveDelta, shiftedChords)
}

interface CornerArcCandidate {
  vertex: IntPoint
  startVecX: number
  startVecY: number
  endVecX: number
  endVecY: number
  turnSign: number
  semicircle: boolean
}

function attachGeometricRoundJoinChords(
  solution: ClipperPath[],
  sources: readonly CleanedOffsetSource[],
  effectiveDelta: number,
  arcTolerance: number,
): void {
  const absDelta = Math.abs(effectiveDelta)
  if (!(absDelta > 0) || sources.length === 0 || solution.length === 0) return

  const roundTol = Math.max(2, Math.ceil(arcTolerance) + 2)
  const minR = Math.max(0, absDelta - roundTol)
  const maxR = absDelta + roundTol
  const cellSize = Math.max(Math.ceil(maxR), 1)
  const cellKey = (cx: number, cy: number): number => Math.imul(cx, 73856093) ^ Math.imul(cy, 19349663)

  const buckets = new Map<number, CornerArcCandidate[]>()
  let candidateCount = 0

  for (let s = 0; s < sources.length; s += 1) {
    const { points, normals } = sources[s]
    const n = points.length
    for (let j = 0, k = n - 1; j < n; k = j, j += 1) {
      const v = points[j]
      const nPrev = normals[k]
      const nCurr = normals[j]
      // Matches Clipper2 ClipperOffset::OffsetPoint sin_a / cos_a convention
      const sinA = nCurr.Y * nPrev.X - nPrev.Y * nCurr.X
      const cosA = nCurr.X * nPrev.X + nCurr.Y * nPrev.Y
      if (cosA > 0.999) continue
      if (cosA > -0.999 && sinA * effectiveDelta < 0) continue

      const startVecX = nPrev.X * effectiveDelta
      const startVecY = nPrev.Y * effectiveDelta
      const endVecX = nCurr.X * effectiveDelta
      const endVecY = nCurr.Y * effectiveDelta
      const crossSE = startVecX * endVecY - startVecY * endVecX
      const turnSign = crossSE >= 0 ? 1 : -1
      const semicircle = cosA <= -0.999
      const candidate: CornerArcCandidate = {
        vertex: v,
        startVecX,
        startVecY,
        endVecX,
        endVecY,
        turnSign,
        semicircle,
      }
      const key = cellKey(Math.floor(v.X / cellSize), Math.floor(v.Y / cellSize))
      const bucket = buckets.get(key)
      if (bucket) bucket.push(candidate)
      else buckets.set(key, [candidate])
      candidateCount += 1
    }
  }

  if (candidateCount === 0) return

  const sectorSlack = absDelta * roundTol

  for (let p = 0; p < solution.length; p += 1) {
    const path = solution[p]
    const len = path.length
    if (len < 3) continue
    for (let i = 0; i < len; i += 1) {
      const from = path[i]
      const to = path[(i + 1) % len]
      // Exclude edges already proven as shifted input curve chords (or duplicate edges).
      if (chordCenter(from, to) !== undefined) continue

      const midX = (from.X + to.X) * 0.5
      const midY = (from.Y + to.Y) * 0.5
      const cx = Math.floor(from.X / cellSize)
      const cy = Math.floor(from.Y / cellSize)

      let best: CornerArcCandidate | undefined
      let bestErr = Infinity
      let ambiguous = false

      for (let gx = cx - 1; gx <= cx + 1; gx += 1) {
        for (let gy = cy - 1; gy <= cy + 1; gy += 1) {
          const bucket = buckets.get(cellKey(gx, gy))
          if (!bucket) continue
          for (let b = 0; b < bucket.length; b += 1) {
            const c = bucket[b]
            const vx = c.vertex.X
            const vy = c.vertex.Y

            const ax = from.X - vx
            const ay = from.Y - vy
            const distA = Math.hypot(ax, ay)
            if (distA < minR || distA > maxR) continue

            const bx = to.X - vx
            const by = to.Y - vy
            const distB = Math.hypot(bx, by)
            if (distB < minR || distB > maxR) continue

            const mx = midX - vx
            const my = midY - vy
            const distM = Math.hypot(mx, my)
            if (distM < minR || distM > maxR) continue

            if (!c.semicircle) {
              const crossSA = c.startVecX * ay - c.startVecY * ax
              const crossAE = ax * c.endVecY - ay * c.endVecX
              if (c.turnSign * crossSA < -sectorSlack || c.turnSign * crossAE < -sectorSlack) continue

              const crossSB = c.startVecX * by - c.startVecY * bx
              const crossBE = bx * c.endVecY - by * c.endVecX
              if (c.turnSign * crossSB < -sectorSlack || c.turnSign * crossBE < -sectorSlack) continue
            }

            const err = Math.max(
              Math.abs(distA - absDelta),
              Math.abs(distB - absDelta),
              Math.abs(distM - absDelta),
            )
            if (err < bestErr - 1e-9) {
              best = c
              bestErr = err
              ambiguous = false
            } else if (
              Math.abs(err - bestErr) <= 1e-9
              && best
              && (best.vertex.X !== vx || best.vertex.Y !== vy)
            ) {
              ambiguous = true
            }
          }
        }
      }

      if (best && !ambiguous) {
        markCurveChord(from, to, { x: best.vertex.X, y: best.vertex.Y })
      }
    }
  }
}

function hasAnyCurveChords(paths: readonly ClipperPath[]): boolean {
  for (let p = 0; p < paths.length; p += 1) {
    const path = paths[p]
    for (let i = 0; i < path.length; i += 1) {
      if (outgoing.has(path[i])) return true
    }
  }
  return false
}

export function offsetPathsWithCurves(
  paths: ClipperPath[],
  delta: number,
  joinType: number,
  arcTolerance?: number,
  options?: CurveClipperOptions,
): ClipperPath[] {
  if (paths.length === 0) return []
  if (options?.useClipper2Wasm === true && isClipper2WasmReady()) {
    const effectiveArcTol = arcTolerance !== undefined ? arcTolerance : 0.25
    const solution = executeClipperOffsetWasm(
      paths,
      delta,
      joinType,
      ClipperLib.EndType.etClosedPolygon,
      2.0,
      effectiveArcTol,
    )
    if (solution.length === 0) return solution
    const anySourceChords = hasAnyCurveChords(paths)
    if (delta === 0) {
      if (anySourceChords) matchClipperChords(solution, clipperChords(paths))
      return solution
    }
    if (!anySourceChords && joinType !== ClipperLib.JoinType.jtRound) {
      return solution
    }
    const { sources, isReversed } = analyzeOffsetSources(paths)
    const effectiveDelta = isReversed ? -delta : delta
    if (anySourceChords) {
      const shiftedChords: IntChord[] = []
      for (let i = 0; i < sources.length; i += 1) {
        collectCleanedOffsetChords(sources[i].rawPath, sources[i].points, sources[i].normals, effectiveDelta, shiftedChords)
      }
      matchClipperChords(solution, shiftedChords, 32)
    }
    if (joinType === ClipperLib.JoinType.jtRound) {
      attachGeometricRoundJoinChords(solution, sources, effectiveDelta, effectiveArcTol)
    }
    return solution
  }

  const offset = new ClipperLib.ClipperOffset()
  if (arcTolerance !== undefined) offset.ArcTolerance = arcTolerance
  const roundChords: IntChord[] = []
  const shiftedChords: IntChord[] = []
  const sampler = offset as unknown as Partial<OffsetSampling>
  const { OffsetPoint: offsetPoint, DoRound: doRound } = sampler
  if (typeof offsetPoint === 'function') {
    let previousPath: ClipperPath | undefined
    sampler.OffsetPoint = function (this: OffsetSampling, j, k, type) {
      if (this.m_srcPoly !== previousPath) {
        previousPath = this.m_srcPoly
        offsetCurveChords(this.m_srcPoly, this.m_normals, this.m_delta, shiftedChords)
      }
      return offsetPoint.call(this, j, k, type)
    }
  }
  if (joinType === ClipperLib.JoinType.jtRound && typeof doRound === 'function') {
    sampler.DoRound = function (this: OffsetSampling, j, k) {
      const start = this.m_destPoly.length
      const vertex = this.m_srcPoly[j]
      doRound.call(this, j, k)
      const center = { x: vertex.X, y: vertex.Y }
      for (let i = start + 1; i < this.m_destPoly.length; i++) {
        roundChords.push({ from: this.m_destPoly[i - 1], to: this.m_destPoly[i], center })
      }
    }
  }
  offset.AddPaths(paths, joinType, ClipperLib.EndType.etClosedPolygon)
  const solution = new ClipperLib.Paths()
  offset.Execute(solution, delta)
  // A zero offset still runs Clipper's cleanup, but emits no shifted spans.
  if (delta === 0) matchClipperChords(solution, clipperChords(paths))
  matchClipperChords(solution, roundChords)
  // Intersecting rounded lines at a shallow angle amplifies grid error
  // along the chord. At 5°, two grid units can move a vertex by about 23.
  // The matcher also requires both output points on the shifted source line.
  matchClipperChords(solution, shiftedChords, 32)
  return solution
}
