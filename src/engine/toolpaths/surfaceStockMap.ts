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

import { bowlTraySurfaceOffset } from '../../bowlTrayGeometry'
import { pointRoundoverSurfaceOffset } from '../../pointRoundoverGeometry'
import { resolveFeatureInstances } from '../../store/helpers/resolveFeatures'
import { taperedBallSurfaceOffset } from '../../taperedBallGeometry'
import { getFeatureGeometryBounds } from '../../text'
import type { Operation, Project } from '../../types/project'
import { operationChainPrefix } from '../operations/operationChains'
import { setupForOperation } from '../setupOrientation'
import type { HeightMap } from './finishSurfaceParallel'
import type { ComputeJob, ComputeKernelInstance } from '../computePool/protocol'
import {
  SURFACE_KERNEL_IDS,
  runSurfaceKernelBatch,
  type SurfaceComputePoolProvider,
} from './surfaceParallelKernels'
import { splitFeatureTargets } from './regions'
import { buildHeightBlockPyramid, getCachedCircularRowChords } from './surfacePyramid'
import type { NormalizedTool, ToolpathMove } from './types'

/**
 * 2.5D/3D in-process stock height field aligned with the finish surface height map.
 *
 * Tracks the remaining material top Z after stock top initialization and any
 * preceding surface-clearing or surface-finishing passes using each cutter's
 * swept lower envelope.
 */
export interface SurfaceInProcessStockMap {
  readonly width: number
  readonly height: number
  readonly minX: number
  readonly minY: number
  readonly cellSize: number
  readonly stockZ: Float32Array
  sampleStockZ(x: number, y: number): number
}

export interface SurfaceStockSourcePass {
  readonly tool: NormalizedTool
  readonly moves: readonly ToolpathMove[]
}

export interface CreateSurfaceStockMapOptions {
  readonly width: number
  readonly height: number
  readonly minX: number
  readonly minY: number
  readonly cellSize: number
  readonly initialStockZ: number
}

export interface BuildSurfaceStockMapOptions {
  readonly heightMap: HeightMap
  readonly initialStockZ: number
  readonly passes: readonly SurfaceStockSourcePass[]
  readonly stockFloorZ?: number
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value))
}

function cellRange(min: number, max: number, origin: number, cellSize: number, count: number): [number, number] {
  const start = clamp(Math.floor((min - origin) / cellSize), 0, count - 1)
  const end = clamp(Math.floor((max - origin) / cellSize), 0, count - 1)
  return [Math.min(start, end), Math.max(start, end)]
}

function vBitInverseSlope(vBitAngle: number | null): number {
  const includedAngle = Math.max(1, Math.min(179, vBitAngle ?? 60))
  const halfAngleRadians = (includedAngle * Math.PI) / 360
  const slope = Math.tan(halfAngleRadians)
  return slope > 1e-9 ? 1 / slope : 0
}

function isMaterialRemovingMove(move: ToolpathMove): boolean {
  return move.kind === 'cut' || move.kind === 'plunge' || move.kind === 'lead_in' || move.kind === 'lead_out'
}

export function createSurfaceStockMap(options: CreateSurfaceStockMapOptions): SurfaceInProcessStockMap {
  const width = Math.max(1, Math.floor(options.width))
  const height = Math.max(1, Math.floor(options.height))
  const minX = options.minX
  const minY = options.minY
  const cellSize = options.cellSize
  const stockZ = new Float32Array(width * height)
  stockZ.fill(options.initialStockZ)

  const sampleStockZ = (x: number, y: number): number => {
    const gx = clamp((x - minX) / cellSize - 0.5, 0, width - 1)
    const gy = clamp((y - minY) / cellSize - 0.5, 0, height - 1)
    const c0 = Math.floor(gx)
    const r0 = Math.floor(gy)
    const c1 = Math.min(width - 1, c0 + 1)
    const r1 = Math.min(height - 1, r0 + 1)
    const tx = gx - c0
    const ty = gy - r0
    const z00 = stockZ[r0 * width + c0]
    const z10 = stockZ[r0 * width + c1]
    const z01 = stockZ[r1 * width + c0]
    const z11 = stockZ[r1 * width + c1]
    return (z00 * (1 - tx) + z10 * tx) * (1 - ty) + (z01 * (1 - tx) + z11 * tx) * ty
  }

  return {
    width,
    height,
    minX,
    minY,
    cellSize,
    stockZ,
    sampleStockZ,
  }
}

export function applyToolpathToSurfaceStockMap(
  map: SurfaceInProcessStockMap,
  tool: NormalizedTool,
  moves: readonly ToolpathMove[],
  stockFloorZ = Number.NEGATIVE_INFINITY,
): void {
  const toolRadius = tool.radius
  if (!(toolRadius > 0) || !Number.isFinite(toolRadius) || moves.length === 0) return

  const { width, height, minX: originX, minY: originY, cellSize, stockZ } = map
  const radiusWithTolerance = toolRadius + 1e-9
  const radiusSqWithTolerance = radiusWithTolerance * radiusWithTolerance
  const toolRadiusSq = toolRadius * toolRadius

  const isBall = tool.type === 'ball_endmill'
  const isVBit = tool.type === 'v_bit'
  const isPointRoundover = tool.type === 'point_roundover'
  const bowlTray = tool.bowlTray
  const taperedBall = tool.type === 'tapered_ball_endmill' ? tool.taperedBall ?? undefined : undefined
  const isTaperedBall = taperedBall !== undefined
  const vBitInvSlope = isVBit ? vBitInverseSlope(tool.vBitAngle) : 0

  const tbTipRadius = taperedBall?.tipRadius ?? 0
  const tbTipRadiusSq = tbTipRadius * tbTipRadius
  const tbTanRadiusSq = taperedBall ? taperedBall.tanRadius * taperedBall.tanRadius : 0
  const tbCotBeta = taperedBall?.cotBeta ?? 0
  const tbCotBetaSq = tbCotBeta * tbCotBeta
  const tbCheckShank = taperedBall ? taperedBall.fluteTopRadius < taperedBall.outerRadius - 1e-12 : false

  // Build 4x4 block-max pyramid when scanning multi-move passes with footprints
  // wide enough to benefit from block pruning (>= 5 cells radius) over finite stockZ.
  let usePyramid = moves.length >= 4 && width * height >= 64 && toolRadius >= cellSize * 5
  if (usePyramid) {
    for (let i = 0; i < stockZ.length; i += 1) {
      if (!Number.isFinite(stockZ[i])) {
        usePyramid = false
        break
      }
    }
  }
  const pyramid = usePyramid ? buildHeightBlockPyramid(stockZ, width, height) : null
  const bCols = pyramid?.cols ?? 0
  const blockMax = pyramid?.maxZ ?? null
  const stationaryChords = pyramid !== null ? getCachedCircularRowChords(radiusWithTolerance, cellSize) : null

  const recomputeBlockMax = (br: number, bc: number): void => {
    if (blockMax === null) return
    const r0 = br << 2
    const r1 = r0 + 4 < height ? r0 + 4 : height
    const c0 = bc << 2
    const c1 = c0 + 4 < width ? c0 + 4 : width
    let maxVal = Number.NEGATIVE_INFINITY
    for (let r = r0; r < r1; r += 1) {
      const off = r * width
      for (let c = c0; c < c1; c += 1) {
        const z = stockZ[off + c]
        if (z > maxVal) maxVal = z
      }
    }
    blockMax[br * bCols + bc] = maxVal
  }

  for (let moveIndex = 0; moveIndex < moves.length; moveIndex += 1) {
    const move = moves[moveIndex]
    if (!isMaterialRemovingMove(move)) continue

    const minX = Math.min(move.from.x, move.to.x) - toolRadius
    const maxX = Math.max(move.from.x, move.to.x) + toolRadius
    const minY = Math.min(move.from.y, move.to.y) - toolRadius
    const maxY = Math.max(move.from.y, move.to.y) + toolRadius
    if (maxX < originX || minX > originX + width * cellSize || maxY < originY || minY > originY + height * cellSize) {
      continue
    }

    const [colStart, colEnd] = cellRange(minX, maxX, originX, cellSize, width)
    const [rowStart, rowEnd] = cellRange(minY, maxY, originY, cellSize, height)

    const x0 = move.from.x
    const y0 = move.from.y
    const z0 = move.from.z
    const segDx = move.to.x - x0
    const segDy = move.to.y - y0
    const segDz = move.to.z - z0
    const segLengthSq = segDx * segDx + segDy * segDy
    const xyStationary = segLengthSq <= 1e-12
    const invSegLengthSq = xyStationary ? 0 : 1 / segLengthSq
    const stationaryZ = Math.min(move.from.z, move.to.z)
    const minMoveZRounded = Math.fround(Math.max(stockFloorZ, stationaryZ))

    const isSloped = !xyStationary && !isPointRoundover && bowlTray === undefined && Math.abs(segDz) > 1e-12

    if (isSloped) {
      const segLength = Math.sqrt(segLengthSq)
      const invSegLength = 1 / segLength
      const slopeM = segDz * invSegLength
      const ballOnePlusM2 = isBall ? 1 + slopeM * slopeM : 0
      const ballSqrt1PlusM2 = isBall ? Math.sqrt(ballOnePlusM2) : 0
      const ballSlopeFactor = isBall ? slopeM / ballSqrt1PlusM2 : 0
      const ballSlopeFactorSq = ballSlopeFactor * ballSlopeFactor
      const vBitSteep = isVBit && Math.abs(slopeM) >= vBitInvSlope
      const vBitSlopeFactor = isVBit && !vBitSteep
        ? slopeM / Math.sqrt(Math.max(1e-18, vBitInvSlope * vBitInvSlope - slopeM * slopeM))
        : 0
      const tbSteep = isTaperedBall && Math.abs(slopeM) >= tbCotBeta
      const tbSphereSlopeFactor = isTaperedBall ? slopeM / Math.sqrt(1 + slopeM * slopeM) : 0
      const tbConeSlopeFactor = isTaperedBall && !tbSteep
        ? slopeM / Math.sqrt(Math.max(1e-18, tbCotBetaSq - slopeM * slopeM))
        : 0

      const stepU = cellSize * segDx * invSegLength
      const stepC = cellSize * segDy * invSegLength

      if (blockMax !== null) {
        const ux = segDx * invSegLength
        const uy = segDy * invSegLength
        const nx = -uy
        const ny = ux
        const absUx = ux >= 0 ? ux : -ux
        const absUy = uy >= 0 ? uy : -uy
        const absNx = nx >= 0 ? nx : -nx
        const absNy = ny >= 0 ? ny : -ny
        const br0 = rowStart >> 2
        const br1 = rowEnd >> 2
        const bc0 = colStart >> 2
        const bc1 = colEnd >> 2

        for (let br = br0; br <= br1; br += 1) {
          const rStart = (br << 2) > rowStart ? (br << 2) : rowStart
          const rEnd = (br << 2) + 3 < rowEnd ? (br << 2) + 3 : rowEnd
          const yLo = originY + (rStart + 0.5) * cellSize
          const yHi = originY + (rEnd + 0.5) * cellSize
          const byC = 0.5 * (yLo + yHi)
          const hy = 0.5 * (yHi - yLo)
          const bOff = br * bCols

          for (let bc = bc0; bc <= bc1; bc += 1) {
            const bm = blockMax[bOff + bc]
            if (minMoveZRounded >= bm) continue

            const cStart = (bc << 2) > colStart ? (bc << 2) : colStart
            const cEnd = (bc << 2) + 3 < colEnd ? (bc << 2) + 3 : colEnd
            const xLo = originX + (cStart + 0.5) * cellSize
            const xHi = originX + (cEnd + 0.5) * cellSize
            const bxC = 0.5 * (xLo + xHi)
            const hx = 0.5 * (xHi - xLo)

            const relBx = bxC - x0
            const relBy = byC - y0
            const cCenter = Math.abs(relBx * nx + relBy * ny)
            const cHalf = hx * absNx + hy * absNy
            const dPerpMin = cCenter > cHalf ? cCenter - cHalf : 0
            if (dPerpMin > radiusWithTolerance + 1e-9) continue

            const uCenter = relBx * ux + relBy * uy
            const uHalf = hx * absUx + hy * absUy
            const duMin = uCenter + uHalf < 0
              ? -(uCenter + uHalf)
              : uCenter - uHalf > segLength
                ? uCenter - uHalf - segLength
                : 0
            const dSegBoxMinSq = dPerpMin * dPerpMin + duMin * duMin
            if (dSegBoxMinSq > radiusSqWithTolerance + 1e-9) continue

            const uReach = segDz > 0
              ? Math.max(0, uCenter - uHalf - toolRadius)
              : Math.min(segLength, uCenter + uHalf + toolRadius)
            let blockMinCutZ = z0 + slopeM * uReach - 1e-9
            if (isBall || isVBit || (isTaperedBall && taperedBall)) {
              const dMin = Math.max(0, Math.sqrt(dSegBoxMinSq) - 1e-9)
              if (isBall) {
                const cSq = Math.min(toolRadiusSq, dMin * dMin)
                blockMinCutZ += toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - cSq))
              } else if (isVBit) {
                blockMinCutZ += dMin * vBitInvSlope
              } else if (taperedBall) {
                blockMinCutZ += taperedBallSurfaceOffset(taperedBall, Math.min(toolRadius, dMin))
              }
            }
            const blockMinZ = Math.fround(Math.max(stockFloorZ, blockMinCutZ))
            if (blockMinZ >= bm) continue

            const firstRelX = originX + (cStart + 0.5) * cellSize - x0
            let touchedMax = false
            for (let row = rStart; row <= rEnd; row += 1) {
              const y = originY + (row + 0.5) * cellSize
              const relY = y - y0
              const uRow0 = (firstRelX * segDx + relY * segDy) * invSegLength
              const cRow0 = (firstRelX * segDy - relY * segDx) * invSegLength
              const rowBase = row * width

              for (let col = cStart; col <= cEnd; col += 1) {
                const idx = rowBase + col
                const curTopZ = stockZ[idx]
                if (minMoveZRounded >= curTopZ) continue

                const k = col - cStart
                const c = cRow0 + k * stepC
                const cSq = c * c
                if (cSq > radiusSqWithTolerance) continue

                const u = uRow0 + k * stepU
                let distanceSq: number
                if (u < 0) {
                  distanceSq = u * u + cSq
                } else if (u > segLength) {
                  const uEnd = u - segLength
                  distanceSq = uEnd * uEnd + cSq
                } else {
                  distanceSq = cSq
                }
                if (distanceSq > radiusSqWithTolerance) continue

                const rSecSq = Math.max(0, toolRadiusSq - cSq)
                let cutZ: number

                if (isBall) {
                  const atStart = segDz > 0
                    ? (u <= 0 || u * u <= ballSlopeFactorSq * rSecSq)
                    : (u <= 0 && (rSecSq <= 0 || u * u >= ballSlopeFactorSq * rSecSq))
                  if (atStart) {
                    const sweptDistSq = u <= 0 ? Math.min(toolRadiusSq, distanceSq) : Math.min(toolRadiusSq, u * u + cSq)
                    cutZ = z0 + toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - sweptDistSq))
                  } else {
                    const uEnd = u - segLength
                    const atEnd = segDz > 0
                      ? (uEnd >= 0 && (rSecSq <= 0 || uEnd * uEnd >= ballSlopeFactorSq * rSecSq))
                      : (uEnd >= 0 || uEnd * uEnd <= ballSlopeFactorSq * rSecSq)
                    if (atEnd) {
                      const sweptDistSq = uEnd >= 0 ? Math.min(toolRadiusSq, distanceSq) : Math.min(toolRadiusSq, uEnd * uEnd + cSq)
                      cutZ = z0 + segDz + toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - sweptDistSq))
                    } else {
                      const rSec = Math.sqrt(rSecSq)
                      cutZ = z0 + slopeM * u + toolRadius - rSec * ballSqrt1PlusM2
                    }
                  }
                } else if (isVBit) {
                  const rSec = Math.sqrt(rSecSq)
                  const tLo = clamp((u - rSec) * invSegLength, 0, 1)
                  const tHi = clamp((u + rSec) * invSegLength, tLo, 1)
                  let tStar: number
                  if (vBitSteep) {
                    tStar = segDz > 0 ? tLo : tHi
                  } else {
                    const sStar = clamp(vBitSlopeFactor * Math.abs(c), -rSec, rSec)
                    tStar = clamp((u - sStar) * invSegLength, tLo, tHi)
                  }
                  const du = u - segLength * tStar
                  const sweptDistSq = Math.min(toolRadiusSq, du * du + cSq)
                  cutZ = z0 + segDz * tStar + Math.sqrt(sweptDistSq) * vBitInvSlope
                } else if (isTaperedBall && taperedBall) {
                  const rSec = Math.sqrt(rSecSq)
                  const tLo = clamp((u - rSec) * invSegLength, 0, 1)
                  const tHi = clamp((u + rSec) * invSegLength, tLo, 1)
                  let tStar: number
                  if (tbSteep) {
                    tStar = segDz > 0 ? tLo : tHi
                  } else {
                    const sStarRaw = cSq * tbCotBetaSq <= tbTanRadiusSq * (tbCotBetaSq - slopeM * slopeM)
                      ? tbSphereSlopeFactor * Math.sqrt(Math.max(0, tbTipRadiusSq - cSq))
                      : tbConeSlopeFactor * Math.abs(c)
                    const sStar = clamp(sStarRaw, -rSec, rSec)
                    tStar = clamp((u - sStar) * invSegLength, tLo, tHi)
                  }
                  const evalAtT = (t: number): number => {
                    const du = u - segLength * t
                    const d = Math.min(toolRadius, Math.sqrt(du * du + cSq))
                    return z0 + segDz * t + taperedBallSurfaceOffset(taperedBall, d)
                  }
                  cutZ = evalAtT(tStar)
                  if (tbCheckShank) {
                    cutZ = Math.min(cutZ, evalAtT(tLo), evalAtT(tHi))
                  }
                } else {
                  const rSec = Math.sqrt(rSecSq)
                  const tStar = clamp((segDz > 0 ? u - rSec : u + rSec) * invSegLength, 0, 1)
                  cutZ = z0 + segDz * tStar
                }

                const nextZ = Math.fround(Math.max(stockFloorZ, cutZ))
                if (nextZ < curTopZ) {
                  if (curTopZ >= bm) touchedMax = true
                  stockZ[idx] = nextZ
                }
              }
            }
            if (touchedMax) recomputeBlockMax(br, bc)
          }
        }
        continue
      }

      const firstRelX = originX + (colStart + 0.5) * cellSize - x0

      for (let row = rowStart; row <= rowEnd; row += 1) {
        const y = originY + (row + 0.5) * cellSize
        const relY = y - y0
        const uRow0 = (firstRelX * segDx + relY * segDy) * invSegLength
        const cRow0 = (firstRelX * segDy - relY * segDx) * invSegLength
        const rowBase = row * width

        for (let col = colStart; col <= colEnd; col += 1) {
          const idx = rowBase + col
          const curTopZ = stockZ[idx]
          if (minMoveZRounded >= curTopZ) continue

          const k = col - colStart
          const c = cRow0 + k * stepC
          const cSq = c * c
          if (cSq > radiusSqWithTolerance) continue

          const u = uRow0 + k * stepU
          let distanceSq: number
          if (u < 0) {
            distanceSq = u * u + cSq
          } else if (u > segLength) {
            const uEnd = u - segLength
            distanceSq = uEnd * uEnd + cSq
          } else {
            distanceSq = cSq
          }
          if (distanceSq > radiusSqWithTolerance) continue

          const rSecSq = Math.max(0, toolRadiusSq - cSq)
          let cutZ: number

          if (isBall) {
            const atStart = segDz > 0
              ? (u <= 0 || u * u <= ballSlopeFactorSq * rSecSq)
              : (u <= 0 && (rSecSq <= 0 || u * u >= ballSlopeFactorSq * rSecSq))
            if (atStart) {
              const sweptDistSq = u <= 0 ? Math.min(toolRadiusSq, distanceSq) : Math.min(toolRadiusSq, u * u + cSq)
              cutZ = z0 + toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - sweptDistSq))
            } else {
              const uEnd = u - segLength
              const atEnd = segDz > 0
                ? (uEnd >= 0 && (rSecSq <= 0 || uEnd * uEnd >= ballSlopeFactorSq * rSecSq))
                : (uEnd >= 0 || uEnd * uEnd <= ballSlopeFactorSq * rSecSq)
              if (atEnd) {
                const sweptDistSq = uEnd >= 0 ? Math.min(toolRadiusSq, distanceSq) : Math.min(toolRadiusSq, uEnd * uEnd + cSq)
                cutZ = z0 + segDz + toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - sweptDistSq))
              } else {
                const rSec = Math.sqrt(rSecSq)
                cutZ = z0 + slopeM * u + toolRadius - rSec * ballSqrt1PlusM2
              }
            }
          } else if (isVBit) {
            const rSec = Math.sqrt(rSecSq)
            const tLo = clamp((u - rSec) * invSegLength, 0, 1)
            const tHi = clamp((u + rSec) * invSegLength, tLo, 1)
            let tStar: number
            if (vBitSteep) {
              tStar = segDz > 0 ? tLo : tHi
            } else {
              const sStar = clamp(vBitSlopeFactor * Math.abs(c), -rSec, rSec)
              tStar = clamp((u - sStar) * invSegLength, tLo, tHi)
            }
            const du = u - segLength * tStar
            const sweptDistSq = Math.min(toolRadiusSq, du * du + cSq)
            cutZ = z0 + segDz * tStar + Math.sqrt(sweptDistSq) * vBitInvSlope
          } else if (isTaperedBall && taperedBall) {
            const rSec = Math.sqrt(rSecSq)
            const tLo = clamp((u - rSec) * invSegLength, 0, 1)
            const tHi = clamp((u + rSec) * invSegLength, tLo, 1)
            let tStar: number
            if (tbSteep) {
              tStar = segDz > 0 ? tLo : tHi
            } else {
              const sStarRaw = cSq * tbCotBetaSq <= tbTanRadiusSq * (tbCotBetaSq - slopeM * slopeM)
                ? tbSphereSlopeFactor * Math.sqrt(Math.max(0, tbTipRadiusSq - cSq))
                : tbConeSlopeFactor * Math.abs(c)
              const sStar = clamp(sStarRaw, -rSec, rSec)
              tStar = clamp((u - sStar) * invSegLength, tLo, tHi)
            }
            const evalAtT = (t: number): number => {
              const du = u - segLength * t
              const d = Math.min(toolRadius, Math.sqrt(du * du + cSq))
              return z0 + segDz * t + taperedBallSurfaceOffset(taperedBall, d)
            }
            cutZ = evalAtT(tStar)
            if (tbCheckShank) {
              cutZ = Math.min(cutZ, evalAtT(tLo), evalAtT(tHi))
            }
          } else {
            const rSec = Math.sqrt(rSecSq)
            const tStar = clamp((segDz > 0 ? u - rSec : u + rSec) * invSegLength, 0, 1)
            cutZ = z0 + segDz * tStar
          }

          const nextZ = Math.fround(Math.max(stockFloorZ, cutZ))
          if (nextZ < curTopZ) {
            stockZ[idx] = nextZ
          }
        }
      }
      continue
    }

    if (blockMax !== null) {
      const br0 = rowStart >> 2
      const br1 = rowEnd >> 2
      const bc0 = colStart >> 2
      const bc1 = colEnd >> 2

      if (xyStationary && stationaryChords !== null) {
        const qCol = Math.floor((x0 - originX) / cellSize)
        const qRow = Math.floor((y0 - originY) / cellSize)
        for (let br = br0; br <= br1; br += 1) {
          const rStart = (br << 2) > rowStart ? (br << 2) : rowStart
          const rEnd = (br << 2) + 3 < rowEnd ? (br << 2) + 3 : rowEnd
          const minDr = qRow < rStart ? rStart - qRow : qRow > rEnd ? qRow - rEnd : 0
          const maxDc = minDr < stationaryChords.length ? stationaryChords[minDr] : -1
          if (maxDc < 0) continue
          const bcStart = (qCol - maxDc) >> 2 > bc0 ? (qCol - maxDc) >> 2 : bc0
          const bcEnd = (qCol + maxDc) >> 2 < bc1 ? (qCol + maxDc) >> 2 : bc1
          if (bcStart > bcEnd) continue

          const yLo = originY + (rStart + 0.5) * cellSize
          const yHi = originY + (rEnd + 0.5) * cellSize
          const dyMin = y0 < yLo ? yLo - y0 : y0 > yHi ? y0 - yHi : 0
          const dyMinSq = dyMin * dyMin
          const bOff = br * bCols

          for (let bc = bcStart; bc <= bcEnd; bc += 1) {
            const bm = blockMax[bOff + bc]
            if (minMoveZRounded >= bm) continue

            const cStart = (bc << 2) > colStart ? (bc << 2) : colStart
            const cEnd = (bc << 2) + 3 < colEnd ? (bc << 2) + 3 : colEnd
            const xLo = originX + (cStart + 0.5) * cellSize
            const xHi = originX + (cEnd + 0.5) * cellSize
            const dxMin = x0 < xLo ? xLo - x0 : x0 > xHi ? x0 - xHi : 0
            const dMinSq = dxMin * dxMin + dyMinSq
            if (dMinSq > radiusSqWithTolerance + 1e-9) continue

            if (isBall || isVBit || (isTaperedBall && taperedBall)) {
              const dMin = Math.max(0, Math.sqrt(dMinSq) - 1e-9)
              let minOffset = 0
              if (isBall) {
                const cSq = Math.min(toolRadiusSq, dMin * dMin)
                minOffset = toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - cSq))
              } else if (isVBit) {
                minOffset = dMin * vBitInvSlope
              } else if (taperedBall) {
                minOffset = taperedBallSurfaceOffset(taperedBall, Math.min(toolRadius, dMin))
              }
              if (Math.fround(Math.max(stockFloorZ, stationaryZ + minOffset - 1e-9)) >= bm) continue
            }

            let touchedMax = false
            for (let row = rStart; row <= rEnd; row += 1) {
              const dr = row >= qRow ? row - qRow : qRow - row
              const dcMax = dr < stationaryChords.length ? stationaryChords[dr] : -1
              if (dcMax < 0) continue
              const ncLo = qCol - dcMax > cStart ? qCol - dcMax : cStart
              const ncHi = qCol + dcMax < cEnd ? qCol + dcMax : cEnd
              if (ncLo > ncHi) continue

              const relY = originY + (row + 0.5) * cellSize - y0
              const relYSq = relY * relY
              const rowBase = row * width

              for (let col = ncLo; col <= ncHi; col += 1) {
                const idx = rowBase + col
                const curTopZ = stockZ[idx]
                if (minMoveZRounded >= curTopZ) continue
                const relX = originX + (col + 0.5) * cellSize - x0
                const distanceSq = relX * relX + relYSq
                if (distanceSq > radiusSqWithTolerance) continue

                let cutZ: number
                if (isBall) {
                  const clampedSq = Math.min(toolRadiusSq, distanceSq)
                  cutZ = stationaryZ + toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - clampedSq))
                } else if (isVBit) {
                  cutZ = stationaryZ + Math.sqrt(distanceSq) * vBitInvSlope
                } else if (bowlTray) {
                  cutZ = stationaryZ + bowlTraySurfaceOffset(bowlTray, Math.sqrt(distanceSq))
                } else if (isTaperedBall && taperedBall) {
                  cutZ = stationaryZ + taperedBallSurfaceOffset(taperedBall, Math.min(toolRadius, Math.sqrt(distanceSq)))
                } else if (isPointRoundover) {
                  cutZ = stationaryZ + pointRoundoverSurfaceOffset(toolRadius, Math.sqrt(distanceSq))
                } else {
                  cutZ = stationaryZ
                }

                const nextZ = Math.fround(Math.max(stockFloorZ, cutZ))
                if (nextZ < curTopZ) {
                  if (curTopZ >= bm) touchedMax = true
                  stockZ[idx] = nextZ
                }
              }
            }
            if (touchedMax) recomputeBlockMax(br, bc)
          }
        }
        continue
      }

      const segLength = Math.sqrt(segLengthSq)
      const invSegLength = 1 / segLength
      const ux = segDx * invSegLength
      const uy = segDy * invSegLength
      const nx = -uy
      const ny = ux
      const absUx = ux >= 0 ? ux : -ux
      const absUy = uy >= 0 ? uy : -uy
      const absNx = nx >= 0 ? nx : -nx
      const absNy = ny >= 0 ? ny : -ny

      for (let br = br0; br <= br1; br += 1) {
        const rStart = (br << 2) > rowStart ? (br << 2) : rowStart
        const rEnd = (br << 2) + 3 < rowEnd ? (br << 2) + 3 : rowEnd
        const yLo = originY + (rStart + 0.5) * cellSize
        const yHi = originY + (rEnd + 0.5) * cellSize
        const byC = 0.5 * (yLo + yHi)
        const hy = 0.5 * (yHi - yLo)
        const bOff = br * bCols

        for (let bc = bc0; bc <= bc1; bc += 1) {
          const bm = blockMax[bOff + bc]
          if (minMoveZRounded >= bm) continue

          const cStart = (bc << 2) > colStart ? (bc << 2) : colStart
          const cEnd = (bc << 2) + 3 < colEnd ? (bc << 2) + 3 : colEnd
          const xLo = originX + (cStart + 0.5) * cellSize
          const xHi = originX + (cEnd + 0.5) * cellSize
          const bxC = 0.5 * (xLo + xHi)
          const hx = 0.5 * (xHi - xLo)

          const relBx = bxC - x0
          const relBy = byC - y0
          const cCenter = Math.abs(relBx * nx + relBy * ny)
          const cHalf = hx * absNx + hy * absNy
          const dPerpMin = cCenter > cHalf ? cCenter - cHalf : 0
          if (dPerpMin > radiusWithTolerance + 1e-9) continue

          const uCenter = relBx * ux + relBy * uy
          const uHalf = hx * absUx + hy * absUy
          const duMin = uCenter + uHalf < 0
            ? -(uCenter + uHalf)
            : uCenter - uHalf > segLength
              ? uCenter - uHalf - segLength
              : 0
          const dSegBoxMinSq = dPerpMin * dPerpMin + duMin * duMin
          if (dSegBoxMinSq > radiusSqWithTolerance + 1e-9) continue

          if (isBall || isVBit || (isTaperedBall && taperedBall)) {
            const dMin = Math.max(0, Math.sqrt(dSegBoxMinSq) - 1e-9)
            let minOffset = 0
            if (isBall) {
              const cSq = Math.min(toolRadiusSq, dMin * dMin)
              minOffset = toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - cSq))
            } else if (isVBit) {
              minOffset = dMin * vBitInvSlope
            } else if (taperedBall) {
              minOffset = taperedBallSurfaceOffset(taperedBall, Math.min(toolRadius, dMin))
            }
            if (Math.fround(Math.max(stockFloorZ, stationaryZ + minOffset - 1e-9)) >= bm) continue
          }

          let touchedMax = false
          for (let row = rStart; row <= rEnd; row += 1) {
            const y = originY + (row + 0.5) * cellSize
            const relY = y - y0
            const relYSegDy = relY * segDy
            const rowBase = row * width

            for (let col = cStart; col <= cEnd; col += 1) {
              const idx = rowBase + col
              const curTopZ = stockZ[idx]
              if (minMoveZRounded >= curTopZ) continue

              const x = originX + (col + 0.5) * cellSize
              const relX = x - x0
              const t = clamp((relX * segDx + relYSegDy) * invSegLengthSq, 0, 1)
              const ddx = relX - segDx * t
              const ddy = relY - segDy * t
              const distanceSq = ddx * ddx + ddy * ddy
              if (distanceSq > radiusSqWithTolerance) continue

              const toolCenterZ = z0 + segDz * t
              let cutZ: number
              if (isBall) {
                const clampedSq = Math.min(toolRadiusSq, distanceSq)
                cutZ = toolCenterZ + toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - clampedSq))
              } else if (isVBit) {
                cutZ = toolCenterZ + Math.sqrt(distanceSq) * vBitInvSlope
              } else if (bowlTray) {
                cutZ = toolCenterZ + bowlTraySurfaceOffset(bowlTray, Math.sqrt(distanceSq))
              } else if (isTaperedBall && taperedBall) {
                cutZ = toolCenterZ + taperedBallSurfaceOffset(taperedBall, Math.min(toolRadius, Math.sqrt(distanceSq)))
              } else if (isPointRoundover) {
                cutZ = toolCenterZ + pointRoundoverSurfaceOffset(toolRadius, Math.sqrt(distanceSq))
              } else {
                cutZ = toolCenterZ
              }

              const nextZ = Math.fround(Math.max(stockFloorZ, cutZ))
              if (nextZ < curTopZ) {
                if (curTopZ >= bm) touchedMax = true
                stockZ[idx] = nextZ
              }
            }
          }
          if (touchedMax) recomputeBlockMax(br, bc)
        }
      }
      continue
    }

    for (let row = rowStart; row <= rowEnd; row += 1) {
      const y = originY + (row + 0.5) * cellSize
      const relY = y - y0
      const relYSegDy = relY * segDy
      const rowBase = row * width

      for (let col = colStart; col <= colEnd; col += 1) {
        const idx = rowBase + col
        const curTopZ = stockZ[idx]
        if (minMoveZRounded >= curTopZ) continue

        const x = originX + (col + 0.5) * cellSize
        const relX = x - x0

        let t = 0
        if (!xyStationary) {
          t = clamp((relX * segDx + relYSegDy) * invSegLengthSq, 0, 1)
        }
        const ddx = relX - segDx * t
        const ddy = relY - segDy * t
        const distanceSq = ddx * ddx + ddy * ddy
        if (distanceSq > radiusSqWithTolerance) continue

        const toolCenterZ = xyStationary ? stationaryZ : z0 + segDz * t
        let cutZ: number
        if (isBall) {
          const clampedSq = Math.min(toolRadiusSq, distanceSq)
          cutZ = toolCenterZ + toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - clampedSq))
        } else if (isVBit) {
          cutZ = toolCenterZ + Math.sqrt(distanceSq) * vBitInvSlope
        } else if (bowlTray) {
          cutZ = toolCenterZ + bowlTraySurfaceOffset(bowlTray, Math.sqrt(distanceSq))
        } else if (isTaperedBall && taperedBall) {
          cutZ = toolCenterZ + taperedBallSurfaceOffset(taperedBall, Math.min(toolRadius, Math.sqrt(distanceSq)))
        } else if (isPointRoundover) {
          cutZ = toolCenterZ + pointRoundoverSurfaceOffset(toolRadius, Math.sqrt(distanceSq))
        } else {
          cutZ = toolCenterZ
        }

        const nextZ = Math.fround(Math.max(stockFloorZ, cutZ))
        if (nextZ < curTopZ) {
          stockZ[idx] = nextZ
        }
      }
    }
  }
}

export interface BuildSurfaceStockMapAsyncOptions extends BuildSurfaceStockMapOptions {
  readonly surfaceBatchPool?: SurfaceComputePoolProvider
  readonly contextKey?: string
  readonly signal?: AbortSignal
}

export interface StockMapBandSetup {
  readonly width: number
  readonly fullHeight: number
  readonly originX: number
  readonly originY: number
  readonly cellSize: number
  readonly initialStockZ: number
  readonly stockFloorZ: number
  readonly tools: readonly NormalizedTool[]
}

export interface StockMapBandPassCoords {
  readonly passIndex: number
  readonly coords: Float64Array
}

export interface StockMapBandJob {
  readonly rowStart: number
  readonly rowEnd: number
  readonly passCoords: readonly StockMapBandPassCoords[]
}

export interface StockMapBandResult {
  readonly rowStart: number
  readonly stockZ: Float32Array
}

function applyToolpathCoordsToSurfaceStockBand(
  width: number,
  bandHeight: number,
  fullHeight: number,
  rowOffset: number,
  originX: number,
  originY: number,
  cellSize: number,
  stockZ: Float32Array,
  tool: NormalizedTool,
  coords: Float64Array,
  stockFloorZ: number,
): void {
  const toolRadius = tool.radius
  const moveCount = Math.floor(coords.length / 6)
  if (!(toolRadius > 0) || !Number.isFinite(toolRadius) || moveCount === 0 || bandHeight <= 0) return

  const radiusWithTolerance = toolRadius + 1e-9
  const radiusSqWithTolerance = radiusWithTolerance * radiusWithTolerance
  const toolRadiusSq = toolRadius * toolRadius

  const isBall = tool.type === 'ball_endmill'
  const isVBit = tool.type === 'v_bit'
  const isPointRoundover = tool.type === 'point_roundover'
  const bowlTray = tool.bowlTray
  const taperedBall = tool.type === 'tapered_ball_endmill' ? tool.taperedBall ?? undefined : undefined
  const isTaperedBall = taperedBall !== undefined
  const vBitInvSlope = isVBit ? vBitInverseSlope(tool.vBitAngle) : 0

  const tbTipRadius = taperedBall?.tipRadius ?? 0
  const tbTipRadiusSq = tbTipRadius * tbTipRadius
  const tbTanRadiusSq = taperedBall ? taperedBall.tanRadius * taperedBall.tanRadius : 0
  const tbCotBeta = taperedBall?.cotBeta ?? 0
  const tbCotBetaSq = tbCotBeta * tbCotBeta
  const tbCheckShank = taperedBall ? taperedBall.fluteTopRadius < taperedBall.outerRadius - 1e-12 : false

  let usePyramid = moveCount >= 4 && width * bandHeight >= 64 && toolRadius >= cellSize * 5
  if (usePyramid) {
    for (let i = 0; i < stockZ.length; i += 1) {
      if (!Number.isFinite(stockZ[i])) {
        usePyramid = false
        break
      }
    }
  }
  const pyramid = usePyramid ? buildHeightBlockPyramid(stockZ, width, bandHeight) : null
  const bCols = pyramid?.cols ?? 0
  const blockMax = pyramid?.maxZ ?? null
  const stationaryChords = pyramid !== null ? getCachedCircularRowChords(radiusWithTolerance, cellSize) : null

  const recomputeBlockMax = (br: number, bc: number): void => {
    if (blockMax === null) return
    const r0 = br << 2
    const r1 = r0 + 4 < bandHeight ? r0 + 4 : bandHeight
    const c0 = bc << 2
    const c1 = c0 + 4 < width ? c0 + 4 : width
    let maxVal = Number.NEGATIVE_INFINITY
    for (let r = r0; r < r1; r += 1) {
      const off = r * width
      for (let c = c0; c < c1; c += 1) {
        const z = stockZ[off + c]
        if (z > maxVal) maxVal = z
      }
    }
    blockMax[br * bCols + bc] = maxVal
  }

  for (let moveIndex = 0; moveIndex < moveCount; moveIndex += 1) {
    const off = moveIndex * 6
    const x0 = coords[off]
    const y0 = coords[off + 1]
    const z0 = coords[off + 2]
    const x1 = coords[off + 3]
    const y1 = coords[off + 4]
    const z1 = coords[off + 5]

    const minX = (x0 < x1 ? x0 : x1) - toolRadius
    const maxX = (x0 > x1 ? x0 : x1) + toolRadius
    const minY = (y0 < y1 ? y0 : y1) - toolRadius
    const maxY = (y0 > y1 ? y0 : y1) + toolRadius
    if (maxX < originX || minX > originX + width * cellSize || maxY < originY || minY > originY + fullHeight * cellSize) {
      continue
    }

    const [colStart, colEnd] = cellRange(minX, maxX, originX, cellSize, width)
    const [globalRowStart, globalRowEnd] = cellRange(minY, maxY, originY, cellSize, fullHeight)
    const rowStart = Math.max(0, globalRowStart - rowOffset)
    const rowEnd = Math.min(bandHeight - 1, globalRowEnd - rowOffset)
    if (rowStart > rowEnd) continue

    const segDx = x1 - x0
    const segDy = y1 - y0
    const segDz = z1 - z0
    const segLengthSq = segDx * segDx + segDy * segDy
    const xyStationary = segLengthSq <= 1e-12
    const invSegLengthSq = xyStationary ? 0 : 1 / segLengthSq
    const stationaryZ = z0 < z1 ? z0 : z1
    const minMoveZRounded = Math.fround(Math.max(stockFloorZ, stationaryZ))
    const isSloped = !xyStationary && !isPointRoundover && bowlTray === undefined && Math.abs(segDz) > 1e-12

    if (isSloped) {
      const segLength = Math.sqrt(segLengthSq)
      const invSegLength = 1 / segLength
      const slopeM = segDz * invSegLength
      const ballOnePlusM2 = isBall ? 1 + slopeM * slopeM : 0
      const ballSqrt1PlusM2 = isBall ? Math.sqrt(ballOnePlusM2) : 0
      const ballSlopeFactor = isBall ? slopeM / ballSqrt1PlusM2 : 0
      const ballSlopeFactorSq = ballSlopeFactor * ballSlopeFactor
      const vBitSteep = isVBit && Math.abs(slopeM) >= vBitInvSlope
      const vBitSlopeFactor = isVBit && !vBitSteep
        ? slopeM / Math.sqrt(Math.max(1e-18, vBitInvSlope * vBitInvSlope - slopeM * slopeM))
        : 0
      const tbSteep = isTaperedBall && Math.abs(slopeM) >= tbCotBeta
      const tbSphereSlopeFactor = isTaperedBall ? slopeM / Math.sqrt(1 + slopeM * slopeM) : 0
      const tbConeSlopeFactor = isTaperedBall && !tbSteep
        ? slopeM / Math.sqrt(Math.max(1e-18, tbCotBetaSq - slopeM * slopeM))
        : 0

      const stepU = cellSize * segDx * invSegLength
      const stepC = cellSize * segDy * invSegLength

      if (blockMax !== null) {
        const ux = segDx * invSegLength
        const uy = segDy * invSegLength
        const nx = -uy
        const ny = ux
        const absUx = ux >= 0 ? ux : -ux
        const absUy = uy >= 0 ? uy : -uy
        const absNx = nx >= 0 ? nx : -nx
        const absNy = ny >= 0 ? ny : -ny
        const br0 = rowStart >> 2
        const br1 = rowEnd >> 2
        const bc0 = colStart >> 2
        const bc1 = colEnd >> 2

        for (let br = br0; br <= br1; br += 1) {
          const rStart = (br << 2) > rowStart ? (br << 2) : rowStart
          const rEnd = (br << 2) + 3 < rowEnd ? (br << 2) + 3 : rowEnd
          const yLo = originY + (rowOffset + rStart + 0.5) * cellSize
          const yHi = originY + (rowOffset + rEnd + 0.5) * cellSize
          const byC = 0.5 * (yLo + yHi)
          const hy = 0.5 * (yHi - yLo)
          const bOff = br * bCols

          for (let bc = bc0; bc <= bc1; bc += 1) {
            const bm = blockMax[bOff + bc]
            if (minMoveZRounded >= bm) continue

            const cStart = (bc << 2) > colStart ? (bc << 2) : colStart
            const cEnd = (bc << 2) + 3 < colEnd ? (bc << 2) + 3 : colEnd
            const xLo = originX + (cStart + 0.5) * cellSize
            const xHi = originX + (cEnd + 0.5) * cellSize
            const bxC = 0.5 * (xLo + xHi)
            const hx = 0.5 * (xHi - xLo)

            const relBx = bxC - x0
            const relBy = byC - y0
            const cCenter = Math.abs(relBx * nx + relBy * ny)
            const cHalf = hx * absNx + hy * absNy
            const dPerpMin = cCenter > cHalf ? cCenter - cHalf : 0
            if (dPerpMin > radiusWithTolerance + 1e-9) continue

            const uCenter = relBx * ux + relBy * uy
            const uHalf = hx * absUx + hy * absUy
            const duMin = uCenter + uHalf < 0
              ? -(uCenter + uHalf)
              : uCenter - uHalf > segLength
                ? uCenter - uHalf - segLength
                : 0
            const dSegBoxMinSq = dPerpMin * dPerpMin + duMin * duMin
            if (dSegBoxMinSq > radiusSqWithTolerance + 1e-9) continue

            const uReach = segDz > 0
              ? Math.max(0, uCenter - uHalf - toolRadius)
              : Math.min(segLength, uCenter + uHalf + toolRadius)
            let blockMinCutZ = z0 + slopeM * uReach - 1e-9
            if (isBall || isVBit || (isTaperedBall && taperedBall)) {
              const dMin = Math.max(0, Math.sqrt(dSegBoxMinSq) - 1e-9)
              if (isBall) {
                const cSq = Math.min(toolRadiusSq, dMin * dMin)
                blockMinCutZ += toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - cSq))
              } else if (isVBit) {
                blockMinCutZ += dMin * vBitInvSlope
              } else if (taperedBall) {
                blockMinCutZ += taperedBallSurfaceOffset(taperedBall, Math.min(toolRadius, dMin))
              }
            }
            const blockMinZ = Math.fround(Math.max(stockFloorZ, blockMinCutZ))
            if (blockMinZ >= bm) continue

            const firstRelX = originX + (cStart + 0.5) * cellSize - x0
            let touchedMax = false
            for (let row = rStart; row <= rEnd; row += 1) {
              const y = originY + (rowOffset + row + 0.5) * cellSize
              const relY = y - y0
              const uRow0 = (firstRelX * segDx + relY * segDy) * invSegLength
              const cRow0 = (firstRelX * segDy - relY * segDx) * invSegLength
              const rowBase = row * width

              for (let col = cStart; col <= cEnd; col += 1) {
                const idx = rowBase + col
                const curTopZ = stockZ[idx]
                if (minMoveZRounded >= curTopZ) continue

                const k = col - cStart
                const c = cRow0 + k * stepC
                const cSq = c * c
                if (cSq > radiusSqWithTolerance) continue

                const u = uRow0 + k * stepU
                let distanceSq: number
                if (u < 0) {
                  distanceSq = u * u + cSq
                } else if (u > segLength) {
                  const uEnd = u - segLength
                  distanceSq = uEnd * uEnd + cSq
                } else {
                  distanceSq = cSq
                }
                if (distanceSq > radiusSqWithTolerance) continue

                const rSecSq = Math.max(0, toolRadiusSq - cSq)
                let cutZ: number

                if (isBall) {
                  const atStart = segDz > 0
                    ? (u <= 0 || u * u <= ballSlopeFactorSq * rSecSq)
                    : (u <= 0 && (rSecSq <= 0 || u * u >= ballSlopeFactorSq * rSecSq))
                  if (atStart) {
                    const sweptDistSq = u <= 0 ? Math.min(toolRadiusSq, distanceSq) : Math.min(toolRadiusSq, u * u + cSq)
                    cutZ = z0 + toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - sweptDistSq))
                  } else {
                    const uEnd = u - segLength
                    const atEnd = segDz > 0
                      ? (uEnd >= 0 && (rSecSq <= 0 || uEnd * uEnd >= ballSlopeFactorSq * rSecSq))
                      : (uEnd >= 0 || uEnd * uEnd <= ballSlopeFactorSq * rSecSq)
                    if (atEnd) {
                      const sweptDistSq = uEnd >= 0 ? Math.min(toolRadiusSq, distanceSq) : Math.min(toolRadiusSq, uEnd * uEnd + cSq)
                      cutZ = z0 + segDz + toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - sweptDistSq))
                    } else {
                      const rSec = Math.sqrt(rSecSq)
                      cutZ = z0 + slopeM * u + toolRadius - rSec * ballSqrt1PlusM2
                    }
                  }
                } else if (isVBit) {
                  const rSec = Math.sqrt(rSecSq)
                  const tLo = clamp((u - rSec) * invSegLength, 0, 1)
                  const tHi = clamp((u + rSec) * invSegLength, tLo, 1)
                  let tStar: number
                  if (vBitSteep) {
                    tStar = segDz > 0 ? tLo : tHi
                  } else {
                    const sStar = clamp(vBitSlopeFactor * Math.abs(c), -rSec, rSec)
                    tStar = clamp((u - sStar) * invSegLength, tLo, tHi)
                  }
                  const du = u - segLength * tStar
                  const sweptDistSq = Math.min(toolRadiusSq, du * du + cSq)
                  cutZ = z0 + segDz * tStar + Math.sqrt(sweptDistSq) * vBitInvSlope
                } else if (isTaperedBall && taperedBall) {
                  const rSec = Math.sqrt(rSecSq)
                  const tLo = clamp((u - rSec) * invSegLength, 0, 1)
                  const tHi = clamp((u + rSec) * invSegLength, tLo, 1)
                  let tStar: number
                  if (tbSteep) {
                    tStar = segDz > 0 ? tLo : tHi
                  } else {
                    const sStarRaw = cSq * tbCotBetaSq <= tbTanRadiusSq * (tbCotBetaSq - slopeM * slopeM)
                      ? tbSphereSlopeFactor * Math.sqrt(Math.max(0, tbTipRadiusSq - cSq))
                      : tbConeSlopeFactor * Math.abs(c)
                    const sStar = clamp(sStarRaw, -rSec, rSec)
                    tStar = clamp((u - sStar) * invSegLength, tLo, tHi)
                  }
                  const evalAtT = (t: number): number => {
                    const du = u - segLength * t
                    const d = Math.min(toolRadius, Math.sqrt(du * du + cSq))
                    return z0 + segDz * t + taperedBallSurfaceOffset(taperedBall, d)
                  }
                  cutZ = evalAtT(tStar)
                  if (tbCheckShank) {
                    cutZ = Math.min(cutZ, evalAtT(tLo), evalAtT(tHi))
                  }
                } else {
                  const rSec = Math.sqrt(rSecSq)
                  const tStar = clamp((segDz > 0 ? u - rSec : u + rSec) * invSegLength, 0, 1)
                  cutZ = z0 + segDz * tStar
                }

                const nextZ = Math.fround(Math.max(stockFloorZ, cutZ))
                if (nextZ < curTopZ) {
                  if (curTopZ >= bm) touchedMax = true
                  stockZ[idx] = nextZ
                }
              }
            }
            if (touchedMax) recomputeBlockMax(br, bc)
          }
        }
        continue
      }

      const firstRelX = originX + (colStart + 0.5) * cellSize - x0
      for (let row = rowStart; row <= rowEnd; row += 1) {
        const y = originY + (rowOffset + row + 0.5) * cellSize
        const relY = y - y0
        const uRow0 = (firstRelX * segDx + relY * segDy) * invSegLength
        const cRow0 = (firstRelX * segDy - relY * segDx) * invSegLength
        const rowBase = row * width

        for (let col = colStart; col <= colEnd; col += 1) {
          const idx = rowBase + col
          const curTopZ = stockZ[idx]
          if (minMoveZRounded >= curTopZ) continue

          const k = col - colStart
          const c = cRow0 + k * stepC
          const cSq = c * c
          if (cSq > radiusSqWithTolerance) continue

          const u = uRow0 + k * stepU
          let distanceSq: number
          if (u < 0) {
            distanceSq = u * u + cSq
          } else if (u > segLength) {
            const uEnd = u - segLength
            distanceSq = uEnd * uEnd + cSq
          } else {
            distanceSq = cSq
          }
          if (distanceSq > radiusSqWithTolerance) continue

          const rSecSq = Math.max(0, toolRadiusSq - cSq)
          let cutZ: number

          if (isBall) {
            const atStart = segDz > 0
              ? (u <= 0 || u * u <= ballSlopeFactorSq * rSecSq)
              : (u <= 0 && (rSecSq <= 0 || u * u >= ballSlopeFactorSq * rSecSq))
            if (atStart) {
              const sweptDistSq = u <= 0 ? Math.min(toolRadiusSq, distanceSq) : Math.min(toolRadiusSq, u * u + cSq)
              cutZ = z0 + toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - sweptDistSq))
            } else {
              const uEnd = u - segLength
              const atEnd = segDz > 0
                ? (uEnd >= 0 && (rSecSq <= 0 || uEnd * uEnd >= ballSlopeFactorSq * rSecSq))
                : (uEnd >= 0 || uEnd * uEnd <= ballSlopeFactorSq * rSecSq)
              if (atEnd) {
                const sweptDistSq = uEnd >= 0 ? Math.min(toolRadiusSq, distanceSq) : Math.min(toolRadiusSq, uEnd * uEnd + cSq)
                cutZ = z0 + segDz + toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - sweptDistSq))
              } else {
                const rSec = Math.sqrt(rSecSq)
                cutZ = z0 + slopeM * u + toolRadius - rSec * ballSqrt1PlusM2
              }
            }
          } else if (isVBit) {
            const rSec = Math.sqrt(rSecSq)
            const tLo = clamp((u - rSec) * invSegLength, 0, 1)
            const tHi = clamp((u + rSec) * invSegLength, tLo, 1)
            let tStar: number
            if (vBitSteep) {
              tStar = segDz > 0 ? tLo : tHi
            } else {
              const sStar = clamp(vBitSlopeFactor * Math.abs(c), -rSec, rSec)
              tStar = clamp((u - sStar) * invSegLength, tLo, tHi)
            }
            const du = u - segLength * tStar
            const sweptDistSq = Math.min(toolRadiusSq, du * du + cSq)
            cutZ = z0 + segDz * tStar + Math.sqrt(sweptDistSq) * vBitInvSlope
          } else if (isTaperedBall && taperedBall) {
            const rSec = Math.sqrt(rSecSq)
            const tLo = clamp((u - rSec) * invSegLength, 0, 1)
            const tHi = clamp((u + rSec) * invSegLength, tLo, 1)
            let tStar: number
            if (tbSteep) {
              tStar = segDz > 0 ? tLo : tHi
            } else {
              const sStarRaw = cSq * tbCotBetaSq <= tbTanRadiusSq * (tbCotBetaSq - slopeM * slopeM)
                ? tbSphereSlopeFactor * Math.sqrt(Math.max(0, tbTipRadiusSq - cSq))
                : tbConeSlopeFactor * Math.abs(c)
              const sStar = clamp(sStarRaw, -rSec, rSec)
              tStar = clamp((u - sStar) * invSegLength, tLo, tHi)
            }
            const evalAtT = (t: number): number => {
              const du = u - segLength * t
              const d = Math.min(toolRadius, Math.sqrt(du * du + cSq))
              return z0 + segDz * t + taperedBallSurfaceOffset(taperedBall, d)
            }
            cutZ = evalAtT(tStar)
            if (tbCheckShank) {
              cutZ = Math.min(cutZ, evalAtT(tLo), evalAtT(tHi))
            }
          } else {
            const rSec = Math.sqrt(rSecSq)
            const tStar = clamp((segDz > 0 ? u - rSec : u + rSec) * invSegLength, 0, 1)
            cutZ = z0 + segDz * tStar
          }

          const nextZ = Math.fround(Math.max(stockFloorZ, cutZ))
          if (nextZ < curTopZ) {
            stockZ[idx] = nextZ
          }
        }
      }
      continue
    }

    if (blockMax !== null) {
      const br0 = rowStart >> 2
      const br1 = rowEnd >> 2
      const bc0 = colStart >> 2
      const bc1 = colEnd >> 2

      if (xyStationary && stationaryChords !== null) {
        const qCol = Math.floor((x0 - originX) / cellSize)
        const qRow = Math.floor((y0 - originY) / cellSize) - rowOffset
        for (let br = br0; br <= br1; br += 1) {
          const rStart = (br << 2) > rowStart ? (br << 2) : rowStart
          const rEnd = (br << 2) + 3 < rowEnd ? (br << 2) + 3 : rowEnd
          const minDr = qRow < rStart ? rStart - qRow : qRow > rEnd ? qRow - rEnd : 0
          const maxDc = minDr < stationaryChords.length ? stationaryChords[minDr] : -1
          if (maxDc < 0) continue
          const bcStart = (qCol - maxDc) >> 2 > bc0 ? (qCol - maxDc) >> 2 : bc0
          const bcEnd = (qCol + maxDc) >> 2 < bc1 ? (qCol + maxDc) >> 2 : bc1
          if (bcStart > bcEnd) continue

          const yLo = originY + (rowOffset + rStart + 0.5) * cellSize
          const yHi = originY + (rowOffset + rEnd + 0.5) * cellSize
          const dyMin = y0 < yLo ? yLo - y0 : y0 > yHi ? y0 - yHi : 0
          const dyMinSq = dyMin * dyMin
          const bOff = br * bCols

          for (let bc = bcStart; bc <= bcEnd; bc += 1) {
            const bm = blockMax[bOff + bc]
            if (minMoveZRounded >= bm) continue

            const cStart = (bc << 2) > colStart ? (bc << 2) : colStart
            const cEnd = (bc << 2) + 3 < colEnd ? (bc << 2) + 3 : colEnd
            const xLo = originX + (cStart + 0.5) * cellSize
            const xHi = originX + (cEnd + 0.5) * cellSize
            const dxMin = x0 < xLo ? xLo - x0 : x0 > xHi ? x0 - xHi : 0
            const dMinSq = dxMin * dxMin + dyMinSq
            if (dMinSq > radiusSqWithTolerance + 1e-9) continue

            if (isBall || isVBit || (isTaperedBall && taperedBall)) {
              const dMin = Math.max(0, Math.sqrt(dMinSq) - 1e-9)
              let minOffset = 0
              if (isBall) {
                const cSq = Math.min(toolRadiusSq, dMin * dMin)
                minOffset = toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - cSq))
              } else if (isVBit) {
                minOffset = dMin * vBitInvSlope
              } else if (taperedBall) {
                minOffset = taperedBallSurfaceOffset(taperedBall, Math.min(toolRadius, dMin))
              }
              if (Math.fround(Math.max(stockFloorZ, stationaryZ + minOffset - 1e-9)) >= bm) continue
            }

            let touchedMax = false
            for (let row = rStart; row <= rEnd; row += 1) {
              const dr = row >= qRow ? row - qRow : qRow - row
              const dcMax = dr < stationaryChords.length ? stationaryChords[dr] : -1
              if (dcMax < 0) continue
              const ncLo = qCol - dcMax > cStart ? qCol - dcMax : cStart
              const ncHi = qCol + dcMax < cEnd ? qCol + dcMax : cEnd
              if (ncLo > ncHi) continue

              const relY = originY + (rowOffset + row + 0.5) * cellSize - y0
              const relYSq = relY * relY
              const rowBase = row * width

              for (let col = ncLo; col <= ncHi; col += 1) {
                const idx = rowBase + col
                const curTopZ = stockZ[idx]
                if (minMoveZRounded >= curTopZ) continue
                const relX = originX + (col + 0.5) * cellSize - x0
                const distanceSq = relX * relX + relYSq
                if (distanceSq > radiusSqWithTolerance) continue

                let cutZ: number
                if (isBall) {
                  const clampedSq = Math.min(toolRadiusSq, distanceSq)
                  cutZ = stationaryZ + toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - clampedSq))
                } else if (isVBit) {
                  cutZ = stationaryZ + Math.sqrt(distanceSq) * vBitInvSlope
                } else if (bowlTray) {
                  cutZ = stationaryZ + bowlTraySurfaceOffset(bowlTray, Math.sqrt(distanceSq))
                } else if (isTaperedBall && taperedBall) {
                  cutZ = stationaryZ + taperedBallSurfaceOffset(taperedBall, Math.min(toolRadius, Math.sqrt(distanceSq)))
                } else if (isPointRoundover) {
                  cutZ = stationaryZ + pointRoundoverSurfaceOffset(toolRadius, Math.sqrt(distanceSq))
                } else {
                  cutZ = stationaryZ
                }

                const nextZ = Math.fround(Math.max(stockFloorZ, cutZ))
                if (nextZ < curTopZ) {
                  if (curTopZ >= bm) touchedMax = true
                  stockZ[idx] = nextZ
                }
              }
            }
            if (touchedMax) recomputeBlockMax(br, bc)
          }
        }
        continue
      }

      const segLength = Math.sqrt(segLengthSq)
      const invSegLength = 1 / segLength
      const ux = segDx * invSegLength
      const uy = segDy * invSegLength
      const nx = -uy
      const ny = ux
      const absUx = ux >= 0 ? ux : -ux
      const absUy = uy >= 0 ? uy : -uy
      const absNx = nx >= 0 ? nx : -nx
      const absNy = ny >= 0 ? ny : -ny

      for (let br = br0; br <= br1; br += 1) {
        const rStart = (br << 2) > rowStart ? (br << 2) : rowStart
        const rEnd = (br << 2) + 3 < rowEnd ? (br << 2) + 3 : rowEnd
        const yLo = originY + (rowOffset + rStart + 0.5) * cellSize
        const yHi = originY + (rowOffset + rEnd + 0.5) * cellSize
        const byC = 0.5 * (yLo + yHi)
        const hy = 0.5 * (yHi - yLo)
        const bOff = br * bCols

        for (let bc = bc0; bc <= bc1; bc += 1) {
          const bm = blockMax[bOff + bc]
          if (minMoveZRounded >= bm) continue

          const cStart = (bc << 2) > colStart ? (bc << 2) : colStart
          const cEnd = (bc << 2) + 3 < colEnd ? (bc << 2) + 3 : colEnd
          const xLo = originX + (cStart + 0.5) * cellSize
          const xHi = originX + (cEnd + 0.5) * cellSize
          const bxC = 0.5 * (xLo + xHi)
          const hx = 0.5 * (xHi - xLo)

          const relBx = bxC - x0
          const relBy = byC - y0
          const cCenter = Math.abs(relBx * nx + relBy * ny)
          const cHalf = hx * absNx + hy * absNy
          const dPerpMin = cCenter > cHalf ? cCenter - cHalf : 0
          if (dPerpMin > radiusWithTolerance + 1e-9) continue

          const uCenter = relBx * ux + relBy * uy
          const uHalf = hx * absUx + hy * absUy
          const duMin = uCenter + uHalf < 0
            ? -(uCenter + uHalf)
            : uCenter - uHalf > segLength
              ? uCenter - uHalf - segLength
              : 0
          const dSegBoxMinSq = dPerpMin * dPerpMin + duMin * duMin
          if (dSegBoxMinSq > radiusSqWithTolerance + 1e-9) continue

          if (isBall || isVBit || (isTaperedBall && taperedBall)) {
            const dMin = Math.max(0, Math.sqrt(dSegBoxMinSq) - 1e-9)
            let minOffset = 0
            if (isBall) {
              const cSq = Math.min(toolRadiusSq, dMin * dMin)
              minOffset = toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - cSq))
            } else if (isVBit) {
              minOffset = dMin * vBitInvSlope
            } else if (taperedBall) {
              minOffset = taperedBallSurfaceOffset(taperedBall, Math.min(toolRadius, dMin))
            }
            if (Math.fround(Math.max(stockFloorZ, stationaryZ + minOffset - 1e-9)) >= bm) continue
          }

          let touchedMax = false
          for (let row = rStart; row <= rEnd; row += 1) {
            const y = originY + (rowOffset + row + 0.5) * cellSize
            const relY = y - y0
            const relYSegDy = relY * segDy
            const rowBase = row * width

            for (let col = cStart; col <= cEnd; col += 1) {
              const idx = rowBase + col
              const curTopZ = stockZ[idx]
              if (minMoveZRounded >= curTopZ) continue

              const x = originX + (col + 0.5) * cellSize
              const relX = x - x0
              const t = clamp((relX * segDx + relYSegDy) * invSegLengthSq, 0, 1)
              const ddx = relX - segDx * t
              const ddy = relY - segDy * t
              const distanceSq = ddx * ddx + ddy * ddy
              if (distanceSq > radiusSqWithTolerance) continue

              const toolCenterZ = z0 + segDz * t
              let cutZ: number
              if (isBall) {
                const clampedSq = Math.min(toolRadiusSq, distanceSq)
                cutZ = toolCenterZ + toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - clampedSq))
              } else if (isVBit) {
                cutZ = toolCenterZ + Math.sqrt(distanceSq) * vBitInvSlope
              } else if (bowlTray) {
                cutZ = toolCenterZ + bowlTraySurfaceOffset(bowlTray, Math.sqrt(distanceSq))
              } else if (isTaperedBall && taperedBall) {
                cutZ = toolCenterZ + taperedBallSurfaceOffset(taperedBall, Math.min(toolRadius, Math.sqrt(distanceSq)))
              } else if (isPointRoundover) {
                cutZ = toolCenterZ + pointRoundoverSurfaceOffset(toolRadius, Math.sqrt(distanceSq))
              } else {
                cutZ = toolCenterZ
              }

              const nextZ = Math.fround(Math.max(stockFloorZ, cutZ))
              if (nextZ < curTopZ) {
                if (curTopZ >= bm) touchedMax = true
                stockZ[idx] = nextZ
              }
            }
          }
          if (touchedMax) recomputeBlockMax(br, bc)
        }
      }
      continue
    }

    for (let row = rowStart; row <= rowEnd; row += 1) {
      const y = originY + (rowOffset + row + 0.5) * cellSize
      const relY = y - y0
      const relYSegDy = relY * segDy
      const rowBase = row * width

      for (let col = colStart; col <= colEnd; col += 1) {
        const idx = rowBase + col
        const curTopZ = stockZ[idx]
        if (minMoveZRounded >= curTopZ) continue

        const x = originX + (col + 0.5) * cellSize
        const relX = x - x0

        let t = 0
        if (!xyStationary) {
          t = clamp((relX * segDx + relYSegDy) * invSegLengthSq, 0, 1)
        }
        const ddx = relX - segDx * t
        const ddy = relY - segDy * t
        const distanceSq = ddx * ddx + ddy * ddy
        if (distanceSq > radiusSqWithTolerance) continue

        const toolCenterZ = xyStationary ? stationaryZ : z0 + segDz * t
        let cutZ: number
        if (isBall) {
          const clampedSq = Math.min(toolRadiusSq, distanceSq)
          cutZ = toolCenterZ + toolRadius - Math.sqrt(Math.max(0, toolRadiusSq - clampedSq))
        } else if (isVBit) {
          cutZ = toolCenterZ + Math.sqrt(distanceSq) * vBitInvSlope
        } else if (bowlTray) {
          cutZ = toolCenterZ + bowlTraySurfaceOffset(bowlTray, Math.sqrt(distanceSq))
        } else if (isTaperedBall && taperedBall) {
          cutZ = toolCenterZ + taperedBallSurfaceOffset(taperedBall, Math.min(toolRadius, Math.sqrt(distanceSq)))
        } else if (isPointRoundover) {
          cutZ = toolCenterZ + pointRoundoverSurfaceOffset(toolRadius, Math.sqrt(distanceSq))
        } else {
          cutZ = toolCenterZ
        }

        const nextZ = Math.fround(Math.max(stockFloorZ, cutZ))
        if (nextZ < curTopZ) {
          stockZ[idx] = nextZ
        }
      }
    }
  }
}

export function createStockMapBandKernelInstance(
  setup: StockMapBandSetup,
): ComputeKernelInstance<StockMapBandJob, StockMapBandResult> {
  const { width, fullHeight, originX, originY, cellSize, initialStockZ, stockFloorZ, tools } = setup
  return {
    run(jobs: readonly ComputeJob<StockMapBandJob>[]) {
      return jobs.map((job) => {
        const { rowStart, rowEnd, passCoords } = job.payload
        const bandHeight = Math.max(0, rowEnd - rowStart + 1)
        const bandStockZ = new Float32Array(width * bandHeight)
        bandStockZ.fill(initialStockZ)
        for (let i = 0; i < passCoords.length; i += 1) {
          const entry = passCoords[i]
          const tool = tools[entry.passIndex]
          if (!tool) continue
          applyToolpathCoordsToSurfaceStockBand(
            width,
            bandHeight,
            fullHeight,
            rowStart,
            originX,
            originY,
            cellSize,
            bandStockZ,
            tool,
            entry.coords,
            stockFloorZ,
          )
        }
        return {
          jobIndex: job.jobIndex,
          payload: { rowStart, stockZ: bandStockZ },
        }
      })
    },
  }
}

export function buildSurfaceInProcessStockMap(options: BuildSurfaceStockMapOptions): SurfaceInProcessStockMap {
  const { heightMap, initialStockZ, passes, stockFloorZ = Number.NEGATIVE_INFINITY } = options
  const map = createSurfaceStockMap({
    width: heightMap.width,
    height: heightMap.height,
    minX: heightMap.originX,
    minY: heightMap.originY,
    cellSize: heightMap.cellSize,
    initialStockZ,
  })
  for (const pass of passes) {
    applyToolpathToSurfaceStockMap(map, pass.tool, pass.moves, stockFloorZ)
  }
  return map
}

export async function buildSurfaceInProcessStockMapAsync(
  options: BuildSurfaceStockMapAsyncOptions,
): Promise<SurfaceInProcessStockMap> {
  if (options.signal?.aborted) {
    const abortError = new Error('surface stock map build aborted')
    abortError.name = 'AbortError'
    throw abortError
  }
  const {
    heightMap,
    initialStockZ,
    passes,
    stockFloorZ = Number.NEGATIVE_INFINITY,
    surfaceBatchPool,
    contextKey,
    signal,
  } = options

  const width = Math.max(1, Math.floor(heightMap.width))
  const height = Math.max(1, Math.floor(heightMap.height))
  let totalMaterialMoves = 0
  for (const pass of passes) {
    if (!(pass.tool.radius > 0) || !Number.isFinite(pass.tool.radius)) continue
    for (let i = 0; i < pass.moves.length; i += 1) {
      if (isMaterialRemovingMove(pass.moves[i])) totalMaterialMoves += 1
    }
  }

  if (!surfaceBatchPool || totalMaterialMoves < 64 || width * height < 4096 || height < 16) {
    return buildSurfaceInProcessStockMap(options)
  }

  const targetBands = Math.min(24, Math.max(2, Math.floor(height / 16)))
  const rawRowsPerBand = Math.max(4, Math.ceil(height / targetBands))
  const rowsPerBand = ((rawRowsPerBand + 3) >> 2) << 2
  const bandBounds: Array<{ rowStart: number; rowEnd: number }> = []
  for (let rowStart = 0; rowStart < height; rowStart += rowsPerBand) {
    bandBounds.push({ rowStart, rowEnd: Math.min(height - 1, rowStart + rowsPerBand - 1) })
  }
  if (bandBounds.length < 2) {
    return buildSurfaceInProcessStockMap(options)
  }

  const originX = heightMap.originX
  const originY = heightMap.originY
  const cellSize = heightMap.cellSize
  const bandBuckets: number[][][] = bandBounds.map(() => passes.map(() => []))

  for (let passIndex = 0; passIndex < passes.length; passIndex += 1) {
    const pass = passes[passIndex]
    const toolRadius = pass.tool.radius
    if (!(toolRadius > 0) || !Number.isFinite(toolRadius) || pass.moves.length === 0) continue
    for (let moveIndex = 0; moveIndex < pass.moves.length; moveIndex += 1) {
      const move = pass.moves[moveIndex]
      if (!isMaterialRemovingMove(move)) continue
      const minX = Math.min(move.from.x, move.to.x) - toolRadius
      const maxX = Math.max(move.from.x, move.to.x) + toolRadius
      const minY = Math.min(move.from.y, move.to.y) - toolRadius
      const maxY = Math.max(move.from.y, move.to.y) + toolRadius
      if (maxX < originX || minX > originX + width * cellSize || maxY < originY || minY > originY + height * cellSize) {
        continue
      }
      const [gRowStart, gRowEnd] = cellRange(minY, maxY, originY, cellSize, height)
      const firstBand = Math.floor(gRowStart / rowsPerBand)
      const lastBand = Math.min(bandBounds.length - 1, Math.floor(gRowEnd / rowsPerBand))
      for (let b = firstBand; b <= lastBand; b += 1) {
        bandBuckets[b][passIndex].push(moveIndex)
      }
    }
  }

  const jobs: ComputeJob<StockMapBandJob>[] = []
  for (let b = 0; b < bandBounds.length; b += 1) {
    const passCoords: StockMapBandPassCoords[] = []
    for (let passIndex = 0; passIndex < passes.length; passIndex += 1) {
      const indices = bandBuckets[b][passIndex]
      if (indices.length === 0) continue
      const moves = passes[passIndex].moves
      const coords = new Float64Array(indices.length * 6)
      for (let k = 0; k < indices.length; k += 1) {
        const m = moves[indices[k]]
        const off = k * 6
        coords[off] = m.from.x
        coords[off + 1] = m.from.y
        coords[off + 2] = m.from.z
        coords[off + 3] = m.to.x
        coords[off + 4] = m.to.y
        coords[off + 5] = m.to.z
      }
      passCoords.push({ passIndex, coords })
    }
    if (passCoords.length === 0) continue
    jobs.push({
      jobIndex: jobs.length,
      payload: {
        rowStart: bandBounds[b].rowStart,
        rowEnd: bandBounds[b].rowEnd,
        passCoords,
      },
    })
  }

  if (jobs.length < 2) {
    return buildSurfaceInProcessStockMap(options)
  }

  const setup: StockMapBandSetup = {
    width,
    fullHeight: height,
    originX,
    originY,
    cellSize,
    initialStockZ,
    stockFloorZ,
    tools: passes.map((p) => p.tool),
  }

  const toolsSig = setup.tools
    .map((t) => `${t.type}:${t.diameter}:${t.radius}:${t.vBitAngle ?? 'none'}:${t.taperedBall ? `${t.taperedBall.outerRadius},${t.taperedBall.tipRadius},${t.taperedBall.taperAngle},${t.taperedBall.cuttingLength ?? 0}` : ''}`)
    .join(';')
  const setupSig = `${setup.width}x${setup.fullHeight}:${setup.originX}:${setup.originY}:${setup.cellSize}:${setup.initialStockZ}:${setup.stockFloorZ}:${toolsSig}`
  const resolvedContextKey = contextKey
    ? `${contextKey}|sm:${setupSig}`
    : `stock-map:${setupSig}`

  const results = await runSurfaceKernelBatch(
    surfaceBatchPool,
    SURFACE_KERNEL_IDS.stockMapBands,
    setup,
    jobs,
    createStockMapBandKernelInstance,
    { contextKey: resolvedContextKey, signal },
  )

  const map = createSurfaceStockMap({
    width,
    height,
    minX: originX,
    minY: originY,
    cellSize,
    initialStockZ,
  })
  for (let i = 0; i < results.length; i += 1) {
    const res = results[i].payload
    map.stockZ.set(res.stockZ, res.rowStart * width)
  }
  return map
}

function boundsOverlap(
  a: { minX: number; maxX: number; minY: number; maxY: number },
  b: { minX: number; maxX: number; minY: number; maxY: number },
): boolean {
  return a.minX <= b.maxX + 1e-9 && a.maxX >= b.minX - 1e-9
    && a.minY <= b.maxY + 1e-9 && a.maxY >= b.minY - 1e-9
}

function targetBoundsForOperation(project: Project, operation: Operation): { minX: number; maxX: number; minY: number; maxY: number } | null {
  if (operation.target.source !== 'features') return null
  const features = resolveFeatureInstances(project, operation.target.featureIds)
  if (features.length === 0) return null
  let minX = Infinity
  let maxX = -Infinity
  let minY = Infinity
  let maxY = -Infinity
  for (const feature of features) {
    if (feature.operation === 'region') continue
    const b = getFeatureGeometryBounds(feature)
    if (b.minX < minX) minX = b.minX
    if (b.maxX > maxX) maxX = b.maxX
    if (b.minY < minY) minY = b.minY
    if (b.maxY > maxY) maxY = b.maxY
  }
  return Number.isFinite(minX) ? { minX, maxX, minY, maxY } : null
}

/**
 * Enabled unchained `rough_surface` and `surface_clean` operations that precede
 * `operation` (or its chain root) in the same setup and target the same model/stock area.
 */
export function precedingSurfaceStockOperations(project: Project, operation: Operation): Operation[] {
  const prefix = operation.chainLink ? operationChainPrefix(project.operations, operation) : []
  const root = prefix?.[0] ?? operation
  const cutoffIndex = project.operations.findIndex((candidate) => candidate.id === root.id)
  if (cutoffIndex <= 0) return []

  const setupId = setupForOperation(project, operation)?.id ?? operation.setupId ?? null
  const rootFeatureIds = root.target.source === 'features' ? new Set(root.target.featureIds) : new Set<string>()
  const rootModelIds = root.target.source === 'features'
    ? new Set(
        splitFeatureTargets(project, root.target.featureIds).machiningFeatures
          .filter((f) => f.operation === 'model' && f.kind === 'stl')
          .map((f) => f.id),
      )
    : new Set<string>()
  const rootBounds = targetBoundsForOperation(project, root)

  const preceding: Operation[] = []
  for (let i = 0; i < cutoffIndex; i += 1) {
    const candidate = project.operations[i]
    if (!candidate.enabled || candidate.chainLink) continue
    if (candidate.kind !== 'rough_surface' && candidate.kind !== 'surface_clean') continue
    const candidateSetupId = setupForOperation(project, candidate)?.id ?? candidate.setupId ?? null
    if (candidateSetupId !== setupId) continue

    if (candidate.kind === 'surface_clean') {
      if (candidate.target.source === 'stock') {
        preceding.push(candidate)
        continue
      }
      if (candidate.target.featureIds.some((id) => rootFeatureIds.has(id))) {
        preceding.push(candidate)
        continue
      }
      const candidateBounds = targetBoundsForOperation(project, candidate)
      if (!rootBounds || !candidateBounds || boundsOverlap(rootBounds, candidateBounds)) {
        preceding.push(candidate)
      }
      continue
    }

    if (candidate.target.source !== 'features') continue
    if (rootModelIds.size > 0) {
      if (candidate.target.featureIds.some((id) => rootModelIds.has(id))) {
        preceding.push(candidate)
      }
    } else if (candidate.target.featureIds.some((id) => rootFeatureIds.has(id))) {
      preceding.push(candidate)
    }
  }

  return preceding
}
