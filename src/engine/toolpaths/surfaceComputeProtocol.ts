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
 * Wire protocol and pure tile kernel for `#675`-safe bounded surface-tile
 * worker execution (`surfaceComputePool.ts`).
 *
 * Zero `SharedArrayBuffer`, zero DOM/Node dependencies: every worker receives
 * its own sliced `Transferable` copy of `heightData`, keeping the caller's
 * `HeightMap.data` untouched and non-detached across synchronous fallback,
 * worker threads, and browser module workers.
 */

import {
  computeCurvatureSigmaCells,
  computeSurfaceCurvatureTile,
  curvatureHaloCells,
} from './surfaceCurvatureField'
import type { CurvatureTileResult, SurfaceTileBounds } from './surfaceCurvatureField'

export const SURFACE_COMPUTE_PROTOCOL_VERSION = 1
export const DEFAULT_SURFACE_TILE_SIZE = 512

/** Exact halo apron for curvature blur + Hessian (Contract 02 §2). */
export function curvatureHaloApron(sigmaCells: number): number {
  return curvatureHaloCells(sigmaCells)
}

/** Exact halo apron for cutter drop / analytic stock envelope (Contract 02 §2). */
export function cutterDropHaloApron(
  outerRadius: number,
  radialLeave: number,
  cellSize: number,
): number {
  if (!Number.isFinite(cellSize) || cellSize <= 0) return 1
  return Math.ceil(Math.max(0, outerRadius + radialLeave) / cellSize) + 1
}

/** Exact halo apron for rest morphological dilation (Contract 02 §2). */
export function restDilationHaloApron(autoBlendOverlap: number, cellSize: number): number {
  if (!Number.isFinite(cellSize) || cellSize <= 0) return 2
  return Math.ceil(Math.max(0, autoBlendOverlap) / cellSize) + 2
}

export interface SurfaceComputeSetupPayload {
  readonly protocolVersion: number
  readonly width: number
  readonly height: number
  readonly cellSize: number
  readonly effectiveTipRadius: number
  readonly tileSize: number
  readonly haloOverride?: number
  readonly heightData: Float32Array
}

export interface SurfaceComputeTileJob {
  readonly taskIndex: number
  readonly x0: number
  readonly y0: number
  readonly tileWidth: number
  readonly tileHeight: number
}

export interface SurfaceComputeTileResult extends CurvatureTileResult {
  readonly taskIndex: number
}

export interface SurfaceComputeInstallRequest {
  readonly kind: 'install'
  readonly protocolVersion: number
  readonly epoch: number
  readonly setup: SurfaceComputeSetupPayload
}

export interface SurfaceComputeBatchRequest {
  readonly kind: 'batch'
  readonly epoch: number
  readonly batchId: number
  readonly jobs: readonly SurfaceComputeTileJob[]
}

export interface SurfaceComputeDisposeRequest {
  readonly kind: 'dispose'
}

export type SurfaceComputeWorkerRequest =
  | SurfaceComputeInstallRequest
  | SurfaceComputeBatchRequest
  | SurfaceComputeDisposeRequest

export interface SurfaceComputeReadyReply {
  readonly kind: 'ready'
  readonly protocolVersion: number
}

export interface SurfaceComputeInstalledReply {
  readonly kind: 'installed'
  readonly protocolVersion: number
}

export interface SurfaceComputeResultReply {
  readonly kind: 'result'
  readonly epoch: number
  readonly batchId: number
  readonly results: readonly SurfaceComputeTileResult[]
}

export interface SurfaceComputeErrorReply {
  readonly kind: 'error'
  readonly epoch: number
  readonly batchId: number
  readonly phase: 'install' | 'compute'
  readonly message: string
}

export type SurfaceComputeWorkerReply =
  | SurfaceComputeReadyReply
  | SurfaceComputeInstalledReply
  | SurfaceComputeResultReply
  | SurfaceComputeErrorReply

export interface SurfaceComputeKernel {
  run(jobs: readonly SurfaceComputeTileJob[]): SurfaceComputeTileResult[]
}

/**
 * Partition a `width x height` grid into disjoint interior `T x T` tiles
 * in deterministic row-major order.
 */
export function partitionSurfaceTiles(
  width: number,
  height: number,
  tileSize = DEFAULT_SURFACE_TILE_SIZE,
): SurfaceComputeTileJob[] {
  if (width <= 0 || height <= 0) return []
  const t = Math.max(1, Math.floor(tileSize))
  const jobs: SurfaceComputeTileJob[] = []
  let taskIndex = 0
  for (let y0 = 0; y0 < height; y0 += t) {
    const tileHeight = Math.min(t, height - y0)
    for (let x0 = 0; x0 < width; x0 += t) {
      const tileWidth = Math.min(t, width - x0)
      jobs.push({ taskIndex, x0, y0, tileWidth, tileHeight })
      taskIndex += 1
    }
  }
  return jobs
}

/** Slice a private transferable copy of `setup` so the caller's buffers stay intact. */
export function copySurfaceComputeSetup(setup: SurfaceComputeSetupPayload): SurfaceComputeSetupPayload {
  return {
    ...setup,
    heightData: setup.heightData.slice(),
  }
}

export function surfaceComputeSetupTransfer(setup: SurfaceComputeSetupPayload): ArrayBuffer[] {
  const arr = setup.heightData
  if (arr.byteOffset !== 0 || arr.byteLength !== arr.buffer.byteLength) return []
  return [arr.buffer as ArrayBuffer]
}

export function surfaceComputeResultTransfer(results: readonly SurfaceComputeTileResult[]): ArrayBuffer[] {
  const buffers = new Set<ArrayBuffer>()
  const add = (array: Float32Array): void => {
    if (array.byteOffset !== 0 || array.byteLength !== array.buffer.byteLength) return
    buffers.add(array.buffer as ArrayBuffer)
  }
  for (const r of results) {
    add(r.smoothedZ)
    add(r.gradX)
    add(r.gradY)
    add(r.kappa1)
    add(r.kappa2)
  }
  return [...buffers]
}

export function surfaceComputeSetupBytes(setup: SurfaceComputeSetupPayload): number {
  return setup.heightData.byteLength
}

export function createSurfaceComputeKernel(setup: SurfaceComputeSetupPayload): SurfaceComputeKernel {
  if (setup.protocolVersion !== SURFACE_COMPUTE_PROTOCOL_VERSION) {
    throw new Error(
      `surface compute kernel: protocol version ${setup.protocolVersion} is not ${SURFACE_COMPUTE_PROTOCOL_VERSION}`,
    )
  }
  if (!Number.isInteger(setup.width) || setup.width <= 0
    || !Number.isInteger(setup.height) || setup.height <= 0
    || !Number.isFinite(setup.cellSize) || setup.cellSize <= 0
    || setup.heightData.length !== setup.width * setup.height) {
    throw new Error('surface compute kernel: invalid grid dimensions or heightData length')
  }
  const grid = {
    data: setup.heightData,
    width: setup.width,
    height: setup.height,
    cellSize: setup.cellSize,
  }
  return {
    run(jobs) {
      const results: SurfaceComputeTileResult[] = []
      for (const job of jobs) {
        const bounds: SurfaceTileBounds = {
          x0: job.x0,
          y0: job.y0,
          tileWidth: job.tileWidth,
          tileHeight: job.tileHeight,
        }
        const computed = computeSurfaceCurvatureTile(
          grid,
          setup.effectiveTipRadius,
          bounds,
          setup.haloOverride,
        )
        results.push({ ...computed, taskIndex: job.taskIndex })
      }
      return results
    },
  }
}

export function surfaceSetupSigmaAndHalo(setup: SurfaceComputeSetupPayload): {
  sigmaCells: number
  halo: number
} {
  const sigmaCells = computeCurvatureSigmaCells(setup.effectiveTipRadius, setup.cellSize)
  const halo = setup.haloOverride !== undefined
    ? Math.max(0, Math.floor(setup.haloOverride))
    : curvatureHaloCells(sigmaCells)
  return { sigmaCells, halo }
}

function isObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object'
}

export function isSurfaceComputeWorkerReply(value: unknown): value is SurfaceComputeWorkerReply {
  if (!isObject(value) || typeof value.kind !== 'string') return false
  switch (value.kind) {
    case 'ready':
    case 'installed':
      return typeof value.protocolVersion === 'number'
    case 'result':
      return typeof value.epoch === 'number'
        && typeof value.batchId === 'number'
        && Array.isArray(value.results)
    case 'error':
      return typeof value.epoch === 'number'
        && typeof value.batchId === 'number'
        && (value.phase === 'install' || value.phase === 'compute')
        && typeof value.message === 'string'
    default:
      return false
  }
}

export function isSurfaceComputeWorkerRequest(value: unknown): value is SurfaceComputeWorkerRequest {
  if (!isObject(value) || typeof value.kind !== 'string') return false
  switch (value.kind) {
    case 'install': {
      const setup = value.setup
      return typeof value.protocolVersion === 'number'
        && typeof value.epoch === 'number'
        && isObject(setup)
        && typeof setup.width === 'number'
        && typeof setup.height === 'number'
        && typeof setup.cellSize === 'number'
        && typeof setup.effectiveTipRadius === 'number'
        && typeof setup.tileSize === 'number'
        && setup.heightData instanceof Float32Array
    }
    case 'batch':
      return typeof value.epoch === 'number'
        && typeof value.batchId === 'number'
        && Array.isArray(value.jobs)
        && value.jobs.every((job: unknown) => isObject(job)
          && Number.isInteger(job.taskIndex)
          && Number.isInteger(job.x0)
          && Number.isInteger(job.y0)
          && Number.isInteger(job.tileWidth)
          && Number.isInteger(job.tileHeight))
    case 'dispose':
      return true
    default:
      return false
  }
}
