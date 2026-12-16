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
 * WebAssembly SIMD128 mesh kernel (`src/engine/meshSimdWasm/`).
 *
 * Capability dispatch (2-tier fallback chain):
 * 1. `mesh_kernel_simd128.wasm` (`+simd128` IEEE-754 baseline): Chrome, Edge,
 *    Firefox, Safari/iPadOS 16.4+, Node 20+.
 * 2. Pure TypeScript (`exactCutterSupport.ts` / `meshSlicing.ts`): fallback when
 *    WASM SIMD128 is disabled or unavailable.
 */

import type { TaperedBallProfile } from '../../taperedBallGeometry'
import type { MeshSliceResult } from '../toolpaths/meshSlicing'
import {
  createSimdWasmController,
  createWasmScratchArena,
  getWasmBaseMemoryStats,
  validateSimd128,
  withWasmScratch,
  type WasmSource,
} from '../wasmLoader'

export { validateSimd128 }

export type MeshSimdTier = 'simd128' | 'ts'

interface MeshSimdMemoryStats {
  readonly tier: MeshSimdTier
  readonly ready: boolean
  readonly simd128Supported: boolean
  readonly byteLength: number
  readonly heapBase: number
  readonly allocatedBytes: number
  readonly activeHandleCount: number
}

export interface MeshSimdHandle {
  readonly id: number
  readonly tier: MeshSimdTier
  readonly triangleCount: number
  readonly wasmPtr: number
  byteSize: number
  supportRadius: number | null
  freed: boolean
}

type ExactSupportToolType =
  | 'flat_endmill'
  | 'ball_endmill'
  | 'v_bit'
  | 'tapered_ball_endmill'

export interface ExactSupportToolSpec {
  readonly type: ExactSupportToolType
  readonly radius: number
  readonly vBitAngle?: number | null
  readonly taperedBall?: TaperedBallProfile | null
}

export interface ExactSupportBatchResult {
  readonly tipZs: Float64Array
  readonly shankHits: Uint8Array
}

interface MeshSimdWasmExports {
  memory: WebAssembly.Memory
  __heap_base: WebAssembly.Global
  wasm_heap_base: () => number
  wasm_allocated_bytes: () => number
  wasm_active_handles: () => number
  wasm_alloc: (bytes: number) => number
  wasm_free: (ptr: number) => void
  wasm_mesh_create: (
    positionsPtr: number,
    vertexFloatCount: number,
    indexPtr: number,
    triCount: number,
  ) => number
  wasm_mesh_free: (handlePtr: number) => void
  wasm_mesh_byte_size: (handlePtr: number) => number
  wasm_mesh_build_support: (handlePtr: number, radius: number) => number
  wasm_support_query_one: (
    handlePtr: number,
    x: number,
    y: number,
    atLeast: number,
    toolType: number,
    radius: number,
    vbitInvSlope: number,
    tbTipRadius: number,
    tbTanRadius: number,
    tbCotBeta: number,
    tbApexOffset: number,
    tbFluteTopRadius: number,
    tbCuttingLength: number,
    outShankPtr: number,
  ) => number
  wasm_support_query_batch: (
    handlePtr: number,
    count: number,
    xsPtr: number,
    ysPtr: number,
    atLeastsPtr: number,
    outZsPtr: number,
    outShanksPtr: number,
    toolType: number,
    radius: number,
    vbitInvSlope: number,
    tbTipRadius: number,
    tbTanRadius: number,
    tbCotBeta: number,
    tbApexOffset: number,
    tbFluteTopRadius: number,
    tbCuttingLength: number,
  ) => void
  wasm_slice_mesh_batch: (
    handlePtr: number,
    zLevelsPtr: number,
    zCount: number,
  ) => number
}

const MESH_REQUIRED_EXPORTS = [
  'wasm_heap_base',
  'wasm_allocated_bytes',
  'wasm_active_handles',
  'wasm_alloc',
  'wasm_free',
  'wasm_mesh_create',
  'wasm_mesh_free',
  'wasm_mesh_byte_size',
  'wasm_mesh_build_support',
  'wasm_support_query_one',
  'wasm_support_query_batch',
  'wasm_slice_mesh_batch',
] as const

const wasmController = createSimdWasmController<MeshSimdWasmExports>({
  defaultUrl: new URL('./mesh_kernel_simd128.wasm', import.meta.url),
  baseUrl: import.meta.url,
  label: 'Mesh SIMD WASM',
  requiredExports: MESH_REQUIRED_EXPORTS,
})

let tierOverrideForTest: MeshSimdTier | null = null
let nextHandleId = 1

interface HandleState {
  readonly wasm: MeshSimdWasmExports
  readonly wasmPtr: number
  byteSize: number
  supportRadius: number | null
  freed: boolean
}

const liveWasmHandles = new Map<number, { handle: MeshSimdHandle; state: HandleState }>()
const handleStateMap = new WeakMap<MeshSimdHandle, HandleState>()

export async function initMeshSimdWasm(source?: WasmSource): Promise<MeshSimdTier> {
  const ok = await wasmController.initAsync(source)
  return ok ? getMeshSimdTier() : 'ts'
}

export function setMeshSimdTierForTest(tier: MeshSimdTier | null): void {
  tierOverrideForTest = tier
  wasmController.setDisabledForTest(tier === 'ts')
  if (tier === 'simd128' && wasmController.peekExports() === null && validateSimd128()) {
    wasmController.tryAutoInitNodeSync()
  }
}

function resolveActiveExports(): { tier: MeshSimdTier; wasm: MeshSimdWasmExports | null } {
  if (!validateSimd128()) {
    return { tier: 'ts', wasm: null }
  }
  const wasm = wasmController.getExports()
  return wasm !== null ? { tier: 'simd128', wasm } : { tier: 'ts', wasm: null }
}

export function getMeshSimdTier(): MeshSimdTier {
  return resolveActiveExports().tier
}

export function isMeshSimdWasmReady(): boolean {
  return resolveActiveExports().wasm !== null
}

function exportsForHandle(handle: MeshSimdHandle): { wasm: MeshSimdWasmExports; state: HandleState } | null {
  const state = handleStateMap.get(handle)
  if (!state || state.freed || state.wasmPtr === 0) return null
  if (wasmController.peekExports() !== state.wasm) return null
  return { wasm: state.wasm, state }
}

export function getMeshSimdMemoryStats(): MeshSimdMemoryStats {
  const { tier, wasm } = resolveActiveExports()
  const base = getWasmBaseMemoryStats(wasm)
  return {
    tier,
    ...base,
    activeHandleCount: wasm ? wasm.wasm_active_handles() : 0,
  }
}

/* -------------------------------------------------------------------------- */
/* Resident SoA Mesh Handle Lifecycle                                         */
/* -------------------------------------------------------------------------- */

interface UploadSoaMeshOptions {
  readonly supportBucketRadius?: number
}

export function uploadSoaMeshHandle(
  positions: Float32Array,
  index: Uint32Array,
  options?: UploadSoaMeshOptions,
): MeshSimdHandle {
  const triCount = Math.floor(index.length / 3)
  const { tier, wasm } = resolveActiveExports()
  if (!wasm || tier === 'ts') {
    return {
      id: nextHandleId++,
      tier: 'ts',
      triangleCount: triCount,
      wasmPtr: 0,
      byteSize: 0,
      supportRadius: null,
      freed: false,
    }
  }

  const posBytes = Math.max(16, positions.byteLength)
  const alignedPosBytes = (posBytes + 15) & ~15
  const idxBytes = Math.max(16, index.byteLength)
  const handlePtr = withWasmScratch(wasm, alignedPosBytes + idxBytes, (posPtr) => {
    const idxPtr = posPtr + alignedPosBytes
    if (positions.length > 0) {
      new Float32Array(wasm.memory.buffer, posPtr, positions.length).set(positions)
    }
    if (index.length > 0) {
      new Uint32Array(wasm.memory.buffer, idxPtr, index.length).set(index)
    }
    return wasm.wasm_mesh_create(posPtr, positions.length, idxPtr, triCount)
  })
  if (handlePtr === null) {
    throw new Error('meshSimdWasm: failed to allocate staging buffers')
  }
  if (handlePtr === 0) {
    throw new Error('meshSimdWasm: wasm_mesh_create failed')
  }

  let supportRadius: number | null = null
  if (options?.supportBucketRadius !== undefined && options.supportBucketRadius > 0) {
    const ok = wasm.wasm_mesh_build_support(handlePtr, options.supportBucketRadius)
    if (ok === 0) {
      wasm.wasm_mesh_free(handlePtr)
      throw new Error('meshSimdWasm: wasm_mesh_build_support failed')
    }
    supportRadius = options.supportBucketRadius
  }

  const byteSize = wasm.wasm_mesh_byte_size(handlePtr)
  const handle: MeshSimdHandle = {
    id: nextHandleId++,
    tier,
    triangleCount: triCount,
    wasmPtr: handlePtr,
    byteSize,
    supportRadius,
    freed: false,
  }
  const state: HandleState = {
    wasm,
    wasmPtr: handlePtr,
    byteSize,
    supportRadius,
    freed: false,
  }
  handleStateMap.set(handle, state)
  liveWasmHandles.set(handle.id, { handle, state })
  return handle
}

function ensureSoaMeshSupportBuckets(handle: MeshSimdHandle, radius: number): boolean {
  const resolved = exportsForHandle(handle)
  if (!resolved || !(radius > 0)) return false
  const { wasm, state } = resolved
  if (state.supportRadius !== null && Math.abs(state.supportRadius - radius) <= 1e-12) {
    return true
  }
  const ok = wasm.wasm_mesh_build_support(state.wasmPtr, radius)
  if (ok === 0) return false
  state.supportRadius = radius
  state.byteSize = wasm.wasm_mesh_byte_size(state.wasmPtr)
  if (!Object.isFrozen(handle)) {
    handle.supportRadius = radius
    handle.byteSize = state.byteSize
  }
  return true
}

export function freeSoaMeshHandle(handle: MeshSimdHandle | null | undefined): void {
  if (!handle) return
  const state = handleStateMap.get(handle)
  if (state) {
    if (state.freed) return
    state.freed = true
    state.byteSize = 0
    liveWasmHandles.delete(handle.id)
    if (state.wasmPtr !== 0 && wasmController.peekExports() === state.wasm) {
      state.wasm.wasm_mesh_free(state.wasmPtr)
      if (state.wasm.wasm_active_handles() === 0) {
        freeAllQueryScratch(state.wasm)
      }
    }
  }
  if (!Object.isFrozen(handle)) {
    handle.freed = true
    handle.byteSize = 0
  }
}

export function getSoaMeshHandleBytes(handle: MeshSimdHandle | null | undefined): number {
  if (!handle) return 0
  const resolved = exportsForHandle(handle)
  if (!resolved) return 0
  const bytes = resolved.wasm.wasm_mesh_byte_size(resolved.state.wasmPtr)
  resolved.state.byteSize = bytes
  if (!Object.isFrozen(handle)) {
    handle.byteSize = bytes
  }
  return bytes
}

export function isSoaMeshHandleValid(handle: MeshSimdHandle | null | undefined): boolean {
  return Boolean(handle && exportsForHandle(handle) !== null)
}

/* -------------------------------------------------------------------------- */
/* Single-Sweep Multi-Z Slicer (`sliceMeshBatchAtZsWasm`)                     */
/* -------------------------------------------------------------------------- */

export function sliceMeshBatchAtZsWasm(
  handle: MeshSimdHandle,
  zLevels: ArrayLike<number>,
): MeshSliceResult[] | null {
  const count = zLevels.length
  if (count === 0) return []
  const resolved = exportsForHandle(handle)
  if (!resolved || tierOverrideForTest === 'ts') {
    return null
  }
  const { wasm, state } = resolved

  return withWasmScratch(wasm, count * 8, (zsPtr) => {
    const zsView = new Float64Array(wasm.memory.buffer, zsPtr, count)
    for (let i = 0; i < count; i += 1) {
      zsView[i] = zLevels[i]
    }
    const hdrPtr = wasm.wasm_slice_mesh_batch(state.wasmPtr, zsPtr, count)
    if (hdrPtr === 0) return null
    let metaPtr = 0
    let coordsPtr = 0
    try {
      const hdrView = new Int32Array(wasm.memory.buffer, hdrPtr, 4)
      const metaLen = hdrView[0]
      const coordsLen = hdrView[1]
      metaPtr = hdrView[2]
      coordsPtr = hdrView[3]

      const meta = metaLen > 0 ? new Int32Array(wasm.memory.buffer, metaPtr, metaLen) : new Int32Array(0)
      const coords = coordsLen > 0 ? new Float64Array(wasm.memory.buffer, coordsPtr, coordsLen) : new Float64Array(0)

      const results: MeshSliceResult[] = new Array(count)
      let mIdx = 0
      let cIdx = 0
      for (let i = 0; i < count; i += 1) {
        const segmentCount = meta[mIdx++]
        const openChainCount = meta[mIdx++]
        const polyCount = meta[mIdx++]
        const polygons: Array<Array<[number, number]>> = new Array(polyCount)
        for (let p = 0; p < polyCount; p += 1) {
          const ptCount = meta[mIdx++]
          const ring: Array<[number, number]> = new Array(ptCount)
          for (let k = 0; k < ptCount; k += 1) {
            const x = coords[cIdx++]
            const y = coords[cIdx++]
            ring[k] = [x, y]
          }
          polygons[p] = ring
        }
        results[i] = { polygons, segmentCount, openChainCount }
      }
      return results
    } finally {
      if (coordsPtr !== 0) wasm.wasm_free(coordsPtr)
      if (metaPtr !== 0) wasm.wasm_free(metaPtr)
      wasm.wasm_free(hdrPtr)
    }
  })
}

/* -------------------------------------------------------------------------- */
/* 4-Wide SIMD ExactCutterSupport Query (`queryExactCutterSupportBatchIntoWasm`) */
/* -------------------------------------------------------------------------- */

interface PackedToolArgs {
  toolTypeId: number
  radius: number
  vbitInvSlope: number
  tbTipRadius: number
  tbTanRadius: number
  tbCotBeta: number
  tbApexOffset: number
  tbFluteTopRadius: number
  tbCuttingLength: number
}

const packedToolArgsCache = new WeakMap<ExactSupportToolSpec, PackedToolArgs>()

interface BatchStagingViews {
  readonly cap: number
  readonly xs: Float64Array
  readonly ys: Float64Array
  readonly atLeasts: Float64Array
  readonly outZs: Float64Array
  readonly outShanks: Uint8Array
}

const BATCH_SCRATCH_RETAIN_MAX_BYTES = 256 * 1024

const shankSlotArena = createWasmScratchArena<MeshSimdWasmExports, Int32Array>(
  () => wasmController.peekExports(),
  { retainMaxBytes: 64, minCapacityBytes: 16 },
)

const batchStagingArena = createWasmScratchArena<MeshSimdWasmExports, BatchStagingViews>(
  () => wasmController.peekExports(),
  { retainMaxBytes: BATCH_SCRATCH_RETAIN_MAX_BYTES, minCapacityBytes: 256 * 33 },
)

function freeAllQueryScratch(wasm: MeshSimdWasmExports): void {
  shankSlotArena.freeRetained(wasm)
  batchStagingArena.freeRetained(wasm)
}

wasmController.onReset(freeAllQueryScratch)

function buildBatchStagingViews(buf: ArrayBuffer, base: number, capacityBytes: number): BatchStagingViews {
  const cap = Math.floor(capacityBytes / 33)
  return {
    cap,
    xs: new Float64Array(buf, base, cap),
    ys: new Float64Array(buf, base + cap * 8, cap),
    atLeasts: new Float64Array(buf, base + cap * 16, cap),
    outZs: new Float64Array(buf, base + cap * 24, cap),
    outShanks: new Uint8Array(buf, base + cap * 32, cap),
  }
}

function getPackedToolArgs(tool: ExactSupportToolSpec): PackedToolArgs | null {
  const cached = packedToolArgsCache.get(tool)
  if (cached !== undefined) return cached
  const packed = packToolArgs(tool)
  if (packed !== null) {
    packedToolArgsCache.set(tool, packed)
  }
  return packed
}

function packToolArgs(tool: ExactSupportToolSpec): PackedToolArgs | null {
  if (tool.type === 'ball_endmill') {
    if (!(tool.radius > 0)) return null
    return {
      toolTypeId: 1,
      radius: tool.radius,
      vbitInvSlope: 0,
      tbTipRadius: 0,
      tbTanRadius: 0,
      tbCotBeta: 0,
      tbApexOffset: 0,
      tbFluteTopRadius: 0,
      tbCuttingLength: 0,
    }
  }
  if (tool.type === 'flat_endmill') {
    if (!(tool.radius > 0)) return null
    return {
      toolTypeId: 0,
      radius: tool.radius,
      vbitInvSlope: 0,
      tbTipRadius: 0,
      tbTanRadius: 0,
      tbCotBeta: 0,
      tbApexOffset: 0,
      tbFluteTopRadius: 0,
      tbCuttingLength: 0,
    }
  }
  if (tool.type === 'v_bit') {
    const angle = tool.vBitAngle
    if (!(tool.radius > 0) || typeof angle !== 'number' || !Number.isFinite(angle) || angle <= 0 || angle >= 180) {
      return null
    }
    return {
      toolTypeId: 2,
      radius: tool.radius,
      vbitInvSlope: 1 / Math.tan((angle * 0.5 * Math.PI) / 180),
      tbTipRadius: 0,
      tbTanRadius: 0,
      tbCotBeta: 0,
      tbApexOffset: 0,
      tbFluteTopRadius: 0,
      tbCuttingLength: 0,
    }
  }
  const tb = tool.taperedBall
  if (!tb || !(tb.outerRadius > 0)) return null
  return {
    toolTypeId: 3,
    radius: tb.outerRadius,
    vbitInvSlope: 0,
    tbTipRadius: tb.tipRadius,
    tbTanRadius: tb.tanRadius,
    tbCotBeta: tb.cotBeta,
    tbApexOffset: tb.apexOffset,
    tbFluteTopRadius: tb.fluteTopRadius,
    tbCuttingLength: tb.cuttingLength,
  }
}

export function queryExactCutterSupportOneIntoWasm(
  handle: MeshSimdHandle,
  x: number,
  y: number,
  atLeast: number,
  tool: ExactSupportToolSpec,
  out: { tipZ: number; shankHit: boolean },
): boolean {
  const resolved = exportsForHandle(handle)
  if (!resolved || tierOverrideForTest === 'ts') return false
  const { wasm, state } = resolved
  const packed = getPackedToolArgs(tool)
  if (!packed) return false
  if (state.supportRadius === null || Math.abs(state.supportRadius - packed.radius) > 1e-12) {
    if (!ensureSoaMeshSupportBuckets(handle, packed.radius)) return false
  }

  const region = shankSlotArena.acquire(4)
  if (!region) return false

  try {
    const tipZ = wasm.wasm_support_query_one(
      state.wasmPtr,
      x,
      y,
      atLeast,
      packed.toolTypeId,
      packed.radius,
      packed.vbitInvSlope,
      packed.tbTipRadius,
      packed.tbTanRadius,
      packed.tbCotBeta,
      packed.tbApexOffset,
      packed.tbFluteTopRadius,
      packed.tbCuttingLength,
      region.ptr,
    )
    const shankView = shankSlotArena.refreshView(region, (buf, ptr) => new Int32Array(buf, ptr, 1))
    out.tipZ = tipZ
    out.shankHit = shankView[0] !== 0
    return true
  } finally {
    shankSlotArena.release(region)
  }
}

function copyF64Slice(dst: Float64Array, src: ArrayLike<number>, count: number): void {
  if (src instanceof Float64Array) {
    if (src.length === count) {
      dst.set(src, 0)
    } else if (count >= 64) {
      dst.set(src.subarray(0, count), 0)
    } else {
      for (let i = 0; i < count; i += 1) dst[i] = src[i]
    }
    return
  }
  for (let i = 0; i < count; i += 1) {
    dst[i] = src[i]
  }
}

export function queryExactCutterSupportBatchIntoWasm(
  handle: MeshSimdHandle,
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  atLeasts: ArrayLike<number>,
  count: number,
  tool: ExactSupportToolSpec,
  outTipZs: Float64Array,
  outShankHits: Uint8Array,
  activeIndices: Int32Array | null,
): boolean {
  if (count === 0) return true
  const resolved = exportsForHandle(handle)
  if (!resolved || tierOverrideForTest === 'ts') return false
  const { wasm, state } = resolved
  const packed = getPackedToolArgs(tool)
  if (!packed) return false
  if (state.supportRadius === null || Math.abs(state.supportRadius - packed.radius) > 1e-12) {
    if (!ensureSoaMeshSupportBuckets(handle, packed.radius)) return false
  }

  const region = batchStagingArena.acquire(count * 32 + Math.max(16, count))
  if (!region) return false

  try {
    const inViews = batchStagingArena.refreshView(region, buildBatchStagingViews)
    copyF64Slice(inViews.xs, xs, count)
    copyF64Slice(inViews.ys, ys, count)
    copyF64Slice(inViews.atLeasts, atLeasts, count)

    const base = region.ptr
    const cap = inViews.cap
    wasm.wasm_support_query_batch(
      state.wasmPtr,
      count,
      base,
      base + cap * 8,
      base + cap * 16,
      base + cap * 24,
      base + cap * 32,
      packed.toolTypeId,
      packed.radius,
      packed.vbitInvSlope,
      packed.tbTipRadius,
      packed.tbTanRadius,
      packed.tbCotBeta,
      packed.tbApexOffset,
      packed.tbFluteTopRadius,
      packed.tbCuttingLength,
    )

    const outViews = batchStagingArena.refreshView(region, buildBatchStagingViews)
    const srcZs = outViews.outZs
    const srcShanks = outViews.outShanks
    if (activeIndices === null) {
      if (count >= 64) {
        outTipZs.set(count === cap ? srcZs : srcZs.subarray(0, count), 0)
        outShankHits.set(count === cap ? srcShanks : srcShanks.subarray(0, count), 0)
      } else {
        for (let i = 0; i < count; i += 1) {
          outTipZs[i] = srcZs[i]
          outShankHits[i] = srcShanks[i]
        }
      }
    } else {
      for (let k = 0; k < count; k += 1) {
        const idx = activeIndices[k]
        outTipZs[idx] = srcZs[k]
        outShankHits[idx] = srcShanks[k]
      }
    }
    return true
  } finally {
    batchStagingArena.release(region)
  }
}
