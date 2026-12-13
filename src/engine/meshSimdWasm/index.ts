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
 * Dual-target WebAssembly SIMD128 / Relaxed-SIMD mesh kernel (`src/engine/meshSimdWasm/`).
 *
 * Capability dispatch (3-tier fallback chain):
 * 1. `mesh_kernel_relaxed.wasm` (`+simd128,+relaxed-simd`: FMA `relaxed_madd` /
 *    `relaxed_min` / `relaxed_max`): Chrome/Edge 114+, Firefox 146+, Node 20+.
 * 2. `mesh_kernel_simd128.wasm` (`+simd128` IEEE-754 baseline): Safari/iPadOS 16.4+.
 * 3. Pure TypeScript (`exactCutterSupport.ts` / `meshSlicing.ts`): fallback when
 *    WASM SIMD is disabled or unavailable.
 */

import type { TaperedBallProfile } from '../../taperedBallGeometry'
import type { MeshSliceResult } from '../toolpaths/meshSlicing'

export type MeshSimdTier = 'relaxed' | 'simd128' | 'ts'

export interface MeshSimdMemoryStats {
  readonly tier: MeshSimdTier
  readonly ready: boolean
  readonly relaxedSupported: boolean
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

export type ExactSupportToolType =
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
  wasm_memory_bytes: () => number
  wasm_alloc: (bytes: number) => number
  wasm_free: (ptr: number) => void
  wasm_is_relaxed_simd: () => number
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

/**
 * Minimal valid WASM module containing `f32x4.relaxed_madd` (0xfd 0x85 0x02)
 * for runtime Relaxed-SIMD capability probing via `WebAssembly.validate()`.
 */
const RELAXED_SIMD_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x06, 0x01, 0x60, 0x01, 0x7b, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x0d, 0x01, 0x0b, 0x00, 0x20, 0x00, 0x20, 0x00, 0x20, 0x00, 0xfd, 0x85, 0x02, 0x0b,
])

/** Minimal valid WASM module containing `f32x4.add` (0xfd 0xe4 0x01) for SIMD128 probing. */
const SIMD128_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x06, 0x01, 0x60, 0x01, 0x7b, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x0b, 0x01, 0x09, 0x00, 0x20, 0x00, 0x20, 0x00, 0xfd, 0xe4, 0x01, 0x0b,
])

const DEFAULT_RELAXED_WASM_URL = new URL('./mesh_kernel_relaxed.wasm', import.meta.url)
const DEFAULT_SIMD128_WASM_URL = new URL('./mesh_kernel_simd128.wasm', import.meta.url)

let relaxedExports: MeshSimdWasmExports | null = null
let simd128Exports: MeshSimdWasmExports | null = null
let initPromise: Promise<MeshSimdTier> | null = null
let tierOverrideForTest: MeshSimdTier | null = null
let relaxedValidatorOverrideForTest: (() => boolean) | null = null
let autoInitDisabledForTest = false
let nextHandleId = 1

interface HandleState {
  readonly wasm: MeshSimdWasmExports
  readonly wasmPtr: number
  readonly tier: 'relaxed' | 'simd128'
  byteSize: number
  supportRadius: number | null
  freed: boolean
}

const liveWasmHandles = new Map<number, { handle: MeshSimdHandle; state: HandleState }>()
const handleStateMap = new WeakMap<MeshSimdHandle, HandleState>()

export function validateRelaxedSimd(): boolean {
  if (relaxedValidatorOverrideForTest !== null) {
    return relaxedValidatorOverrideForTest()
  }
  if (typeof WebAssembly !== 'object' || typeof WebAssembly.validate !== 'function') {
    return false
  }
  try {
    return WebAssembly.validate(RELAXED_SIMD_PROBE_BYTES)
  } catch {
    return false
  }
}

export function validateSimd128(): boolean {
  if (typeof WebAssembly !== 'object' || typeof WebAssembly.validate !== 'function') {
    return false
  }
  try {
    return WebAssembly.validate(SIMD128_PROBE_BYTES)
  } catch {
    return false
  }
}

export function selectPreferredMeshSimdTier(): MeshSimdTier {
  if (validateRelaxedSimd()) return 'relaxed'
  if (validateSimd128()) return 'simd128'
  return 'ts'
}

function asValidExports(raw: WebAssembly.Exports): MeshSimdWasmExports | null {
  if (
    raw.memory instanceof WebAssembly.Memory
    && typeof raw.wasm_heap_base === 'function'
    && typeof raw.wasm_allocated_bytes === 'function'
    && typeof raw.wasm_active_handles === 'function'
    && typeof raw.wasm_alloc === 'function'
    && typeof raw.wasm_free === 'function'
    && typeof raw.wasm_is_relaxed_simd === 'function'
    && typeof raw.wasm_mesh_create === 'function'
    && typeof raw.wasm_mesh_free === 'function'
    && typeof raw.wasm_mesh_byte_size === 'function'
    && typeof raw.wasm_mesh_build_support === 'function'
    && typeof raw.wasm_support_query_one === 'function'
    && typeof raw.wasm_support_query_batch === 'function'
    && typeof raw.wasm_slice_mesh_batch === 'function'
  ) {
    return raw as unknown as MeshSimdWasmExports
  }
  return null
}

async function loadWasmBytes(source: Uint8Array | ArrayBuffer | URL | string): Promise<ArrayBuffer> {
  if (source instanceof Uint8Array) {
    const copy = new Uint8Array(source.byteLength)
    copy.set(source)
    return copy.buffer
  }
  if (source instanceof ArrayBuffer) {
    return source
  }
  const url = source instanceof URL ? source : new URL(source, import.meta.url)
  if (url.protocol === 'file:') {
    const fs = await import(/* @vite-ignore */ 'node:fs/promises')
    const buf = await fs.readFile(url)
    return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)
  }
  const response = await fetch(url)
  if (!response.ok) {
    throw new Error(`Failed to fetch WASM (${response.status}): ${url.href}`)
  }
  return await response.arrayBuffer()
}

function urlForTier(tier: 'relaxed' | 'simd128'): URL {
  return tier === 'relaxed' ? DEFAULT_RELAXED_WASM_URL : DEFAULT_SIMD128_WASM_URL
}

function tryAutoInitNodeTierSync(tier: 'relaxed' | 'simd128'): boolean {
  if (tier === 'relaxed' && relaxedExports !== null) return true
  if (tier === 'simd128' && simd128Exports !== null) return true
  const url = urlForTier(tier)
  if (url.protocol !== 'file:') return false
  try {
    const proc = (globalThis as { process?: { getBuiltinModule?: (id: string) => unknown } }).process
    const fs = proc?.getBuiltinModule?.('node:fs') as { readFileSync?: (path: URL) => Uint8Array } | undefined
    if (!fs || typeof fs.readFileSync !== 'function') return false
    const bytes = fs.readFileSync(url)
    return instantiateTierSync(bytes, tier)
  } catch {
    return false
  }
}

function instantiateTierSync(bytes: Uint8Array | ArrayBuffer, tier: 'relaxed' | 'simd128'): boolean {
  try {
    const view = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes)
    const mod = new WebAssembly.Module(new Uint8Array(view))
    const instance = new WebAssembly.Instance(mod, {})
    const valid = asValidExports(instance.exports)
    if (!valid) return false
    if (tier === 'relaxed') {
      relaxedExports = valid
    } else {
      simd128Exports = valid
    }
    return true
  } catch {
    return false
  }
}

async function instantiateTierAsync(
  target: Uint8Array | ArrayBuffer | URL | string,
  tier: 'relaxed' | 'simd128',
): Promise<boolean> {
  try {
    let instance: WebAssembly.Instance
    if (
      typeof WebAssembly.instantiateStreaming === 'function'
      && (target instanceof URL || typeof target === 'string')
    ) {
      const url = target instanceof URL ? target : new URL(target, import.meta.url)
      if (url.protocol !== 'file:') {
        try {
          const response = await fetch(url)
          if (!response.ok) throw new Error(`HTTP ${response.status}`)
          const streamed = await WebAssembly.instantiateStreaming(response, {})
          instance = streamed.instance
        } catch {
          const bytes = await loadWasmBytes(url)
          const compiled = await WebAssembly.instantiate(bytes, {})
          instance = compiled.instance
        }
      } else {
        const bytes = await loadWasmBytes(url)
        const compiled = await WebAssembly.instantiate(bytes, {})
        instance = compiled.instance
      }
    } else {
      const bytes = await loadWasmBytes(target)
      const compiled = await WebAssembly.instantiate(bytes, {})
      instance = compiled.instance
    }
    const valid = asValidExports(instance.exports)
    if (!valid) return false
    if (tier === 'relaxed') {
      relaxedExports = valid
    } else {
      simd128Exports = valid
    }
    return true
  } catch {
    return false
  }
}

export async function initMeshSimdWasm(
  source?: Uint8Array | ArrayBuffer | URL | string,
  forcedTier?: 'relaxed' | 'simd128',
): Promise<MeshSimdTier> {
  if (source !== undefined) {
    const targetTier = forcedTier ?? (validateRelaxedSimd() ? 'relaxed' : 'simd128')
    const ok = await instantiateTierAsync(source, targetTier)
    if (ok) {
      autoInitDisabledForTest = false
      return getMeshSimdTier()
    }
    return 'ts'
  }

  if (tierOverrideForTest === 'ts') return 'ts'
  const preferred = tierOverrideForTest ?? selectPreferredMeshSimdTier()
  if (preferred === 'ts') return 'ts'
  if (preferred === 'relaxed' && relaxedExports !== null) return 'relaxed'
  if (preferred === 'simd128' && simd128Exports !== null) return 'simd128'

  if (initPromise !== null) return await initPromise

  autoInitDisabledForTest = false
  initPromise = (async (): Promise<MeshSimdTier> => {
    if (preferred === 'relaxed') {
      if (await instantiateTierAsync(DEFAULT_RELAXED_WASM_URL, 'relaxed')) {
        return 'relaxed'
      }
      if (validateSimd128() && await instantiateTierAsync(DEFAULT_SIMD128_WASM_URL, 'simd128')) {
        return 'simd128'
      }
      return 'ts'
    }
    if (await instantiateTierAsync(DEFAULT_SIMD128_WASM_URL, 'simd128')) {
      return 'simd128'
    }
    return 'ts'
  })()

  try {
    return await initPromise
  } finally {
    initPromise = null
  }
}

export function initMeshSimdWasmSync(
  bytes: Uint8Array | ArrayBuffer,
  tier: 'relaxed' | 'simd128' = selectPreferredMeshSimdTier() === 'relaxed' ? 'relaxed' : 'simd128',
): MeshSimdTier {
  if (instantiateTierSync(bytes, tier)) {
    autoInitDisabledForTest = false
    return getMeshSimdTier()
  }
  return 'ts'
}

export function setMeshSimdTierForTest(tier: MeshSimdTier | null): void {
  tierOverrideForTest = tier
  if (tier === 'relaxed' && relaxedExports === null && validateRelaxedSimd()) {
    tryAutoInitNodeTierSync('relaxed')
  } else if (tier === 'simd128' && simd128Exports === null && validateSimd128()) {
    tryAutoInitNodeTierSync('simd128')
  }
}

export function setRelaxedSimdValidatorForTest(override: (() => boolean) | null): void {
  relaxedValidatorOverrideForTest = override
}

export function resetMeshSimdWasmForTest(): void {
  for (const entry of liveWasmHandles.values()) {
    freeSoaMeshHandle(entry.handle)
  }
  liveWasmHandles.clear()
  relaxedExports = null
  simd128Exports = null
  initPromise = null
  tierOverrideForTest = null
  relaxedValidatorOverrideForTest = null
  autoInitDisabledForTest = true
}

function resolveActiveExports(): { tier: MeshSimdTier; wasm: MeshSimdWasmExports | null } {
  if (tierOverrideForTest === 'ts') {
    return { tier: 'ts', wasm: null }
  }
  const desired = tierOverrideForTest ?? selectPreferredMeshSimdTier()
  if (desired === 'ts') {
    return { tier: 'ts', wasm: null }
  }
  if (desired === 'relaxed') {
    if (relaxedExports === null && !autoInitDisabledForTest) {
      tryAutoInitNodeTierSync('relaxed')
    }
    if (relaxedExports !== null) {
      return { tier: 'relaxed', wasm: relaxedExports }
    }
    if (tierOverrideForTest === null && validateSimd128()) {
      if (simd128Exports === null && !autoInitDisabledForTest) {
        tryAutoInitNodeTierSync('simd128')
      }
      if (simd128Exports !== null) {
        return { tier: 'simd128', wasm: simd128Exports }
      }
    }
    return { tier: 'ts', wasm: null }
  }
  if (simd128Exports === null && !autoInitDisabledForTest) {
    tryAutoInitNodeTierSync('simd128')
  }
  if (simd128Exports !== null) {
    return { tier: 'simd128', wasm: simd128Exports }
  }
  return { tier: 'ts', wasm: null }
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
  const currentTierExports = state.tier === 'relaxed' ? relaxedExports : simd128Exports
  if (currentTierExports !== state.wasm) return null
  return { wasm: state.wasm, state }
}

export function getMeshSimdMemoryStats(): MeshSimdMemoryStats {
  const { tier, wasm } = resolveActiveExports()
  const relaxedSupported = validateRelaxedSimd()
  const simd128Supported = validateSimd128()
  if (!wasm) {
    return {
      tier,
      ready: false,
      relaxedSupported,
      simd128Supported,
      byteLength: 0,
      heapBase: 0,
      allocatedBytes: 0,
      activeHandleCount: 0,
    }
  }
  return {
    tier,
    ready: true,
    relaxedSupported,
    simd128Supported,
    byteLength: wasm.memory.buffer.byteLength,
    heapBase: wasm.wasm_heap_base(),
    allocatedBytes: wasm.wasm_allocated_bytes(),
    activeHandleCount: wasm.wasm_active_handles(),
  }
}

/* -------------------------------------------------------------------------- */
/* Resident SoA Mesh Handle Lifecycle                                         */
/* -------------------------------------------------------------------------- */

export interface UploadSoaMeshOptions {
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
  const idxBytes = Math.max(16, index.byteLength)
  const posPtr = wasm.wasm_alloc(posBytes)
  const idxPtr = wasm.wasm_alloc(idxBytes)
  if (posPtr === 0 || idxPtr === 0) {
    if (posPtr !== 0) wasm.wasm_free(posPtr)
    if (idxPtr !== 0) wasm.wasm_free(idxPtr)
    throw new Error('meshSimdWasm: failed to allocate staging buffers')
  }

  let handlePtr = 0
  try {
    if (positions.length > 0) {
      new Float32Array(wasm.memory.buffer, posPtr, positions.length).set(positions)
    }
    if (index.length > 0) {
      new Uint32Array(wasm.memory.buffer, idxPtr, index.length).set(index)
    }
    handlePtr = wasm.wasm_mesh_create(posPtr, positions.length, idxPtr, triCount)
    if (handlePtr === 0) {
      throw new Error('meshSimdWasm: wasm_mesh_create failed')
    }
  } finally {
    wasm.wasm_free(idxPtr)
    wasm.wasm_free(posPtr)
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
    tier: tier as 'relaxed' | 'simd128',
    byteSize,
    supportRadius,
    freed: false,
  }
  handleStateMap.set(handle, state)
  liveWasmHandles.set(handle.id, { handle, state })
  return handle
}

export function ensureSoaMeshSupportBuckets(handle: MeshSimdHandle, radius: number): boolean {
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
    if (state.wasmPtr !== 0) {
      const active = state.tier === 'relaxed' ? relaxedExports : simd128Exports
      if (active === state.wasm) {
        state.wasm.wasm_mesh_free(state.wasmPtr)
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
  if (!resolved || resolved.state.tier !== getMeshSimdTier()) {
    return null
  }
  const { wasm, state } = resolved

  const zsPtr = wasm.wasm_alloc(count * 8)
  if (zsPtr === 0) return null
  let hdrPtr = 0
  let metaPtr = 0
  let coordsPtr = 0
  try {
    const zsView = new Float64Array(wasm.memory.buffer, zsPtr, count)
    for (let i = 0; i < count; i += 1) {
      zsView[i] = zLevels[i]
    }
    hdrPtr = wasm.wasm_slice_mesh_batch(state.wasmPtr, zsPtr, count)
    if (hdrPtr === 0) return null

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
    if (hdrPtr !== 0) wasm.wasm_free(hdrPtr)
    wasm.wasm_free(zsPtr)
  }
}

/* -------------------------------------------------------------------------- */
/* 4-Wide SIMD ExactCutterSupport Query (`queryExactCutterSupportBatchWasm`)  */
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

export function queryExactCutterSupportOneWasm(
  handle: MeshSimdHandle,
  x: number,
  y: number,
  atLeast: number,
  tool: ExactSupportToolSpec,
): { tipZ: number; shankHit: boolean } | null {
  const resolved = exportsForHandle(handle)
  if (!resolved || resolved.state.tier !== getMeshSimdTier()) return null
  const { wasm, state } = resolved
  const packed = packToolArgs(tool)
  if (!packed) return null
  if (!ensureSoaMeshSupportBuckets(handle, packed.radius)) return null

  const shankPtr = wasm.wasm_alloc(4)
  if (shankPtr === 0) return null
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
      shankPtr,
    )
    const shankHit = new Int32Array(wasm.memory.buffer, shankPtr, 1)[0] !== 0
    return { tipZ, shankHit }
  } finally {
    wasm.wasm_free(shankPtr)
  }
}

export function queryExactCutterSupportBatchWasm(
  handle: MeshSimdHandle,
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  atLeasts: ArrayLike<number>,
  tool: ExactSupportToolSpec,
): ExactSupportBatchResult | null {
  const count = xs.length
  if (count === 0) {
    return { tipZs: new Float64Array(0), shankHits: new Uint8Array(0) }
  }
  const resolved = exportsForHandle(handle)
  if (!resolved || resolved.state.tier !== getMeshSimdTier()) return null
  const { wasm, state } = resolved
  const packed = packToolArgs(tool)
  if (!packed) return null
  if (!ensureSoaMeshSupportBuckets(handle, packed.radius)) return null

  const xsPtr = wasm.wasm_alloc(count * 8)
  const ysPtr = wasm.wasm_alloc(count * 8)
  const atLeastsPtr = wasm.wasm_alloc(count * 8)
  const outZsPtr = wasm.wasm_alloc(count * 8)
  const outShanksPtr = wasm.wasm_alloc(Math.max(16, count))
  if (!xsPtr || !ysPtr || !atLeastsPtr || !outZsPtr || !outShanksPtr) {
    if (xsPtr) wasm.wasm_free(xsPtr)
    if (ysPtr) wasm.wasm_free(ysPtr)
    if (atLeastsPtr) wasm.wasm_free(atLeastsPtr)
    if (outZsPtr) wasm.wasm_free(outZsPtr)
    if (outShanksPtr) wasm.wasm_free(outShanksPtr)
    return null
  }

  try {
    const buf = wasm.memory.buffer
    const xsView = new Float64Array(buf, xsPtr, count)
    const ysView = new Float64Array(buf, ysPtr, count)
    const alView = new Float64Array(buf, atLeastsPtr, count)
    for (let i = 0; i < count; i += 1) {
      xsView[i] = xs[i]
      ysView[i] = ys[i]
      alView[i] = atLeasts[i]
    }
    wasm.wasm_support_query_batch(
      state.wasmPtr,
      count,
      xsPtr,
      ysPtr,
      atLeastsPtr,
      outZsPtr,
      outShanksPtr,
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
    const outBuf = wasm.memory.buffer
    const tipZs = new Float64Array(new Float64Array(outBuf, outZsPtr, count))
    const shankHits = new Uint8Array(new Uint8Array(outBuf, outShanksPtr, count))
    return { tipZs, shankHits }
  } finally {
    wasm.wasm_free(outShanksPtr)
    wasm.wasm_free(outZsPtr)
    wasm.wasm_free(atLeastsPtr)
    wasm.wasm_free(ysPtr)
    wasm.wasm_free(xsPtr)
  }
}
