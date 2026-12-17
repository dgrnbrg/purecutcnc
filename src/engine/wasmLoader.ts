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
 * Shared WebAssembly SIMD128 capability probe, byte loader, streaming/sync
 * instantiation, Node `file:` auto-init, and memory-stats controller shared by
 * `src/engine/meshSimdWasm/` and `src/engine/clipper2Wasm/`.
 */

export type WasmSource = Uint8Array | ArrayBuffer | URL | string

export interface WasmHeapExports {
  readonly memory: WebAssembly.Memory
  readonly wasm_heap_base: () => number
  readonly wasm_allocated_bytes: () => number
  readonly wasm_alloc: (bytes: number) => number
  readonly wasm_free: (ptr: number) => void
}

export interface WasmBaseMemoryStats {
  readonly ready: boolean
  readonly simd128Supported: boolean
  readonly byteLength: number
  readonly heapBase: number
  readonly allocatedBytes: number
}

/** Minimal valid WASM module containing `f32x4.add` (0xfd 0xe4 0x01) for SIMD128 probing. */
const SIMD128_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x06, 0x01, 0x60, 0x01, 0x7b, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x0b, 0x01, 0x09, 0x00, 0x20, 0x00, 0x20, 0x00, 0xfd, 0xe4, 0x01, 0x0b,
])

let cachedSimd128Supported: boolean | null = null

export function validateSimd128(): boolean {
  if (cachedSimd128Supported !== null) {
    return cachedSimd128Supported
  }
  if (typeof WebAssembly !== 'object' || typeof WebAssembly.validate !== 'function') {
    cachedSimd128Supported = false
    return false
  }
  try {
    cachedSimd128Supported = WebAssembly.validate(SIMD128_PROBE_BYTES)
  } catch {
    cachedSimd128Supported = false
  }
  return cachedSimd128Supported
}

export function hasWasmExports(raw: WebAssembly.Exports, fnNames: readonly string[]): boolean {
  if (!(raw.memory instanceof WebAssembly.Memory)) return false
  for (let i = 0; i < fnNames.length; i += 1) {
    if (typeof raw[fnNames[i]] !== 'function') return false
  }
  return true
}

function readNodeFileSync(url: URL): Uint8Array | null {
  if (url.protocol !== 'file:') return null
  try {
    const proc = (globalThis as { process?: { getBuiltinModule?: (id: string) => unknown } }).process
    const fs = proc?.getBuiltinModule?.('node:fs') as { readFileSync?: (path: URL) => Uint8Array } | undefined
    if (!fs || typeof fs.readFileSync !== 'function') return null
    return fs.readFileSync(url)
  } catch {
    return null
  }
}

export async function loadWasmBytes(
  source: WasmSource,
  baseUrl: string | URL,
  label = 'WASM',
): Promise<ArrayBuffer> {
  if (source instanceof Uint8Array) {
    const copy = new Uint8Array(source.byteLength)
    copy.set(source)
    return copy.buffer
  }
  if (source instanceof ArrayBuffer) {
    return source
  }
  const url = source instanceof URL ? source : new URL(source, baseUrl)
  if (url.protocol === 'file:') {
    const syncBuf = readNodeFileSync(url)
    if (syncBuf !== null) {
      const copy = new Uint8Array(syncBuf.byteLength)
      copy.set(syncBuf)
      return copy.buffer
    }
    const fs = await import(/* @vite-ignore */ 'node:fs/promises')
    const buf = await fs.readFile(url)
    return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)
  }
  const response = await fetch(url)
  if (!response.ok) {
    throw new Error(`Failed to fetch ${label} (${response.status}): ${url.href}`)
  }
  return await response.arrayBuffer()
}

export function instantiateWasmSync<TExports>(
  bytes: Uint8Array | ArrayBuffer,
  validateExports: (raw: WebAssembly.Exports) => TExports | null,
): TExports | null {
  if (!validateSimd128()) return null
  try {
    const view = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes)
    const mod = new WebAssembly.Module(new Uint8Array(view))
    const instance = new WebAssembly.Instance(mod, {})
    return validateExports(instance.exports)
  } catch {
    return null
  }
}

async function instantiateWasmAsync<TExports>(
  source: WasmSource,
  baseUrl: string | URL,
  validateExports: (raw: WebAssembly.Exports) => TExports | null,
  label = 'WASM',
): Promise<TExports | null> {
  if (!validateSimd128()) return null
  try {
    let instance: WebAssembly.Instance
    if (
      typeof WebAssembly.instantiateStreaming === 'function'
      && (source instanceof URL || typeof source === 'string')
    ) {
      const url = source instanceof URL ? source : new URL(source, baseUrl)
      if (url.protocol !== 'file:') {
        try {
          const response = await fetch(url)
          if (!response.ok) throw new Error(`HTTP ${response.status}`)
          const streamed = await WebAssembly.instantiateStreaming(response, {})
          instance = streamed.instance
        } catch {
          const bytes = await loadWasmBytes(url, baseUrl, label)
          const compiled = await WebAssembly.instantiate(bytes, {})
          instance = compiled.instance
        }
      } else {
        const bytes = await loadWasmBytes(url, baseUrl, label)
        const compiled = await WebAssembly.instantiate(bytes, {})
        instance = compiled.instance
      }
    } else {
      const bytes = await loadWasmBytes(source, baseUrl, label)
      const compiled = await WebAssembly.instantiate(bytes, {})
      instance = compiled.instance
    }
    return validateExports(instance.exports)
  } catch {
    return null
  }
}

export function getWasmBaseMemoryStats(wasm: WasmHeapExports | null): WasmBaseMemoryStats {
  const simd128Supported = validateSimd128()
  if (!wasm) {
    return {
      ready: false,
      simd128Supported,
      byteLength: 0,
      heapBase: 0,
      allocatedBytes: 0,
    }
  }
  return {
    ready: true,
    simd128Supported,
    byteLength: wasm.memory.buffer.byteLength,
    heapBase: wasm.wasm_heap_base(),
    allocatedBytes: wasm.wasm_allocated_bytes(),
  }
}

export interface SimdWasmController<TExports extends WasmHeapExports> {
  initAsync(source?: WasmSource, disabled?: boolean): Promise<boolean>
  initSync(bytes: Uint8Array | ArrayBuffer): boolean
  tryAutoInitNodeSync(): boolean
  getExports(disabled?: boolean): TExports | null
  peekExports(): TExports | null
  setDisabledForTest(disabled: boolean): void
  onReset(listener: (exports: TExports) => void): void
  reset(): void
}

export interface WasmScratchRegion<TView = unknown> {
  ptr: number
  capacityBytes: number
  buffer: ArrayBuffer | null
  view: TView | null
  readonly ephemeral: boolean
}

export interface WasmScratchArenaOptions {
  readonly retainMaxBytes?: number
  readonly minCapacityBytes?: number
}

export interface WasmScratchArena<
  TExports extends WasmHeapExports = WasmHeapExports,
  TView = unknown,
> {
  acquire(byteSize: number): WasmScratchRegion<TView> | null
  release(region: WasmScratchRegion<TView>): void
  refreshView(
    region: WasmScratchRegion<TView>,
    build: (buffer: ArrayBuffer, ptr: number, capacityBytes: number) => TView,
  ): TView
  freeRetained(exports?: TExports | null): void
}

export function withWasmScratch<TExports extends WasmHeapExports, TResult>(
  exports: TExports,
  byteSize: number,
  fn: (ptr: number) => TResult,
): TResult | null {
  const allocBytes = byteSize > 0 ? byteSize : 16
  const ptr = exports.wasm_alloc(allocBytes)
  if (ptr === 0) return null
  try {
    return fn(ptr)
  } finally {
    exports.wasm_free(ptr)
  }
}

export function createWasmScratchArena<
  TExports extends WasmHeapExports,
  TView = unknown,
>(
  getExports: () => TExports | null,
  options?: WasmScratchArenaOptions,
): WasmScratchArena<TExports, TView> {
  const retainMaxBytes = options?.retainMaxBytes ?? 256 * 1024
  const minCapacityBytes = options?.minCapacityBytes ?? 16
  interface ArenaSlot {
    region: WasmScratchRegion<TView>
    inUse: boolean
  }
  const slots = new WeakMap<TExports, ArenaSlot>()

  const getSlot = (wasm: TExports): ArenaSlot => {
    let slot = slots.get(wasm)
    if (!slot) {
      slot = {
        region: {
          ptr: 0,
          capacityBytes: 0,
          buffer: null,
          view: null,
          ephemeral: false,
        },
        inUse: false,
      }
      slots.set(wasm, slot)
    }
    return slot
  }

  return {
    acquire(byteSize: number): WasmScratchRegion<TView> | null {
      const wasm = getExports()
      if (!wasm) return null
      const needed = byteSize > 0 ? byteSize : 16
      const slot = getSlot(wasm)
      if (needed > retainMaxBytes || slot.inUse) {
        const ptr = wasm.wasm_alloc(needed)
        if (ptr === 0) return null
        return {
          ptr,
          capacityBytes: needed,
          buffer: null,
          view: null,
          ephemeral: true,
        }
      }
      const retained = slot.region
      if (retained.ptr === 0 || needed > retained.capacityBytes) {
        const prevCap = retained.capacityBytes
        if (retained.ptr !== 0) {
          wasm.wasm_free(retained.ptr)
          retained.ptr = 0
          retained.capacityBytes = 0
          retained.buffer = null
          retained.view = null
        }
        let nextCap = Math.min(retainMaxBytes, Math.max(needed, prevCap * 2, minCapacityBytes))
        let ptr = wasm.wasm_alloc(nextCap)
        if (ptr === 0 && nextCap > needed) {
          nextCap = needed
          ptr = wasm.wasm_alloc(nextCap)
        }
        if (ptr === 0) return null
        retained.ptr = ptr
        retained.capacityBytes = nextCap
        retained.buffer = null
        retained.view = null
      }
      slot.inUse = true
      return retained
    },

    release(region: WasmScratchRegion<TView>): void {
      const wasm = getExports()
      if (region.ephemeral) {
        if (region.ptr !== 0 && wasm) {
          wasm.wasm_free(region.ptr)
        }
        region.ptr = 0
        region.capacityBytes = 0
        region.buffer = null
        region.view = null
        return
      }
      if (wasm) {
        const slot = slots.get(wasm)
        if (slot && slot.region === region) {
          slot.inUse = false
        }
      }
    },

    refreshView(
      region: WasmScratchRegion<TView>,
      build: (buffer: ArrayBuffer, ptr: number, capacityBytes: number) => TView,
    ): TView {
      const wasm = getExports()
      if (!wasm) {
        throw new Error('WasmScratchArena: WASM exports unavailable during refreshView')
      }
      const buf = wasm.memory.buffer
      if (region.buffer !== buf || region.view === null) {
        region.buffer = buf
        region.view = build(buf, region.ptr, region.capacityBytes)
      }
      return region.view
    },

    freeRetained(exports?: TExports | null): void {
      const wasm = exports ?? getExports()
      if (!wasm) return
      const slot = slots.get(wasm)
      if (!slot) return
      const retained = slot.region
      if (retained.ptr !== 0) {
        wasm.wasm_free(retained.ptr)
        retained.ptr = 0
        retained.capacityBytes = 0
        retained.buffer = null
        retained.view = null
      }
      slot.inUse = false
    },
  }
}

export function createSimdWasmController<TExports extends WasmHeapExports>(config: {
  readonly defaultUrl: URL
  readonly baseUrl: string | URL
  readonly label: string
  readonly requiredExports: readonly string[]
  readonly onReset?: (exports: TExports) => void
}): SimdWasmController<TExports> {
  const validateExports = (raw: WebAssembly.Exports): TExports | null =>
    hasWasmExports(raw, config.requiredExports) ? (raw as unknown as TExports) : null

  let wasmExports: TExports | null = null
  let initPromise: Promise<boolean> | null = null
  let autoInitDisabled = false
  let disabledForTest = false
  let generation = 0
  const resetListeners: Array<(exports: TExports) => void> = []
  if (config.onReset) {
    resetListeners.push(config.onReset)
  }

  const tryAutoInitNodeSync = (): boolean => {
    if (wasmExports !== null) return true
    if (autoInitDisabled || disabledForTest) return false
    const bytes = readNodeFileSync(config.defaultUrl)
    if (bytes === null) return false
    const valid = instantiateWasmSync(bytes, validateExports)
    if (!valid) return false
    wasmExports = valid
    return true
  }

  return {
    async initAsync(source?: WasmSource, disabled = false): Promise<boolean> {
      const isDisabled = disabled || disabledForTest
      if (source !== undefined) {
        const myGen = ++generation
        initPromise = null
        const valid = await instantiateWasmAsync(source, config.baseUrl, validateExports, config.label)
        if (!valid || myGen !== generation) return false
        wasmExports = valid
        autoInitDisabled = false
        return !isDisabled
      }
      if (isDisabled) return false
      if (wasmExports !== null) return true
      if (initPromise !== null) return await initPromise

      autoInitDisabled = false
      const myGen = generation
      const pending = instantiateWasmAsync(
        config.defaultUrl,
        config.baseUrl,
        validateExports,
        config.label,
      ).then((valid) => {
        if (!valid || myGen !== generation) return false
        wasmExports = valid
        return true
      })
      initPromise = pending
      try {
        return await pending
      } finally {
        if (initPromise === pending) {
          initPromise = null
        }
      }
    },

    initSync(bytes: Uint8Array | ArrayBuffer): boolean {
      const valid = instantiateWasmSync(bytes, validateExports)
      if (!valid) return false
      generation += 1
      wasmExports = valid
      initPromise = null
      autoInitDisabled = false
      return true
    },

    tryAutoInitNodeSync,

    getExports(disabled = false): TExports | null {
      if (disabled || disabledForTest) return null
      if (wasmExports === null && !autoInitDisabled) {
        tryAutoInitNodeSync()
      }
      return wasmExports
    },

    peekExports(): TExports | null {
      return wasmExports
    },

    setDisabledForTest(disabled: boolean): void {
      disabledForTest = disabled
    },

    onReset(listener: (exports: TExports) => void): void {
      resetListeners.push(listener)
    },

    reset(): void {
      const current = wasmExports
      if (current !== null) {
        for (let i = 0; i < resetListeners.length; i += 1) {
          resetListeners[i](current)
        }
      }
      generation += 1
      wasmExports = null
      initPromise = null
      autoInitDisabled = true
      disabledForTest = false
    },
  }
}
