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

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

import {
  createSimdWasmController,
  createWasmScratchArena,
  getWasmBaseMemoryStats,
  hasWasmExports,
  instantiateWasmSync,
  loadWasmBytes,
  validateSimd128,
  withWasmScratch,
  type WasmHeapExports,
} from './wasmLoader'

const MESH_WASM_URL = new URL('./meshSimdWasm/mesh_kernel_simd128.wasm', import.meta.url)
const MESH_WASM_BYTES = readFileSync(MESH_WASM_URL)

function makeController(
  requiredExports: readonly string[] = [
    'wasm_heap_base',
    'wasm_allocated_bytes',
    'wasm_alloc',
    'wasm_free',
  ],
) {
  return createSimdWasmController<WasmHeapExports>({
    defaultUrl: MESH_WASM_URL,
    baseUrl: import.meta.url,
    label: 'Test WASM',
    requiredExports,
  })
}

test('reset() invalidates in-flight initAsync() and initAsync(source) without resurrecting exports', async () => {
  const ctrl = makeController()

  const p1 = ctrl.initAsync()
  ctrl.reset()
  const ok1 = await p1
  assert.equal(ok1, false)
  assert.equal(ctrl.peekExports(), null)
  assert.equal(ctrl.getExports(), null, 'autoInitDisabled stays true after reset()')

  const p2 = ctrl.initAsync(MESH_WASM_BYTES)
  ctrl.reset()
  const ok2 = await p2
  assert.equal(ok2, false)
  assert.equal(ctrl.peekExports(), null)
})

test('overlapping initAsync() -> reset() -> initAsync() resolves the newer init without clobbering initPromise', async () => {
  const ctrl = makeController()

  const stale = ctrl.initAsync()
  ctrl.reset()
  const freshA = ctrl.initAsync()
  const freshB = ctrl.initAsync()

  const [staleOk, freshAOk, freshBOk] = await Promise.all([stale, freshA, freshB])
  assert.equal(staleOk, false)
  assert.equal(freshAOk, true)
  assert.equal(freshBOk, true)
  assert.notEqual(ctrl.peekExports(), null)
})

test('initSync() supersedes an in-flight initAsync() so the stale async instance cannot overwrite it', async () => {
  const ctrl = makeController()

  const stale = ctrl.initAsync()
  assert.equal(ctrl.initSync(MESH_WASM_BYTES), true)
  const syncExports = ctrl.peekExports()
  assert.notEqual(syncExports, null)

  const staleOk = await stale
  assert.equal(staleOk, false)
  assert.equal(ctrl.peekExports(), syncExports)
})

test('loadWasmBytes / instantiateWasmSync handle sub-views, invalid bytes, missing exports, and memory stats', async () => {
  assert.equal(validateSimd128(), true)

  // Non-zero byteOffset sub-view
  const padded = new Uint8Array(MESH_WASM_BYTES.byteLength + 32)
  padded.set(MESH_WASM_BYTES, 17)
  const subView = padded.subarray(17, 17 + MESH_WASM_BYTES.byteLength)

  const copiedBuf = await loadWasmBytes(subView, import.meta.url, 'sub-view')
  assert.equal(copiedBuf.byteLength, MESH_WASM_BYTES.byteLength)

  const validExports = instantiateWasmSync(subView, (raw) =>
    hasWasmExports(raw, ['wasm_heap_base', 'wasm_allocated_bytes'])
      ? (raw as unknown as WasmHeapExports)
      : null,
  )
  assert.notEqual(validExports, null)

  const missingExports = instantiateWasmSync(subView, (raw) =>
    hasWasmExports(raw, ['wasm_heap_base', 'nonexistent_export_fn'])
      ? (raw as unknown as WasmHeapExports)
      : null,
  )
  assert.equal(missingExports, null)

  const invalidBytes = instantiateWasmSync(new Uint8Array([0, 1, 2, 3]), () => validExports)
  assert.equal(invalidBytes, null)

  const emptyStats = getWasmBaseMemoryStats(null)
  assert.equal(emptyStats.ready, false)
  assert.equal(emptyStats.byteLength, 0)

  const activeStats = getWasmBaseMemoryStats(validExports)
  assert.equal(activeStats.ready, true)
  assert.equal(activeStats.simd128Supported, true)
  assert.ok(activeStats.byteLength > 0)
  assert.ok(activeStats.heapBase > 0)
})

test('withWasmScratch, createWasmScratchArena, setDisabledForTest, and onReset manage scratch lifecycle cleanly', async () => {
  let resetCalls = 0
  const ctrl = makeController()
  const arena = createWasmScratchArena<WasmHeapExports, Int32Array>(() => ctrl.peekExports(), {
    retainMaxBytes: 1024,
    minCapacityBytes: 64,
  })
  ctrl.onReset((exports) => {
    resetCalls += 1
    arena.freeRetained(exports)
  })

  ctrl.setDisabledForTest(true)
  assert.equal(ctrl.getExports(), null)
  assert.equal(await ctrl.initAsync(), false)

  ctrl.setDisabledForTest(false)
  assert.equal(await ctrl.initAsync(), true)
  const wasm = ctrl.getExports()!
  const baseline = wasm.wasm_allocated_bytes()

  const sum = withWasmScratch(wasm, 16, (ptr) => {
    const view = new Int32Array(wasm.memory.buffer, ptr, 4)
    view.set([10, 20, 30, 40])
    return view[0] + view[1] + view[2] + view[3]
  })
  assert.equal(sum, 100)
  assert.equal(wasm.wasm_allocated_bytes(), baseline)

  // Retained region stays within retainMaxBytes and refreshes views across memory.grow().
  const r1 = arena.acquire(64)!
  assert.equal(r1.ephemeral, false)
  const v1 = arena.refreshView(r1, (buf, ptr) => new Int32Array(buf, ptr, 4))
  v1[0] = 42
  const oldBuf = wasm.memory.buffer
  wasm.memory.grow(1)
  assert.notEqual(wasm.memory.buffer, oldBuf)
  const v2 = arena.refreshView(r1, (buf, ptr) => new Int32Array(buf, ptr, 4))
  assert.notEqual(v2, v1)
  assert.equal(v2[0], 42)
  arena.release(r1)
  const afterRetained = wasm.wasm_allocated_bytes()
  assert.ok(afterRetained > baseline)

  // Oversized allocation above retainMaxBytes is ephemeral and freed on release().
  const rBig = arena.acquire(2048)!
  assert.equal(rBig.ephemeral, true)
  assert.ok(wasm.wasm_allocated_bytes() > afterRetained)
  arena.release(rBig)
  assert.equal(wasm.wasm_allocated_bytes(), afterRetained)

  ctrl.reset()
  assert.equal(resetCalls, 1)
  assert.equal(wasm.wasm_allocated_bytes(), baseline)
})
