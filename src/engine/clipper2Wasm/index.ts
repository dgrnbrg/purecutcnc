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
 * Vendored upstream Boost-1.0 Clipper2 WebAssembly SIMD128 adapter
 * (`src/engine/clipper2Wasm/`), with transparent fallback to JS `clipper-lib`
 * when WASM is unavailable, disabled for test, or coordinates exceed `2^52`.
 */

import ClipperLib from 'clipper-lib'
import type { ClipperPath } from '../toolpaths/types'

export interface ClipperPolyTreeNode {
  IsHole(): boolean
  Contour(): ClipperPath
  Childs(): ClipperPolyTreeNode[]
  m_Childs: ClipperPolyTreeNode[]
}

export interface Clipper2WasmMemoryStats {
  readonly ready: boolean
  readonly simd128Supported: boolean
  readonly byteLength: number
  readonly heapBase: number
  readonly allocatedBytes: number
}

interface Clipper2WasmExports {
  memory: WebAssembly.Memory
  __heap_base: WebAssembly.Global
  wasm_heap_base: () => number
  wasm_allocated_bytes: () => number
  wasm_memory_bytes: () => number
  wasm_alloc: (bytes: number) => number
  wasm_free: (ptr: number) => void
  wasm_clipper_free_result: (resultPtr: number) => void
  wasm_clipper_boolean: (
    subjCoordsPtr: number,
    subjCountsPtr: number,
    subjPathCount: number,
    clipCoordsPtr: number,
    clipCountsPtr: number,
    clipPathCount: number,
    clipType: number,
    fillRule: number,
    outPolyTree: number,
  ) => number
  wasm_clipper_offset: (
    coordsPtr: number,
    countsPtr: number,
    pathCount: number,
    delta: number,
    joinType: number,
    endType: number,
    miterLimit: number,
    arcTolerance: number,
  ) => number
  wasm_clipper_point_in_polygon: (
    x: number,
    y: number,
    coordsPtr: number,
    pointCount: number,
  ) => number
  wasm_clipper_area: (
    coordsPtr: number,
    pointCount: number,
  ) => number
}

/** Minimal valid WASM module containing `f32x4.add` (0xfd 0xe4 0x01) for SIMD128 probing. */
const SIMD128_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x06, 0x01, 0x60, 0x01, 0x7b, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x0b, 0x01, 0x09, 0x00, 0x20, 0x00, 0x20, 0x00, 0xfd, 0xe4, 0x01, 0x0b,
])

const DEFAULT_CLIPPER2_WASM_URL = new URL('./clipper2_simd128.wasm', import.meta.url)

// With CLIPPER2_HI_PRECISION=0, coordinates in [-2^30, +2^30] (+/-10,737 mm at
// DEFAULT_CLIPPER_SCALE=1e5) retain 23 bits of spare IEEE-754 mantissa precision
// and exact int64_t cross-products; larger coordinates cleanly fall back to JS.
const MAX_SAFE_CLIPPER_COORD = 2 ** 30
const DEFAULT_ARCTOLERANCE = 0.25
const DEFAULT_MITER_LIMIT = 2.0
const MAX_SCRATCH_RETAIN_BYTES = 256 * 1024

// WASM ABI clipType constants (0=Union, 1=Intersection, 2=Difference, 3=Xor)
const ABI_CLIP_UNION = 0
const ABI_CLIP_INTERSECTION = 1
const ABI_CLIP_DIFFERENCE = 2
const ABI_CLIP_XOR = 3

// WASM ABI fillRule constants (0=EvenOdd, 1=NonZero, 2=Positive, 3=Negative)
const ABI_FILL_EVEN_ODD = 0
const ABI_FILL_NON_ZERO = 1
const ABI_FILL_POSITIVE = 2
const ABI_FILL_NEGATIVE = 3

let wasmExports: Clipper2WasmExports | null = null
let initPromise: Promise<boolean> | null = null
let cachedSimd128Supported: boolean | null = null
let disabledForTest = false
let autoInitDisabledForTest = false

interface WasmStagingScratch {
  ptr: number
  capBytes: number
}

const stagingScratchMap = new WeakMap<Clipper2WasmExports, WasmStagingScratch>()

function validateSimd128(): boolean {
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

function asValidExports(raw: WebAssembly.Exports): Clipper2WasmExports | null {
  if (
    raw.memory instanceof WebAssembly.Memory
    && typeof raw.wasm_heap_base === 'function'
    && typeof raw.wasm_allocated_bytes === 'function'
    && typeof raw.wasm_memory_bytes === 'function'
    && typeof raw.wasm_alloc === 'function'
    && typeof raw.wasm_free === 'function'
    && typeof raw.wasm_clipper_free_result === 'function'
    && typeof raw.wasm_clipper_boolean === 'function'
    && typeof raw.wasm_clipper_offset === 'function'
    && typeof raw.wasm_clipper_point_in_polygon === 'function'
    && typeof raw.wasm_clipper_area === 'function'
  ) {
    return raw as unknown as Clipper2WasmExports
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
    const proc = (globalThis as { process?: { getBuiltinModule?: (id: string) => unknown } }).process
    const fsSync = proc?.getBuiltinModule?.('node:fs') as { readFileSync?: (path: URL) => Uint8Array } | undefined
    if (fsSync && typeof fsSync.readFileSync === 'function') {
      const buf = fsSync.readFileSync(url)
      const copy = new Uint8Array(buf.byteLength)
      copy.set(buf)
      return copy.buffer
    }
    const fs = await import(/* @vite-ignore */ 'node:fs/promises')
    const buf = await fs.readFile(url)
    return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)
  }
  const response = await fetch(url)
  if (!response.ok) {
    throw new Error(`Failed to fetch Clipper2 WASM (${response.status}): ${url.href}`)
  }
  return await response.arrayBuffer()
}

function instantiateSync(bytes: Uint8Array | ArrayBuffer): boolean {
  if (!validateSimd128()) return false
  try {
    const view = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes)
    const mod = new WebAssembly.Module(new Uint8Array(view))
    const instance = new WebAssembly.Instance(mod, {})
    const valid = asValidExports(instance.exports)
    if (!valid) return false
    wasmExports = valid
    return true
  } catch {
    return false
  }
}

async function instantiateAsync(target: Uint8Array | ArrayBuffer | URL | string): Promise<boolean> {
  if (!validateSimd128()) return false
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
    wasmExports = valid
    return true
  } catch {
    return false
  }
}

function tryAutoInitNodeSync(): boolean {
  if (wasmExports !== null) return true
  if (disabledForTest || autoInitDisabledForTest) return false
  if (DEFAULT_CLIPPER2_WASM_URL.protocol !== 'file:') return false
  try {
    const proc = (globalThis as { process?: { getBuiltinModule?: (id: string) => unknown } }).process
    const fs = proc?.getBuiltinModule?.('node:fs') as { readFileSync?: (path: URL) => Uint8Array } | undefined
    if (!fs || typeof fs.readFileSync !== 'function') return false
    const bytes = fs.readFileSync(DEFAULT_CLIPPER2_WASM_URL)
    return instantiateSync(bytes)
  } catch {
    return false
  }
}

export async function initClipper2Wasm(
  source?: Uint8Array | ArrayBuffer | URL | string,
): Promise<boolean> {
  if (source !== undefined) {
    const ok = await instantiateAsync(source)
    if (ok) {
      autoInitDisabledForTest = false
    }
    return ok && !disabledForTest
  }
  if (disabledForTest) return false
  if (wasmExports !== null) return true
  if (initPromise !== null) return await initPromise

  autoInitDisabledForTest = false
  initPromise = instantiateAsync(DEFAULT_CLIPPER2_WASM_URL)
  try {
    return await initPromise
  } finally {
    initPromise = null
  }
}

export function initClipper2WasmSync(bytes: Uint8Array | ArrayBuffer): boolean {
  const ok = instantiateSync(bytes)
  if (ok) {
    autoInitDisabledForTest = false
  }
  return ok && !disabledForTest
}

export function isClipper2WasmReady(): boolean {
  if (disabledForTest) return false
  if (wasmExports === null && !autoInitDisabledForTest) {
    tryAutoInitNodeSync()
  }
  return wasmExports !== null
}

export function setClipper2WasmDisabledForTest(disabled: boolean): void {
  disabledForTest = disabled
}

export function resetClipper2WasmForTest(): void {
  if (wasmExports !== null) {
    const scratch = stagingScratchMap.get(wasmExports)
    if (scratch && scratch.ptr !== 0) {
      wasmExports.wasm_free(scratch.ptr)
    }
    stagingScratchMap.delete(wasmExports)
  }
  wasmExports = null
  initPromise = null
  disabledForTest = false
  autoInitDisabledForTest = true
}

export function getClipper2WasmMemoryStats(): Clipper2WasmMemoryStats {
  const simd128Supported = validateSimd128()
  const wasm = resolveActiveWasm()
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

function resolveActiveWasm(): Clipper2WasmExports | null {
  if (disabledForTest) return null
  if (wasmExports === null && !autoInitDisabledForTest) {
    tryAutoInitNodeSync()
  }
  return wasmExports
}

function acquireStaging(
  wasm: Clipper2WasmExports,
  neededBytes: number,
): { ptr: number; ephemeral: boolean } | null {
  const aligned = Math.max(16, (neededBytes + 15) & ~15)
  if (aligned > MAX_SCRATCH_RETAIN_BYTES) {
    const ptr = wasm.wasm_alloc(aligned)
    return ptr === 0 ? null : { ptr, ephemeral: true }
  }
  let scratch = stagingScratchMap.get(wasm)
  if (!scratch) {
    scratch = { ptr: 0, capBytes: 0 }
    stagingScratchMap.set(wasm, scratch)
  }
  if (scratch.capBytes < aligned || scratch.ptr === 0) {
    if (scratch.ptr !== 0) {
      wasm.wasm_free(scratch.ptr)
      scratch.ptr = 0
      scratch.capBytes = 0
    }
    const ptr = wasm.wasm_alloc(aligned)
    if (ptr === 0) return null
    scratch.ptr = ptr
    scratch.capBytes = aligned
  }
  return { ptr: scratch.ptr, ephemeral: false }
}

function releaseStaging(
  wasm: Clipper2WasmExports,
  staging: { ptr: number; ephemeral: boolean },
): void {
  if (staging.ephemeral && staging.ptr !== 0) {
    wasm.wasm_free(staging.ptr)
  }
}

function isSafeCoord(value: number, maxCoord: number = MAX_SAFE_CLIPPER_COORD): boolean {
  return Number.isFinite(value) && Math.abs(value) <= maxCoord
}

function pathsStats(
  paths: readonly ClipperPath[],
  maxCoord: number = MAX_SAFE_CLIPPER_COORD,
): { totalPoints: number; safe: boolean } {
  if (!(maxCoord > 0)) return { totalPoints: 0, safe: false }
  let totalPoints = 0
  for (let i = 0; i < paths.length; i += 1) {
    const path = paths[i]
    totalPoints += path.length
    for (let k = 0; k < path.length; k += 1) {
      const pt = path[k]
      if (!isSafeCoord(pt.X, maxCoord) || !isSafeCoord(pt.Y, maxCoord)) {
        return { totalPoints: 0, safe: false }
      }
    }
  }
  return { totalPoints, safe: true }
}

function writePathsIntoMemory(
  memory: WebAssembly.Memory,
  coordsPtr: number,
  countsPtr: number,
  paths: readonly ClipperPath[],
  totalPoints: number,
): void {
  if (paths.length === 0) return
  const counts = new Int32Array(memory.buffer, countsPtr, paths.length)
  const coords = totalPoints > 0
    ? new Float64Array(memory.buffer, coordsPtr, totalPoints * 2)
    : null
  let cIdx = 0
  for (let i = 0; i < paths.length; i += 1) {
    const path = paths[i]
    counts[i] = path.length
    if (coords !== null) {
      for (let k = 0; k < path.length; k += 1) {
        const pt = path[k]
        coords[cIdx++] = pt.X
        coords[cIdx++] = pt.Y
      }
    }
  }
}

function readFlatPathsFromResult(
  memory: WebAssembly.Memory,
  resultPtr: number,
): { paths: ClipperPath[]; succeeded: boolean } {
  const hdr = new Int32Array(memory.buffer, resultPtr, 8)
  const pathCount = hdr[0]
  const totalPoints = hdr[1]
  const coordsPtr = hdr[2] >>> 0
  const countsPtr = hdr[3] >>> 0
  const succeeded = hdr[6] !== 0
  if (!succeeded || pathCount <= 0 || countsPtr === 0) {
    return { paths: [], succeeded }
  }
  const counts = new Int32Array(memory.buffer, countsPtr, pathCount)
  const coords = totalPoints > 0 && coordsPtr !== 0
    ? new Float64Array(memory.buffer, coordsPtr, totalPoints * 2)
    : null
  const out: ClipperPath[] = new Array(pathCount)
  let cIdx = 0
  for (let i = 0; i < pathCount; i += 1) {
    const n = counts[i]
    const path: ClipperPath = new Array(n)
    if (coords !== null) {
      for (let k = 0; k < n; k += 1) {
        const X = coords[cIdx++]
        const Y = coords[cIdx++]
        path[k] = { X, Y }
      }
    }
    out[i] = path
  }
  return { paths: out, succeeded }
}

function makePolyTreeNode(contour: ClipperPath, hole: boolean): ClipperPolyTreeNode {
  const children: ClipperPolyTreeNode[] = []
  return {
    IsHole: () => hole,
    Contour: () => contour,
    Childs: () => children,
    m_Childs: children,
  }
}

function readPolyTreeFromResult(
  memory: WebAssembly.Memory,
  resultPtr: number,
): { root: ClipperPolyTreeNode; succeeded: boolean } {
  const root = makePolyTreeNode([], false)
  const hdr = new Int32Array(memory.buffer, resultPtr, 8)
  const pathCount = hdr[0]
  const totalPoints = hdr[1]
  const coordsPtr = hdr[2] >>> 0
  const countsPtr = hdr[3] >>> 0
  const isHolePtr = hdr[4] >>> 0
  const parentIdxPtr = hdr[5] >>> 0
  const succeeded = hdr[6] !== 0
  if (!succeeded || pathCount <= 0 || countsPtr === 0 || isHolePtr === 0 || parentIdxPtr === 0) {
    return { root, succeeded }
  }
  const counts = new Int32Array(memory.buffer, countsPtr, pathCount)
  const parents = new Int32Array(memory.buffer, parentIdxPtr, pathCount)
  const isHoles = new Uint8Array(memory.buffer, isHolePtr, pathCount)
  const coords = totalPoints > 0 && coordsPtr !== 0
    ? new Float64Array(memory.buffer, coordsPtr, totalPoints * 2)
    : null

  const nodes: ClipperPolyTreeNode[] = new Array(pathCount)
  let cIdx = 0
  for (let i = 0; i < pathCount; i += 1) {
    const n = counts[i]
    const contour: ClipperPath = new Array(n)
    if (coords !== null) {
      for (let k = 0; k < n; k += 1) {
        const X = coords[cIdx++]
        const Y = coords[cIdx++]
        contour[k] = { X, Y }
      }
    }
    nodes[i] = makePolyTreeNode(contour, isHoles[i] !== 0)
  }
  for (let i = 0; i < pathCount; i += 1) {
    const parentIdx = parents[i]
    const parent = parentIdx >= 0 && parentIdx < pathCount ? nodes[parentIdx] : root
    parent.m_Childs.push(nodes[i])
  }
  return { root, succeeded }
}

function mapClipTypeToAbi(clipType: number): number | null {
  switch (clipType) {
    case ClipperLib.ClipType.ctUnion:
      return ABI_CLIP_UNION
    case ClipperLib.ClipType.ctIntersection:
      return ABI_CLIP_INTERSECTION
    case ClipperLib.ClipType.ctDifference:
      return ABI_CLIP_DIFFERENCE
    case ClipperLib.ClipType.ctXor:
      return ABI_CLIP_XOR
    default:
      return null
  }
}

function mapFillTypeToAbi(fillType: number): number | null {
  switch (fillType) {
    case ClipperLib.PolyFillType.pftEvenOdd:
      return ABI_FILL_EVEN_ODD
    case ClipperLib.PolyFillType.pftNonZero:
      return ABI_FILL_NON_ZERO
    case 2: // pftPositive
      return ABI_FILL_POSITIVE
    case 3: // pftNegative
      return ABI_FILL_NEGATIVE
    default:
      return null
  }
}

function runBooleanFallback(
  subjPaths: readonly ClipperPath[],
  clipPaths: readonly ClipperPath[],
  clipType: number,
  subjFillType: number,
  clipFillType: number,
): ClipperPath[] {
  const clipper = new ClipperLib.Clipper()
  if (subjPaths.length > 0) {
    clipper.AddPaths(subjPaths as ClipperPath[], ClipperLib.PolyType.ptSubject, true)
  }
  if (clipPaths.length > 0) {
    clipper.AddPaths(clipPaths as ClipperPath[], ClipperLib.PolyType.ptClip, true)
  }
  const solution = new ClipperLib.Paths()
  clipper.Execute(clipType, solution, subjFillType, clipFillType)
  return solution as ClipperPath[]
}

function runBooleanPolyTreeFallback(
  subjPaths: readonly ClipperPath[],
  clipPaths: readonly ClipperPath[],
  clipType: number,
  subjFillType: number,
  clipFillType: number,
): ClipperPolyTreeNode {
  const clipper = new ClipperLib.Clipper()
  if (subjPaths.length > 0) {
    clipper.AddPaths(subjPaths as ClipperPath[], ClipperLib.PolyType.ptSubject, true)
  }
  if (clipPaths.length > 0) {
    clipper.AddPaths(clipPaths as ClipperPath[], ClipperLib.PolyType.ptClip, true)
  }
  const polyTree = new ClipperLib.PolyTree()
  clipper.Execute(clipType, polyTree, subjFillType, clipFillType)
  return polyTree as unknown as ClipperPolyTreeNode
}

function runBooleanWasmInternal(
  wasm: Clipper2WasmExports,
  subjPaths: readonly ClipperPath[],
  clipPaths: readonly ClipperPath[],
  abiClipType: number,
  abiFillRule: number,
  outPolyTree: boolean,
): { resultPtr: number; staging: { ptr: number; ephemeral: boolean } | null } | null {
  const subjStats = pathsStats(subjPaths)
  const clipStats = pathsStats(clipPaths)
  if (!subjStats.safe || !clipStats.safe) return null

  const totalPoints = subjStats.totalPoints + clipStats.totalPoints
  const totalPaths = subjPaths.length + clipPaths.length
  const coordsBytes = totalPoints * 16
  const countsBytes = totalPaths * 4
  const totalStagingBytes = coordsBytes + countsBytes

  let staging: { ptr: number; ephemeral: boolean } | null = null
  if (totalStagingBytes > 0) {
    staging = acquireStaging(wasm, totalStagingBytes)
    if (!staging) return null
  }

  const basePtr = staging ? staging.ptr : 0
  const subjCoordsPtr = subjStats.totalPoints > 0 ? basePtr : 0
  const clipCoordsPtr = clipStats.totalPoints > 0 ? basePtr + subjStats.totalPoints * 16 : 0
  const subjCountsPtr = subjPaths.length > 0 ? basePtr + coordsBytes : 0
  const clipCountsPtr = clipPaths.length > 0 ? basePtr + coordsBytes + subjPaths.length * 4 : 0

  writePathsIntoMemory(wasm.memory, subjCoordsPtr, subjCountsPtr, subjPaths, subjStats.totalPoints)
  writePathsIntoMemory(wasm.memory, clipCoordsPtr, clipCountsPtr, clipPaths, clipStats.totalPoints)

  const resultPtr = wasm.wasm_clipper_boolean(
    subjCoordsPtr,
    subjCountsPtr,
    subjPaths.length,
    clipCoordsPtr,
    clipCountsPtr,
    clipPaths.length,
    abiClipType,
    abiFillRule,
    outPolyTree ? 1 : 0,
  )
  if (resultPtr === 0) {
    if (staging) releaseStaging(wasm, staging)
    return null
  }
  return { resultPtr, staging }
}

export function executeClipperBooleanWasm(
  subjPaths: readonly ClipperPath[],
  clipPaths: readonly ClipperPath[],
  clipType: number,
  subjFillType: number = ClipperLib.PolyFillType.pftNonZero,
  clipFillType: number = subjFillType,
): ClipperPath[] {
  const wasm = resolveActiveWasm()
  const abiClip = mapClipTypeToAbi(clipType)
  const abiFill = subjFillType === clipFillType ? mapFillTypeToAbi(subjFillType) : null
  if (!wasm || abiClip === null || abiFill === null) {
    return runBooleanFallback(subjPaths, clipPaths, clipType, subjFillType, clipFillType)
  }

  const run = runBooleanWasmInternal(wasm, subjPaths, clipPaths, abiClip, abiFill, false)
  if (!run) {
    return runBooleanFallback(subjPaths, clipPaths, clipType, subjFillType, clipFillType)
  }
  try {
    const parsed = readFlatPathsFromResult(wasm.memory, run.resultPtr)
    if (!parsed.succeeded) {
      return runBooleanFallback(subjPaths, clipPaths, clipType, subjFillType, clipFillType)
    }
    return parsed.paths
  } finally {
    wasm.wasm_clipper_free_result(run.resultPtr)
    if (run.staging) releaseStaging(wasm, run.staging)
  }
}

export function executeClipperBooleanPolyTreeWasm(
  subjPaths: readonly ClipperPath[],
  clipPaths: readonly ClipperPath[],
  clipType: number,
  subjFillType: number = ClipperLib.PolyFillType.pftNonZero,
  clipFillType: number = subjFillType,
): ClipperPolyTreeNode {
  const wasm = resolveActiveWasm()
  const abiClip = mapClipTypeToAbi(clipType)
  const abiFill = subjFillType === clipFillType ? mapFillTypeToAbi(subjFillType) : null
  if (!wasm || abiClip === null || abiFill === null) {
    return runBooleanPolyTreeFallback(subjPaths, clipPaths, clipType, subjFillType, clipFillType)
  }

  const run = runBooleanWasmInternal(wasm, subjPaths, clipPaths, abiClip, abiFill, true)
  if (!run) {
    return runBooleanPolyTreeFallback(subjPaths, clipPaths, clipType, subjFillType, clipFillType)
  }
  try {
    const parsed = readPolyTreeFromResult(wasm.memory, run.resultPtr)
    if (!parsed.succeeded) {
      return runBooleanPolyTreeFallback(subjPaths, clipPaths, clipType, subjFillType, clipFillType)
    }
    return parsed.root
  } finally {
    wasm.wasm_clipper_free_result(run.resultPtr)
    if (run.staging) releaseStaging(wasm, run.staging)
  }
}

function runOffsetFallback(
  paths: readonly ClipperPath[],
  delta: number,
  joinType: number,
  endType: number,
  miterLimit: number,
  arcTolerance: number,
): ClipperPath[] {
  const offset = new ClipperLib.ClipperOffset(miterLimit, arcTolerance)
  offset.AddPaths(paths as ClipperPath[], joinType, endType)
  const solution = new ClipperLib.Paths()
  offset.Execute(solution, delta)
  return solution as ClipperPath[]
}

export function executeClipperOffsetWasm(
  paths: readonly ClipperPath[],
  delta: number,
  joinType: number,
  endType: number = ClipperLib.EndType.etClosedPolygon,
  miterLimit: number = DEFAULT_MITER_LIMIT,
  arcTolerance: number = DEFAULT_ARCTOLERANCE,
): ClipperPath[] {
  if (paths.length === 0) return []
  const effectiveArcTol = Number.isFinite(arcTolerance) && arcTolerance > 0 ? arcTolerance : DEFAULT_ARCTOLERANCE
  const effectiveMiter = Number.isFinite(miterLimit) && miterLimit > 0 ? miterLimit : DEFAULT_MITER_LIMIT

  const wasm = resolveActiveWasm()
  const maxDisplacement = Math.ceil(Math.abs(delta) * Math.max(1, effectiveMiter))
  if (!wasm || !Number.isFinite(delta) || maxDisplacement >= MAX_SAFE_CLIPPER_COORD) {
    return runOffsetFallback(paths, delta, joinType, endType, effectiveMiter, effectiveArcTol)
  }

  const stats = pathsStats(paths, MAX_SAFE_CLIPPER_COORD - maxDisplacement)
  if (!stats.safe || stats.totalPoints === 0) {
    return runOffsetFallback(paths, delta, joinType, endType, effectiveMiter, effectiveArcTol)
  }

  const coordsBytes = stats.totalPoints * 16
  const countsBytes = paths.length * 4
  const staging = acquireStaging(wasm, coordsBytes + countsBytes)
  if (!staging) {
    return runOffsetFallback(paths, delta, joinType, endType, effectiveMiter, effectiveArcTol)
  }

  const coordsPtr = staging.ptr
  const countsPtr = staging.ptr + coordsBytes
  writePathsIntoMemory(wasm.memory, coordsPtr, countsPtr, paths, stats.totalPoints)

  const resultPtr = wasm.wasm_clipper_offset(
    coordsPtr,
    countsPtr,
    paths.length,
    delta,
    joinType,
    endType,
    effectiveMiter,
    effectiveArcTol,
  )
  if (resultPtr === 0) {
    releaseStaging(wasm, staging)
    return runOffsetFallback(paths, delta, joinType, endType, effectiveMiter, effectiveArcTol)
  }

  try {
    const parsed = readFlatPathsFromResult(wasm.memory, resultPtr)
    if (!parsed.succeeded) {
      return runOffsetFallback(paths, delta, joinType, endType, effectiveMiter, effectiveArcTol)
    }
    return parsed.paths
  } finally {
    wasm.wasm_clipper_free_result(resultPtr)
    releaseStaging(wasm, staging)
  }
}

function exactCrossProductSign(ax: number, by: number, bx: number, ay: number): number {
  const p1 = ax * by
  const p2 = bx * ay
  const d = p1 - p2
  const abs1 = Math.abs(p1)
  const abs2 = Math.abs(p2)
  if (abs1 <= Number.MAX_SAFE_INTEGER && abs2 <= Number.MAX_SAFE_INTEGER) {
    return d === 0 ? 0 : d > 0 ? 1 : -1
  }
  const errBound = (abs1 + abs2) * 4.440892098500626e-16
  if (Math.abs(d) > errBound) {
    return d > 0 ? 1 : -1
  }
  const bigD = BigInt(ax) * BigInt(by) - BigInt(bx) * BigInt(ay)
  return bigD === 0n ? 0 : bigD > 0n ? 1 : -1
}

export function pointInPolygonWasmScalar(
  px: number,
  py: number,
  path: readonly { readonly X: number; readonly Y: number }[],
): number {
  const cnt = path.length
  if (cnt < 3) return 0
  let result = 0
  const x0 = Math.round(path[0].X)
  const y0 = Math.round(path[0].Y)
  let ix = x0
  let iy = y0
  for (let i = 1; i <= cnt; i += 1) {
    let nx: number
    let ny: number
    if (i === cnt) {
      nx = x0
      ny = y0
    } else {
      const pNext = path[i]
      nx = Math.round(pNext.X)
      ny = Math.round(pNext.Y)
    }
    if (ny === py) {
      if (nx === px || (iy === py && ((nx > px) === (ix < px)))) {
        return -1
      }
    }
    if ((iy < py) !== (ny < py)) {
      if (ix >= px) {
        if (nx > px) {
          result = 1 - result
        } else {
          const s = exactCrossProductSign(ix - px, ny - py, nx - px, iy - py)
          if (s === 0) return -1
          if ((s > 0) === (ny > iy)) result = 1 - result
        }
      } else if (nx > px) {
        const s = exactCrossProductSign(ix - px, ny - py, nx - px, iy - py)
        if (s === 0) return -1
        if ((s > 0) === (ny > iy)) result = 1 - result
      }
    }
    ix = nx
    iy = ny
  }
  return result
}

export function pointInPolygonWasm(
  point: { readonly X: number; readonly Y: number },
  path: readonly { readonly X: number; readonly Y: number }[],
): number {
  return pointInPolygonWasmScalar(Math.round(point.X), Math.round(point.Y), path)
}

export function clipperAreaWasm(
  path: readonly { readonly X: number; readonly Y: number }[],
): number {
  const cnt = path.length
  if (cnt < 3) return 0
  // Origin-shift relative to path[0] so coordinates up to 2^52 retain exact
  // IEEE-754 double precision without per-ring WASM FFI marshaling.
  const x0 = path[0].X
  const y0 = path[0].Y
  let a = 0
  for (let i = 0, j = cnt - 1; i < cnt; j = i, i += 1) {
    const xi = path[i].X - x0
    const yi = path[i].Y - y0
    const xj = path[j].X - x0
    const yj = path[j].Y - y0
    a += (xj + xi) * (yj - yi)
  }
  return -a * 0.5
}
