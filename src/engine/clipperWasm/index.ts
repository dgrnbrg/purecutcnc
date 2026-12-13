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
 * Seam 4 — Single Polygon-Engine Adapter (`src/engine/clipperWasm/`).
 *
 * Encapsulates the arena-allocated native-`i64` WebAssembly Clipper2 kernel
 * (`clipper2_kernel.wasm`) behind a typed adapter with:
 * - Contiguous `Int32Array` contour packing (`[contourCount, len0, x0, y0, ...]`)
 *   for coordinates within `±2e9` scaled units, and automatic `BigInt64Array`
 *   promotion when any coordinate exceeds `WASM_I32_SAFE_LIMIT`.
 * - Chained in-WASM pipelines (`runSweptUnionWasm`, `runRestCoveragePipelineWasm`,
 *   `runSplitRestRegionsWasm`, `runInsetRingLoopWasm`, `runLevelInsetTreeWasm`)
 *   that allocate zero intermediate `{X, Y}` JS objects between stages.
 * - Automatic `clipper-lib` fallback when WASM is uninitialized, unavailable,
 *   corrupted, or forced off for differential testing.
 */

import ClipperLib from 'clipper-lib'
import type { ClipperPath } from '../toolpaths/types'

export const CLIPPER_WASM_CLIP_TYPE = {
  Intersection: 0,
  Union: 1,
  Difference: 2,
  Xor: 3,
} as const

export const CLIPPER_WASM_FILL_TYPE = {
  EvenOdd: 0,
  NonZero: 1,
  Positive: 2,
  Negative: 3,
} as const

export const CLIPPER_WASM_JOIN_TYPE = {
  Square: 0,
  Round: 1,
  Miter: 2,
} as const

export const CLIPPER_WASM_END_TYPE = {
  OpenSquare: 0,
  OpenRound: 1,
  OpenButt: 2,
  ClosedLine: 3,
  ClosedPolygon: 4,
} as const

export type ClipperClipType = (typeof CLIPPER_WASM_CLIP_TYPE)[keyof typeof CLIPPER_WASM_CLIP_TYPE]
export type ClipperPolyFillType = (typeof CLIPPER_WASM_FILL_TYPE)[keyof typeof CLIPPER_WASM_FILL_TYPE]
export type ClipperJoinType = (typeof CLIPPER_WASM_JOIN_TYPE)[keyof typeof CLIPPER_WASM_JOIN_TYPE]
export type ClipperEndType = (typeof CLIPPER_WASM_END_TYPE)[keyof typeof CLIPPER_WASM_END_TYPE]

/** Coordinates with `|v| <= 2e9` fit safely in signed 32-bit integer packing. */
export const WASM_I32_SAFE_LIMIT = 2_000_000_000

export interface ClipperPolyRegion {
  outer: ClipperPath
  islands: ClipperPath[]
}

export interface ClipperWasmMemoryStats {
  ready: boolean
  forcedOff: boolean
  byteLength: number
  heapBase: number
  arenaUsed: number
}

interface ClipperWasmExports {
  memory: WebAssembly.Memory
  __heap_base: WebAssembly.Global
  wasm_heap_base: () => number
  wasm_arena_used: () => number
  wasm_arena_reset: () => void
  wasm_arena_alloc: (bytes: number) => number
  wasm_boolean_i32: (
    clipType: number,
    subjFill: number,
    clipFill: number,
    subjPtr: number,
    clipPtr: number,
  ) => number
  wasm_boolean_i64: (
    clipType: number,
    subjFill: number,
    clipFill: number,
    subjPtr: number,
    clipPtr: number,
  ) => number
  wasm_boolean_polytree_i32: (
    clipType: number,
    subjFill: number,
    clipFill: number,
    subjPtr: number,
    clipPtr: number,
  ) => number
  wasm_offset_i32: (
    joinType: number,
    endType: number,
    delta: number,
    miterLimit: number,
    arcTolerance: number,
    pathsPtr: number,
  ) => number
  wasm_offset_i64: (
    joinType: number,
    endType: number,
    delta: number,
    miterLimit: number,
    arcTolerance: number,
    pathsPtr: number,
  ) => number
  wasm_point_in_polygon_i32: (x: number, y: number, pathsPtr: number) => number
  wasm_swept_union_i32: (
    groupCount: number,
    radiiPtr: number,
    groupsPtr: number,
    arcTol: number,
  ) => number
  wasm_rest_coverage_step_i32: (
    prevSweptPtr: number,
    eligiblePtr: number,
    centresPtr: number,
    toolRadiusScaled: number,
    sweepTolScaled: number,
  ) => number
  wasm_split_rest_regions_i32: (
    restPtr: number,
    clearanceScaled: number,
    expansionScaled: number,
  ) => number
  wasm_inset_ring_loop_i32: (
    basePtr: number,
    initialInsetScaled: number,
    stepoverScaled: number,
    maxRings: number,
    outerJoin: number,
    islandJoin: number,
  ) => number
  wasm_level_inset_tree_i32: (
    silhouettePtr: number,
    keepOutPtr: number,
    decimationMarginScaled: number,
    initialInsetScaled: number,
    stepoverScaled: number,
    maxRings: number,
    outerJoin: number,
    islandJoin: number,
  ) => number
}

const DEFAULT_WASM_URL = new URL('./clipper2_kernel.wasm', import.meta.url)

let wasmExports: ClipperWasmExports | null = null
let initPromise: Promise<boolean> | null = null
let forcedOffForTest = false
let autoInitDisabledForTest = false

function tryAutoInitNodeWasmSync(): void {
  if (wasmExports !== null || autoInitDisabledForTest || DEFAULT_WASM_URL.protocol !== 'file:') {
    return
  }
  autoInitDisabledForTest = true
  try {
    const proc = (globalThis as { process?: { getBuiltinModule?: (id: string) => unknown } }).process
    const fs = proc?.getBuiltinModule?.('node:fs') as { readFileSync?: (path: URL) => Uint8Array } | undefined
    if (!fs || typeof fs.readFileSync !== 'function') return
    const bytes = fs.readFileSync(DEFAULT_WASM_URL)
    initClipperWasmSync(bytes)
  } catch {
    // Keep JS clipper-lib fallback when Node builtin fs or WASM bytes are unavailable.
  }
}

function asValidExports(raw: WebAssembly.Exports): ClipperWasmExports | null {
  if (
    raw.memory instanceof WebAssembly.Memory
    && typeof raw.wasm_arena_reset === 'function'
    && typeof raw.wasm_arena_alloc === 'function'
    && typeof raw.wasm_boolean_i32 === 'function'
    && typeof raw.wasm_boolean_i64 === 'function'
    && typeof raw.wasm_offset_i32 === 'function'
    && typeof raw.wasm_offset_i64 === 'function'
    && typeof raw.wasm_swept_union_i32 === 'function'
    && typeof raw.wasm_rest_coverage_step_i32 === 'function'
    && typeof raw.wasm_split_rest_regions_i32 === 'function'
    && typeof raw.wasm_inset_ring_loop_i32 === 'function'
  ) {
    return raw as unknown as ClipperWasmExports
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

/**
 * Initialize the WASM Clipper2 kernel. Safe to call repeatedly; returns `false`
 * (never throws) if WASM compilation/instantiation fails, enabling transparent
 * fallback to JS `clipper-lib`.
 */
export async function initClipperWasm(
  source?: Uint8Array | ArrayBuffer | URL | string,
): Promise<boolean> {
  if (source === undefined && wasmExports !== null) {
    return true
  }
  if (source === undefined && initPromise !== null) {
    return await initPromise
  }
  if (source === undefined) {
    autoInitDisabledForTest = false
  }

  const run = (async (): Promise<boolean> => {
    try {
      const target = source ?? DEFAULT_WASM_URL
      let instance: WebAssembly.Instance
      if (
        typeof WebAssembly.instantiateStreaming === 'function'
        && (target instanceof URL || typeof target === 'string')
      ) {
        const url = target instanceof URL ? target : new URL(target, import.meta.url)
        if (url.protocol !== 'file:') {
          try {
            const response = await fetch(url)
            if (!response.ok) {
              throw new Error(`HTTP ${response.status}`)
            }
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
      if (!valid) {
        wasmExports = null
        return false
      }
      wasmExports = valid
      wasmExports.wasm_arena_reset()
      autoInitDisabledForTest = false
      return true
    } catch {
      wasmExports = null
      if (source !== undefined) autoInitDisabledForTest = true
      return false
    }
  })()

  if (source === undefined) {
    initPromise = run
    const ok = await run
    if (!ok) {
      initPromise = null
    }
    return ok
  }
  initPromise = null
  return await run
}

/**
 * Synchronous instantiation helper when raw `.wasm` bytes are already in memory.
 * Returns `false` if bytes are invalid/corrupted.
 */
export function initClipperWasmSync(bytes: Uint8Array | ArrayBuffer): boolean {
  try {
    const view = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes)
    const mod = new WebAssembly.Module(new Uint8Array(view))
    const instance = new WebAssembly.Instance(mod, {})
    const valid = asValidExports(instance.exports)
    if (!valid) {
      wasmExports = null
      initPromise = null
      return false
    }
    wasmExports = valid
    wasmExports.wasm_arena_reset()
    autoInitDisabledForTest = false
    initPromise = Promise.resolve(true)
    return true
  } catch {
    wasmExports = null
    autoInitDisabledForTest = true
    initPromise = null
    return false
  }
}

export function isClipperWasmReady(): boolean {
  return !forcedOffForTest && wasmExports !== null
}

export function setClipperWasmForcedOffForTest(off: boolean): void {
  forcedOffForTest = off
}

export function resetClipperWasmForTest(): void {
  wasmExports = null
  initPromise = null
  forcedOffForTest = false
  autoInitDisabledForTest = true
}

export function getClipperWasmMemoryStats(): ClipperWasmMemoryStats | null {
  if (!wasmExports) return null
  return {
    ready: !forcedOffForTest,
    forcedOff: forcedOffForTest,
    byteLength: wasmExports.memory.buffer.byteLength,
    heapBase: wasmExports.wasm_heap_base(),
    arenaUsed: wasmExports.wasm_arena_used(),
  }
}

function activeExports(): ClipperWasmExports | null {
  if (forcedOffForTest) return null
  if (wasmExports === null && !autoInitDisabledForTest && DEFAULT_WASM_URL.protocol === 'file:') {
    tryAutoInitNodeWasmSync()
  }
  return wasmExports
}

/* -------------------------------------------------------------------------- */
/* Contiguous Int32Array / BigInt64Array contour packing                      */
/* -------------------------------------------------------------------------- */

export function pathsExceedI32Limit(paths: readonly ClipperPath[]): boolean {
  for (let i = 0; i < paths.length; i += 1) {
    const path = paths[i]
    for (let j = 0; j < path.length; j += 1) {
      const pt = path[j]
      if (
        !Number.isSafeInteger(pt.X)
        || !Number.isSafeInteger(pt.Y)
        || Math.abs(pt.X) > WASM_I32_SAFE_LIMIT
        || Math.abs(pt.Y) > WASM_I32_SAFE_LIMIT
      ) {
        return true
      }
    }
  }
  return false
}

function canUseWasmI64(paths: readonly ClipperPath[]): boolean {
  for (let i = 0; i < paths.length; i += 1) {
    const path = paths[i]
    for (let j = 0; j < path.length; j += 1) {
      const pt = path[j]
      if (!Number.isSafeInteger(pt.X) || !Number.isSafeInteger(pt.Y)) {
        return false
      }
    }
  }
  return true
}

export function packClipperPathsI32(paths: readonly ClipperPath[]): Int32Array {
  let words = 1
  for (let i = 0; i < paths.length; i += 1) {
    words += 1 + paths[i].length * 2
  }
  const out = new Int32Array(words)
  let idx = 0
  out[idx++] = paths.length
  for (let i = 0; i < paths.length; i += 1) {
    const path = paths[i]
    out[idx++] = path.length
    for (let j = 0; j < path.length; j += 1) {
      const pt = path[j]
      out[idx++] = Math.round(pt.X) | 0
      out[idx++] = Math.round(pt.Y) | 0
    }
  }
  return out
}

export function unpackClipperPathsI32(
  buf: Int32Array,
  startOffset = 0,
): { paths: ClipperPath[]; nextOffset: number } {
  let idx = startOffset
  const count = buf[idx++]
  const paths: ClipperPath[] = new Array(Math.max(0, count))
  for (let i = 0; i < count; i += 1) {
    const len = buf[idx++]
    const ring: ClipperPath = new Array(Math.max(0, len))
    for (let j = 0; j < len; j += 1) {
      const X = buf[idx++]
      const Y = buf[idx++]
      ring[j] = { X, Y }
    }
    paths[i] = ring
  }
  return { paths, nextOffset: idx }
}

export function packClipperPathsI64(paths: readonly ClipperPath[]): BigInt64Array {
  let words = 1
  for (let i = 0; i < paths.length; i += 1) {
    words += 1 + paths[i].length * 2
  }
  const out = new BigInt64Array(words)
  let idx = 0
  out[idx++] = BigInt(paths.length)
  for (let i = 0; i < paths.length; i += 1) {
    const path = paths[i]
    out[idx++] = BigInt(path.length)
    for (let j = 0; j < path.length; j += 1) {
      const pt = path[j]
      out[idx++] = BigInt(Math.round(pt.X))
      out[idx++] = BigInt(Math.round(pt.Y))
    }
  }
  return out
}

export function unpackClipperPathsI64(
  buf: BigInt64Array,
  startOffset = 0,
): { paths: ClipperPath[]; nextOffset: number } {
  let idx = startOffset
  const count = Number(buf[idx++])
  const paths: ClipperPath[] = new Array(Math.max(0, count))
  for (let i = 0; i < count; i += 1) {
    const len = Number(buf[idx++])
    const ring: ClipperPath = new Array(Math.max(0, len))
    for (let j = 0; j < len; j += 1) {
      const X = Number(buf[idx++])
      const Y = Number(buf[idx++])
      ring[j] = { X, Y }
    }
    paths[i] = ring
  }
  return { paths, nextOffset: idx }
}

function writeI32ToArena(wasm: ClipperWasmExports, arr: Int32Array): number {
  const ptr = wasm.wasm_arena_alloc(arr.byteLength)
  if (ptr === 0) throw new Error('WASM arena allocation failed')
  new Int32Array(wasm.memory.buffer, ptr, arr.length).set(arr)
  return ptr
}

function writeI64ToArena(wasm: ClipperWasmExports, arr: BigInt64Array): number {
  const ptr = wasm.wasm_arena_alloc(arr.byteLength)
  if (ptr === 0) throw new Error('WASM arena allocation failed')
  new BigInt64Array(wasm.memory.buffer, ptr, arr.length).set(arr)
  return ptr
}

function unpackPolyTreeRegionsI32(
  buf: Int32Array,
  startOffset = 0,
): { regions: ClipperPolyRegion[]; nextOffset: number } {
  let idx = startOffset
  const regionCount = buf[idx++]
  const regions: ClipperPolyRegion[] = new Array(Math.max(0, regionCount))
  for (let r = 0; r < regionCount; r += 1) {
    const islandCount = buf[idx++]
    const outerLen = buf[idx++]
    const outer: ClipperPath = new Array(Math.max(0, outerLen))
    for (let k = 0; k < outerLen; k += 1) {
      outer[k] = { X: buf[idx++], Y: buf[idx++] }
    }
    const islands: ClipperPath[] = new Array(Math.max(0, islandCount))
    for (let h = 0; h < islandCount; h += 1) {
      const hLen = buf[idx++]
      const hole: ClipperPath = new Array(Math.max(0, hLen))
      for (let k = 0; k < hLen; k += 1) {
        hole[k] = { X: buf[idx++], Y: buf[idx++] }
      }
      islands[h] = hole
    }
    regions[r] = { outer, islands }
  }
  return { regions, nextOffset: idx }
}

/* -------------------------------------------------------------------------- */
/* JS clipper-lib fallback helpers                                            */
/* -------------------------------------------------------------------------- */

type JsClipType = Parameters<InstanceType<typeof ClipperLib.Clipper>['Execute']>[0]
type JsPolyFillType = Parameters<InstanceType<typeof ClipperLib.Clipper>['Execute']>[2]
type JsJoinType = Parameters<InstanceType<typeof ClipperLib.ClipperOffset>['AddPaths']>[1]
type JsEndType = Parameters<InstanceType<typeof ClipperLib.ClipperOffset>['AddPaths']>[2]

function jsBooleanOp(
  subjectPaths: readonly ClipperPath[],
  clipPaths: readonly ClipperPath[],
  clipType: ClipperClipType,
  subjectFillType: ClipperPolyFillType,
  clipFillType: ClipperPolyFillType,
): ClipperPath[] {
  if (subjectPaths.length === 0 && clipPaths.length === 0) return []
  const clipper = new ClipperLib.Clipper()
  if (subjectPaths.length > 0) {
    clipper.AddPaths(subjectPaths as ClipperPath[], ClipperLib.PolyType.ptSubject, true)
  }
  if (clipPaths.length > 0) {
    clipper.AddPaths(clipPaths as ClipperPath[], ClipperLib.PolyType.ptClip, true)
  }
  const solution = new ClipperLib.Paths()
  clipper.Execute(
    clipType as unknown as JsClipType,
    solution,
    subjectFillType as unknown as JsPolyFillType,
    clipFillType as unknown as JsPolyFillType,
  )
  return solution as ClipperPath[]
}

interface JsPolyNode {
  IsHole(): boolean
  Contour(): ClipperPath
  Childs?: () => JsPolyNode[]
  m_Childs?: JsPolyNode[]
}

function collectJsPolyRegions(node: JsPolyNode, out: ClipperPolyRegion[]): void {
  const children = node.Childs ? node.Childs() : (node.m_Childs ?? [])
  const contour = node.Contour()
  if (contour.length >= 3 && !node.IsHole()) {
    const islands = children
      .filter((child) => child.IsHole() && child.Contour().length >= 3)
      .map((child) => child.Contour())
    out.push({ outer: contour, islands })
  }
  for (let i = 0; i < children.length; i += 1) {
    collectJsPolyRegions(children[i], out)
  }
}

function jsBooleanOpPolyTree(
  subjectPaths: readonly ClipperPath[],
  clipPaths: readonly ClipperPath[],
  clipType: ClipperClipType,
  subjectFillType: ClipperPolyFillType,
  clipFillType: ClipperPolyFillType,
): ClipperPolyRegion[] {
  if (subjectPaths.length === 0 && clipPaths.length === 0) return []
  const clipper = new ClipperLib.Clipper()
  if (subjectPaths.length > 0) {
    clipper.AddPaths(subjectPaths as ClipperPath[], ClipperLib.PolyType.ptSubject, true)
  }
  if (clipPaths.length > 0) {
    clipper.AddPaths(clipPaths as ClipperPath[], ClipperLib.PolyType.ptClip, true)
  }
  const tree = new ClipperLib.PolyTree()
  clipper.Execute(
    clipType as unknown as JsClipType,
    tree,
    subjectFillType as unknown as JsPolyFillType,
    clipFillType as unknown as JsPolyFillType,
  )
  const regions: ClipperPolyRegion[] = []
  collectJsPolyRegions(tree as unknown as JsPolyNode, regions)
  return regions
}

function jsOffsetPolygons(
  paths: readonly ClipperPath[],
  delta: number,
  joinType: ClipperJoinType,
  endType: ClipperEndType,
  miterLimit: number,
  arcTolerance: number,
): ClipperPath[] {
  if (paths.length === 0) return []
  const offsetter = new ClipperLib.ClipperOffset(miterLimit, arcTolerance)
  offsetter.AddPaths(
    paths as ClipperPath[],
    joinType as unknown as JsJoinType,
    endType as unknown as JsEndType,
  )
  const solution = new ClipperLib.Paths()
  offsetter.Execute(solution, delta)
  return solution as ClipperPath[]
}

/* -------------------------------------------------------------------------- */
/* Core Seam 4 Operations                                                     */
/* -------------------------------------------------------------------------- */

export function booleanOp(
  subjectPaths: readonly ClipperPath[],
  clipPaths: readonly ClipperPath[],
  clipType: ClipperClipType,
  subjectFillType: ClipperPolyFillType = CLIPPER_WASM_FILL_TYPE.NonZero,
  clipFillType: ClipperPolyFillType = CLIPPER_WASM_FILL_TYPE.NonZero,
): ClipperPath[] {
  if (subjectPaths.length === 0 && clipPaths.length === 0) return []
  const wasm = activeExports()
  if (!wasm) {
    return jsBooleanOp(subjectPaths, clipPaths, clipType, subjectFillType, clipFillType)
  }
  const needsI64 = pathsExceedI32Limit(subjectPaths) || pathsExceedI32Limit(clipPaths)
  if (needsI64 && (!canUseWasmI64(subjectPaths) || !canUseWasmI64(clipPaths))) {
    return jsBooleanOp(subjectPaths, clipPaths, clipType, subjectFillType, clipFillType)
  }

  wasm.wasm_arena_reset()
  try {
    if (needsI64) {
      const sArr = packClipperPathsI64(subjectPaths)
      const cArr = packClipperPathsI64(clipPaths)
      const sPtr = writeI64ToArena(wasm, sArr)
      const cPtr = writeI64ToArena(wasm, cArr)
      const outPtr = wasm.wasm_boolean_i64(clipType, subjectFillType, clipFillType, sPtr, cPtr)
      const view = new BigInt64Array(wasm.memory.buffer, outPtr)
      return unpackClipperPathsI64(view, 0).paths
    }
    const sArr = packClipperPathsI32(subjectPaths)
    const cArr = packClipperPathsI32(clipPaths)
    const sPtr = writeI32ToArena(wasm, sArr)
    const cPtr = writeI32ToArena(wasm, cArr)
    const outPtr = wasm.wasm_boolean_i32(clipType, subjectFillType, clipFillType, sPtr, cPtr)
    const view = new Int32Array(wasm.memory.buffer, outPtr)
    return unpackClipperPathsI32(view, 0).paths
  } finally {
    wasm.wasm_arena_reset()
  }
}

export function booleanOpPolyTree(
  subjectPaths: readonly ClipperPath[],
  clipPaths: readonly ClipperPath[],
  clipType: ClipperClipType,
  subjectFillType: ClipperPolyFillType = CLIPPER_WASM_FILL_TYPE.NonZero,
  clipFillType: ClipperPolyFillType = CLIPPER_WASM_FILL_TYPE.NonZero,
): ClipperPolyRegion[] {
  if (subjectPaths.length === 0 && clipPaths.length === 0) return []
  const wasm = activeExports()
  if (!wasm || pathsExceedI32Limit(subjectPaths) || pathsExceedI32Limit(clipPaths)) {
    return jsBooleanOpPolyTree(subjectPaths, clipPaths, clipType, subjectFillType, clipFillType)
  }

  wasm.wasm_arena_reset()
  try {
    const sArr = packClipperPathsI32(subjectPaths)
    const cArr = packClipperPathsI32(clipPaths)
    const sPtr = writeI32ToArena(wasm, sArr)
    const cPtr = writeI32ToArena(wasm, cArr)
    const outPtr = wasm.wasm_boolean_polytree_i32(clipType, subjectFillType, clipFillType, sPtr, cPtr)
    const view = new Int32Array(wasm.memory.buffer, outPtr)
    return unpackPolyTreeRegionsI32(view, 0).regions
  } finally {
    wasm.wasm_arena_reset()
  }
}

export function offsetPolygons(
  paths: readonly ClipperPath[],
  delta: number,
  joinType: ClipperJoinType = CLIPPER_WASM_JOIN_TYPE.Miter,
  endType: ClipperEndType = CLIPPER_WASM_END_TYPE.ClosedPolygon,
  miterLimit = 2,
  arcTolerance = 0.25,
): ClipperPath[] {
  if (paths.length === 0) return []
  if (Math.abs(delta) <= 1e-9 && endType === CLIPPER_WASM_END_TYPE.ClosedPolygon) {
    return paths.map((p) => p.map((pt) => ({ X: pt.X, Y: pt.Y })))
  }
  const wasm = activeExports()
  if (!wasm) {
    return jsOffsetPolygons(paths, delta, joinType, endType, miterLimit, arcTolerance)
  }
  const needsI64 = pathsExceedI32Limit(paths)
  if (needsI64 && !canUseWasmI64(paths)) {
    return jsOffsetPolygons(paths, delta, joinType, endType, miterLimit, arcTolerance)
  }

  wasm.wasm_arena_reset()
  try {
    if (needsI64) {
      const pArr = packClipperPathsI64(paths)
      const pPtr = writeI64ToArena(wasm, pArr)
      const outPtr = wasm.wasm_offset_i64(joinType, endType, delta, miterLimit, arcTolerance, pPtr)
      const view = new BigInt64Array(wasm.memory.buffer, outPtr)
      return unpackClipperPathsI64(view, 0).paths
    }
    const pArr = packClipperPathsI32(paths)
    const pPtr = writeI32ToArena(wasm, pArr)
    const outPtr = wasm.wasm_offset_i32(joinType, endType, delta, miterLimit, arcTolerance, pPtr)
    const view = new Int32Array(wasm.memory.buffer, outPtr)
    return unpackClipperPathsI32(view, 0).paths
  } finally {
    wasm.wasm_arena_reset()
  }
}

export function unionPathsWasm(
  paths: readonly ClipperPath[],
  fillType: ClipperPolyFillType = CLIPPER_WASM_FILL_TYPE.NonZero,
): ClipperPath[] {
  if (paths.length === 0) return []
  return booleanOp(paths, [], CLIPPER_WASM_CLIP_TYPE.Union, fillType, fillType)
}

export function differencePathsWasm(
  subjectPaths: readonly ClipperPath[],
  clipPaths: readonly ClipperPath[],
  fillType: ClipperPolyFillType = CLIPPER_WASM_FILL_TYPE.NonZero,
): ClipperPath[] {
  if (subjectPaths.length === 0 || clipPaths.length === 0) {
    return subjectPaths.map((p) => p.map((pt) => ({ X: pt.X, Y: pt.Y })))
  }
  return booleanOp(subjectPaths, clipPaths, CLIPPER_WASM_CLIP_TYPE.Difference, fillType, fillType)
}

export function intersectPathsWasm(
  subjectPaths: readonly ClipperPath[],
  clipPaths: readonly ClipperPath[],
  fillType: ClipperPolyFillType = CLIPPER_WASM_FILL_TYPE.NonZero,
): ClipperPath[] {
  if (subjectPaths.length === 0 || clipPaths.length === 0) return []
  return booleanOp(subjectPaths, clipPaths, CLIPPER_WASM_CLIP_TYPE.Intersection, fillType, fillType)
}

export function xorPathsWasm(
  subjectPaths: readonly ClipperPath[],
  clipPaths: readonly ClipperPath[],
  fillType: ClipperPolyFillType = CLIPPER_WASM_FILL_TYPE.NonZero,
): ClipperPath[] {
  return booleanOp(subjectPaths, clipPaths, CLIPPER_WASM_CLIP_TYPE.Xor, fillType, fillType)
}

export function pointInPathsWasm(paths: readonly ClipperPath[], x: number, y: number): boolean {
  if (paths.length === 0) return false
  const wasm = activeExports()
  if (!wasm || pathsExceedI32Limit(paths) || Math.abs(x) > WASM_I32_SAFE_LIMIT || Math.abs(y) > WASM_I32_SAFE_LIMIT) {
    const pt = { X: Math.round(x), Y: Math.round(y) }
    let inside = false
    for (let i = 0; i < paths.length; i += 1) {
      const res = (ClipperLib.Clipper as unknown as {
        PointInPolygon(point: { X: number; Y: number }, path: ClipperPath): number
      }).PointInPolygon(pt, paths[i])
      if (res !== 0) inside = !inside
    }
    return inside
  }
  wasm.wasm_arena_reset()
  try {
    const pPtr = writeI32ToArena(wasm, packClipperPathsI32(paths))
    return wasm.wasm_point_in_polygon_i32(Math.round(x) | 0, Math.round(y) | 0, pPtr) !== 0
  } finally {
    wasm.wasm_arena_reset()
  }
}

/* -------------------------------------------------------------------------- */
/* Chained In-WASM Pipelines                                                  */
/* -------------------------------------------------------------------------- */

export interface SweptStrokeGroup {
  /** Radius in Clipper integer grid units (i.e. `radius * DEFAULT_CLIPPER_SCALE`). */
  radiusScaled: number
  paths: readonly ClipperPath[]
}

/**
 * Batch open-stroke `etOpenRound` capsule offsetting + `Union` executed
 * wholly inside WASM linear memory with zero intermediate JS `{X, Y}` objects.
 */
export function runSweptUnionWasm(
  groups: readonly SweptStrokeGroup[],
  arcTolerance = 1.0,
): ClipperPath[] {
  if (groups.length === 0) return []
  const wasm = activeExports()
  const needsFallback = !wasm || groups.some((g) => pathsExceedI32Limit(g.paths))
  if (needsFallback || !wasm) {
    const swept: ClipperPath[] = []
    for (let i = 0; i < groups.length; i += 1) {
      const g = groups[i]
      if (g.radiusScaled <= 1 || g.paths.length === 0) continue
      const off = jsOffsetPolygons(
        g.paths,
        g.radiusScaled,
        CLIPPER_WASM_JOIN_TYPE.Round,
        CLIPPER_WASM_END_TYPE.OpenRound,
        2,
        arcTolerance,
      )
      for (let j = 0; j < off.length; j += 1) swept.push(off[j])
    }
    return jsBooleanOp(
      swept,
      [],
      CLIPPER_WASM_CLIP_TYPE.Union,
      CLIPPER_WASM_FILL_TYPE.NonZero,
      CLIPPER_WASM_FILL_TYPE.NonZero,
    )
  }

  wasm.wasm_arena_reset()
  try {
    const radii = new Float64Array(groups.length)
    const ptrs = new Int32Array(groups.length)
    for (let i = 0; i < groups.length; i += 1) {
      radii[i] = groups[i].radiusScaled
      ptrs[i] = writeI32ToArena(wasm, packClipperPathsI32(groups[i].paths))
    }
    const radiiPtr = wasm.wasm_arena_alloc(radii.byteLength)
    new Float64Array(wasm.memory.buffer, radiiPtr, radii.length).set(radii)
    const ptrsPtr = writeI32ToArena(wasm, ptrs)
    const outPtr = wasm.wasm_swept_union_i32(groups.length, radiiPtr, ptrsPtr, arcTolerance)
    const view = new Int32Array(wasm.memory.buffer, outPtr)
    return unpackClipperPathsI32(view, 0).paths
  } finally {
    wasm.wasm_arena_reset()
  }
}

export interface RestCoveragePipelineInput {
  prevSwept: readonly ClipperPath[]
  eligible: readonly ClipperPath[]
  centres: readonly ClipperPath[]
  toolRadiusScaled: number
  sweepToleranceScaled: number
}

export interface RestCoveragePipelineResult {
  allowed: ClipperPath[]
  remember: ClipperPath[]
  residual: ClipperPath[]
}

/**
 * Chained `linkedRest.ts` rest-coverage pipeline:
 * `union(prevSwept) -> offset(+sweepTol) -> difference(eligible, covered) ->
 *  offset(toolRadius + sweepTol) -> intersect(centres, search) ->
 *  offset(toolRadius) -> intersect(residual, reachable)`.
 */
export function runRestCoveragePipelineWasm(
  input: RestCoveragePipelineInput,
): RestCoveragePipelineResult {
  const { prevSwept, eligible, centres, toolRadiusScaled, sweepToleranceScaled } = input
  if (eligible.length === 0) {
    return { allowed: [], remember: [], residual: [] }
  }
  const wasm = activeExports()
  if (
    !wasm
    || pathsExceedI32Limit(prevSwept)
    || pathsExceedI32Limit(eligible)
    || pathsExceedI32Limit(centres)
  ) {
    const coveredUnion = prevSwept.length > 0
      ? jsBooleanOp(prevSwept, [], CLIPPER_WASM_CLIP_TYPE.Union, CLIPPER_WASM_FILL_TYPE.NonZero, CLIPPER_WASM_FILL_TYPE.NonZero)
      : []
    const covered = coveredUnion.length > 0 && sweepToleranceScaled > 1
      ? jsOffsetPolygons(coveredUnion, sweepToleranceScaled, CLIPPER_WASM_JOIN_TYPE.Round, CLIPPER_WASM_END_TYPE.ClosedPolygon, 2, 1)
      : coveredUnion
    const residual = covered.length > 0
      ? jsBooleanOp(eligible, covered, CLIPPER_WASM_CLIP_TYPE.Difference, CLIPPER_WASM_FILL_TYPE.NonZero, CLIPPER_WASM_FILL_TYPE.NonZero)
      : eligible.map((p) => p.map((pt) => ({ X: pt.X, Y: pt.Y })))
    if (centres.length === 0 || residual.length === 0) {
      return { allowed: [], remember: [], residual }
    }
    const searchR = toolRadiusScaled + sweepToleranceScaled
    const search = searchR > 1
      ? jsOffsetPolygons(residual, searchR, CLIPPER_WASM_JOIN_TYPE.Round, CLIPPER_WASM_END_TYPE.ClosedPolygon, 2, 1)
      : residual
    const allowed = jsBooleanOp(centres, search, CLIPPER_WASM_CLIP_TYPE.Intersection, CLIPPER_WASM_FILL_TYPE.NonZero, CLIPPER_WASM_FILL_TYPE.NonZero)
    if (allowed.length === 0) {
      return { allowed: [], remember: [], residual }
    }
    const reachable = toolRadiusScaled > 1
      ? jsOffsetPolygons(allowed, toolRadiusScaled, CLIPPER_WASM_JOIN_TYPE.Round, CLIPPER_WASM_END_TYPE.ClosedPolygon, 2, 1)
      : allowed
    const remember = jsBooleanOp(residual, reachable, CLIPPER_WASM_CLIP_TYPE.Intersection, CLIPPER_WASM_FILL_TYPE.NonZero, CLIPPER_WASM_FILL_TYPE.NonZero)
    return { allowed, remember, residual }
  }

  wasm.wasm_arena_reset()
  try {
    const prevPtr = writeI32ToArena(wasm, packClipperPathsI32(prevSwept))
    const eligPtr = writeI32ToArena(wasm, packClipperPathsI32(eligible))
    const cenPtr = writeI32ToArena(wasm, packClipperPathsI32(centres))
    const outPtr = wasm.wasm_rest_coverage_step_i32(
      prevPtr,
      eligPtr,
      cenPtr,
      toolRadiusScaled,
      sweepToleranceScaled,
    )
    const view = new Int32Array(wasm.memory.buffer, outPtr)
    const rAllowed = unpackClipperPathsI32(view, 0)
    const rRemember = unpackClipperPathsI32(view, rAllowed.nextOffset)
    const rResidual = unpackClipperPathsI32(view, rRemember.nextOffset)
    return {
      allowed: rAllowed.paths,
      remember: rRemember.paths,
      residual: rResidual.paths,
    }
  } finally {
    wasm.wasm_arena_reset()
  }
}

/**
 * Chained `restRegions.ts` split-and-rebuild pipeline:
 * 6-attempt back-off erosion + dilation + union + bbox component intersections +
 * missing-rest recovery union in a single WASM call.
 */
export function runSplitRestRegionsWasm(
  restPaths: readonly ClipperPath[],
  clearanceScaled: number,
  expansionScaled: number,
): ClipperPath[] {
  if (restPaths.length === 0 || clearanceScaled <= 0) {
    return restPaths.map((p) => p.map((pt) => ({ X: pt.X, Y: pt.Y })))
  }
  const wasm = activeExports()
  if (!wasm || pathsExceedI32Limit(restPaths)) {
    let active = clearanceScaled
    let eroded: ClipperPath[] = []
    for (let attempt = 0; attempt < 6; attempt += 1) {
      const delta = -Math.round(active)
      if (Math.abs(delta) >= 1) {
        eroded = jsOffsetPolygons(
          restPaths,
          delta,
          CLIPPER_WASM_JOIN_TYPE.Miter,
          CLIPPER_WASM_END_TYPE.ClosedPolygon,
          2,
          0.25,
        )
        if (eroded.length > 0) break
      }
      active *= 0.5
    }
    const split = eroded.length === 0
      ? restPaths
      : (() => {
        const restored = jsOffsetPolygons(
          eroded,
          Math.round(active),
          CLIPPER_WASM_JOIN_TYPE.Miter,
          CLIPPER_WASM_END_TYPE.ClosedPolygon,
          2,
          0.25,
        )
        return restored.length > 0
          ? jsBooleanOp(restored, [], CLIPPER_WASM_CLIP_TYPE.Union, CLIPPER_WASM_FILL_TYPE.NonZero, CLIPPER_WASM_FILL_TYPE.NonZero)
          : restPaths
      })()

    const expI = Math.round(expansionScaled)
    const rebuilt: ClipperPath[] = []
    for (let i = 0; i < split.length; i += 1) {
      const path = split[i]
      if (path.length === 0) continue
      let minX = Infinity
      let minY = Infinity
      let maxX = -Infinity
      let maxY = -Infinity
      for (let j = 0; j < path.length; j += 1) {
        const pt = path[j]
        if (pt.X < minX) minX = pt.X
        if (pt.Y < minY) minY = pt.Y
        if (pt.X > maxX) maxX = pt.X
        if (pt.Y > maxY) maxY = pt.Y
      }
      const rect: ClipperPath = [
        { X: minX - expI, Y: minY - expI },
        { X: maxX + expI, Y: minY - expI },
        { X: maxX + expI, Y: maxY + expI },
        { X: minX - expI, Y: maxY + expI },
      ]
      const local = jsBooleanOp(restPaths, [rect], CLIPPER_WASM_CLIP_TYPE.Intersection, CLIPPER_WASM_FILL_TYPE.NonZero, CLIPPER_WASM_FILL_TYPE.NonZero)
      for (let j = 0; j < local.length; j += 1) rebuilt.push(local[j])
    }
    const rebuiltUnion = jsBooleanOp(rebuilt, [], CLIPPER_WASM_CLIP_TYPE.Union, CLIPPER_WASM_FILL_TYPE.NonZero, CLIPPER_WASM_FILL_TYPE.NonZero)
    const expanded = expI > 0 && rebuiltUnion.length > 0
      ? jsOffsetPolygons(rebuiltUnion, expI, CLIPPER_WASM_JOIN_TYPE.Miter, CLIPPER_WASM_END_TYPE.ClosedPolygon, 2, 0.25)
      : rebuiltUnion
    const missing = expanded.length > 0
      ? jsBooleanOp(restPaths, expanded, CLIPPER_WASM_CLIP_TYPE.Difference, CLIPPER_WASM_FILL_TYPE.NonZero, CLIPPER_WASM_FILL_TYPE.NonZero)
      : restPaths
    const combined: ClipperPath[] = []
    for (let i = 0; i < rebuiltUnion.length; i += 1) combined.push(rebuiltUnion[i])
    for (let i = 0; i < missing.length; i += 1) combined.push(missing[i])
    return jsBooleanOp(combined, [], CLIPPER_WASM_CLIP_TYPE.Union, CLIPPER_WASM_FILL_TYPE.NonZero, CLIPPER_WASM_FILL_TYPE.NonZero)
  }

  wasm.wasm_arena_reset()
  try {
    const restPtr = writeI32ToArena(wasm, packClipperPathsI32(restPaths))
    const outPtr = wasm.wasm_split_rest_regions_i32(restPtr, clearanceScaled, expansionScaled)
    const view = new Int32Array(wasm.memory.buffer, outPtr)
    return unpackClipperPathsI32(view, 0).paths
  } finally {
    wasm.wasm_arena_reset()
  }
}

function flattenRegionsToSignedPaths(regions: readonly ClipperPolyRegion[]): ClipperPath[] {
  const flat: ClipperPath[] = []
  for (let i = 0; i < regions.length; i += 1) {
    const region = regions[i]
    if (region.outer.length >= 3) {
      const area = (ClipperLib.Clipper as unknown as { Area(path: ClipperPath): number }).Area(region.outer)
      flat.push(area >= 0 ? region.outer : [...region.outer].reverse())
    }
    for (let j = 0; j < region.islands.length; j += 1) {
      const island = region.islands[j]
      if (island.length >= 3) {
        const area = (ClipperLib.Clipper as unknown as { Area(path: ClipperPath): number }).Area(island)
        flat.push(area <= 0 ? island : [...island].reverse())
      }
    }
  }
  return flat
}

function jsInsetRingLoop(
  baseRegions: readonly ClipperPolyRegion[],
  initialInsetScaled: number,
  stepoverScaled: number,
  maxRings: number,
  outerJoinType: ClipperJoinType,
  islandJoinType: ClipperJoinType,
): ClipperPolyRegion[][] {
  if (baseRegions.length === 0 || maxRings <= 0 || stepoverScaled <= 0) return []
  const rings: ClipperPolyRegion[][] = []
  let current: ClipperPolyRegion[] = baseRegions.map((r) => ({ outer: r.outer, islands: r.islands }))

  for (let ring = 0; ring < maxRings; ring += 1) {
    const delta = ring === 0 ? initialInsetScaled : stepoverScaled
    const nextRegions: ClipperPolyRegion[] = []
    if (ring === 0 && Math.abs(delta) < 1e-9) {
      for (let i = 0; i < current.length; i += 1) nextRegions.push(current[i])
    } else {
      const arcTol = Math.max(1, Math.min(100, Math.abs(delta) * 0.01))
      for (let i = 0; i < current.length; i += 1) {
        const reg = current[i]
        const outerArea = (ClipperLib.Clipper as unknown as { Area(p: ClipperPath): number }).Area(reg.outer)
        const outerCCW = outerArea >= 0 ? reg.outer : [...reg.outer].reverse()
        const insetOuters = jsOffsetPolygons(
          [outerCCW],
          -delta,
          outerJoinType,
          CLIPPER_WASM_END_TYPE.ClosedPolygon,
          2,
          arcTol,
        )
        if (insetOuters.length === 0) continue
        const islandsCCW = reg.islands.map((isl) => {
          const a = (ClipperLib.Clipper as unknown as { Area(p: ClipperPath): number }).Area(isl)
          return a >= 0 ? isl : [...isl].reverse()
        })
        const expIslands = islandsCCW.length > 0
          ? jsOffsetPolygons(islandsCCW, delta, islandJoinType, CLIPPER_WASM_END_TYPE.ClosedPolygon, 2, arcTol)
          : []
        const clipped = jsBooleanOpPolyTree(
          insetOuters,
          expIslands,
          CLIPPER_WASM_CLIP_TYPE.Difference,
          CLIPPER_WASM_FILL_TYPE.NonZero,
          CLIPPER_WASM_FILL_TYPE.NonZero,
        )
        for (let k = 0; k < clipped.length; k += 1) nextRegions.push(clipped[k])
      }
    }
    if (nextRegions.length === 0) break
    rings.push(nextRegions)
    current = nextRegions
  }
  return rings
}

export interface InsetRingLoopInput {
  baseRegions: readonly ClipperPolyRegion[]
  initialInsetScaled: number
  stepoverScaled: number
  maxRings: number
  outerJoinType?: ClipperJoinType
  islandJoinType?: ClipperJoinType
}

/**
 * Iterative inward `ClipperOffset` ring loop returning `PolyTree` region
 * hierarchies per ring inside WASM linear memory.
 */
export function runInsetRingLoopWasm(input: InsetRingLoopInput): ClipperPolyRegion[][] {
  const {
    baseRegions,
    initialInsetScaled,
    stepoverScaled,
    maxRings,
    outerJoinType = CLIPPER_WASM_JOIN_TYPE.Miter,
    islandJoinType = outerJoinType,
  } = input
  if (baseRegions.length === 0 || maxRings <= 0 || stepoverScaled <= 0) return []
  const signedPaths = flattenRegionsToSignedPaths(baseRegions)
  if (signedPaths.length === 0) return []

  const wasm = activeExports()
  if (!wasm || pathsExceedI32Limit(signedPaths)) {
    return jsInsetRingLoop(baseRegions, initialInsetScaled, stepoverScaled, maxRings, outerJoinType, islandJoinType)
  }

  wasm.wasm_arena_reset()
  try {
    const basePtr = writeI32ToArena(wasm, packClipperPathsI32(signedPaths))
    const outPtr = wasm.wasm_inset_ring_loop_i32(
      basePtr,
      initialInsetScaled,
      stepoverScaled,
      maxRings,
      outerJoinType,
      islandJoinType,
    )
    const view = new Int32Array(wasm.memory.buffer, outPtr)
    const ringCount = view[0]
    const rings: ClipperPolyRegion[][] = new Array(Math.max(0, ringCount))
    let offset = 1
    for (let r = 0; r < ringCount; r += 1) {
      const unpacked = unpackPolyTreeRegionsI32(view, offset)
      rings[r] = unpacked.regions
      offset = unpacked.nextOffset
    }
    return rings
  } finally {
    wasm.wasm_arena_reset()
  }
}

export interface LevelInsetTreeInput {
  silhouette: readonly ClipperPath[]
  keepOut: readonly ClipperPath[]
  decimationMarginScaled: number
  initialInsetScaled: number
  stepoverScaled: number
  maxRings: number
  outerJoinType?: ClipperJoinType
  islandJoinType?: ClipperJoinType
}

/**
 * Chained level inset tree: `difference(silhouette, expandedKeepOut)` followed
 * by iterative inward `ClipperOffset` ring loop inside WASM.
 */
export function runLevelInsetTreeWasm(input: LevelInsetTreeInput): ClipperPolyRegion[][] {
  const {
    silhouette,
    keepOut,
    decimationMarginScaled,
    initialInsetScaled,
    stepoverScaled,
    maxRings,
    outerJoinType = CLIPPER_WASM_JOIN_TYPE.Miter,
    islandJoinType = outerJoinType,
  } = input
  if (silhouette.length === 0 || maxRings <= 0 || stepoverScaled <= 0) return []
  const wasm = activeExports()
  if (!wasm || pathsExceedI32Limit(silhouette) || pathsExceedI32Limit(keepOut)) {
    const expandedKeepOut = keepOut.length > 0 && decimationMarginScaled > 1
      ? jsOffsetPolygons(keepOut, decimationMarginScaled, CLIPPER_WASM_JOIN_TYPE.Miter, CLIPPER_WASM_END_TYPE.ClosedPolygon, 2, 1)
      : keepOut
    const baseRegions = expandedKeepOut.length > 0
      ? jsBooleanOpPolyTree(silhouette, expandedKeepOut, CLIPPER_WASM_CLIP_TYPE.Difference, CLIPPER_WASM_FILL_TYPE.NonZero, CLIPPER_WASM_FILL_TYPE.NonZero)
      : jsBooleanOpPolyTree(silhouette, [], CLIPPER_WASM_CLIP_TYPE.Union, CLIPPER_WASM_FILL_TYPE.NonZero, CLIPPER_WASM_FILL_TYPE.NonZero)
    return jsInsetRingLoop(baseRegions, initialInsetScaled, stepoverScaled, maxRings, outerJoinType, islandJoinType)
  }

  wasm.wasm_arena_reset()
  try {
    const silPtr = writeI32ToArena(wasm, packClipperPathsI32(silhouette))
    const koPtr = writeI32ToArena(wasm, packClipperPathsI32(keepOut))
    const outPtr = wasm.wasm_level_inset_tree_i32(
      silPtr,
      koPtr,
      decimationMarginScaled,
      initialInsetScaled,
      stepoverScaled,
      maxRings,
      outerJoinType,
      islandJoinType,
    )
    const view = new Int32Array(wasm.memory.buffer, outPtr)
    const ringCount = view[0]
    const rings: ClipperPolyRegion[][] = new Array(Math.max(0, ringCount))
    let offset = 1
    for (let r = 0; r < ringCount; r += 1) {
      const unpacked = unpackPolyTreeRegionsI32(view, offset)
      rings[r] = unpacked.regions
      offset = unpacked.nextOffset
    }
    return rings
  } finally {
    wasm.wasm_arena_reset()
  }
}
