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
 * Progressive SharedArrayBuffer helpers and lock-free Atomics work-stealing
 * queue for PureCutCNC's `ComputePool` (Seam 1).
 *
 * - Uses `SharedArrayBuffer` + `Atomics` when `crossOriginIsolated === true`
 *   (or inside Node `worker_threads` when `crossOriginIsolated` is not explicitly
 *   `false`) and `typeof SharedArrayBuffer !== 'undefined'`.
 */

interface SharedMemoryAvailabilityOptions {
  readonly crossOriginIsolated?: boolean
}

/**
 * Returns `true` when `SharedArrayBuffer` + `Atomics` are available and the
 * runtime is cross-origin isolated (or running under Node.js without an
 * explicit `crossOriginIsolated = false` override).
 */
export function isSharedMemoryAvailable(crossOriginIsolatedOverride?: boolean): boolean {
  if (typeof SharedArrayBuffer === 'undefined' || typeof Atomics === 'undefined') {
    return false
  }
  if (crossOriginIsolatedOverride !== undefined) {
    return crossOriginIsolatedOverride
  }
  const coi = (globalThis as { crossOriginIsolated?: unknown }).crossOriginIsolated
  if (typeof coi === 'boolean') {
    return coi
  }
  return typeof process !== 'undefined' && Boolean(process.versions?.node)
}

/**
 * Returns `true` when `value` is a `SharedArrayBuffer` instance.
 */
export function isSharedArrayBufferLike(value: unknown): value is SharedArrayBuffer {
  return typeof SharedArrayBuffer !== 'undefined' && value instanceof SharedArrayBuffer
}

/**
 * Returns `true` when `view` is backed by a `SharedArrayBuffer`.
 */
export function isSharedArrayBufferView(view: ArrayBufferView): boolean {
  return isSharedArrayBufferLike(view.buffer)
}

export const isSharedBuffer = isSharedArrayBufferLike
export const isSharedBufferView = isSharedArrayBufferView

function copyViewToBuffer(view: ArrayBufferView, buffer: ArrayBufferLike): void {
  if (view.byteLength === 0) return
  new Uint8Array(buffer).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength))
}

function wrapViewWithBuffer<T extends ArrayBufferView>(view: T, buffer: ArrayBufferLike): T {
  if (view instanceof Float32Array) return new Float32Array(buffer) as unknown as T
  if (view instanceof Float64Array) return new Float64Array(buffer) as unknown as T
  if (view instanceof Int32Array) return new Int32Array(buffer) as unknown as T
  if (view instanceof Uint32Array) return new Uint32Array(buffer) as unknown as T
  if (view instanceof Int16Array) return new Int16Array(buffer) as unknown as T
  if (view instanceof Uint16Array) return new Uint16Array(buffer) as unknown as T
  if (view instanceof Int8Array) return new Int8Array(buffer) as unknown as T
  if (view instanceof Uint8ClampedArray) return new Uint8ClampedArray(buffer) as unknown as T
  if (view instanceof Uint8Array) return new Uint8Array(buffer) as unknown as T
  if (view instanceof BigInt64Array) return new BigInt64Array(buffer) as unknown as T
  if (view instanceof BigUint64Array) return new BigUint64Array(buffer) as unknown as T
  return new DataView(buffer) as unknown as T
}

export interface ShareSetupTypedArraysOptions extends SharedMemoryAvailabilityOptions {
  /**
   * Cache full-buffer (`byteOffset === 0 && byteLength === buffer.byteLength`)
   * immutable typed arrays in a `WeakMap` across repeated calls. Keys listed in
   * `mutableBufferKeys` are never cached even when enabled.
   */
  readonly immutableCache?: boolean
  readonly mutableBufferKeys?: readonly string[]
}

export interface PayloadByteBreakdown {
  readonly sharedBytes: number
  readonly privateBytes: number
}

const immutableSharedBufferCache = new WeakMap<ArrayBufferLike, SharedArrayBuffer>()

function isPlainShareableObject(value: object): boolean {
  if (value instanceof Date || value instanceof RegExp || value instanceof Map || value instanceof Set) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

type PayloadWalkContext =
  | {
      readonly mode: 'measure'
      readonly seenObjects: Set<object>
      readonly seenBuffers: Set<ArrayBufferLike>
      sharedBytes: number
      privateBytes: number
    }
  | {
      readonly mode: 'collect'
      readonly seenObjects: Set<object>
      readonly seenBuffers: Set<ArrayBufferLike>
      readonly buffers: Set<ArrayBuffer>
    }
  | {
      readonly mode: 'transform'
      readonly share: boolean
      readonly immutableCache: boolean
      readonly mutableKeys: ReadonlySet<string> | null
      readonly cloned: WeakMap<object, unknown>
      readonly seenBuffers: WeakMap<ArrayBuffer, ArrayBufferLike>
      readonly ancestors: Set<object>
    }

function transformArrayBuffer(
  source: ArrayBuffer,
  canCache: boolean,
  ctx: Extract<PayloadWalkContext, { readonly mode: 'transform' }>,
): ArrayBufferLike {
  const existing = ctx.seenBuffers.get(source)
  if (existing !== undefined) return existing
  if (canCache) {
    const cached = immutableSharedBufferCache.get(source)
    if (cached !== undefined) {
      ctx.seenBuffers.set(source, cached)
      return cached
    }
  }
  const next: ArrayBufferLike = ctx.share
    ? new SharedArrayBuffer(source.byteLength)
    : source.slice(0)
  if (ctx.share && source.byteLength > 0) {
    new Uint8Array(next).set(new Uint8Array(source))
  }
  ctx.seenBuffers.set(source, next)
  if (canCache && isSharedArrayBufferLike(next)) {
    immutableSharedBufferCache.set(source, next)
  }
  return next
}

function walkPayloadNode<T>(value: T, propKey: string, ctx: PayloadWalkContext): T {
  if (value === null || typeof value !== 'object') return value
  if (isSharedArrayBufferLike(value)) {
    if (ctx.mode === 'measure' && !ctx.seenBuffers.has(value)) {
      ctx.seenBuffers.add(value)
      ctx.sharedBytes += value.byteLength
    }
    return value
  }
  if (value instanceof ArrayBuffer) {
    if (ctx.mode === 'measure') {
      if (!ctx.seenBuffers.has(value)) {
        ctx.seenBuffers.add(value)
        ctx.privateBytes += value.byteLength
      }
      return value
    }
    if (ctx.mode === 'collect') {
      if (!ctx.seenBuffers.has(value)) {
        ctx.seenBuffers.add(value)
        ctx.buffers.add(value)
      }
      return value
    }
    const canCache = ctx.share && ctx.immutableCache && !(ctx.mutableKeys !== null && ctx.mutableKeys.has(propKey))
    return transformArrayBuffer(value, canCache, ctx) as unknown as T
  }
  if (ArrayBuffer.isView(value)) {
    if (ctx.mode === 'measure') {
      if (!ctx.seenBuffers.has(value.buffer)) {
        ctx.seenBuffers.add(value.buffer)
        if (isSharedArrayBufferView(value)) ctx.sharedBytes += value.buffer.byteLength
        else ctx.privateBytes += value.byteLength
      }
      return value
    }
    if (ctx.mode === 'collect') {
      if (
        value.buffer instanceof ArrayBuffer
        && value.byteOffset === 0
        && value.byteLength === value.buffer.byteLength
        && !ctx.seenBuffers.has(value.buffer)
      ) {
        ctx.seenBuffers.add(value.buffer)
        ctx.buffers.add(value.buffer)
      }
      return value
    }
    if (isSharedArrayBufferView(value)) return value
    const existing = ctx.cloned.get(value)
    if (existing !== undefined) return existing as T
    const isFullBuffer = value.byteOffset === 0 && value.byteLength === value.buffer.byteLength
    const canCache = ctx.share
      && ctx.immutableCache
      && isFullBuffer
      && !(ctx.mutableKeys !== null && ctx.mutableKeys.has(propKey))
    let nextBuffer: ArrayBufferLike | undefined
    if (isFullBuffer && value.buffer instanceof ArrayBuffer) {
      nextBuffer = transformArrayBuffer(value.buffer, canCache, ctx)
    } else {
      nextBuffer = ctx.share
        ? new SharedArrayBuffer(value.byteLength)
        : new ArrayBuffer(value.byteLength)
      copyViewToBuffer(value, nextBuffer)
    }
    const wrapped = wrapViewWithBuffer(value, nextBuffer)
    ctx.cloned.set(value, wrapped)
    return wrapped as unknown as T
  }

  if (ctx.mode !== 'transform') {
    if (ctx.seenObjects.has(value)) return value
    ctx.seenObjects.add(value)
    if (Array.isArray(value)) {
      for (let i = 0; i < value.length; i += 1) {
        walkPayloadNode(value[i], propKey, ctx)
      }
      return value
    }
    if (!isPlainShareableObject(value)) return value
    const record = value as Record<string, unknown>
    for (const key of Object.keys(record)) {
      walkPayloadNode(record[key], key, ctx)
    }
    return value
  }

  const existing = ctx.cloned.get(value)
  if (existing !== undefined) return existing as T
  if (ctx.ancestors.has(value)) return value
  if (!Array.isArray(value) && !isPlainShareableObject(value)) return value

  ctx.ancestors.add(value)
  let changed = false
  let result: unknown
  if (Array.isArray(value)) {
    const out: unknown[] = new Array(value.length)
    for (let i = 0; i < value.length; i += 1) {
      const child = value[i]
      const next = walkPayloadNode(child, propKey, ctx)
      if (next !== child) changed = true
      out[i] = next
    }
    result = changed ? out : value
  } else {
    const record = value as Record<string, unknown>
    const out: Record<string, unknown> = {}
    for (const key of Object.keys(record)) {
      const child = record[key]
      const next = walkPayloadNode(child, key, ctx)
      if (next !== child) changed = true
      out[key] = next
    }
    result = changed ? out : value
  }
  ctx.ancestors.delete(value)
  ctx.cloned.set(value, result)
  return result as T
}

export function measurePayloadBytes(value: unknown): PayloadByteBreakdown {
  const ctx: Extract<PayloadWalkContext, { readonly mode: 'measure' }> = {
    mode: 'measure',
    seenObjects: new Set<object>(),
    seenBuffers: new Set<ArrayBufferLike>(),
    sharedBytes: 0,
    privateBytes: 0,
  }
  walkPayloadNode(value, '', ctx)
  return { sharedBytes: ctx.sharedBytes, privateBytes: ctx.privateBytes }
}

export function collectPayloadTransferables(value: unknown): ArrayBuffer[] {
  const ctx: Extract<PayloadWalkContext, { readonly mode: 'collect' }> = {
    mode: 'collect',
    seenObjects: new Set<object>(),
    seenBuffers: new Set<ArrayBufferLike>(),
    buffers: new Set<ArrayBuffer>(),
  }
  walkPayloadNode(value, '', ctx)
  return [...ctx.buffers]
}

export function clonePayloadTypedArrays<T>(value: T): T {
  return walkPayloadNode(value, '', {
    mode: 'transform',
    share: false,
    immutableCache: false,
    mutableKeys: null,
    cloned: new WeakMap<object, unknown>(),
    seenBuffers: new WeakMap<ArrayBuffer, ArrayBufferLike>(),
    ancestors: new Set<object>(),
  })
}

/**
 * Recursively wrap `ArrayBuffer` / `ArrayBufferView` payloads inside `setup`
 * into `SharedArrayBuffer`-backed views without mutating the caller's object
 * tree or arrays in place. Returns `setup` untouched when shared memory is
 * unavailable.
 */
export function shareSetupTypedArrays<T>(
  setup: T,
  options?: ShareSetupTypedArraysOptions,
): T {
  if (!isSharedMemoryAvailable(options?.crossOriginIsolated)) {
    return setup
  }
  const mutableKeys = options?.mutableBufferKeys && options.mutableBufferKeys.length > 0
    ? new Set(options.mutableBufferKeys)
    : null
  return walkPayloadNode(setup, '', {
    mode: 'transform',
    share: true,
    immutableCache: options?.immutableCache === true,
    mutableKeys,
    cloned: new WeakMap<object, unknown>(),
    seenBuffers: new WeakMap<ArrayBuffer, ArrayBufferLike>(),
    ancestors: new Set<object>(),
  })
}

/**
 * Copy any `ArrayBufferView` into a regular non-shared `ArrayBuffer`-backed
 * typed array (safe for WebGL `texSubImage2D` / `texImage2D`).
 */
export function cloneToNonShared<T extends ArrayBufferView>(view: T): T {
  const buffer = new ArrayBuffer(view.byteLength)
  copyViewToBuffer(view, buffer)
  return wrapViewWithBuffer(view, buffer)
}

const NEXT_SLOT = 0
const ABORT_SLOT = 1
const TOTAL_SLOT = 2
const ATOMICS_WORK_QUEUE_SLOTS = 3
const ATOMICS_WORK_QUEUE_BYTES = ATOMICS_WORK_QUEUE_SLOTS * Int32Array.BYTES_PER_ELEMENT

/**
 * Lock-free dynamic work-stealing cursor & instant abort flag backed by
 * `SharedArrayBuffer` + `Int32Array` + `Atomics`.
 */
export class AtomicsWorkQueue {
  readonly buffer: SharedArrayBuffer
  readonly control: Int32Array
  readonly isShared: boolean

  private constructor(buffer: ArrayBufferLike) {
    if (!isSharedArrayBufferLike(buffer)) {
      throw new Error('AtomicsWorkQueue: buffer must be a SharedArrayBuffer')
    }
    if (buffer.byteLength < ATOMICS_WORK_QUEUE_BYTES) {
      throw new Error(
        `AtomicsWorkQueue: buffer must be at least ${ATOMICS_WORK_QUEUE_BYTES} bytes, got ${buffer.byteLength}`,
      )
    }
    this.buffer = buffer
    this.control = new Int32Array(buffer, 0, ATOMICS_WORK_QUEUE_SLOTS)
    this.isShared = true
  }

  static create(totalJobs: number, options?: SharedMemoryAvailabilityOptions): AtomicsWorkQueue {
    if (!isSharedMemoryAvailable(options?.crossOriginIsolated)) {
      throw new Error('AtomicsWorkQueue: SharedArrayBuffer is unavailable')
    }
    const count = Math.max(0, Math.floor(totalJobs))
    const queue = new AtomicsWorkQueue(new SharedArrayBuffer(ATOMICS_WORK_QUEUE_BYTES))
    queue.reset(count)
    return queue
  }

  static fromBuffer(buffer: ArrayBufferLike, totalJobs?: number): AtomicsWorkQueue {
    const queue = new AtomicsWorkQueue(buffer)
    if (totalJobs !== undefined) {
      const count = Math.max(0, Math.floor(totalJobs))
      if (Atomics.load(queue.control, TOTAL_SLOT) !== count) {
        Atomics.store(queue.control, TOTAL_SLOT, count)
      }
    }
    return queue
  }

  get totalJobs(): number {
    return Atomics.load(this.control, TOTAL_SLOT)
  }

  abort(): void {
    Atomics.store(this.control, ABORT_SLOT, 1)
  }

  reset(totalJobs: number): void {
    const count = Math.max(0, Math.floor(totalJobs))
    Atomics.store(this.control, ABORT_SLOT, 0)
    Atomics.store(this.control, TOTAL_SLOT, count)
    Atomics.store(this.control, NEXT_SLOT, 0)
  }

  /**
   * Atomically claim up to `chunkSize` contiguous job indices `[start, end)`,
   * or return `null` when all jobs have been claimed or the abort flag has been raised.
   */
  claimChunk(chunkSize: number): { readonly start: number; readonly end: number } | null {
    if (Atomics.load(this.control, ABORT_SLOT) !== 0) {
      return null
    }
    const total = Atomics.load(this.control, TOTAL_SLOT)
    if (total <= 0 || Atomics.load(this.control, NEXT_SLOT) >= total) {
      return null
    }
    const requested = Number.isFinite(chunkSize) ? Math.floor(chunkSize) : 1
    const size = Math.min(total, Math.max(1, requested))
    const start = Atomics.add(this.control, NEXT_SLOT, size)
    if (start < 0 || start >= total || Atomics.load(this.control, ABORT_SLOT) !== 0) {
      return null
    }
    const end = Math.min(total, start + size)
    return { start, end }
  }
}
