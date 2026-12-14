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
 * - Falls back gracefully to regular non-shared `ArrayBuffer` backing when
 *   cross-origin isolation is unavailable (e.g. embedded iframes).
 */

export interface SharedMemoryAvailabilityOptions {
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

export type SharedCopyableTypedArray =
  | Float32Array
  | Float64Array
  | Int32Array
  | Uint32Array
  | Int16Array
  | Uint16Array
  | Int8Array
  | Uint8Array
  | Uint8ClampedArray
  | BigInt64Array
  | BigUint64Array
  | DataView

function copyViewToSharedBuffer(view: ArrayBufferView, sab: SharedArrayBuffer): void {
  if (view.byteLength === 0) return
  new Uint8Array(sab).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength))
}

function wrapViewWithSharedBuffer<T extends ArrayBufferView>(view: T, sab: SharedArrayBuffer): T {
  if (view instanceof Float32Array) return new Float32Array(sab) as unknown as T
  if (view instanceof Float64Array) return new Float64Array(sab) as unknown as T
  if (view instanceof Int32Array) return new Int32Array(sab) as unknown as T
  if (view instanceof Uint32Array) return new Uint32Array(sab) as unknown as T
  if (view instanceof Int16Array) return new Int16Array(sab) as unknown as T
  if (view instanceof Uint16Array) return new Uint16Array(sab) as unknown as T
  if (view instanceof Int8Array) return new Int8Array(sab) as unknown as T
  if (view instanceof Uint8ClampedArray) return new Uint8ClampedArray(sab) as unknown as T
  if (view instanceof Uint8Array) return new Uint8Array(sab) as unknown as T
  if (view instanceof BigInt64Array) return new BigInt64Array(sab) as unknown as T
  if (view instanceof BigUint64Array) return new BigUint64Array(sab) as unknown as T
  return new DataView(sab) as unknown as T
}

export interface ShareSetupTypedArraysOptions extends SharedMemoryAvailabilityOptions {
  /**
   * Cache full-buffer (`byteOffset === 0 && byteLength === buffer.byteLength`)
   * immutable typed arrays in a `WeakMap` across repeated calls. Mutable
   * simulation/verify buffer keys (`topZ`, `target`, `cellClasses`, `deviation`,
   * `cellOperation`, `allowances`, etc.) are never cached even when enabled.
   */
  readonly immutableCache?: boolean
}

const MUTABLE_SETUP_BUFFER_KEYS = new Set([
  'topZ',
  'target',
  'cellClasses',
  'deviation',
  'cellOperation',
  'allowances',
  'radialAllowance',
  'axialAllowance',
  'intendedCeilings',
  'edgeCrossings',
])

const immutableSharedBufferCache = new WeakMap<ArrayBufferLike, SharedArrayBuffer>()

function isPlainShareableObject(value: object): boolean {
  if (value instanceof Date || value instanceof RegExp || value instanceof Map || value instanceof Set) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function shareSetupValue<T>(
  value: T,
  propKey: string,
  immutableCache: boolean,
  cloned: WeakMap<object, unknown>,
  ancestors: Set<object>,
): T {
  if (value === null || typeof value !== 'object') return value
  if (isSharedArrayBufferLike(value)) return value

  if (value instanceof ArrayBuffer) {
    const canCache = immutableCache && !MUTABLE_SETUP_BUFFER_KEYS.has(propKey)
    if (canCache) {
      const cached = immutableSharedBufferCache.get(value)
      if (cached !== undefined) return cached as unknown as T
    }
    const sab = new SharedArrayBuffer(value.byteLength)
    if (value.byteLength > 0) {
      new Uint8Array(sab).set(new Uint8Array(value))
    }
    if (canCache) {
      immutableSharedBufferCache.set(value, sab)
    }
    return sab as unknown as T
  }

  if (ArrayBuffer.isView(value)) {
    if (isSharedArrayBufferView(value)) return value
    const existing = cloned.get(value)
    if (existing !== undefined) return existing as T
    const isFullBuffer = value.byteOffset === 0 && value.byteLength === value.buffer.byteLength
    const canCache = immutableCache && isFullBuffer && !MUTABLE_SETUP_BUFFER_KEYS.has(propKey)
    let sab: SharedArrayBuffer | undefined
    if (canCache) {
      sab = immutableSharedBufferCache.get(value.buffer)
    }
    if (sab === undefined) {
      sab = new SharedArrayBuffer(value.byteLength)
      copyViewToSharedBuffer(value, sab)
      if (canCache) {
        immutableSharedBufferCache.set(value.buffer, sab)
      }
    }
    const wrapped = wrapViewWithSharedBuffer(value, sab)
    cloned.set(value, wrapped)
    return wrapped as unknown as T
  }

  const existing = cloned.get(value)
  if (existing !== undefined) return existing as T
  if (ancestors.has(value)) return value

  if (Array.isArray(value)) {
    ancestors.add(value)
    let changed = false
    const out: unknown[] = new Array(value.length)
    for (let i = 0; i < value.length; i += 1) {
      const child = value[i]
      const next = shareSetupValue(child, propKey, immutableCache, cloned, ancestors)
      if (next !== child) changed = true
      out[i] = next
    }
    ancestors.delete(value)
    const result = (changed ? out : value) as unknown as T
    cloned.set(value, result)
    return result
  }

  if (!isPlainShareableObject(value)) {
    return value
  }

  ancestors.add(value)
  let changed = false
  const record = value as Record<string, unknown>
  const out: Record<string, unknown> = {}
  for (const key of Object.keys(record)) {
    const child = record[key]
    const next = shareSetupValue(child, key, immutableCache, cloned, ancestors)
    if (next !== child) changed = true
    out[key] = next
  }
  ancestors.delete(value)
  const result = (changed ? out : value) as T
  cloned.set(value, result)
  return result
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
  return shareSetupValue(
    setup,
    '',
    options?.immutableCache === true,
    new WeakMap<object, unknown>(),
    new Set<object>(),
  )
}

/**
 * Copy any `ArrayBufferView` into a regular non-shared `ArrayBuffer`-backed
 * typed array (safe for WebGL `texSubImage2D` / `texImage2D`).
 */
export function cloneToNonShared<T extends ArrayBufferView>(view: T): T {
  if (view instanceof Float32Array) return new Float32Array(view) as unknown as T
  if (view instanceof Float64Array) return new Float64Array(view) as unknown as T
  if (view instanceof Int32Array) return new Int32Array(view) as unknown as T
  if (view instanceof Uint32Array) return new Uint32Array(view) as unknown as T
  if (view instanceof Uint16Array) return new Uint16Array(view) as unknown as T
  if (view instanceof Int16Array) return new Int16Array(view) as unknown as T
  if (view instanceof Int8Array) return new Int8Array(view) as unknown as T
  if (view instanceof Uint8ClampedArray) return new Uint8ClampedArray(view) as unknown as T
  if (view instanceof Uint8Array) return new Uint8Array(view) as unknown as T
  if (view instanceof BigInt64Array) return new BigInt64Array(view) as unknown as T
  if (view instanceof BigUint64Array) return new BigUint64Array(view) as unknown as T
  const copy = new Uint8Array(view.byteLength)
  copy.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength))
  return new DataView(copy.buffer) as unknown as T
}

const NEXT_SLOT = 0
const ABORT_SLOT = 1
const TOTAL_SLOT = 2
const COMPLETED_SLOT = 3
export const ATOMICS_WORK_QUEUE_SLOTS = 4
export const ATOMICS_WORK_QUEUE_BYTES = ATOMICS_WORK_QUEUE_SLOTS * Int32Array.BYTES_PER_ELEMENT

/**
 * Lock-free dynamic work-stealing cursor & instant abort flag backed by
 * `SharedArrayBuffer` + `Int32Array` + `Atomics` (or a regular `ArrayBuffer`
 * fallback when cross-origin isolation is unavailable).
 */
export class AtomicsWorkQueue {
  readonly buffer: ArrayBufferLike
  readonly control: Int32Array
  readonly isShared: boolean

  private constructor(buffer: ArrayBufferLike) {
    if (buffer.byteLength < ATOMICS_WORK_QUEUE_BYTES) {
      throw new Error(
        `AtomicsWorkQueue: buffer must be at least ${ATOMICS_WORK_QUEUE_BYTES} bytes, got ${buffer.byteLength}`,
      )
    }
    this.buffer = buffer
    this.control = new Int32Array(buffer, 0, ATOMICS_WORK_QUEUE_SLOTS)
    this.isShared = isSharedArrayBufferLike(buffer)
  }

  static create(totalJobs: number, options?: SharedMemoryAvailabilityOptions): AtomicsWorkQueue {
    const count = Math.max(0, Math.floor(totalJobs))
    const useShared = isSharedMemoryAvailable(options?.crossOriginIsolated)
    const buffer = useShared
      ? new SharedArrayBuffer(ATOMICS_WORK_QUEUE_BYTES)
      : new ArrayBuffer(ATOMICS_WORK_QUEUE_BYTES)
    const queue = new AtomicsWorkQueue(buffer)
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

  get nextCursor(): number {
    return Atomics.load(this.control, NEXT_SLOT)
  }

  get completedCount(): number {
    return Atomics.load(this.control, COMPLETED_SLOT)
  }

  isAborted(): boolean {
    return Atomics.load(this.control, ABORT_SLOT) !== 0
  }

  abort(): void {
    Atomics.store(this.control, ABORT_SLOT, 1)
  }

  reset(totalJobs: number): void {
    const count = Math.max(0, Math.floor(totalJobs))
    Atomics.store(this.control, ABORT_SLOT, 0)
    Atomics.store(this.control, TOTAL_SLOT, count)
    Atomics.store(this.control, COMPLETED_SLOT, 0)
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

  /**
   * Atomically claim the next unclaimed job index, or return `-1` when all
   * jobs have been claimed or the abort flag has been raised.
   */
  claimNext(): number {
    const chunk = this.claimChunk(1)
    return chunk === null ? -1 : chunk.start
  }

  markCompleted(count = 1): number {
    return Atomics.add(this.control, COMPLETED_SLOT, count) + count
  }
}
