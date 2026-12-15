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

import type { Matrix2D } from '../../types/project'
import { createHash64, formatHash64, mixTypedViewHash } from '../bufferHash'
import {
  importedModelCacheTransformKey,
  type ImportedModelCacheTransformInput,
} from '../importedModelTransform'

/** Strict 128 MiB byte budget for snapshot-scoped derived geometry artifacts. */
export const WORKER_GEOMETRY_CACHE_MAX_BYTES = 128 * 1024 * 1024

export type WorkerGeometryArtifactKind =
  | 'heightMap'
  | 'exactCutterSupport'
  | 'zSliceContours'
  | 'meshBuckets'

export interface WorkerGeometryCacheBBox {
  readonly minX: number
  readonly maxX: number
  readonly minY: number
  readonly maxY: number
}

export interface WorkerGeometryCacheQueryParams {
  readonly cellSize?: number
  readonly bbox?: WorkerGeometryCacheBBox
  readonly toolRadius?: number
  readonly toolType?: string
  readonly vBitAngle?: number | null
  readonly zLevel?: number
  readonly decimationTolerance?: number
  readonly extraKey?: string
}

export interface WorkerGeometryCacheKeyParams {
  readonly kind: WorkerGeometryArtifactKind
  readonly definitionId: string
  readonly meshHash?: string
  readonly stl?: (ImportedModelCacheTransformInput & object) | null
  readonly transform: Matrix2D
  readonly zTop: number
  readonly zBottom: number
  readonly query?: WorkerGeometryCacheQueryParams
}

export interface WorkerGeometryCacheStats {
  readonly hits: number
  readonly misses: number
  readonly evictions: number
  readonly residentBytes: number
  readonly entryCount: number
  readonly maxBytes: number
}

export interface GetOrBuildCachedArtifactOptions<T> {
  readonly estimateBytes?: (artifact: T) => number
  readonly freeze?: boolean
  readonly onEvict?: (artifact: T) => void
}

interface CacheEntry {
  bytes: number
  readonly value: unknown
  readonly onEvict?: (value: unknown) => void
}

const entries = new Map<string, CacheEntry>()
const evictHooks = new WeakMap<object, () => void>()
const registeredHookTargets = new Set<WeakRef<object>>()
let meshFingerprintCache = new WeakMap<Float32Array, WeakMap<Uint32Array, string>>()
let residentBytes = 0
let hits = 0
let misses = 0
let evictions = 0

function formatNumber(value: number | null | undefined): string {
  if (value === undefined || value === null) return 'none'
  if (Number.isNaN(value)) return 'NaN'
  return Object.is(value, -0) ? '0' : String(value)
}

function formatBBox(bbox: WorkerGeometryCacheBBox | undefined): string {
  if (!bbox) return 'none'
  return `${formatNumber(bbox.minX)},${formatNumber(bbox.maxX)},${formatNumber(bbox.minY)},${formatNumber(bbox.maxY)}`
}

/**
 * Deterministic key for derived immutable worker geometry artifacts.
 * Encodes mesh definition/hash, full 2D affine matrix, 3D orientation,
 * scale, Z span, Bottom-setup turnover mark (`isModelTurnedOver`), and
 * query parameters (`cellSize`, `bbox`, `toolRadius`, `zLevel`, `decimationTolerance`).
 */
export function buildWorkerGeometryCacheKey(params: WorkerGeometryCacheKeyParams): string {
  const query = params.query
  return [
    params.kind,
    params.definitionId,
    params.meshHash ?? 'none',
    importedModelCacheTransformKey(params.stl, params.transform, params.zTop, params.zBottom),
    formatNumber(query?.cellSize),
    formatBBox(query?.bbox),
    formatNumber(query?.toolRadius),
    query?.toolType ?? 'none',
    formatNumber(query?.vBitAngle),
    formatNumber(query?.zLevel),
    formatNumber(query?.decimationTolerance),
    query?.extraKey ?? 'none',
  ].join('|')
}

/**
 * Exact, deterministic FNV-1a fingerprint over every coordinate and index bit
 * of a transformed triangle mesh buffer (`Uint32Array` view over `positions`
 * and `index`). Detects single interior vertex/Z perturbations.
 */
export function exactMeshBufferFingerprint(positions: Float32Array, index: Uint32Array): string {
  let byIndex = meshFingerprintCache.get(positions)
  const cached = byIndex?.get(index)
  if (cached !== undefined) return cached

  const state = createHash64(0x811c9dc5 ^ positions.length, 0x9e3779b9 ^ index.length)
  mixTypedViewHash(state, positions)
  mixTypedViewHash(state, index)
  const fp = `${positions.length}:${index.length}:${formatHash64(state)}`
  if (!byIndex) {
    byIndex = new WeakMap<Uint32Array, string>()
    meshFingerprintCache.set(positions, byIndex)
  }
  byIndex.set(index, fp)
  return fp
}

/**
 * Estimate memory footprint in bytes of a derived artifact (`HeightMap`,
 * `ExactCutterSupport`, Z-slice contour set, or mesh buckets).
 */
export function estimateDerivedArtifactBytes(value: unknown, visited = new WeakSet<object>()): number {
  if (value === null || value === undefined) return 0
  if (typeof value === 'string') return 32 + value.length * 2
  if (typeof value !== 'object') return 8
  if (ArrayBuffer.isView(value)) return value.byteLength
  if (value instanceof ArrayBuffer) return value.byteLength
  if (visited.has(value)) return 0
  visited.add(value)

  if (Array.isArray(value)) {
    let total = 32 + value.length * 8
    for (let i = 0; i < value.length; i += 1) {
      total += estimateDerivedArtifactBytes(value[i], visited)
    }
    return total
  }

  let total = 64
  const record = value as Record<string, unknown>
  for (const key of Object.keys(record)) {
    total += estimateDerivedArtifactBytes(record[key], visited)
  }
  return total
}

/**
 * Recursively freeze plain objects and arrays on a cached artifact while
 * skipping TypedArray views / ArrayBuffers (`Object.freeze` throws on
 * populated ArrayBufferViews) and functions.
 */
function freezeCachedArtifact<T>(value: T, visited = new WeakSet<object>()): Readonly<T> {
  if (value === null || typeof value !== 'object') return value
  if (ArrayBuffer.isView(value) || value instanceof ArrayBuffer) return value
  if (visited.has(value)) return value
  visited.add(value)

  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      freezeCachedArtifact(value[i], visited)
    }
    return Object.freeze(value)
  }

  const record = value as Record<string, unknown>
  for (const key of Object.keys(record)) {
    freezeCachedArtifact(record[key], visited)
  }
  return Object.freeze(value)
}

/** Return `true` when `key` is resident in the cache without mutating stats or LRU order. */
export function hasCachedArtifact(key: string): boolean {
  return entries.has(key)
}

/**
 * Adjust the accounted byte size of a resident cache entry (e.g., when
 * transferring shared WASM handle ownership to another live cache entry on eviction).
 */
export function adjustCachedArtifactBytesDelta(key: string, deltaBytes: number): void {
  if (!Number.isFinite(deltaBytes) || deltaBytes === 0) return
  const entry = entries.get(key)
  if (!entry) return
  const nextBytes = Math.max(64, Math.ceil(entry.bytes + deltaBytes))
  const appliedDelta = nextBytes - entry.bytes
  entry.bytes = nextBytes
  residentBytes = Math.max(0, residentBytes + appliedDelta)
}

/** Look up an already-cached artifact without building on miss. */
export function getCachedArtifact<T>(key: string): Readonly<T> | undefined {
  const entry = entries.get(key)
  if (!entry) return undefined
  entries.delete(key)
  entries.set(key, entry)
  hits += 1
  return entry.value as Readonly<T>
}

/**
 * Register a disposal callback invoked when `artifact` is evicted by LRU or
 * cleared via `clearWorkerGeometryCache()` (used to release WASM handles).
 */
export function registerWorkerCacheEvictHook(artifact: object, onEvict: () => void): void {
  if (!evictHooks.has(artifact)) {
    if (registeredHookTargets.size > 256) {
      for (const ref of registeredHookTargets) {
        if (ref.deref() === undefined) registeredHookTargets.delete(ref)
      }
    }
    registeredHookTargets.add(new WeakRef(artifact))
  }
  evictHooks.set(artifact, onEvict)
}

function invokeEntryEvict(entry: CacheEntry | undefined): void {
  if (!entry) return
  entry.onEvict?.(entry.value)
  if (entry.value !== null && typeof entry.value === 'object') {
    const hook = evictHooks.get(entry.value as object)
    if (hook) {
      evictHooks.delete(entry.value as object)
      hook()
    }
  }
}

export function insertCachedArtifact<T>(
  key: string,
  built: T,
  options?: GetOrBuildCachedArtifactOptions<T>,
): Readonly<T> {
  const shouldFreeze = options?.freeze ?? true
  const value = shouldFreeze ? freezeCachedArtifact(built) : (built as Readonly<T>)
  const rawBytes = options?.estimateBytes ? options.estimateBytes(built) : estimateDerivedArtifactBytes(built)
  const bytes = Number.isFinite(rawBytes) && rawBytes > 0 ? Math.ceil(rawBytes) : 64

  if (bytes > WORKER_GEOMETRY_CACHE_MAX_BYTES) {
    return value
  }

  while (entries.size > 0 && residentBytes + bytes > WORKER_GEOMETRY_CACHE_MAX_BYTES) {
    const oldestKey = entries.keys().next().value
    if (oldestKey === undefined) break
    const oldest = entries.get(oldestKey)
    entries.delete(oldestKey)
    if (oldest) {
      residentBytes = Math.max(0, residentBytes - oldest.bytes)
      invokeEntryEvict(oldest)
    }
    evictions += 1
  }

  const onEvict = options?.onEvict
    ? (v: unknown) => {
        options.onEvict?.(v as T)
      }
    : undefined
  entries.set(key, { bytes, value, ...(onEvict ? { onEvict } : {}) })
  residentBytes += bytes
  return value
}

/**
 * Return a cached derived artifact or build, freeze, and insert it under the
 * 128 MiB LRU budget. Entries exceeding 128 MiB are returned directly without
 * retaining or evicting smaller entries.
 */
export function getOrBuildCachedArtifact<T>(
  key: string,
  build: () => T,
  options?: GetOrBuildCachedArtifactOptions<T>,
): Readonly<T> {
  const existing = entries.get(key)
  if (existing) {
    entries.delete(key)
    entries.set(key, existing)
    hits += 1
    return existing.value as Readonly<T>
  }

  misses += 1
  return insertCachedArtifact(key, build(), options)
}

/**
 * Async variant of {@link getOrBuildCachedArtifact}: checks the cache first,
 * awaits `build()` on miss, and inserts the result under the 128 MiB LRU budget.
 */
export async function getOrBuildCachedArtifactAsync<T>(
  key: string,
  build: () => Promise<T>,
  options?: GetOrBuildCachedArtifactOptions<T>,
): Promise<Readonly<T>> {
  const existing = entries.get(key)
  if (existing) {
    entries.delete(key)
    entries.set(key, existing)
    hits += 1
    return existing.value as Readonly<T>
  }

  misses += 1
  const built = await build()
  const existingAfterAwait = entries.get(key)
  if (existingAfterAwait) {
    entries.delete(key)
    entries.set(key, existingAfterAwait)
    return existingAfterAwait.value as Readonly<T>
  }
  return insertCachedArtifact(key, built, options)
}

/** Clear all cached worker geometry artifacts and reset `residentBytes` to 0. */
export function clearWorkerGeometryCache(): void {
  for (const entry of entries.values()) {
    invokeEntryEvict(entry)
  }
  entries.clear()
  residentBytes = 0
  meshFingerprintCache = new WeakMap<Float32Array, WeakMap<Uint32Array, string>>()
  for (const ref of registeredHookTargets) {
    const target = ref.deref()
    if (target !== undefined) {
      const hook = evictHooks.get(target)
      if (hook) {
        evictHooks.delete(target)
        hook()
      }
    }
  }
  registeredHookTargets.clear()
}

/** Snapshot of cache hit/miss/eviction counters and resident memory usage. */
export function getWorkerGeometryCacheStats(): WorkerGeometryCacheStats {
  return {
    hits,
    misses,
    evictions,
    residentBytes,
    entryCount: entries.size,
    maxBytes: WORKER_GEOMETRY_CACHE_MAX_BYTES,
  }
}

/** Reset hit/miss/eviction counters (intended for isolated unit tests). */
export function resetWorkerGeometryCacheStats(): void {
  hits = 0
  misses = 0
  evictions = 0
}
