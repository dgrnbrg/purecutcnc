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
 * Snapshot-scoped result cache for `toolpath.worker.ts`.
 *
 * Pure worker-safe module (zero DOM, zero React, zero Zustand): stores
 * completed non-trace `ToolpathResult` objects keyed by `(operation.id,
 * settingsFingerprint)` for the currently installed snapshot so linked rest
 * chains and engagement/chip-load passes reuse already-generated `opRough` /
 * `opRootFinish` moves at 0 ms without re-running prior operations.
 */

import type { Operation } from '../../types/project'
import type { ToolpathResult } from '../../engine/toolpaths/types'

function canonicalValue(value: unknown): unknown {
  if (value === null || typeof value !== 'object') return value
  if (Array.isArray(value)) {
    return value.map((item) => canonicalValue(item))
  }
  const record = value as Record<string, unknown>
  const keys = Object.keys(record).sort()
  const sorted: Record<string, unknown> = {}
  for (let i = 0; i < keys.length; i += 1) {
    const key = keys[i]
    const entry = record[key]
    if (entry !== undefined) {
      sorted[key] = canonicalValue(entry)
    }
  }
  return sorted
}

/**
 * Deterministic fingerprint of every machining-relevant field on `operation`.
 * Excludes UI-only presentation fields (`name`, `description`, `showToolpath`,
 * `arcFittingEnabled`) so renaming or toggling visibility does not invalidate
 * cached moves, while any override from `linkedRestSettings` changes the key.
 */
export function operationSettingsFingerprint(operation: Operation): string {
  const {
    name: _name,
    description: _description,
    showToolpath: _showToolpath,
    arcFittingEnabled: _arcFittingEnabled,
    ...machiningFields
  } = operation
  return JSON.stringify(canonicalValue(machiningFields))
}

export interface ToolpathWorkerSnapshotCache {
  readonly size: number
  get(operation: Operation): ToolpathResult | undefined
  set(operation: Operation, result: ToolpathResult): void
  clear(): void
  asLookup(): (operation: Operation) => ToolpathResult | undefined
}

export function createToolpathWorkerSnapshotCache(): ToolpathWorkerSnapshotCache {
  const results = new Map<string, ToolpathResult>()
  const cacheKey = (operation: Operation): string =>
    `${operation.id}\0${operationSettingsFingerprint(operation)}`

  const get = (operation: Operation): ToolpathResult | undefined =>
    results.get(cacheKey(operation))

  return {
    get size() {
      return results.size
    },
    get,
    set(operation: Operation, result: ToolpathResult): void {
      results.set(cacheKey(operation), result)
    },
    clear(): void {
      results.clear()
    },
    asLookup(): (operation: Operation) => ToolpathResult | undefined {
      return get
    },
  }
}
