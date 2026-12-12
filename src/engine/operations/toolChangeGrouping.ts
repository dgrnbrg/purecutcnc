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

import type { Tool } from '../../types/project'
import type { CamPlanOperationDraft, CamPlanTool } from './camPlan/types'

const MM_PER_INCH = 25.4
const DIAMETER_QUANTIZATION_SCALE = 1e6

export interface ToolChangeGroupingAdapter<T> {
  getKey: (item: T) => string
  getDependencies: (item: T) => readonly string[]
  getChainRootKey: (item: T) => string | null | undefined
  getToolRef: (item: T) => string | null
  getToolDiameterMm: (item: T) => number
  isEnabled?: (item: T) => boolean
}

interface AtomicBlock<T> {
  readonly blockIndex: number
  readonly originalIndex: number
  readonly items: T[]
  readonly hasEnabledItem: boolean
  readonly entryToolRef: string | null
  readonly exitToolRef: string | null
  readonly diameterKey: number
  readonly staysOnEntryTool: boolean
}

class BinaryHeap<T> {
  private readonly items: T[] = []
  private readonly compare: (a: T, b: T) => number

  constructor(compare: (a: T, b: T) => number) {
    this.compare = compare
  }

  get size(): number {
    return this.items.length
  }

  push(value: T): void {
    this.items.push(value)
    this.siftUp(this.items.length - 1)
  }

  pop(): T | undefined {
    const count = this.items.length
    if (count === 0) return undefined
    const top = this.items[0]!
    const last = this.items.pop()!
    if (count > 1) {
      this.items[0] = last
      this.siftDown(0)
    }
    return top
  }

  private siftUp(index: number): void {
    let cursor = index
    while (cursor > 0) {
      const parent = (cursor - 1) >> 1
      if (this.compare(this.items[cursor]!, this.items[parent]!) >= 0) break
      const swap = this.items[parent]!
      this.items[parent] = this.items[cursor]!
      this.items[cursor] = swap
      cursor = parent
    }
  }

  private siftDown(index: number): void {
    let cursor = index
    const count = this.items.length
    while (true) {
      const left = cursor * 2 + 1
      if (left >= count) break
      const right = left + 1
      let best = left
      if (right < count && this.compare(this.items[right]!, this.items[left]!) < 0) {
        best = right
      }
      if (this.compare(this.items[best]!, this.items[cursor]!) >= 0) break
      const swap = this.items[cursor]!
      this.items[cursor] = this.items[best]!
      this.items[best] = swap
      cursor = best
    }
  }
}

function toDiameterMm(tool: Pick<Tool, 'diameter' | 'units'>): number {
  if (!Number.isFinite(tool.diameter) || tool.diameter <= 0) return 0
  return tool.units === 'inch' ? tool.diameter * MM_PER_INCH : tool.diameter
}

function quantizeDiameterKey(diameterMm: number): number {
  if (!Number.isFinite(diameterMm) || diameterMm <= 0) return 0
  return Math.round(diameterMm * DIAMETER_QUANTIZATION_SCALE)
}

function compareCoarseToFine<T>(a: AtomicBlock<T>, b: AtomicBlock<T>): number {
  if (a.diameterKey !== b.diameterKey) return b.diameterKey - a.diameterKey
  if (a.staysOnEntryTool !== b.staysOnEntryTool) return a.staysOnEntryTool ? -1 : 1
  return a.originalIndex - b.originalIndex
}

function compareWithinActiveTool<T>(a: AtomicBlock<T>, b: AtomicBlock<T>): number {
  if (a.staysOnEntryTool !== b.staysOnEntryTool) return a.staysOnEntryTool ? -1 : 1
  if (a.diameterKey !== b.diameterKey) return b.diameterKey - a.diameterKey
  return a.originalIndex - b.originalIndex
}

function buildAtomicBlocks<T>(
  items: readonly T[],
  adapter: ToolChangeGroupingAdapter<T>,
): { blocks: AtomicBlock<T>[]; keyToBlockIndex: Map<string, number> } {
  const isEnabled = adapter.isEnabled ?? (() => true)

  // Only top-level items (without a chain root) can anchor a #1316 atomic chain block.
  const validRootKeys = new Set<string>()
  for (const item of items) {
    if (!adapter.getChainRootKey(item)) {
      const key = adapter.getKey(item)
      if (!validRootKeys.has(key)) validRootKeys.add(key)
    }
  }

  const rawBlocks: Array<{ originalIndex: number; items: T[] }> = []
  const blockByRootKey = new Map<string, { originalIndex: number; items: T[] }>()

  for (let index = 0; index < items.length; index += 1) {
    const item = items[index]!
    const rootKey = adapter.getChainRootKey(item)
    if (rootKey && validRootKeys.has(rootKey)) continue
    const entry = { originalIndex: index, items: [item] }
    rawBlocks.push(entry)
    const key = adapter.getKey(item)
    if (!rootKey && !blockByRootKey.has(key)) {
      blockByRootKey.set(key, entry)
    }
  }

  for (const item of items) {
    const rootKey = adapter.getChainRootKey(item)
    if (!rootKey || !validRootKeys.has(rootKey)) continue
    blockByRootKey.get(rootKey)?.items.push(item)
  }

  const keyToBlockIndex = new Map<string, number>()
  const blocks: AtomicBlock<T>[] = rawBlocks.map((raw, blockIndex) => {
    for (const item of raw.items) {
      const key = adapter.getKey(item)
      if (!keyToBlockIndex.has(key)) keyToBlockIndex.set(key, blockIndex)
    }
    const enabledItems = raw.items.filter(isEnabled)
    const representative = enabledItems.length > 0 ? enabledItems : raw.items
    const entryItem = representative[0]!
    const exitItem = representative[representative.length - 1]!
    const entryToolRef = adapter.getToolRef(entryItem)
    const exitToolRef = adapter.getToolRef(exitItem)
    const diameterKey = entryToolRef === null ? 0 : quantizeDiameterKey(adapter.getToolDiameterMm(entryItem))
    return {
      blockIndex,
      originalIndex: raw.originalIndex,
      items: raw.items,
      hasEnabledItem: enabledItems.length > 0,
      entryToolRef,
      exitToolRef,
      diameterKey,
      staysOnEntryTool: entryToolRef !== null && entryToolRef === exitToolRef,
    }
  })

  return { blocks, keyToBlockIndex }
}

function nextReadyBlock<T>(
  activeToolRef: string | null,
  readyByToolRef: Map<string, BinaryHeap<AtomicBlock<T>>>,
  readyAll: BinaryHeap<AtomicBlock<T>>,
  emitted: readonly boolean[],
): AtomicBlock<T> | undefined {
  if (activeToolRef !== null) {
    const bucket = readyByToolRef.get(activeToolRef)
    while (bucket && bucket.size > 0) {
      const candidate = bucket.pop()!
      if (!emitted[candidate.blockIndex]) return candidate
    }
  }
  while (readyAll.size > 0) {
    const candidate = readyAll.pop()!
    if (!emitted[candidate.blockIndex]) return candidate
  }
  return undefined
}

function nextCycleFallbackBlock<T>(
  blocks: readonly AtomicBlock<T>[],
  inDegree: ArrayLike<number>,
  emitted: readonly boolean[],
): AtomicBlock<T> | undefined {
  let best: AtomicBlock<T> | undefined
  let bestInDegree = Number.POSITIVE_INFINITY
  for (let index = 0; index < blocks.length; index += 1) {
    if (emitted[index]) continue
    const block = blocks[index]!
    const degree = inDegree[index]!
    if (degree < bestInDegree || (degree === bestInDegree && best && block.originalIndex < best.originalIndex)) {
      best = block
      bestInDegree = degree
    }
  }
  return best
}

/**
 * Reorders a dependency DAG via Kahn's priority-queue topological sort to
 * minimize tool changes while keeping #1316 operationChain blocks atomic.
 *
 * Ready priority:
 * 1. Matches the active spindle toolRef (stay-on-tool blocks before tool-switching chains).
 * 2. Largest-to-smallest cutter diameter (coarse-to-fine).
 * 3. Original input order.
 */
export function groupByToolChange<T>(
  items: readonly T[],
  adapter: ToolChangeGroupingAdapter<T>,
  initialActiveToolRef: string | null = null,
): T[] {
  if (items.length <= 1) return [...items]

  const { blocks, keyToBlockIndex } = buildAtomicBlocks(items, adapter)
  if (blocks.length <= 1) return blocks.flatMap((block) => block.items)

  const blockCount = blocks.length
  const successors: number[][] = Array.from({ length: blockCount }, () => [])
  const inDegree = new Int32Array(blockCount)

  for (let toIndex = 0; toIndex < blockCount; toIndex += 1) {
    const predecessors = new Set<number>()
    for (const item of blocks[toIndex]!.items) {
      for (const dependencyKey of adapter.getDependencies(item)) {
        const fromIndex = keyToBlockIndex.get(dependencyKey)
        if (fromIndex === undefined || fromIndex === toIndex || predecessors.has(fromIndex)) continue
        predecessors.add(fromIndex)
        successors[fromIndex]!.push(toIndex)
      }
    }
    inDegree[toIndex] = predecessors.size
  }

  const readyAll = new BinaryHeap<AtomicBlock<T>>(compareCoarseToFine)
  const readyByToolRef = new Map<string, BinaryHeap<AtomicBlock<T>>>()
  const enqueueReady = (block: AtomicBlock<T>): void => {
    readyAll.push(block)
    if (block.entryToolRef !== null) {
      let bucket = readyByToolRef.get(block.entryToolRef)
      if (!bucket) {
        bucket = new BinaryHeap<AtomicBlock<T>>(compareWithinActiveTool)
        readyByToolRef.set(block.entryToolRef, bucket)
      }
      bucket.push(block)
    }
  }

  for (let index = 0; index < blockCount; index += 1) {
    if (inDegree[index] === 0) enqueueReady(blocks[index]!)
  }

  const emitted = new Array<boolean>(blockCount).fill(false)
  const result: T[] = []
  let activeToolRef = initialActiveToolRef
  let emittedCount = 0

  while (emittedCount < blockCount) {
    const chosen = nextReadyBlock(activeToolRef, readyByToolRef, readyAll, emitted)
      ?? nextCycleFallbackBlock(blocks, inDegree, emitted)
    if (!chosen) break

    emitted[chosen.blockIndex] = true
    emittedCount += 1
    result.push(...chosen.items)
    if (chosen.hasEnabledItem) {
      activeToolRef = chosen.exitToolRef
    }

    for (const successorIndex of successors[chosen.blockIndex]!) {
      if (emitted[successorIndex]) continue
      inDegree[successorIndex]! -= 1
      if (inDegree[successorIndex] === 0) {
        enqueueReady(blocks[successorIndex]!)
      }
    }
  }

  return result
}

/**
 * Reorders CAM Plan operation drafts using Kahn's priority-queue topological sort
 * over `dependencies`, keeping #1316 `chain` blocks strictly contiguous and atomic.
 */
export function groupCamPlanOperationsByTool(
  operations: readonly CamPlanOperationDraft[],
  tools: readonly (CamPlanTool | Tool)[] = [],
  initialActiveToolRef: string | null = null,
): CamPlanOperationDraft[] {
  if (operations.length <= 1) return [...operations]
  const toolDiameterById = new Map<string, number>()
  for (const entry of tools) {
    const tool = 'tool' in entry ? entry.tool : entry
    toolDiameterById.set(entry.id, toDiameterMm(tool))
  }
  return groupByToolChange(
    operations,
    {
      getKey: (draft) => draft.key,
      getDependencies: (draft) => draft.dependencies,
      getChainRootKey: (draft) => draft.chain?.rootKey ?? draft.operation.chainLink?.rootId,
      getToolRef: (draft) => draft.operation.toolRef,
      getToolDiameterMm: (draft) => {
        const ref = draft.operation.toolRef
        return ref !== null ? (toolDiameterById.get(ref) ?? 0) : 0
      },
      isEnabled: (draft) => draft.enabled,
    },
    initialActiveToolRef,
  )
}
