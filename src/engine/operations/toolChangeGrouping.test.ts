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

import { defaultOperationForTarget } from '../../store/helpers/operationDefaults'
import { defaultTool, newProject, type Operation, type Tool } from '../../types/project'
import type { CamPlanOperationDraft, CamPlanTool } from './camPlan/types'
import { flatBottomVCarveChain, operationChainPrefix } from './operationChains'
import { groupByToolChange, groupCamPlanOperationsByTool } from './toolChangeGrouping'

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(`Assertion failed: ${message}`)
}

function makeTool(
  id: string,
  diameter: number,
  type: Tool['type'] = 'flat_endmill',
  units: Tool['units'] = 'inch',
): Tool {
  return {
    ...defaultTool(units, 1),
    id,
    name: id,
    type,
    units,
    diameter,
    vBitAngle: type === 'v_bit' ? 60 : null,
  }
}

function makeCamPlanTool(tool: Tool): CamPlanTool {
  return {
    id: tool.id,
    source: 'existing',
    tool,
  }
}

interface DraftOptions {
  key: string
  tool: Tool | null
  dependencies?: string[]
  chain?: { rootKey: string; role: 'rest' | 'required' }
  chainLink?: { rootId: string; role: 'rest' | 'required' }
  kind?: Operation['kind']
  pass?: Operation['pass']
  enabled?: boolean
  flatBottomVCarve?: boolean
}

const BASE_PROJECT = newProject('toolChangeGrouping test', 'inch')

function makeDraft(options: DraftOptions): CamPlanOperationDraft {
  const kind = options.kind ?? 'pocket'
  const pass = options.pass ?? 'rough'
  const target = { source: 'features' as const, featureIds: ['f1'] }
  const base = defaultOperationForTarget(
    BASE_PROJECT,
    kind,
    pass,
    target,
    0,
    options.tool
      ? { tool: options.tool, toolRef: options.tool.id }
      : { tool: defaultTool('inch', 1), toolRef: null },
  )
  const operation: Operation = {
    ...base,
    id: options.key,
    name: options.key,
    enabled: options.enabled ?? true,
    toolRef: options.tool?.id ?? null,
    target,
    ...(options.chainLink ? { chainLink: options.chainLink } : {}),
    ...(options.flatBottomVCarve ? { flatBottomVCarve: {} } : {}),
  }
  return {
    key: options.key,
    enabled: options.enabled ?? true,
    operation,
    targetLabel: options.key,
    rationale: options.key,
    toolReason: options.key,
    toolOptions: options.tool ? [options.tool.id] : [],
    coveredFeatureIds: ['f1'],
    dependencies: options.dependencies ?? [],
    hardError: null,
    staleReason: null,
    userOverrides: [],
    ...(options.chain ? { chain: options.chain } : {}),
  }
}

function keysOf(drafts: readonly CamPlanOperationDraft[]): string[] {
  return drafts.map((draft) => draft.key)
}

function countToolChanges(drafts: readonly CamPlanOperationDraft[]): number {
  let changes = 0
  let active: string | null = null
  for (const draft of drafts) {
    if (!draft.enabled) continue
    const next = draft.operation.toolRef
    if (active !== null && next !== null && next !== active) {
      changes += 1
    }
    if (next !== null) active = next
  }
  return changes
}

function assertDependenciesRespected(drafts: readonly CamPlanOperationDraft[]): void {
  const indexByKey = new Map(drafts.map((draft, index) => [draft.key, index]))
  for (const draft of drafts) {
    const index = indexByKey.get(draft.key)!
    for (const dep of draft.dependencies) {
      const depIndex = indexByKey.get(dep)
      if (depIndex !== undefined) {
        assert(depIndex < index, `${dep} (at ${depIndex}) must precede ${draft.key} (at ${index})`)
      }
    }
  }
}

function testSetupDependencyPreservation(): void {
  const quarter = makeTool('quarter', 0.25)
  const eighth = makeTool('eighth', 0.125)
  const sixteenth = makeTool('sixteenth', 0.0625)
  const tools = [quarter, eighth, sixteenth].map(makeCamPlanTool)

  // Diamond + final outside-separation gate: even though outside-rough uses 1/4"
  // (largest diameter and matching initial surface rough), it depends on all
  // internal operations and must remain last before outside-finish.
  const drafts = [
    makeDraft({ key: 'surface-rough', tool: quarter }),
    makeDraft({ key: 'pocket-rough', tool: eighth }),
    makeDraft({ key: 'pocket-finish', tool: quarter, dependencies: ['pocket-rough'], pass: 'finish' }),
    makeDraft({ key: 'model-finish', tool: sixteenth, dependencies: ['surface-rough'], kind: 'finish_surface', pass: 'finish' }),
    makeDraft({
      key: 'outside-rough',
      tool: quarter,
      kind: 'edge_route_outside',
      dependencies: ['surface-rough', 'pocket-rough', 'pocket-finish', 'model-finish'],
    }),
    makeDraft({
      key: 'outside-finish',
      tool: quarter,
      kind: 'edge_route_outside',
      pass: 'finish',
      dependencies: ['outside-rough'],
    }),
  ]

  const ordered = groupCamPlanOperationsByTool(drafts, tools)
  assertDependenciesRespected(ordered)
  const keys = keysOf(ordered)
  assert(
    keys.indexOf('outside-rough') > keys.indexOf('model-finish')
      && keys.indexOf('outside-rough') > keys.indexOf('pocket-finish'),
    'outside-rough waits for all internal dependencies despite 1/4" diameter',
  )
  assert(
    keys.indexOf('outside-finish') > keys.indexOf('outside-rough'),
    'outside-finish remains after outside-rough',
  )
  assert(
    keys[0] === 'surface-rough' && keys.indexOf('pocket-rough') < keys.indexOf('pocket-finish'),
    'coarse-to-fine starts on 1/4" surface-rough and respects pocket rough->finish order',
  )
}

function testAtomicOperationChainBlocks(): void {
  const quarter = makeTool('quarter', 0.25)
  const eighth = makeTool('eighth', 0.125)
  const vBit = makeTool('vbit', 0.125, 'v_bit')
  const tools = [quarter, eighth, vBit].map(makeCamPlanTool)

  // Linked pocket chain: [pocket-a-rough (1/4"), pocket-a-rest (1/8"), pocket-a-vcarve (vbit)]
  // plus independent operations wanting 1/4", 1/8", and vbit.
  // Nothing may be inserted inside the [pocket-a-rough, pocket-a-rest, pocket-a-vcarve] block.
  const drafts = [
    makeDraft({ key: 'pocket-a-rough', tool: quarter, flatBottomVCarve: true }),
    makeDraft({
      key: 'pocket-a-rest',
      tool: eighth,
      dependencies: ['pocket-a-rough'],
      chain: { rootKey: 'pocket-a-rough', role: 'rest' },
    }),
    makeDraft({
      key: 'pocket-a-vcarve',
      tool: vBit,
      kind: 'v_carve_medial',
      pass: 'finish',
      dependencies: ['pocket-a-rough'],
      chain: { rootKey: 'pocket-a-rough', role: 'required' },
    }),
    makeDraft({ key: 'pocket-b-rough', tool: eighth }),
    makeDraft({ key: 'engrave-other', tool: vBit, kind: 'v_carve_medial', pass: 'finish' }),
    makeDraft({ key: 'surface-clean', tool: quarter, kind: 'surface_clean' }),
  ]

  const ordered = groupCamPlanOperationsByTool(drafts, tools)
  assertDependenciesRespected(ordered)
  const keys = keysOf(ordered)
  const rootIndex = keys.indexOf('pocket-a-rough')
  assert(
    keys[rootIndex + 1] === 'pocket-a-rest' && keys[rootIndex + 2] === 'pocket-a-vcarve',
    '#1316 chain block stays strictly contiguous in exact internal order',
  )
  // Standalone 1/4" surface-clean runs before the tool-switching chain block (both d=0.25",
  // surface-clean stays on 1/4"), then the atomic chain runs [quarter -> eighth -> vbit],
  // then active tool is vbit so engrave-other runs immediately before pocket-b-rough (eighth)!
  assert(
    keys.indexOf('surface-clean') < rootIndex,
    'stay-on-tool 1/4" block runs before 1/4"->1/8"->vbit chain at same diameter',
  )
  assert(
    keys[rootIndex + 3] === 'engrave-other',
    'exit tool of atomic chain (vbit) chains directly into matching vbit operation',
  )

  // Verify against the authoritative #1316 operationChains oracle.
  const materializedOps: Operation[] = ordered.map((draft) => ({
    ...draft.operation,
    chainLink: draft.chain ? { rootId: draft.chain.rootKey, role: draft.chain.role } : undefined,
  }))
  const rootOp = materializedOps.find((op) => op.id === 'pocket-a-rough')!
  assert(flatBottomVCarveChain(materializedOps, rootOp) !== null, 'flatBottomVCarveChain oracle accepts ordered output')
  for (const op of materializedOps) {
    assert(operationChainPrefix(materializedOps, op) !== null, `operationChainPrefix oracle accepts ${op.id}`)
  }
}

function testAtomicChainExitToolContinuationAndNonChainedFinish(): void {
  const quarter = makeTool('quarter', 0.25)
  const eighth = makeTool('eighth', 0.125)
  const tools = [quarter, eighth].map(makeCamPlanTool)

  // Mirrors createCamPlan + reconcileLinkedPocket:
  // pocket-1: rough (1/4") -> rest (1/8", chained) ; pocket-1-finish (1/4", depends on rough, NOT chained)
  // pocket-2: rough (1/8") -> finish (1/8", depends on rough)
  const drafts = [
    makeDraft({ key: 'p1-rough', tool: quarter }),
    makeDraft({ key: 'p1-rest', tool: eighth, dependencies: ['p1-rough'], chain: { rootKey: 'p1-rough', role: 'rest' } }),
    makeDraft({ key: 'p1-finish', tool: quarter, pass: 'finish', dependencies: ['p1-rough'] }),
    makeDraft({ key: 'p2-rough', tool: eighth }),
    makeDraft({ key: 'p2-finish', tool: eighth, pass: 'finish', dependencies: ['p2-rough'] }),
  ]

  const ordered = groupCamPlanOperationsByTool(drafts, tools)
  assertDependenciesRespected(ordered)
  assert(
    keysOf(ordered).join(',') === 'p1-rough,p1-rest,p2-rough,p2-finish,p1-finish',
    `expected exit-tool grouping p1-rough,p1-rest,p2-rough,p2-finish,p1-finish, got ${keysOf(ordered).join(',')}`,
  )
  assert(countToolChanges(ordered) === 2, 'reduces tool changes from 3 to 2 while keeping [p1-rough, p1-rest] atomic')
}

function testChainLinkFallbackAndDisabledChainMember(): void {
  const quarter = makeTool('quarter', 0.25)
  const eighth = makeTool('eighth', 0.125)
  const tools = [quarter, eighth].map(makeCamPlanTool)

  // Uses operation.chainLink instead of draft.chain, and marks the rest pass disabled (restExcluded).
  // Effective exit tool of the atomic block is 1/4" (last enabled op), so p2-quarter runs next!
  const drafts = [
    makeDraft({ key: 'p1-rough', tool: quarter }),
    makeDraft({
      key: 'p1-rest',
      tool: eighth,
      enabled: false,
      dependencies: ['p1-rough'],
      chainLink: { rootId: 'p1-rough', role: 'rest' },
    }),
    makeDraft({ key: 'p2-eighth', tool: eighth }),
    makeDraft({ key: 'p2-quarter', tool: quarter }),
  ]

  const ordered = groupCamPlanOperationsByTool(drafts, tools)
  const keys = keysOf(ordered)
  const rootIndex = keys.indexOf('p1-rough')
  assert(keys[rootIndex + 1] === 'p1-rest', 'operation.chainLink block stays contiguous')
  assert(
    keys.indexOf('p2-quarter') < keys.indexOf('p2-eighth'),
    'disabled rest pass does not falsely switch active spindle tool to 1/8"',
  )
}

function testActiveToolRefGroupingAndSameDiameterDistinction(): void {
  const quarterFlat = makeTool('quarter-flat', 0.25, 'flat_endmill')
  const quarterDrill = makeTool('quarter-drill', 0.25, 'drill')
  const eighthFlat = makeTool('eighth-flat', 0.125, 'flat_endmill')
  const tools = [quarterFlat, quarterDrill, eighthFlat].map(makeCamPlanTool)

  // Interleaved 1/4" flat, 1/4" drill, and 1/8" flat operations
  const drafts = [
    makeDraft({ key: 'flat-q-1', tool: quarterFlat }),
    makeDraft({ key: 'drill-q-1', tool: quarterDrill, kind: 'drilling' }),
    makeDraft({ key: 'flat-e-1', tool: eighthFlat }),
    makeDraft({ key: 'flat-q-2', tool: quarterFlat }),
    makeDraft({ key: 'drill-q-2', tool: quarterDrill, kind: 'drilling' }),
    makeDraft({ key: 'flat-e-2', tool: eighthFlat }),
  ]

  const orderedDefault = groupCamPlanOperationsByTool(drafts, tools)
  assert(
    keysOf(orderedDefault).join(',') === 'flat-q-1,flat-q-2,drill-q-1,drill-q-2,flat-e-1,flat-e-2',
    `active toolRef groups identical tools even across equal-diameter drills, got ${keysOf(orderedDefault).join(',')}`,
  )
  assert(countToolChanges(orderedDefault) === 2, 'only 2 tool changes across 3 distinct tools')

  // Starting with eighth-flat active in the spindle overrides coarse-to-fine (0.125" before 0.25")
  const orderedWithInitial = groupCamPlanOperationsByTool(drafts, tools, 'eighth-flat')
  assert(
    keysOf(orderedWithInitial).join(',') === 'flat-e-1,flat-e-2,flat-q-1,flat-q-2,drill-q-1,drill-q-2',
    `initialActiveToolRef=eighth-flat runs 1/8" group first, got ${keysOf(orderedWithInitial).join(',')}`,
  )
}

function testCoarseToFineAndUnitAwareTieBreaking(): void {
  const half = makeTool('half', 0.5)
  const quarter = makeTool('quarter', 0.25)
  const eighth = makeTool('eighth', 0.125)
  const sixteenth = makeTool('sixteenth', 0.0625)
  const tools = [half, quarter, eighth, sixteenth].map(makeCamPlanTool)

  const drafts = [
    makeDraft({ key: 'fine-16', tool: sixteenth }),
    makeDraft({ key: 'mid-8', tool: eighth }),
    makeDraft({ key: 'coarse-2', tool: half }),
    makeDraft({ key: 'unassigned-1', tool: null }),
    makeDraft({ key: 'unassigned-2', tool: null }),
    makeDraft({ key: 'mid-4', tool: quarter }),
  ]

  const ordered = groupCamPlanOperationsByTool(drafts, tools)
  assert(
    keysOf(ordered).join(',') === 'coarse-2,mid-4,mid-8,fine-16,unassigned-1,unassigned-2',
    `expected coarse-to-fine + unassigned last, got ${keysOf(ordered).join(',')}`,
  )

  // Null toolRef must not count as active tool match even when active is null or after null
  const mixedNull = [
    makeDraft({ key: 'null-first', tool: null }),
    makeDraft({ key: 'q-op', tool: quarter }),
    makeDraft({ key: 'null-second', tool: null }),
  ]
  assert(
    keysOf(groupCamPlanOperationsByTool(mixedNull, tools)).join(',') === 'q-op,null-first,null-second',
    'assigned tool precedes null toolRef regardless of input order',
  )

  // Mixed-unit comparison via raw Tool[] pool: 8 mm > 1/4" (6.35 mm) > 3 mm
  const mm3 = makeTool('t3', 3, 'flat_endmill', 'mm')
  const inQuarter = makeTool('t635', 0.25, 'flat_endmill', 'inch')
  const mm8 = makeTool('t8', 8, 'flat_endmill', 'mm')
  const mixed = [
    makeDraft({ key: 'mm-3', tool: mm3 }),
    makeDraft({ key: 'in-quarter', tool: inQuarter }),
    makeDraft({ key: 'mm-8', tool: mm8 }),
  ]
  const orderedMixed = groupCamPlanOperationsByTool(mixed, [mm3, inQuarter, mm8])
  assert(
    keysOf(orderedMixed).join(',') === 'mm-8,in-quarter,mm-3',
    `expected unit-normalized coarse-to-fine mm-8,in-quarter,mm-3, got ${keysOf(orderedMixed).join(',')}`,
  )
}

function testCycleAndNoOpSafety(): void {
  const quarter = makeTool('quarter', 0.25)
  const eighth = makeTool('eighth', 0.125)
  const tools = [quarter, eighth].map(makeCamPlanTool)

  // Empty and single-item no-ops
  assert(groupCamPlanOperationsByTool([], tools).length === 0, 'empty list returns empty list')
  const single = [makeDraft({ key: 'only', tool: quarter })]
  const singleOut = groupCamPlanOperationsByTool(single, tools)
  assert(singleOut.length === 1 && singleOut[0] === single[0], 'single item returns shallow copy')

  // Strictly linear dependency chain where coarse-to-fine would invert if ignored -> no-op
  const linear = [
    makeDraft({ key: 'step-1', tool: eighth }),
    makeDraft({ key: 'step-2', tool: quarter, dependencies: ['step-1'] }),
    makeDraft({ key: 'step-3', tool: eighth, dependencies: ['step-2'] }),
  ]
  const linearSnapshot = JSON.stringify(linear)
  assert(
    keysOf(groupCamPlanOperationsByTool(linear, tools)).join(',') === 'step-1,step-2,step-3',
    'linear chain is preserved without reordering',
  )
  assert(JSON.stringify(linear) === linearSnapshot, 'inputs are never mutated')

  // Unknown dependency + self-dependency
  const missingDep = [
    makeDraft({ key: 'a', tool: eighth, dependencies: ['does-not-exist', 'a'] }),
    makeDraft({ key: 'b', tool: quarter }),
  ]
  assert(
    keysOf(groupCamPlanOperationsByTool(missingDep, tools)).join(',') === 'b,a',
    'unknown and self dependencies do not stall ordering',
  )

  // 2-node cycle with acyclic prefix and suffix
  const cyclic = [
    makeDraft({ key: 'pre', tool: eighth }),
    makeDraft({ key: 'cyc-a', tool: quarter, dependencies: ['pre', 'cyc-b'] }),
    makeDraft({ key: 'cyc-b', tool: eighth, dependencies: ['cyc-a'] }),
    makeDraft({ key: 'post', tool: quarter, dependencies: ['cyc-b'] }),
  ]
  const cyclicOut = groupCamPlanOperationsByTool(cyclic, tools)
  const cyclicKeys = keysOf(cyclicOut)
  assert(cyclicKeys.length === 4 && new Set(cyclicKeys).size === 4, 'cycle output preserves every item once')
  assert(cyclicKeys[0] === 'pre', 'acyclic prefix remains before cycle')
  assert(cyclicKeys.indexOf('post') > cyclicKeys.indexOf('cyc-b'), 'acyclic suffix remains after cycle')

  // Cycle crossing an atomic #1316 chain block + orphaned/nested chain edge cases
  const chainCycle = [
    makeDraft({ key: 'root', tool: quarter, dependencies: ['interleaved'] }),
    makeDraft({ key: 'child', tool: eighth, dependencies: ['root'], chain: { rootKey: 'root', role: 'rest' } }),
    makeDraft({ key: 'interleaved', tool: quarter, dependencies: ['root'] }),
    makeDraft({ key: 'orphan', tool: eighth, chain: { rootKey: 'missing-root', role: 'rest' } }),
  ]
  const chainCycleOut = groupCamPlanOperationsByTool(chainCycle, tools)
  const chainCycleKeys = keysOf(chainCycleOut)
  assert(chainCycleKeys.length === 4 && new Set(chainCycleKeys).size === 4, 'chain cycle keeps all items')
  const rIdx = chainCycleKeys.indexOf('root')
  assert(chainCycleKeys[rIdx + 1] === 'child', 'atomic #1316 chain stays contiguous even under cycle')
}

function testDeterministicScaleWithGenericAdapter(): void {
  interface Node {
    id: string
    deps: string[]
    chainRoot?: string
    tool: string
    d: number
  }
  const nodes: Node[] = []
  for (let i = 0; i < 400; i += 1) {
    const toolIndex = i % 4
    const tool = `t${toolIndex}`
    const d = 10 - toolIndex * 2
    nodes.push({
      id: `n-${i}`,
      deps: i >= 4 ? [`n-${i - 4}`] : [],
      tool,
      d,
    })
  }
  const adapter = {
    getKey: (n: Node) => n.id,
    getDependencies: (n: Node) => n.deps,
    getChainRootKey: (n: Node) => n.chainRoot,
    getToolRef: (n: Node) => n.tool,
    getToolDiameterMm: (n: Node) => n.d,
  }
  const first = groupByToolChange(nodes, adapter)
  const second = groupByToolChange(nodes, adapter)
  assert(first.length === nodes.length, 'all 400 nodes emitted')
  assert(
    first.map((n) => n.id).join(',') === second.map((n) => n.id).join(','),
    'grouping is strictly deterministic across runs',
  )
  // Because n-i only depends on n-(i-4) (same tool), all 100 of t0 run first, then t1, t2, t3!
  let toolTransitions = 0
  for (let i = 1; i < first.length; i += 1) {
    if (first[i]!.tool !== first[i - 1]!.tool) toolTransitions += 1
  }
  assert(toolTransitions === 3, `expected 3 tool transitions across 4 tools, got ${toolTransitions}`)
}

testSetupDependencyPreservation()
testAtomicOperationChainBlocks()
testAtomicChainExitToolContinuationAndNonChainedFinish()
testChainLinkFallbackAndDisabledChainMember()
testActiveToolRefGroupingAndSameDiameterDistinction()
testCoarseToFineAndUnitAwareTieBreaking()
testCycleAndNoOpSafety()
testDeterministicScaleWithGenericAdapter()
console.log('toolChangeGrouping tests passed')
