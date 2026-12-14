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
 * Unit tests for the light branches of useSimulationModel.
 * Run with: npx tsx src/app/useSimulationModel.test.ts
 */

import * as React from 'react'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { parseHTML } from 'linkedom'
import { isGpuDeferredGrid, materializeGpuDeferredGrid } from '../engine/simulation/gpuDeferredReplay'
import type { SimulationResult } from '../engine/simulation/types'
import type { ToolpathResult } from '../engine/toolpaths'
import type { Operation, Project, Tool } from '../types/project'
import { newProject, rectProfile } from '../types/project'
import { useSimulationModel } from './useSimulationModel'
import { computeSimulationResult } from './simulationCompute'
import { applySimulationBuild, simulationResultForInput } from './simulationBuild'

function assert(condition: boolean, message: string) {
  if (!condition) throw new Error(`Assertion failed: ${message}`)
}

type UseSimulationModelArgs = Parameters<typeof useSimulationModel>[0]
type UseSimulationModelResult = ReturnType<typeof useSimulationModel>

function renderUseSimulationModel(args: UseSimulationModelArgs): UseSimulationModelResult {
  let captured: UseSimulationModelResult | null = null

  function Capture() {
    // eslint-disable-next-line react-hooks/globals
    captured = useSimulationModel(args)
    return null
  }

  renderToStaticMarkup(createElement(Capture))

  if (!captured) {
    throw new Error('useSimulationModel did not render')
  }
  return captured
}

function makeOperation(overrides: Partial<Operation> = {}): Operation {
  const target = { source: 'features', featureIds: ['feature-1'] } satisfies Operation['target']
  return {
    id: 'op-1',
    name: 'Operation 1',
    kind: 'pocket',
    pass: 'rough',
    enabled: true,
    showToolpath: true,
    debugToolpath: false,
    target,
    toolRef: 'tool-1',
    stepdown: 2,
    stepover: 0.4,
    feed: 800,
    plungeFeed: 300,
    rpm: 18000,
    pocketPattern: 'offset',
    pocketAngle: 0,
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
    finishWalls: true,
    finishFloor: true,
    carveDepth: 1,
    maxCarveDepth: 2,
    cutDirection: 'conventional',
    machiningOrder: 'level_first',
    drillType: 'simple',
    peckDepth: 0.5,
    dwellTime: 0.1,
    retractHeight: 3,
    debugShowRejectedCorners: false,
    waterlineAdaptiveRefinement: false,
    waterlineMicroStepover: 0.02,
    waterlineRefinementThreshold: 0.01,
    waterlineMaxRingsPerBand: 4,
    waterlineTipStepdown: 0.05,
    ...overrides,
  }
}

function makeProject(operations: Operation[]): Project {
  return {
    ...newProject('simulation-model-test', 'mm'),
    operations,
  }
}

function makeToolpath(operationId: string): ToolpathResult {
  return {
    operationId,
    moves: [],
    warnings: [],
    bounds: null,
  }
}

function makeArgs(overrides: Partial<UseSimulationModelArgs> = {}): UseSimulationModelArgs {
  const selectedOperation = makeOperation()
  const project = makeProject([selectedOperation])
  return {
    project,
    centerTab: 'sketch',
    simulationMode: 'selected',
    simulationDetailCells: 280,
    selectedOperation,
    selectedToolpath: makeToolpath(selectedOperation.id),
    requestToolpath: () => Promise.resolve(null),
    ...overrides,
  }
}

function testSimulationResultIsNullOffSimulationTab() {
  console.log('Testing simulationResult is null off the simulation tab...')

  const result = renderUseSimulationModel(makeArgs({ centerTab: 'sketch' }))

  assert(result.simulationResult === null, 'simulationResult is null when centerTab is sketch')
  assert(result.simulationPlaybackInput === null, 'simulationPlaybackInput is null when centerTab is sketch')

  console.log('simulationResult off-tab null branch: PASSED')
}

function testSelectedOperationCount() {
  console.log('Testing selected simulation operation count...')

  const selectedOperation = makeOperation({ id: 'selected-op' })
  const result = renderUseSimulationModel(makeArgs({
    project: makeProject([selectedOperation]),
    simulationMode: 'selected',
    selectedOperation,
    selectedToolpath: makeToolpath(selectedOperation.id),
  }))

  assert(result.simulationOperationCount === 1, 'selected mode counts selected operation with toolpath')

  const emptyResult = renderUseSimulationModel(makeArgs({
    project: makeProject([selectedOperation]),
    simulationMode: 'selected',
    selectedOperation,
    selectedToolpath: null,
  }))

  assert(emptyResult.simulationOperationCount === 0, 'selected mode counts zero without selected toolpath')

  console.log('selected simulation operation count: PASSED')
}

function makeTool(overrides: Partial<Tool> = {}): Tool {
  return {
    id: 'tool-1',
    name: 'Test endmill',
    units: 'mm',
    type: 'flat_endmill',
    diameter: 6,
    vBitAngle: null,
    flutes: 2,
    material: 'carbide',
    defaultRpm: 18000,
    defaultFeed: 800,
    defaultPlungeFeed: 300,
    defaultStepdown: 2,
    defaultStepover: 0.4,
    maxCutDepth: 20,
    ...overrides,
  }
}

function testSimulationResultIsBuiltAfterTheTabCommits() {
  console.log('Testing the simulation result is not built in the tab-switch render...')

  const selectedOperation = makeOperation()
  const project = { ...makeProject([selectedOperation]), tools: [makeTool()] }
  const args = makeArgs({
    project,
    centerTab: 'simulation',
    simulationMode: 'selected',
    selectedOperation,
    selectedToolpath: makeToolpath(selectedOperation.id),
  })
  // Static rendering runs the component body but never an effect. A result that
  // appeared here would be the synchronous tab-switch replay this regression is
  // about; the panel must instead commit with its loading state and build after.
  const result = renderUseSimulationModel(args)
  assert(result.simulationResult === null, 'the tab-switch render must not build the selected replay')
  assert(result.simulationInputPending === true, 'the panel is in its loading state before the build lands')

  console.log('simulation result deferred past the tab-switch render: PASSED')
}

function testStaleSimulationBuildIsIgnored() {
  console.log('Testing a simulation build that finishes after the selection changed is ignored...')

  const operationA = makeOperation({ id: 'op-a' })
  const operationB = makeOperation({ id: 'op-b' })
  const project = { ...makeProject([operationA, operationB]), tools: [makeTool()] }
  const inputA = {
    setupInput: null,
    project,
    simulationMode: 'selected' as const,
    simulationDetailCells: 280,
    selectedInSetup: operationA,
    paths: new Map(),
  }
  const inputB = { ...inputA, selectedInSetup: operationB }
  const resultA = computeSimulationResult(inputA)

  const completed = applySimulationBuild(null, inputA, inputA, resultA)
  assert(simulationResultForInput(completed, inputA) === resultA, 'the matching build is shown')

  const afterStale = applySimulationBuild(completed, inputB, inputA, resultA)
  assert(afterStale === completed, 'a completion for older inputs leaves the build untouched')
  assert(simulationResultForInput(afterStale, inputB) === null, 'the newer selection waits for its own build')

  console.log('stale simulation build ignored: PASSED')
}

function testPlaybackBaseGridIsLazyAndCached() {
  console.log('Testing playback base grid computes lazily and caches...')

  const selectedOperation = makeOperation()
  const project = { ...makeProject([selectedOperation]), tools: [makeTool()] }
  const result = renderUseSimulationModel(makeArgs({
    project,
    centerTab: 'simulation',
    simulationMode: 'selected',
    selectedOperation,
    selectedToolpath: makeToolpath(selectedOperation.id),
  }))

  const playbackInput = result.simulationPlaybackInput
  assert(playbackInput !== null, 'playback input should exist for a selected op with a tool')

  const first = playbackInput!.getBaseGrid()
  assert(first.cols > 0 && first.rows > 0, 'base grid should have a real resolution')
  assert(first.topZ.length === first.cols * first.rows, 'base grid heightfield should match its dimensions')

  const second = playbackInput!.getBaseGrid()
  assert(second === first, 'repeat calls must return the cached grid, not replay again')

  console.log('lazy cached playback base grid: PASSED')
}

function testPlasmaOperationIsCountedAndPlayable() {
  console.log('Testing a selected plasma operation is counted and gets playback input...')

  const plasmaTool = makeTool({ id: 'torch-1', name: 'Plasma torch', type: 'plasma', diameter: 2 })
  const plasmaOperation = makeOperation({ id: 'plasma-op', kind: 'plasma_profile', toolRef: 'torch-1' })
  const project = { ...makeProject([plasmaOperation]), tools: [plasmaTool] }

  const result = renderUseSimulationModel(makeArgs({
    project,
    centerTab: 'simulation',
    simulationMode: 'selected',
    selectedOperation: plasmaOperation,
    selectedToolpath: makeToolpath(plasmaOperation.id),
  }))

  assert(result.simulationOperationCount === 1, 'a selected plasma operation is counted')

  const playbackInput = result.simulationPlaybackInput
  assert(playbackInput !== null, 'a selected plasma operation gets a playback input')
  assert(playbackInput!.toolType === 'plasma', 'the playback input carries the torch')
  assert(playbackInput!.toolRadius === 1, 'the playback radius is half the torch diameter')

  console.log('selected plasma operation counted and playable: PASSED')
}

function testVisibleOperationCount() {
  console.log('Testing visible simulation operation count...')

  const operations = [
    makeOperation({ id: 'visible-enabled', enabled: true, showToolpath: true }),
    makeOperation({ id: 'visible-disabled', enabled: false, showToolpath: true }),
    makeOperation({ id: 'visible-hidden', enabled: true, showToolpath: false }),
    makeOperation({ id: 'visible-enabled-2', enabled: true, showToolpath: true }),
  ]

  const result = renderUseSimulationModel(makeArgs({
    project: makeProject(operations),
    simulationMode: 'visible',
    selectedOperation: operations[0],
    selectedToolpath: makeToolpath(operations[0].id),
  }))

  assert(result.simulationOperationCount === 2, 'visible mode counts enabled operations with shown toolpaths')

  console.log('visible simulation operation count: PASSED')
}

function makeMockGpuContext(eligible: boolean): WebGL2RenderingContext {
  const gl = {
    RENDERER: 0x1f01,
    MAX_TEXTURE_SIZE: 0x0d33,
    isContextLost: () => false,
    getExtension(name: string): unknown {
      if (name === 'EXT_color_buffer_float') return eligible ? {} : null
      if (name === 'EXT_blend_minmax') return eligible ? { MIN_EXT: 0x8007, MAX_EXT: 0x8008 } : null
      if (name === 'EXT_float_blend') return eligible ? {} : null
      if (name === 'WEBGL_debug_renderer_info') return { UNMASKED_RENDERER_WEBGL: 0x9246 }
      return null
    },
    getParameter(pname: number): unknown {
      if (pname === 0x9246 || pname === 0x1f01) return eligible ? 'Apple M2 Pro' : 'SwiftShader'
      if (pname === 0x0d33) return 4096
      return null
    },
  }
  return gl as unknown as WebGL2RenderingContext
}

async function testGpuReplayDeferralAndCpuFallback() {
  console.log('Testing getGpuReplayContext deferral, profiled-tool prewarm, and CPU replay fallback...')

  const { window, document } = parseHTML('<!doctype html><html><body></body></html>')
  const globals = globalThis as unknown as Record<string, unknown>
  globals.window = window
  globals.document = document
  globals.HTMLElement = window.HTMLElement
  globals.Element = window.Element
  globals.Node = window.Node
  globals.IS_REACT_ACT_ENVIRONMENT = true
  if (typeof globals.navigator === 'undefined') {
    globals.navigator = { language: 'en', languages: ['en'], userAgent: 'node', platform: '' }
  }
  ;(globalThis as unknown as { React?: typeof React }).React = React

  const { createRoot } = await import('react-dom/client')
  const { act } = React
  const tick = (): Promise<void> => new Promise((resolve) => { setTimeout(resolve, 0) })

  const op1 = makeOperation({ id: 'op-1', name: 'Op 1' })
  const op2 = makeOperation({ id: 'op-2', name: 'Op 2' })
  const op3 = makeOperation({ id: 'op-3', name: 'Op 3 Bowl', toolRef: 'tool-bowl' })
  const base = newProject('gpu-defer-hook-test', 'mm')
  const bowlTool: Tool = makeTool({
    id: 'tool-bowl',
    name: 'Bowl Tray',
    type: 'bowl_tray',
    diameter: 12,
    cornerRadius: 3,
    maxCutDepth: 10,
    cuttingLength: 10,
  })
  const project: Project = {
    ...base,
    stock: { ...base.stock, profile: rectProfile(0, 0, 40, 30), thickness: 8 },
    tools: [makeTool({ id: 'tool-1', diameter: 4 }), bowlTool],
    operations: [op1, op2, op3],
  }
  const tp1: ToolpathResult = {
    operationId: op1.id,
    moves: [
      { kind: 'plunge', from: { x: 10, y: 15, z: 8 }, to: { x: 10, y: 15, z: 5 } },
      { kind: 'cut', from: { x: 10, y: 15, z: 5 }, to: { x: 30, y: 15, z: 5 } },
    ],
    warnings: [],
    bounds: { minX: 10, minY: 15, minZ: 5, maxX: 30, maxY: 15, maxZ: 8 },
  }
  const tp2: ToolpathResult = {
    operationId: op2.id,
    moves: [
      { kind: 'plunge', from: { x: 15, y: 10, z: 8 }, to: { x: 15, y: 10, z: 4 } },
      { kind: 'cut', from: { x: 15, y: 10, z: 4 }, to: { x: 15, y: 22, z: 4 } },
    ],
    warnings: [],
    bounds: { minX: 15, minY: 10, minZ: 4, maxX: 15, maxY: 22, maxZ: 8 },
  }
  const tp3: ToolpathResult = {
    operationId: op3.id,
    moves: [
      { kind: 'plunge', from: { x: 20, y: 15, z: 8 }, to: { x: 20, y: 15, z: 4 } },
      { kind: 'cut', from: { x: 20, y: 15, z: 4 }, to: { x: 28, y: 15, z: 4 } },
    ],
    warnings: [],
    bounds: { minX: 20, minY: 15, minZ: 4, maxX: 28, maxY: 15, maxZ: 8 },
  }
  const pathMap = new Map<string, ToolpathResult>([
    [op1.id, tp1],
    [op2.id, tp2],
    [op3.id, tp3],
  ])

  const runCase = async (
    label: string,
    getGpuReplayContext?: () => WebGL2RenderingContext | null,
    selectedOp: Operation = op1,
  ): Promise<{ result: SimulationResult; playbackBase: ReturnType<NonNullable<UseSimulationModelResult['simulationPlaybackInput']>['getBaseGrid']> | null }> => {
    const host = document.createElement('div')
    document.body.appendChild(host)
    const root = createRoot(host)
    const caseProject: Project = { ...project }
    const requestToolpath = async (id: string) => pathMap.get(id) ?? null
    const selectedToolpath = pathMap.get(selectedOp.id) ?? null
    const state: { latest: UseSimulationModelResult | null } = { latest: null }
    const recordLatest = (model: UseSimulationModelResult) => {
      state.latest = model
    }

    function Harness() {
      const model = useSimulationModel({
        project: caseProject,
        centerTab: 'simulation',
        simulationMode: 'selected',
        simulationDetailCells: 120,
        selectedOperation: selectedOp,
        selectedToolpath,
        requestToolpath,
        ...(getGpuReplayContext ? { getGpuReplayContext } : {}),
      })
      React.useEffect(() => {
        recordLatest(model)
      })
      return null
    }

    try {
      await act(async () => {
        root.render(createElement(Harness))
      })
      for (let i = 0; i < 60 && !state.latest?.simulationResult; i += 1) {
        await act(async () => { await tick() })
      }
      const resolved = state.latest
      assert(resolved !== null && resolved.simulationResult !== null, `${label}: simulationResult should resolve`)
      const result = resolved!.simulationResult!
      const playbackBase = resolved!.simulationPlaybackInput ? resolved!.simulationPlaybackInput.getBaseGrid() : null
      return { result, playbackBase }
    } finally {
      await act(async () => { root.unmount() })
      host.remove()
    }
  }

  // 1. Eligible WebGL2 context defers CPU cut AND defers CPU buffers (`P2-1`: topZ/winners/edgeCrossings empty)
  const eligibleGl = makeMockGpuContext(true)
  const gpuCase = await runCase('eligible-gpu', () => eligibleGl, op2)
  assert(gpuCase.result.stats.removedCellCount === 0, 'eligible GPU path must skip CPU applyMoveToGrid')
  assert(isGpuDeferredGrid(gpuCase.result.grid), 'eligible GPU grid must carry deferred metadata')
  assert(gpuCase.result.grid.topZ.length === 0, 'P2-1: deferred GPU grid must leave topZ empty')
  assert(gpuCase.result.grid.winners === undefined, 'P2-1: deferred GPU grid must omit winners')
  assert(gpuCase.result.grid.edgeCrossings === undefined, 'P2-1: deferred GPU grid must omit edgeCrossings')
  assert(gpuCase.result.grid.moveTable?.count === 2, 'eligible GPU path must populate moveTable')
  assert(gpuCase.result.grid.tileArena?.moveCount === 2, 'eligible GPU path must populate tileArena')
  assert(gpuCase.playbackBase !== null, 'op2 should produce playbackBase')
  assert(gpuCase.playbackBase!.moveTable?.count === 2, 'op2 pre-warmed playbackBase must populate moveTable')
  assert(gpuCase.playbackBase!.tileArena?.moveCount === 2, 'op2 pre-warmed playbackBase must populate tileArena')
  assert(gpuCase.playbackBase!.topZ.length === 0, 'P2-1: op2 pre-warmed GPU playbackBase must leave CPU topZ empty')

  const materializedStats = materializeGpuDeferredGrid(gpuCase.result.grid)
  assert(materializedStats !== null && materializedStats.removedCellCount > 0, 'lazy materialization should cut cells')
  assert(gpuCase.result.grid.topZ.length > 0 && gpuCase.result.grid.topZ.some((z) => z < 8), 'materialization populates topZ')

  // 1b. `P1-6`: Switching from deferred flat-endmill replay to a profiled cutter (`bowl_tray`) triggers async prewarm replacement
  {
    const host = document.createElement('div')
    document.body.appendChild(host)
    const root = createRoot(host)
    const caseProject: Project = { ...project, operations: [op1, op3] }
    const requestToolpath = async (id: string) => pathMap.get(id) ?? null
    const state: { latest: UseSimulationModelResult | null } = { latest: null }

    function SwitchHarness({ op }: { op: Operation }) {
      const model = useSimulationModel({
        project: caseProject,
        centerTab: 'simulation',
        simulationMode: 'selected',
        simulationDetailCells: 120,
        selectedOperation: op,
        selectedToolpath: pathMap.get(op.id) ?? null,
        requestToolpath,
        getGpuReplayContext: () => eligibleGl,
      })
      React.useEffect(() => { state.latest = model })
      return null
    }

    try {
      // First select op1 (deferred in replayCache under baseKey = [op1])
      await act(async () => { root.render(createElement(SwitchHarness, { op: op1 })) })
      for (let i = 0; i < 60 && !state.latest?.simulationResult; i += 1) {
        await act(async () => { await tick() })
      }
      assert(state.latest?.simulationResult !== null && isGpuDeferredGrid(state.latest!.simulationResult!.grid), 'op1 must cache deferred grid')

      // Switch to op3 (bowl_tray) -> async prewarm must materialize existing deferred baseKey in background!
      await act(async () => { root.render(createElement(SwitchHarness, { op: op3 })) })
      let prewarmedBase = state.latest?.simulationPlaybackInput?.getBaseGrid() ?? null
      for (let i = 0; i < 80 && (!prewarmedBase || isGpuDeferredGrid(prewarmedBase)); i += 1) {
        await act(async () => { await tick() })
        prewarmedBase = state.latest?.simulationPlaybackInput?.getBaseGrid() ?? null
      }
      assert(prewarmedBase !== null && !isGpuDeferredGrid(prewarmedBase), 'P1-6: profiled cutter prewarm must replace deferred base grid asynchronously')
      assert(prewarmedBase!.topZ.length > 0 && prewarmedBase!.topZ.some((z) => z < 8), 'P1-6: prewarmed base grid must have cut CPU topZ ready')
    } finally {
      await act(async () => { root.unmount() })
      host.remove()
    }
  }

  // 2. Absent, null, and ineligible getGpuReplayContext seamlessly fall back to CPU replay
  for (const [label, getter] of [
    ['absent-getter', undefined],
    ['null-getter', () => null],
    ['ineligible-getter', () => makeMockGpuContext(false)],
  ] as const) {
    const cpuCase = await runCase(label, getter, op1)
    assert(cpuCase.result.stats.removedCellCount > 0, `${label}: CPU fallback must cut stock`)
    assert(cpuCase.result.grid.topZ.some((z) => z < 8), `${label}: CPU fallback must lower grid.topZ`)
    assert(materializeGpuDeferredGrid(cpuCase.result.grid) === null, `${label}: CPU grid must not be marked deferred`)
  }

  console.log('getGpuReplayContext deferral, profiled-tool prewarm, and CPU fallback: PASSED')
}

async function main() {
  testSimulationResultIsNullOffSimulationTab()
  testSelectedOperationCount()
  testSimulationResultIsBuiltAfterTheTabCommits()
  testStaleSimulationBuildIsIgnored()
  testPlaybackBaseGridIsLazyAndCached()
  testPlasmaOperationIsCountedAndPlayable()
  testVisibleOperationCount()
  await testGpuReplayDeferralAndCpuFallback()
  console.log('\nAll useSimulationModel tests PASSED.')
}

await main()
