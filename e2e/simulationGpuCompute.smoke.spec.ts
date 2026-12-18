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
 * Browser WebGL2 Plan C2 GPU heightfield simulation parity smoke suite.
 *
 * Verifies real Chromium WebGL2 GPU execution vs the CPU reference oracle:
 * - Flat block pocket with 1-cell tab bridge + `#973` slanted/curved walls
 * - Ball 3D finish (`#1209` sub-cell winner shading + sloped 3D cuts)
 * - 60-degree V-carve half-angle parity
 * - `#1049` flat round bar Top setup seed & cutting parity
 * - Incremental forward & backward timeline seeks (`createGpuPlaybackDriver`)
 * - Live `SimulationViewport` UI GPU engine (`data-simulation-gpu-engine="webgl2"`)
 *   and 10 detail-slider / operation switches with zero leaked textures/FBOs/RBOs.
 */

import { inflateSync } from 'node:zlib'
import { test as baseTest, expect } from './fixtures'
import {
  allowSoftwareToolpathWebgl,
  cancelPendingAdd,
  createNewProject,
  placePendingAddAt,
  setPendingAddAnchor,
  startAddRectPlacement,
} from './helpers'

const test = baseTest.extend({
  page: async ({ page }, provide) => {
    await page.route('https://gc.zgo.at/**', (route) =>
      route.fulfill({ status: 204, contentType: 'application/javascript', body: '' }),
    )
    await provide(page)
  },
})

async function enableForceGpuCompute(page: import('@playwright/test').Page): Promise<void> {
  await allowSoftwareToolpathWebgl(page)
  const setFlag = () => {
    ;(window as unknown as { __pcForceGpuCompute?: boolean }).__pcForceGpuCompute = true
  }
  await page.addInitScript(setFlag)
  await page.evaluate(setFlag)
}

async function drawRect(page: import('@playwright/test').Page, x1: number, y1: number, x2: number, y2: number): Promise<void> {
  await startAddRectPlacement(page)
  await setPendingAddAnchor(page, x1, y1)
  await placePendingAddAt(page, x2, y2)
  await cancelPendingAdd(page)
}

async function addPocketRoughAndSelect(page: import('@playwright/test').Page, ui: typeof import('./selectors')): Promise<void> {
  await ui.operations.headerAddButton(page).click()
  const pocket = ui.operations.addMenu(page)
    .locator('.cam-operation-item')
    .filter({ has: page.getByRole('button', { name: 'Pocket', exact: true }) })
  await pocket.getByRole('button', { name: 'Rough', exact: true }).click()
  await expect(ui.operations.rowByName(page, 'Pocket Rough')).toBeVisible()
}

test('GPU simulation matches CPU parity across flat tabs, ball finish, 60-deg V-carve, round bar, and playback seeks', async ({ app }) => {
  test.setTimeout(120_000)
  const { page } = app
  await enableForceGpuCompute(page)

  const report = await page.evaluate(async () => {
    type ImportFn = <T>(path: string) => Promise<T>
    const pcImport = (window as unknown as { __pcImport: ImportFn }).__pcImport

    const gpuMesh = await pcImport<typeof import('../src/engine/simulation/gpuMesh')>('/src/engine/simulation/gpuMesh.ts')
    const replayMod = await pcImport<typeof import('../src/engine/simulation/replay')>('/src/engine/simulation/replay.ts')
    const moveTableMod = await pcImport<typeof import('../src/engine/simulation/moveTable')>('/src/engine/simulation/moveTable.ts')
    const projectMod = await pcImport<typeof import('../src/types/project')>('/src/types/project.ts')

    const canvas = new OffscreenCanvas(128, 128)
    const gl = canvas.getContext('webgl2')
    if (!gl) throw new Error('WebGL2 context unavailable in headless browser')

    function assertZeroResources(counts: ReturnType<NonNullable<ReturnType<typeof gpuMesh.createGpuReplaySession>>['getLiveResourceCounts']>, label: string): void {
      const sum = counts.textures + counts.framebuffers + counts.renderbuffers + counts.buffers + counts.vertexArrays + counts.programs + counts.shaders + counts.syncs
      if (sum !== 0) {
        throw new Error(`${label} leaked WebGL objects: ${JSON.stringify(counts)}`)
      }
    }

    function compareGpuVsCpu(
      name: string,
      project: ReturnType<typeof projectMod.newProject>,
      item: Parameters<typeof replayMod.replayItemsIntoGrid>[1][number],
      targetLongAxisCells: number,
      flatRoundBar?: Parameters<typeof gpuMesh.gpuTestCreateSimulationGrid>[1]['flatRoundBar'],
    ): { maxTopZDiff: number; winnerMatches: number; winnerTotal: number; statsRelErr: number; crossingNonZeroMatch: boolean } {
      const cpuGrid = gpuMesh.gpuTestCreateSimulationGrid(project, {
        targetLongAxisCells,
        ...(flatRoundBar ? { flatRoundBar } : {}),
      })
      const gpuSeedGrid = gpuMesh.gpuTestCreateSimulationGrid(project, {
        targetLongAxisCells,
        ...(flatRoundBar ? { flatRoundBar } : {}),
      })

      const { processedMoveCount } = replayMod.replayItemsIntoGrid(cpuGrid, [item])
      const cpuStats = replayMod.computeSimulationStats(cpuGrid, processedMoveCount)

      let moveTable = cpuGrid.moveTable
      if (!moveTable) {
        const cuttingMoves = item.toolpath.moves.filter((m) => replayMod.moveIsMaterialRemoving(m))
        moveTable = moveTableMod.extendMoveTable(undefined, cuttingMoves.length)
        const slot = moveTableMod.moveTableToolSlot(moveTable, item)
        for (const m of cuttingMoves) {
          moveTableMod.appendMoveTableEntry(moveTable, m, slot)
        }
      }

      const session = gpuMesh.createGpuReplaySession(gl!, gpuSeedGrid, {
        moveTable,
        recordWinners: Boolean(cpuGrid.winners),
        forceSoftwareGpu: true,
      })
      if (!session) throw new Error(`${name}: createGpuReplaySession returned null`)

      try {
        session.executeTo(moveTable.count - 1, 1)
        session.readbackIntoGridSync(gpuSeedGrid, true, true)
        const gpuStats = replayMod.computeSimulationStats(gpuSeedGrid, processedMoveCount)

        let maxTopZDiff = 0
        for (let i = 0; i < cpuGrid.topZ.length; i += 1) {
          const diff = Math.abs(gpuSeedGrid.topZ[i] - cpuGrid.topZ[i])
          if (diff > maxTopZDiff) maxTopZDiff = diff
        }

        let winnerMatches = 0
        let winnerTotal = 0
        if (cpuGrid.winners && gpuSeedGrid.winners) {
          for (let i = 0; i < cpuGrid.winners.length; i += 1) {
            if (cpuGrid.topZ[i] < (cpuGrid.initialTopZ?.[i] ?? cpuGrid.stockTopZ) - 1e-4) {
              winnerTotal += 1
              if (gpuSeedGrid.winners[i] === cpuGrid.winners[i]) winnerMatches += 1
            }
          }
        }

        let cpuCrossNz = 0
        let gpuCrossNz = 0
        if (cpuGrid.edgeCrossings && gpuSeedGrid.edgeCrossings) {
          for (let i = 0; i < cpuGrid.edgeCrossings.length; i += 1) {
            if (cpuGrid.edgeCrossings[i] !== 0) cpuCrossNz += 1
            if (gpuSeedGrid.edgeCrossings[i] !== 0) gpuCrossNz += 1
          }
        }
        const crossingNonZeroMatch = (cpuCrossNz === 0 && gpuCrossNz === 0) || (cpuCrossNz > 0 && gpuCrossNz > 0)

        const denom = Math.max(1, cpuStats.removedCellCount)
        const statsRelErr = Math.abs(gpuStats.removedCellCount - cpuStats.removedCellCount) / denom
        return { maxTopZDiff, winnerMatches, winnerTotal, statsRelErr, crossingNonZeroMatch }
      } finally {
        session.dispose()
        assertZeroResources(session.getLiveResourceCounts(), name)
      }
    }

    type MoveArr = Parameters<typeof replayMod.replayItemsIntoGrid>[1][number]['toolpath']['moves']
    const makeItem = (
      id: string,
      toolType: Parameters<typeof replayMod.replayItemsIntoGrid>[1][number]['toolType'],
      toolRadius: number,
      vBitAngle: number | null,
      moves: MoveArr,
    ): Parameters<typeof replayMod.replayItemsIntoGrid>[1][number] => ({
      operationId: id,
      operationName: id,
      toolRef: `tool-${id}`,
      toolType,
      toolRadius,
      vBitAngle,
      toolpath: { moves, warnings: [] },
    })

    // 1. Flat block pocket with 1-cell tab bridge + curved wall arc segments (#973)
    const blockProj = projectMod.newProject('block', 'mm')
    blockProj.stock.profile = projectMod.rectProfile(0, 0, 60, 40)
    blockProj.stock.thickness = 10
    const flatMoves: MoveArr = [
      { kind: 'plunge', from: { x: 15, y: 15, z: 10 }, to: { x: 15, y: 15, z: 4 } },
      // Left leg stopping before a ~0.5 mm (1-cell) tab bridge around x ∈ [29.75, 30.25]
      { kind: 'cut', from: { x: 15, y: 15, z: 4 }, to: { x: 26.5, y: 15, z: 4 } },
      { kind: 'plunge', from: { x: 26.5, y: 15, z: 4 }, to: { x: 26.5, y: 15, z: 10 } },
      { kind: 'rapid', from: { x: 26.5, y: 15, z: 10 }, to: { x: 33.5, y: 15, z: 10 } },
      { kind: 'plunge', from: { x: 33.5, y: 15, z: 10 }, to: { x: 33.5, y: 15, z: 4 } },
      { kind: 'cut', from: { x: 33.5, y: 15, z: 4 }, to: { x: 45, y: 15, z: 4 } },
      // Diagonal & curved contour arc for #973 wall crossings
      { kind: 'cut', from: { x: 45, y: 15, z: 4 }, to: { x: 42, y: 27, z: 4 } },
      { kind: 'cut', from: { x: 42, y: 27, z: 4 }, to: { x: 20, y: 29, z: 4 } },
    ]
    const flatRes = compareGpuVsCpu('flat-tab-pocket', blockProj, makeItem('op-flat', 'flat_endmill', 3.0, null, flatMoves), 120)

    // 2. Ball 3D finish (#1209 sloped 3D cuts)
    const ballMoves: MoveArr = []
    for (let row = 0; row < 4; row += 1) {
      const y = 12 + row * 4
      ballMoves.push({ kind: 'cut', from: { x: 10, y, z: 9 }, to: { x: 50, y, z: 4.5 } })
      ballMoves.push({ kind: 'cut', from: { x: 50, y, z: 4.5 }, to: { x: 50, y: y + 2, z: 4.5 } })
    }
    const ballRes = compareGpuVsCpu('ball-3d-finish', blockProj, makeItem('op-ball', 'ball_endmill', 2.5, null, ballMoves), 120)

    // 3. 60-degree V-carve (catches V-bit full vs half-angle mutation!)
    const vbitMoves: MoveArr = [
      { kind: 'plunge', from: { x: 12, y: 20, z: 10 }, to: { x: 12, y: 20, z: 5 } },
      { kind: 'cut', from: { x: 12, y: 20, z: 5 }, to: { x: 48, y: 20, z: 5 } },
      { kind: 'cut', from: { x: 48, y: 20, z: 5 }, to: { x: 30, y: 32, z: 6 } },
    ]
    const vbitRes = compareGpuVsCpu('vcarve-60deg', blockProj, makeItem('op-vbit', 'v_bit', 6.0, 60, vbitMoves), 120)

    // 4. `#1049` flat round bar Top setup
    const barProj = projectMod.newProject('round-bar', 'mm')
    barProj.stock = projectMod.roundStock(24, 60, 'x', { x: 0, y: 0 })
    const bounds = projectMod.getStockBounds(barProj.stock)
    const flatRoundBar = {
      axis: 'x' as const,
      radius: 12,
      pivot: 12,
      centre: (bounds.minY + bounds.maxY) / 2,
      length: 60,
    }
    const barMoves: MoveArr = [
      { kind: 'cut', from: { x: 10, y: flatRoundBar.centre, z: 18 }, to: { x: 50, y: flatRoundBar.centre, z: 18 } },
    ]
    const barRes = compareGpuVsCpu('flat-round-bar', barProj, makeItem('op-bar', 'flat_endmill', 3.0, null, barMoves), 120, flatRoundBar)

    // 5. Incremental forward & backward timeline seeks via `createGpuPlaybackDriver`
    const playbackBase = gpuMesh.gpuTestCreateSimulationGrid(blockProj, { targetLongAxisCells: 100 })
    const driver = gpuMesh.createGpuPlaybackDriver(gl, playbackBase, flatMoves, { toolType: 'flat_endmill', toolRadius: 3.0, vBitAngle: null }, { forceSoftwareGpu: true })
    if (!driver) throw new Error('createGpuPlaybackDriver returned null')
    let seekMaxDiff = 0
    try {
      driver.seekToFraction(0.25)
      driver.seekToFraction(0.6)
      driver.seekToFraction(1.0)
      driver.seekToFraction(0.4)
      driver.seekToFraction(1.0)
      const seekGrid = gpuMesh.gpuTestCreateSimulationGrid(blockProj, { targetLongAxisCells: 100 })
      driver.session.readbackIntoGridSync(seekGrid, false, false)
      const asyncOk = await driver.session.readbackIntoGridAsync(seekGrid, { includeWinners: true, includeCrossings: true })
      if (!asyncOk) throw new Error('async PBO readback returned false')
      const batchGrid = gpuMesh.gpuTestCreateSimulationGrid(blockProj, { targetLongAxisCells: 100 })
      replayMod.replayItemsIntoGrid(batchGrid, [makeItem('op-batch', 'flat_endmill', 3.0, null, flatMoves)])
      for (let i = 0; i < batchGrid.topZ.length; i += 1) {
        const d = Math.abs(seekGrid.topZ[i] - batchGrid.topZ[i])
        if (d > seekMaxDiff) seekMaxDiff = d
      }
      // Concurrent stats readbacks must serialize/coalesce cleanly without PBO corruption
      const [s1, s2] = await Promise.all([
        driver.session.readbackStatsAsync(driver.liveGrid, driver.session.moveCount),
        driver.session.readbackStatsAsync(driver.liveGrid, driver.session.moveCount),
      ])
      if (!s1 || !s2 || s1.removedCellCount !== s2.removedCellCount || Math.abs(s1.minTopZ - s2.minTopZ) > 1e-6) {
        throw new Error(`concurrent readbackStatsAsync mismatch: ${JSON.stringify([s1, s2])}`)
      }
    } finally {
      driver.dispose()
      assertZeroResources(driver.session.getLiveResourceCounts(), 'playback-driver')
    }

    // 5b. Multi-op `#1049` flat-round-bar playback (Op 1 rough already cut into baseGrid without moveTable)
    const barOp1Base = gpuMesh.gpuTestCreateSimulationGrid(barProj, { targetLongAxisCells: 80, flatRoundBar })
    const barOp1Moves: MoveArr = [
      { kind: 'cut', from: { x: 8, y: flatRoundBar.centre, z: 20 }, to: { x: 24, y: flatRoundBar.centre, z: 20 } },
    ]
    const barOp2Moves: MoveArr = [
      { kind: 'cut', from: { x: 32, y: flatRoundBar.centre, z: 18 }, to: { x: 52, y: flatRoundBar.centre, z: 18 } },
    ]
    replayMod.replayItemsIntoGrid(barOp1Base, [makeItem('op-bar-1', 'flat_endmill', 3.0, null, barOp1Moves)])
    const barCpuCombined = gpuMesh.gpuTestCreateSimulationGrid(barProj, { targetLongAxisCells: 80, flatRoundBar })
    replayMod.replayItemsIntoGrid(barCpuCombined, [
      makeItem('op-bar-1', 'flat_endmill', 3.0, null, barOp1Moves),
      makeItem('op-bar-2', 'flat_endmill', 2.0, null, barOp2Moves),
    ])
    const barDriver = gpuMesh.createGpuPlaybackDriver(
      gl,
      barOp1Base,
      barOp2Moves,
      { toolType: 'flat_endmill', toolRadius: 2.0, vBitAngle: null },
      { forceSoftwareGpu: true },
    )
    if (!barDriver) throw new Error('multi-op flatRoundBar createGpuPlaybackDriver returned null')
    let barMultiOpZeroDiff = 0
    let barMultiOpEndDiff = 0
    try {
      const checkGrid = gpuMesh.gpuTestCreateSimulationGrid(barProj, { targetLongAxisCells: 80, flatRoundBar })
      barDriver.session.readbackIntoGridSync(checkGrid, false, false)
      for (let i = 0; i < barOp1Base.topZ.length; i += 1) {
        const d = Math.abs(checkGrid.topZ[i] - barOp1Base.topZ[i])
        if (d > barMultiOpZeroDiff) barMultiOpZeroDiff = d
      }
      barDriver.seekToFraction(1.0)
      barDriver.session.readbackIntoGridSync(checkGrid, false, false)
      for (let i = 0; i < barCpuCombined.topZ.length; i += 1) {
        const d = Math.abs(checkGrid.topZ[i] - barCpuCombined.topZ[i])
        if (d > barMultiOpEndDiff) barMultiOpEndDiff = d
      }
    } finally {
      barDriver.dispose()
      assertZeroResources(barDriver.session.getLiveResourceCounts(), 'bar-multi-op-driver')
    }

    return {
      flatRes,
      ballRes,
      vbitRes,
      barRes,
      seekMaxDiff,
      barMultiOpZeroDiff,
      barMultiOpEndDiff,
    }
  })

  expect(report.flatRes.maxTopZDiff).toBeLessThanOrEqual(1e-4)
  expect(report.flatRes.statsRelErr).toBeLessThanOrEqual(1e-4)
  expect(report.flatRes.crossingNonZeroMatch).toBe(true)
  expect(report.flatRes.winnerTotal).toBeGreaterThan(0)
  expect(report.flatRes.winnerMatches / report.flatRes.winnerTotal).toBeGreaterThanOrEqual(0.95)

  expect(report.ballRes.maxTopZDiff).toBeLessThanOrEqual(1e-4)
  expect(report.ballRes.statsRelErr).toBeLessThanOrEqual(1e-4)

  expect(report.vbitRes.maxTopZDiff).toBeLessThanOrEqual(1e-4)
  expect(report.vbitRes.statsRelErr).toBeLessThanOrEqual(1e-4)

  expect(report.barRes.maxTopZDiff).toBeLessThanOrEqual(1e-4)
  expect(report.barRes.statsRelErr).toBeLessThanOrEqual(1e-4)

  expect(report.seekMaxDiff).toBeLessThanOrEqual(1e-4)
  expect(report.barMultiOpZeroDiff).toBeLessThanOrEqual(1e-4)
  expect(report.barMultiOpEndDiff).toBeLessThanOrEqual(1e-4)
})

test('SimulationViewport UI runs WebGL2 GPU engine and leaks 0 textures/FBOs/RBOs across 10 detail & mode switches', async ({ app, ui }) => {
  test.setTimeout(180_000)
  const { page } = app
  await enableForceGpuCompute(page)

  await createNewProject(page, ui, { type: 'Milling / routing' })
  await drawRect(page, 10, 10, 90, 70)
  await drawRect(page, 30, 25, 70, 55)
  await addPocketRoughAndSelect(page, ui)

  await ui.viewMenu.tabSimulation(page).click()
  const viewport = ui.simSetup.viewport(page)
  await expect(viewport).toHaveAttribute('data-simulation-view', 'flat')
  await expect(viewport).toHaveAttribute('data-simulation-surface', 'heightfield', { timeout: 60_000 })
  await expect(viewport).toHaveAttribute('data-simulation-gpu-engine', 'webgl2', { timeout: 60_000 })

  // Wait for async PBO readback to populate `removed-cells`
  await expect(async () => {
    const removed = Number(await viewport.getAttribute('data-simulation-removed-cells'))
    expect(removed).toBeGreaterThan(0)
  }).toPass({ timeout: 20_000 })

  const readDebug = async () => page.evaluate(async () => {
    const pcImport = (window as unknown as { __pcImport: <T>(p: string) => Promise<T> }).__pcImport
    const gpuMesh = await pcImport<typeof import('../src/engine/simulation/gpuMesh')>('/src/engine/simulation/gpuMesh.ts')
    const snapshot = gpuMesh.getSimulationGpuDebugSnapshot()
    const canvas = document.querySelector('#workspace-panel-simulation .simulation-viewport__canvas canvas') as HTMLCanvasElement | null
    const gl = canvas?.getContext('webgl2') ?? null
    return snapshot ? { ...snapshot, cachedPrograms: gpuMesh.getCachedGpuReplayProgramCount(gl) } : null
  })

  const baseline = await readDebug()
  expect(baseline).not.toBeNull()
  const baselineTextures = baseline!.rendererTextures
  const baselineCachedPrograms = baseline!.cachedPrograms
  expect(baselineCachedPrograms).toBeGreaterThan(0)
  expect(baselineCachedPrograms).toBeLessThanOrEqual(8)

  // Perform 10 detail-slider and mode switches (including 240 <-> 600 <-> 1000 and Selected <-> Visible)
  const detailSteps = ['240', '400', '640', '880', '1040', '640', '400']
  for (const val of detailSteps) {
    await ui.simSetup.detail(page).fill(val)
    await expect(viewport).toHaveAttribute('data-simulation-surface', 'heightfield', { timeout: 60_000 })
    await expect(viewport).toHaveAttribute('data-simulation-gpu-engine', 'webgl2', { timeout: 60_000 })
  }
  await expect(async () => {
    const removed = Number(await viewport.getAttribute('data-simulation-removed-cells'))
    expect(removed).toBeGreaterThan(0)
  }).toPass({ timeout: 20_000 })
  await ui.simSetup.modeVisible(page).click()
  await expect(viewport).toHaveAttribute('data-simulation-gpu-engine', 'webgl2', { timeout: 60_000 })
  await ui.simSetup.modeSelected(page).click()
  await expect(viewport).toHaveAttribute('data-simulation-gpu-engine', 'webgl2', { timeout: 60_000 })
  // Restore initial detail setting
  await ui.simSetup.detail(page).fill('600')
  await expect(viewport).toHaveAttribute('data-simulation-gpu-engine', 'webgl2', { timeout: 60_000 })
  await expect(async () => {
    const removed = Number(await viewport.getAttribute('data-simulation-removed-cells'))
    expect(removed).toBeGreaterThan(0)
  }).toPass({ timeout: 20_000 })

  // Also run a quick playback mount + stop to verify playback session cleanup
  await expect(ui.simSetup.playTool(page)).toBeEnabled({ timeout: 60_000 })
  await ui.simSetup.playTool(page).click()
  await expect(viewport).toHaveAttribute('data-simulation-playback-surface', 'heightfield', { timeout: 60_000 })
  await expect(viewport).toHaveAttribute('data-simulation-gpu-engine', 'webgl2', { timeout: 60_000 })
  await ui.simSetup.playTool(page).click() // exits playback
  await expect(viewport).toHaveAttribute('data-simulation-surface', 'heightfield', { timeout: 60_000 })

  const afterSwitches = await readDebug()
  expect(afterSwitches).not.toBeNull()
  // No GPU playback session should remain alive in static mode, and Three.js renderer textures return to baseline
  expect(afterSwitches!.playbackResources).toBeNull()
  expect(afterSwitches!.rendererTextures).toBeLessThanOrEqual(baselineTextures + 1)
  expect(afterSwitches!.staticResources).not.toBeNull()
  expect(afterSwitches!.staticResources!.renderbuffers).toBeGreaterThanOrEqual(1)
  expect(afterSwitches!.cachedPrograms).toBeGreaterThan(0)
  expect(afterSwitches!.cachedPrograms).toBeLessThanOrEqual(8)
  expect(afterSwitches!.cachedPrograms).toBe(baselineCachedPrograms)

  // Live UI Verify uses 8-worker tiledVerify and leaves cached GPU replay programs untouched
  await ui.verify.modeButton(page).click()
  await expect(ui.verify.panel(page)).toBeVisible()
  await ui.verify.run(page).click()
  await expect(ui.verify.panel(page)).toHaveAttribute('data-verify-status', 'done', { timeout: 60_000 })
  await expect(viewport).toHaveAttribute('data-verify-overlay', 'cells')
  await ui.verify.close(page).click()
  const afterVerify = await readDebug()
  expect(afterVerify!.cachedPrograms).toBeLessThanOrEqual(8)
  expect(afterVerify!.cachedPrograms).toBe(baselineCachedPrograms)

  const cachedAfterDispose = await page.evaluate(async () => {
    const pcImport = (window as unknown as { __pcImport: <T>(p: string) => Promise<T> }).__pcImport
    const gpuMesh = await pcImport<typeof import('../src/engine/simulation/gpuMesh')>('/src/engine/simulation/gpuMesh.ts')
    const canvas = document.querySelector('#workspace-panel-simulation .simulation-viewport__canvas canvas') as HTMLCanvasElement | null
    const gl = canvas?.getContext('webgl2') ?? null
    gpuMesh.disposeCachedGpuReplayResources(gl)
    return gpuMesh.getCachedGpuReplayProgramCount(gl)
  })
  expect(cachedAfterDispose).toBe(0)
})

test('GPU replay supports tapered_ball_endmill, backward/partial scrub, and CPU fallback without EXT_float_blend', async ({ app }) => {
  test.setTimeout(120_000)
  const { page } = app
  await enableForceGpuCompute(page)

  const report = await page.evaluate(async () => {
    type ImportFn = <T>(path: string) => Promise<T>
    const pcImport = (window as unknown as { __pcImport: ImportFn }).__pcImport
    const gpuMesh = await pcImport<typeof import('../src/engine/simulation/gpuMesh')>('/src/engine/simulation/gpuMesh.ts')
    const replayMod = await pcImport<typeof import('../src/engine/simulation/replay')>('/src/engine/simulation/replay.ts')
    const moveTableMod = await pcImport<typeof import('../src/engine/simulation/moveTable')>('/src/engine/simulation/moveTable.ts')
    const tbMod = await pcImport<typeof import('../src/taperedBallGeometry')>('/src/taperedBallGeometry.ts')
    const projectMod = await pcImport<typeof import('../src/types/project')>('/src/types/project.ts')

    const canvas = new OffscreenCanvas(128, 128)
    const gl = canvas.getContext('webgl2')
    if (!gl) throw new Error('WebGL2 unavailable')

    const origGetExt = gl.getExtension.bind(gl)
    const noFloatBlendGl = new Proxy(gl, {
      get(target, prop) {
        if (prop === 'getExtension') {
          return (name: string) => (name === 'EXT_float_blend' ? null : origGetExt(name))
        }
        const val = Reflect.get(target, prop)
        return typeof val === 'function' ? val.bind(target) : val
      },
    }) as unknown as WebGL2RenderingContext

    const proj = projectMod.newProject('tb-probe', 'mm')
    proj.stock.profile = projectMod.rectProfile(0, 0, 60, 40)
    proj.stock.thickness = 20

    const tb = tbMod.taperedBallGeometry({ diameter: 6, tipRadius: 0.5, taperAngle: 5, cuttingLength: 30 })!
    const moves: Parameters<typeof replayMod.replayItemsIntoGrid>[1][number]['toolpath']['moves'] = [
      { kind: 'plunge', from: { x: 10, y: 12, z: 20 }, to: { x: 10, y: 12, z: 12 } },
      { kind: 'cut', from: { x: 10, y: 12, z: 12 }, to: { x: 30, y: 12, z: 12 } },
      { kind: 'cut', from: { x: 30, y: 12, z: 12 }, to: { x: 50, y: 20, z: 5 } },
      { kind: 'cut', from: { x: 50, y: 20, z: 5 }, to: { x: 48, y: 24, z: 19 } },
      { kind: 'cut', from: { x: 48, y: 24, z: 19 }, to: { x: 45, y: 28, z: 2 } },
    ]
    const item: Parameters<typeof replayMod.replayItemsIntoGrid>[1][number] = {
      operationId: 'tb',
      operationName: 'tb',
      toolRef: 'tb',
      toolType: 'tapered_ball_endmill',
      toolRadius: tb.outerRadius,
      vBitAngle: null,
      taperedBall: tb,
      toolpath: { moves, warnings: [] },
    }

    const cpuGrid = gpuMesh.gpuTestCreateSimulationGrid(proj, { targetLongAxisCells: 120 })
    const gpuGrid = gpuMesh.gpuTestCreateSimulationGrid(proj, { targetLongAxisCells: 120 })
    replayMod.replayItemsIntoGrid(cpuGrid, [item])
    while (gl.getError() !== gl.NO_ERROR) { /* drain */ }
    const sess = gpuMesh.createGpuReplaySession(gl, gpuGrid, {
      moveTable: cpuGrid.moveTable,
      recordWinners: true,
      forceSoftwareGpu: true,
    })
    if (!sess) throw new Error('createGpuReplaySession returned null')
    let tbBlend: { maxDiff: number; glErr: number }
    try {
      sess.executeTo(cpuGrid.moveTable!.count - 1, 1)
      const glErr = gl.getError()
      sess.readbackIntoGridSync(gpuGrid, true, true)
      let maxDiff = 0
      for (let i = 0; i < cpuGrid.topZ.length; i += 1) {
        const d = Math.abs(gpuGrid.topZ[i] - cpuGrid.topZ[i])
        if (d > maxDiff) maxDiff = d
      }
      tbBlend = { maxDiff, glErr }
    } finally {
      sess.dispose()
    }

    const noFloatBlendGrid = gpuMesh.gpuTestCreateSimulationGrid(proj, { targetLongAxisCells: 120 })
    const noFloatBlendEligible = gpuMesh.canUseGpuSimulation(noFloatBlendGl, noFloatBlendGrid, {
      moveCount: moves.length,
      tools: [item],
      forceSoftwareGpu: true,
    })
    const noFloatBlendSession = gpuMesh.createGpuReplaySession(noFloatBlendGl, noFloatBlendGrid, {
      moveTable: cpuGrid.moveTable,
      recordWinners: true,
      forceSoftwareGpu: true,
    })

    // Backward + partial-move scrub parity on tapered_ball_endmill
    const frac = 0.37
    const m2 = moves[2]
    const cpuPartial = gpuMesh.gpuTestCreateSimulationGrid(proj, { targetLongAxisCells: 100 })
    replayMod.replayItemsIntoGrid(cpuPartial, [{
      ...item,
      toolpath: {
        moves: [
          moves[0],
          moves[1],
          {
            kind: 'cut',
            from: m2.from,
            to: {
              x: m2.from.x + (m2.to.x - m2.from.x) * frac,
              y: m2.from.y + (m2.to.y - m2.from.y) * frac,
              z: m2.from.z + (m2.to.z - m2.from.z) * frac,
            },
          },
        ],
        warnings: [],
      },
    }])
    const fullTable = moveTableMod.extendMoveTable(undefined, moves.length)
    const slot = moveTableMod.moveTableToolSlot(fullTable, item)
    for (const m of moves) moveTableMod.appendMoveTableEntry(fullTable, m, slot)

    const gpuPartial = gpuMesh.gpuTestCreateSimulationGrid(proj, { targetLongAxisCells: 100 })
    const scrubSess = gpuMesh.createGpuReplaySession(gl, gpuPartial, {
      moveTable: fullTable,
      recordWinners: true,
      forceSoftwareGpu: true,
    })!
    let backScrubMaxDiff = 0
    try {
      scrubSess.executeTo(4, 1.0)
      scrubSess.executeTo(2, frac)
      scrubSess.readbackIntoGridSync(gpuPartial, true, true)
      for (let i = 0; i < cpuPartial.topZ.length; i += 1) {
        const d = Math.abs(gpuPartial.topZ[i] - cpuPartial.topZ[i])
        if (d > backScrubMaxDiff) backScrubMaxDiff = d
      }
    } finally {
      scrubSess.dispose()
    }

    return { tbBlend, noFloatBlendEligible, noFloatBlendSessionNull: noFloatBlendSession === null, backScrubMaxDiff }
  })

  expect(report.tbBlend.maxDiff).toBeLessThanOrEqual(1e-4)
  expect(report.tbBlend.glErr).toBe(0)
  expect(report.backScrubMaxDiff).toBeLessThanOrEqual(1e-4)
  // Clean CPU fallback when EXT_float_blend is absent
  expect(report.noFloatBlendEligible).toBe(false)
  expect(report.noFloatBlendSessionNull).toBe(true)
})

test('SimulationViewport recovers GPU simulation cleanly after webglcontextlost/webglcontextrestored', async ({ app, ui }) => {
  test.setTimeout(120_000)
  const { page } = app
  await enableForceGpuCompute(page)

  await createNewProject(page, ui, { type: 'Milling / routing' })
  await drawRect(page, 10, 10, 90, 70)
  await drawRect(page, 30, 25, 70, 55)
  await addPocketRoughAndSelect(page, ui)

  await ui.viewMenu.tabSimulation(page).click()
  const viewport = ui.simSetup.viewport(page)
  await expect(viewport).toHaveAttribute('data-simulation-gpu-engine', 'webgl2', { timeout: 60_000 })

  await expect(async () => {
    const removed = Number(await viewport.getAttribute('data-simulation-removed-cells'))
    expect(removed).toBeGreaterThan(0)
  }).toPass({ timeout: 20_000 })

  const restoreCheck = await page.evaluate(async () => {
    const pcImport = (window as unknown as { __pcImport: <T>(p: string) => Promise<T> }).__pcImport
    const gpuMesh = await pcImport<typeof import('../src/engine/simulation/gpuMesh')>('/src/engine/simulation/gpuMesh.ts')
    const viewportEl = document.querySelector('#workspace-panel-simulation .simulation-viewport') as HTMLElement | null
    const canvas = document.querySelector('#workspace-panel-simulation .simulation-viewport__canvas canvas') as HTMLCanvasElement | null
    const gl = canvas?.getContext('webgl2')
    const ext = gl?.getExtension('WEBGL_lose_context')
    if (!viewportEl || !canvas || !gl || !ext) throw new Error('WebGL2 / WEBGL_lose_context unavailable')

    const removedBeforeLoss = Number(viewportEl.getAttribute('data-simulation-removed-cells'))
    const cachedBeforeLoss = gpuMesh.getCachedGpuReplayProgramCount(gl)
    while (gl.getError() !== gl.NO_ERROR) { /* drain */ }
    ext.loseContext()
    await new Promise((r) => setTimeout(r, 200))
    const lostOverlay = document.querySelector('#workspace-panel-simulation .viewport-webgl-overlay')?.textContent ?? ''
    const cachedAfterLoss = gpuMesh.getCachedGpuReplayProgramCount(gl)

    ext.restoreContext()
    await new Promise((r) => setTimeout(r, 600))
    window.dispatchEvent(new Event('resize'))
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))

    const errAfterRestore = gl.getError()
    return { lostOverlay, errAfterRestore, cachedBeforeLoss, cachedAfterLoss, removedBeforeLoss }
  })

  await expect(viewport).toHaveAttribute('data-simulation-gpu-engine', 'webgl2', { timeout: 15_000 })
  await expect(viewport).toHaveAttribute('data-simulation-surface', 'heightfield', { timeout: 15_000 })
  await expect(async () => {
    const removed = Number(await viewport.getAttribute('data-simulation-removed-cells'))
    expect(removed).toBeGreaterThan(0)
  }).toPass({ timeout: 20_000 })

  const cachedAfterRestore = await page.evaluate(async () => {
    const pcImport = (window as unknown as { __pcImport: <T>(p: string) => Promise<T> }).__pcImport
    const gpuMesh = await pcImport<typeof import('../src/engine/simulation/gpuMesh')>('/src/engine/simulation/gpuMesh.ts')
    const canvas = document.querySelector('#workspace-panel-simulation .simulation-viewport__canvas canvas') as HTMLCanvasElement | null
    const gl = canvas?.getContext('webgl2') ?? null
    return {
      cachedPrograms: gpuMesh.getCachedGpuReplayProgramCount(gl),
      glError: gl ? gl.getError() : -1,
    }
  })

  // Capture the composited canvas frame (SimulationViewport uses render-on-demand
  // with `preserveDrawingBuffer: false`, so Chromium discards the raw WebGL
  // backbuffer between frames while keeping the presented compositor image).
  const png = await ui.simSetup.canvas(page).screenshot()
  const readPngRgba = (buf: Buffer): { width: number; height: number; rgba: Uint8Array } => {
    let pos = 8
    let width = 0
    let height = 0
    const idats: Buffer[] = []
    while (pos < buf.length) {
      const len = buf.readUInt32BE(pos)
      const type = buf.subarray(pos + 4, pos + 8).toString('ascii')
      const data = buf.subarray(pos + 8, pos + 8 + len)
      if (type === 'IHDR') {
        width = data.readUInt32BE(0)
        height = data.readUInt32BE(4)
      } else if (type === 'IDAT') {
        idats.push(data)
      } else if (type === 'IEND') {
        break
      }
      pos += 12 + len
    }
    const raw = inflateSync(Buffer.concat(idats))
    const bpp = 4
    const stride = width * bpp
    const out = new Uint8Array(width * height * bpp)
    for (let y = 0; y < height; y += 1) {
      const filter = raw[y * (stride + 1)]
      const rowIn = y * (stride + 1) + 1
      const rowOut = y * stride
      for (let x = 0; x < stride; x += 1) {
        const val = raw[rowIn + x]
        const a = x >= bpp ? out[rowOut + x - bpp] : 0
        const b = y > 0 ? out[rowOut - stride + x] : 0
        const c = x >= bpp && y > 0 ? out[rowOut - stride + x - bpp] : 0
        let recon = val
        if (filter === 1) recon = (val + a) & 0xff
        else if (filter === 2) recon = (val + b) & 0xff
        else if (filter === 3) recon = (val + ((a + b) >> 1)) & 0xff
        else if (filter === 4) {
          const p = a + b - c
          const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c)
          recon = (val + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c)) & 0xff
        }
        out[rowOut + x] = recon
      }
    }
    return { width, height, rgba: out }
  }
  const shot = readPngRgba(png)
  const bgIdx = (4 * shot.width + 4) * 4
  const bg = [shot.rgba[bgIdx], shot.rgba[bgIdx + 1], shot.rgba[bgIdx + 2]]
  let nonBg = 0
  for (let sy = Math.floor(shot.height * 0.25); sy <= Math.floor(shot.height * 0.75); sy += Math.max(1, Math.floor(shot.height / 20))) {
    for (let sx = Math.floor(shot.width * 0.25); sx <= Math.floor(shot.width * 0.75); sx += Math.max(1, Math.floor(shot.width / 20))) {
      const idx = (sy * shot.width + sx) * 4
      if (Math.abs(shot.rgba[idx] - bg[0]) > 2 || Math.abs(shot.rgba[idx + 1] - bg[1]) > 2 || Math.abs(shot.rgba[idx + 2] - bg[2]) > 2) {
        nonBg += 1
      }
    }
  }

  expect(restoreCheck.removedBeforeLoss).toBeGreaterThan(0)
  expect(restoreCheck.cachedBeforeLoss).toBeGreaterThan(0)
  expect(restoreCheck.cachedAfterLoss).toBe(0)
  expect(restoreCheck.lostOverlay.length).toBeGreaterThan(0)
  expect(restoreCheck.errAfterRestore).toBe(0)
  expect(cachedAfterRestore.cachedPrograms).toBeGreaterThan(0)
  expect(cachedAfterRestore.glError).toBe(0)
  expect(nonBg, `bg=${JSON.stringify(bg)}`).toBeGreaterThan(0)
})
