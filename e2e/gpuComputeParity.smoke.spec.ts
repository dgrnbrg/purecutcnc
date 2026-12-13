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
 * Browser OffscreenCanvas WebGL2 / WebGPU GPU-compute parity & `#683` 3-viewport
 * context-stability smoke suite (Plan C1).
 *
 * - Exercises 3D Parallel Finish (`#1050` 0.02 mm x 10 mm thin fin), Constant
 *   Scallop Finish (`heightMapGpu` + `argmaxCutterDropGpu`), and Overhanging 3D
 *   Roughing (`rough_surface` undercut slab) in real headless Chromium
 *   `OffscreenCanvas` WebGL2 (`PURECUT_FORCE_GPU_COMPUTE=1` / `__pcForceGpuCompute`)
 *   against forced CPU execution (`__pcDisableGpuCompute`).
 * - Verifies `#683` 3-simultaneous-viewport stability (Sketch + 3D Preview +
 *   Simulation) across 5 regenerations with zero WebGL context-loss overlays.
 */

import { test as baseTest, expect } from './fixtures'
import { allowSoftwareToolpathWebgl, getProject, seedProject } from './helpers'
import { defaultTool, newProject, rectProfile, type Operation, type PersistedImportedMesh, type Project, type Tool } from '../src/types/project'
import type { ToolpathResult } from '../src/engine/toolpaths/types'

const test = baseTest.extend({
  page: async ({ page }, use) => {
    await page.route('https://gc.zgo.at/**', (route) =>
      route.fulfill({ status: 204, contentType: 'application/javascript', body: '' }),
    )
    await use(page)
  },
})

interface GpuTelemetrySnapshot {
  webgl2Acquires: number
  webgl2Releases: number
  webgpuAcquires: number
  webgpuReleases: number
  softwareRejects: number
  unavailableRejects: number
  gpuHeightMaps: number
  gpuArgmaxGrids: number
  gpuUndercutSlabs: number
}

function encodeBoxesAsPersistedMesh(
  boxes: ReadonlyArray<{ x0: number; x1: number; y0: number; y1: number; z0: number; z1: number }>,
): PersistedImportedMesh {
  const pos: number[] = []
  const idx: number[] = []
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity
  for (const box of boxes) {
    const base = pos.length / 3
    const verts: Array<[number, number, number]> = [
      [box.x0, box.y0, box.z0],
      [box.x1, box.y0, box.z0],
      [box.x1, box.y1, box.z0],
      [box.x0, box.y1, box.z0],
      [box.x0, box.y0, box.z1],
      [box.x1, box.y0, box.z1],
      [box.x1, box.y1, box.z1],
      [box.x0, box.y1, box.z1],
    ]
    for (const [x, y, z] of verts) {
      pos.push(x, y, z)
      if (x < minX) minX = x
      if (x > maxX) maxX = x
      if (y < minY) minY = y
      if (y > maxY) maxY = y
      if (z < minZ) minZ = z
      if (z > maxZ) maxZ = z
    }
    const faces: Array<[number, number, number]> = [
      [0, 2, 1], [0, 3, 2],
      [4, 5, 6], [4, 6, 7],
      [0, 1, 5], [0, 5, 4],
      [1, 2, 6], [1, 6, 5],
      [2, 3, 7], [2, 7, 6],
      [3, 0, 4], [3, 4, 7],
    ]
    for (const [a, b, c] of faces) idx.push(base + a, base + b, base + c)
  }
  const posF32 = new Float32Array(pos)
  const idxU32 = new Uint32Array(idx)
  return {
    storage: 'mesh-v1',
    sourceFormat: 'stl',
    vertexCount: posF32.length / 3,
    triangleCount: idxU32.length / 3,
    positions: Buffer.from(posF32.buffer, posF32.byteOffset, posF32.byteLength).toString('base64'),
    indices: Buffer.from(idxU32.buffer, idxU32.byteOffset, idxU32.byteLength).toString('base64'),
    bounds: { minX, maxX, minY, maxY, minZ, maxZ },
  }
}

function buildModelProject(
  name: string,
  width: number,
  height: number,
  thickness: number,
  persistedMesh: PersistedImportedMesh,
  toolOverrides: Partial<Tool>,
  opOverrides: Partial<Operation>,
): Project {
  const base = newProject(name, 'mm')
  const tool: Tool = {
    ...defaultTool('mm', 1),
    id: 'gpu-tool-1',
    name: 'Test cutter',
    type: 'ball_endmill',
    diameter: 2,
    defaultStepdown: 2,
    defaultStepover: 0.5,
    maxCutDepth: thickness,
    ...toolOverrides,
  }
  const meshAssetId = `asset-${name}`
  const defId = 'def-gpu-model-1'
  const profile = rectProfile(0, 0, width, height)
  const op: Operation = {
    id: 'gpu-op-1',
    name: 'Surface op',
    kind: 'finish_surface',
    pass: 'finish',
    enabled: true,
    showToolpath: true,
    debugToolpath: false,
    target: { source: 'features', featureIds: ['gpu-model-1'] },
    toolRef: tool.id,
    stepdown: 2,
    stepover: 0.25,
    feed: 800,
    plungeFeed: 300,
    rpm: 18000,
    pocketPattern: 'parallel',
    pocketAngle: 0,
    stockToLeaveRadial: 0,
    stockToLeaveAxial: 0,
    finishWalls: true,
    finishFloor: true,
    carveDepth: 1,
    maxCarveDepth: 1,
    cutDirection: 'conventional',
    machiningOrder: 'feature_first',
    ...opOverrides,
  }
  const setup = { ...base.setups[0], operationIds: [op.id] }
  return {
    ...base,
    stock: {
      ...base.stock,
      profile,
      thickness,
    },
    modelAssets: {
      [meshAssetId]: persistedMesh,
    },
    featureDefinitions: {
      [defId]: {
        id: defId,
        kind: 'stl',
        operation: 'model',
        profile,
        dimensions: [],
        stl: {
          format: 'stl',
          meshAssetId,
          scale: 1,
          axisSwap: 'none',
          silhouettePaths: [[
            { x: 0, y: 0 },
            { x: width, y: 0 },
            { x: width, y: height },
            { x: 0, y: height },
          ]],
        },
      },
    },
    features: [
      {
        id: 'gpu-model-1',
        name: 'Model',
        definitionId: defId,
        transform: { a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 },
        folderId: null,
        visible: true,
        locked: false,
        z_top: thickness,
        z_bottom: 0,
        constraints: [],
        authoringFace: 'top',
      },
    ],
    tools: [tool],
    operations: [op],
    setups: [setup],
    activeSetupId: setup.id,
  }
}

async function runOperationInBrowser(
  page: Parameters<typeof getProject>[0],
  project: Project,
  mode: 'gpu' | 'cpu',
): Promise<{ result: ToolpathResult; telemetry: GpuTelemetrySnapshot | null }> {
  return page.evaluate(
    async ({ proj, runMode }) => {
      const g = globalThis as Record<string, unknown>
      const imported = await (window as unknown as {
        __pcImport: (path: string) => Promise<{
          computeOperationToolpath?: (p: Project, op: Operation) => { result: ToolpathResult }
        }>
      }).__pcImport('/src/engine/toolpaths/generateOperation.ts')
      const meshMod = await (window as unknown as {
        __pcImport: (path: string) => Promise<{ clearImportedModelCaches: () => void }>
      }).__pcImport('/src/engine/importedMesh.ts')

      meshMod.clearImportedModelCaches()
      if (runMode === 'gpu') {
        g.__pcDisableGpuCompute = false
        g.__pcForceGpuCompute = true
      } else {
        g.__pcDisableGpuCompute = true
        g.__pcForceGpuCompute = false
      }

      const t = g.__pcGpuComputeTelemetry as GpuTelemetrySnapshot | undefined
      if (t) {
        t.webgl2Acquires = 0
        t.webgl2Releases = 0
        t.gpuHeightMaps = 0
        t.gpuArgmaxGrids = 0
        t.gpuUndercutSlabs = 0
      }

      const envelope = imported.computeOperationToolpath!(proj, proj.operations[0])
      return {
        result: envelope.result,
        telemetry: t ? { ...t } : null,
      }
    },
    { proj: project, runMode: mode },
  )
}

test('browser OffscreenCanvas GPU vs CPU parity across Parallel (#1050 fin), Constant Scallop, and Overhang Roughing', async ({ app }) => {
  const { page } = app

  // 1. 3D Parallel Finish on #1050 0.02 mm x 10 mm thin fin (>= 65,536 heightmap cells)
  const finMesh = encodeBoxesAsPersistedMesh([
    { x0: 0, x1: 20, y0: 0, y1: 10, z0: 0, z1: 1 },
    { x0: 9.99, x1: 10.01, y0: 0, y1: 10, z0: 1, z1: 10 },
  ])
  // 2 mm ball, stepover 0.05 -> stepoverDistance = 0.10, cellSize = 0.05 -> 400 x 200 = 80,000 >= 65,536!
  const finProject = buildModelProject(
    'fin-parallel',
    20,
    10,
    10,
    finMesh,
    { type: 'ball_endmill', diameter: 2 },
    { kind: 'finish_surface', pocketPattern: 'parallel', stepover: 0.05 },
  )

  const finCpu = await runOperationInBrowser(page, finProject, 'cpu')
  const finGpu = await runOperationInBrowser(page, finProject, 'gpu')

  expect(finGpu.telemetry).not.toBeNull()
  expect(finGpu.telemetry!.gpuHeightMaps).toBeGreaterThanOrEqual(1)
  expect(finGpu.telemetry!.webgl2Acquires).toBe(finGpu.telemetry!.webgl2Releases)

  const finCutsGpu = finGpu.result.moves.filter((m) => m.kind === 'cut')
  const finCutsCpu = finCpu.result.moves.filter((m) => m.kind === 'cut')
  expect(finCutsGpu.length).toBeGreaterThan(0)
  expect(finCutsGpu.length).toBe(finCutsCpu.length)

  let finPointsChecked = 0
  let maxFinDz = 0
  let minFinZ = Infinity
  for (let i = 0; i < finCutsGpu.length; i += 1) {
    const mg = finCutsGpu[i]
    const mc = finCutsCpu[i]
    maxFinDz = Math.max(maxFinDz, Math.abs(mg.from.z - mc.from.z), Math.abs(mg.to.z - mc.to.z))
    for (const pt of [mg.from, mg.to]) {
      if (Math.abs(pt.x - 10) <= 0.02) {
        finPointsChecked += 1
        if (pt.z < minFinZ) minFinZ = pt.z
      }
    }
  }
  expect(maxFinDz).toBeLessThan(1e-3)
  expect(finPointsChecked).toBeGreaterThan(0)
  // #1050 fin stands at Z = 10 mm with zero gouging
  expect(minFinZ).toBeGreaterThanOrEqual(10 - 1e-5)

  // 2. Constant Scallop Finish (>= 65,536 cells -> exercises heightMapGpu + argmaxCutterDropGpu)
  const steppedMesh = encodeBoxesAsPersistedMesh([
    { x0: 0, x1: 120, y0: 0, y1: 100, z0: 0, z1: 2 },
    { x0: 30.13, x1: 89.87, y0: 25.13, y1: 74.87, z0: 2, z1: 6 },
  ])
  const scallopProject = buildModelProject(
    'scallop-gpu',
    120,
    100,
    6,
    steppedMesh,
    { type: 'ball_endmill', diameter: 4 },
    { kind: 'finish_surface', pocketPattern: 'constant_scallop', stepover: 0.2 },
  )

  const scallopCpu = await runOperationInBrowser(page, scallopProject, 'cpu')
  const scallopGpu = await runOperationInBrowser(page, scallopProject, 'gpu')

  expect(scallopGpu.telemetry!.gpuHeightMaps).toBeGreaterThanOrEqual(1)
  expect(scallopGpu.telemetry!.gpuArgmaxGrids).toBeGreaterThanOrEqual(1)
  expect(scallopGpu.telemetry!.webgl2Acquires).toBe(scallopGpu.telemetry!.webgl2Releases)

  const scallopCutsGpu = scallopGpu.result.moves.filter((m) => m.kind === 'cut')
  const scallopCutsCpu = scallopCpu.result.moves.filter((m) => m.kind === 'cut')
  expect(scallopCutsGpu.length).toBeGreaterThan(0)
  expect(scallopCutsGpu.length).toBe(scallopCutsCpu.length)
  let maxScallopDz = 0
  for (let i = 0; i < scallopCutsGpu.length; i += 1) {
    maxScallopDz = Math.max(
      maxScallopDz,
      Math.abs(scallopCutsGpu[i].from.z - scallopCutsCpu[i].from.z),
      Math.abs(scallopCutsGpu[i].to.z - scallopCutsCpu[i].to.z),
    )
  }
  expect(maxScallopDz).toBeLessThan(1e-3)

  // 3. Overhanging 3D Roughing (rough_surface with undercut slab >= 65,536 cells)
  // Base 1..2 x 1..2 x 0..4 under overhanging cap 0..3 x 0..3 x 4..6 with 14 mm flat cutter:
  // sliceDecimationTolerance(7) = 0.02 -> cell = 0.01 -> 303 x 303 = 91,809 cells >= 65,536.
  const overhangMesh = encodeBoxesAsPersistedMesh([
    { x0: 1, x1: 2, y0: 1, y1: 2, z0: 0, z1: 4 },
    { x0: 0, x1: 3, y0: 0, y1: 3, z0: 4, z1: 6 },
  ])
  const roughProject = buildModelProject(
    'rough-overhang',
    6,
    6,
    6,
    overhangMesh,
    { type: 'flat_endmill', diameter: 14, defaultStepdown: 2, defaultStepover: 0.5 },
    { kind: 'rough_surface', pass: 'rough', stepdown: 2, stepover: 0.5 },
  )

  const roughCpu = await runOperationInBrowser(page, roughProject, 'cpu')
  const roughGpu = await runOperationInBrowser(page, roughProject, 'gpu')

  expect(roughGpu.telemetry!.gpuUndercutSlabs).toBeGreaterThanOrEqual(1)
  expect(roughGpu.telemetry!.webgl2Acquires).toBe(roughGpu.telemetry!.webgl2Releases)
  expect(roughGpu.result.moves.length).toBe(roughCpu.result.moves.length)
  let maxRoughDelta = 0
  for (let i = 0; i < roughGpu.result.moves.length; i += 1) {
    const mg = roughGpu.result.moves[i]
    const mc = roughCpu.result.moves[i]
    if (mg.kind !== mc.kind) {
      throw new Error(`rough move ${i} kind mismatch: gpu=${mg.kind} cpu=${mc.kind}`)
    }
    maxRoughDelta = Math.max(
      maxRoughDelta,
      Math.abs(mg.from.x - mc.from.x),
      Math.abs(mg.from.y - mc.from.y),
      Math.abs(mg.from.z - mc.from.z),
    )
  }
  expect(maxRoughDelta).toBeLessThan(1e-3)
})

test('#683 Sketch + 3D Preview + Simulation stay healthy across 5 regenerations with GPU compute', async ({ app, ui }) => {
  const { page } = app
  await allowSoftwareToolpathWebgl(page)
  await page.addInitScript(() => {
    ;(globalThis as Record<string, unknown>).__pcForceGpuCompute = true
  })
  await page.evaluate(() => {
    ;(globalThis as Record<string, unknown>).__pcForceGpuCompute = true
  })

  const finMesh = encodeBoxesAsPersistedMesh([
    { x0: 0, x1: 20, y0: 0, y1: 10, z0: 0, z1: 1 },
    { x0: 9.99, x1: 10.01, y0: 0, y1: 10, z0: 1, z1: 10 },
  ])
  const project = buildModelProject(
    'three-viewport-stress',
    20,
    10,
    10,
    finMesh,
    { type: 'ball_endmill', diameter: 2 },
    { kind: 'finish_surface', pocketPattern: 'parallel', stepover: 0.08 },
  )

  await seedProject(page, JSON.stringify(project))
  await expect(ui.generation.gearStatus(page)).toHaveAttribute('aria-label', /up to date/, { timeout: 30_000 })

  // Mount both 3D Preview and Simulation panels alongside Sketch so all 3 viewports
  // remain active across 5 consecutive regenerations.
  await ui.viewMenu.tab3d(page).click()
  await expect(ui.viewport3d.canvas(page)).toBeVisible()
  await expect(page.locator('#workspace-panel-preview3d .viewport-webgl-overlay')).toHaveCount(0)

  await ui.viewMenu.tabSimulation(page).click()
  await expect(ui.simSetup.canvas(page)).toBeVisible()
  await expect(page.locator('#workspace-panel-simulation .viewport-webgl-overlay')).toHaveCount(0)

  for (let regen = 0; regen < 5; regen += 1) {
    const live = await getProject(page)
    const ops = live.operations as Array<Record<string, unknown>>
    ops[0].stepover = 0.06 + regen * 0.01
    await seedProject(page, JSON.stringify(live))
    await expect(ui.generation.gearStatus(page)).toHaveAttribute('aria-label', /up to date/, { timeout: 30_000 })

    await ui.viewMenu.tab3d(page).click()
    await expect(ui.viewport3d.canvas(page)).toBeVisible()
    await expect(page.locator('#workspace-panel-preview3d .viewport-webgl-overlay')).toHaveCount(0)

    await ui.viewMenu.tabSimulation(page).click()
    await expect(ui.simSetup.canvas(page)).toBeVisible()
    await expect(page.locator('#workspace-panel-simulation .viewport-webgl-overlay')).toHaveCount(0)
  }

  await expect(ui.canvas.sketch(page)).toBeAttached()
})
