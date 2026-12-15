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
 * Portable cross-machine & bidirectional LAN benchmark harness for PureCutCNC `compute-accel-v2`.
 *
 * Supports benchmarking BOTH `agentco/compute-accel/base` (`--repo <base-worktree>`) and
 * `agentco/compute-accel-v2/04..05` (`--repo <v2-worktree>`, default = this repo) with one script:
 * - `--print-lan-ips`: Print host hardware info, LAN IPv4 addresses, and ready-to-paste daemon/client commands.
 * - `--suite cam`: 4 production STLs (`ONLAY_10`, `JOIN_04+05`, `JOIN_29+30`, `ONLAY_01`) Cold & Warm (`n = 5`).
 * - `--suite matrix`: Self-contained `B1`–`B8` bugfix & Sim/Verify matrix (`0` external STL files required).
 * - `--suite gpu`: Hardware WebGL2 GPU Heightfield Replay via ephemeral Vite (`--mode e2e`) + Playwright Chromium,
 *   capturing main-thread & Web-Worker `UNMASKED_RENDERER_WEBGL` (Optimus routing), `EXT_float_blend`, cold shader
 *   link latency, `MoveTable` build, Render-Only, and `gl.RED` PBO `ReadbackTopZ` vs CPU Replay at Detail 1200.
 * - `--suite lan`: Asymmetric LAN offload on `JOIN_29+30` (`750k` tris, 3-op rest + D1200 CPU Verify) against a
 *   remote `scripts/lan-worker-daemon.ts` (`--lan-url ws://<peer-ip>:48720 --lan-token <token>`).
 * - `--compare <base.json>`: Print cumulative speedup tables (including 4-STL equal-weighted averages) vs `<base.json>`.
 */

import { randomBytes } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { createServer as createHttpServer } from 'node:http'
import { availableParallelism, cpus, freemem, hostname, networkInterfaces, platform, release, totalmem } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { performance } from 'node:perf_hooks'
import { fileURLToPath, pathToFileURL } from 'node:url'

const SELF_DIR = dirname(fileURLToPath(import.meta.url))
const DEFAULT_REPO_ROOT = resolve(SELF_DIR, '..')

interface CliArgs {
  repoRoot: string
  label: string
  suites: Set<'cam' | 'matrix' | 'gpu' | 'lan'>
  stlDir: string
  iterations: number
  localWorkers: number[]
  lanUrl: string | null
  lanToken: string | null
  lanStlName: string
  rootStepover: number | null
  restStepover: number | null
  outPath: string | null
  comparePath: string | null
  printLanIps: boolean
}

interface DistributionStats {
  readonly median: number
  readonly min: number
  readonly max: number
  readonly mean: number
  readonly n: number
  readonly samples: readonly number[]
}

function round2(value: number): number {
  return Math.round(value * 100) / 100
}

function summarizeSamples(samples: readonly number[]): DistributionStats {
  if (samples.length === 0) {
    return { median: 0, min: 0, max: 0, mean: 0, n: 0, samples: [] }
  }
  const sorted = [...samples].sort((a, b) => a - b)
  const mid = sorted.length >>> 1
  const median = sorted.length % 2 === 1
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2
  const sum = samples.reduce((acc, v) => acc + v, 0)
  return {
    median: round2(median),
    min: round2(sorted[0]),
    max: round2(sorted[sorted.length - 1]),
    mean: round2(sum / samples.length),
    n: samples.length,
    samples: samples.map(round2),
  }
}

function listLanIpv4Addresses(): Array<{ iface: string; address: string }> {
  const nets = networkInterfaces()
  const out: Array<{ iface: string; address: string }> = []
  for (const [iface, entries] of Object.entries(nets)) {
    if (!entries) continue
    for (const entry of entries) {
      if (entry.family === 'IPv4' && !entry.internal) {
        out.push({ iface, address: entry.address })
      }
    }
  }
  return out
}

function collectHostMetadata() {
  const cpuList = cpus()
  return {
    hostname: hostname(),
    platform: platform(),
    osRelease: release(),
    arch: process.arch,
    nodeVersion: process.version,
    cpuModel: cpuList[0]?.model?.trim() ?? 'unknown',
    logicalCores: availableParallelism(),
    totalMemGiB: round2(totalmem() / (1024 ** 3)),
    freeMemGiB: round2(freemem() / (1024 ** 3)),
    lanIpv4: listLanIpv4Addresses(),
    timestampUtc: new Date().toISOString(),
  }
}

function parseCliArgs(argv: readonly string[]): CliArgs {
  let repoRoot = DEFAULT_REPO_ROOT
  let label = `${hostname()}-v2`
  let suiteArg: string | null = null
  const home = process.env.HOME ?? process.env.USERPROFILE ?? '.'
  let stlDir = join(home, 'Downloads')
  let iterations = 5
  let localWorkers = [2, 4]
  let lanUrl: string | null = null
  let lanToken: string | null = null
  let lanStlName = 'JOIN_29+30'
  let rootStepover: number | null = null
  let restStepover: number | null = null
  let outPath: string | null = null
  let comparePath: string | null = null
  let printLanIps = false

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    switch (arg) {
      case '--repo':
        repoRoot = resolve(argv[++i] ?? '.')
        break
      case '--label':
        label = argv[++i] ?? label
        break
      case '--suite':
        suiteArg = argv[++i] ?? null
        break
      case '--stl-dir':
        stlDir = resolve(argv[++i] ?? stlDir)
        break
      case '--iterations':
      case '-n':
        iterations = Math.max(1, Number.parseInt(argv[++i] ?? '5', 10) || 5)
        break
      case '--local-workers':
        localWorkers = (argv[++i] ?? '2,4')
          .split(',')
          .map((s) => Number.parseInt(s.trim(), 10))
          .filter((n) => Number.isFinite(n) && n >= 1)
        break
      case '--lan-url':
        lanUrl = argv[++i] ?? null
        break
      case '--lan-token':
        lanToken = argv[++i] ?? null
        break
      case '--lan-stl':
        lanStlName = argv[++i] ?? lanStlName
        break
      case '--root-stepover': {
        const parsed = Number.parseFloat(argv[++i] ?? '')
        if (!Number.isFinite(parsed) || parsed <= 0 || parsed > 1) {
          throw new Error('--root-stepover must be a fraction in (0, 1], e.g. 0.07')
        }
        rootStepover = parsed
        break
      }
      case '--rest-stepover': {
        const parsed = Number.parseFloat(argv[++i] ?? '')
        if (!Number.isFinite(parsed) || parsed <= 0 || parsed > 1) {
          throw new Error('--rest-stepover must be a fraction in (0, 1], e.g. 0.08')
        }
        restStepover = parsed
        break
      }
      case '--out':
        outPath = resolve(argv[++i] ?? 'bench-results.json')
        break
      case '--compare':
        comparePath = resolve(argv[++i] ?? '')
        break
      case '--print-lan-ips':
        printLanIps = true
        break
      case '--help':
      case '-h':
        printUsageAndExit(0)
        break
      default:
        throw new Error(`Unknown CLI argument: ${arg} (pass --help for usage)`)
    }
  }

  const suites = new Set<'cam' | 'matrix' | 'gpu' | 'lan'>()
  const rawSuite = suiteArg ?? (lanUrl ? 'lan' : 'cam,matrix,gpu')
  for (const part of rawSuite.split(',').map((s) => s.trim().toLowerCase()).filter(Boolean)) {
    if (part === 'all') {
      suites.add('cam')
      suites.add('matrix')
      suites.add('gpu')
      if (lanUrl) suites.add('lan')
    } else if (part === 'cam' || part === 'matrix' || part === 'gpu' || part === 'lan') {
      suites.add(part)
    } else {
      throw new Error(`Unknown --suite entry "${part}" (expected cam, matrix, gpu, lan, or all)`)
    }
  }

  return {
    repoRoot,
    label,
    suites,
    stlDir,
    iterations,
    localWorkers: localWorkers.length > 0 ? localWorkers : [2, 4],
    lanUrl,
    lanToken,
    lanStlName,
    rootStepover,
    restStepover,
    outPath,
    comparePath,
    printLanIps,
  }
}

function printUsageAndExit(code: number): never {
  console.log(`Usage:
  npx tsx scripts/bench-compute-accel-v2.ts [options]

Options:
  --print-lan-ips            Print host info, LAN IPv4 addresses, and ready-to-run LAN daemon/client commands
  --repo <dir>               Target PureCutCNC checkout/worktree to benchmark (default: current repo)
  --label <name>             Label recorded in JSON output (default: <hostname>-v2)
  --suite <list>             Comma-separated suites: cam,matrix,gpu,lan,all (default: cam,matrix,gpu; or lan if --lan-url set)
  --stl-dir <dir>            Directory holding ONLAY_10.stl, JOIN_04+05.stl, JOIN_29+30.stl, "ONLAY_01 (2).stl" (default: ~/Downloads)
  --iterations, -n <count>   Timed iterations per mode after 1 warmup (default: 5)
  --local-workers <list>     Local worker counts for LAN suite (default: 2,4)
  --lan-url <ws://ip:port>   Remote lan-worker-daemon WebSocket URL for --suite lan
  --lan-token <token>        Shared authentication token for --lan-url
  --out <file.json>          Output JSON path
  --compare <base.json>      Compare measured CAM/matrix/GPU medians against a baseline JSON and print speedup tables
`)
  process.exit(code)
}

function printLanQuickstart(): void {
  const host = collectHostMetadata()
  const sampleToken = randomBytes(18).toString('base64url')
  const primaryIp = host.lanIpv4[0]?.address ?? '<THIS-MACHINE-LAN-IP>'
  console.log('=== Host & LAN Information ===')
  console.log(`Hostname     : ${host.hostname}`)
  console.log(`OS / Arch    : ${host.platform} ${host.osRelease} (${host.arch}), Node ${host.nodeVersion}`)
  console.log(`CPU / RAM    : ${host.cpuModel} (${host.logicalCores} logical cores, ${host.totalMemGiB} GiB RAM)`)
  console.log('LAN IPv4     :')
  if (host.lanIpv4.length === 0) {
    console.log('  (no non-internal IPv4 interface detected)')
  } else {
    for (const item of host.lanIpv4) {
      console.log(`  - ${item.iface}: ${item.address}`)
    }
  }
  console.log('\n1) Start idle worker daemon on THIS machine (0% CPU while idle):')
  console.log(`   npx tsx scripts/lan-worker-daemon.ts --host 0.0.0.0 --port 48720 --token ${sampleToken}`)
  console.log('\n2) Run LAN offload benchmark FROM THE OTHER MACHINE pointing at this machine:')
  console.log(
    `   npx tsx scripts/bench-compute-accel-v2.ts --suite lan --stl-dir ~/Downloads --lan-url ws://${primaryIp}:48720 --lan-token ${sampleToken} --out results_lan_to_${host.hostname}.json`,
  )
}

interface BinaryMesh {
  readonly positions: Float32Array
  readonly index: Uint32Array
  readonly tris: number
  readonly spanX: number
  readonly spanY: number
  readonly spanZ: number
}

function loadBinaryOrAsciiStl(filePath: string): BinaryMesh {
  const buf = readFileSync(filePath)
  const expectedTris = buf.length >= 84 ? buf.readUInt32LE(80) : 0
  const isBinary = buf.length >= 84 && 84 + expectedTris * 50 === buf.length

  let positions: Float32Array
  let index: Uint32Array
  let tris: number

  if (isBinary) {
    tris = expectedTris
    positions = new Float32Array(tris * 9)
    index = new Uint32Array(tris * 3)
    for (let i = 0; i < tris; i += 1) {
      const off = 84 + i * 50
      for (let v = 0; v < 3; v += 1) {
        const vo = off + 12 + v * 12
        const vi = i * 3 + v
        positions[vi * 3] = buf.readFloatLE(vo)
        positions[vi * 3 + 1] = buf.readFloatLE(vo + 4)
        positions[vi * 3 + 2] = buf.readFloatLE(vo + 8)
        index[vi] = vi
      }
    }
  } else {
    const text = buf.toString('utf8')
    const coords: number[] = []
    const vertexRe = /vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)/g
    let match: RegExpExecArray | null
    while ((match = vertexRe.exec(text)) !== null) {
      coords.push(Number(match[1]), Number(match[2]), Number(match[3]))
    }
    tris = Math.floor(coords.length / 9)
    positions = new Float32Array(coords.slice(0, tris * 9))
    index = new Uint32Array(tris * 3)
    for (let i = 0; i < index.length; i += 1) index[i] = i
  }

  let minX = Infinity
  let minY = Infinity
  let minZ = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  let maxZ = -Infinity
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i]
    const y = positions[i + 1]
    const z = positions[i + 2]
    if (x < minX) minX = x
    if (y < minY) minY = y
    if (z < minZ) minZ = z
    if (x > maxX) maxX = x
    if (y > maxY) maxY = y
    if (z > maxZ) maxZ = z
  }
  for (let i = 0; i < positions.length; i += 3) {
    positions[i] -= minX
    positions[i + 1] -= minY
    positions[i + 2] -= minZ
  }
  return {
    positions,
    index,
    tris,
    spanX: Math.max(1e-3, maxX - minX),
    spanY: Math.max(1e-3, maxY - minY),
    spanZ: Math.max(1e-3, maxZ - minZ),
  }
}

const PRODUCTION_STL_SPECS: ReadonlyArray<{ key: string; candidates: readonly string[] }> = [
  { key: 'ONLAY_10', candidates: ['ONLAY_10.stl'] },
  { key: 'JOIN_04+05', candidates: ['JOIN_04+05.stl'] },
  { key: 'JOIN_29+30', candidates: ['JOIN_29+30.stl'] },
  { key: 'ONLAY_01', candidates: ['ONLAY_01 (2).stl', 'ONLAY_01.stl'] },
]

function resolveStlPath(stlDir: string, candidates: readonly string[]): string | null {
  for (const name of candidates) {
    const candidatePath = join(stlDir, name)
    if (existsSync(candidatePath)) return candidatePath
  }
  return null
}

function buildUndercut94kMesh(): BinaryMesh {
  const nx = 152
  const ny = 152
  const positions: number[] = []
  const index: number[] = []
  const pushTri = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx: number, cy: number, cz: number,
  ) => {
    const base = positions.length / 3
    positions.push(ax, ay, az, bx, by, bz, cx, cy, cz)
    index.push(base, base + 1, base + 2)
  }

  const coord = (i: number, j: number, upper: boolean): [number, number, number] => {
    const u = i / nx
    const v = j / ny
    const dx = u - 0.5
    const dy = v - 0.5
    const r = Math.hypot(dx, dy)
    const theta = Math.atan2(dy, dx)
    const bulge = upper
      ? 1.0 + 0.18 * Math.sin(5 * theta) * Math.exp(-r * 3)
      : 0.72 + 0.10 * Math.cos(4 * theta)
    const x = 60 + dx * 95 * bulge
    const y = 60 + dy * 95 * bulge
    const z = upper
      ? 14 + 6 * Math.cos(Math.min(Math.PI / 2, r * 2.6))
      : 4 + 5 * Math.max(0, 1 - r * 2.2)
    return [x, y, z]
  }

  for (const upper of [true, false]) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        const p00 = coord(i, j, upper)
        const p10 = coord(i + 1, j, upper)
        const p11 = coord(i + 1, j + 1, upper)
        const p01 = coord(i, j + 1, upper)
        if (upper) {
          pushTri(...p00, ...p10, ...p11)
          pushTri(...p00, ...p11, ...p01)
        } else {
          pushTri(...p00, ...p11, ...p10)
          pushTri(...p00, ...p01, ...p11)
        }
      }
    }
  }
  const perimeter: Array<[number, number]> = []
  for (let i = 0; i < nx; i += 1) perimeter.push([i, 0])
  for (let j = 0; j < ny; j += 1) perimeter.push([nx, j])
  for (let i = nx; i > 0; i -= 1) perimeter.push([i, ny])
  for (let j = ny; j > 0; j -= 1) perimeter.push([0, j])
  for (let k = 0; k < perimeter.length; k += 1) {
    const [i0, j0] = perimeter[k]
    const [i1, j1] = perimeter[(k + 1) % perimeter.length]
    const u0 = coord(i0, j0, true)
    const u1 = coord(i1, j1, true)
    const l0 = coord(i0, j0, false)
    const l1 = coord(i1, j1, false)
    pushTri(...u0, ...l0, ...l1)
    pushTri(...u0, ...l1, ...u1)
  }

  return {
    positions: new Float32Array(positions),
    index: new Uint32Array(index),
    tris: index.length / 3,
    spanX: 120,
    spanY: 120,
    spanZ: 20,
  }
}

interface RepoEngineContext {
  readonly repoRoot: string
  readonly isV2: boolean
  readonly meshSimdTier: string
  readonly clipper2WasmReady: boolean
  readonly hasComputePool: boolean
  readonly hasSnapshotMoveCache: boolean
  readonly hasTiledSim: boolean
  readonly hasGpuReplay: boolean
  readonly hasLanCluster: boolean
  readonly modules: Record<string, any>
  createLocalSurfacePool(maxWorkers?: number): Promise<{
    provider: any
    getPool?: (kernel: any) => any
    dispose(): Promise<void>
  } | null>
  createSimulationWorkerSource(maxWorkers?: number): Promise<{
    source: any
    dispose(): Promise<void>
  } | null>
  clearAllCaches(): void
}

async function importRepoModule(repoRoot: string, relPath: string): Promise<any> {
  const fullPath = join(repoRoot, relPath)
  if (!existsSync(fullPath)) return null
  return await import(pathToFileURL(fullPath).href)
}

async function loadRepoEngine(repoRoot: string): Promise<RepoEngineContext> {
  const surfaceSlopeFixtures = await importRepoModule(repoRoot, 'src/test/surfaceSlopeFixtures.ts')
  const hillsFixture = await importRepoModule(repoRoot, 'src/test/waterlineHillsFixture.ts')
  const importedMesh = await importRepoModule(repoRoot, 'src/engine/importedMesh.ts')
  const workerGeoCache = await importRepoModule(repoRoot, 'src/engine/toolpaths/workerGeometryCache.ts')
  const meshSimdWasm = await importRepoModule(repoRoot, 'src/engine/meshSimdWasm/index.ts')
  const clipper2Wasm = await importRepoModule(repoRoot, 'src/engine/clipper2Wasm/index.ts')
  const generateOp = await importRepoModule(repoRoot, 'src/engine/toolpaths/generateOperation.ts')
  const surfaceKernels = await importRepoModule(repoRoot, 'src/engine/toolpaths/surfaceParallelKernels.ts')
  const computeProtocol = await importRepoModule(repoRoot, 'src/engine/computePool/protocol.ts')
  const computePoolMod = await importRepoModule(repoRoot, 'src/engine/computePool/pool.ts')
  const nodeTransport = await importRepoModule(repoRoot, 'src/engine/computePool/nodeTransport.ts')
  const simGrid = await importRepoModule(repoRoot, 'src/engine/simulation/grid.ts')
  const simReplay = await importRepoModule(repoRoot, 'src/engine/simulation/replay.ts')
  const simTiled = await importRepoModule(repoRoot, 'src/engine/simulation/tiledReplay.ts')
  const simDeviation = await importRepoModule(repoRoot, 'src/engine/simulation/modelDeviation.ts')
  const projectFormat = await importRepoModule(repoRoot, 'src/store/helpers/projectFormat.ts')
  const geometryMod = await importRepoModule(repoRoot, 'src/engine/toolpaths/geometry.ts')
  const toolPolicyMod = await importRepoModule(repoRoot, 'src/toolPolicy.ts')
  const lanBridgeMod = await importRepoModule(repoRoot, 'src/engine/lanCluster/workerRouterBridge.ts')

  let meshSimdTier = 'none'
  if (meshSimdWasm?.initMeshSimdWasm) {
    await meshSimdWasm.initMeshSimdWasm()
    meshSimdTier = meshSimdWasm.getMeshSimdTier?.() ?? 'simd128'
  }
  let clipper2WasmReady = false
  if (clipper2Wasm?.initClipper2Wasm) {
    clipper2WasmReady = Boolean(await clipper2Wasm.initClipper2Wasm())
  }
  if (surfaceKernels?.registerAllSurfaceParallelKernels) {
    surfaceKernels.registerAllSurfaceParallelKernels()
  }
  if (simTiled?.registerAllSimulationKernels) {
    simTiled.registerAllSimulationKernels()
  }

  const hasComputePool = Boolean(
    computePoolMod?.createComputePool
    && nodeTransport?.createNodeComputeWorkerSource
    && surfaceKernels,
  )
  const hasTiledSim = Boolean(simTiled?.tiledSimulateReplayItemsAsync && nodeTransport?.createNodeComputeWorkerSource)
  const hasGpuReplay = existsSync(join(repoRoot, 'src/engine/simulation/gpuReplay.ts'))
  const hasLanCluster = Boolean(lanBridgeMod?.createLanWorkerRouterBridge)
  const hasSnapshotMoveCache = Boolean(
    existsSync(join(repoRoot, 'src/app/toolpathGeneration/toolpathWorkerSnapshotCache.ts'))
    || hasComputePool,
  )

  const spkFile = join(repoRoot, 'src/engine/toolpaths/surfaceParallelKernels.ts')
  const simTiledFile = join(repoRoot, 'src/engine/simulation/tiledReplay.ts')
  const kernelModules: string[] = []
  if (existsSync(spkFile)) {
    const u = pathToFileURL(spkFile).href
    nodeTransport?.registerNodeKernelModule?.(u)
    kernelModules.push(u)
  }
  if (existsSync(simTiledFile)) {
    const u = pathToFileURL(simTiledFile).href
    nodeTransport?.registerNodeKernelModule?.(u)
    kernelModules.push(u)
  }

  return {
    repoRoot,
    isV2: Boolean(meshSimdWasm || hasComputePool || hasTiledSim),
    meshSimdTier,
    clipper2WasmReady,
    hasComputePool,
    hasSnapshotMoveCache,
    hasTiledSim,
    hasGpuReplay,
    hasLanCluster,
    modules: {
      surfaceSlopeFixtures,
      hillsFixture,
      importedMesh,
      workerGeoCache,
      meshSimdWasm,
      clipper2Wasm,
      generateOp,
      surfaceKernels,
      computeProtocol,
      computePoolMod,
      nodeTransport,
      simGrid,
      simReplay,
      simTiled,
      simDeviation,
      projectFormat,
      geometryMod,
      toolPolicyMod,
      lanBridgeMod,
    },

    async createLocalSurfacePool(requestedWorkers?: number) {
      if (!hasComputePool) return null
      const defaultMax = Math.min(6, Math.max(1, availableParallelism() - 2))
      const maxWorkers = requestedWorkers !== undefined ? Math.max(1, Math.min(8, requestedWorkers)) : defaultMax
      const nodeSource = nodeTransport.createNodeComputeWorkerSource({
        availableParallelism: maxWorkers + 2,
        kernelModules,
      })

      if (computePoolMod.createComputeMultiplexer) {
        const mux = computePoolMod.createComputeMultiplexer({
          maxWorkers,
          maxBufferBytes: computePoolMod.COMPUTE_POOL_BUDGET_BYTES,
          availableParallelism: () => maxWorkers + 2,
          supportsSharedMemory: Boolean(nodeSource.supportsSharedMemory),
          createPhysicalPort: (idx: number) => nodeSource.create(idx),
        })
        const pools = new Map<string, any>()
        const getPool = (kernel: any) => {
          let pool = pools.get(kernel.kernelId)
          if (!pool) {
            pool = computePoolMod.createComputePool(kernel, mux.createLogicalSource(kernel), { maxWorkers })
            pools.set(kernel.kernelId, pool)
          }
          return pool
        }
        return {
          provider: {
            async runKernelBatch(kernelId: string, setup: unknown, jobs: readonly any[], options?: any) {
              const kernel = computeProtocol.getRegisteredComputeKernel(kernelId)
              if (!kernel) return null
              return await getPool(kernel).runBatch(jobs, {
                setup,
                contextKey: options?.contextKey,
                signal: options?.signal,
              })
            },
          },
          getPool,
          async dispose() {
            for (const p of pools.values()) await p.dispose?.()
            pools.clear()
            await mux.dispose()
          },
        }
      }

      const pools = new Map<string, any>()
      return {
        provider: {
          async runKernelBatch(kernelId: string, setup: unknown, jobs: readonly any[], options?: any) {
            const kernel = computeProtocol.getRegisteredComputeKernel(kernelId)
            if (!kernel) return null
            let pool = pools.get(kernelId)
            if (!pool) {
              pool = computePoolMod.createComputePool(kernel, nodeSource, { maxWorkers })
              pools.set(kernelId, pool)
            }
            return await pool.runBatch(jobs, { setup, contextKey: options?.contextKey, signal: options?.signal })
          },
        },
        async dispose() {
          for (const p of pools.values()) await p.dispose?.()
          pools.clear()
        },
      }
    },

    async createSimulationWorkerSource(requestedWorkers?: number) {
      if (!hasTiledSim) return null
      const defaultMax = Math.min(8, Math.max(1, availableParallelism() - 2))
      const maxWorkers = requestedWorkers !== undefined ? Math.max(1, Math.min(8, requestedWorkers)) : defaultMax
      const source = nodeTransport.createNodeComputeWorkerSource({
        availableParallelism: maxWorkers + 2,
        kernelModules,
      })
      return {
        source,
        async dispose() {
          await simTiled.disposeSimulationPools?.()
        },
      }
    },

    clearAllCaches() {
      importedMesh?.clearImportedModelCaches?.()
      workerGeoCache?.clearWorkerGeometryCache?.()
    },
  }
}

function build3OpRestProject(
  engine: RepoEngineContext,
  mesh: BinaryMesh,
  runTag: string,
  stepovers?: { readonly root?: number; readonly rest?: number },
) {
  const { surfaceTestProject } = engine.modules.surfaceSlopeFixtures
  const freshPositions = new Float32Array(mesh.positions)
  const freshIndex = new Uint32Array(mesh.index)
  const { project: p, operation } = surfaceTestProject({ positions: freshPositions, index: freshIndex }, 0.25)
  p.meta = { ...p.meta, id: `proj-${runTag}`, units: 'inch' }

  const oldFid = p.features[0].id
  const newFid = `feat-${runTag}`
  const oldDefId = p.features[0].definitionId
  const newDefId = oldDefId ? `def-${runTag}` : undefined
  p.features = p.features.map((f: any, idx: number) => (idx === 0
    ? { ...f, id: newFid, ...(newDefId ? { definitionId: newDefId } : {}) }
    : f))
  if (p.featureDefinitions && oldDefId && newDefId && p.featureDefinitions[oldDefId]) {
    p.featureDefinitions = {
      ...p.featureDefinitions,
      [newDefId]: { ...p.featureDefinitions[oldDefId], id: newDefId },
    }
    delete p.featureDefinitions[oldDefId]
  }
  if (Array.isArray(p.featureTree)) {
    p.featureTree = p.featureTree.map((entry: any) => (
      entry.featureId === oldFid ? { ...entry, featureId: newFid } : entry
    ))
  }

  const baseTool = { ...p.tools[0], units: 'inch', fluteLength: 1.0, maxCutDepth: 1.0 }
  const flatQuarter = {
    ...baseTool,
    id: 'tool-flat-quarter',
    name: '1/4" Flat',
    type: 'flat_endmill' as const,
    diameter: 0.25,
    cornerRadius: 0,
  }
  const ballQuarter = {
    ...baseTool,
    id: 'tool-ball-quarter',
    name: '1/4" Ball',
    type: 'ball_endmill' as const,
    diameter: 0.25,
    cornerRadius: 0.125,
  }
  const taperedSixteenth = {
    ...baseTool,
    id: 'tool-tbn-16th-5deg',
    name: '1/16" 5deg TBN',
    type: 'tapered_ball_endmill' as const,
    diameter: 0.25,
    tipRadius: 0.03125,
    taperAngle: 5,
    cuttingLength: 1.0,
  }
  p.tools = [flatQuarter, ballQuarter, taperedSixteenth]
  const target = { source: 'features' as const, featureIds: [newFid] }
  const opRough = {
    ...operation,
    id: `op-rough-${runTag}`,
    name: 'Rough',
    kind: 'rough_surface' as const,
    toolRef: flatQuarter.id,
    target,
    stepdown: 0.08,
    stepover: 0.4,
    stockToLeaveAxial: 0.012,
    stockToLeaveRadial: 0.012,
    enabled: true,
    showToolpath: true,
  }
  const opRoot = {
    ...operation,
    id: `op-root-${runTag}`,
    name: 'Ball',
    kind: 'finish_surface' as const,
    toolRef: ballQuarter.id,
    target,
    pocketPattern: 'parallel' as const,
    pocketAngle: 0,
    stepover: stepovers?.root ?? 0.12,
    stepdown: 0.08,
    stockToLeaveAxial: 0,
    stockToLeaveRadial: 0,
    enabled: true,
    showToolpath: true,
  }
  const opRest = {
    ...opRoot,
    id: `op-rest-${runTag}`,
    name: 'TBN Rest',
    toolRef: taperedSixteenth.id,
    stepover: stepovers?.rest ?? 0.15,
    chainLink: { rootId: opRoot.id, role: 'rest' as const },
  }
  const project = { ...p, operations: [opRough, opRoot, opRest] }
  return { project, opRough, opRoot, opRest }
}

async function runOneOp(
  engine: RepoEngineContext,
  project: any,
  op: any,
  options: {
    surfaceBatchPool?: any
    precomputedOperationMoves?: ReadonlyMap<string, readonly any[]>
    contextKey?: string
  },
) {
  const { computeOperationToolpath, computeOperationToolpathAsync } = engine.modules.generateOp
  if (computeOperationToolpathAsync) {
    return await computeOperationToolpathAsync(project, op, {
      surfaceBatchPool: options.surfaceBatchPool,
      surfaceUseWebGL2: false,
      precomputedOperationMoves: options.precomputedOperationMoves,
      contextKey: options.contextKey,
    })
  }
  return computeOperationToolpath(project, op)
}

function toReplayItems(engine: RepoEngineContext, project: any, envelopes: ReadonlyArray<{ op: any; result: any }>) {
  const { findOperationTool } = engine.modules.toolPolicyMod
  const { normalizeToolForProject } = engine.modules.geometryMod
  return envelopes.map(({ op, result }) => {
    const toolRecord = findOperationTool(project, op)
    const normalizedTool = normalizeToolForProject(toolRecord, project)
    return {
      operationId: op.id,
      operationName: op.name,
      toolRef: toolRecord.id,
      toolType: toolRecord.type,
      toolRadius: normalizedTool.radius,
      vBitAngle: normalizedTool.vBitAngle,
      ...(normalizedTool.bowlTray ? { bowlTray: normalizedTool.bowlTray } : {}),
      ...(normalizedTool.taperedBall ? { taperedBall: normalizedTool.taperedBall } : {}),
      toolpath: result,
    }
  })
}

async function runCamSuite(args: CliArgs, engine: RepoEngineContext) {
  console.log(`\n=== [Suite: CAM 4-STL Cold & Warm] (${engine.repoRoot}, n=${args.iterations}) ===`)
  const poolHandle = await engine.createLocalSurfacePool()
  const workloads: Record<string, any> = {}

  try {
    for (const spec of PRODUCTION_STL_SPECS) {
      const stlPath = resolveStlPath(args.stlDir, spec.candidates)
      if (!stlPath) {
        console.warn(`  ! Skipping ${spec.key}: not found in ${args.stlDir} (checked ${spec.candidates.join(', ')})`)
        continue
      }
      const mesh = loadBinaryOrAsciiStl(stlPath)
      console.log(`  -> ${spec.key} (${mesh.tris.toLocaleString()} tris)...`)

      const run3OpPass = async (projectBundle: ReturnType<typeof build3OpRestProject>, contextKey: string) => {
        const { project, opRough, opRoot, opRest } = projectBundle
        const moveCache = new Map<string, readonly any[]>()
        const t0 = performance.now()
        const envRough = await runOneOp(engine, project, opRough, {
          surfaceBatchPool: poolHandle?.provider,
          precomputedOperationMoves: engine.hasSnapshotMoveCache ? moveCache : undefined,
          contextKey,
        })
        const t1 = performance.now()
        moveCache.set(opRough.id, envRough.result.moves)

        const envRoot = await runOneOp(engine, project, opRoot, {
          surfaceBatchPool: poolHandle?.provider,
          precomputedOperationMoves: engine.hasSnapshotMoveCache ? moveCache : undefined,
          contextKey,
        })
        const t2 = performance.now()
        moveCache.set(opRoot.id, envRoot.result.moves)

        const envRest = await runOneOp(engine, project, opRest, {
          surfaceBatchPool: poolHandle?.provider,
          precomputedOperationMoves: engine.hasSnapshotMoveCache ? moveCache : undefined,
          contextKey,
        })
        const t3 = performance.now()

        return {
          totalMs: t3 - t0,
          roughMs: t1 - t0,
          rootFinishMs: t2 - t1,
          restFinishMs: t3 - t2,
          moves: {
            rough: envRough.result.moves.length,
            root: envRoot.result.moves.length,
            rest: envRest.result.moves.length,
          },
        }
      }

      engine.clearAllCaches()
      await run3OpPass(build3OpRestProject(engine, mesh, `${spec.key}-warmup`), `${spec.key}-warmup`)

      const coldTotals: number[] = []
      const coldRoughs: number[] = []
      const coldRoots: number[] = []
      const coldRests: number[] = []
      let coldMoves = { rough: 0, root: 0, rest: 0 }
      for (let iter = 0; iter < args.iterations; iter += 1) {
        engine.clearAllCaches()
        const tag = `${spec.key}-cold-${iter}-${Date.now()}`
        const res = await run3OpPass(build3OpRestProject(engine, mesh, tag), tag)
        coldTotals.push(res.totalMs)
        coldRoughs.push(res.roughMs)
        coldRoots.push(res.rootFinishMs)
        coldRests.push(res.restFinishMs)
        coldMoves = res.moves
      }

      engine.clearAllCaches()
      const warmTag = `${spec.key}-warm`
      const warmBundle = build3OpRestProject(engine, mesh, warmTag)
      await run3OpPass(warmBundle, warmTag)

      const warmTotals: number[] = []
      const warmRoughs: number[] = []
      const warmRoots: number[] = []
      const warmRests: number[] = []
      let warmMoves = { rough: 0, root: 0, rest: 0 }
      for (let iter = 0; iter < args.iterations; iter += 1) {
        const res = await run3OpPass(warmBundle, warmTag)
        warmTotals.push(res.totalMs)
        warmRoughs.push(res.roughMs)
        warmRoots.push(res.rootFinishMs)
        warmRests.push(res.restFinishMs)
        warmMoves = res.moves
      }

      const entry = {
        tris: mesh.tris,
        cold: {
          totalMs: summarizeSamples(coldTotals),
          roughMs: summarizeSamples(coldRoughs),
          rootFinishMs: summarizeSamples(coldRoots),
          restFinishMs: summarizeSamples(coldRests),
          moves: coldMoves,
        },
        warm: {
          totalMs: summarizeSamples(warmTotals),
          roughMs: summarizeSamples(warmRoughs),
          rootFinishMs: summarizeSamples(warmRoots),
          restFinishMs: summarizeSamples(warmRests),
          moves: warmMoves,
        },
      }
      workloads[spec.key] = entry
      console.log(
        `     Cold: ${entry.cold.totalMs.median} ms (${entry.cold.roughMs.median} / ${entry.cold.rootFinishMs.median} / ${entry.cold.restFinishMs.median}) | `
        + `Warm: ${entry.warm.totalMs.median} ms (${entry.warm.roughMs.median} / ${entry.warm.rootFinishMs.median} / ${entry.warm.restFinishMs.median})`,
      )
    }
  } finally {
    await poolHandle?.dispose()
  }

  return workloads
}

async function runMatrixSuite(args: CliArgs, engine: RepoEngineContext) {
  console.log(`\n=== [Suite: B1–B8 Bugfix & Sim/Verify Matrix] (n=${args.iterations}) ===`)
  const poolHandle = await engine.createLocalSurfacePool()
  const simHandle = await engine.createSimulationWorkerSource()
  const { hillsWaterlineProject } = engine.modules.hillsFixture
  const { surfaceTestProject } = engine.modules.surfaceSlopeFixtures
  const { createSimulationGrid } = engine.modules.simGrid
  const { replayItemsIntoGrid } = engine.modules.simReplay
  const { verifyAgainstModel } = engine.modules.simDeviation
  const { decodeProjectFormat } = engine.modules.projectFormat

  const hills53k = hillsWaterlineProject({ spanX: 120, spanY: 90, cell: 0.64, toolDiameter: 6, stepdown: 1.5 })
  const undercut94k = buildUndercut94kMesh()
  const metrics: Record<string, any> = {}

  const timeWorkload = async (name: string, fn: () => Promise<number>) => {
    let moves = await fn()
    const samples: number[] = []
    for (let i = 0; i < args.iterations; i += 1) {
      const t0 = performance.now()
      moves = await fn()
      samples.push(performance.now() - t0)
    }
    const stat = summarizeSamples(samples)
    metrics[name] = { ...stat, moves }
    console.log(`  -> ${name.padEnd(28)}: ${String(stat.median).padStart(7)} ms (moves=${moves})`)
  }

  try {
    const p53 = hills53k.project
    const op53 = hills53k.operation
    const fid53 = p53.features[0].id
    const ball6 = { ...p53.tools[0], id: 'ball-6mm', type: 'ball_endmill' as const, diameter: 6, cornerRadius: 3 }
    const vbit60 = { ...p53.tools[0], id: 'vbit-60', type: 'v_bit' as const, diameter: 6, vBitAngle: 60 }
    const proj53 = { ...p53, tools: [ball6, vbit60] }
    const target53 = { source: 'features' as const, featureIds: [fid53] }

    const opB1 = {
      ...op53,
      id: 'b1-par',
      kind: 'finish_surface' as const,
      toolRef: ball6.id,
      target: target53,
      pocketPattern: 'parallel' as const,
      stepover: 0.25,
    }
    await timeWorkload('B1_53k_parallel', async () => {
      const env = await runOneOp(engine, { ...proj53, operations: [opB1] }, opB1, {
        surfaceBatchPool: poolHandle?.provider,
        contextKey: 'b1',
      })
      return env.result.moves.length
    })

    const opB2 = {
      ...op53,
      id: 'b2-scallop',
      kind: 'finish_surface' as const,
      toolRef: ball6.id,
      target: target53,
      pocketPattern: 'constant_scallop' as const,
      stepover: 0.25,
    }
    await timeWorkload('B2_53k_scallop', async () => {
      const env = await runOneOp(engine, { ...proj53, operations: [opB2] }, opB2, {
        surfaceBatchPool: poolHandle?.provider,
        contextKey: 'b2',
      })
      return env.result.moves.length
    })

    const opB3 = {
      ...op53,
      id: 'b3-wl',
      kind: 'finish_surface' as const,
      toolRef: ball6.id,
      target: target53,
      pocketPattern: 'waterline' as const,
      stepdown: 1.0,
    }
    await timeWorkload('B3_53k_waterline', async () => {
      const env = await runOneOp(engine, { ...proj53, operations: [opB3] }, opB3, {
        surfaceBatchPool: poolHandle?.provider,
        contextKey: 'b3',
      })
      return env.result.moves.length
    })

    const opB4 = {
      ...op53,
      id: 'b4-vbit-wl',
      kind: 'finish_surface' as const,
      toolRef: vbit60.id,
      target: target53,
      pocketPattern: 'waterline' as const,
      stepdown: 1.0,
    }
    await timeWorkload('B4_53k_vbit60_wl', async () => {
      const env = await runOneOp(engine, { ...proj53, operations: [opB4] }, opB4, {
        surfaceBatchPool: poolHandle?.provider,
        contextKey: 'b4',
      })
      return env.result.moves.length
    })

    const { project: p94, operation: op94 } = surfaceTestProject(
      { positions: undercut94k.positions, index: undercut94k.index },
      8,
    )
    const opB5 = {
      ...op94,
      id: 'b5-undercut-rough',
      kind: 'rough_surface' as const,
      stepdown: 4.0,
      stepover: 0.45,
    }
    await timeWorkload('B5_94k_undercut_rough', async () => {
      const env = await runOneOp(engine, { ...p94, operations: [opB5] }, opB5, {
        surfaceBatchPool: poolHandle?.provider,
        contextKey: 'b5',
      })
      return env.result.moves.length
    })

    const simProject = { ...proj53, operations: [opB1, opB3] }
    const envSim1 = await runOneOp(engine, simProject, opB1, { surfaceBatchPool: poolHandle?.provider, contextKey: 'sim1' })
    const envSim3 = await runOneOp(engine, simProject, opB3, { surfaceBatchPool: poolHandle?.provider, contextKey: 'sim3' })
    const simItems = toReplayItems(engine, simProject, [
      { op: opB1, result: envSim1.result },
      { op: opB3, result: envSim3.result },
    ])
    const simMoveCount = envSim1.result.moves.length + envSim3.result.moves.length

    await timeWorkload('B6_53k_sim_replay_d1200', async () => {
      if (engine.hasTiledSim && simHandle?.source) {
        await engine.modules.simTiled.tiledSimulateReplayItemsAsync(
          simProject,
          simItems,
          { targetLongAxisCells: 1200 },
          { workerSource: simHandle.source, contextKey: 'b6-d1200' },
        )
      } else {
        const grid = createSimulationGrid(simProject, { targetLongAxisCells: 1200 })
        replayItemsIntoGrid(grid, simItems)
      }
      return simMoveCount
    })

    await timeWorkload('B7_53k_sim_verify_d1200', async () => {
      const verifyInput: Record<string, unknown> = {
        project: simProject,
        items: simItems,
        detailCells: 1200,
      }
      if (engine.hasTiledSim && simHandle?.source) {
        verifyInput.tiled = { workerSource: simHandle.source }
      }
      const ver = await verifyAgainstModel(verifyInput)
      if (ver.status !== 'verified') {
        throw new Error(`B7 verify returned unexpected status: ${ver.status}`)
      }
      return simMoveCount
    })

    const cone401Path = join(engine.repoRoot, 'src/engine/test-fixtures/issue-401-cone-finish.camj')
    if (existsSync(cone401Path) && decodeProjectFormat) {
      const decoded = decodeProjectFormat(JSON.parse(readFileSync(cone401Path, 'utf8')))
      const coneProj = decoded.project ?? decoded
      const enabledOps = coneProj.operations.filter((o: any) => o.enabled)
      await timeWorkload('B8_cone401_par_wl', async () => {
        let count = 0
        const moveCache = new Map<string, readonly any[]>()
        for (const op of enabledOps) {
          const env = await runOneOp(engine, coneProj, op, {
            surfaceBatchPool: poolHandle?.provider,
            precomputedOperationMoves: engine.hasSnapshotMoveCache ? moveCache : undefined,
            contextKey: 'b8-cone401',
          })
          moveCache.set(op.id, env.result.moves)
          count += env.result.moves.length
        }
        return count
      })
    }
  } finally {
    await poolHandle?.dispose()
    await simHandle?.dispose()
  }

  return metrics
}

async function runGpuSuite(args: CliArgs, engine: RepoEngineContext) {
  console.log(`\n=== [Suite: WebGL2 Hardware GPU Heightfield Replay D1200] (n=${args.iterations}) ===`)
  const poolHandle = await engine.createLocalSurfacePool()
  const preparedStls: Array<{ key: string; tris: number; project: any; items: any[]; totalMoves: number }> = []

  try {
    for (const spec of PRODUCTION_STL_SPECS) {
      const stlPath = resolveStlPath(args.stlDir, spec.candidates)
      if (!stlPath) continue
      const mesh = loadBinaryOrAsciiStl(stlPath)
      const bundle = build3OpRestProject(engine, mesh, `gpu-${spec.key}`)
      const moveCache = new Map<string, readonly any[]>()
      const envRough = await runOneOp(engine, bundle.project, bundle.opRough, {
        surfaceBatchPool: poolHandle?.provider,
        precomputedOperationMoves: engine.hasSnapshotMoveCache ? moveCache : undefined,
        contextKey: `gpu-${spec.key}`,
      })
      moveCache.set(bundle.opRough.id, envRough.result.moves)
      const envRoot = await runOneOp(engine, bundle.project, bundle.opRoot, {
        surfaceBatchPool: poolHandle?.provider,
        precomputedOperationMoves: engine.hasSnapshotMoveCache ? moveCache : undefined,
        contextKey: `gpu-${spec.key}`,
      })
      moveCache.set(bundle.opRoot.id, envRoot.result.moves)
      const envRest = await runOneOp(engine, bundle.project, bundle.opRest, {
        surfaceBatchPool: poolHandle?.provider,
        precomputedOperationMoves: engine.hasSnapshotMoveCache ? moveCache : undefined,
        contextKey: `gpu-${spec.key}`,
      })
      const items = toReplayItems(engine, bundle.project, [
        { op: bundle.opRough, result: envRough.result },
        { op: bundle.opRoot, result: envRoot.result },
        { op: bundle.opRest, result: envRest.result },
      ])
      const slimProject = {
        ...bundle.project,
        modelAssets: {},
        features: [],
        featureDefinitions: {},
        featureTree: [],
      }
      preparedStls.push({
        key: spec.key,
        tris: mesh.tris,
        project: slimProject,
        items,
        totalMoves: envRough.result.moves.length + envRoot.result.moves.length + envRest.result.moves.length,
      })
    }
  } finally {
    await poolHandle?.dispose()
  }

  if (preparedStls.length === 0) {
    console.warn(`  ! Skipping GPU suite: no production STL files found in ${args.stlDir}`)
    return null
  }

  const { createSimulationGrid } = engine.modules.simGrid
  const { replayItemsIntoGrid, computeSimulationStats } = engine.modules.simReplay
  const cpuResults: Record<string, any> = {}
  for (const item of preparedStls) {
    const warmGrid = createSimulationGrid(item.project, { targetLongAxisCells: 1200 })
    replayItemsIntoGrid(warmGrid, item.items)
    const samples: number[] = []
    let minTopZ = 0
    let gridDim = `${warmGrid.cols}x${warmGrid.rows}`
    for (let i = 0; i < args.iterations; i += 1) {
      const t0 = performance.now()
      const g = createSimulationGrid(item.project, { targetLongAxisCells: 1200 })
      const { processedMoveCount } = replayItemsIntoGrid(g, item.items)
      const stats = computeSimulationStats(g, processedMoveCount)
      samples.push(performance.now() - t0)
      minTopZ = round2(stats.minTopZ * 10000) / 10000
      gridDim = `${g.cols}x${g.rows}`
    }
    cpuResults[item.key] = {
      tris: item.tris,
      gridDim,
      totalMoves: item.totalMoves,
      minTopZ,
      cpuReplayMs: summarizeSamples(samples),
    }
    console.log(`  -> ${item.key} CPU Replay (${gridDim}, ${item.totalMoves.toLocaleString()} moves): ${cpuResults[item.key].cpuReplayMs.median} ms`)
  }

  if (!engine.hasGpuReplay) {
    return { mode: 'cpu-only', stls: cpuResults }
  }

  const viteMod = await import('vite')
  const pwMod = await import('@playwright/test')
  const server = await viteMod.createServer({
    root: engine.repoRoot,
    mode: 'e2e',
    logLevel: 'error',
    server: { host: '127.0.0.1', port: 0 },
  })
  let activeGpuPayloadJson = '{}'
  const payloadServer = createHttpServer((_req, res) => {
    res.writeHead(200, {
      'Content-Type': 'application/json',
      'Access-Control-Allow-Origin': '*',
    })
    res.end(activeGpuPayloadJson)
  })
  await new Promise<void>((resolveListen) => payloadServer.listen(0, '127.0.0.1', resolveListen))
  const payloadAddr = payloadServer.address()
  const payloadPort = typeof payloadAddr === 'object' && payloadAddr ? payloadAddr.port : 0
  const payloadUrl = `http://127.0.0.1:${payloadPort}/payload.json`
  await server.listen()
  const address = server.httpServer?.address()
  const port = typeof address === 'object' && address ? address.port : 0
  const baseUrl = `http://127.0.0.1:${port}/`

  const browser = await pwMod.chromium.launch({
    headless: true,
    args: ['--enable-gpu', '--ignore-gpu-blocklist'],
  })

  try {
    const context = await browser.newContext()
    const page = await context.newPage()
    await page.addInitScript('window.__name = window.__name || ((t) => t);')
    await page.route('https://gc.zgo.at/**', (route) =>
      route.fulfill({ status: 204, contentType: 'application/javascript', body: '' }),
    )
    await page.goto(baseUrl, { waitUntil: 'domcontentloaded' })
    await page.waitForFunction(() => typeof (window as any).__pcImport === 'function', null, { timeout: 30_000 })

    const adapterProbe = await page.evaluate(async () => {
      const probeGl = (gl: WebGL2RenderingContext | null) => {
        if (!gl) return null
        const dbg = gl.getExtension('WEBGL_debug_renderer_info') as any
        const extFloat = Boolean(gl.getExtension('EXT_color_buffer_float'))
        const extFloatBlend = Boolean(gl.getExtension('EXT_float_blend'))
        const extMinMax = Boolean(gl.getExtension('EXT_blend_minmax'))
        return {
          renderer: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
          vendor: dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR),
          extColorBufferFloat: extFloat,
          extFloatBlend,
          extBlendMinMax: extMinMax,
        }
      }
      const cMain = new OffscreenCanvas(64, 64)
      const mainHiPerf = probeGl(cMain.getContext('webgl2', { powerPreference: 'high-performance' }) as WebGL2RenderingContext | null)

      const workerInfo = await new Promise<any>((resolveWorker) => {
        const blob = new Blob([`
          self.onmessage = () => {
            try {
              const c = new OffscreenCanvas(64, 64);
              const gl = c.getContext('webgl2', { powerPreference: 'high-performance' });
              if (!gl) { self.postMessage(null); return; }
              const dbg = gl.getExtension('WEBGL_debug_renderer_info');
              self.postMessage({
                renderer: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
                vendor: dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR),
                extColorBufferFloat: Boolean(gl.getExtension('EXT_color_buffer_float')),
                extFloatBlend: Boolean(gl.getExtension('EXT_float_blend')),
              });
            } catch (e) {
              self.postMessage({ error: String(e) });
            }
          };
        `], { type: 'application/javascript' })
        const url = URL.createObjectURL(blob)
        const w = new Worker(url)
        w.onmessage = (ev) => {
          w.terminate()
          URL.revokeObjectURL(url)
          resolveWorker(ev.data)
        }
        w.postMessage('probe')
      })

      return {
        crossOriginIsolated: window.crossOriginIsolated,
        mainHighPerformance: mainHiPerf,
        workerOffscreenHighPerformance: workerInfo,
      }
    })

    console.log(`  GPU Adapter (Main)  : ${adapterProbe.mainHighPerformance?.renderer ?? 'unavailable'} (floatBlend=${adapterProbe.mainHighPerformance?.extFloatBlend})`)
    console.log(`  GPU Adapter (Worker): ${adapterProbe.workerOffscreenHighPerformance?.renderer ?? 'unavailable'}`)

    for (const stl of preparedStls) {
      activeGpuPayloadJson = JSON.stringify({ project: stl.project, items: stl.items })
      const gpuTiming = await page.evaluate(
        async ({ payloadUrl, iterations }) => {
          const payloadResp = await fetch(payloadUrl)
          if (!payloadResp.ok) throw new Error(`Failed to fetch GPU benchmark payload: ${payloadResp.status}`)
          const { project, items } = await payloadResp.json()
          const pcImport = (window as any).__pcImport
          const specBase = ['', 'src', 'engine', 'simulation'].join('/')
          const gpuMesh = await pcImport(`${specBase}/gpuMesh.ts`)
          const replayMod = await pcImport(`${specBase}/replay.ts`)
          const moveTableMod = await pcImport(`${specBase}/moveTable.ts`)

          const canvas = new OffscreenCanvas(128, 128)
          const gl = canvas.getContext('webgl2', { powerPreference: 'high-performance' }) as WebGL2RenderingContext | null
          if (!gl) throw new Error('WebGL2 context unavailable')

          const waitGpuFence = async () => {
            const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0)
            gl.flush()
            if (!sync) return
            let delay = 0
            while (true) {
              const st = gl.clientWaitSync(sync, 0, 0)
              if (st === gl.ALREADY_SIGNALED || st === gl.CONDITION_SATISFIED || st === gl.WAIT_FAILED) {
                gl.deleteSync(sync)
                return
              }
              await new Promise<void>((r) => setTimeout(r, delay))
              delay = delay === 0 ? 1 : Math.min(4, delay * 2)
            }
          }

          const buildMoveTable = () => {
            let count = 0
            for (const it of items) {
              for (const m of it.toolpath.moves) {
                if (replayMod.moveIsMaterialRemoving(m)) count += 1
              }
            }
            const mt = moveTableMod.extendMoveTable(undefined, count)
            for (const it of items) {
              const slot = moveTableMod.moveTableToolSlot(mt, it)
              for (const m of it.toolpath.moves) {
                if (replayMod.moveIsMaterialRemoving(m)) {
                  moveTableMod.appendMoveTableEntry(mt, m, slot)
                }
              }
            }
            return mt
          }

          const tLink0 = performance.now()
          const warmGrid = gpuMesh.gpuTestCreateSimulationGrid(project, { targetLongAxisCells: 1200 })
          const warmMt = buildMoveTable()
          const warmSession = gpuMesh.createGpuReplaySession(gl, warmGrid, {
            moveTable: warmMt,
            recordWinners: true,
            forceSoftwareGpu: true,
          })
          if (!warmSession) throw new Error('createGpuReplaySession returned null')
          warmSession.executeTo(warmMt.count - 1, 1)
          await warmSession.readbackIntoGridAsync(warmGrid, { includeWinners: false, includeCrossings: false })
          const coldFirstSessionMs = performance.now() - tLink0
          warmSession.dispose()

          const moveTableSamples: number[] = []
          const renderOnlySamples: number[] = []
          const readbackTopZSamples: number[] = []

          for (let i = 0; i < iterations; i += 1) {
            const seedGrid = gpuMesh.gpuTestCreateSimulationGrid(project, { targetLongAxisCells: 1200 })
            const t0 = performance.now()
            const mt = buildMoveTable()
            const tMt = performance.now()
            const session = gpuMesh.createGpuReplaySession(gl, seedGrid, {
              moveTable: mt,
              recordWinners: true,
              forceSoftwareGpu: true,
            })
            if (!session) throw new Error('createGpuReplaySession returned null')
            session.executeTo(mt.count - 1, 1)
            await waitGpuFence()
            const tEnd = performance.now()
            session.dispose()
            moveTableSamples.push(tMt - t0)
            renderOnlySamples.push(tEnd - t0)
          }

          let minTopZ = Infinity
          for (let i = 0; i < iterations; i += 1) {
            const seedGrid = gpuMesh.gpuTestCreateSimulationGrid(project, { targetLongAxisCells: 1200 })
            const t0 = performance.now()
            const mt = buildMoveTable()
            const session = gpuMesh.createGpuReplaySession(gl, seedGrid, {
              moveTable: mt,
              recordWinners: true,
              forceSoftwareGpu: true,
            })
            if (!session) throw new Error('createGpuReplaySession returned null')
            session.executeTo(mt.count - 1, 1)
            await session.readbackIntoGridAsync(seedGrid, { includeWinners: false, includeCrossings: false })
            const tEnd = performance.now()
            session.dispose()
            readbackTopZSamples.push(tEnd - t0)
            if (i === iterations - 1) {
              for (let c = 0; c < seedGrid.topZ.length; c += 1) {
                if (seedGrid.topZ[c] < minTopZ) minTopZ = seedGrid.topZ[c]
              }
            }
          }

          gpuMesh.disposeCachedGpuReplayResources?.(gl)
          return {
            coldFirstSessionMs,
            moveTableSamples,
            renderOnlySamples,
            readbackTopZSamples,
            gpuMinTopZ: minTopZ,
          }
        },
        { payloadUrl, iterations: args.iterations },
      )
      activeGpuPayloadJson = '{}'

      const cpuMed = cpuResults[stl.key].cpuReplayMs.median
      const renderStat = summarizeSamples(gpuTiming.renderOnlySamples)
      const readbackStat = summarizeSamples(gpuTiming.readbackTopZSamples)
      const mtStat = summarizeSamples(gpuTiming.moveTableSamples)
      cpuResults[stl.key] = {
        ...cpuResults[stl.key],
        coldFirstSessionMs: round2(gpuTiming.coldFirstSessionMs),
        moveTableMs: mtStat,
        gpuRenderOnlyMs: renderStat,
        gpuReadbackTopZMs: readbackStat,
        renderSpeedupVsLocalCpu: round2(cpuMed / Math.max(0.01, renderStat.median)),
        readbackSpeedupVsLocalCpu: round2(cpuMed / Math.max(0.01, readbackStat.median)),
        gpuMinTopZ: round2(gpuTiming.gpuMinTopZ * 10000) / 10000,
      }
      console.log(
        `     ${stl.key} GPU: Render=${renderStat.median} ms (${cpuResults[stl.key].renderSpeedupVsLocalCpu}x vs CPU) | `
        + `Readback=${readbackStat.median} ms (${cpuResults[stl.key].readbackSpeedupVsLocalCpu}x vs CPU) | MoveTable=${mtStat.median} ms`,
      )
    }

    return {
      mode: 'webgl2-gpu',
      adapterProbe,
      stls: cpuResults,
    }
  } finally {
    await browser.close()
    await new Promise<void>((resolveClose) => payloadServer.close(() => resolveClose()))
    await server.close()
  }
}

async function waitForLanBridgeConnected(bridge: any, timeoutMs = 15_000) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    const snap = bridge.getTelemetrySnapshot()
    const peer = snap[0]
    if (peer?.status === 'connected' && peer.cores >= 1) {
      return peer
    }
    if (peer?.status === 'error') {
      throw new Error(`LAN peer connection failed: ${peer.error ?? 'unknown error'}`)
    }
    await new Promise<void>((r) => setTimeout(r, 50))
  }
  throw new Error(
    `Timed out after ${timeoutMs} ms waiting for LAN peer handshake. Check that lan-worker-daemon.ts is running with --host 0.0.0.0, firewall allows TCP port 48720, and --lan-token matches.`,
  )
}

async function runLanSuite(args: CliArgs, engine: RepoEngineContext) {
  if (!engine.hasLanCluster) {
    throw new Error(`--suite lan requires Stream 05 (src/engine/lanCluster/ not found in ${engine.repoRoot})`)
  }
  if (!args.lanUrl || !args.lanToken) {
    throw new Error('--suite lan requires both --lan-url ws://<peer-ip>:48720 and --lan-token <token>')
  }

  const targetSpec = PRODUCTION_STL_SPECS.find((s) => s.key === args.lanStlName) ?? PRODUCTION_STL_SPECS[2]
  const stlPath = resolveStlPath(args.stlDir, targetSpec.candidates)
  if (!stlPath) {
    throw new Error(`--suite lan requires ${targetSpec.candidates.join(' or ')} inside --stl-dir ${args.stlDir}`)
  }
  const lanStepovers = {
    root: args.rootStepover ?? 0.07,
    rest: args.restStepover ?? 0.08,
  }
  const mesh = loadBinaryOrAsciiStl(stlPath)
  console.log(`\n=== [Suite: Bidirectional LAN Offload on ${targetSpec.key} (${mesh.tris.toLocaleString()} tris)] ===`)
  console.log(`  Remote peer URL: ${args.lanUrl} | Stepovers: opRoot=${round2(lanStepovers.root * 100)}%, opRest=${round2(lanStepovers.rest * 100)}%`)

  const { createLanWorkerRouterBridge } = engine.modules.lanBridgeMod
  const { computeProtocol } = engine.modules
  const { verifyAgainstModel } = engine.modules.simDeviation
  const defaultLocalMax = Math.min(6, Math.max(1, availableParallelism() - 2))
  const workerCounts = [...new Set([...args.localWorkers, defaultLocalMax])].sort((a, b) => a - b)

  const runWorkloadOnce = async (
    bundle: ReturnType<typeof build3OpRestProject>,
    contextKey: string,
    surfaceBatchPool: any,
    simSource: any,
    lanBridge?: any,
  ) => {
    const { project, opRough, opRoot, opRest } = bundle
    const moveCache = new Map<string, readonly any[]>()
    const t0 = performance.now()
    const envRough = await runOneOp(engine, project, opRough, {
      surfaceBatchPool,
      precomputedOperationMoves: moveCache,
      contextKey,
    })
    const t1 = performance.now()
    moveCache.set(opRough.id, envRough.result.moves)

    const envRoot = await runOneOp(engine, project, opRoot, {
      surfaceBatchPool,
      precomputedOperationMoves: moveCache,
      contextKey,
    })
    const t2 = performance.now()
    moveCache.set(opRoot.id, envRoot.result.moves)

    const envRest = await runOneOp(engine, project, opRest, {
      surfaceBatchPool,
      precomputedOperationMoves: moveCache,
      contextKey,
    })
    const t3 = performance.now()

    const items = toReplayItems(engine, project, [
      { op: opRough, result: envRough.result },
      { op: opRoot, result: envRoot.result },
      { op: opRest, result: envRest.result },
    ])
    const tiledOptions: Record<string, unknown> = {
      contextKey,
      ...(simSource ? { workerSource: simSource } : {}),
      ...(lanBridge ? { lanBridge } : {}),
    }
    const ver = await verifyAgainstModel({
      project,
      items,
      detailCells: 1200,
      ...(simSource || lanBridge ? { tiled: tiledOptions } : {}),
    })
    const t4 = performance.now()
    if (ver.status !== 'verified') {
      throw new Error(`Verify returned unexpected status: ${ver.status}`)
    }
    if (!Number.isFinite(ver.summary.gougeCells)) {
      throw new Error(`Verify returned non-finite gougeCells (${ver.summary.gougeCells}) for ${contextKey}`)
    }

    return {
      camTotalMs: t3 - t0,
      roughMs: t1 - t0,
      rootFinishMs: t2 - t1,
      restFinishMs: t3 - t2,
      verifyMs: t4 - t3,
      endToEndMs: t4 - t0,
      moves: {
        rough: envRough.result.moves.length,
        root: envRoot.result.moves.length,
        rest: envRest.result.moves.length,
      },
      verifySummary: {
        ...ver.summary,
        regionsCount: ver.regions.length,
      },
    }
  }

  const configs: Record<string, any> = {}

  for (const w of workerCounts) {
    const localPool = await engine.createLocalSurfacePool(w)
    const simPool = await engine.createSimulationWorkerSource(w)
    if (!localPool || !localPool.getPool) {
      throw new Error('Failed to create local multiplexed surface pool')
    }
    try {
      console.log(`  -> local_${w}w_alone (n=${args.iterations})...`)
      engine.clearAllCaches()
      await runWorkloadOnce(build3OpRestProject(engine, mesh, `l${w}-warmup`, lanStepovers), `l${w}-warmup`, localPool.provider, simPool?.source)

      const cCam: number[] = []
      const cRough: number[] = []
      const cRoot: number[] = []
      const cRest: number[] = []
      const cVer: number[] = []
      const cE2e: number[] = []
      let moves = { rough: 0, root: 0, rest: 0 }
      let verifySummary: any = null

      for (let i = 0; i < args.iterations; i += 1) {
        engine.clearAllCaches()
        const tag = `l${w}-cold-${i}-${Date.now()}`
        const r = await runWorkloadOnce(build3OpRestProject(engine, mesh, tag, lanStepovers), tag, localPool.provider, simPool?.source)
        cCam.push(r.camTotalMs)
        cRough.push(r.roughMs)
        cRoot.push(r.rootFinishMs)
        cRest.push(r.restFinishMs)
        cVer.push(r.verifyMs)
        cE2e.push(r.endToEndMs)
        moves = r.moves
        verifySummary = r.verifySummary
      }

      engine.clearAllCaches()
      const warmTag = `l${w}-warm`
      const warmBundle = build3OpRestProject(engine, mesh, warmTag, lanStepovers)
      await runWorkloadOnce(warmBundle, warmTag, localPool.provider, simPool?.source)

      const wCam: number[] = []
      const wRough: number[] = []
      const wRoot: number[] = []
      const wRest: number[] = []
      const wVer: number[] = []
      const wE2e: number[] = []
      for (let i = 0; i < args.iterations; i += 1) {
        const r = await runWorkloadOnce(warmBundle, warmTag, localPool.provider, simPool?.source)
        wCam.push(r.camTotalMs)
        wRough.push(r.roughMs)
        wRoot.push(r.rootFinishMs)
        wRest.push(r.restFinishMs)
        wVer.push(r.verifyMs)
        wE2e.push(r.endToEndMs)
      }

      configs[`local_${w}w_alone`] = {
        localWorkers: w,
        remoteWorkers: 0,
        moves,
        verifySummary,
        cold: {
          camTotalMs: summarizeSamples(cCam),
          roughMs: summarizeSamples(cRough),
          rootFinishMs: summarizeSamples(cRoot),
          restFinishMs: summarizeSamples(cRest),
          verifyMs: summarizeSamples(cVer),
          endToEndMs: summarizeSamples(cE2e),
        },
        warm: {
          camTotalMs: summarizeSamples(wCam),
          roughMs: summarizeSamples(wRough),
          rootFinishMs: summarizeSamples(wRoot),
          restFinishMs: summarizeSamples(wRest),
          verifyMs: summarizeSamples(wVer),
          endToEndMs: summarizeSamples(wE2e),
        },
      }
      console.log(
        `     local_${w}w_alone -> Cold CAM=${configs[`local_${w}w_alone`].cold.camTotalMs.median} ms (Verify=${configs[`local_${w}w_alone`].cold.verifyMs.median} ms) | `
        + `Warm CAM=${configs[`local_${w}w_alone`].warm.camTotalMs.median} ms (Verify=${configs[`local_${w}w_alone`].warm.verifyMs.median} ms)`,
      )

      const bridge = createLanWorkerRouterBridge()
      try {
        bridge.syncWsEndpoints([
          { id: 'remote-lan', name: 'RemoteLAN', url: args.lanUrl, token: args.lanToken },
        ])
        const connectedPeer = await waitForLanBridgeConnected(bridge)
        console.log(
          `  -> local_${w}w_plus_lan_${connectedPeer.cores}w (remote=${connectedPeer.cores} cores, rtt=${connectedPeer.rttMs} ms, n=${args.iterations})...`,
        )

        const lanSurfaceProvider = bridge.createSurfacePoolProvider(
          (kernel: any) => localPool.getPool!(kernel),
          (kernelId: string) => computeProtocol.getRegisteredComputeKernel(kernelId),
          w,
        )

        engine.clearAllCaches()
        const firstTag = `lan${w}-first-${Date.now()}`
        const firstRun = await runWorkloadOnce(
          build3OpRestProject(engine, mesh, firstTag, lanStepovers),
          firstTag,
          lanSurfaceProvider,
          simPool?.source,
          bridge,
        )
        const firstTelemetry = bridge.getTelemetrySnapshot()

        const assertLanParity = (phase: string, runRes: typeof firstRun) => {
          const baseMoves = configs[`local_${w}w_alone`].moves
          const baseVerify = configs[`local_${w}w_alone`].verifySummary
          if (
            runRes.moves.rough !== baseMoves.rough
            || runRes.moves.root !== baseMoves.root
            || runRes.moves.rest !== baseMoves.rest
          ) {
            throw new Error(
              `LAN CAM move parity mismatch (${phase}): local=${JSON.stringify(baseMoves)} lan=${JSON.stringify(runRes.moves)}`,
            )
          }
          if (
            runRes.verifySummary.gougeCells !== baseVerify.gougeCells
            || runRes.verifySummary.intendedLeftoverCells !== baseVerify.intendedLeftoverCells
            || runRes.verifySummary.unintendedLeftoverCells !== baseVerify.unintendedLeftoverCells
            || runRes.verifySummary.scrapCells !== baseVerify.scrapCells
            || runRes.verifySummary.regionsCount !== baseVerify.regionsCount
          ) {
            throw new Error(
              `LAN Verify parity mismatch (${phase}): local=${JSON.stringify(baseVerify)} lan=${JSON.stringify(runRes.verifySummary)}`,
            )
          }
        }
        assertLanParity(`local_${w}w_plus_lan-first`, firstRun)

        const lcCam: number[] = []
        const lcRough: number[] = []
        const lcRoot: number[] = []
        const lcRest: number[] = []
        const lcVer: number[] = []
        const lcE2e: number[] = []
        for (let i = 0; i < args.iterations; i += 1) {
          engine.clearAllCaches()
          bridge.resetInstalledContexts()
          const tag = `lan${w}-cold-${i}-${Date.now()}`
          const r = await runWorkloadOnce(
            build3OpRestProject(engine, mesh, tag, lanStepovers),
            tag,
            lanSurfaceProvider,
            simPool?.source,
            bridge,
          )
          assertLanParity(`local_${w}w_plus_lan-cold-${i}`, r)
          lcCam.push(r.camTotalMs)
          lcRough.push(r.roughMs)
          lcRoot.push(r.rootFinishMs)
          lcRest.push(r.restFinishMs)
          lcVer.push(r.verifyMs)
          lcE2e.push(r.endToEndMs)
        }
        const coldTelemetry = bridge.getTelemetrySnapshot()

        engine.clearAllCaches()
        bridge.resetInstalledContexts()
        const lanWarmTag = `lan${w}-warm`
        const lanWarmBundle = build3OpRestProject(engine, mesh, lanWarmTag, lanStepovers)
        const lanWarmSeed = await runWorkloadOnce(lanWarmBundle, lanWarmTag, lanSurfaceProvider, simPool?.source, bridge)
        assertLanParity(`local_${w}w_plus_lan-warm-seed`, lanWarmSeed)

        const lwCam: number[] = []
        const lwRough: number[] = []
        const lwRoot: number[] = []
        const lwRest: number[] = []
        const lwVer: number[] = []
        const lwE2e: number[] = []
        for (let i = 0; i < args.iterations; i += 1) {
          const r = await runWorkloadOnce(lanWarmBundle, lanWarmTag, lanSurfaceProvider, simPool?.source, bridge)
          assertLanParity(`local_${w}w_plus_lan-warm-${i}`, r)
          lwCam.push(r.camTotalMs)
          lwRough.push(r.roughMs)
          lwRoot.push(r.rootFinishMs)
          lwRest.push(r.restFinishMs)
          lwVer.push(r.verifyMs)
          lwE2e.push(r.endToEndMs)
        }
        const warmTelemetry = bridge.getTelemetrySnapshot()

        const cfgKey = `local_${w}w_plus_lan_${connectedPeer.cores}w`
        configs[cfgKey] = {
          localWorkers: w,
          remoteWorkers: connectedPeer.cores,
          moves: firstRun.moves,
          verifySummary: firstRun.verifySummary,
          firstPutBlobPassMs: {
            camTotalMs: round2(firstRun.camTotalMs),
            roughMs: round2(firstRun.roughMs),
            rootFinishMs: round2(firstRun.rootFinishMs),
            restFinishMs: round2(firstRun.restFinishMs),
            verifyMs: round2(firstRun.verifyMs),
            endToEndMs: round2(firstRun.endToEndMs),
            telemetry: firstTelemetry,
          },
          coldTelemetry,
          warmTelemetry,
          cold: {
            camTotalMs: summarizeSamples(lcCam),
            roughMs: summarizeSamples(lcRough),
            rootFinishMs: summarizeSamples(lcRoot),
            restFinishMs: summarizeSamples(lcRest),
            verifyMs: summarizeSamples(lcVer),
            endToEndMs: summarizeSamples(lcE2e),
          },
          warm: {
            camTotalMs: summarizeSamples(lwCam),
            roughMs: summarizeSamples(lwRough),
            rootFinishMs: summarizeSamples(lwRoot),
            restFinishMs: summarizeSamples(lwRest),
            verifyMs: summarizeSamples(lwVer),
            endToEndMs: summarizeSamples(lwE2e),
          },
        }
        const soloWarm = configs[`local_${w}w_alone`].warm.camTotalMs.median
        const lanWarm = configs[cfgKey].warm.camTotalMs.median
        const hits = warmTelemetry[0]?.meshBlobHits ?? 0
        const savedMb = round2((warmTelemetry[0]?.meshBytesSaved ?? 0) / (1024 * 1024))
        console.log(
          `     ${cfgKey} -> First=${round2(firstRun.camTotalMs)} ms | Cold=${configs[cfgKey].cold.camTotalMs.median} ms | `
          + `Warm=${lanWarm} ms (${round2(soloWarm / Math.max(1, lanWarm))}x vs local_${w}w_alone; HAVE_BLOB hits=${hits}, saved=${savedMb} MiB)`,
        )
      } finally {
        bridge.dispose()
      }
    } finally {
      await localPool?.dispose()
      await simPool?.dispose()
    }
  }

  return {
    workload: `${targetSpec.key} (${mesh.tris} tris, 3-op rest [root=${round2(lanStepovers.root * 100)}%, rest=${round2(lanStepovers.rest * 100)}%] + CPU Verify D1200)`,
    remoteUrl: args.lanUrl,
    stepovers: lanStepovers,
    configs,
  }
}

function printComparisonTable(baselineJson: any, currentReport: any): void {
  const baseCam = baselineJson?.cam
  const curCam = currentReport?.cam
  if (!baseCam || !curCam) return

  console.log(`\n=== Speedup Table: ${currentReport.label} vs. ${baselineJson.label} ===`)
  console.log('| Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |')
  console.log('| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |')
  const cols: number[][] = [[], [], [], [], [], [], [], []]
  for (const key of Object.keys(curCam)) {
    const b = baseCam[key]
    const c = curCam[key]
    if (!b || !c) continue
    const ratios = [
      b.cold.totalMs.median / c.cold.totalMs.median,
      b.warm.totalMs.median / c.warm.totalMs.median,
      b.cold.roughMs.median / c.cold.roughMs.median,
      b.warm.roughMs.median / c.warm.roughMs.median,
      b.cold.rootFinishMs.median / c.cold.rootFinishMs.median,
      b.warm.rootFinishMs.median / c.warm.rootFinishMs.median,
      b.cold.restFinishMs.median / c.cold.restFinishMs.median,
      b.warm.restFinishMs.median / c.warm.restFinishMs.median,
    ]
    ratios.forEach((v, idx) => cols[idx].push(v))
    console.log(`| \`${key}\` | ${ratios.map((v) => `\`${v.toFixed(2)}x\``).join(' | ')} |`)
  }
  if (cols[0].length > 0) {
    const avg = cols.map((arr) => arr.reduce((a, b) => a + b, 0) / arr.length)
    console.log(`| **Equal-Weighted Avg** | ${avg.map((v) => `**\`${v.toFixed(2)}x\`**`).join(' | ')} |`)
  }
}

async function main(): Promise<void> {
  const args = parseCliArgs(process.argv.slice(2))
  if (args.printLanIps) {
    printLanQuickstart()
    return
  }

  const host = collectHostMetadata()
  const engine = await loadRepoEngine(args.repoRoot)
  console.log(`Host   : ${host.hostname} (${host.cpuModel}, ${host.logicalCores} cores, ${host.totalMemGiB} GiB RAM)`)
  console.log(`Target : ${engine.repoRoot} (label=${args.label}, meshSimdTier=${engine.meshSimdTier}, clipper2Wasm=${engine.clipper2WasmReady}, pool=${engine.hasComputePool}, gpuReplay=${engine.hasGpuReplay}, lan=${engine.hasLanCluster})`)

  const report: Record<string, any> = {
    label: args.label,
    repoRoot: engine.repoRoot,
    iterations: args.iterations,
    host,
    capabilities: {
      isV2: engine.isV2,
      meshSimdTier: engine.meshSimdTier,
      clipper2WasmReady: engine.clipper2WasmReady,
      hasComputePool: engine.hasComputePool,
      hasSnapshotMoveCache: engine.hasSnapshotMoveCache,
      hasTiledSim: engine.hasTiledSim,
      hasGpuReplay: engine.hasGpuReplay,
      hasLanCluster: engine.hasLanCluster,
    },
  }

  if (args.suites.has('cam')) {
    report.cam = await runCamSuite(args, engine)
  }
  if (args.suites.has('matrix')) {
    report.matrix = await runMatrixSuite(args, engine)
  }
  if (args.suites.has('gpu')) {
    report.gpu = await runGpuSuite(args, engine)
  }
  if (args.suites.has('lan')) {
    report.lan = await runLanSuite(args, engine)
  }

  if (args.comparePath && existsSync(args.comparePath)) {
    const baseJson = JSON.parse(readFileSync(args.comparePath, 'utf8'))
    printComparisonTable(baseJson, report)
  }

  if (args.outPath) {
    mkdirSync(dirname(args.outPath), { recursive: true })
    writeFileSync(args.outPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8')
    console.log(`\nWrote benchmark report -> ${args.outPath}`)
  }
}

main()
  .then(() => {
    process.exit(0)
  })
  .catch((err) => {
    console.error(err instanceof Error ? (err.stack ?? err.message) : String(err))
    process.exit(1)
  })
