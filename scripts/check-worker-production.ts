/**
 * Production worker startup, from the built artifact (issue #675, slice 4).
 *
 * The e2e suite runs against the Vite dev server or the `--mode e2e` bundle,
 * both of which keep the `__pcTest` seeding seam (`__PC_TEST_SEAM__`, #1357);
 * a release build drops it. That leaves the release artifact unexercised
 * exactly where workers are most fragile:
 * bundling, chunk naming, and whether `new URL(..., import.meta.url)` still
 * resolves once the app is served from a hashed asset directory under a
 * non-root path.
 *
 * So this checks the built output instead, and deliberately does not rely on
 * any DEV-only hook:
 *
 *  1. `dist/` contains exactly one `toolpath.worker-*.js` chunk and one
 *     `rotaryAngle.worker-*.js` chunk (#1115 p-d3);
 *  2. the app boots from a **nested** static path with no console errors,
 *     which is what `base: './'` exists for and what a packaged desktop build
 *     and static hosting both do;
 *  3. a module worker constructed from each chunk completes its own handshake —
 *     the workers really start, in the real bundle;
 *  4. the angle worker accepts the transferred `MessagePort` the coordinator
 *     gives it and answers the protocol on it. That is the shape the packaged
 *     app depends on: the same chunk URL resolution, and no main-thread proxy.
 *     It is not Tauri itself; the nested path stands in for the asset protocol
 *     because both resolve the chunk relative to the app's base.
 *
 * Usage: npm run check:worker-production   (requires `vite build` to have run)
 */

import { createServer } from 'node:http'
import { readFileSync, readdirSync, existsSync } from 'node:fs'
import { extname, join, normalize } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from '@playwright/test'

const ROOT = fileURLToPath(new URL('..', import.meta.url))
const DIST = join(ROOT, 'dist')
/** Served under a nested path on purpose: root-relative asset URLs would 404 here. */
const BASE_PATH = '/deep/nested/app'

/**
 * Requests that are expected to 404 against a locally built `dist/`, with the
 * reason. `version.json` is written by the deploy workflow, not the build, and
 * `src/utils/version.ts` already treats its absence as "unknown version" — so
 * its 404 here says the deploy step has not run, not that anything is wrong.
 *
 * Narrowly listed rather than filtered by pattern: the point of this check is
 * that nothing *else* fails to load.
 */
const EXPECTED_ABSENT = ['version.json']
/** External optional analytics script (`src/utils/analytics.ts`); may be blocked in offline/sandboxed runs. */
const OPTIONAL_EXTERNAL_URLS = new Set(['https://gc.zgo.at/count.js'])

const TYPES: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
}

let passed = 0
let failed = 0

function check(name: string, condition: boolean, detail: string): void {
  if (condition) {
    passed += 1
    console.log(`   ✓ ${name}`)
    return
  }
  failed += 1
  console.log(`   ✗ ${name}: ${detail}`)
}

async function main(): Promise<void> {
  console.log('\nProduction worker startup')

  if (!existsSync(DIST)) {
    console.error('check-worker-production: dist/ is missing — run `npx vite build` first')
    process.exit(1)
  }

  const assets = readdirSync(join(DIST, 'assets'))
  const workerChunks = assets.filter((name) => /^toolpath\.worker-.*\.js$/.test(name))
  check(
    `the build emits exactly one worker chunk (${workerChunks.join(', ') || 'none'})`,
    workerChunks.length === 1,
    `expected 1, found ${workerChunks.length}`,
  )
  const angleChunks = assets.filter((name) => /^rotaryAngle\.worker-.*\.js$/.test(name))
  check(
    `the build emits exactly one angle worker chunk (${angleChunks.join(', ') || 'none'})`,
    angleChunks.length === 1,
    `expected 1, found ${angleChunks.length}`,
  )
  const subChunks = assets.filter((name) => /^computeSub\.worker-.*\.js$/.test(name))
  check(
    `the build emits exactly one compute sub-worker chunk (${subChunks.join(', ') || 'none'})`,
    subChunks.length === 1,
    `expected 1, found ${subChunks.length}`,
  )
  const simSubChunks = assets.filter((name) => /^simulationSub\.worker-.*\.js$/.test(name))
  check(
    `the build emits exactly one simulation sub-worker chunk (${simSubChunks.join(', ') || 'none'})`,
    simSubChunks.length === 1,
    `expected 1, found ${simSubChunks.length}`,
  )
  const wasmChunks = assets.filter((name) => /^clipper2_kernel-.*\.wasm$/.test(name))
  check(
    `the build emits exactly one WASM kernel chunk (${wasmChunks.join(', ') || 'none'})`,
    wasmChunks.length === 1,
    `expected 1, found ${wasmChunks.length}`,
  )
  const meshSimdChunks = assets.filter((name) => /^mesh_kernel_simd128-.*\.wasm$/.test(name))
  check(
    `the build emits exactly one mesh_kernel_simd128 WASM chunk (${meshSimdChunks.join(', ') || 'none'})`,
    meshSimdChunks.length === 1,
    `expected 1, found ${meshSimdChunks.length}`,
  )
  const meshRelaxedChunks = assets.filter((name) => /^mesh_kernel_relaxed-.*\.wasm$/.test(name))
  check(
    `the build emits exactly one mesh_kernel_relaxed WASM chunk (${meshRelaxedChunks.join(', ') || 'none'})`,
    meshRelaxedChunks.length === 1,
    `expected 1, found ${meshRelaxedChunks.length}`,
  )
  if (
    workerChunks.length !== 1
    || angleChunks.length !== 1
    || subChunks.length !== 1
    || simSubChunks.length !== 1
    || wasmChunks.length !== 1
    || meshSimdChunks.length !== 1
    || meshRelaxedChunks.length !== 1
  ) {
    console.log(`\n${passed} passed, ${failed} failed`)
    process.exit(1)
  }

  const server = createServer((request, response) => {
    const url = (request.url ?? '/').split('?')[0]
    if (!url.startsWith(BASE_PATH)) {
      response.writeHead(404).end('not found')
      return
    }
    const relative = url.slice(BASE_PATH.length) || '/'
    const target = join(DIST, normalize(relative === '/' ? '/index.html' : relative))
    if (!target.startsWith(DIST) || !existsSync(target)) {
      response.writeHead(404).end('not found')
      return
    }
    response.writeHead(200, { 'content-type': TYPES[extname(target)] ?? 'application/octet-stream' })
    response.end(readFileSync(target))
  })

  await new Promise<void>((resolve) => { server.listen(0, '127.0.0.1', resolve) })
  const address = server.address()
  const port = typeof address === 'object' && address ? address.port : 0
  const origin = `http://127.0.0.1:${port}${BASE_PATH}/`

  const browser = await chromium.launch()
  try {
    const page = await browser.newPage()
    const consoleErrors: string[] = []
    const failedRequests: string[] = []
    const workerUrls: string[] = []
    const expected = (url: string): boolean => (
      EXPECTED_ABSENT.some((name) => url.endsWith(name)) || OPTIONAL_EXTERNAL_URLS.has(url)
    )
    page.on('console', (message) => {
      if (message.type() !== 'error') return
      // A resource-load failure names the file in `location`, not in the
      // message text ("Failed to load resource: …"), so the deploy-time file
      // has to be recognised by URL or it looks like a real error.
      const source = message.location().url
      if (expected(source) || EXPECTED_ABSENT.some((name) => message.text().includes(name))) return
      consoleErrors.push(`${message.text().slice(0, 160)}${source ? ` (${source.split('/').pop()})` : ''}`)
    })
    page.on('pageerror', (error) => consoleErrors.push(`pageerror: ${error.message.slice(0, 200)}`))
    page.on('requestfailed', (request) => {
      if (!expected(request.url())) failedRequests.push(`${request.url().split('/').pop()}: ${request.failure()?.errorText ?? ''}`)
    })
    page.on('response', (response) => {
      if (response.status() >= 400 && !expected(response.url())) {
        failedRequests.push(`${response.url().split('/').pop()}: HTTP ${response.status()}`)
      }
    })
    page.on('worker', (worker) => workerUrls.push(worker.url()))

    await page.goto(origin, { waitUntil: 'networkidle' })

    check(
      'the app boots from a nested static path with no console errors',
      consoleErrors.length === 0,
      consoleErrors.join(' | '),
    )
    check(
      'no asset failed to load under the nested path',
      failedRequests.length === 0,
      failedRequests.join(' | '),
    )
    check(
      'the application actually rendered',
      await page.locator('canvas').count() > 0,
      'no canvas found — the app did not mount',
    )

    // Construct the built worker exactly as the app does, and wait for the
    // handshake it posts at module scope. This is the assertion the dev-server
    // e2e cannot make: it is the production chunk that has to start.
    const handshake = await page.evaluate(async (workerFile: string) => {
      return await new Promise<{ ok: boolean; detail: string }>((resolve) => {
        let worker: Worker
        try {
          worker = new Worker(new URL(`./assets/${workerFile}`, location.href), { type: 'module' })
        } catch (error) {
          resolve({ ok: false, detail: `construction threw: ${String(error)}` })
          return
        }
        const timer = setTimeout(() => resolve({ ok: false, detail: 'no ready message within 20s' }), 20_000)
        worker.onerror = (event) => {
          clearTimeout(timer)
          resolve({ ok: false, detail: `worker error: ${(event as ErrorEvent).message ?? 'unknown'}` })
        }
        worker.onmessage = (event: MessageEvent<unknown>) => {
          const data = event.data as { kind?: string; protocolVersion?: number }
          if (data && data.kind === 'ready') {
            clearTimeout(timer)
            worker.terminate()
            resolve({ ok: true, detail: `protocol v${String(data.protocolVersion)}` })
          }
        }
      })
    }, workerChunks[0])

    check(
      `the production worker chunk starts and completes its handshake (${handshake.detail})`,
      handshake.ok,
      handshake.detail,
    )

    // The angle worker (#1115 p-d3): ready handshake, then the coordinator's
    // port. The install is deliberately sent with a wrong protocol version:
    // the point is that the worker loaded, accepted the port and answered the
    // protocol on it — not that any geometry sampled.
    const angleHandshake = await page.evaluate(async (workerFile: string) => {
      // No named function expressions here: this script runs through `tsx`,
      // whose esbuild transform injects `__name(...)` helpers that do not exist
      // in the page, and Playwright serialises the function source verbatim.
      return await new Promise<{ ok: boolean; detail: string }>((settle) => {
        let worker: Worker
        try {
          worker = new Worker(new URL(`./assets/${workerFile}`, location.href), { type: 'module' })
        } catch (error) {
          settle({ ok: false, detail: `construction threw: ${String(error)}` })
          return
        }
        const timer = setTimeout(() => settle({ ok: false, detail: 'no reply within 20s' }), 20_000)
        worker.onerror = (event) => {
          clearTimeout(timer)
          worker.terminate()
          settle({ ok: false, detail: `worker error: ${(event as ErrorEvent).message ?? 'unknown'}` })
        }
        worker.onmessage = (event: MessageEvent<unknown>) => {
          const data = event.data as { kind?: string; protocolVersion?: number }
          if (!data || data.kind !== 'ready') return
          const channel = new MessageChannel()
          channel.port1.onmessage = (message: MessageEvent<unknown>) => {
            const reply = message.data as { kind?: string; phase?: string; message?: string }
            clearTimeout(timer)
            worker.terminate()
            if (reply.kind !== 'error' || reply.phase !== 'install') {
              settle({ ok: false, detail: `unexpected reply: ${JSON.stringify(reply).slice(0, 160)}` })
              return
            }
            settle({
              ok: true,
              detail: `protocol v${String(data.protocolVersion)} refused an install: ${String(reply.message).slice(0, 80)}`,
            })
          }
          channel.port1.start()
          worker.postMessage({ kind: 'attach', port: channel.port2 }, [channel.port2])
          channel.port1.postMessage({
            kind: 'install',
            protocolVersion: -1,
            epoch: 1,
            setup: { mode: 'around', requestedCellSize: 0.1, along: [], plan: {}, tool: {}, stock: {} },
          })
        }
      })
    }, angleChunks[0])

    check(
      `the production angle worker chunk starts and answers on its coordinator port (${angleHandshake.detail})`,
      angleHandshake.ok,
      angleHandshake.detail,
    )

    // The compute sub-worker: ready handshake + echo install + batch round-trip.
    const subHandshake = await page.evaluate(async (workerFile: string) => {
      return await new Promise<{ ok: boolean; detail: string }>((settle) => {
        let worker: Worker
        try {
          worker = new Worker(new URL(`./assets/${workerFile}`, location.href), { type: 'module' })
        } catch (error) {
          settle({ ok: false, detail: `construction threw: ${String(error)}` })
          return
        }
        const timer = setTimeout(() => {
          worker.terminate()
          settle({ ok: false, detail: 'no reply within 20s' })
        }, 20_000)
        let protoVersion = 0
        worker.onerror = (event) => {
          clearTimeout(timer)
          worker.terminate()
          settle({ ok: false, detail: `worker error: ${(event as ErrorEvent).message ?? 'unknown'}` })
        }
        worker.onmessage = (event: MessageEvent<unknown>) => {
          const reply = event.data as {
            kind?: string
            protocolVersion?: number
            results?: Array<{ jobIndex?: number; payload?: unknown }>
            phase?: string
            message?: string
          }
          if (!reply || typeof reply.kind !== 'string') return
          if (reply.kind === 'ready') {
            protoVersion = Number(reply.protocolVersion ?? 0)
            worker.postMessage({
              kind: 'install',
              kernelId: 'compute-pool:echo',
              protocolVersion: protoVersion,
              epoch: 1,
              setup: null,
            })
            return
          }
          if (reply.kind === 'installed') {
            worker.postMessage({
              kind: 'batch',
              epoch: 1,
              batchId: 1,
              jobs: [{ jobIndex: 0, payload: 'ping' }],
            })
            return
          }
          if (reply.kind === 'result') {
            clearTimeout(timer)
            worker.postMessage({ kind: 'dispose' })
            worker.terminate()
            const first = reply.results?.[0]
            if (first && first.jobIndex === 0 && first.payload === 'ping') {
              settle({ ok: true, detail: `protocol v${String(protoVersion)}` })
            } else {
              settle({ ok: false, detail: `unexpected result: ${JSON.stringify(reply).slice(0, 160)}` })
            }
            return
          }
          if (reply.kind === 'error') {
            clearTimeout(timer)
            worker.terminate()
            settle({ ok: false, detail: `error (${String(reply.phase)}): ${String(reply.message).slice(0, 120)}` })
          }
        }
      })
    }, subChunks[0])

    check(
      `the production compute sub-worker chunk starts and completes install/batch (${subHandshake.detail})`,
      subHandshake.ok,
      subHandshake.detail,
    )

    // The simulation sub-worker: ready handshake + simulation:replayStrip install/batch round-trip.
    const simSubHandshake = await page.evaluate(async (workerFile: string) => {
      return await new Promise<{ ok: boolean; detail: string }>((settle) => {
        let worker: Worker
        try {
          worker = new Worker(new URL(`./assets/${workerFile}`, location.href), { type: 'module' })
        } catch (error) {
          settle({ ok: false, detail: `construction threw: ${String(error)}` })
          return
        }
        const timer = setTimeout(() => {
          worker.terminate()
          settle({ ok: false, detail: 'no reply within 20s' })
        }, 20_000)
        let protoVersion = 0
        worker.onerror = (event) => {
          clearTimeout(timer)
          worker.terminate()
          settle({ ok: false, detail: `worker error: ${(event as ErrorEvent).message ?? 'unknown'}` })
        }
        worker.onmessage = (event: MessageEvent<unknown>) => {
          const reply = event.data as {
            kind?: string
            protocolVersion?: number
            results?: Array<{ jobIndex?: number; payload?: { interiorTopZ?: Float32Array } }>
            phase?: string
            message?: string
          }
          if (!reply || typeof reply.kind !== 'string') return
          if (reply.kind === 'ready') {
            protoVersion = Number(reply.protocolVersion ?? 0)
            const coords = new Float64Array([1, 1, 5, 3, 1, 5])
            const toolSlots = new Uint16Array([0])
            const winnerIndices = new Int32Array([-1])
            worker.postMessage({
              kind: 'install',
              kernelId: 'simulation:replayStrip',
              protocolVersion: protoVersion,
              epoch: 1,
              setup: {
                gridSpec: {
                  originX: 0,
                  originY: 0,
                  cellSize: 1,
                  cols: 4,
                  rows: 4,
                  stockBottomZ: 0,
                  stockTopZ: 10,
                },
                hasEdgeCrossings: false,
                hasWinners: false,
                hasAttribution: false,
                coords,
                toolSlots,
                winnerIndices,
                tools: [{ toolType: 'flat_endmill', toolRadius: 1, vBitAngle: null, moveTableSlot: -1 }],
              },
            }, [coords.buffer, toolSlots.buffer, winnerIndices.buffer])
            return
          }
          if (reply.kind === 'installed') {
            const moveIndices = new Uint32Array([0])
            worker.postMessage({
              kind: 'batch',
              epoch: 1,
              batchId: 1,
              jobs: [{
                jobIndex: 0,
                payload: {
                  stripIndex: 0,
                  intColStart: 0,
                  intColEnd: 3,
                  intRowStart: 0,
                  intRowEnd: 3,
                  winColStart: 0,
                  winColEnd: 3,
                  winRowStart: 0,
                  winRowEnd: 3,
                  moveIndices,
                },
              }],
            }, [moveIndices.buffer])
            return
          }
          if (reply.kind === 'result') {
            clearTimeout(timer)
            worker.postMessage({ kind: 'dispose' })
            worker.terminate()
            const topZ = reply.results?.[0]?.payload?.interiorTopZ
            if (topZ instanceof Float32Array && topZ.length === 16 && topZ[5] === 5 && topZ[15] === 10) {
              settle({ ok: true, detail: `protocol v${String(protoVersion)}` })
            } else {
              settle({ ok: false, detail: `unexpected simulation result` })
            }
            return
          }
          if (reply.kind === 'error') {
            clearTimeout(timer)
            worker.terminate()
            settle({ ok: false, detail: `error (${String(reply.phase)}): ${String(reply.message).slice(0, 120)}` })
          }
        }
      })
    }, simSubChunks[0])

    check(
      `the production simulation sub-worker chunk starts and completes install/batch (${simSubHandshake.detail})`,
      simSubHandshake.ok,
      simSubHandshake.detail,
    )

    // Nested spawn from inside `toolpath.worker-*.js` under `/deep/nested/app/`:
    // verifies `new URL('./computeSub.worker.ts', import.meta.url)` resolves cleanly
    // from the hashed worker chunk directory with zero 404s.
    const nestedProbe = await page.evaluate(async (workerFile: string) => {
      return await new Promise<{ ok: boolean; detail: string }>((settle) => {
        let worker: Worker
        try {
          worker = new Worker(new URL(`./assets/${workerFile}`, location.href), { type: 'module' })
        } catch (error) {
          settle({ ok: false, detail: `construction threw: ${String(error)}` })
          return
        }
        const timer = setTimeout(() => {
          worker.terminate()
          settle({ ok: false, detail: 'nested sub-worker probe timed out within 20s' })
        }, 20_000)
        worker.onerror = (event) => {
          clearTimeout(timer)
          worker.terminate()
          settle({ ok: false, detail: `worker error: ${(event as ErrorEvent).message ?? 'unknown'}` })
        }
        worker.onmessage = (event: MessageEvent<unknown>) => {
          const msg = event.data as { kind?: string; ok?: boolean; detail?: string }
          if (!msg || typeof msg.kind !== 'string') return
          if (msg.kind === 'ready') {
            worker.postMessage({ kind: 'probeNestedWorker' })
            return
          }
          if (msg.kind === 'nestedWorkerProbe') {
            clearTimeout(timer)
            worker.terminate()
            settle({ ok: Boolean(msg.ok), detail: String(msg.detail ?? '') })
          }
        }
      })
    }, workerChunks[0])

    check(
      `toolpath.worker spawns nested computeSub.worker under nested path (${nestedProbe.detail})`,
      nestedProbe.ok,
      nestedProbe.detail,
    )

    const wasmProbe = await page.evaluate(async (wasmFile: string) => {
      const url = new URL(`./assets/${wasmFile}`, location.href)
      const response = await fetch(url)
      const contentType = response.headers.get('content-type') ?? ''
      const bytes = new Uint8Array(await response.arrayBuffer())
      const valid = WebAssembly.validate(bytes)
      let instantiated = false
      if (valid) {
        const compiled = await WebAssembly.instantiate(bytes, {})
        instantiated = typeof compiled.instance.exports.wasm_boolean_i32 === 'function'
      }
      return {
        status: response.status,
        contentType,
        byteLength: bytes.byteLength,
        valid,
        instantiated,
      }
    }, wasmChunks[0])

    check(
      `clipper2_kernel.wasm loads under nested path with 200 application/wasm (${wasmProbe.byteLength} bytes)`,
      wasmProbe.status === 200
        && wasmProbe.contentType.includes('application/wasm')
        && wasmProbe.valid
        && wasmProbe.instantiated,
      JSON.stringify(wasmProbe),
    )

    for (const [label, wasmFile] of [
      ['mesh_kernel_simd128.wasm', meshSimdChunks[0]],
      ['mesh_kernel_relaxed.wasm', meshRelaxedChunks[0]],
    ] as const) {
      const meshWasmProbe = await page.evaluate(async (fileName: string) => {
        const url = new URL(`./assets/${fileName}`, location.href)
        const response = await fetch(url)
        const contentType = response.headers.get('content-type') ?? ''
        const bytes = new Uint8Array(await response.arrayBuffer())
        const valid = WebAssembly.validate(bytes)
        let instantiated = false
        if (valid) {
          const compiled = await WebAssembly.instantiate(bytes, {})
          instantiated = typeof compiled.instance.exports.wasm_slice_mesh_batch === 'function'
            && typeof compiled.instance.exports.wasm_support_query_batch === 'function'
        }
        return {
          status: response.status,
          contentType,
          byteLength: bytes.byteLength,
          valid,
          instantiated,
        }
      }, wasmFile)

      check(
        `${label} loads under nested path with 200 application/wasm (${meshWasmProbe.byteLength} bytes)`,
        meshWasmProbe.status === 200
          && meshWasmProbe.contentType.includes('application/wasm')
          && meshWasmProbe.valid
          && meshWasmProbe.instantiated,
        JSON.stringify(meshWasmProbe),
      )
    }

    check(
      'no nested worker request failed or returned 4xx/5xx under the nested path',
      failedRequests.length === 0 && consoleErrors.length === 0,
      [...failedRequests, ...consoleErrors].join(' | '),
    )
  } finally {
    await browser.close()
    await new Promise<void>((resolve) => { server.close(() => resolve()) })
  }

  console.log(`\n${passed} passed, ${failed} failed`)
  if (failed > 0) process.exit(1)
}

void main()
