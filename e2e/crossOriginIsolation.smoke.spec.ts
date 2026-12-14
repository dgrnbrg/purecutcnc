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
 * Progressive Cross-Origin Isolation E2E smoke (Plan F, WS-10C).
 *
 * Verifies:
 * 1. Standalone dev/preview server emits COOP/COEP headers so
 *    `window.crossOriginIsolated === true`, `SharedArrayBuffer` and `Atomics`
 *    are active, and WebGL2 `uploadHeightfieldRegion` safely copies dirty
 *    rectangles out of a `SharedArrayBuffer` into a non-shared staging buffer
 *    without throwing `texSubImage2D` `TypeError` (zero console/COEP errors).
 * 2. When `COOP`/`COEP` headers are absent (e.g. iframe / un-isolated static
 *    host), the app still boots and runs WebGL2 heightfield uploads cleanly in
 *    non-isolated fallback mode with zero console errors.
 */

import { createServer, request as httpRequest } from 'node:http'
import { connect as netConnect } from 'node:net'
import { test as baseTest, expect } from './fixtures'

const test = baseTest.extend({
  page: async ({ page }, provide) => {
    await page.route('https://gc.zgo.at/**', (route) =>
      route.fulfill({ status: 204, contentType: 'application/javascript', body: '' }),
    )
    await provide(page)
  },
})

async function startUnisolatedProxy(upstreamOrigin: string): Promise<{
  readonly url: string
  close: () => Promise<void>
}> {
  const target = new URL(upstreamOrigin)
  const targetHost = target.hostname
  const targetPort = Number(target.port) || 80

  const server = createServer((req, res) => {
    const proxyReq = httpRequest(
      {
        hostname: targetHost,
        port: targetPort,
        path: req.url,
        method: req.method,
        headers: {
          ...req.headers,
          host: `${targetHost}:${targetPort}`,
        },
      },
      (proxyRes) => {
        const headers = { ...proxyRes.headers }
        delete headers['cross-origin-opener-policy']
        delete headers['cross-origin-embedder-policy']
        res.writeHead(proxyRes.statusCode ?? 200, headers)
        proxyRes.pipe(res)
      },
    )
    proxyReq.on('error', (err) => {
      if (!res.headersSent) res.writeHead(502)
      res.end(err.message)
    })
    req.pipe(proxyReq)
  })

  const openSockets = new Set<import('node:net').Socket>()

  server.on('upgrade', (req, clientSocket, head) => {
    const netSocket = clientSocket as import('node:net').Socket
    openSockets.add(netSocket)
    const upstreamSocket = netConnect(targetPort, targetHost, () => {
      const headerLines = [`${req.method} ${req.url} HTTP/${req.httpVersion}`]
      for (let i = 0; i < req.rawHeaders.length; i += 2) {
        const key = req.rawHeaders[i]
        const val = key.toLowerCase() === 'host' ? `${targetHost}:${targetPort}` : req.rawHeaders[i + 1]
        headerLines.push(`${key}: ${val}`)
      }
      upstreamSocket.write(`${headerLines.join('\r\n')}\r\n\r\n`)
      if (head.length > 0) upstreamSocket.write(head)
      upstreamSocket.pipe(clientSocket)
      clientSocket.pipe(upstreamSocket)
    })
    openSockets.add(upstreamSocket)
    const cleanup = (): void => {
      openSockets.delete(netSocket)
      openSockets.delete(upstreamSocket)
    }
    upstreamSocket.on('close', cleanup)
    netSocket.on('close', cleanup)
    upstreamSocket.on('error', () => clientSocket.destroy())
    clientSocket.on('error', () => upstreamSocket.destroy())
  })

  await new Promise<void>((resolve) => {
    server.listen(0, '127.0.0.1', resolve)
  })
  const addr = server.address()
  const port = typeof addr === 'object' && addr ? addr.port : 0
  return {
    url: `http://127.0.0.1:${port}`,
    close: () => new Promise<void>((resolve) => {
      for (const s of openSockets) s.destroy()
      openSockets.clear()
      server.closeAllConnections()
      server.close(() => resolve())
    }),
  }
}

test.describe('Cross-origin isolation & SharedArrayBuffer WebGL2 staging', () => {
  test('isolated server exposes SharedArrayBuffer and stages WebGL2 texSubImage2D safely', async ({ app }) => {
    const result = await app.page.evaluate(async () => {
      type ImportFn = <T>(path: string) => Promise<T>
      const pcImport = (window as unknown as { __pcImport: ImportFn }).__pcImport

      const THREE = await pcImport<typeof import('three')>('three')
      const gpuMesh = await pcImport<typeof import('../src/engine/simulation/gpuMesh')>('/src/engine/simulation/gpuMesh.ts')

      const isolated = window.crossOriginIsolated
      const hasSab = typeof SharedArrayBuffer !== 'undefined'
      const hasAtomics = typeof Atomics !== 'undefined'

      if (!isolated || !hasSab || !hasAtomics) {
        return { isolated, hasSab, hasAtomics, uploaded: false, glError: -1 }
      }

      const cols = 16
      const rows = 12
      const sabTopZ = new Float32Array(new SharedArrayBuffer(cols * rows * 4))
      sabTopZ.fill(10.0)

      const canvas = document.createElement('canvas')
      canvas.width = 32
      canvas.height = 32
      const gl = canvas.getContext('webgl2')
      if (!gl) {
        throw new Error('WebGL2 context unavailable in headless browser')
      }
      const renderer = new THREE.WebGLRenderer({ canvas, context: gl })
      const grid = {
        originX: 0,
        originY: 0,
        cellSize: 1,
        cols,
        rows,
        stockBottomZ: 0,
        stockTopZ: 10,
        topZ: sabTopZ,
      }

      const texture = gpuMesh.createHeightfieldTexture(grid)
      const scene = new THREE.Scene()
      const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10)
      camera.position.z = 1
      const geometry = new THREE.PlaneGeometry(2, 2)
      const material = new THREE.MeshBasicMaterial({ map: texture })
      const mesh = new THREE.Mesh(geometry, material)
      scene.add(mesh)

      // Initial render allocates `__webglTexture` via `texImage2D`.
      renderer.render(scene, camera)

      // Guard WebGL2 `texSubImage2D` so any SharedArrayBuffer-backed view
      // throws TypeError (matching WebKit/strict WebGL2 drivers).
      let texSubImageCalls = 0
      let sawSharedViewInTexSubImage = false
      const origTexSubImage2D = gl.texSubImage2D.bind(gl)
      ;(gl as unknown as { texSubImage2D: (...args: unknown[]) => void }).texSubImage2D = (...args: unknown[]) => {
        texSubImageCalls += 1
        for (const arg of args) {
          if (ArrayBuffer.isView(arg) && arg.buffer instanceof SharedArrayBuffer) {
            sawSharedViewInTexSubImage = true
            throw new TypeError('texSubImage2D received SharedArrayBuffer-backed view')
          }
        }
        ;(origTexSubImage2D as (...a: unknown[]) => void)(...args)
      }

      // Mutate SharedArrayBuffer directly and push a dirty sub-rectangle.
      sabTopZ[3 * cols + 4] = 4.25
      const uploaded = gpuMesh.uploadHeightfieldRegion(renderer, texture, grid, {
        colMin: 2,
        colMax: 6,
        rowMin: 2,
        rowMax: 5,
      })
      renderer.render(scene, camera)
      const glError = gl.getError()

      texture.dispose()
      geometry.dispose()
      material.dispose()
      renderer.dispose()

      return {
        isolated,
        hasSab,
        hasAtomics,
        uploaded,
        glError,
        texSubImageCalls,
        sawSharedViewInTexSubImage,
      }
    })

    expect(result.isolated).toBe(true)
    expect(result.hasSab).toBe(true)
    expect(result.hasAtomics).toBe(true)
    expect(result.uploaded).toBe(true)
    expect(result.glError).toBe(0)
    expect(result.texSubImageCalls).toBeGreaterThanOrEqual(1)
    expect(result.sawSharedViewInTexSubImage).toBe(false)
  })

  test('un-isolated session without COOP/COEP falls back cleanly with zero errors', async ({ page, baseURL }) => {
    const errors: string[] = []
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(msg.text())
    })
    page.on('pageerror', (err) => {
      errors.push(err.message)
    })

    const proxy = await startUnisolatedProxy(baseURL ?? 'http://localhost:1420')
    try {
      await page.goto(proxy.url)
      await page.waitForSelector('canvas', { timeout: 15000 })

      const fallbackResult = await page.evaluate(async () => {
        type ImportFn = <T>(path: string) => Promise<T>
        const pcImport = (window as unknown as { __pcImport: ImportFn }).__pcImport
        const THREE = await pcImport<typeof import('three')>('three')
        const gpuMesh = await pcImport<typeof import('../src/engine/simulation/gpuMesh')>('/src/engine/simulation/gpuMesh.ts')

        const isolated = window.crossOriginIsolated
        const canvas = document.createElement('canvas')
        canvas.width = 32
        canvas.height = 32
        const gl = canvas.getContext('webgl2')
        if (!gl) {
          throw new Error('WebGL2 context unavailable in headless browser')
        }
        const renderer = new THREE.WebGLRenderer({ canvas, context: gl })
        const cols = 12
        const rows = 10
        const grid = {
          originX: 0,
          originY: 0,
          cellSize: 1,
          cols,
          rows,
          stockBottomZ: 0,
          stockTopZ: 10,
          topZ: new Float32Array(cols * rows).fill(10.0),
        }
        const texture = gpuMesh.createHeightfieldTexture(grid)
        const scene = new THREE.Scene()
        const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10)
        camera.position.z = 1
        const geometry = new THREE.PlaneGeometry(2, 2)
        const material = new THREE.MeshBasicMaterial({ map: texture })
        scene.add(new THREE.Mesh(geometry, material))
        renderer.render(scene, camera)

        grid.topZ[2 * cols + 3] = 5.0
        const uploaded = gpuMesh.uploadHeightfieldRegion(renderer, texture, grid, {
          colMin: 1,
          colMax: 5,
          rowMin: 1,
          rowMax: 4,
        })
        const glError = gl.getError()
        texture.dispose()
        geometry.dispose()
        material.dispose()
        renderer.dispose()
        return { isolated, uploaded, glError }
      })

      expect(fallbackResult.isolated).toBe(false)
      expect(fallbackResult.uploaded).toBe(true)
      expect(fallbackResult.glError).toBe(0)
      expect(errors).toEqual([])
    } finally {
      await proxy.close()
    }
  })
})
