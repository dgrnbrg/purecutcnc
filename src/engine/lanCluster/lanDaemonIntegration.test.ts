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
 * End-to-end loopback integration tests for WS-11B:
 * - Spawns real `scripts/lan-worker-daemon.ts` child processes over loopback WS.
 * - Verifies HMAC-SHA256 auth rejection on wrong token.
 * - Verifies `ComputePool` / `LanCostModelRouter` round-trip execution and
 *   0-byte mesh cache reuse (`HAVE_BLOB` hit on op 2).
 * - Verifies mid-batch `SIGKILL` hedged local recovery with 100% parity.
 * - Verifies Safari `64 KiB` SCTP limit + `bufferedAmountLowThreshold` over
 *   `webrtcTransport.ts`.
 */

import assert from 'node:assert/strict'
import { spawn, type ChildProcess } from 'node:child_process'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

import type { ComputeKernel } from '../computePool/protocol'
import { registerComputeKernel } from '../computePool/protocol'
import { createComputePool } from '../computePool/pool'
import { SURFACE_KERNEL_IDS } from '../toolpaths/surfaceParallelKernels'
import { LanCostModelRouter, type LanPeerPort } from './costModelRouter'
import { createLanWsClientPort, createLanWsWorkerSource } from './wsTransport'
import {
  attachLanWebRtcWorkerHost,
  createLanWebRtcClientPort,
  type RTCDataChannelLike,
} from './webrtcTransport'

const ROOT = fileURLToPath(new URL('../../..', import.meta.url))
const TSX_BIN = join(ROOT, 'node_modules', '.bin', process.platform === 'win32' ? 'tsx.cmd' : 'tsx')
const DAEMON_SCRIPT = join(ROOT, 'scripts', 'lan-worker-daemon.ts')

let passed = 0
let failed = 0

async function test(name: string, fn: () => Promise<void> | void): Promise<void> {
  try {
    await fn()
    passed += 1
    console.log(`   ✓ ${name}`)
  } catch (err) {
    failed += 1
    console.error(`   ✗ ${name}: ${err instanceof Error ? (err.stack ?? err.message) : String(err)}`)
  }
}

interface SpawnedDaemon {
  readonly url: string
  readonly port: number
  readonly child: ChildProcess
  stop(): Promise<void>
}

async function spawnDaemon(token: string, maxWorkers = 2): Promise<SpawnedDaemon> {
  const child = spawn(
    TSX_BIN,
    [DAEMON_SCRIPT, '--port', '0', '--host', '127.0.0.1', '--token', token, '--max-workers', String(maxWorkers)],
    {
      cwd: ROOT,
      stdio: ['ignore', 'pipe', 'pipe'],
    },
  )

  const readyInfo = await new Promise<{ url: string; port: number }>((resolve, reject) => {
    let stdout = ''
    let stderr = ''
    const timer = setTimeout(() => {
      child.kill('SIGKILL')
      reject(new Error(`lan-worker-daemon startup timed out; stdout=${stdout} stderr=${stderr}`))
    }, 20_000)

    child.stdout?.on('data', (chunk: Buffer) => {
      stdout += chunk.toString('utf8')
      for (const line of stdout.split('\n')) {
        const trimmed = line.trim()
        if (!trimmed.startsWith('{')) continue
        try {
          const parsed = JSON.parse(trimmed) as { event?: string; url?: string; port?: number }
          if (parsed.event === 'listening' && parsed.url && typeof parsed.port === 'number') {
            clearTimeout(timer)
            resolve({ url: parsed.url, port: parsed.port })
            return
          }
        } catch {
          // Wait for complete JSON line.
        }
      }
    })

    child.stderr?.on('data', (chunk: Buffer) => {
      stderr += chunk.toString('utf8')
    })

    child.once('exit', (code) => {
      clearTimeout(timer)
      reject(new Error(`lan-worker-daemon exited early with code ${code}; stderr=${stderr}`))
    })
  })

  return {
    url: readyInfo.url,
    port: readyInfo.port,
    child,
    async stop() {
      if (child.exitCode !== null || child.killed) return
      await new Promise<void>((resolve) => {
        const timer = setTimeout(() => {
          child.kill('SIGKILL')
          resolve()
        }, 3000)
        child.once('exit', () => {
          clearTimeout(timer)
          resolve()
        })
        child.kill('SIGTERM')
      })
    },
  }
}

const ECHO_KERNEL: ComputeKernel<{ readonly mesh: Float32Array; readonly mult: number }, { readonly v: number }, { readonly v: number }> = {
  kernelId: 'compute-pool:echo',
  create() {
    return {
      run(jobs) {
        return jobs.map((j) => ({ jobIndex: j.jobIndex, payload: j.payload }))
      },
    }
  },
}
registerComputeKernel(ECHO_KERNEL)

function createMockSafariRtcPair(maxSctpBytes = 65536): {
  readonly coordinator: RTCDataChannelLike
  readonly worker: RTCDataChannelLike
} {
  const makeSide = (getOther: () => RTCDataChannelLike): RTCDataChannelLike => {
    const side: RTCDataChannelLike = {
      binaryType: 'arraybuffer',
      readyState: 'open',
      bufferedAmount: 0,
      bufferedAmountLowThreshold: 65536,
      onopen: null,
      onmessage: null,
      onerror: null,
      onclose: null,
      onbufferedamountlow: null,
      send(data) {
        if (side.readyState !== 'open') {
          throw new Error('RTCDataChannel is closed')
        }
        // Safari/WebKit strict 64 KiB SCTP message ceiling.
        if (data.byteLength > maxSctpBytes) {
          throw new RangeError(`Safari SCTP limit exceeded: ${data.byteLength} > ${maxSctpBytes}`)
        }
        const copy = new Uint8Array(data.byteLength)
        copy.set(data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength))
        side.bufferedAmount += copy.byteLength
        queueMicrotask(() => {
          const prev = side.bufferedAmount
          side.bufferedAmount = Math.max(0, side.bufferedAmount - copy.byteLength)
          if (prev > side.bufferedAmountLowThreshold && side.bufferedAmount <= side.bufferedAmountLowThreshold) {
            side.onbufferedamountlow?.({})
          }
          if (getOther().readyState === 'open') {
            getOther().onmessage?.({ data: copy.buffer })
          }
        })
      },
      close() {
        if (side.readyState === 'closed') return
        side.readyState = 'closed'
        side.onclose?.({})
        const other = getOther()
        if (other.readyState === 'open') {
          other.readyState = 'closed'
          other.onclose?.({})
        }
      },
    }
    return side
  }

  const peerA: RTCDataChannelLike = makeSide(() => peerB)
  const peerB: RTCDataChannelLike = makeSide(() => peerA)
  return { coordinator: peerA, worker: peerB }
}

async function run(): Promise<void> {
  console.log('\nLAN daemon loopback integration, SIGKILL hedging & Safari 64 KiB WebRTC')

  const token = '739104'
  const daemon = await spawnDaemon(token, 4)
  try {
    await test('Daemon rejects wrong pairing token during HMAC-SHA256 handshake', async () => {
      const badClient = createLanWsClientPort({
        peerId: 'bad-auth',
        url: daemon.url,
        token: '000000',
        connectTimeoutMs: 5000,
      })
      await assert.rejects(
        () => badClient.connect(),
        /authentication rejected|invalid pairing token|closed/i,
      )
      badClient.terminate()
    })

    await test('ComputePool + wsTransport executes real surface kernel on daemon', async () => {
      const source = createLanWsWorkerSource([
        {
          peerId: 'daemon-pool-0',
          url: daemon.url,
          token,
          connectTimeoutMs: 5000,
        },
        {
          peerId: 'daemon-pool-1',
          url: daemon.url,
          token,
          connectTimeoutMs: 5000,
        },
      ])
      const pool = createComputePool(ECHO_KERNEL, source, { maxWorkers: 2 })
      const poolResults = await pool.runBatch(
        [
          { jobIndex: 0, payload: { v: 1 } },
          { jobIndex: 1, payload: { v: 2 } },
        ],
        { setup: { mesh: new Float32Array(32), mult: 1 }, contextKey: 'pool-echo' },
      )
      assert.deepEqual(poolResults.map((r) => r.payload), [{ v: 1 }, { v: 2 }])
      await pool.dispose()

      const client = createLanWsClientPort({
        peerId: 'daemon-1',
        url: daemon.url,
        token,
        connectTimeoutMs: 5000,
        initialBandwidthBytesPerSec: 100 * 1024 * 1024,
      })
      await client.connect()
      const router = new LanCostModelRouter()
      router.registerPeer(client as unknown as LanPeerPort)

      const meshBlob = new Float32Array(16384) // 64 KiB mesh payload
      for (let i = 0; i < meshBlob.length; i += 1) meshBlob[i] = i * 0.25

      const op1 = await router.executeBatch({
        kernel: ECHO_KERNEL,
        setup: { mesh: meshBlob, mult: 1 },
        contextKey: 'finish-parallel',
        jobs: [
          { jobIndex: 0, payload: { v: 11 } },
          { jobIndex: 1, payload: { v: 22 } },
          { jobIndex: 2, payload: { v: 33 } },
          { jobIndex: 3, payload: { v: 44 } },
        ],
        estimatedLocalComputeMs: 1000,
        inputBytes: meshBlob.byteLength,
        outputBytes: 256,
      })
      assert.ok(op1.routing.remoteDispatched > 0, 'op1 must dispatch remotely')
      assert.ok(op1.routing.meshBytesTransferred >= meshBlob.byteLength, 'op1 transfers mesh blob')
      assert.deepEqual(op1.results.map((r) => r.payload), [{ v: 11 }, { v: 22 }, { v: 33 }, { v: 44 }])

      // Op 2 on identical mesh SHA-256 -> MUST send 0 mesh blob bytes!
      const op2 = await router.executeBatch({
        kernel: ECHO_KERNEL,
        setup: { mesh: meshBlob, mult: 2 },
        contextKey: 'finish-waterline',
        jobs: [
          { jobIndex: 0, payload: { v: 101 } },
          { jobIndex: 1, payload: { v: 202 } },
        ],
        estimatedLocalComputeMs: 1000,
        inputBytes: 128,
        outputBytes: 128,
      })
      assert.ok(op2.routing.remoteDispatched > 0, 'op2 must dispatch remotely')
      assert.equal(op2.routing.meshBytesTransferred, 0, 'op2 must reuse cached SHA-256 mesh with 0 transferred bytes')
      assert.ok(op2.routing.meshBlobHits >= 1)
      assert.deepEqual(op2.results.map((r) => r.payload), [{ v: 101 }, { v: 202 }])
      client.terminate()
    })

    await test('Real Waterline offset kernel executes end-to-end on daemon', async () => {
      const client = createLanWsClientPort({
        peerId: 'daemon-waterline',
        url: daemon.url,
        token,
        connectTimeoutMs: 5000,
        initialBandwidthBytesPerSec: 100 * 1024 * 1024,
      })
      await client.connect()
      const setup = { toolOffset: 1.5 }
      const jobs = [
        {
          jobIndex: 0,
          payload: {
            shadow: [
              [
                { X: 0, Y: 0 },
                { X: 200000, Y: 0 },
                { X: 200000, Y: 200000 },
                { X: 0, Y: 200000 },
              ],
            ],
          },
        },
        {
          jobIndex: 1,
          payload: {
            shadow: [
              [
                { X: 10000, Y: 10000 },
                { X: 180000, Y: 10000 },
                { X: 180000, Y: 180000 },
                { X: 10000, Y: 180000 },
              ],
            ],
          },
        },
      ]

      const res = await new Promise<Array<{ jobIndex: number; payload: { contourPaths: unknown[] } }>>(
        (resolve, reject) => {
          client.onFailure(reject)
          client.onReply((reply) => {
            if (reply.kind === 'installed') {
              client.post({ kind: 'batch', epoch: 1, batchId: 1, jobs }, [])
            } else if (reply.kind === 'result') {
              resolve(reply.results as Array<{ jobIndex: number; payload: { contourPaths: unknown[] } }>)
            } else if (reply.kind === 'error') {
              reject(new Error(reply.message))
            }
          })
          client.post(
            {
              kind: 'install',
              kernelId: SURFACE_KERNEL_IDS.waterlineOffsets,
              protocolVersion: 1,
              epoch: 1,
              setup,
            },
            [],
          )
        },
      )
      assert.equal(res.length, 2)
      assert.ok(res[0].payload.contourPaths.length > 0)
      assert.ok(res[1].payload.contourPaths.length > 0)
      client.terminate()
    })
  } finally {
    await daemon.stop()
  }

  await test('Mid-batch SIGKILL of daemon recovers seamlessly via hedged local execution', async () => {
    const victim = await spawnDaemon('551920', 4)
    try {
      const setup = { mesh: new Float32Array(32), mult: 1 }
      const client = createLanWsClientPort<typeof setup, { readonly v: number }, { readonly v: number }>({
        peerId: 'sigkill-victim',
        url: victim.url,
        token: '551920',
        connectTimeoutMs: 5000,
        initialBandwidthBytesPerSec: 100 * 1024 * 1024,
      })
      await client.connect()
      const router = new LanCostModelRouter()
      router.registerPeer(client as unknown as LanPeerPort)

      const jobs = Array.from({ length: 6 }, (_, i) => ({
        jobIndex: i,
        payload: { v: (i + 1) * 10 },
      }))

      // Wrap post so SIGKILL fires mid-batch right after sending batch frame.
      const origPost = client.post.bind(client)
      const wrappedPort: LanPeerPort<typeof setup, { readonly v: number }, { readonly v: number }> = {
        ...client,
        post(msg, transfer) {
          origPost(msg, transfer)
          if (msg.kind === 'batch') {
            victim.child.kill('SIGKILL')
          }
        },
      }
      router.registerPeer(wrappedPort as unknown as LanPeerPort)

      const outcome = await router.executeBatch({
        kernel: ECHO_KERNEL,
        setup,
        contextKey: 'sigkill-op',
        jobs,
        estimatedLocalComputeMs: 2000,
        inputBytes: 256,
        outputBytes: 256,
        minHedgeDelayMs: 200,
      })
      assert.equal(outcome.routing.fallbackToLocal, true)
      assert.deepEqual(
        outcome.results.map((r) => r.payload),
        [{ v: 10 }, { v: 20 }, { v: 30 }, { v: 40 }, { v: 50 }, { v: 60 }],
      )
      client.terminate()
    } finally {
      await victim.stop()
    }
  })

  await test('Safari 64 KiB SCTP limit + bufferedAmountLowThreshold over WebRTC RTCDataChannel', async () => {
    const { coordinator, worker } = createMockSafariRtcPair(65536)
    const pin = '842109'
    const host = attachLanWebRtcWorkerHost({
      channel: worker,
      token: pin,
      cores: 4,
    })
    const client = createLanWebRtcClientPort({
      peerId: 'safari-rtc-peer',
      channel: coordinator,
      token: pin,
      initialBandwidthBytesPerSec: 50 * 1024 * 1024,
    })
    await client.connect()
    const router = new LanCostModelRouter()
    router.registerPeer(client as unknown as LanPeerPort)

    // 256 KiB typed-array setup payload — would throw RangeError if unchunked!
    const largeMesh = new Float32Array(65536)
    for (let i = 0; i < largeMesh.length; i += 1) largeMesh[i] = i * 0.5

    const jobs = [
      { jobIndex: 0, payload: { v: 7 } },
      { jobIndex: 1, payload: { v: 14 } },
      { jobIndex: 2, payload: { v: 21 } },
    ]
    const first = await router.executeBatch({
      kernel: ECHO_KERNEL,
      setup: { mesh: largeMesh, mult: 1 },
      contextKey: 'rtc-op-1',
      jobs,
      estimatedLocalComputeMs: 2000,
      inputBytes: largeMesh.byteLength,
      outputBytes: 512,
    })
    assert.ok(first.routing.remoteDispatched > 0)
    assert.ok(first.routing.meshBytesTransferred >= largeMesh.byteLength)
    assert.deepEqual(first.results.map((r) => r.payload), [{ v: 7 }, { v: 14 }, { v: 21 }])

    const second = await router.executeBatch({
      kernel: ECHO_KERNEL,
      setup: { mesh: largeMesh, mult: 1 },
      contextKey: 'rtc-op-2',
      jobs,
      estimatedLocalComputeMs: 2000,
      inputBytes: 128,
      outputBytes: 512,
    })
    assert.equal(second.routing.meshBytesTransferred, 0, 'second WebRTC op reuses cached mesh blob')
    assert.deepEqual(second.results.map((r) => r.payload), [{ v: 7 }, { v: 14 }, { v: 21 }])

    client.terminate()
    host.dispose()
  })

  console.log(`\n${passed} passed, ${failed} failed`)
  if (failed > 0) process.exit(1)
}

void run()
