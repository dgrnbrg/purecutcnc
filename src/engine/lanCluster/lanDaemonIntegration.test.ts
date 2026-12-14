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
 * End-to-end loopback integration tests for LAN Compute Cluster:
 * - Spawns real `scripts/lan-worker-daemon.ts` child processes over loopback WS & TLS (`wss://`).
 * - Verifies Node 20 WebSocket compatibility (both `globalThis.WebSocket` and `wsNodeClient` /
 *   `process.getBuiltinModule` fallback when `globalThis.WebSocket` is absent).
 * - Verifies CSPRNG token generation, CSWSH `Origin` allowlist (`403`), pre-auth `4 KiB` /
 *   handshake deadline limits, auth failure exponential backoff, `PUT_BLOB` SHA-256 verification,
 *   post-handshake `seq` + `HMAC-SHA256` replay/tamper `1008` policy close, WASM SIMD Stream 03/04
 *   kernel execution, mid-batch `SIGKILL` hedged local recovery, and multi-worker + Safari `64 KiB`
 *   SCTP WebRTC `attachLanWebRtcWorkerHost`.
 */

import assert from 'node:assert/strict'
import { execFileSync, spawn, type ChildProcess } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { request as httpRequest } from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

import type { ComputeKernel } from '../computePool/protocol'
import { COMPUTE_POOL_PROTOCOL_VERSION, registerComputeKernel } from '../computePool/protocol'
import { createComputePool } from '../computePool/pool'
import { defaultOperationForTarget } from '../../store/helpers/operationDefaults'
import { projectWithFeatures } from '../../test/projectFixtures'
import {
  circleProfile,
  newProject,
  rectProfile,
  type Operation,
  type Project,
  type SketchFeature,
  type SketchProfile,
} from '../../types/project'
import { SURFACE_KERNEL_IDS } from '../toolpaths/surfaceParallelKernels'
import { MODEL_TARGET_STRIP_KERNEL_ID } from '../simulation/simulationPoolHost'
import { verifyAgainstModel } from '../simulation/modelDeviation'
import type { SimulationReplayItem } from '../simulation/types'
import '../simulation/tiledReplay'
import type { NestedWorkerLike } from '../../app/toolpathGeneration/nestedWorkerTransport'
import { LanCostModelRouter, type LanPeerPort, shouldOffloadToLan } from './costModelRouter'
import {
  LAN_OPCODES,
  LAN_PRE_AUTH_MAX_FRAME_BYTES,
  LAN_PROTOCOL_BUILD_HASH,
  LAN_PROTOCOL_VERSION,
  chunkLanFrame,
  computeLanAuthMac,
  decodeLanMessage,
  deriveLanSessionMacKey,
  encodeLanMessage,
  randomChallengeNonce,
  sha256Hex,
  type LanMessage,
} from './protocol'
import { createLanWsClientPort, createLanWsWorkerSource } from './wsTransport'
import { createNodeWsClientSocketFactory } from './wsNodeClient'
import {
  attachLanWebRtcWorkerHost,
  createLanWebRtcClientPort,
  type RTCDataChannelLike,
} from './webrtcTransport'
import { createLanWorkerRouterBridge, extractLanTelemetrySnapshot } from './workerRouterBridge'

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
  readonly token: string
  readonly child: ChildProcess
  stop(): Promise<void>
}

async function spawnDaemon(
  token: string | null,
  maxWorkers = 2,
  extraArgs: readonly string[] = [],
): Promise<SpawnedDaemon> {
  const args = [
    DAEMON_SCRIPT,
    '--port', '0',
    '--host', '127.0.0.1',
    ...(token !== null ? ['--token', token] : []),
    '--max-workers', String(maxWorkers),
    ...extraArgs,
  ]
  const child = spawn(TSX_BIN, args, {
    cwd: ROOT,
    stdio: ['ignore', 'pipe', 'pipe'],
  })

  const readyInfo = await new Promise<{ url: string; port: number; token: string }>((resolve, reject) => {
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
          const parsed = JSON.parse(trimmed) as {
            event?: string
            url?: string
            port?: number
            token?: string
          }
          if (parsed.event === 'listening' && parsed.url && typeof parsed.port === 'number' && parsed.token) {
            clearTimeout(timer)
            resolve({ url: parsed.url, port: parsed.port, token: parsed.token })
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
    token: readyInfo.token,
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

function sendRawUpgrade(
  port: number,
  origin?: string,
): Promise<{ readonly statusCode: number; readonly closeCode?: number }> {
  return new Promise((resolve, reject) => {
    const req = httpRequest({
      hostname: '127.0.0.1',
      port,
      path: '/',
      method: 'GET',
      headers: {
        Connection: 'Upgrade',
        Upgrade: 'websocket',
        'Sec-WebSocket-Version': '13',
        'Sec-WebSocket-Key': randomBytes(16).toString('base64'),
        ...(origin !== undefined ? { Origin: origin } : {}),
      },
    })
    req.on('response', (res) => {
      res.resume()
      resolve({ statusCode: res.statusCode ?? 0 })
    })
    req.on('upgrade', (_res, socket) => {
      socket.destroy()
      resolve({ statusCode: 101 })
    })
    req.on('error', reject)
    req.end()
  })
}

async function run(): Promise<void> {
  console.log('\nLAN daemon loopback integration, security hardening, WASM SIMD & multi-core WebRTC')

  await test('Daemon defaults to >= 144-bit CSPRNG base64url token when --token is omitted', async () => {
    const autoDaemon = await spawnDaemon(null, 2)
    try {
      assert.ok(autoDaemon.token.length >= 24, `expected >= 24 char CSPRNG token, got ${autoDaemon.token}`)
      assert.ok(!/^\d{6}$/.test(autoDaemon.token), 'default token must not be a 6-digit PIN')
      const client = createLanWsClientPort({
        peerId: 'csprng-client',
        url: autoDaemon.url,
        token: autoDaemon.token,
        connectTimeoutMs: 5000,
      })
      const caps = await client.connect()
      assert.equal(caps.cores, 2)
      client.terminate()
    } finally {
      await autoDaemon.stop()
    }
  })

  const token = 'test-daemon-secret-token-739104'
  const daemon = await spawnDaemon(token, 4, ['--allow-origin', 'http://localhost:5173'])
  try {
    await test('CSWSH Origin allowlist rejects foreign Origin with 403 and permits allowlisted Origin', async () => {
      const evil = await sendRawUpgrade(daemon.port, 'https://evil.example')
      assert.equal(evil.statusCode, 403)

      const allowed = await sendRawUpgrade(daemon.port, 'http://localhost:5173')
      assert.equal(allowed.statusCode, 101)

      const nativeNoOrigin = await sendRawUpgrade(daemon.port, undefined)
      assert.equal(nativeNoOrigin.statusCode, 101)
    })

    await test('Daemon rejects wrong token and applies per-IP exponential backoff', async () => {
      const t0 = Date.now()
      const badClient = createLanWsClientPort({
        peerId: 'bad-auth-1',
        url: daemon.url,
        token: 'wrong-token-000',
        connectTimeoutMs: 5000,
      })
      await assert.rejects(
        () => badClient.connect(),
        /authentication rejected|invalid pairing token|closed/i,
      )
      badClient.terminate()
      const firstElapsed = Date.now() - t0
      assert.ok(firstElapsed >= 80, `expected >= 100ms backoff on auth failure, got ${firstElapsed}ms`)

      const t1 = Date.now()
      const badClient2 = createLanWsClientPort({
        peerId: 'bad-auth-2',
        url: daemon.url,
        token: 'wrong-token-111',
        connectTimeoutMs: 5000,
      })
      await assert.rejects(
        () => badClient2.connect(),
        /authentication rejected|invalid pairing token|closed/i,
      )
      badClient2.terminate()
      const secondElapsed = Date.now() - t1
      assert.ok(secondElapsed >= 150, `expected >= 200ms exponential backoff on 2nd failure, got ${secondElapsed}ms`)
    })

    await test('Pre-auth 4 KiB frame cap rejects oversized unauthenticated frame', async () => {
      const sockFactory = createNodeWsClientSocketFactory()
      const ws = sockFactory(daemon.url)
      const closed = await new Promise<{ code?: number; reason?: string }>((resolve) => {
        ws.onmessage = () => {
          const oversized = new Uint8Array(LAN_PRE_AUTH_MAX_FRAME_BYTES + 64).fill(0x41)
          try {
            ws.send(oversized)
          } catch {
            // Socket may close while sending.
          }
        }
        ws.onclose = (ev) => resolve(ev)
      })
      assert.ok(closed.code === 1008 || closed.code === 1006)
    })

    await test('Post-handshake replay seq and forged HMAC trigger policy close (1008)', async () => {
      const sockFactory = createNodeWsClientSocketFactory()
      const ws = sockFactory(daemon.url)
      const closeInfo = await new Promise<{ code?: number; reason?: string }>((resolve, reject) => {
        let macKey: CryptoKey | null = null
        let phase: 'hello' | 'auth_ok' | 'sent_replay' = 'hello'
        ws.onerror = () => {}
        ws.onclose = (ev) => resolve(ev)
        ws.onmessage = (ev) => {
          void (async () => {
            const bytes = new Uint8Array(ev.data as ArrayBuffer)
            if (phase === 'hello') {
              const hello = decodeLanMessage(bytes)
              assert.equal(hello.opcode, LAN_OPCODES.HELLO)
              const clientNonce = randomChallengeNonce(32)
              const hmac = await computeLanAuthMac({
                token,
                challengeNonce: hello.challengeNonce,
                clientNonce,
                protocolVersion: hello.protocolVersion,
                buildHash: hello.buildHash,
                role: 'coordinator',
              })
              macKey = await deriveLanSessionMacKey(token, hello.challengeNonce, clientNonce)
              phase = 'auth_ok'
              ws.send(encodeLanMessage({
                opcode: LAN_OPCODES.AUTH,
                protocolVersion: LAN_PROTOCOL_VERSION,
                buildHash: LAN_PROTOCOL_BUILD_HASH,
                clientNonce,
                hmac,
              }))
              return
            }
            if (phase === 'auth_ok') {
              const authOk = decodeLanMessage(bytes)
              assert.equal(authOk.opcode, LAN_OPCODES.AUTH_OK)
              const pingFrame = await encodeLanMessage(
                { opcode: LAN_OPCODES.PING, seq: 1, sentAtMs: 1 },
                { macKey: macKey!, seq: 1 },
              )
              ws.send(pingFrame)
              // Immediately replay seq=1 -> daemon must close with 1008.
              phase = 'sent_replay'
              ws.send(pingFrame)
            }
          })().catch(reject)
        }
      })
      assert.equal(closeInfo.code, 1008)
    })

    await test('Daemon rejects forged PUT_BLOB SHA-256 without poisoning LanBlobCache', async () => {
      const sockFactory = createNodeWsClientSocketFactory()
      const ws = sockFactory(daemon.url)
      const data = new Uint8Array(1024).fill(0x7a)
      const realSha = await sha256Hex(data)
      const fakeSha = realSha.replace(/^./, realSha[0] === '0' ? '1' : '0')

      const ackOk = await new Promise<boolean>((resolve, reject) => {
        let macKey: CryptoKey | null = null
        let phase: 'hello' | 'auth_ok' | 'sent_put' | 'sent_have' = 'hello'
        let seq = 1
        let inSeq = 1
        ws.onerror = (e) => reject(e instanceof Error ? e : new Error(String(e)))
        ws.onmessage = (ev) => {
          void (async () => {
            const bytes = new Uint8Array(ev.data as ArrayBuffer)
            if (phase === 'hello') {
              const hello = decodeLanMessage(bytes)
              assert.equal(hello.opcode, LAN_OPCODES.HELLO)
              const clientNonce = randomChallengeNonce(32)
              const hmac = await computeLanAuthMac({
                token,
                challengeNonce: hello.challengeNonce,
                clientNonce,
                protocolVersion: hello.protocolVersion,
                buildHash: hello.buildHash,
                role: 'coordinator',
              })
              macKey = await deriveLanSessionMacKey(token, hello.challengeNonce, clientNonce)
              phase = 'auth_ok'
              ws.send(encodeLanMessage({
                opcode: LAN_OPCODES.AUTH,
                protocolVersion: LAN_PROTOCOL_VERSION,
                buildHash: LAN_PROTOCOL_BUILD_HASH,
                clientNonce,
                hmac,
              }))
              return
            }
            if (phase === 'auth_ok') {
              const authOk = decodeLanMessage(bytes)
              assert.equal(authOk.opcode, LAN_OPCODES.AUTH_OK)
              phase = 'sent_put'
              ws.send(await encodeLanMessage(
                { opcode: LAN_OPCODES.PUT_BLOB, sha256: fakeSha, data },
                { macKey: macKey!, seq: seq++ },
              ))
              return
            }
            const msg: LanMessage = await decodeLanMessage(bytes, {
              macKey: macKey!,
              expectedMinSeq: inSeq,
              onSeq: (s) => { inSeq = s + 1 },
            })
            if (phase === 'sent_put' && msg.opcode === LAN_OPCODES.PUT_BLOB_ACK) {
              assert.equal(msg.ok, false, 'forged PUT_BLOB must return ok: false')
              phase = 'sent_have'
              ws.send(await encodeLanMessage(
                { opcode: LAN_OPCODES.HAVE_BLOB, sha256: fakeSha },
                { macKey: macKey!, seq: seq++ },
              ))
              return
            }
            if (phase === 'sent_have' && msg.opcode === LAN_OPCODES.HAVE_BLOB_REPLY) {
              assert.equal(msg.has, false, 'forged PUT_BLOB must NOT enter LanBlobCache')
              ws.close(1000, 'done')
              resolve(true)
            }
          })().catch(reject)
        }
      })
      assert.equal(ackOk, true)
    })

    await test('ComputePool + wsTransport (plus injected wsNodeClient) executes with 0-byte mesh cache hit', async () => {
      const nodeFactory = createNodeWsClientSocketFactory()
      const source = createLanWsWorkerSource<
        { readonly mesh: Float32Array; readonly mult: number },
        { readonly v: number },
        { readonly v: number }
      >([
        {
          peerId: 'daemon-pool-0',
          url: daemon.url,
          token,
          connectTimeoutMs: 5000,
          socketFactory: nodeFactory,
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

      const meshBlob = new Float32Array(16384)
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

    await test('Stream 03 WASM SIMD + Waterline + Stream 04 Verify kernels execute end-to-end on daemon', async () => {
      const client = createLanWsClientPort({
        peerId: 'daemon-kernels',
        url: daemon.url,
        token,
        connectTimeoutMs: 5000,
        initialBandwidthBytesPerSec: 100 * 1024 * 1024,
      })
      const caps = await client.connect()
      for (const requiredKernel of [
        SURFACE_KERNEL_IDS.restPlanDrops,
        SURFACE_KERNEL_IDS.restPeelScanlines,
        SURFACE_KERNEL_IDS.stockMapBands,
        SURFACE_KERNEL_IDS.ballContactChunks,
        SURFACE_KERNEL_IDS.waterlineOffsets,
        MODEL_TARGET_STRIP_KERNEL_ID,
      ]) {
        assert.ok(caps.kernels.includes(requiredKernel), `daemon missing kernel ${requiredKernel}`)
      }

      const runRemote = <TSetup, TJob, TRes>(
        kernelId: string,
        epoch: number,
        batchId: number,
        setup: TSetup,
        jobs: readonly { readonly jobIndex: number; readonly payload: TJob }[],
      ): Promise<Array<{ jobIndex: number; payload: TRes }>> =>
        new Promise((resolve, reject) => {
          client.onFailure(reject)
          client.onReply((reply) => {
            if (reply.kind === 'installed' && reply.epoch === epoch) {
              client.post({ kind: 'batch', epoch, batchId, jobs }, [])
            } else if (reply.kind === 'result' && reply.epoch === epoch && reply.batchId === batchId) {
              resolve(reply.results as Array<{ jobIndex: number; payload: TRes }>)
            } else if (reply.kind === 'error') {
              reject(new Error(reply.message))
            }
          })
          client.post({
            kind: 'install',
            kernelId,
            protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
            epoch,
            setup,
          }, [])
        })

      // Stream 03 kernel: surface:waterline-offsets
      const wlRes = await runRemote<{ toolOffset: number }, { shadow: Array<Array<{ X: number; Y: number }>> }, { contourPaths: unknown[] }>(
        SURFACE_KERNEL_IDS.waterlineOffsets,
        1,
        1,
        { toolOffset: 1.5 },
        [
          { jobIndex: 0, payload: { shadow: [[{ X: 0, Y: 0 }, { X: 200000, Y: 0 }, { X: 200000, Y: 200000 }, { X: 0, Y: 200000 }]] } },
          { jobIndex: 1, payload: { shadow: [[{ X: 10000, Y: 10000 }, { X: 180000, Y: 10000 }, { X: 180000, Y: 180000 }, { X: 10000, Y: 180000 }]] } },
        ],
      )
      assert.equal(wlRes.length, 2)
      assert.ok(wlRes[0].payload.contourPaths.length > 0)

      // Stream 04 Verify kernel: simulation:modelTargetStrip
      const verifyRes = await runRemote(
        MODEL_TARGET_STRIP_KERNEL_ID,
        2,
        1,
        {
          originX: 0,
          originY: 0,
          cellSize: 1,
          cols: 4,
          rows: 4,
          stockBottomZ: 0,
          meshes: [{
            positions: new Float32Array([
              0, 0, 5,
              4, 0, 5,
              4, 4, 5,
              0, 4, 5,
            ]),
            stride: 3,
            index: new Uint32Array([0, 1, 2, 0, 2, 3]),
          }],
        },
        [
          { jobIndex: 0, payload: { stripIndex: 0, rowStart: 0, rowEnd: 1 } },
          { jobIndex: 1, payload: { stripIndex: 1, rowStart: 2, rowEnd: 3 } },
        ],
      )
      assert.equal(verifyRes.length, 2)
      const h0 = (verifyRes[0].payload as { heights: Float32Array }).heights
      assert.ok(h0 instanceof Float32Array)
      assert.equal(h0[0], 5)

      // Stream 03 WASM SIMD kernel: surface:rest-plan-drops
      const hmData = new Float32Array(16).fill(2)
      const restDropRes = await runRemote(
        SURFACE_KERNEL_IDS.restPlanDrops,
        3,
        1,
        {
          heightMap: {
            width: 4,
            height: 4,
            originX: 0,
            originY: 0,
            cellSize: 1,
            data: hmData,
          },
          positions: new Float32Array([
            0, 0, 5,
            4, 0, 5,
            4, 4, 5,
            0, 4, 5,
          ]),
          index: new Uint32Array([0, 1, 2, 0, 2, 3]),
          tool: {
            type: 'ball_endmill',
            diameter: 2,
            radius: 1,
            cornerRadius: 1,
            vBitAngle: null,
            fluteLength: 10,
            cuttingLength: 10,
          },
          axialLeave: 0,
          floor: {
            stockFloor: -10,
            effectiveBottom: -10,
            tabFootprints: [],
            relatedSubtracts: [],
          },
          retainedBands: null,
        },
        [
          { jobIndex: 0, payload: { cellCoords: new Int32Array([1, 1, 1, 2]) } },
          { jobIndex: 1, payload: { cellCoords: new Int32Array([2, 1, 2, 2]) } },
        ],
      )
      assert.equal(restDropRes.length, 2)
      const cutZs = (restDropRes[0].payload as { cutZs: Float64Array }).cutZs
      assert.ok(cutZs instanceof Float64Array)
      assert.equal(cutZs.length, 2)
      assert.ok(Math.abs(cutZs[0] - 5) < 1e-6, `expected cutZ ~5 from WASM SIMD exact support, got ${cutZs[0]}`)
      client.terminate()
    })

    await test('LanWorkerRouterBridge streams live WS peer telemetry snapshot', async () => {
      const bridge = createLanWorkerRouterBridge()
      const updates: number[] = []
      const unsub = bridge.onTelemetryChange((peers) => {
        updates.push(peers.length)
      })
      bridge.syncWsEndpoints([
        { id: 'ws-live', name: 'Live Node', url: daemon.url, token },
      ])
      const connectedSnap = await new Promise<ReturnType<typeof extractLanTelemetrySnapshot>>((resolve, reject) => {
        const deadline = setTimeout(() => reject(new Error('timed out waiting for live WS telemetry')), 5000)
        const check = (): void => {
          const snap = extractLanTelemetrySnapshot(bridge)
          if (snap.length === 1 && snap[0].status === 'connected') {
            clearTimeout(deadline)
            resolve(snap)
          }
        }
        bridge.onTelemetryChange(() => check())
        check()
      })
      assert.equal(connectedSnap[0].peerId, 'ws-live')
      assert.equal(connectedSnap[0].label, 'Live Node')
      assert.equal(connectedSnap[0].transport, 'ws')
      assert.equal(connectedSnap[0].cores, 4)
      assert.ok(updates.length >= 1)
      unsub()
      bridge.dispose()
    })
  } finally {
    await daemon.stop()
  }

  await test('Pre-auth handshake deadline (150ms) closes idle unauthenticated socket', async () => {
    const shortTimeoutDaemon = await spawnDaemon(token, 1)
    // Start a direct in-process daemon with short handshakeTimeoutMs to test timeout deterministically.
    await shortTimeoutDaemon.stop()

    const { startLanWorkerDaemon } = await import('../../../scripts/lan-worker-daemon')
    const localDaemon = await startLanWorkerDaemon({
      host: '127.0.0.1',
      port: 0,
      token: 'deadline-secret',
      maxWorkers: 1,
      handshakeTimeoutMs: 150,
    })
    try {
      const sockFactory = createNodeWsClientSocketFactory()
      const ws = sockFactory(localDaemon.url)
      const closed = await new Promise<{ code?: number }>((resolve) => {
        ws.onclose = (ev) => resolve(ev)
      })
      assert.equal(closed.code, 1008)
    } finally {
      await localDaemon.close()
    }
  })

  await test('Optional TLS (wss://) daemon + wsNodeClient executes authenticated batch', async () => {
    const tmpDir = mkdtempSync(join(tmpdir(), 'purecut-lan-tls-'))
    const certPath = join(tmpDir, 'cert.pem')
    const keyPath = join(tmpDir, 'key.pem')
    try {
      execFileSync('openssl', [
        'req', '-x509', '-newkey', 'rsa:2048',
        '-keyout', keyPath, '-out', certPath,
        '-days', '1', '-nodes', '-subj', '/CN=127.0.0.1',
        '-addext', 'subjectAltName=IP:127.0.0.1',
      ], { stdio: 'ignore' })
      const tlsDaemon = await spawnDaemon('tls-secret-token', 2, ['--tls-cert', certPath, '--tls-key', keyPath])
      try {
        assert.ok(tlsDaemon.url.startsWith('wss://'), `expected wss:// URL, got ${tlsDaemon.url}`)
        const tlsFactory = createNodeWsClientSocketFactory({
          ca: readFileSync(certPath),
          rejectUnauthorized: true,
        })
        const client = createLanWsClientPort({
          peerId: 'tls-peer',
          url: tlsDaemon.url,
          token: 'tls-secret-token',
          socketFactory: tlsFactory,
          connectTimeoutMs: 5000,
        })
        const caps = await client.connect()
        assert.equal(caps.cores, 2)
        const rtt = await client.ping()
        assert.ok(rtt > 0)
        client.terminate()
      } finally {
        await tlsDaemon.stop()
      }
    } finally {
      rmSync(tmpDir, { recursive: true, force: true })
    }
  })

  await test('Mid-batch SIGKILL of daemon recovers seamlessly via hedged local execution', async () => {
    const victim = await spawnDaemon('sigkill-secret-token', 4)
    try {
      const setup = { mesh: new Float32Array(32), mult: 1 }
      const client = createLanWsClientPort<typeof setup, { readonly v: number }, { readonly v: number }>({
        peerId: 'sigkill-victim',
        url: victim.url,
        token: 'sigkill-secret-token',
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

  await test('Safari 64 KiB SCTP limit + PUT_BLOB SHA-256 rejection + multi-worker WebRTC host', async () => {
    const { coordinator, worker } = createMockSafariRtcPair(65536)
    const pin = '842109'

    // Mock multi-worker NestedWorkerLike backend to exercise ComputePool path inside attachLanWebRtcWorkerHost.
    let spawnedMockWorkers = 0
    const mockWorkerFactory = (): NestedWorkerLike => {
      spawnedMockWorkers += 1
      const w: NestedWorkerLike = {
        onmessage: null,
        onmessageerror: null,
        onerror: null,
        postMessage(raw: unknown) {
          const msg = raw as { kind: string; epoch?: number; batchId?: number; jobs?: Array<{ jobIndex: number; payload: unknown }> }
          queueMicrotask(() => {
            if (msg.kind === 'install') {
              w.onmessage?.({ data: { kind: 'installed', protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION, epoch: msg.epoch } })
            } else if (msg.kind === 'batch') {
              w.onmessage?.({
                data: {
                  kind: 'result',
                  epoch: msg.epoch,
                  batchId: msg.batchId,
                  results: (msg.jobs ?? []).map((j) => ({ jobIndex: j.jobIndex, payload: j.payload })),
                },
              })
            }
          })
        },
        terminate() {},
      }
      queueMicrotask(() => {
        w.onmessage?.({ data: { kind: 'ready', protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION } })
      })
      return w
    }

    const host = attachLanWebRtcWorkerHost({
      channel: worker,
      token: pin,
      cores: 4,
      workerFactory: mockWorkerFactory,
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
    assert.ok(spawnedMockWorkers >= 1, 'multi-worker ComputePool path must be invoked on WebRTC host')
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

    // Also test WebRTC PUT_BLOB SHA-256 mismatch rejection directly.
    const pair2 = createMockSafariRtcPair(65536)
    const host2 = attachLanWebRtcWorkerHost({ channel: pair2.worker, token: '991122', cores: 2 })
    const badSha = '0'.repeat(64)
    const ackOk = await new Promise<boolean>((resolve, reject) => {
      let msgId = 1
      let phase: 'hello' | 'auth' | 'put' = 'hello'
      pair2.coordinator.onmessage = (ev) => {
        void (async () => {
          const frame = new Uint8Array(ev.data as ArrayBuffer).subarray(16)
          const msg = decodeLanMessage(frame)
          if (phase === 'hello' && msg.opcode === LAN_OPCODES.HELLO) {
            const clientNonce = randomChallengeNonce(32)
            const hmac = await computeLanAuthMac({
              token: '991122',
              challengeNonce: msg.challengeNonce,
              clientNonce,
              protocolVersion: msg.protocolVersion,
              buildHash: msg.buildHash,
              role: 'coordinator',
            })
            phase = 'auth'
            const out = encodeLanMessage({
              opcode: LAN_OPCODES.AUTH,
              protocolVersion: LAN_PROTOCOL_VERSION,
              buildHash: LAN_PROTOCOL_BUILD_HASH,
              clientNonce,
              hmac,
            })
            for (const c of chunkLanFrame(out, msgId++)) pair2.coordinator.send(c as Uint8Array<ArrayBuffer>)
          } else if (phase === 'auth' && msg.opcode === LAN_OPCODES.AUTH_OK) {
            phase = 'put'
            const out = encodeLanMessage({
              opcode: LAN_OPCODES.PUT_BLOB,
              sha256: badSha,
              data: new Uint8Array([1, 2, 3, 4]),
            })
            for (const c of chunkLanFrame(out, msgId++)) pair2.coordinator.send(c as Uint8Array<ArrayBuffer>)
          } else if (phase === 'put' && msg.opcode === LAN_OPCODES.PUT_BLOB_ACK) {
            resolve(msg.ok)
          }
        })().catch(reject)
      }
    })
    assert.equal(ackOk, false, 'WebRTC host must reject forged PUT_BLOB SHA-256')
    host2.dispose()
  })

  await test('Daemon HELLO/AUTH_OK benchmarkScore, knownResidentHashes wire estimate & 16-slot multi-kernel LRU zero-reinstall', async () => {
    const lruDaemon = await spawnDaemon('lru-secret-token', 4)
    try {
      const client = createLanWsClientPort({
        peerId: 'daemon-lru-peer',
        url: lruDaemon.url,
        token: 'lru-secret-token',
        connectTimeoutMs: 5000,
        initialBandwidthBytesPerSec: 100 * 1024 * 1024,
      })
      const caps = await client.connect()
      assert.ok(
        typeof caps.benchmarkScore === 'number' && Number.isFinite(caps.benchmarkScore) && caps.benchmarkScore > 0,
        `daemon capabilities must include benchmarkScore, got ${caps.benchmarkScore}`,
      )

      const meshBlob = new Float32Array(16384).fill(1.5)
      const beforeWireBytes = await client.estimateWireInputBytes!({ mesh: meshBlob, mult: 1 })
      assert.ok(beforeWireBytes >= meshBlob.byteLength, 'uncached blob must contribute its full byteLength')

      const router = new LanCostModelRouter()
      router.registerPeer(client as unknown as LanPeerPort)

      const jobs = Array.from({ length: 8 }, (_, i) => ({ jobIndex: i, payload: { v: i + 1 } }))
      const first = await router.executeBatch({
        kernel: ECHO_KERNEL,
        setup: { mesh: meshBlob, mult: 1 },
        contextKey: 'lru-echo-1',
        jobs,
        estimatedLocalComputeMs: 1000,
        inputBytes: meshBlob.byteLength + 128,
        jobBytes: 128,
        outputBytes: 256,
        localCores: 1,
      })
      assert.equal(first.routing.remoteCompleted, 8)

      const afterWireBytes = await client.estimateWireInputBytes!({ mesh: meshBlob, mult: 2 })
      assert.ok(afterWireBytes < 1024, `cached blob must contribute 0 wire bytes (got ${afterWireBytes})`)

      // Interleave 2nd kernel (waterline-offsets) and 3rd kernel (rest-plan-drops) then warm-replay ECHO_KERNEL
      const wlKernel = {
        kernelId: SURFACE_KERNEL_IDS.waterlineOffsets,
        create: ECHO_KERNEL.create,
      } as unknown as ComputeKernel<unknown, unknown, unknown>
      await router.executeBatch({
        kernel: wlKernel,
        setup: { toolOffset: 1.5 },
        contextKey: 'wl-ctx',
        jobs: [
          { jobIndex: 0, payload: { shadow: [[{ X: 0, Y: 0 }, { X: 200000, Y: 0 }, { X: 200000, Y: 200000 }, { X: 0, Y: 200000 }]] } },
          { jobIndex: 1, payload: { shadow: [[{ X: 10000, Y: 10000 }, { X: 180000, Y: 10000 }, { X: 180000, Y: 180000 }, { X: 10000, Y: 180000 }]] } },
        ],
        estimatedLocalComputeMs: 1000,
        inputBytes: 512,
        outputBytes: 512,
      })

      // Warm replay of ECHO_KERNEL + concurrent ping (proves async COMPUTE_BATCH off messageChain)
      const [warmEcho, rtt] = await Promise.all([
        router.executeBatch({
          kernel: ECHO_KERNEL,
          setup: { mesh: meshBlob, mult: 1 },
          contextKey: 'lru-echo-1',
          jobs,
          estimatedLocalComputeMs: 1000,
          inputBytes: 128,
          jobBytes: 128,
          outputBytes: 256,
          localCores: 1,
        }),
        client.ping(),
      ])
      assert.equal(warmEcho.routing.meshBytesTransferred, 0, 'warm interleaved context must hit LRU with 0 reinstalls')
      assert.ok(rtt > 0)

      // Reverse-offload rejection check: fast 64-core host rejects slower 4-core daemon right after connect
      const initialTel = client.getTelemetry()
      const revGate = shouldOffloadToLan({
        estimatedLocalComputeMs: 500,
        inputBytes: 128,
        outputBytes: 128,
        localCores: 64,
        peer: initialTel,
      })
      assert.equal(revGate.offload, false)

      client.terminate()
    } finally {
      await lruDaemon.stop()
    }
  })

  await test('Node-20 compat (globalThis.WebSocket = undefined) connects and routes simulation:tiled Verify over LAN', async () => {
    const verifyDaemon = await spawnDaemon('verify-lan-token', 4)
    const savedWebSocket = globalThis.WebSocket
    try {
      // Simulate Node 20 environment lacking global WebSocket
      ;(globalThis as unknown as { WebSocket: unknown }).WebSocket = undefined

      const bridge = createLanWorkerRouterBridge()
      bridge.syncWsEndpoints([
        { id: 'ws-verify-node20', name: 'Verify Node', url: verifyDaemon.url, token: 'verify-lan-token' },
      ])
      await new Promise<void>((resolve, reject) => {
        const deadline = setTimeout(() => reject(new Error('timed out waiting for Node-20 WS peer')), 8000)
        const check = (): void => {
          const snap = extractLanTelemetrySnapshot(bridge)
          if (snap.length === 1 && snap[0].status === 'connected') {
            clearTimeout(deadline)
            resolve()
          }
        }
        bridge.onTelemetryChange(() => check())
        check()
      })

      const makeFeature = (
        id: string,
        operation: 'add' | 'subtract',
        profile: SketchProfile,
        zTop: number,
        zBottom: number,
      ): SketchFeature => ({
        id,
        name: id,
        kind: 'rect',
        folderId: null,
        sketch: { profile, origin: { x: 0, y: 0 }, orientationAngle: 0, dimensions: [], constraints: [] },
        operation,
        z_top: zTop,
        z_bottom: zBottom,
        authoringFace: 'top',
        visible: true,
        locked: false,
      })

      const base = newProject('VerifyLanTest', 'mm')
      base.stock = { ...base.stock, profile: rectProfile(0, 0, 60, 40), thickness: 10 }
      const featProj = projectWithFeatures(base, [
        makeFeature('base', 'add', rectProfile(0, 0, 60, 40), 10, 0),
        makeFeature('pocket-rect', 'subtract', rectProfile(10, 8, 22, 18), 10, 6),
        makeFeature('pocket-round', 'subtract', circleProfile(44, 22, 7.5), 10, 4),
      ])
      const opRough: Operation = {
        ...defaultOperationForTarget(featProj, 'pocket', 'rough', { source: 'features', featureIds: ['pocket-rect'] }, 0),
        id: 'op-rough',
        name: 'Rough',
        toolRef: 'tool-1',
        stockToLeaveRadial: 0.4,
        stockToLeaveAxial: 0.4,
      }
      const project: Project = {
        ...featProj,
        tools: [
          {
            id: 'tool-1',
            name: '4mm Flat',
            type: 'flat_endmill',
            diameter: 4,
            units: 'mm',
            vBitAngle: null,
            flutes: 2,
            material: 'carbide',
            defaultRpm: 18000,
            defaultFeed: 1500,
            defaultPlungeFeed: 400,
            defaultStepdown: 2,
            defaultStepover: 0.5,
            maxCutDepth: 20,
          },
        ],
        operations: [opRough],
      }
      const items: SimulationReplayItem[] = [
        {
          operationId: 'op-rough',
          operationName: 'Rough',
          toolRef: 'tool-1',
          toolType: 'flat_endmill',
          toolRadius: 2,
          vBitAngle: null,
          toolpath: {
            operationId: 'op-rough',
            moves: [
              { kind: 'cut', from: { x: 14, y: 12, z: 6.4 }, to: { x: 28, y: 12, z: 6.4 } },
              { kind: 'cut', from: { x: 14, y: 18, z: 6.4 }, to: { x: 28, y: 18, z: 6.4 } },
            ],
            bounds: null,
            warnings: [],
          },
        },
      ]

      const reference = await verifyAgainstModel({ project, items, detailCells: 140 })
      assert.equal(reference.status, 'verified')

      const lanVerify = await verifyAgainstModel({
        project,
        items,
        detailCells: 140,
        tiled: { lanBridge: bridge },
      })
      assert.equal(lanVerify.status, 'verified')
      assert.deepEqual(lanVerify.summary, reference.summary)
      assert.deepEqual(Array.from(lanVerify.cellClasses!), Array.from(reference.cellClasses!))

      const snap1 = extractLanTelemetrySnapshot(bridge)
      assert.equal(snap1.length, 1)
      assert.ok(snap1[0].meshBlobHits > 0, `expected remote simulation:tiled meshBlobHits > 0, got ${snap1[0].meshBlobHits}`)
      assert.ok(snap1[0].meshBytesSaved > 0, `expected remote simulation:tiled meshBytesSaved > 0, got ${snap1[0].meshBytesSaved}`)

      // Warm second pass reuses remote LRU contexts & cached blobs across all 4 simulation:tiled sub-kernels
      const lanVerifyWarm = await verifyAgainstModel({
        project,
        items,
        detailCells: 140,
        tiled: { lanBridge: bridge },
      })
      assert.equal(lanVerifyWarm.status, 'verified')
      const snap2 = extractLanTelemetrySnapshot(bridge)
      assert.ok(snap2[0].meshBlobHits >= snap1[0].meshBlobHits, 'warm Verify pass keeps remote blob hits intact')

      bridge.dispose()
    } finally {
      ;(globalThis as unknown as { WebSocket: typeof savedWebSocket }).WebSocket = savedWebSocket
      await verifyDaemon.stop()
    }
  })

  await test('Multi-epoch attachLanWebRtcWorkerHost isolates pools per epoch on COMPUTE_RELEASE and forwards benchmarkScore', async () => {
    const { coordinator, worker } = createMockSafariRtcPair(65536)
    const pin = '314159'
    const releasedPoolEpochs = new Set<number>()
    const mockWorkerFactory = (): NestedWorkerLike => {
      const installedEpochs = new Set<number>()
      const w: NestedWorkerLike = {
        onmessage: null,
        onmessageerror: null,
        onerror: null,
        postMessage(raw: unknown) {
          const msg = raw as { kind: string; epoch?: number; batchId?: number; jobs?: Array<{ jobIndex: number; payload: unknown }> }
          queueMicrotask(() => {
            if (msg.kind === 'install' && msg.epoch !== undefined) {
              installedEpochs.add(msg.epoch)
              w.onmessage?.({ data: { kind: 'installed', protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION, epoch: msg.epoch } })
            } else if (msg.kind === 'releaseContext' && msg.epoch !== undefined) {
              installedEpochs.delete(msg.epoch)
              releasedPoolEpochs.add(msg.epoch)
            } else if (msg.kind === 'batch' && msg.epoch !== undefined) {
              if (!installedEpochs.has(msg.epoch)) {
                w.onmessage?.({
                  data: {
                    kind: 'error',
                    epoch: msg.epoch,
                    batchId: msg.batchId,
                    phase: 'setup',
                    message: 'epoch context was released unexpectedly',
                  },
                })
                return
              }
              w.onmessage?.({
                data: {
                  kind: 'result',
                  epoch: msg.epoch,
                  batchId: msg.batchId,
                  results: (msg.jobs ?? []).map((j) => ({ jobIndex: j.jobIndex, payload: j.payload })),
                },
              })
            }
          })
        },
        terminate() {},
      }
      queueMicrotask(() => {
        w.onmessage?.({ data: { kind: 'ready', protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION } })
      })
      return w
    }

    const host = attachLanWebRtcWorkerHost({
      channel: worker,
      token: pin,
      cores: 4,
      workerFactory: mockWorkerFactory,
    })
    const client = createLanWebRtcClientPort({
      peerId: 'rtc-multi-epoch',
      channel: coordinator,
      token: pin,
      initialBandwidthBytesPerSec: 50 * 1024 * 1024,
    })
    const caps = await client.connect()
    assert.ok(
      typeof caps.benchmarkScore === 'number' && Number.isFinite(caps.benchmarkScore) && caps.benchmarkScore > 0,
      'WebRTC host capabilities must include benchmarkScore',
    )
    assert.equal(client.getTelemetry().benchmarkScore, caps.benchmarkScore)

    const replies: Array<{ kind: string; epoch?: number; batchId?: number; results?: Array<{ jobIndex: number; payload: unknown }>; message?: string }> = []
    client.onReply((r) => replies.push(r as typeof replies[number]))

    const waitForReply = async (pred: (r: typeof replies[number]) => boolean): Promise<typeof replies[number]> => {
      for (let i = 0; i < 200; i += 1) {
        const match = replies.find(pred)
        if (match) return match
        await new Promise((r) => setTimeout(r, 5))
      }
      throw new Error('timed out waiting for WebRTC reply')
    }

    // Install epoch 1 and epoch 2 of the SAME kernelId
    client.post({
      kind: 'install',
      kernelId: ECHO_KERNEL.kernelId,
      protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
      epoch: 1,
      setup: { mesh: new Float32Array(8), mult: 1 },
    }, [])
    await waitForReply((r) => r.kind === 'installed' && r.epoch === 1)

    client.post({
      kind: 'install',
      kernelId: ECHO_KERNEL.kernelId,
      protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
      epoch: 2,
      setup: { mesh: new Float32Array(8), mult: 2 },
    }, [])
    await waitForReply((r) => r.kind === 'installed' && r.epoch === 2)

    // Release epoch 1 -> must NOT release epoch 2's active pool!
    client.post({ kind: 'releaseContext', epoch: 1 }, [])
    await new Promise((r) => setTimeout(r, 15))
    assert.ok(releasedPoolEpochs.size >= 1)

    client.post({
      kind: 'batch',
      epoch: 2,
      batchId: 42,
      jobs: [{ jobIndex: 0, payload: { v: 123 } }],
    }, [])
    const batchReply = await waitForReply((r) => (r.kind === 'result' || r.kind === 'error') && r.epoch === 2 && r.batchId === 42)
    assert.equal(batchReply.kind, 'result', `epoch 2 must remain intact after releasing epoch 1 (got ${batchReply.message})`)
    assert.deepEqual(batchReply.results, [{ jobIndex: 0, payload: { v: 123 } }])

    client.terminate()
    host.dispose()
  })

  await test('wsTransport 80 MB/s + cold-blob amortization offloads 24 MiB Cold #1 -> PUT_BLOB -> Warm HAVE_BLOB hit while slow peer uploads 0 blobs', async () => {
    const blobDaemon = await spawnDaemon('amortize-blob-token', 4)
    try {
      const client = createLanWsClientPort({
        peerId: 'ws-amortize-peer',
        url: blobDaemon.url,
        token: 'amortize-blob-token',
        connectTimeoutMs: 5000,
      })
      await client.connect()
      assert.equal(
        client.getTelemetry().effectiveBandwidthBytesPerSec,
        80 * 1024 * 1024,
        'initial WS bandwidth must default to 80 MB/s',
      )

      const largeMesh = new Float32Array(6 * 1024 * 1024) // 24 MiB (< 32 MiB frame cap, > un-amortized threshold)
      for (let i = 0; i < 64; i += 1) largeMesh[i] = i + 1

      const breakdown = await client.estimateWireInputBreakdown!({ mesh: largeMesh, mult: 1 })
      assert.equal(breakdown.uncachedBlobBytes, largeMesh.byteLength)
      assert.ok(breakdown.inlineBytes < 256)

      const router = new LanCostModelRouter()
      router.registerPeer(client as unknown as LanPeerPort)
      const jobs = [
        { jobIndex: 0, payload: { v: 10 } },
        { jobIndex: 1, payload: { v: 20 } },
        { jobIndex: 2, payload: { v: 30 } },
      ]

      // Cold #1: localCores=1 vs 4-core daemon (~4.0x >= 1.5) amortizes 24 MiB -> PUT_BLOB upload succeeds
      const cold = await router.executeBatch({
        kernel: ECHO_KERNEL,
        setup: { mesh: largeMesh, mult: 2 },
        contextKey: 'amortize-cold-warm',
        jobs,
        estimatedLocalComputeMs: 550,
        inputBytes: largeMesh.byteLength + 128,
        jobBytes: 128,
        outputBytes: 256,
        localCores: 1,
      })
      assert.equal(cold.routing.remoteCompleted, 3)
      assert.ok(cold.routing.meshBytesTransferred >= largeMesh.byteLength)
      assert.equal(cold.routing.meshBlobHits, 0)

      // Warm #2 (different contextKey, same 24 MiB blob) -> HAVE_BLOB hit with 0 bytes transferred!
      const warm = await router.executeBatch({
        kernel: ECHO_KERNEL,
        setup: { mesh: largeMesh, mult: 3 },
        contextKey: 'amortize-warm-replay',
        jobs,
        estimatedLocalComputeMs: 550,
        inputBytes: largeMesh.byteLength + 128,
        jobBytes: 128,
        outputBytes: 256,
        localCores: 1,
      })
      assert.equal(warm.routing.remoteCompleted, 3)
      assert.equal(warm.routing.meshBytesTransferred, 0)
      assert.ok(warm.routing.meshBlobHits >= 1, `expected Warm HAVE_BLOB hit >= 1, got ${warm.routing.meshBlobHits}`)
      assert.ok(warm.routing.meshBytesSaved >= largeMesh.byteLength)

      // Slow peer / fast host (localCores=16 vs 4-core daemon => totalSpeedup < 1.0) with fresh uncached blob -> 0 uploads!
      const uncachedMesh = new Float32Array(6 * 1024 * 1024).fill(9.25)
      const slowHost = await router.executeBatch({
        kernel: ECHO_KERNEL,
        setup: { mesh: uncachedMesh, mult: 1 },
        contextKey: 'amortize-slow-reject',
        jobs,
        estimatedLocalComputeMs: 550,
        inputBytes: uncachedMesh.byteLength + 128,
        jobBytes: 128,
        outputBytes: 256,
        localCores: 16,
      })
      assert.equal(slowHost.routing.remoteDispatched, 0)
      assert.equal(slowHost.routing.localDispatched, 3)
      assert.equal(slowHost.routing.meshBytesTransferred, 0)

      client.terminate()
    } finally {
      await blobDaemon.stop()
    }
  })

  console.log(`\n${passed} passed, ${failed} failed`)
  if (failed > 0) process.exit(1)
}

void run()
