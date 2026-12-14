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
 * Unit tests for LAN cluster protocol: LZ4 codec bounds/fuzz, binary framing
 * pre-allocation guards, WebCrypto HMAC-SHA256 auth + post-handshake monotonic
 * `seq` + MAC trailers, SHA-256 `PUT_BLOB` verification & cache deduplication,
 * 64 KiB SCTP chunking, `COMPUTE_RESULT` bijectivity/finite-number validation,
 * and `LanCostModelRouter` break-even & hedged fallback gates.
 */

import assert from 'node:assert/strict'
import type { ComputeKernel, ComputeWorkerPort, ComputeWorkerReply } from '../computePool/protocol'
import { COMPUTE_POOL_PROTOCOL_VERSION, getRegisteredComputeKernel } from '../computePool/protocol'
import { SURFACE_KERNEL_IDS } from '../toolpaths/surfaceParallelKernels'
import '../toolpaths/surfaceParallelKernels'
import {
  MODEL_TARGET_STRIP_KERNEL_ID,
  TILED_REPLAY_KERNEL_ID,
} from '../simulation/simulationPoolHost'
import '../simulation/tiledReplay'
import {
  compressLz4Block,
  decodeLz4Frame,
  decompressLz4Block,
  encodeLz4Frame,
} from './lz4Codec'
import {
  LAN_CHUNK_HEADER_BYTES,
  LAN_CHUNK_MAGIC,
  LAN_FRAME_FLAG_AUTHENTICATED,
  LAN_FRAME_MAGIC,
  LAN_OPCODES,
  LAN_PROTOCOL_BUILD_HASH,
  LAN_PROTOCOL_VERSION,
  LAN_SCTP_CHUNK_BYTES,
  LanBlobCache,
  LanChunkReassembler,
  chunkLanFrame,
  computeLanAuthMac,
  decodeLanFrameHeader,
  decodeLanMessage,
  decodeStructuredBinary,
  deriveLanSessionMacKey,
  encodeLanMessage,
  encodeStructuredBinary,
  extractSetupBlobs,
  hydrateSetupBlobs,
  randomChallengeNonce,
  sha256Hex,
  verifyLanAuthMac,
} from './protocol'
import {
  LanCostModelRouter,
  type LanPeerPort,
  type LanPeerTelemetry,
  shouldOffloadToLan,
} from './costModelRouter'
import { createLanWebRtcClientPort, type RTCDataChannelLike } from './webrtcTransport'
import { createLanWsClientPort, type LanWebSocketLike } from './wsTransport'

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

function mulberry32(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function makeFakeLanPeer(options: {
  readonly peerId: string
  readonly rttMs: number
  readonly bandwidthBytesPerSec: number
  readonly cores?: number
  readonly failOnBatch?: boolean
  readonly hangOnBatch?: boolean
  readonly shouldHang?: () => boolean
  readonly onInstall?: (kernelId: string, epoch: number) => void
  readonly onHangBatchCaptured?: (emitStaleReply: () => void) => void
  readonly customBatchResults?: (
    jobs: readonly { readonly jobIndex: number; readonly payload: { readonly x: number } }[],
  ) => readonly { readonly jobIndex: number; readonly payload: unknown }[]
}): LanPeerPort<{ readonly mesh: Float32Array; readonly scale: number }, { readonly x: number }, number> {
  let replyHandler: ((reply: ComputeWorkerReply<number>) => void) | null = null
  let failureHandler: ((err: Error) => void) | null = null
  let connected = true
  let installedScale = 1
  const blobCache = new LanBlobCache()

  return {
    peerId: options.peerId,
    label: options.peerId,
    get connected() {
      return connected
    },
    getTelemetry(): LanPeerTelemetry {
      return {
        peerId: options.peerId,
        label: options.peerId,
        cores: options.cores ?? 8,
        hasGpu: false,
        rttMs: options.rttMs,
        effectiveBandwidthBytesPerSec: options.bandwidthBytesPerSec,
        remoteThroughputFactor: 4,
        healthy: connected,
        consecutiveFailures: 0,
        circuitOpenUntilMs: 0,
        meshBytesTransferred: 0,
        meshBytesSaved: 0,
        meshBlobHits: 0,
      }
    },
    async prepareInstall(setup) {
      const { dehydratedSetup, blobs } = await extractSetupBlobs(setup, 1024)
      let meshBytesTransferred = 0
      let meshBytesSaved = 0
      let meshBlobHits = 0
      for (const [hash, data] of blobs) {
        if (blobCache.has(hash)) {
          meshBlobHits += 1
          meshBytesSaved += data.byteLength
        } else {
          blobCache.put(hash, data)
          meshBytesTransferred += data.byteLength
        }
      }
      return {
        preparedSetup: dehydratedSetup as typeof setup,
        meshBytesTransferred,
        meshBytesSaved,
        meshBlobHits,
      }
    },
    post(message) {
      if (message.kind === 'install') {
        options.onInstall?.(message.kernelId, message.epoch)
        const hydrated = hydrateSetupBlobs(message.setup, blobCache) as {
          readonly mesh: Float32Array
          readonly scale: number
        }
        installedScale = hydrated.scale
        queueMicrotask(() => {
          replyHandler?.({
            kind: 'installed',
            protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
            epoch: message.epoch,
          })
        })
      } else if (message.kind === 'batch') {
        if (options.hangOnBatch || options.shouldHang?.()) {
          options.onHangBatchCaptured?.(() => {
            replyHandler?.({
              kind: 'result',
              epoch: message.epoch,
              batchId: message.batchId,
              results: message.jobs.map((job) => ({
                jobIndex: job.jobIndex,
                payload: -999,
              })),
            })
          })
          return
        }
        if (options.failOnBatch) {
          connected = false
          queueMicrotask(() => {
            failureHandler?.(new Error('simulated peer drop'))
          })
          return
        }
        queueMicrotask(() => {
          const results = options.customBatchResults
            ? options.customBatchResults(message.jobs) as readonly { readonly jobIndex: number; readonly payload: number }[]
            : message.jobs.map((job) => ({
                jobIndex: job.jobIndex,
                payload: job.payload.x * installedScale,
              }))
          replyHandler?.({
            kind: 'result',
            epoch: message.epoch,
            batchId: message.batchId,
            results,
          })
        })
      }
    },
    onReply(handler) {
      replyHandler = handler
    },
    onFailure(handler) {
      failureHandler = handler
    },
    terminate() {
      connected = false
    },
  } satisfies LanPeerPort<{ readonly mesh: Float32Array; readonly scale: number }, { readonly x: number }, number> &
    ComputeWorkerPort<{ readonly mesh: Float32Array; readonly scale: number }, { readonly x: number }, number>
}

async function run(): Promise<void> {
  console.log('\nLAN cluster protocol, LZ4, auth, blob cache & cost-model router')

  await test('LZ4 block & frame round-trip edge cases and deterministic fuzzing', () => {
    const empty = new Uint8Array(0)
    assert.deepEqual(decodeLz4Frame(encodeLz4Frame(empty)), empty)

    const tiny = new Uint8Array([1, 2, 3, 4, 5])
    assert.deepEqual(decompressLz4Block(compressLz4Block(tiny), tiny.length), tiny)
    assert.deepEqual(decodeLz4Frame(encodeLz4Frame(tiny)), tiny)

    const repetitive = new Uint8Array(64 * 1024)
    for (let i = 0; i < repetitive.length; i += 1) {
      repetitive[i] = (i % 17) ^ 0x5a
    }
    const frame = encodeLz4Frame(repetitive)
    assert.ok(frame.byteLength < repetitive.byteLength / 3, 'repetitive buffer must compress >3x')
    assert.deepEqual(decodeLz4Frame(frame), repetitive)

    const rng = mulberry32(0x1337beef)
    for (let iter = 0; iter < 40; iter += 1) {
      const size = Math.floor(rng() * 8192)
      const buf = new Uint8Array(size)
      const mode = iter % 3
      for (let i = 0; i < size; i += 1) {
        if (mode === 0) buf[i] = Math.floor(rng() * 256)
        else if (mode === 1) buf[i] = i % 13
        else buf[i] = rng() < 0.7 ? 0xaa : Math.floor(rng() * 256)
      }
      const encoded = encodeLz4Frame(buf)
      const decoded = decodeLz4Frame(encoded)
      assert.deepEqual(decoded, buf, `fuzz mismatch at iter=${iter}, size=${size}`)
    }
  })

  await test('LZ4 rejects oversized claims and malformed/corrupt blocks before allocation', () => {
    const forged = new Uint8Array(16)
    const view = new DataView(forged.buffer)
    view.setUint32(0, 0x4c5a3431, false)
    view.setUint8(4, 1)
    view.setUint32(5, 0x7fffffff, true)
    view.setUint32(9, 3, true)
    assert.throws(() => decodeLz4Frame(forged, 1024 * 1024), /exceeds max/)

    const badOffset = new Uint8Array([0x10, 0x41, 0x00, 0x00])
    assert.throws(() => decompressLz4Block(badOffset, 10), /invalid match offset/)

    const oobOffset = new Uint8Array([0x10, 0x41, 0x05, 0x00])
    assert.throws(() => decompressLz4Block(oobOffset, 10), /invalid match offset/)

    const valid = encodeLz4Frame(new Uint8Array(256).fill(42))
    assert.throws(() => decodeLz4Frame(valid.subarray(0, valid.length - 1)), /mismatch|truncated/)
  })

  await test('Binary wire framing rejects oversized length header before allocation and preserves typed arrays', () => {
    const oversizedHeader = new Uint8Array(64)
    const hdrView = new DataView(oversizedHeader.buffer)
    hdrView.setUint32(0, LAN_FRAME_MAGIC, false)
    hdrView.setUint16(4, LAN_PROTOCOL_VERSION, true)
    hdrView.setUint8(6, LAN_OPCODES.PING)
    hdrView.setUint8(7, 0)
    hdrView.setUint32(8, 0x7fffffff, true)
    hdrView.setUint32(12, 0x7fffffff, true)
    assert.throws(() => decodeLanFrameHeader(oversizedHeader), /exceeds max/)

    const badVer = encodeLanMessage({ opcode: LAN_OPCODES.PING, seq: 1, sentAtMs: 123.5 })
    new DataView(badVer.buffer).setUint16(4, 99, true)
    assert.throws(() => decodeLanMessage(badVer), /unsupported wire protocol version/)

    const payload = {
      f32: new Float32Array([1.5, -2.25, Number.NaN, Number.POSITIVE_INFINITY]),
      f64: new Float64Array([-0, Math.PI, Number.NEGATIVE_INFINITY]),
      i32: new Int32Array([-100, 0, 100]),
      u16: new Uint16Array([0, 65535]),
      missing: undefined,
      nested: [{ ok: true, label: 'PureCutCNC' }],
    }
    const decoded = decodeStructuredBinary(encodeStructuredBinary(payload)) as typeof payload
    assert.ok(decoded.f32 instanceof Float32Array)
    assert.ok(Number.isNaN(decoded.f32[2]))
    assert.equal(decoded.f32[3], Number.POSITIVE_INFINITY)
    assert.ok(Object.is(decoded.f64[0], -0))
    assert.equal(decoded.f64[1], Math.PI)
    assert.equal(decoded.f64[2], Number.NEGATIVE_INFINITY)
    assert.deepEqual(Array.from(decoded.i32), [-100, 0, 100])
    assert.deepEqual(Array.from(decoded.u16), [0, 65535])
    assert.equal(decoded.missing, undefined)
    assert.deepEqual(decoded.nested, [{ ok: true, label: 'PureCutCNC' }])
  })

  await test('Post-handshake authenticated framing enforces monotonic seq and HMAC-SHA256', async () => {
    const challengeNonce = randomChallengeNonce(32)
    const clientNonce = randomChallengeNonce(32)
    const macKey = await deriveLanSessionMacKey('super-secret-token', challengeNonce, clientNonce)

    const msg = { opcode: LAN_OPCODES.PING, seq: 7, sentAtMs: 42.5 } as const
    const authFrame1 = await encodeLanMessage(msg, { macKey, seq: 1 })
    const header = decodeLanFrameHeader(authFrame1)
    assert.notEqual(header.flags & LAN_FRAME_FLAG_AUTHENTICATED, 0)

    let observedSeq = -1
    const decoded1 = await decodeLanMessage(authFrame1, {
      macKey,
      expectedMinSeq: 1,
      onSeq: (seq) => {
        observedSeq = seq
      },
    })
    assert.equal(observedSeq, 1)
    assert.deepEqual(decoded1, msg)

    // Replay with seq=1 when expectedMinSeq=2 must fail.
    await assert.rejects(
      () => decodeLanMessage(authFrame1, { macKey, expectedMinSeq: 2 }),
      /replayed or out-of-order/,
    )

    // Tampered payload byte must fail HMAC verification.
    const tampered = authFrame1.slice()
    tampered[18] ^= 0xff
    await assert.rejects(
      () => decodeLanMessage(tampered, { macKey, expectedMinSeq: 1 }),
      /HMAC verification failed/,
    )

    // Downgrade (unauthenticated frame when macKey is provided) must fail.
    const unauth = encodeLanMessage(msg)
    await assert.rejects(
      () => decodeLanMessage(unauth, { macKey, expectedMinSeq: 1 }),
      /unauthenticated frame/,
    )

    // Decoding authenticated frame without macKey must fail.
    assert.throws(() => decodeLanMessage(authFrame1), /requires macKey/)
  })

  await test('64 KiB SCTP chunking and out-of-order reassembly stay within 65536 bytes', () => {
    const big = new Uint8Array(256 * 1024)
    for (let i = 0; i < big.length; i += 1) big[i] = (i * 7 + 13) & 0xff
    const chunks = chunkLanFrame(big, 42, LAN_SCTP_CHUNK_BYTES)
    assert.ok(chunks.length >= 4)
    for (const chunk of chunks) {
      assert.ok(chunk.byteLength <= LAN_SCTP_CHUNK_BYTES, `chunk ${chunk.byteLength} > 64 KiB`)
    }
    const reassembler = new LanChunkReassembler()
    let assembled: Uint8Array | null = null
    for (let i = chunks.length - 1; i >= 0; i -= 1) {
      assembled = reassembler.push(chunks[i])
    }
    assert.ok(assembled !== null)
    assert.deepEqual(assembled, big)
  })

  await test('WebCrypto HMAC-SHA256 rejects wrong token, tampered MAC, and buildHash mismatch', async () => {
    const nonce = randomChallengeNonce(32)
    const clientNonce = randomChallengeNonce(32)
    const validMac = await computeLanAuthMac({
      token: '482910',
      challengeNonce: nonce,
      clientNonce,
      protocolVersion: LAN_PROTOCOL_VERSION,
      buildHash: LAN_PROTOCOL_BUILD_HASH,
      role: 'coordinator',
    })
    assert.equal(
      await verifyLanAuthMac(
        {
          token: '482910',
          challengeNonce: nonce,
          clientNonce,
          protocolVersion: LAN_PROTOCOL_VERSION,
          buildHash: LAN_PROTOCOL_BUILD_HASH,
          role: 'coordinator',
        },
        validMac,
      ),
      true,
    )
    assert.equal(
      await verifyLanAuthMac(
        {
          token: '999999',
          challengeNonce: nonce,
          clientNonce,
          protocolVersion: LAN_PROTOCOL_VERSION,
          buildHash: LAN_PROTOCOL_BUILD_HASH,
          role: 'coordinator',
        },
        validMac,
      ),
      false,
      'wrong token must be rejected',
    )
    const tampered = validMac.slice()
    tampered[0] ^= 0xff
    assert.equal(
      await verifyLanAuthMac(
        {
          token: '482910',
          challengeNonce: nonce,
          clientNonce,
          protocolVersion: LAN_PROTOCOL_VERSION,
          buildHash: LAN_PROTOCOL_BUILD_HASH,
          role: 'coordinator',
        },
        tampered,
      ),
      false,
      'tampered MAC must be rejected',
    )
    assert.equal(
      await verifyLanAuthMac(
        {
          token: '482910',
          challengeNonce: nonce,
          clientNonce,
          protocolVersion: LAN_PROTOCOL_VERSION,
          buildHash: 'wrong-build-hash',
          role: 'coordinator',
        },
        validMac,
      ),
      false,
      'mismatched buildHash must be rejected',
    )
  })

  await test('SHA-256 LanBlobCache putVerified rejects hash mismatch and deduplicates verified setups', async () => {
    const cache = new LanBlobCache(1024)
    const b1 = new Uint8Array(600).fill(1)
    const b2 = new Uint8Array(600).fill(2)
    const h1 = await sha256Hex(b1)
    const h2 = await sha256Hex(b2)

    assert.equal(await cache.putVerified(h2, b1), false, 'mismatched SHA-256 must be rejected')
    assert.equal(cache.has(h2), false, 'rejected blob must NOT be inserted into cache')

    assert.equal(await cache.putVerified(h1, b1), true)
    assert.equal(cache.has(h1), true)
    assert.equal(await cache.putVerified(h2, b2), true)
    assert.equal(cache.has(h1), false, 'oldest blob must evict when exceeding maxBytes')
    assert.equal(cache.has(h2), true)
    assert.equal(cache.stats().evictions, 1)

    const mesh = new Float32Array(8192).fill(3.25)
    const peer = makeFakeLanPeer({
      peerId: 'peer-cache',
      rttMs: 1,
      bandwidthBytesPerSec: 100 * 1024 * 1024,
    })
    const router = new LanCostModelRouter()
    router.registerPeer(peer as unknown as LanPeerPort)
    const kernel: ComputeKernel<{ readonly mesh: Float32Array; readonly scale: number }, { readonly x: number }, number> = {
      kernelId: 'test:mesh-scale',
      create(setup) {
        return {
          run(jobs) {
            return jobs.map((j) => ({ jobIndex: j.jobIndex, payload: j.payload.x * setup.scale }))
          },
        }
      },
    }
    const jobs = [{ jobIndex: 0, payload: { x: 2 } }, { jobIndex: 1, payload: { x: 5 } }]
    const first = await router.executeBatch({
      kernel,
      setup: { mesh, scale: 2 },
      contextKey: 'op-1',
      jobs,
      estimatedLocalComputeMs: 500,
      inputBytes: 32 * 1024,
      outputBytes: 512,
    })
    assert.ok(first.routing.meshBytesTransferred > 0, 'first operation transfers mesh blob')

    const second = await router.executeBatch({
      kernel,
      setup: { mesh, scale: 3 },
      contextKey: 'op-2',
      jobs,
      estimatedLocalComputeMs: 500,
      inputBytes: 64,
      outputBytes: 512,
    })
    assert.equal(second.routing.meshBytesTransferred, 0, 'second operation on same SHA-256 sends 0 mesh bytes')
    assert.ok(second.routing.meshBlobHits >= 1)
    assert.deepEqual(second.results.map((r) => r.payload), [6, 15])
  })

  await test('Cost-model anti-slowdown gate blocks slow/tiny jobs and offloads heavy jobs', async () => {
    const slowLinkDecision = shouldOffloadToLan({
      estimatedLocalComputeMs: 10,
      inputBytes: 64 * 1024,
      outputBytes: 4 * 1024,
      peer: {
        peerId: 'slow-wifi',
        label: 'Slow WiFi',
        cores: 8,
        hasGpu: false,
        rttMs: 80,
        effectiveBandwidthBytesPerSec: 500 * 1024,
        remoteThroughputFactor: 4,
        healthy: true,
        consecutiveFailures: 0,
        circuitOpenUntilMs: 0,
        meshBytesTransferred: 0,
        meshBytesSaved: 0,
        meshBlobHits: 0,
      },
    })
    assert.equal(slowLinkDecision.offload, false, 'slow 500 KB/s + 80ms RTT must NOT offload 10ms task')

    const constrainedWifiPeer = makeFakeLanPeer({
      peerId: 'wifi-peer',
      rttMs: 40,
      bandwidthBytesPerSec: 2 * 1024 * 1024,
    })
    const router = new LanCostModelRouter()
    router.registerPeer(constrainedWifiPeer as unknown as LanPeerPort)
    const kernel: ComputeKernel<{ readonly mesh: Float32Array; readonly scale: number }, { readonly x: number }, number> = {
      kernelId: 'test:gate',
      create(setup) {
        return {
          run(jobs) {
            return jobs.map((j) => ({ jobIndex: j.jobIndex, payload: j.payload.x * setup.scale }))
          },
        }
      },
    }
    const setup = { mesh: new Float32Array(16), scale: 2 }
    const jobs = [{ jobIndex: 0, payload: { x: 1 } }, { jobIndex: 1, payload: { x: 2 } }, { jobIndex: 2, payload: { x: 3 } }]

    const smallRun = await router.executeBatch({
      kernel,
      setup,
      contextKey: 'small',
      jobs,
      estimatedLocalComputeMs: 15,
      inputBytes: 1024,
      outputBytes: 512,
    })
    assert.equal(smallRun.routing.remoteDispatched, 0, 'small 15ms job must stay 100% local')

    const heavyRun = await router.executeBatch({
      kernel,
      setup,
      contextKey: 'heavy',
      jobs,
      estimatedLocalComputeMs: 4000,
      inputBytes: 2048,
      outputBytes: 1024,
    })
    assert.ok(heavyRun.routing.remoteDispatched > 0, 'heavy 4000ms job must offload')
    assert.deepEqual(heavyRun.results.map((r) => r.payload), [2, 4, 6])
  })

  await test('Coordinator rejects non-bijective, NaN, and kernel-rejected COMPUTE_RESULT payloads and recovers locally', async () => {
    const scenarios = [
      {
        name: 'duplicate jobIndex',
        mutate: (jobs: readonly { readonly jobIndex: number; readonly payload: { readonly x: number } }[]) => [
          { jobIndex: jobs[0].jobIndex, payload: 999 },
          { jobIndex: jobs[0].jobIndex, payload: 999 },
        ],
      },
      {
        name: 'unassigned jobIndex',
        mutate: () => [{ jobIndex: 9999, payload: 123 }],
      },
      {
        name: 'NaN result coordinate',
        mutate: (jobs: readonly { readonly jobIndex: number; readonly payload: { readonly x: number } }[]) =>
          jobs.map((j) => ({ jobIndex: j.jobIndex, payload: Number.NaN })),
      },
      {
        name: 'kernel.validateResult rejection',
        mutate: (jobs: readonly { readonly jobIndex: number; readonly payload: { readonly x: number } }[]) =>
          jobs.map((j) => ({ jobIndex: j.jobIndex, payload: -1 })),
      },
    ]

    for (const scenario of scenarios) {
      const badPeer = makeFakeLanPeer({
        peerId: `bad-${scenario.name}`,
        rttMs: 1,
        bandwidthBytesPerSec: 100 * 1024 * 1024,
        customBatchResults: scenario.mutate,
      })
      const router = new LanCostModelRouter({ circuitCooldownMs: 5_000 })
      router.registerPeer(badPeer as unknown as LanPeerPort)
      const kernel: ComputeKernel<{ readonly mesh: Float32Array; readonly scale: number }, { readonly x: number }, number> = {
        kernelId: 'test:validate',
        validateResult(res) {
          return typeof res.payload === 'number' && res.payload >= 0
        },
        create(setup) {
          return {
            run(jobs) {
              return jobs.map((j) => ({ jobIndex: j.jobIndex, payload: j.payload.x * setup.scale }))
            },
          }
        },
      }
      const jobs = [
        { jobIndex: 0, payload: { x: 3 } },
        { jobIndex: 1, payload: { x: 5 } },
        { jobIndex: 2, payload: { x: 7 } },
      ]
      const outcome = await router.executeBatch({
        kernel,
        setup: { mesh: new Float32Array(16), scale: 10 },
        contextKey: scenario.name,
        jobs,
        estimatedLocalComputeMs: 2000,
        inputBytes: 1024,
        outputBytes: 512,
        minHedgeDelayMs: 200,
      })
      assert.equal(outcome.routing.fallbackToLocal, true, `${scenario.name}: must fall back to local`)
      assert.deepEqual(outcome.results.map((r) => r.payload), [30, 50, 70], `${scenario.name}: local parity`)
      const tel = router.getPeerTelemetry(`bad-${scenario.name}`)!
      assert.equal(tel.healthy, false, `${scenario.name}: must trip circuit breaker`)
      assert.ok(tel.consecutiveFailures >= 1)
    }
  })

  await test('Degraded/dropped peer triggers automatic hedged local fallback with identical results', async () => {
    const flakyPeer = makeFakeLanPeer({
      peerId: 'flaky-peer',
      rttMs: 1,
      bandwidthBytesPerSec: 50 * 1024 * 1024,
      failOnBatch: true,
    })
    const router = new LanCostModelRouter()
    router.registerPeer(flakyPeer as unknown as LanPeerPort)
    const kernel: ComputeKernel<{ readonly mesh: Float32Array; readonly scale: number }, { readonly x: number }, number> = {
      kernelId: 'test:fallback',
      create(setup) {
        return {
          run(jobs) {
            return jobs.map((j) => ({ jobIndex: j.jobIndex, payload: j.payload.x * setup.scale }))
          },
        }
      },
    }
    const setup = { mesh: new Float32Array(16), scale: 4 }
    const jobs = [
      { jobIndex: 0, payload: { x: 10 } },
      { jobIndex: 1, payload: { x: 20 } },
      { jobIndex: 2, payload: { x: 30 } },
    ]
    const outcome = await router.executeBatch({
      kernel,
      setup,
      contextKey: 'fallback-op',
      jobs,
      estimatedLocalComputeMs: 2000,
      inputBytes: 1024,
      outputBytes: 512,
      minHedgeDelayMs: 50,
    })
    assert.equal(outcome.routing.fallbackToLocal, true)
    assert.deepEqual(outcome.results.map((r) => r.payload), [40, 80, 120])
    const telemetry = router.getPeerTelemetry('flaky-peer')!
    assert.equal(telemetry.healthy, false)
    assert.ok(telemetry.circuitOpenUntilMs > Date.now())
  })

  await test('LanChunkReassembler rejects spoofed totalChunks without heap amplification or evicting pending entries', () => {
    let nowMs = 1_000
    const reassembler = new LanChunkReassembler(1024, 2, 30_000, undefined, () => nowMs)
    const msg1 = new Uint8Array(90).fill(0x11)
    const msg2 = new Uint8Array(90).fill(0x22)
    const chunks1 = chunkLanFrame(msg1, 10, 66)
    const chunks2 = chunkLanFrame(msg2, 11, 66)
    assert.equal(chunks1.length, 2)
    assert.equal(chunks2.length, 2)

    assert.equal(reassembler.push(chunks1[0]), null)
    assert.equal(reassembler.push(chunks2[0]), null)
    assert.equal(reassembler.getPendingCount(), 2)

    const makeRawChunk = (msgId: number, idx: number, total: number, payloadLen: number): Uint8Array => {
      const pkt = new Uint8Array(LAN_CHUNK_HEADER_BYTES + payloadLen)
      const view = new DataView(pkt.buffer)
      view.setUint32(0, LAN_CHUNK_MAGIC, false)
      view.setUint32(4, msgId, true)
      view.setUint32(8, idx, true)
      view.setUint32(12, total, true)
      return pkt
    }

    assert.throws(
      () => reassembler.push(makeRawChunk(999, 0, 2_097_153, 1)),
      RangeError,
      'oversized totalChunks must be rejected before touching pending map',
    )
    assert.throws(
      () => reassembler.push(makeRawChunk(998, 0, 2, 0)),
      /empty chunk payload/,
      'empty multi-chunk frame must be rejected before touching pending map',
    )
    assert.throws(
      () => reassembler.push(makeRawChunk(997, 0, 0, 4)),
      /invalid chunk index/,
    )
    assert.equal(reassembler.getPendingCount(), 2, 'malformed chunks must NOT evict valid pending messages')

    assert.deepEqual(reassembler.push(chunks1[1]), msg1)
    assert.deepEqual(reassembler.push(chunks2[1]), msg2)
    assert.equal(reassembler.getPendingCount(), 0)
    assert.equal(reassembler.getBufferedBytes(), 0)

    const defaultCap = new LanChunkReassembler(undefined, 2, 30_000, undefined, () => nowMs)
    assert.equal(defaultCap.push(makeRawChunk(777, 0, 2_097_153, 1)), null)
    assert.equal(defaultCap.getPendingCount(), 1)
    assert.equal(defaultCap.getBufferedBytes(), 1)
    nowMs += 31_000
    assert.deepEqual(defaultCap.push(makeRawChunk(778, 0, 1, 2)), new Uint8Array([0, 0]))
    assert.equal(defaultCap.push(makeRawChunk(779, 0, 2, 3)), null)
    assert.equal(defaultCap.getPendingCount(), 1)
    assert.equal(defaultCap.getBufferedBytes(), 3)
  })

  await test('Hung peer trips hedgeTimer, increments consecutiveFailures & circuit breaker without corrupting subsequent batches', async () => {
    let hangMode = true
    let nowMs = 1_000_000
    const staleReplyEmitters: Array<() => void> = []

    const peer = makeFakeLanPeer({
      peerId: 'hung-peer',
      rttMs: 1,
      bandwidthBytesPerSec: 50 * 1024 * 1024,
      shouldHang: () => hangMode,
      onHangBatchCaptured: (emit) => {
        staleReplyEmitters.push(emit)
      },
    })
    const router = new LanCostModelRouter({ circuitCooldownMs: 5_000, now: () => nowMs })
    router.registerPeer(peer as unknown as LanPeerPort)

    const kernel: ComputeKernel<{ readonly mesh: Float32Array; readonly scale: number }, { readonly x: number }, number> = {
      kernelId: 'test:hung-hedge',
      create(setup) {
        return {
          run(jobs) {
            return jobs.map((j) => ({ jobIndex: j.jobIndex, payload: j.payload.x * setup.scale }))
          },
        }
      },
    }
    const jobs = [
      { jobIndex: 0, payload: { x: 2 } },
      { jobIndex: 1, payload: { x: 4 } },
      { jobIndex: 2, payload: { x: 6 } },
    ]
    const setup1 = { mesh: new Float32Array(16), scale: 3 }
    const out1 = await router.executeBatch({
      kernel,
      setup: setup1,
      contextKey: 'hung-op-1',
      jobs,
      estimatedLocalComputeMs: 2000,
      inputBytes: 1024,
      outputBytes: 512,
      minHedgeDelayMs: 25,
    })
    assert.equal(out1.routing.fallbackToLocal, true)
    assert.ok(out1.routing.hedgedCompleted > 0)
    assert.deepEqual(out1.results.map((r) => r.payload), [6, 12, 18])

    const telAfterTimeout = router.getPeerTelemetry('hung-peer')!
    assert.equal(telAfterTimeout.consecutiveFailures, 1, 'hedge timeout must increment consecutiveFailures')
    assert.equal(telAfterTimeout.healthy, false)
    assert.equal(telAfterTimeout.circuitOpenUntilMs, 1_005_000)

    nowMs = 1_001_000
    const out2 = await router.executeBatch({
      kernel,
      setup: setup1,
      contextKey: 'hung-op-2',
      jobs,
      estimatedLocalComputeMs: 2000,
      inputBytes: 1024,
      outputBytes: 512,
      minHedgeDelayMs: 25,
    })
    assert.equal(out2.routing.remoteDispatched, 0, 'open circuit breaker must keep batch 2 local')
    assert.deepEqual(out2.results.map((r) => r.payload), [6, 12, 18])

    assert.ok(staleReplyEmitters.length >= 1, 'hung batch 1 reply emitter must be captured')
    nowMs = 1_010_000
    hangMode = false
    router.recordPeerRecovered('hung-peer')
    for (const emit of staleReplyEmitters) emit()
    const out3 = await router.executeBatch({
      kernel,
      setup: { mesh: new Float32Array(16), scale: 7 },
      contextKey: 'recovered-op-3',
      jobs,
      estimatedLocalComputeMs: 2000,
      inputBytes: 1024,
      outputBytes: 512,
      minHedgeDelayMs: 200,
    })
    for (const emit of staleReplyEmitters) emit()
    assert.ok(out3.routing.remoteCompleted > 0, 'recovered peer must execute batch 3 remotely')
    assert.deepEqual(out3.results.map((r) => r.payload), [14, 28, 42])
  })

  await test('AbortSignal cancels in-flight routed batch promptly without blaming peer', async () => {
    const peer = makeFakeLanPeer({
      peerId: 'abort-peer',
      rttMs: 1,
      bandwidthBytesPerSec: 50 * 1024 * 1024,
      hangOnBatch: true,
    })
    const router = new LanCostModelRouter()
    router.registerPeer(peer as unknown as LanPeerPort)
    const kernel: ComputeKernel<{ readonly mesh: Float32Array; readonly scale: number }, { readonly x: number }, number> = {
      kernelId: 'test:abort',
      create(setup) {
        return {
          run(jobs) {
            return jobs.map((j) => ({ jobIndex: j.jobIndex, payload: j.payload.x * setup.scale }))
          },
        }
      },
    }
    const ac = new AbortController()
    setTimeout(() => ac.abort(), 15)
    const t0 = Date.now()
    await assert.rejects(
      router.executeBatch({
        kernel,
        setup: { mesh: new Float32Array(16), scale: 2 },
        contextKey: 'abort-ctx',
        jobs: [{ jobIndex: 0, payload: { x: 1 } }, { jobIndex: 1, payload: { x: 2 } }],
        estimatedLocalComputeMs: 2000,
        inputBytes: 1024,
        outputBytes: 512,
        minHedgeDelayMs: 5_000,
        signal: ac.signal,
      }),
      (err: unknown) => err instanceof Error && err.name === 'AbortError',
    )
    const elapsedMs = Date.now() - t0
    assert.ok(elapsedMs < 1000, `abort took ${elapsedMs}ms instead of cancelling promptly`)
    assert.equal(router.getPeerTelemetry('abort-peer')!.consecutiveFailures, 0)
  })

  await test('Kernel switches re-install setup even when contextKey matches', async () => {
    const installedKernels: string[] = []
    const peer = makeFakeLanPeer({
      peerId: 'kernel-switch-peer',
      rttMs: 1,
      bandwidthBytesPerSec: 50 * 1024 * 1024,
      onInstall: (kernelId) => installedKernels.push(kernelId),
    })
    const router = new LanCostModelRouter()
    router.registerPeer(peer as unknown as LanPeerPort)
    const kernelA: ComputeKernel<{ readonly mesh: Float32Array; readonly scale: number }, { readonly x: number }, number> = {
      kernelId: 'test:kernel-a',
      create(setup) {
        return { run: (jobs) => jobs.map((j) => ({ jobIndex: j.jobIndex, payload: j.payload.x * setup.scale })) }
      },
    }
    const kernelB: ComputeKernel<{ readonly mesh: Float32Array; readonly scale: number }, { readonly x: number }, number> = {
      kernelId: 'test:kernel-b',
      create(setup) {
        return { run: (jobs) => jobs.map((j) => ({ jobIndex: j.jobIndex, payload: j.payload.x * setup.scale })) }
      },
    }
    const sharedSetup = { mesh: new Float32Array(16), scale: 5 }
    const jobs = [{ jobIndex: 0, payload: { x: 2 } }, { jobIndex: 1, payload: { x: 3 } }]
    await router.executeBatch({
      kernel: kernelA,
      setup: sharedSetup,
      contextKey: 'same-ctx',
      jobs,
      estimatedLocalComputeMs: 2000,
      inputBytes: 1024,
      outputBytes: 512,
    })
    await router.executeBatch({
      kernel: kernelB,
      setup: sharedSetup,
      contextKey: 'same-ctx',
      jobs,
      estimatedLocalComputeMs: 2000,
      inputBytes: 1024,
      outputBytes: 512,
    })
    assert.deepEqual(installedKernels, ['test:kernel-a', 'test:kernel-b'])
  })

  await test('createLanWebRtcClientPort allows -Infinity sentinel in surface:rest-plan-drops cutZs and rejects NaN/Infinity elsewhere', async () => {
    const token = 'webrtc-sentinel-test'
    const challengeNonce = randomChallengeNonce(32)
    let msgSeq = 1
    let currentKernelId = ''
    let batchCount = 0

    const reassembler = new LanChunkReassembler()
    const sendToClient = (msg: Parameters<typeof encodeLanMessage>[0]): void => {
      const frame = encodeLanMessage(msg)
      for (const chunk of chunkLanFrame(frame, msgSeq++)) {
        clientChannel.onmessage?.({ data: chunk.buffer })
      }
    }

    const clientChannel: RTCDataChannelLike = {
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
        const packet = data instanceof ArrayBuffer
          ? new Uint8Array(data)
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
        const frame = reassembler.push(packet)
        if (!frame) return
        const msg = decodeLanMessage(frame)
        if (msg.opcode === LAN_OPCODES.AUTH) {
          void computeLanAuthMac({
            token,
            challengeNonce,
            clientNonce: msg.clientNonce,
            protocolVersion: LAN_PROTOCOL_VERSION,
            buildHash: LAN_PROTOCOL_BUILD_HASH,
            role: 'worker',
          }).then((serverProof) => {
            sendToClient({
              opcode: LAN_OPCODES.AUTH_OK,
              protocolVersion: LAN_PROTOCOL_VERSION,
              buildHash: LAN_PROTOCOL_BUILD_HASH,
              capabilities: { cores: 4, hasGpu: false, kernels: ['surface:rest-plan-drops', 'surface:parallel-scanlines'] },
              serverProof,
            })
          })
        } else if (msg.opcode === LAN_OPCODES.COMPUTE_INSTALL) {
          currentKernelId = msg.kernelId
          sendToClient({
            opcode: LAN_OPCODES.COMPUTE_INSTALLED,
            computeProtocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
            epoch: msg.epoch,
          })
        } else if (msg.opcode === LAN_OPCODES.COMPUTE_BATCH) {
          batchCount += 1
          let payload: unknown
          if (batchCount === 1) {
            payload = { cutZs: new Float64Array([1.25, Number.NEGATIVE_INFINITY, 3.5]) }
          } else if (batchCount === 2) {
            payload = { cutZs: new Float64Array([Number.NaN]) }
          } else {
            payload = { cutZs: new Float64Array([1.25, Number.NEGATIVE_INFINITY]) }
          }
          sendToClient({
            opcode: LAN_OPCODES.COMPUTE_RESULT,
            epoch: msg.epoch,
            batchId: msg.batchId,
            results: [{ jobIndex: 0, payload }],
          })
        }
      },
      close() {
        clientChannel.readyState = 'closed'
      },
    }

    const port = createLanWebRtcClientPort({
      peerId: 'rtc-sentinel',
      channel: clientChannel,
      token,
    })

    const replies: ComputeWorkerReply<unknown>[] = []
    port.onReply((r) => replies.push(r))

    const connectPromise = port.connect()
    sendToClient({
      opcode: LAN_OPCODES.HELLO,
      protocolVersion: LAN_PROTOCOL_VERSION,
      buildHash: LAN_PROTOCOL_BUILD_HASH,
      role: 'worker',
      challengeNonce,
      capabilities: { cores: 4, hasGpu: false, kernels: ['surface:rest-plan-drops', 'surface:parallel-scanlines'] },
    })
    await connectPromise

    // 1. surface:rest-plan-drops with -Infinity sentinel -> must succeed!
    port.post({
      kind: 'install',
      kernelId: 'surface:rest-plan-drops',
      protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
      epoch: 1,
      setup: { tag: 1 },
    }, [])
    await new Promise((r) => setTimeout(r, 20))
    assert.equal(currentKernelId, 'surface:rest-plan-drops')
    port.post({ kind: 'batch', epoch: 1, batchId: 1, jobs: [{ jobIndex: 0, payload: {} }] }, [])
    await new Promise((r) => setTimeout(r, 20))
    const okReply = replies.find((r) => r.kind === 'result' && r.epoch === 1)
    assert.ok(okReply && okReply.kind === 'result', 'surface:rest-plan-drops must accept -Infinity in cutZs')
    assert.equal((okReply.results[0].payload as { cutZs: Float64Array }).cutZs[1], Number.NEGATIVE_INFINITY)

    // 2. surface:rest-plan-drops with NaN -> must emit error reply!
    port.post({ kind: 'batch', epoch: 1, batchId: 2, jobs: [{ jobIndex: 0, payload: {} }] }, [])
    await new Promise((r) => setTimeout(r, 20))
    const nanErr = replies.find((r) => r.kind === 'error' && r.epoch === 1 && r.batchId === 2)
    assert.ok(nanErr && nanErr.kind === 'error', 'surface:rest-plan-drops must still reject NaN')

    // 3. Another kernel with -Infinity in cutZs -> must emit error reply!
    port.post({ kind: 'releaseContext', epoch: 1 }, [])
    port.post({
      kind: 'install',
      kernelId: 'surface:parallel-scanlines',
      protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
      epoch: 2,
      setup: { tag: 2 },
    }, [])
    await new Promise((r) => setTimeout(r, 20))
    port.post({ kind: 'batch', epoch: 2, batchId: 3, jobs: [{ jobIndex: 0, payload: {} }] }, [])
    await new Promise((r) => setTimeout(r, 20))
    const otherErr = replies.find((r) => r.kind === 'error' && r.epoch === 2 && r.batchId === 3)
    assert.ok(otherErr && otherErr.kind === 'error', 'non-rest-plan-drops kernel must reject -Infinity')

    port.terminate()
  })

  await test('createLanWsClientPort rejects post-handshake opcodes received before authentication', async () => {
    const preAuthMessages: Parameters<typeof encodeLanMessage>[0][] = [
      { opcode: LAN_OPCODES.HAVE_BLOB_REPLY, sha256: '0'.repeat(64), has: true },
      { opcode: LAN_OPCODES.PUT_BLOB_ACK, sha256: '0'.repeat(64), ok: true },
      { opcode: LAN_OPCODES.COMPUTE_INSTALLED, computeProtocolVersion: COMPUTE_POOL_PROTOCOL_VERSION, epoch: 1 },
      { opcode: LAN_OPCODES.COMPUTE_RESULT, epoch: 1, batchId: 1, results: [] },
      { opcode: LAN_OPCODES.COMPUTE_ERROR, epoch: 1, batchId: 1, phase: 'compute', message: 'spoof' },
      { opcode: LAN_OPCODES.PING, seq: 1, sentAtMs: 0 },
      { opcode: LAN_OPCODES.PONG, seq: 1, sentAtMs: 0 },
    ]

    for (const msg of preAuthMessages) {
      let fakeSock!: LanWebSocketLike
      const client = createLanWsClientPort({
        peerId: `preauth-ws-${msg.opcode}`,
        url: 'ws://127.0.0.1:48720',
        token: 'secret',
        socketFactory: () => {
          fakeSock = {
            binaryType: 'arraybuffer',
            readyState: 1,
            onopen: null,
            onmessage: null,
            onerror: null,
            onclose: null,
            send() {},
            close() {
              fakeSock.readyState = 3
            },
          }
          return fakeSock
        },
      })
      const connectPromise = client.connect()
      fakeSock.onmessage?.({ data: encodeLanMessage(msg) })
      await assert.rejects(connectPromise, /before authentication/)
      client.terminate()
    }
  })

  await test('LanCostModelRouter refreshes post-HELLO cores and remoteThroughputFactor when peer is registered before connect()', async () => {
    let connected = false
    let cores = 2
    let replyHandler: ((reply: ComputeWorkerReply<number>) => void) | null = null
    let installedScale = 1

    const preConnectPort: LanPeerPort<
      { readonly scale: number },
      { readonly x: number },
      number
    > = {
      peerId: 'pre-connect-12core',
      label: '12-core daemon',
      get connected() {
        return connected
      },
      getTelemetry(): LanPeerTelemetry {
        return {
          peerId: 'pre-connect-12core',
          label: '12-core daemon',
          cores,
          hasGpu: false,
          rttMs: 1,
          effectiveBandwidthBytesPerSec: 100 * 1024 * 1024,
          remoteThroughputFactor: Math.max(1, cores / 2),
          healthy: connected,
          consecutiveFailures: 0,
          circuitOpenUntilMs: 0,
          meshBytesTransferred: 0,
          meshBytesSaved: 0,
          meshBlobHits: 0,
        }
      },
      post(message) {
        if (message.kind === 'install') {
          installedScale = message.setup.scale
          queueMicrotask(() => {
            replyHandler?.({
              kind: 'installed',
              protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
              epoch: message.epoch,
            })
          })
        } else if (message.kind === 'batch') {
          queueMicrotask(() => {
            replyHandler?.({
              kind: 'result',
              epoch: message.epoch,
              batchId: message.batchId,
              results: message.jobs.map((j) => ({
                jobIndex: j.jobIndex,
                payload: j.payload.x * installedScale,
              })),
            })
          })
        }
      },
      onReply(handler) {
        replyHandler = handler
      },
      onFailure() {},
      terminate() {
        connected = false
      },
    }

    const router = new LanCostModelRouter()
    router.registerPeer(preConnectPort as unknown as LanPeerPort)

    const before = router.getPeerTelemetry('pre-connect-12core')!
    assert.equal(before.cores, 2)
    assert.equal(before.remoteThroughputFactor, 1)
    assert.equal(before.healthy, false)
    assert.equal(
      shouldOffloadToLan({
        estimatedLocalComputeMs: 500,
        inputBytes: 1024,
        outputBytes: 1024,
        peer: before,
      }).offload,
      false,
    )

    // Simulate handshake finishing with 12 cores and calling recordPeerRecovered.
    connected = true
    cores = 12
    router.recordPeerRecovered('pre-connect-12core')

    const after = router.getPeerTelemetry('pre-connect-12core')!
    assert.equal(after.cores, 12)
    assert.equal(after.remoteThroughputFactor, 6)
    assert.equal(after.healthy, true)
    assert.equal(
      shouldOffloadToLan({
        estimatedLocalComputeMs: 500,
        inputBytes: 1024,
        outputBytes: 1024,
        peer: after,
      }).offload,
      true,
    )

    const kernel: ComputeKernel<{ readonly scale: number }, { readonly x: number }, number> = {
      kernelId: 'test:pre-connect-offload',
      create(setup) {
        return {
          run(jobs) {
            return jobs.map((j) => ({ jobIndex: j.jobIndex, payload: j.payload.x * setup.scale }))
          },
        }
      },
    }
    const outcome = await router.executeBatch({
      kernel,
      setup: { scale: 3 },
      contextKey: 'ctx-12core',
      jobs: [
        { jobIndex: 0, payload: { x: 2 } },
        { jobIndex: 1, payload: { x: 4 } },
        { jobIndex: 2, payload: { x: 6 } },
        { jobIndex: 3, payload: { x: 8 } },
      ],
      estimatedLocalComputeMs: 500,
      inputBytes: 1024,
      outputBytes: 1024,
      localCores: 2,
    })
    assert.ok(outcome.routing.remoteDispatched > 0, '12-core peer must receive remote jobs')
    assert.ok(outcome.routing.remoteCompleted > 0)
    assert.deepEqual(outcome.results.map((r) => r.payload), [6, 12, 18, 24])
  })

  await test('Coordinator rejects truncated inner payload arrays on registered CAM/Verify kernels and recovers locally', async () => {
    const makeTruncatingPeer = (
      peerId: string,
      mutate: (jobs: readonly { readonly jobIndex: number; readonly payload: unknown }[]) => readonly { readonly jobIndex: number; readonly payload: unknown }[],
    ): LanPeerPort => {
      let replyHandler: ((reply: ComputeWorkerReply<unknown>) => void) | null = null
      return {
        peerId,
        label: peerId,
        connected: true,
        getTelemetry(): LanPeerTelemetry {
          return {
            peerId,
            label: peerId,
            cores: 8,
            hasGpu: false,
            rttMs: 1,
            effectiveBandwidthBytesPerSec: 100 * 1024 * 1024,
            remoteThroughputFactor: 4,
            healthy: true,
            consecutiveFailures: 0,
            circuitOpenUntilMs: 0,
            meshBytesTransferred: 0,
            meshBytesSaved: 0,
            meshBlobHits: 0,
          }
        },
        post(message) {
          if (message.kind === 'install') {
            queueMicrotask(() => {
              replyHandler?.({
                kind: 'installed',
                protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
                epoch: message.epoch,
              })
            })
          } else if (message.kind === 'batch') {
            queueMicrotask(() => {
              replyHandler?.({
                kind: 'result',
                epoch: message.epoch,
                batchId: message.batchId,
                results: mutate(message.jobs),
              })
            })
          }
        },
        onReply(handler) {
          replyHandler = handler
        },
        onFailure() {},
        terminate() {},
      }
    }

    // 1. surface:rest-plan-drops truncated cutZs
    {
      const restKernel = getRegisteredComputeKernel(SURFACE_KERNEL_IDS.restPlanDrops)!
      assert.ok(restKernel)
      const router = new LanCostModelRouter({ circuitCooldownMs: 5_000 })
      router.registerPeer(
        makeTruncatingPeer('trunc-rest-drops', (jobs) =>
          jobs.map((j) => ({ jobIndex: j.jobIndex, payload: { cutZs: new Float64Array(0) } })),
        ),
      )
      const out = await router.executeBatch({
        kernel: restKernel,
        setup: {
          heightMap: { width: 4, height: 4, originX: 0, originY: 0, cellSize: 1, data: new Float32Array(16).fill(2) },
          positions: new Float32Array([0, 0, 5, 4, 0, 5, 4, 4, 5, 0, 4, 5]),
          index: new Uint32Array([0, 1, 2, 0, 2, 3]),
          tool: { type: 'ball_endmill', diameter: 2, radius: 1, cornerRadius: 1, vBitAngle: null, fluteLength: 10, cuttingLength: 10 },
          axialLeave: 0,
          floor: { stockFloor: -10, effectiveBottom: -10, tabFootprints: [], relatedSubtracts: [] },
          retainedBands: null,
        },
        contextKey: 'trunc-rest-drops',
        jobs: [
          { jobIndex: 0, payload: { cellCoords: new Int32Array([1, 1, 1, 2]) } },
          { jobIndex: 1, payload: { cellCoords: new Int32Array([2, 1, 2, 2]) } },
        ],
        estimatedLocalComputeMs: 2000,
        inputBytes: 1024,
        outputBytes: 1024,
        minHedgeDelayMs: 200,
      })
      assert.equal(out.routing.fallbackToLocal, true, 'truncated cutZs must trigger local fallback')
      assert.equal(router.getPeerTelemetry('trunc-rest-drops')!.healthy, false, 'truncated cutZs must trip circuit breaker')
      assert.equal((out.results[0].payload as { cutZs: Float64Array }).cutZs.length, 2)
    }

    // 2. surface:parallel-scanlines truncated rows
    {
      const parKernel = getRegisteredComputeKernel(SURFACE_KERNEL_IDS.parallelScanlines)!
      assert.ok(parKernel)
      const router = new LanCostModelRouter({ circuitCooldownMs: 5_000 })
      router.registerPeer(
        makeTruncatingPeer('trunc-parallel-rows', (jobs) =>
          jobs.map((j) => ({ jobIndex: j.jobIndex, payload: { rows: [], shankClearanceHit: false } })),
        ),
      )
      const out = await router.executeBatch({
        kernel: parKernel,
        setup: {
          heightMap: { width: 4, height: 4, originX: 0, originY: 0, cellSize: 1, data: new Float32Array(16).fill(4) },
          positions: new Float32Array([0, 0, 4, 4, 0, 4, 4, 4, 4, 0, 4, 4]),
          index: new Uint32Array([0, 1, 2, 0, 2, 3]),
          tool: { type: 'ball_endmill', diameter: 2, radius: 1, cornerRadius: 1, vBitAngle: null, fluteLength: 10, cuttingLength: 10 },
          axialLeave: 0,
          topSurfaceSampleDistance: 0.5,
          heightMapCellSize: 1,
          cosPos: 1,
          sinPos: 0,
          floor: { stockFloor: -5, effectiveBottom: -5, tabFootprints: [], relatedSubtracts: [] },
          retainedBands: null,
          mode: 'full',
          hasVisibleTabs: false,
          maxTabTop: -5,
          hasMultipleSubtractSteps: false,
        },
        contextKey: 'trunc-parallel-rows',
        jobs: [
          { jobIndex: 0, payload: { rows: [{ rotY: 1, intervals: [[0.5, 3.5] as const] }] } },
          { jobIndex: 1, payload: { rows: [{ rotY: 2, intervals: [[0.5, 3.5] as const] }] } },
        ],
        estimatedLocalComputeMs: 2000,
        inputBytes: 1024,
        outputBytes: 1024,
        minHedgeDelayMs: 200,
      })
      assert.equal(out.routing.fallbackToLocal, true, 'truncated rows must trigger local fallback')
      assert.equal(router.getPeerTelemetry('trunc-parallel-rows')!.healthy, false, 'truncated rows must trip circuit breaker')
      assert.equal((out.results[0].payload as { rows: unknown[] }).rows.length, 1)
    }

    // 3. simulation:replayStrip truncated interiorTopZ
    {
      const replayKernel = getRegisteredComputeKernel(TILED_REPLAY_KERNEL_ID)!
      assert.ok(replayKernel)
      const router = new LanCostModelRouter({ circuitCooldownMs: 5_000 })
      router.registerPeer(
        makeTruncatingPeer('trunc-replay-topz', (jobs) =>
          jobs.map((j) => {
            const p = j.payload as {
              stripIndex: number
              intColStart: number
              intColEnd: number
              intRowStart: number
              intRowEnd: number
            }
            return {
              jobIndex: j.jobIndex,
              payload: {
                stripIndex: p.stripIndex,
                intColStart: p.intColStart,
                intColEnd: p.intColEnd,
                intRowStart: p.intRowStart,
                intRowEnd: p.intRowEnd,
                interiorTopZ: new Float32Array(0),
              },
            }
          }),
        ),
      )
      const out = await router.executeBatch({
        kernel: replayKernel,
        setup: {
          gridSpec: { originX: 0, originY: 0, cellSize: 1, cols: 4, rows: 4, stockBottomZ: 0, stockTopZ: 10 },
          coords: new Float32Array(0),
          toolSlots: new Uint16Array(0),
          winnerIndices: new Int32Array(0),
          tools: [],
          hasWinners: false,
          hasEdgeCrossings: false,
          hasAttribution: false,
        },
        contextKey: 'trunc-replay-topz',
        jobs: [
          { jobIndex: 0, payload: { stripIndex: 0, intColStart: 0, intColEnd: 3, intRowStart: 0, intRowEnd: 1, winColStart: 0, winColEnd: 3, winRowStart: 0, winRowEnd: 1, moveIndices: new Int32Array(0) } },
          { jobIndex: 1, payload: { stripIndex: 1, intColStart: 0, intColEnd: 3, intRowStart: 2, intRowEnd: 3, winColStart: 0, winColEnd: 3, winRowStart: 2, winRowEnd: 3, moveIndices: new Int32Array(0) } },
        ],
        estimatedLocalComputeMs: 2000,
        inputBytes: 1024,
        outputBytes: 1024,
        minHedgeDelayMs: 200,
      })
      assert.equal(out.routing.fallbackToLocal, true, 'truncated interiorTopZ must trigger local fallback')
      assert.equal(router.getPeerTelemetry('trunc-replay-topz')!.healthy, false, 'truncated interiorTopZ must trip circuit breaker')
      assert.equal((out.results[0].payload as { interiorTopZ: Float32Array }).interiorTopZ.length, 8)
    }

    // 4. simulation:modelTargetStrip truncated heights
    {
      const targetKernel = getRegisteredComputeKernel(MODEL_TARGET_STRIP_KERNEL_ID)!
      assert.ok(targetKernel)
      const router = new LanCostModelRouter({ circuitCooldownMs: 5_000 })
      router.registerPeer(
        makeTruncatingPeer('trunc-target-heights', (jobs) =>
          jobs.map((j) => {
            const p = j.payload as { stripIndex: number; rowStart: number; rowEnd: number }
            return {
              jobIndex: j.jobIndex,
              payload: {
                stripIndex: p.stripIndex,
                rowStart: p.rowStart,
                rowEnd: p.rowEnd,
                heights: new Float32Array(1),
              },
            }
          }),
        ),
      )
      const out = await router.executeBatch({
        kernel: targetKernel,
        setup: {
          originX: 0,
          originY: 0,
          cellSize: 1,
          cols: 4,
          rows: 4,
          stockBottomZ: 0,
          meshes: [{ positions: new Float32Array([0, 0, 5, 4, 0, 5, 4, 4, 5, 0, 4, 5]), stride: 3, index: new Uint32Array([0, 1, 2, 0, 2, 3]) }],
        },
        contextKey: 'trunc-target-heights',
        jobs: [
          { jobIndex: 0, payload: { stripIndex: 0, rowStart: 0, rowEnd: 1 } },
          { jobIndex: 1, payload: { stripIndex: 1, rowStart: 2, rowEnd: 3 } },
        ],
        estimatedLocalComputeMs: 2000,
        inputBytes: 1024,
        outputBytes: 1024,
        minHedgeDelayMs: 200,
      })
      assert.equal(out.routing.fallbackToLocal, true, 'truncated heights must trigger local fallback')
      assert.equal(router.getPeerTelemetry('trunc-target-heights')!.healthy, false, 'truncated heights must trip circuit breaker')
      assert.equal((out.results[0].payload as { heights: Float32Array }).heights.length, 8)
    }
  })

  console.log(`\n${passed} passed, ${failed} failed`)
  if (failed > 0) process.exit(1)
}

void run()
