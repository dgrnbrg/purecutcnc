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
 * Unit tests for WS-11A: LZ4 codec bounds/fuzz, binary framing pre-allocation
 * guards, HMAC-SHA256 authentication, SHA-256 blob cache deduplication,
 * 64 KiB SCTP chunking, and `LanCostModelRouter` break-even & fallback gates.
 */

import assert from 'node:assert/strict'
import type { ComputeKernel, ComputeWorkerPort, ComputeWorkerReply } from '../computePool/protocol'
import { COMPUTE_POOL_PROTOCOL_VERSION } from '../computePool/protocol'
import {
  compressLz4Block,
  decodeLz4Frame,
  decompressLz4Block,
  encodeLz4Frame,
} from './lz4Codec'
import {
  LAN_CHUNK_HEADER_BYTES,
  LAN_CHUNK_MAGIC,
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
          replyHandler?.({
            kind: 'result',
            epoch: message.epoch,
            batchId: message.batchId,
            results: message.jobs.map((job) => ({
              jobIndex: job.jobIndex,
              payload: job.payload.x * installedScale,
            })),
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
    // Claim 2 GiB uncompressed on a tiny 16-byte frame -> rejected without OOM.
    const forged = new Uint8Array(16)
    const view = new DataView(forged.buffer)
    view.setUint32(0, 0x4c5a3431, false)
    view.setUint8(4, 1)
    view.setUint32(5, 0x7fffffff, true)
    view.setUint32(9, 3, true)
    assert.throws(() => decodeLz4Frame(forged, 1024 * 1024), /exceeds max/)

    // Invalid match offset (0) in raw LZ4 block.
    const badOffset = new Uint8Array([0x10, 0x41, 0x00, 0x00])
    assert.throws(() => decompressLz4Block(badOffset, 10), /invalid match offset/)

    // Offset exceeding output position.
    const oobOffset = new Uint8Array([0x10, 0x41, 0x05, 0x00])
    assert.throws(() => decompressLz4Block(oobOffset, 10), /invalid match offset/)

    // Truncated frame.
    const valid = encodeLz4Frame(new Uint8Array(256).fill(42))
    assert.throws(() => decodeLz4Frame(valid.subarray(0, valid.length - 1)), /mismatch|truncated/)
  })

  await test('Binary wire framing rejects oversized length header before allocation and preserves typed arrays', () => {
    // 2 GiB claimed payload on a 64-byte buffer -> rejected before allocating.
    const oversizedHeader = new Uint8Array(64)
    const hdrView = new DataView(oversizedHeader.buffer)
    hdrView.setUint32(0, LAN_FRAME_MAGIC, false)
    hdrView.setUint16(4, LAN_PROTOCOL_VERSION, true)
    hdrView.setUint8(6, LAN_OPCODES.PING)
    hdrView.setUint8(7, 0)
    hdrView.setUint32(8, 0x7fffffff, true)
    hdrView.setUint32(12, 0x7fffffff, true)
    assert.throws(() => decodeLanFrameHeader(oversizedHeader), /exceeds max/)

    // Wrong protocolVersion rejected.
    const badVer = encodeLanMessage({ opcode: LAN_OPCODES.PING, seq: 1, sentAtMs: 123.5 })
    new DataView(badVer.buffer).setUint16(4, 99, true)
    assert.throws(() => decodeLanMessage(badVer), /unsupported wire protocol version/)

    // Typed arrays, NaN, ±Infinity, -0, undefined round-trip cleanly.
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
    // Deliver in reverse order to prove order-independent reassembly.
    for (let i = chunks.length - 1; i >= 0; i -= 1) {
      assembled = reassembler.push(chunks[i])
    }
    assert.ok(assembled !== null)
    assert.deepEqual(assembled, big)
  })

  await test('WebCrypto HMAC-SHA256 rejects wrong token, tampered MAC, and buildHash mismatch', async () => {
    const nonce = randomChallengeNonce(32)
    const validMac = await computeLanAuthMac({
      token: '482910',
      challengeNonce: nonce,
      protocolVersion: LAN_PROTOCOL_VERSION,
      buildHash: LAN_PROTOCOL_BUILD_HASH,
      role: 'coordinator',
    })
    assert.equal(
      await verifyLanAuthMac(
        {
          token: '482910',
          challengeNonce: nonce,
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
          protocolVersion: LAN_PROTOCOL_VERSION,
          buildHash: LAN_PROTOCOL_BUILD_HASH,
          role: 'coordinator',
        },
        validMac,
      ),
      false,
      'wrong PIN must be rejected',
    )
    const tampered = validMac.slice()
    tampered[0] ^= 0xff
    assert.equal(
      await verifyLanAuthMac(
        {
          token: '482910',
          challengeNonce: nonce,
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

  await test('SHA-256 LanBlobCache LRU eviction and zero-resend setup deduplication', async () => {
    const cache = new LanBlobCache(1024)
    const b1 = new Uint8Array(600).fill(1)
    const b2 = new Uint8Array(600).fill(2)
    const h1 = await sha256Hex(b1)
    const h2 = await sha256Hex(b2)
    cache.put(h1, b1)
    assert.equal(cache.has(h1), true)
    cache.put(h2, b2)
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
    // Planted Mutation 1 verification target: 500 KB/s, 80 ms RTT, 10 ms local task.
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

    // Verify sparse Map handles large-but-in-bound totalChunks with O(1) memory & TTL pruning.
    const defaultCap = new LanChunkReassembler(undefined, 2, 30_000, undefined, () => nowMs)
    assert.equal(defaultCap.push(makeRawChunk(777, 0, 2_097_153, 1)), null)
    assert.equal(defaultCap.getPendingCount(), 1)
    assert.equal(defaultCap.getBufferedBytes(), 1)
    nowMs += 31_000
    assert.deepEqual(defaultCap.push(makeRawChunk(778, 0, 1, 2)), new Uint8Array([0, 0]))
    // Trigger TTL prune via a valid multi-chunk packet.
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

    // Batch 2 during cooldown must stay local instead of hammering hung peer.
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

    // Recover after cooldown; emit stale reply from batch 1 while batch 3 executes.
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

  console.log(`\n${passed} passed, ${failed} failed`)
  if (failed > 0) process.exit(1)
}

void run()
