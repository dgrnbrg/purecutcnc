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
 * WebRTC `RTCDataChannel` transport implementing Seam 1 (`ComputeWorkerPort` /
 * `ComputeWorkerSource`) and `LanPeerPort` for browser-to-browser LAN P2P.
 *
 * Key invariants:
 * - Chunks every outbound frame into `<= 64 KiB` (`LAN_SCTP_CHUNK_BYTES`)
 *   SCTP messages so Chromium, Firefox, and Safari/WebKit never hit
 *   data-channel message-size limits.
 * - Uses `bufferedAmountLowThreshold` flow control to prevent send-queue
 *   overflow during large `PUT_BLOB` mesh uploads.
 * - Enforces mutual `AUTH` (`clientNonce`) / `AUTH_OK` (`serverProof`) over DTLS
 *   and verifies `PUT_BLOB` `SHA-256(data)` before caching.
 * - `attachLanWebRtcWorkerHost` executes batches across a multi-worker
 *   `ComputePool` backed by `createNestedWorkerTransport` (`min(6, cores)`)
 *   when `Worker` is available, falling back cleanly to serial in Node tests.
 */

import type {
  ComputeJob,
  ComputeJobResult,
  ComputeKernelInstance,
  ComputeWorkerReply,
  ComputeWorkerRequest,
  ComputeWorkerSource,
} from '../computePool/protocol'
import {
  COMPUTE_POOL_PROTOCOL_VERSION,
  getRegisteredComputeKernel,
  listRegisteredComputeKernels,
} from '../computePool/protocol'
import type { ComputePool } from '../computePool/pool'
import {
  MAX_NESTED_COMPUTE_WORKERS,
  createNestedWorkerTransport,
  type NestedWorkerLike,
  type NestedWorkerTransport,
} from '../../app/toolpathGeneration/nestedWorkerTransport'
import {
  assertFiniteResultPayload,
  type LanPeerPort,
  type LanPeerTelemetry,
} from './costModelRouter'
import {
  LAN_BLOB_CACHE_MAX_BYTES,
  LAN_DEFAULT_BLOB_THRESHOLD_BYTES,
  LAN_MAX_FRAME_BYTES,
  LAN_OPCODES,
  LAN_PROTOCOL_BUILD_HASH,
  LAN_PROTOCOL_VERSION,
  LAN_SCTP_CHUNK_BYTES,
  LanBlobCache,
  LanChunkReassembler,
  chunkLanFrame,
  computeLanAuthMac,
  decodeLanMessage,
  encodeLanMessage,
  extractSetupBlobs,
  hydrateSetupBlobs,
  measureLanCpuBenchmarkScore,
  measureSetupBlobFootprint,
  randomChallengeNonce,
  verifyLanAuthMac,
  type LanMessage,
  type LanPeerCapabilities,
} from './protocol'

export interface RTCDataChannelLike {
  binaryType: string
  readyState: string
  bufferedAmount: number
  bufferedAmountLowThreshold: number
  onopen: ((event: unknown) => void) | null
  onmessage: ((event: { data: unknown }) => void) | null
  onerror: ((event: unknown) => void) | null
  onclose: ((event: unknown) => void) | null
  onbufferedamountlow: ((event: unknown) => void) | null
  send(data: Uint8Array<ArrayBuffer> | ArrayBuffer): void
  close(): void
}

const DEFAULT_HIGH_WATER_BYTES = 256 * 1024
const DEFAULT_LOW_WATER_BYTES = 64 * 1024

function toArrayBufferCopy(view: Uint8Array): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(view.byteLength)
  out.set(view)
  return out
}

async function waitForBufferLow(
  channel: RTCDataChannelLike,
  highWaterBytes: number,
  lowWaterBytes: number,
): Promise<void> {
  if (channel.bufferedAmount < highWaterBytes) return
  channel.bufferedAmountLowThreshold = lowWaterBytes
  await new Promise<void>((resolve, reject) => {
    if (channel.readyState !== 'open') {
      reject(new Error('lanCluster: RTCDataChannel closed while draining buffer'))
      return
    }
    if (channel.bufferedAmount < highWaterBytes) {
      resolve()
      return
    }
    let settled = false
    const prevLow = channel.onbufferedamountlow
    const prevClose = channel.onclose
    const cleanup = (): void => {
      channel.onbufferedamountlow = prevLow
      channel.onclose = prevClose
    }
    const timer = setTimeout(() => {
      if (settled) return
      settled = true
      cleanup()
      resolve()
    }, 5_000)
    ;(timer as unknown as { unref?: () => void }).unref?.()
    channel.onbufferedamountlow = (ev) => {
      prevLow?.(ev)
      if (settled) return
      settled = true
      clearTimeout(timer)
      cleanup()
      resolve()
    }
    channel.onclose = (ev) => {
      prevClose?.(ev)
      if (settled) return
      settled = true
      clearTimeout(timer)
      cleanup()
      reject(new Error('lanCluster: RTCDataChannel closed during backpressure wait'))
    }
  })
}

async function sendChunkedLanMessage(
  channel: RTCDataChannelLike,
  message: LanMessage,
  messageId: number,
  options: {
    readonly maxFrameBytes: number
    readonly maxChunkBytes: number
    readonly highWaterBytes: number
    readonly lowWaterBytes: number
  },
): Promise<void> {
  const frame = encodeLanMessage(message, { maxFrameBytes: options.maxFrameBytes })
  const chunks = chunkLanFrame(frame, messageId, options.maxChunkBytes)
  for (let i = 0; i < chunks.length; i += 1) {
    if (channel.readyState !== 'open') {
      throw new Error('lanCluster: RTCDataChannel is not open')
    }
    if (channel.bufferedAmount >= options.highWaterBytes) {
      await waitForBufferLow(channel, options.highWaterBytes, options.lowWaterBytes)
    }
    channel.send(toArrayBufferCopy(chunks[i]))
  }
}

async function normalizeInboundBytes(data: unknown): Promise<Uint8Array> {
  if (data instanceof Uint8Array) return data
  if (data instanceof ArrayBuffer) return new Uint8Array(data)
  if (ArrayBuffer.isView(data)) {
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
  }
  if (typeof Blob !== 'undefined' && data instanceof Blob) {
    return new Uint8Array(await data.arrayBuffer())
  }
  throw new Error('lanCluster: unexpected non-binary RTCDataChannel packet')
}

export interface LanWebRtcClientOptions {
  readonly peerId: string
  readonly channel: RTCDataChannelLike
  readonly token: string
  readonly label?: string
  readonly maxChunkBytes?: number
  readonly maxFrameBytes?: number
  readonly blobThresholdBytes?: number
  readonly highWaterBytes?: number
  readonly lowWaterBytes?: number
  readonly connectTimeoutMs?: number
  readonly initialBandwidthBytesPerSec?: number
}

export interface LanWebRtcPeerClient<TSetup = unknown, TJob = unknown, TResult = unknown>
  extends LanPeerPort<TSetup, TJob, TResult> {
  connect(): Promise<LanPeerCapabilities>
  ping(): Promise<number>
}

export function createLanWebRtcClientPort<TSetup = unknown, TJob = unknown, TResult = unknown>(
  options: LanWebRtcClientOptions,
): LanWebRtcPeerClient<TSetup, TJob, TResult> {
  const channel = options.channel
  const maxChunkBytes = Math.min(LAN_SCTP_CHUNK_BYTES, options.maxChunkBytes ?? LAN_SCTP_CHUNK_BYTES)
  const maxFrameBytes = options.maxFrameBytes ?? LAN_MAX_FRAME_BYTES
  const blobThresholdBytes = options.blobThresholdBytes ?? LAN_DEFAULT_BLOB_THRESHOLD_BYTES
  const highWaterBytes = options.highWaterBytes ?? DEFAULT_HIGH_WATER_BYTES
  const lowWaterBytes = options.lowWaterBytes ?? DEFAULT_LOW_WATER_BYTES
  const connectTimeoutMs = options.connectTimeoutMs ?? 15_000

  channel.binaryType = 'arraybuffer'
  channel.bufferedAmountLowThreshold = lowWaterBytes

  const reassembler = new LanChunkReassembler(maxFrameBytes)
  let connected = false
  let closed = false
  let authenticated = false
  let pendingHandshake: {
    readonly challengeNonce: Uint8Array
    readonly clientNonce: Uint8Array
  } | null = null
  let messageIdSeq = 1
  let pingSeq = 0
  let capabilities: LanPeerCapabilities = { cores: 2, hasGpu: false, kernels: [] }
  let rttMs = 2
  let effectiveBandwidthBytesPerSec = options.initialBandwidthBytesPerSec ?? 20 * 1024 * 1024
  let meshBytesTransferred = 0
  let meshBytesSaved = 0
  let meshBlobHits = 0

  let replyHandler: ((reply: ComputeWorkerReply<TResult>) => void) | null = null
  let failureHandler: ((error: Error) => void) | null = null
  const bufferedReplies: ComputeWorkerReply<TResult>[] = []
  let bufferedFailure: Error | null = null
  let connectPromise: Promise<LanPeerCapabilities> | null = null
  let connectResolve: ((caps: LanPeerCapabilities) => void) | null = null
  let connectReject: ((err: Error) => void) | null = null
  let outboundChain: Promise<void> = Promise.resolve()
  let wireSendChain: Promise<void> = Promise.resolve()
  let inboundChain: Promise<void> = Promise.resolve()

  const pendingHaveBlob = new Map<string, { resolve: (has: boolean) => void; reject: (err: Error) => void }>()
  const pendingPutBlob = new Map<string, { resolve: () => void; reject: (err: Error) => void }>()
  const pendingPings = new Map<number, { sentAt: number; resolve: (rtt: number) => void; reject: (err: Error) => void }>()
  const installedKernelIdsByEpoch = new Map<number, string>()
  const knownResidentHashes = new Set<string>()

  const emitReply = (reply: ComputeWorkerReply<TResult>): void => {
    if (replyHandler !== null) replyHandler(reply)
    else bufferedReplies.push(reply)
  }

  const failTransport = (error: Error): void => {
    if (closed) return
    closed = true
    connected = false
    authenticated = false
    reassembler.clear()
    for (const waiter of pendingHaveBlob.values()) waiter.reject(error)
    pendingHaveBlob.clear()
    for (const waiter of pendingPutBlob.values()) waiter.reject(error)
    pendingPutBlob.clear()
    for (const waiter of pendingPings.values()) waiter.reject(error)
    pendingPings.clear()
    installedKernelIdsByEpoch.clear()
    knownResidentHashes.clear()
    if (connectReject !== null) {
      const rej = connectReject
      connectResolve = null
      connectReject = null
      rej(error)
    }
    try {
      channel.close()
    } catch {
      // Best-effort close.
    }
    if (failureHandler !== null) failureHandler(error)
    else bufferedFailure = error
  }

  const sendMessage = (msg: LanMessage): Promise<void> => {
    const task = wireSendChain.then(async () => {
      if (closed) throw new Error(`lanCluster: WebRTC peer ${options.peerId} is closed`)
      const msgId = (messageIdSeq += 1)
      await sendChunkedLanMessage(channel, msg, msgId, {
        maxFrameBytes,
        maxChunkBytes,
        highWaterBytes,
        lowWaterBytes,
      })
    })
    wireSendChain = task.catch(() => {})
    return task
  }

  const handleMessage = async (msg: LanMessage): Promise<void> => {
    switch (msg.opcode) {
      case LAN_OPCODES.HELLO: {
        if (authenticated || pendingHandshake !== null) {
          throw new Error('lanCluster: unexpected duplicate WebRTC HELLO')
        }
        if (msg.protocolVersion !== LAN_PROTOCOL_VERSION || msg.buildHash !== LAN_PROTOCOL_BUILD_HASH) {
          throw new Error('lanCluster: WebRTC peer protocol/build mismatch')
        }
        capabilities = msg.capabilities
        const clientNonce = randomChallengeNonce(32)
        pendingHandshake = {
          challengeNonce: msg.challengeNonce,
          clientNonce,
        }
        const hmac = await computeLanAuthMac({
          token: options.token,
          challengeNonce: msg.challengeNonce,
          clientNonce,
          protocolVersion: msg.protocolVersion,
          buildHash: msg.buildHash,
          role: 'coordinator',
        })
        await sendMessage({
          opcode: LAN_OPCODES.AUTH,
          protocolVersion: LAN_PROTOCOL_VERSION,
          buildHash: LAN_PROTOCOL_BUILD_HASH,
          clientNonce,
          hmac,
        })
        return
      }
      case LAN_OPCODES.AUTH_OK: {
        if (authenticated || pendingHandshake === null) {
          throw new Error('lanCluster: unexpected WebRTC AUTH_OK without pending HELLO')
        }
        const proofOk = await verifyLanAuthMac(
          {
            token: options.token,
            challengeNonce: pendingHandshake.challengeNonce,
            clientNonce: pendingHandshake.clientNonce,
            protocolVersion: msg.protocolVersion,
            buildHash: msg.buildHash,
            role: 'worker',
          },
          msg.serverProof,
        )
        if (!proofOk) {
          throw new Error('lanCluster: WebRTC peer failed server auth proof verification')
        }
        pendingHandshake = null
        authenticated = true
        capabilities = msg.capabilities
        connected = true
        if (connectResolve !== null) {
          const res = connectResolve
          connectResolve = null
          connectReject = null
          res(capabilities)
        }
        emitReply({ kind: 'ready', protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION })
        return
      }
      case LAN_OPCODES.AUTH_ERR:
        throw new Error(`lanCluster: WebRTC authentication rejected (${msg.reason})`)
      case LAN_OPCODES.HAVE_BLOB_REPLY: {
        if (!authenticated) {
          throw new Error('lanCluster: unexpected HAVE_BLOB_REPLY before authentication')
        }
        if (msg.has) {
          knownResidentHashes.add(msg.sha256)
        } else {
          knownResidentHashes.delete(msg.sha256)
        }
        const waiter = pendingHaveBlob.get(msg.sha256)
        if (waiter) {
          pendingHaveBlob.delete(msg.sha256)
          waiter.resolve(msg.has)
        }
        return
      }
      case LAN_OPCODES.PUT_BLOB_ACK: {
        if (!authenticated) {
          throw new Error('lanCluster: unexpected PUT_BLOB_ACK before authentication')
        }
        if (msg.ok) {
          knownResidentHashes.add(msg.sha256)
        }
        const waiter = pendingPutBlob.get(msg.sha256)
        if (waiter) {
          pendingPutBlob.delete(msg.sha256)
          if (msg.ok) waiter.resolve()
          else waiter.reject(new Error(`lanCluster: WebRTC peer rejected blob ${msg.sha256}`))
        }
        return
      }
      case LAN_OPCODES.COMPUTE_INSTALLED:
        if (!authenticated) {
          throw new Error('lanCluster: unexpected COMPUTE_INSTALLED before authentication')
        }
        emitReply({
          kind: 'installed',
          protocolVersion: msg.computeProtocolVersion,
          epoch: msg.epoch,
        })
        return
      case LAN_OPCODES.COMPUTE_RESULT: {
        if (!authenticated) {
          throw new Error('lanCluster: unexpected COMPUTE_RESULT before authentication')
        }
        const kernelId = installedKernelIdsByEpoch.get(msg.epoch) ?? 'webrtc'
        try {
          for (const item of msg.results) {
            assertFiniteResultPayload(item.payload, kernelId)
          }
        } catch (err) {
          emitReply({
            kind: 'error',
            epoch: msg.epoch,
            batchId: msg.batchId,
            phase: 'compute',
            message: err instanceof Error ? err.message : String(err),
          })
          return
        }
        emitReply({
          kind: 'result',
          epoch: msg.epoch,
          batchId: msg.batchId,
          results: msg.results as readonly ComputeJobResult<TResult>[],
        })
        return
      }
      case LAN_OPCODES.COMPUTE_ERROR:
        if (!authenticated) {
          throw new Error('lanCluster: unexpected COMPUTE_ERROR before authentication')
        }
        emitReply({
          kind: 'error',
          epoch: msg.epoch,
          batchId: msg.batchId,
          phase: msg.phase,
          message: msg.message,
        })
        return
      case LAN_OPCODES.PONG: {
        if (!authenticated) {
          throw new Error('lanCluster: unexpected PONG before authentication')
        }
        const waiter = pendingPings.get(msg.seq)
        if (waiter) {
          pendingPings.delete(msg.seq)
          const measured = Math.max(0.1, performance.now() - waiter.sentAt)
          rttMs = 0.7 * rttMs + 0.3 * measured
          waiter.resolve(measured)
        }
        return
      }
      case LAN_OPCODES.PING:
        if (!authenticated) {
          throw new Error('lanCluster: unexpected PING before authentication')
        }
        await sendMessage({ opcode: LAN_OPCODES.PONG, seq: msg.seq, sentAtMs: msg.sentAtMs })
        return
      default:
        throw new Error(`lanCluster: unexpected WebRTC opcode ${msg.opcode}`)
    }
  }

  channel.onmessage = (event) => {
    inboundChain = inboundChain.then(async () => {
      if (closed) return
      const packet = await normalizeInboundBytes(event.data)
      const frame = reassembler.push(packet)
      if (frame === null) return
      const msg = decodeLanMessage(frame, maxFrameBytes)
      await handleMessage(msg)
    }).catch((err) => failTransport(err instanceof Error ? err : new Error(String(err))))
  }

  channel.onerror = () => {
    failTransport(new Error(`lanCluster: RTCDataChannel error on peer ${options.peerId}`))
  }

  channel.onclose = () => {
    if (!closed) {
      failTransport(new Error(`lanCluster: RTCDataChannel closed on peer ${options.peerId}`))
    }
  }

  const connect = (): Promise<LanPeerCapabilities> => {
    if (connectPromise) return connectPromise
    connectPromise = new Promise<LanPeerCapabilities>((resolve, reject) => {
      if (closed) {
        reject(new Error('lanCluster: WebRTC peer already closed'))
        return
      }
      const timer = setTimeout(() => {
        failTransport(new Error(`lanCluster: WebRTC handshake timeout (${connectTimeoutMs}ms)`))
      }, connectTimeoutMs)
      ;(timer as unknown as { unref?: () => void }).unref?.()

      connectResolve = (caps) => {
        clearTimeout(timer)
        resolve(caps)
      }
      connectReject = (err) => {
        clearTimeout(timer)
        reject(err)
      }
    })
    void connectPromise.catch(() => {})
    return connectPromise
  }

  const prepareInstallInternal = async (
    setup: TSetup,
  ): Promise<{
    readonly preparedSetup: TSetup
    readonly meshBytesTransferred: number
    readonly meshBytesSaved: number
    readonly meshBlobHits: number
  }> => {
    await connect()
    const { dehydratedSetup, blobs } = await extractSetupBlobs(setup, blobThresholdBytes)
    let txBytes = 0
    let savedBytes = 0
    let blobHits = 0

    for (const [sha256, data] of blobs) {
      const has = await new Promise<boolean>((resolve, reject) => {
        pendingHaveBlob.set(sha256, { resolve, reject })
        void sendMessage({ opcode: LAN_OPCODES.HAVE_BLOB, sha256 }).catch((err) => {
          pendingHaveBlob.delete(sha256)
          reject(err instanceof Error ? err : new Error(String(err)))
        })
      })
      if (has) {
        blobHits += 1
        savedBytes += data.byteLength
        meshBlobHits += 1
        meshBytesSaved += data.byteLength
      } else {
        const t0 = performance.now()
        await new Promise<void>((resolve, reject) => {
          pendingPutBlob.set(sha256, { resolve, reject })
          void sendMessage({ opcode: LAN_OPCODES.PUT_BLOB, sha256, data }).catch((err) => {
            pendingPutBlob.delete(sha256)
            reject(err instanceof Error ? err : new Error(String(err)))
          })
        })
        const dt = Math.max(0.5, performance.now() - t0)
        const sampleBps = (data.byteLength / dt) * 1000
        effectiveBandwidthBytesPerSec = 0.65 * effectiveBandwidthBytesPerSec + 0.35 * sampleBps
        txBytes += data.byteLength
        meshBytesTransferred += data.byteLength
      }
    }

    return {
      preparedSetup: dehydratedSetup as TSetup,
      meshBytesTransferred: txBytes,
      meshBytesSaved: savedBytes,
      meshBlobHits: blobHits,
    }
  }

  const enqueueOutbound = (fn: () => Promise<void>): void => {
    outboundChain = outboundChain.then(fn).catch((err) => {
      failTransport(err instanceof Error ? err : new Error(String(err)))
    })
  }

  return {
    peerId: options.peerId,
    label: options.label ?? `WebRTC (${options.peerId})`,
    get connected() {
      return connected && !closed
    },
    connect,
    ping() {
      return connect().then(() => {
        const seq = (pingSeq += 1)
        const sentAt = performance.now()
        return new Promise<number>((resolve, reject) => {
          pendingPings.set(seq, { sentAt, resolve, reject })
          void sendMessage({ opcode: LAN_OPCODES.PING, seq, sentAtMs: sentAt }).catch((err) => {
            pendingPings.delete(seq)
            reject(err instanceof Error ? err : new Error(String(err)))
          })
        })
      })
    },
    getTelemetry(): LanPeerTelemetry {
      const localBench = Math.max(1, measureLanCpuBenchmarkScore())
      const remoteBench = capabilities.benchmarkScore
      const remoteThroughputFactor = typeof remoteBench === 'number' && Number.isFinite(remoteBench) && remoteBench > 0
        ? Math.max(0.1, Math.min(32, remoteBench / localBench))
        : 1.0
      return {
        peerId: options.peerId,
        label: options.label ?? `WebRTC (${options.peerId})`,
        cores: capabilities.cores,
        hasGpu: capabilities.hasGpu,
        rttMs,
        effectiveBandwidthBytesPerSec,
        remoteThroughputFactor,
        ...(remoteBench !== undefined ? { benchmarkScore: remoteBench } : {}),
        healthy: connected && !closed,
        consecutiveFailures: 0,
        circuitOpenUntilMs: 0,
        meshBytesTransferred,
        meshBytesSaved,
        meshBlobHits,
      }
    },
    async estimateWireInputBreakdown(setup: TSetup): Promise<{
      readonly inlineBytes: number
      readonly uncachedBlobBytes: number
      readonly totalBlobBytes: number
    }> {
      const footprint = await measureSetupBlobFootprint(setup, blobThresholdBytes)
      let uncachedBlobBytes = 0
      let totalBlobBytes = 0
      for (const [sha256, byteLength] of footprint.blobs) {
        totalBlobBytes += byteLength
        if (!knownResidentHashes.has(sha256)) {
          uncachedBlobBytes += byteLength
        }
      }
      return {
        inlineBytes: footprint.inlineBytes,
        uncachedBlobBytes,
        totalBlobBytes,
      }
    },
    async estimateWireInputBytes(setup: TSetup): Promise<number> {
      const footprint = await measureSetupBlobFootprint(setup, blobThresholdBytes)
      let total = footprint.inlineBytes
      for (const [sha256, byteLength] of footprint.blobs) {
        if (!knownResidentHashes.has(sha256)) {
          total += byteLength
        }
      }
      return total
    },
    prepareInstall: prepareInstallInternal,
    post(message: ComputeWorkerRequest<TSetup, TJob>): void {
      if (closed) throw new Error(`lanCluster: WebRTC peer ${options.peerId} is closed`)
      if (message.kind === 'install') {
        enqueueOutbound(async () => {
          await connect()
          let outboundSetup = message.setup
          const { dehydratedSetup, blobs } = await extractSetupBlobs(
            outboundSetup,
            blobThresholdBytes,
          )
          if (blobs.size > 0) {
            const prepared = await prepareInstallInternal(outboundSetup)
            outboundSetup = prepared.preparedSetup
          } else {
            outboundSetup = dehydratedSetup as TSetup
          }
          installedKernelIdsByEpoch.set(message.epoch, message.kernelId)
          await sendMessage({
            opcode: LAN_OPCODES.COMPUTE_INSTALL,
            kernelId: message.kernelId,
            computeProtocolVersion: message.protocolVersion,
            epoch: message.epoch,
            setup: outboundSetup,
          })
        })
        return
      }
      if (message.kind === 'batch') {
        enqueueOutbound(async () => {
          await connect()
          try {
            await sendMessage({
              opcode: LAN_OPCODES.COMPUTE_BATCH,
              epoch: message.epoch,
              batchId: message.batchId,
              jobs: message.jobs as readonly ComputeJob<unknown>[],
            })
          } catch (err) {
            if (err instanceof RangeError) {
              emitReply({
                kind: 'error',
                epoch: message.epoch,
                batchId: message.batchId,
                phase: 'compute',
                message: err.message,
              })
              return
            }
            throw err
          }
        })
        return
      }
      if (message.kind === 'releaseContext') {
        enqueueOutbound(async () => {
          installedKernelIdsByEpoch.delete(message.epoch)
          if (!connected) return
          await sendMessage({ opcode: LAN_OPCODES.COMPUTE_RELEASE, epoch: message.epoch })
        })
        return
      }
      if (message.kind === 'ping') {
        enqueueOutbound(async () => {
          if (!connected) return
          const seq = (pingSeq += 1)
          await sendMessage({ opcode: LAN_OPCODES.PING, seq, sentAtMs: performance.now() })
        })
        return
      }
      if (message.kind === 'dispose') {
        installedKernelIdsByEpoch.clear()
        knownResidentHashes.clear()
        void sendMessage({ opcode: LAN_OPCODES.DISPOSE }).catch(() => {}).finally(() => {
          closed = true
          connected = false
          authenticated = false
          try {
            channel.close()
          } catch {
            // Best-effort close.
          }
        })
      }
    },
    onReply(handler) {
      replyHandler = handler
      while (bufferedReplies.length > 0) handler(bufferedReplies.shift()!)
    },
    onFailure(handler) {
      failureHandler = handler
      if (bufferedFailure !== null) {
        const err = bufferedFailure
        bufferedFailure = null
        handler(err)
      }
    },
    terminate() {
      if (closed) return
      closed = true
      connected = false
      authenticated = false
      installedKernelIdsByEpoch.clear()
      knownResidentHashes.clear()
      reassembler.clear()
      try {
        channel.close()
      } catch {
        // Best-effort close.
      }
    },
  }
}

export interface LanWebRtcHostOptions {
  readonly channel: RTCDataChannelLike
  readonly token: string
  readonly blobCache?: LanBlobCache
  readonly maxChunkBytes?: number
  readonly maxFrameBytes?: number
  readonly cores?: number
  readonly maxWorkers?: number
  readonly workerFactory?: () => NestedWorkerLike
  readonly workerTransport?: NestedWorkerTransport
  readonly onAuthenticated?: () => void
  readonly onBatchExecuted?: (jobsCount: number, cacheHits: number) => void
  readonly onClosed?: (reason?: string) => void
}

function detectHardwareCores(): number {
  if (
    typeof navigator !== 'undefined'
    && typeof navigator.hardwareConcurrency === 'number'
    && Number.isFinite(navigator.hardwareConcurrency)
    && navigator.hardwareConcurrency >= 1
  ) {
    return Math.floor(navigator.hardwareConcurrency)
  }
  return 2
}

export function attachLanWebRtcWorkerHost(options: LanWebRtcHostOptions): {
  readonly dispose: () => void
} {
  const channel = options.channel
  const maxChunkBytes = Math.min(LAN_SCTP_CHUNK_BYTES, options.maxChunkBytes ?? LAN_SCTP_CHUNK_BYTES)
  const maxFrameBytes = options.maxFrameBytes ?? LAN_MAX_FRAME_BYTES
  const blobCache = options.blobCache ?? new LanBlobCache(LAN_BLOB_CACHE_MAX_BYTES)
  const reassembler = new LanChunkReassembler(maxFrameBytes)
  const challengeNonce = randomChallengeNonce(32)
  const cores = Math.max(1, options.cores ?? detectHardwareCores())
  const maxWorkers = Math.max(1, Math.min(MAX_NESTED_COMPUTE_WORKERS, options.maxWorkers ?? cores))
  const capabilities: LanPeerCapabilities = {
    cores,
    hasGpu: false,
    kernels: listRegisteredComputeKernels(),
    benchmarkScore: measureLanCpuBenchmarkScore(),
  }

  const ownsWorkerTransport = options.workerTransport === undefined
    && (typeof Worker === 'function' || options.workerFactory !== undefined)
  const workerTransport: NestedWorkerTransport | null = options.workerTransport
    ?? (ownsWorkerTransport
      ? createNestedWorkerTransport({
          availableParallelism: cores,
          ...(options.workerFactory ? { workerFactory: options.workerFactory } : {}),
        })
      : null)

  const MAX_WEBRTC_CONTEXTS = 16
  interface WebRtcInstalledContext {
    readonly epoch: number
    readonly kernelId: string
    readonly poolKey: string
    readonly pool: ComputePool<unknown, unknown, unknown> | null
    readonly ownsPool: boolean
    readonly kernelInstance: ComputeKernelInstance<unknown, unknown> | null
    readonly setup: unknown
    readonly contextKey: string
    inFlightBatches: number
    pendingRelease: boolean
  }

  let authenticated = false
  let closed = false
  let messageIdSeq = 1
  const installedContexts = new Map<number, WebRtcInstalledContext>()
  const poolsByKernel = new Map<string, ComputePool<unknown, unknown, unknown>>()
  let sendChain: Promise<void> = Promise.resolve()
  let inboundChain: Promise<void> = Promise.resolve()

  const sendMessage = (msg: LanMessage): Promise<void> => {
    const task = sendChain.then(async () => {
      if (closed || channel.readyState !== 'open') return
      const id = (messageIdSeq += 1)
      await sendChunkedLanMessage(channel, msg, id, {
        maxFrameBytes,
        maxChunkBytes,
        highWaterBytes: DEFAULT_HIGH_WATER_BYTES,
        lowWaterBytes: DEFAULT_LOW_WATER_BYTES,
      })
    })
    sendChain = task.catch(() => {})
    return task
  }

  const disposeContextEntry = (entry: WebRtcInstalledContext): void => {
    try {
      entry.kernelInstance?.dispose?.()
    } catch {
      // Best-effort kernel cleanup.
    }
    if (entry.pool && entry.ownsPool) {
      poolsByKernel.delete(entry.poolKey)
      try {
        entry.pool.releaseContext()
        void entry.pool.dispose()
      } catch {
        // Best-effort logical pool disposal (keeps mux workers warm).
      }
    }
  }

  const disposeAllContexts = (): void => {
    for (const entry of installedContexts.values()) {
      disposeContextEntry(entry)
    }
    installedContexts.clear()
    for (const pool of poolsByKernel.values()) {
      try {
        void pool.dispose()
      } catch {
        // Best-effort pool cleanup.
      }
    }
    poolsByKernel.clear()
  }

  const closeHost = (reason?: string): void => {
    if (closed) return
    closed = true
    disposeAllContexts()
    if (ownsWorkerTransport && workerTransport) {
      void workerTransport.dispose()
    }
    reassembler.clear()
    try {
      channel.close()
    } catch {
      // Best-effort close.
    }
    options.onClosed?.(reason)
  }

  const sendHello = (): void => {
    if (closed || channel.readyState !== 'open') return
    void sendMessage({
      opcode: LAN_OPCODES.HELLO,
      protocolVersion: LAN_PROTOCOL_VERSION,
      buildHash: LAN_PROTOCOL_BUILD_HASH,
      role: 'worker',
      challengeNonce,
      capabilities,
    }).catch((err) => closeHost(err instanceof Error ? err.message : String(err)))
  }

  channel.binaryType = 'arraybuffer'
  channel.bufferedAmountLowThreshold = DEFAULT_LOW_WATER_BYTES

  const handleMessage = async (msg: LanMessage): Promise<void> => {
    if (!authenticated) {
      if (msg.opcode !== LAN_OPCODES.AUTH) {
        await sendMessage({ opcode: LAN_OPCODES.AUTH_ERR, reason: 'authentication required' })
        closeHost('unauthenticated message')
        return
      }
      if (msg.protocolVersion !== LAN_PROTOCOL_VERSION || msg.buildHash !== LAN_PROTOCOL_BUILD_HASH) {
        await sendMessage({ opcode: LAN_OPCODES.AUTH_ERR, reason: 'protocol version mismatch' })
        closeHost('protocol mismatch')
        return
      }
      const ok = await verifyLanAuthMac(
        {
          token: options.token,
          challengeNonce,
          clientNonce: msg.clientNonce,
          protocolVersion: msg.protocolVersion,
          buildHash: msg.buildHash,
          role: 'coordinator',
        },
        msg.hmac,
      )
      if (!ok) {
        await sendMessage({ opcode: LAN_OPCODES.AUTH_ERR, reason: 'invalid pairing token' })
        closeHost('invalid pairing token')
        return
      }
      const serverProof = await computeLanAuthMac({
        token: options.token,
        challengeNonce,
        clientNonce: msg.clientNonce,
        protocolVersion: LAN_PROTOCOL_VERSION,
        buildHash: LAN_PROTOCOL_BUILD_HASH,
        role: 'worker',
      })
      authenticated = true
      options.onAuthenticated?.()
      await sendMessage({
        opcode: LAN_OPCODES.AUTH_OK,
        protocolVersion: LAN_PROTOCOL_VERSION,
        buildHash: LAN_PROTOCOL_BUILD_HASH,
        capabilities,
        serverProof,
      })
      return
    }

    switch (msg.opcode) {
      case LAN_OPCODES.PING:
        await sendMessage({ opcode: LAN_OPCODES.PONG, seq: msg.seq, sentAtMs: msg.sentAtMs })
        return
      case LAN_OPCODES.HAVE_BLOB:
        await sendMessage({
          opcode: LAN_OPCODES.HAVE_BLOB_REPLY,
          sha256: msg.sha256,
          has: blobCache.has(msg.sha256),
        })
        return
      case LAN_OPCODES.PUT_BLOB: {
        const ok = await blobCache.putVerified(msg.sha256, msg.data)
        await sendMessage({ opcode: LAN_OPCODES.PUT_BLOB_ACK, sha256: msg.sha256, ok })
        if (!ok) {
          await sendMessage({
            opcode: LAN_OPCODES.COMPUTE_ERROR,
            epoch: -1,
            batchId: -1,
            phase: 'setup',
            message: `lanCluster: PUT_BLOB SHA-256 verification failed for ${msg.sha256}`,
          })
        }
        return
      }
      case LAN_OPCODES.COMPUTE_INSTALL: {
        try {
          if (msg.computeProtocolVersion !== COMPUTE_POOL_PROTOCOL_VERSION) {
            throw new Error(`unsupported compute protocol ${msg.computeProtocolVersion}`)
          }
          const kernel = getRegisteredComputeKernel(msg.kernelId)
          if (!kernel) {
            throw new Error(`unknown compute kernel ${msg.kernelId}`)
          }
          const existing = installedContexts.get(msg.epoch)
          if (existing) {
            installedContexts.delete(msg.epoch)
            if (existing.inFlightBatches === 0) disposeContextEntry(existing)
            else existing.pendingRelease = true
          }
          while (installedContexts.size >= MAX_WEBRTC_CONTEXTS) {
            let evictedKey: number | undefined
            for (const [candidateEpoch, candidate] of installedContexts) {
              if (candidate.inFlightBatches === 0) {
                evictedKey = candidateEpoch
                break
              }
            }
            if (evictedKey === undefined) break
            const evicted = installedContexts.get(evictedKey)!
            installedContexts.delete(evictedKey)
            disposeContextEntry(evicted)
          }

          const hydrated = hydrateSetupBlobs(msg.setup, blobCache)
          const poolKey = `${msg.kernelId}::${msg.epoch}`
          const ctxKey = `rtc:${msg.kernelId}:${msg.epoch}`
          let pool: ComputePool<unknown, unknown, unknown> | null = null
          let ownsPool = false
          let kernelInstance: ComputeKernelInstance<unknown, unknown> | null = null
          if (workerTransport && workerTransport.supported) {
            if (workerTransport.createLogicalPool) {
              pool = poolsByKernel.get(poolKey) ?? null
              if (!pool) {
                pool = workerTransport.createLogicalPool(kernel, { maxWorkers })
                poolsByKernel.set(poolKey, pool)
              }
              ownsPool = true
            } else {
              pool = workerTransport.getOrCreatePool(kernel, { maxWorkers })
            }
            await pool.installContext(hydrated, ctxKey, maxWorkers)
          } else {
            kernelInstance = kernel.create(hydrated)
          }
          installedContexts.set(msg.epoch, {
            epoch: msg.epoch,
            kernelId: msg.kernelId,
            poolKey,
            pool,
            ownsPool,
            kernelInstance,
            setup: hydrated,
            contextKey: ctxKey,
            inFlightBatches: 0,
            pendingRelease: false,
          })
          await sendMessage({
            opcode: LAN_OPCODES.COMPUTE_INSTALLED,
            computeProtocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
            epoch: msg.epoch,
          })
        } catch (err) {
          await sendMessage({
            opcode: LAN_OPCODES.COMPUTE_ERROR,
            epoch: msg.epoch,
            batchId: -1,
            phase: 'setup',
            message: err instanceof Error ? err.message : String(err),
          })
        }
        return
      }
      case LAN_OPCODES.COMPUTE_BATCH: {
        const ctx = installedContexts.get(msg.epoch)
        if (!ctx) {
          await sendMessage({
            opcode: LAN_OPCODES.COMPUTE_ERROR,
            epoch: msg.epoch,
            batchId: msg.batchId,
            phase: 'setup',
            message: 'batch arrived without matching installed context',
          })
          return
        }
        // Touch LRU order.
        installedContexts.delete(msg.epoch)
        installedContexts.set(msg.epoch, ctx)
        ctx.inFlightBatches += 1
        void (async () => {
          try {
            const results = ctx.pool !== null
              ? await ctx.pool.runBatch(msg.jobs, {
                  setup: ctx.setup,
                  contextKey: ctx.contextKey,
                })
              : ctx.kernelInstance!.run(msg.jobs)
            options.onBatchExecuted?.(msg.jobs.length, blobCache.stats().hits)
            await sendMessage({
              opcode: LAN_OPCODES.COMPUTE_RESULT,
              epoch: msg.epoch,
              batchId: msg.batchId,
              results,
            })
          } catch (err) {
            await sendMessage({
              opcode: LAN_OPCODES.COMPUTE_ERROR,
              epoch: msg.epoch,
              batchId: msg.batchId,
              phase: 'compute',
              message: err instanceof Error ? err.message : String(err),
            })
          } finally {
            ctx.inFlightBatches = Math.max(0, ctx.inFlightBatches - 1)
            if (ctx.pendingRelease && ctx.inFlightBatches === 0) {
              disposeContextEntry(ctx)
            }
          }
        })()
        return
      }
      case LAN_OPCODES.COMPUTE_RELEASE: {
        const ctx = installedContexts.get(msg.epoch)
        if (ctx) {
          installedContexts.delete(msg.epoch)
          if (ctx.inFlightBatches === 0) disposeContextEntry(ctx)
          else ctx.pendingRelease = true
        }
        return
      }
      case LAN_OPCODES.DISPOSE:
        closeHost('disposed')
        return
      default:
        return
    }
  }

  channel.onmessage = (event) => {
    inboundChain = inboundChain.then(async () => {
      if (closed) return
      const packet = await normalizeInboundBytes(event.data)
      const frame = reassembler.push(packet)
      if (frame === null) return
      const msg = decodeLanMessage(frame, maxFrameBytes)
      await handleMessage(msg)
    }).catch((err) => closeHost(err instanceof Error ? err.message : String(err)))
  }
  channel.onclose = () => closeHost('channel closed')
  channel.onerror = () => closeHost('channel error')
  if (channel.readyState === 'open') sendHello()
  else channel.onopen = () => sendHello()

  return {
    dispose: () => closeHost('host disposed'),
  }
}

export function createLanWebRtcWorkerSource<TSetup = unknown, TJob = unknown, TResult = unknown>(
  peers: readonly LanWebRtcClientOptions[],
): ComputeWorkerSource<TSetup, TJob, TResult> {
  return {
    availableParallelism: peers.length > 0 ? peers.length + 2 : 1,
    create(index) {
      const cfg = peers[index % peers.length]
      return createLanWebRtcClientPort<TSetup, TJob, TResult>(cfg)
    },
  }
}
