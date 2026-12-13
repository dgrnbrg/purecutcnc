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
 * Binary WebSocket client transport implementing Seam 1 (`ComputeWorkerPort` /
 * `ComputeWorkerSource`) and `LanPeerPort` for LAN Compute Cluster.
 *
 * Runs identically in browser workers (`toolpath.worker.ts`), browser main
 * thread, and Node 20+ via standard `globalThis.WebSocket` with zero `node:*`
 * imports.
 */

import type {
  ComputeJob,
  ComputeJobResult,
  ComputeWorkerReply,
  ComputeWorkerRequest,
  ComputeWorkerSource,
} from '../computePool/protocol'
import { COMPUTE_POOL_PROTOCOL_VERSION } from '../computePool/protocol'
import type { LanPeerPort, LanPeerTelemetry } from './costModelRouter'
import {
  LAN_DEFAULT_BLOB_THRESHOLD_BYTES,
  LAN_MAX_FRAME_BYTES,
  LAN_OPCODES,
  LAN_PROTOCOL_BUILD_HASH,
  LAN_PROTOCOL_VERSION,
  computeLanAuthMac,
  decodeLanMessage,
  encodeLanMessage,
  extractSetupBlobs,
  type LanMessage,
  type LanPeerCapabilities,
} from './protocol'

export interface LanWebSocketLike {
  binaryType: string
  readyState: number
  onopen: ((event: unknown) => void) | null
  onmessage: ((event: { data: unknown }) => void) | null
  onerror: ((event: unknown) => void) | null
  onclose: ((event: { code?: number; reason?: string }) => void) | null
  send(data: ArrayBuffer | ArrayBufferView): void
  close(code?: number, reason?: string): void
}

export type LanWebSocketFactory = (url: string) => LanWebSocketLike

export interface LanWsClientOptions {
  readonly peerId: string
  readonly url: string
  readonly token: string
  readonly label?: string
  readonly blobThresholdBytes?: number
  readonly maxFrameBytes?: number
  readonly connectTimeoutMs?: number
  readonly initialBandwidthBytesPerSec?: number
  readonly socketFactory?: LanWebSocketFactory
}

function defaultSocketFactory(url: string): LanWebSocketLike {
  if (typeof WebSocket !== 'function') {
    throw new Error('lanCluster: WebSocket is unavailable in this environment')
  }
  return new WebSocket(url) as unknown as LanWebSocketLike
}

async function toUint8Array(data: unknown): Promise<Uint8Array> {
  if (data instanceof Uint8Array) return data
  if (data instanceof ArrayBuffer) return new Uint8Array(data)
  if (ArrayBuffer.isView(data)) {
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
  }
  if (typeof Blob !== 'undefined' && data instanceof Blob) {
    return new Uint8Array(await data.arrayBuffer())
  }
  throw new Error('lanCluster: unexpected non-binary WebSocket message')
}

export interface LanWsPeerClient<TSetup = unknown, TJob = unknown, TResult = unknown>
  extends LanPeerPort<TSetup, TJob, TResult> {
  connect(): Promise<LanPeerCapabilities>
  ping(): Promise<number>
}

export function createLanWsClientPort<TSetup = unknown, TJob = unknown, TResult = unknown>(
  options: LanWsClientOptions,
): LanWsPeerClient<TSetup, TJob, TResult> {
  const maxFrameBytes = options.maxFrameBytes ?? LAN_MAX_FRAME_BYTES
  const blobThresholdBytes = options.blobThresholdBytes ?? LAN_DEFAULT_BLOB_THRESHOLD_BYTES
  const connectTimeoutMs = options.connectTimeoutMs ?? 10_000
  const socketFactory = options.socketFactory ?? defaultSocketFactory

  let socket: LanWebSocketLike | null = null
  let connected = false
  let closed = false
  let capabilities: LanPeerCapabilities = { cores: 2, hasGpu: false, kernels: [] }
  let rttMs = 2
  let effectiveBandwidthBytesPerSec = options.initialBandwidthBytesPerSec ?? 25 * 1024 * 1024
  let meshBytesTransferred = 0
  let meshBytesSaved = 0
  let meshBlobHits = 0
  let pingSeq = 0

  let replyHandler: ((reply: ComputeWorkerReply<TResult>) => void) | null = null
  let failureHandler: ((error: Error) => void) | null = null
  const bufferedReplies: ComputeWorkerReply<TResult>[] = []
  let bufferedFailure: Error | null = null
  let connectPromise: Promise<LanPeerCapabilities> | null = null
  let connectResolve: ((caps: LanPeerCapabilities) => void) | null = null
  let connectReject: ((err: Error) => void) | null = null
  let outboundChain: Promise<void> = Promise.resolve()

  const pendingHaveBlob = new Map<string, { resolve: (has: boolean) => void; reject: (err: Error) => void }>()
  const pendingPutBlob = new Map<string, { resolve: () => void; reject: (err: Error) => void }>()
  const pendingPings = new Map<number, { sentAt: number; resolve: (rtt: number) => void; reject: (err: Error) => void }>()

  const emitReply = (reply: ComputeWorkerReply<TResult>): void => {
    if (replyHandler !== null) replyHandler(reply)
    else bufferedReplies.push(reply)
  }

  const failTransport = (error: Error): void => {
    if (closed) return
    closed = true
    connected = false
    for (const waiter of pendingHaveBlob.values()) waiter.reject(error)
    pendingHaveBlob.clear()
    for (const waiter of pendingPutBlob.values()) waiter.reject(error)
    pendingPutBlob.clear()
    for (const waiter of pendingPings.values()) waiter.reject(error)
    pendingPings.clear()
    if (connectReject !== null) {
      const rej = connectReject
      connectResolve = null
      connectReject = null
      rej(error)
    }
    try {
      socket?.close()
    } catch {
      // Best-effort close.
    }
    if (failureHandler !== null) failureHandler(error)
    else bufferedFailure = error
  }

  const sendFrame = (msg: LanMessage): void => {
    if (!socket || closed) {
      throw new Error(`lanCluster: WebSocket peer ${options.peerId} is closed`)
    }
    const frame = encodeLanMessage(msg, { maxFrameBytes })
    socket.send(frame)
  }

  const handleLanMessage = async (msg: LanMessage): Promise<void> => {
    switch (msg.opcode) {
      case LAN_OPCODES.HELLO: {
        if (msg.protocolVersion !== LAN_PROTOCOL_VERSION) {
          throw new Error(
            `lanCluster: peer protocol version ${msg.protocolVersion} != ${LAN_PROTOCOL_VERSION}`,
          )
        }
        if (msg.buildHash !== LAN_PROTOCOL_BUILD_HASH) {
          throw new Error(
            `lanCluster: peer build hash ${msg.buildHash} != ${LAN_PROTOCOL_BUILD_HASH}`,
          )
        }
        capabilities = msg.capabilities
        const hmac = await computeLanAuthMac({
          token: options.token,
          challengeNonce: msg.challengeNonce,
          protocolVersion: msg.protocolVersion,
          buildHash: msg.buildHash,
          role: 'coordinator',
        })
        sendFrame({
          opcode: LAN_OPCODES.AUTH,
          protocolVersion: LAN_PROTOCOL_VERSION,
          buildHash: LAN_PROTOCOL_BUILD_HASH,
          hmac,
        })
        return
      }
      case LAN_OPCODES.AUTH_OK: {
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
      case LAN_OPCODES.AUTH_ERR: {
        throw new Error(`lanCluster: authentication rejected (${msg.reason})`)
      }
      case LAN_OPCODES.HAVE_BLOB_REPLY: {
        const waiter = pendingHaveBlob.get(msg.sha256)
        if (waiter) {
          pendingHaveBlob.delete(msg.sha256)
          waiter.resolve(msg.has)
        }
        return
      }
      case LAN_OPCODES.PUT_BLOB_ACK: {
        const waiter = pendingPutBlob.get(msg.sha256)
        if (waiter) {
          pendingPutBlob.delete(msg.sha256)
          if (msg.ok) waiter.resolve()
          else waiter.reject(new Error(`lanCluster: peer rejected blob ${msg.sha256}`))
        }
        return
      }
      case LAN_OPCODES.COMPUTE_INSTALLED:
        emitReply({
          kind: 'installed',
          protocolVersion: msg.computeProtocolVersion,
          epoch: msg.epoch,
        })
        return
      case LAN_OPCODES.COMPUTE_RESULT:
        emitReply({
          kind: 'result',
          epoch: msg.epoch,
          batchId: msg.batchId,
          results: msg.results as readonly ComputeJobResult<TResult>[],
        })
        return
      case LAN_OPCODES.COMPUTE_ERROR:
        emitReply({
          kind: 'error',
          epoch: msg.epoch,
          batchId: msg.batchId,
          phase: msg.phase,
          message: msg.message,
        })
        return
      case LAN_OPCODES.PONG: {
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
        sendFrame({ opcode: LAN_OPCODES.PONG, seq: msg.seq, sentAtMs: msg.sentAtMs })
        return
      default:
        return
    }
  }

  const connect = (): Promise<LanPeerCapabilities> => {
    if (connectPromise) return connectPromise
    connectPromise = new Promise<LanPeerCapabilities>((resolve, reject) => {
      if (closed) {
        reject(new Error('lanCluster: peer already closed'))
        return
      }
      connectResolve = resolve
      connectReject = reject
      const timer = setTimeout(() => {
        failTransport(new Error(`lanCluster: WebSocket handshake timeout (${connectTimeoutMs}ms)`))
      }, connectTimeoutMs)
      ;(timer as unknown as { unref?: () => void }).unref?.()

      const clearTimer = (): void => clearTimeout(timer)
      const prevResolve = connectResolve
      const prevReject = connectReject
      connectResolve = (caps) => {
        clearTimer()
        prevResolve(caps)
      }
      connectReject = (err) => {
        clearTimer()
        prevReject(err)
      }

      try {
        socket = socketFactory(options.url)
        socket.binaryType = 'arraybuffer'
      } catch (err) {
        failTransport(err instanceof Error ? err : new Error(String(err)))
        return
      }

      socket.onmessage = (event) => {
        void toUint8Array(event.data)
          .then((bytes) => decodeLanMessage(bytes, maxFrameBytes))
          .then((msg) => handleLanMessage(msg))
          .catch((err) => failTransport(err instanceof Error ? err : new Error(String(err))))
      }

      socket.onerror = () => {
        failTransport(new Error(`lanCluster: WebSocket error connecting to ${options.url}`))
      }

      socket.onclose = (event) => {
        if (!closed) {
          failTransport(
            new Error(
              `lanCluster: WebSocket closed (${event.code ?? 1006}${event.reason ? `: ${event.reason}` : ''})`,
            ),
          )
        }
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
        try {
          sendFrame({ opcode: LAN_OPCODES.HAVE_BLOB, sha256 })
        } catch (err) {
          pendingHaveBlob.delete(sha256)
          reject(err instanceof Error ? err : new Error(String(err)))
        }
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
          try {
            sendFrame({ opcode: LAN_OPCODES.PUT_BLOB, sha256, data })
          } catch (err) {
            pendingPutBlob.delete(sha256)
            reject(err instanceof Error ? err : new Error(String(err)))
          }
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
    label: options.label ?? options.url,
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
          try {
            sendFrame({ opcode: LAN_OPCODES.PING, seq, sentAtMs: sentAt })
          } catch (err) {
            pendingPings.delete(seq)
            reject(err instanceof Error ? err : new Error(String(err)))
          }
        })
      })
    },
    getTelemetry(): LanPeerTelemetry {
      return {
        peerId: options.peerId,
        label: options.label ?? options.url,
        cores: capabilities.cores,
        hasGpu: capabilities.hasGpu,
        rttMs,
        effectiveBandwidthBytesPerSec,
        remoteThroughputFactor: Math.max(1, capabilities.cores / 2),
        healthy: connected && !closed,
        consecutiveFailures: 0,
        circuitOpenUntilMs: 0,
        meshBytesTransferred,
        meshBytesSaved,
        meshBlobHits,
      }
    },
    prepareInstall: prepareInstallInternal,
    post(message: ComputeWorkerRequest<TSetup, TJob>): void {
      if (closed) {
        throw new Error(`lanCluster: WebSocket peer ${options.peerId} is closed`)
      }
      if (message.kind === 'install') {
        enqueueOutbound(async () => {
          await connect()
          let outboundSetup = message.setup
          // If caller didn't invoke prepareInstall already, check if blobs remain to dehydrate.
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
          sendFrame({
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
          sendFrame({
            opcode: LAN_OPCODES.COMPUTE_BATCH,
            epoch: message.epoch,
            batchId: message.batchId,
            jobs: message.jobs as readonly ComputeJob<unknown>[],
          })
        })
        return
      }
      if (message.kind === 'releaseContext') {
        enqueueOutbound(async () => {
          if (!connected) return
          sendFrame({ opcode: LAN_OPCODES.COMPUTE_RELEASE, epoch: message.epoch })
        })
        return
      }
      if (message.kind === 'ping') {
        enqueueOutbound(async () => {
          if (!connected) return
          const seq = (pingSeq += 1)
          sendFrame({ opcode: LAN_OPCODES.PING, seq, sentAtMs: performance.now() })
        })
        return
      }
      if (message.kind === 'dispose') {
        try {
          if (connected && !closed) sendFrame({ opcode: LAN_OPCODES.DISPOSE })
        } catch {
          // Best-effort dispose send.
        }
        closed = true
        connected = false
        try {
          socket?.close()
        } catch {
          // Best-effort close.
        }
      }
    },
    onReply(handler) {
      replyHandler = handler
      while (bufferedReplies.length > 0) {
        handler(bufferedReplies.shift()!)
      }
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
      try {
        socket?.close()
      } catch {
        // Best-effort close.
      }
    },
  }
}

export function createLanWsWorkerSource<TSetup = unknown, TJob = unknown, TResult = unknown>(
  endpoints: readonly LanWsClientOptions[],
): ComputeWorkerSource<TSetup, TJob, TResult> {
  return {
    availableParallelism: endpoints.length > 0 ? endpoints.length + 2 : 1,
    create(index) {
      const endpoint = endpoints[index % endpoints.length]
      return createLanWsClientPort<TSetup, TJob, TResult>(endpoint)
    },
  }
}
