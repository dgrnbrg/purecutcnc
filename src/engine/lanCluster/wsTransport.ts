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
 * Portability & Security:
 * - Zero static `node:*` or `./wsNodeClient` imports so Vite/Rollup worker
 *   bundles (`toolpath.worker.ts`) remain 100% browser-clean.
 * - Uses `globalThis.WebSocket` when available, injected `options.socketFactory`
 *   otherwise, or a runtime `process.getBuiltinModule?.('node:http'|'node:https'|'node:crypto')`
 *   RFC 6455 fallback in Node 20 environments lacking global `WebSocket`.
 * - Enforces mutual `AUTH`/`AUTH_OK` `serverProof` verification and per-session
 *   `HMAC-SHA256` + monotonic `seq` framing on all post-handshake messages,
 *   assigning `seq` strictly inside `wireSendChain` right before `crypto.subtle.sign`.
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
  deriveLanSessionMacKey,
  encodeLanMessage,
  extractSetupBlobs,
  measureLanCpuBenchmarkScore,
  measureSetupBlobFootprint,
  randomChallengeNonce,
  verifyLanAuthMac,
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

export type LanWsConnectionStatus = 'connecting' | 'connected' | 'disconnected' | 'error'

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
  readonly onTelemetryChange?: () => void
  readonly onStatusChange?: (status: LanWsConnectionStatus, error?: string) => void
}

const WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'
const ASCII_ENCODER = new TextEncoder()
const UTF8_DECODER = new TextDecoder('utf-8', { fatal: false })

interface NodeBuiltinSocket {
  destroyed: boolean
  write(chunk: Uint8Array): boolean
  end(): void
  destroy(): void
  on(event: 'data', listener: (chunk: Uint8Array) => void): void
  on(event: 'error', listener: (err: unknown) => void): void
  on(event: 'close', listener: () => void): void
}

interface NodeBuiltinRequest {
  on(
    event: 'upgrade',
    listener: (res: { headers: Record<string, string | string[] | undefined> }, socket: NodeBuiltinSocket, head: Uint8Array) => void,
  ): void
  on(event: 'response', listener: (res: { statusCode?: number; resume(): void }) => void): void
  on(event: 'error', listener: (err: unknown) => void): void
  end(): void
}

interface NodeHttpLike {
  request(options: Record<string, unknown>): NodeBuiltinRequest
}

interface NodeCryptoLike {
  randomBytes(size: number): Uint8Array
  createHash(alg: string): {
    update(data: string): { digest(enc: 'base64'): string }
  }
}

function bytesToBase64(bytes: Uint8Array): string {
  if (typeof btoa === 'function') {
    let bin = ''
    for (let i = 0; i < bytes.length; i += 1) bin += String.fromCharCode(bytes[i])
    return btoa(bin)
  }
  const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'
  let out = ''
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i]
    const b1 = i + 1 < bytes.length ? bytes[i + 1] : 0
    const b2 = i + 2 < bytes.length ? bytes[i + 2] : 0
    const n = (b0 << 16) | (b1 << 8) | b2
    out += alphabet[(n >>> 18) & 63]
    out += alphabet[(n >>> 12) & 63]
    out += i + 1 < bytes.length ? alphabet[(n >>> 6) & 63] : '='
    out += i + 2 < bytes.length ? alphabet[n & 63] : '='
  }
  return out
}

function concatBytes(a: Uint8Array, b: Uint8Array): Uint8Array {
  if (a.byteLength === 0) return b
  if (b.byteLength === 0) return a
  const out = new Uint8Array(a.byteLength + b.byteLength)
  out.set(a, 0)
  out.set(b, a.byteLength)
  return out
}

function encodeFallbackClientWsFrame(
  opcode: number,
  payload: Uint8Array,
  randomBytesFn: (n: number) => Uint8Array,
): Uint8Array {
  const len = payload.byteLength
  let headerLen = 2
  if (len >= 126 && len <= 0xffff) headerLen = 4
  else if (len > 0xffff) headerLen = 10

  const maskKey = randomBytesFn(4)
  const frame = new Uint8Array(headerLen + 4 + len)
  const view = new DataView(frame.buffer)
  frame[0] = 0x80 | (opcode & 0x0f)
  if (len < 126) {
    frame[1] = 0x80 | len
  } else if (len <= 0xffff) {
    frame[1] = 0x80 | 126
    view.setUint16(2, len, false)
  } else {
    frame[1] = 0x80 | 127
    view.setUint32(2, Math.floor(len / 0x100000000), false)
    view.setUint32(6, len >>> 0, false)
  }
  frame.set(maskKey, headerLen)
  const dataOffset = headerLen + 4
  for (let i = 0; i < len; i += 1) {
    frame[dataOffset + i] = payload[i] ^ maskKey[i & 3]
  }
  return frame
}

function createBuiltinNodeSocket(
  url: string,
  maxFrameBytes: number,
): LanWebSocketLike | null {
  const proc = (globalThis as { process?: { getBuiltinModule?: (id: string) => unknown } }).process
  const getBuiltin = proc?.getBuiltinModule
  if (typeof getBuiltin !== 'function') return null

  const httpMod = getBuiltin('node:http') as NodeHttpLike | undefined
  const httpsMod = getBuiltin('node:https') as NodeHttpLike | undefined
  const cryptoMod = getBuiltin('node:crypto') as NodeCryptoLike | undefined
  if (!httpMod || !cryptoMod) return null

  const parsed = new URL(url)
  if (parsed.protocol !== 'ws:' && parsed.protocol !== 'wss:') {
    throw new Error(`lanCluster: unsupported WebSocket URL protocol ${parsed.protocol}`)
  }
  const isTls = parsed.protocol === 'wss:'
  if (isTls && !httpsMod) return null

  const nonceBytes = cryptoMod.randomBytes(16)
  const wsKey = bytesToBase64(nonceBytes)
  const expectedAccept = cryptoMod.createHash('sha1').update(`${wsKey}${WS_GUID}`).digest('base64')

  let activeSocket: NodeBuiltinSocket | null = null
  let closedNotified = false
  let rxBuffer: Uint8Array = new Uint8Array(0)
  let fragmentedOpcode = 0
  let fragments: Uint8Array[] = []
  let fragmentedBytes = 0

  const ws: LanWebSocketLike = {
    binaryType: 'arraybuffer',
    readyState: 0,
    onopen: null,
    onmessage: null,
    onerror: null,
    onclose: null,
    send(data) {
      if (ws.readyState !== 1 || !activeSocket || activeSocket.destroyed) {
        throw new Error('lanCluster: WebSocket is not open')
      }
      const bytes = data instanceof ArrayBuffer
        ? new Uint8Array(data)
        : new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
      activeSocket.write(encodeFallbackClientWsFrame(0x2, bytes, cryptoMod.randomBytes))
    },
    close(code = 1000, reason = '') {
      if (ws.readyState >= 2) return
      ws.readyState = 2
      if (activeSocket && !activeSocket.destroyed) {
        const reasonBytes = ASCII_ENCODER.encode(reason).subarray(0, 123)
        const payload = new Uint8Array(2 + reasonBytes.byteLength)
        new DataView(payload.buffer).setUint16(0, code, false)
        payload.set(reasonBytes, 2)
        try {
          activeSocket.write(encodeFallbackClientWsFrame(0x8, payload, cryptoMod.randomBytes))
        } catch {
          // Best-effort close frame.
        }
        activeSocket.end()
      }
      ws.readyState = 3
      if (!closedNotified) {
        closedNotified = true
        ws.onclose?.({ code, reason })
      }
    },
  }

  const failSocket = (err: unknown, code = 1006, reason?: string): void => {
    if (ws.readyState === 3) return
    ws.readyState = 3
    if (activeSocket && !activeSocket.destroyed) activeSocket.destroy()
    ws.onerror?.(err)
    if (!closedNotified) {
      closedNotified = true
      ws.onclose?.({
        code,
        reason: reason ?? (err instanceof Error ? err.message : String(err)),
      })
    }
  }

  const decodeChunk = (chunk: Uint8Array): void => {
    if (ws.readyState === 3) return
    rxBuffer = concatBytes(rxBuffer, chunk)
    while (rxBuffer.byteLength >= 2) {
      const b0 = rxBuffer[0]
      const b1 = rxBuffer[1]
      const fin = (b0 & 0x80) !== 0
      const opcode = b0 & 0x0f
      const masked = (b1 & 0x80) !== 0
      let payloadLen = b1 & 0x7f
      let offset = 2
      const view = new DataView(rxBuffer.buffer, rxBuffer.byteOffset, rxBuffer.byteLength)

      if (payloadLen === 126) {
        if (rxBuffer.byteLength < 4) break
        payloadLen = view.getUint16(2, false)
        offset = 4
      } else if (payloadLen === 127) {
        if (rxBuffer.byteLength < 10) break
        const hi = view.getUint32(2, false)
        const lo = view.getUint32(6, false)
        const fullLen = hi * 0x100000000 + lo
        if (fullLen > maxFrameBytes) {
          throw new RangeError(`ws: frame length ${fullLen} exceeds max ${maxFrameBytes}`)
        }
        payloadLen = fullLen
        offset = 10
      }

      if (payloadLen > maxFrameBytes) {
        throw new RangeError(`ws: frame length ${payloadLen} exceeds max ${maxFrameBytes}`)
      }

      const maskBytes = masked ? 4 : 0
      const totalBytes = offset + maskBytes + payloadLen
      if (rxBuffer.byteLength < totalBytes) break

      let payload: Uint8Array
      if (masked) {
        const maskKey = rxBuffer.subarray(offset, offset + 4)
        const raw = rxBuffer.subarray(offset + 4, totalBytes)
        payload = new Uint8Array(payloadLen)
        for (let i = 0; i < payloadLen; i += 1) {
          payload[i] = raw[i] ^ maskKey[i & 3]
        }
      } else {
        payload = rxBuffer.slice(offset, totalBytes)
      }
      rxBuffer = rxBuffer.subarray(totalBytes)

      const emitCompleted = (msgPayload: Uint8Array, msgOpcode: number): boolean => {
        if (msgOpcode === 0x8) {
          const msgView = new DataView(msgPayload.buffer, msgPayload.byteOffset, msgPayload.byteLength)
          const closeCode = msgPayload.byteLength >= 2 ? msgView.getUint16(0, false) : 1005
          const closeReason = msgPayload.byteLength > 2
            ? UTF8_DECODER.decode(msgPayload.subarray(2))
            : ''
          ws.readyState = 3
          if (activeSocket && !activeSocket.destroyed) activeSocket.destroy()
          if (!closedNotified) {
            closedNotified = true
            ws.onclose?.({ code: closeCode, reason: closeReason })
          }
          return false
        }
        if (msgOpcode === 0x9) {
          if (activeSocket && !activeSocket.destroyed) {
            activeSocket.write(encodeFallbackClientWsFrame(0xA, msgPayload, cryptoMod.randomBytes))
          }
          return true
        }
        if (msgOpcode === 0xA) return true
        const copy = new Uint8Array(msgPayload.byteLength)
        copy.set(msgPayload)
        ws.onmessage?.({ data: copy.buffer })
        return true
      }

      if (opcode >= 0x8) {
        if (!emitCompleted(payload, opcode)) return
        continue
      }

      if (opcode !== 0x0) {
        if (fragments.length > 0) {
          throw new Error('ws: unexpected non-continuation frame during fragmented message')
        }
        if (fin) {
          emitCompleted(payload, opcode)
        } else {
          fragmentedOpcode = opcode
          fragments = [payload]
          fragmentedBytes = payload.byteLength
        }
      } else {
        if (fragments.length === 0) {
          throw new Error('ws: unexpected continuation frame')
        }
        if (fragmentedBytes + payload.byteLength > maxFrameBytes) {
          throw new RangeError('ws: fragmented message exceeds maxFrameBytes')
        }
        fragments.push(payload)
        fragmentedBytes += payload.byteLength
        if (fin) {
          const combined = new Uint8Array(fragmentedBytes)
          let pos = 0
          for (const part of fragments) {
            combined.set(part, pos)
            pos += part.byteLength
          }
          const op = fragmentedOpcode
          fragments = []
          fragmentedBytes = 0
          fragmentedOpcode = 0
          emitCompleted(combined, op)
        }
      }
    }
  }

  const reqMod = isTls ? httpsMod! : httpMod
  const req = reqMod.request({
    hostname: parsed.hostname,
    port: parsed.port ? Number(parsed.port) : (isTls ? 443 : 80),
    path: `${parsed.pathname || '/'}${parsed.search}`,
    method: 'GET',
    headers: {
      Connection: 'Upgrade',
      Upgrade: 'websocket',
      'Sec-WebSocket-Version': '13',
      'Sec-WebSocket-Key': wsKey,
    },
  })

  req.on('response', (res) => {
    res.resume()
    failSocket(new Error(`ws: unexpected HTTP ${res.statusCode ?? 0}`), 1006, `HTTP ${res.statusCode ?? 0}`)
  })
  req.on('error', (err) => failSocket(err))
  req.on('upgrade', (res, socket, head) => {
    if (res.headers['sec-websocket-accept'] !== expectedAccept) {
      socket.destroy()
      failSocket(new Error('ws: Sec-WebSocket-Accept mismatch'), 1002, 'invalid Sec-WebSocket-Accept')
      return
    }
    activeSocket = socket
    ws.readyState = 1
    ws.onopen?.({})
    socket.on('data', (chunk) => {
      try {
        decodeChunk(chunk)
      } catch (err) {
        failSocket(err, 1002, err instanceof Error ? err.message : String(err))
      }
    })
    socket.on('error', (err) => failSocket(err))
    socket.on('close', () => {
      if (ws.readyState !== 3) {
        ws.readyState = 3
        if (!closedNotified) {
          closedNotified = true
          ws.onclose?.({ code: 1006, reason: '' })
        }
      }
    })
    if (head && head.byteLength > 0) {
      try {
        decodeChunk(head)
      } catch (err) {
        failSocket(err, 1002, err instanceof Error ? err.message : String(err))
      }
    }
  })

  req.end()
  return ws
}

function defaultSocketFactory(url: string, maxFrameBytes: number): LanWebSocketLike {
  if (typeof WebSocket === 'function') {
    return new WebSocket(url) as unknown as LanWebSocketLike
  }
  const fallback = createBuiltinNodeSocket(url, maxFrameBytes)
  if (fallback !== null) {
    return fallback
  }
  throw new Error('lanCluster: WebSocket is unavailable in this environment')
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
  const socketFactory: LanWebSocketFactory = options.socketFactory
    ?? ((url) => defaultSocketFactory(url, maxFrameBytes))

  let socket: LanWebSocketLike | null = null
  let connected = false
  let closed = false
  let authenticated = false
  let sessionMacKey: CryptoKey | null = null
  let nextOutboundSeq = 1
  let expectedInboundSeq = 1
  let pendingHandshake: {
    readonly challengeNonce: Uint8Array
    readonly clientNonce: Uint8Array
    readonly protocolVersion: number
    readonly buildHash: string
  } | null = null

  let capabilities: LanPeerCapabilities = { cores: 2, hasGpu: false, kernels: [] }
  let rttMs = 2
  let effectiveBandwidthBytesPerSec = options.initialBandwidthBytesPerSec ?? 80 * 1024 * 1024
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

  // Two distinct chains:
  // - `outboundChain`: orders high-level operations (install -> batch -> release)
  // - `wireSendChain`: leaf-only lock around monotonic `seq` assignment, async HMAC sign, and `socket.send`
  // Keeping `wireSendChain` separate prevents deadlock when `prepareInstallInternal` awaits `HAVE_BLOB_REPLY`
  // inside `outboundChain`.
  let outboundChain: Promise<void> = Promise.resolve()
  let wireSendChain: Promise<void> = Promise.resolve()
  let inboundChain: Promise<void> = Promise.resolve()

  const pendingHaveBlob = new Map<string, { resolve: (has: boolean) => void; reject: (err: Error) => void }>()
  const pendingPutBlob = new Map<string, { resolve: () => void; reject: (err: Error) => void }>()
  const pendingPings = new Map<number, { sentAt: number; resolve: (rtt: number) => void; reject: (err: Error) => void }>()
  const knownResidentHashes = new Set<string>()

  const emitReply = (reply: ComputeWorkerReply<TResult>): void => {
    if (replyHandler !== null) replyHandler(reply)
    else bufferedReplies.push(reply)
  }

  const failTransport = (error: Error, closeCode = 1008): void => {
    if (closed) return
    closed = true
    connected = false
    authenticated = false
    sessionMacKey = null
    knownResidentHashes.clear()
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
      socket?.close(closeCode, error.message.slice(0, 100))
    } catch {
      // Best-effort close.
    }
    options.onStatusChange?.('error', error.message)
    options.onTelemetryChange?.()
    if (failureHandler !== null) failureHandler(error)
    else bufferedFailure = error
  }

  const sendWireFrame = (msg: LanMessage, useSessionMac: boolean): Promise<void> => {
    const task = wireSendChain.then(async () => {
      if (!socket || closed) {
        throw new Error(`lanCluster: WebSocket peer ${options.peerId} is closed`)
      }
      if (useSessionMac) {
        if (!sessionMacKey) {
          throw new Error(`lanCluster: WebSocket peer ${options.peerId} missing session MAC key`)
        }
        const seq = nextOutboundSeq
        nextOutboundSeq += 1
        const frame = await encodeLanMessage(msg, {
          maxFrameBytes,
          macKey: sessionMacKey,
          seq,
        })
        if (!socket || closed) {
          throw new Error(`lanCluster: WebSocket peer ${options.peerId} is closed`)
        }
        socket.send(frame)
      } else {
        const frame = encodeLanMessage(msg, { maxFrameBytes })
        socket.send(frame)
      }
    })
    wireSendChain = task.catch(() => {})
    return task
  }

  const handleLanMessage = async (msg: LanMessage): Promise<void> => {
    switch (msg.opcode) {
      case LAN_OPCODES.HELLO: {
        if (authenticated || pendingHandshake !== null) {
          throw new Error('lanCluster: unexpected duplicate HELLO message')
        }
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
        const clientNonce = randomChallengeNonce(32)
        pendingHandshake = {
          challengeNonce: msg.challengeNonce,
          clientNonce,
          protocolVersion: msg.protocolVersion,
          buildHash: msg.buildHash,
        }
        const hmac = await computeLanAuthMac({
          token: options.token,
          challengeNonce: msg.challengeNonce,
          clientNonce,
          protocolVersion: msg.protocolVersion,
          buildHash: msg.buildHash,
          role: 'coordinator',
        })
        await sendWireFrame({
          opcode: LAN_OPCODES.AUTH,
          protocolVersion: LAN_PROTOCOL_VERSION,
          buildHash: LAN_PROTOCOL_BUILD_HASH,
          clientNonce,
          hmac,
        }, false)
        return
      }
      case LAN_OPCODES.AUTH_OK: {
        if (authenticated || pendingHandshake === null) {
          throw new Error('lanCluster: unexpected AUTH_OK without pending HELLO')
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
          throw new Error('lanCluster: peer failed server auth proof verification')
        }
        sessionMacKey = await deriveLanSessionMacKey(
          options.token,
          pendingHandshake.challengeNonce,
          pendingHandshake.clientNonce,
        )
        pendingHandshake = null
        nextOutboundSeq = 1
        expectedInboundSeq = 1
        authenticated = true
        capabilities = msg.capabilities
        connected = true
        if (connectResolve !== null) {
          const res = connectResolve
          connectResolve = null
          connectReject = null
          res(capabilities)
        }
        options.onStatusChange?.('connected')
        options.onTelemetryChange?.()
        emitReply({ kind: 'ready', protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION })
        return
      }
      case LAN_OPCODES.AUTH_ERR: {
        throw new Error(`lanCluster: authentication rejected (${msg.reason})`)
      }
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
          else waiter.reject(new Error(`lanCluster: peer rejected blob ${msg.sha256}`))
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
      case LAN_OPCODES.COMPUTE_RESULT:
        if (!authenticated) {
          throw new Error('lanCluster: unexpected COMPUTE_RESULT before authentication')
        }
        emitReply({
          kind: 'result',
          epoch: msg.epoch,
          batchId: msg.batchId,
          results: msg.results as readonly ComputeJobResult<TResult>[],
        })
        return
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
          options.onTelemetryChange?.()
          waiter.resolve(measured)
        }
        return
      }
      case LAN_OPCODES.PING:
        if (!authenticated) {
          throw new Error('lanCluster: unexpected PING before authentication')
        }
        await sendWireFrame({ opcode: LAN_OPCODES.PONG, seq: msg.seq, sentAtMs: msg.sentAtMs }, true)
        return
      default:
        throw new Error(`lanCluster: unexpected opcode ${msg.opcode}`)
    }
  }

  const connect = (): Promise<LanPeerCapabilities> => {
    if (connectPromise) return connectPromise
    connectPromise = new Promise<LanPeerCapabilities>((resolve, reject) => {
      if (closed) {
        reject(new Error('lanCluster: peer already closed'))
        return
      }
      options.onStatusChange?.('connecting')
      options.onTelemetryChange?.()
      connectResolve = resolve
      connectReject = reject
      const timer = setTimeout(() => {
        failTransport(new Error(`lanCluster: WebSocket handshake timeout (${connectTimeoutMs}ms)`), 1008)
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
        inboundChain = inboundChain.then(async () => {
          if (closed) return
          const bytes = await toUint8Array(event.data)
          const msg = authenticated && sessionMacKey !== null
            ? await decodeLanMessage(bytes, {
                maxFrameBytes,
                macKey: sessionMacKey,
                expectedMinSeq: expectedInboundSeq,
                onSeq: (seq) => {
                  expectedInboundSeq = seq + 1
                },
              })
            : decodeLanMessage(bytes, maxFrameBytes)
          await handleLanMessage(msg)
        }).catch((err) => {
          failTransport(err instanceof Error ? err : new Error(String(err)), 1008)
        })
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
        void sendWireFrame({ opcode: LAN_OPCODES.HAVE_BLOB, sha256 }, true).catch((err) => {
          pendingHaveBlob.delete(sha256)
          reject(err instanceof Error ? err : new Error(String(err)))
        })
      })
      if (has) {
        blobHits += 1
        savedBytes += data.byteLength
        meshBlobHits += 1
        meshBytesSaved += data.byteLength
        options.onTelemetryChange?.()
      } else {
        const t0 = performance.now()
        await new Promise<void>((resolve, reject) => {
          pendingPutBlob.set(sha256, { resolve, reject })
          void sendWireFrame({ opcode: LAN_OPCODES.PUT_BLOB, sha256, data }, true).catch((err) => {
            pendingPutBlob.delete(sha256)
            reject(err instanceof Error ? err : new Error(String(err)))
          })
        })
        const dt = Math.max(0.5, performance.now() - t0)
        const sampleBps = (data.byteLength / dt) * 1000
        effectiveBandwidthBytesPerSec = 0.65 * effectiveBandwidthBytesPerSec + 0.35 * sampleBps
        txBytes += data.byteLength
        meshBytesTransferred += data.byteLength
        options.onTelemetryChange?.()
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
          void sendWireFrame({ opcode: LAN_OPCODES.PING, seq, sentAtMs: sentAt }, true).catch((err) => {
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
        label: options.label ?? options.url,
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
      if (closed) {
        throw new Error(`lanCluster: WebSocket peer ${options.peerId} is closed`)
      }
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
          await sendWireFrame({
            opcode: LAN_OPCODES.COMPUTE_INSTALL,
            kernelId: message.kernelId,
            computeProtocolVersion: message.protocolVersion,
            epoch: message.epoch,
            setup: outboundSetup,
          }, true)
        })
        return
      }
      if (message.kind === 'batch') {
        enqueueOutbound(async () => {
          await connect()
          try {
            await sendWireFrame({
              opcode: LAN_OPCODES.COMPUTE_BATCH,
              epoch: message.epoch,
              batchId: message.batchId,
              jobs: message.jobs as readonly ComputeJob<unknown>[],
            }, true)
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
          if (!connected) return
          await sendWireFrame({ opcode: LAN_OPCODES.COMPUTE_RELEASE, epoch: message.epoch }, true)
        })
        return
      }
      if (message.kind === 'ping') {
        enqueueOutbound(async () => {
          if (!connected) return
          const seq = (pingSeq += 1)
          await sendWireFrame({ opcode: LAN_OPCODES.PING, seq, sentAtMs: performance.now() }, true)
        })
        return
      }
      if (message.kind === 'dispose') {
        void (async () => {
          if (connected && !closed && authenticated && sessionMacKey !== null) {
            try {
              await sendWireFrame({ opcode: LAN_OPCODES.DISPOSE }, true)
            } catch {
              // Best-effort dispose send.
            }
          }
          closed = true
          connected = false
          authenticated = false
          sessionMacKey = null
          knownResidentHashes.clear()
          try {
            socket?.close(1000, 'dispose')
          } catch {
            // Best-effort close.
          }
          options.onStatusChange?.('disconnected')
          options.onTelemetryChange?.()
        })()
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
      authenticated = false
      sessionMacKey = null
      knownResidentHashes.clear()
      try {
        socket?.close(1000, 'terminated')
      } catch {
        // Best-effort close.
      }
      options.onStatusChange?.('disconnected')
      options.onTelemetryChange?.()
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
