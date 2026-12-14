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
 * Binary wire protocol, bounded framing, SCTP-safe 64 KiB chunking,
 * SHA-256 content-addressed blob cache (`HAVE_BLOB`/`PUT_BLOB`), and
 * WebCrypto `HMAC-SHA256` session authentication + monotonic per-frame MACs
 * for LAN Compute Cluster.
 *
 * Security invariants:
 * - Zero `eval`, zero `new Function`, zero dynamic code/WASM execution from the wire.
 * - Frame headers validate `magic`, `version`, and `payloadLen <= maxFrameBytes`
 *   BEFORE allocating any payload or output buffer.
 * - Post-handshake frames carry `LAN_FRAME_FLAG_AUTHENTICATED` (`0x02`) with a
 *   `u32 seq + 32-byte HMAC-SHA256` trailer authenticated over `(seq || header || wirePayload)`
 *   before LZ4 decompression or structured deserialization.
 * - `LanBlobCache.putVerified` verifies `SHA-256(data) === sha256` before caching.
 */

import type { ComputeErrorPhase, ComputeJob, ComputeJobResult } from '../computePool/protocol'
import { COMPUTE_POOL_PROTOCOL_VERSION } from '../computePool/protocol'
import { decodeLz4Frame, encodeLz4Frame } from './lz4Codec'

export const LAN_PROTOCOL_VERSION = 1
export const LAN_PROTOCOL_BUILD_HASH = 'purecut-lan-v1'
export const LAN_FRAME_MAGIC = 0x50434c31 // 'PCL1'
export const LAN_CHUNK_MAGIC = 0x50434843 // 'PCHC'
export const LAN_FRAME_HEADER_BYTES = 16
export const LAN_CHUNK_HEADER_BYTES = 16
export const LAN_SCTP_CHUNK_BYTES = 64 * 1024
export const LAN_MAX_FRAME_BYTES = 32 * 1024 * 1024
export const LAN_PRE_AUTH_MAX_FRAME_BYTES = 4096
export const LAN_BLOB_CACHE_MAX_BYTES = 512 * 1024 * 1024
export const LAN_DEFAULT_BLOB_THRESHOLD_BYTES = 16 * 1024

export const LAN_FRAME_FLAG_COMPRESSED = 0x01
export const LAN_FRAME_FLAG_AUTHENTICATED = 0x02
export const LAN_AUTH_TRAILER_BYTES = 4 + 32 // u32 seq + 32-byte HMAC-SHA256

export const LAN_OPCODES = {
  HELLO: 1,
  AUTH: 2,
  AUTH_OK: 3,
  AUTH_ERR: 4,
  HAVE_BLOB: 5,
  HAVE_BLOB_REPLY: 6,
  PUT_BLOB: 7,
  PUT_BLOB_ACK: 8,
  COMPUTE_INSTALL: 9,
  COMPUTE_INSTALLED: 10,
  COMPUTE_BATCH: 11,
  COMPUTE_RESULT: 12,
  COMPUTE_ERROR: 13,
  COMPUTE_RELEASE: 14,
  PING: 15,
  PONG: 16,
  DISPOSE: 17,
} as const

export type LanOpcode = (typeof LAN_OPCODES)[keyof typeof LAN_OPCODES]

export interface LanPeerCapabilities {
  readonly cores: number
  readonly hasGpu: boolean
  readonly kernels: readonly string[]
}

export type LanMessage =
  | {
      readonly opcode: typeof LAN_OPCODES.HELLO
      readonly protocolVersion: number
      readonly buildHash: string
      readonly role: 'coordinator' | 'worker'
      readonly challengeNonce: Uint8Array
      readonly capabilities: LanPeerCapabilities
    }
  | {
      readonly opcode: typeof LAN_OPCODES.AUTH
      readonly protocolVersion: number
      readonly buildHash: string
      readonly clientNonce: Uint8Array
      readonly hmac: Uint8Array
    }
  | {
      readonly opcode: typeof LAN_OPCODES.AUTH_OK
      readonly protocolVersion: number
      readonly buildHash: string
      readonly capabilities: LanPeerCapabilities
      readonly serverProof: Uint8Array
    }
  | {
      readonly opcode: typeof LAN_OPCODES.AUTH_ERR
      readonly reason: string
    }
  | {
      readonly opcode: typeof LAN_OPCODES.HAVE_BLOB
      readonly sha256: string
    }
  | {
      readonly opcode: typeof LAN_OPCODES.HAVE_BLOB_REPLY
      readonly sha256: string
      readonly has: boolean
    }
  | {
      readonly opcode: typeof LAN_OPCODES.PUT_BLOB
      readonly sha256: string
      readonly data: Uint8Array
    }
  | {
      readonly opcode: typeof LAN_OPCODES.PUT_BLOB_ACK
      readonly sha256: string
      readonly ok: boolean
    }
  | {
      readonly opcode: typeof LAN_OPCODES.COMPUTE_INSTALL
      readonly kernelId: string
      readonly computeProtocolVersion: number
      readonly epoch: number
      readonly setup: unknown
    }
  | {
      readonly opcode: typeof LAN_OPCODES.COMPUTE_INSTALLED
      readonly computeProtocolVersion: number
      readonly epoch: number
    }
  | {
      readonly opcode: typeof LAN_OPCODES.COMPUTE_BATCH
      readonly epoch: number
      readonly batchId: number
      readonly jobs: readonly ComputeJob<unknown>[]
    }
  | {
      readonly opcode: typeof LAN_OPCODES.COMPUTE_RESULT
      readonly epoch: number
      readonly batchId: number
      readonly results: readonly ComputeJobResult<unknown>[]
    }
  | {
      readonly opcode: typeof LAN_OPCODES.COMPUTE_ERROR
      readonly epoch: number
      readonly batchId: number
      readonly phase: ComputeErrorPhase
      readonly message: string
    }
  | {
      readonly opcode: typeof LAN_OPCODES.COMPUTE_RELEASE
      readonly epoch: number
    }
  | {
      readonly opcode: typeof LAN_OPCODES.PING
      readonly seq: number
      readonly sentAtMs: number
    }
  | {
      readonly opcode: typeof LAN_OPCODES.PONG
      readonly seq: number
      readonly sentAtMs: number
    }
  | {
      readonly opcode: typeof LAN_OPCODES.DISPOSE
    }

const TEXT_ENCODER = new TextEncoder()
const TEXT_DECODER = new TextDecoder('utf-8', { fatal: true })

// ── Binary Structured Codec ────────────────────────────────────────────

const TAG_NULL = 0
const TAG_UNDEFINED = 1
const TAG_FALSE = 2
const TAG_TRUE = 3
const TAG_F64 = 4
const TAG_I32 = 5
const TAG_STRING = 6
const TAG_ARRAY = 7
const TAG_OBJECT = 8
const TAG_ARRAY_BUFFER = 9
const TAG_U8 = 10
const TAG_I8 = 11
const TAG_U16 = 12
const TAG_I16 = 13
const TAG_U32 = 14
const TAG_I32_ARRAY = 15
const TAG_F32 = 16
const TAG_F64_ARRAY = 17
const TAG_U8_CLAMPED = 18

const MAX_BINARY_DEPTH = 64
const MAX_CONTAINER_ITEMS = 1_000_000

class BinaryWriter {
  private buf: Uint8Array
  private view: DataView
  private pos = 0

  constructor(initialCapacity = 1024) {
    this.buf = new Uint8Array(initialCapacity)
    this.view = new DataView(this.buf.buffer)
  }

  private ensure(extra: number): void {
    const needed = this.pos + extra
    if (needed <= this.buf.length) return
    let nextCap = this.buf.length * 2
    while (nextCap < needed) nextCap *= 2
    const next = new Uint8Array(nextCap)
    next.set(this.buf.subarray(0, this.pos), 0)
    this.buf = next
    this.view = new DataView(this.buf.buffer)
  }

  writeU8(v: number): void {
    this.ensure(1)
    this.buf[this.pos] = v & 0xff
    this.pos += 1
  }

  writeI32(v: number): void {
    this.ensure(4)
    this.view.setInt32(this.pos, v, true)
    this.pos += 4
  }

  writeU32(v: number): void {
    this.ensure(4)
    this.view.setUint32(this.pos, v >>> 0, true)
    this.pos += 4
  }

  writeF64(v: number): void {
    this.ensure(8)
    this.view.setFloat64(this.pos, v, true)
    this.pos += 8
  }

  writeBytes(bytes: Uint8Array): void {
    this.writeU32(bytes.byteLength)
    this.ensure(bytes.byteLength)
    this.buf.set(bytes, this.pos)
    this.pos += bytes.byteLength
  }

  writeString(str: string): void {
    const encoded = TEXT_ENCODER.encode(str)
    this.writeBytes(encoded)
  }

  writeValue(value: unknown, depth = 0): void {
    if (depth > MAX_BINARY_DEPTH) {
      throw new Error('lanCluster: structured value exceeds max nesting depth')
    }
    if (value === null) {
      this.writeU8(TAG_NULL)
      return
    }
    if (value === undefined) {
      this.writeU8(TAG_UNDEFINED)
      return
    }
    if (typeof value === 'boolean') {
      this.writeU8(value ? TAG_TRUE : TAG_FALSE)
      return
    }
    if (typeof value === 'number') {
      if (
        Number.isInteger(value)
        && value >= -0x80000000
        && value <= 0x7fffffff
        && !Object.is(value, -0)
      ) {
        this.writeU8(TAG_I32)
        this.writeI32(value)
      } else {
        this.writeU8(TAG_F64)
        this.writeF64(value)
      }
      return
    }
    if (typeof value === 'string') {
      this.writeU8(TAG_STRING)
      this.writeString(value)
      return
    }
    if (value instanceof ArrayBuffer) {
      this.writeU8(TAG_ARRAY_BUFFER)
      this.writeBytes(new Uint8Array(value))
      return
    }
    if (ArrayBuffer.isView(value)) {
      const bytes = new Uint8Array(value.buffer, value.byteOffset, value.byteLength)
      if (value instanceof Uint8Array) this.writeU8(TAG_U8)
      else if (value instanceof Int8Array) this.writeU8(TAG_I8)
      else if (value instanceof Uint8ClampedArray) this.writeU8(TAG_U8_CLAMPED)
      else if (value instanceof Uint16Array) this.writeU8(TAG_U16)
      else if (value instanceof Int16Array) this.writeU8(TAG_I16)
      else if (value instanceof Uint32Array) this.writeU8(TAG_U32)
      else if (value instanceof Int32Array) this.writeU8(TAG_I32_ARRAY)
      else if (value instanceof Float32Array) this.writeU8(TAG_F32)
      else if (value instanceof Float64Array) this.writeU8(TAG_F64_ARRAY)
      else this.writeU8(TAG_U8)
      this.writeBytes(bytes)
      return
    }
    if (Array.isArray(value)) {
      this.writeU8(TAG_ARRAY)
      this.writeU32(value.length)
      for (let i = 0; i < value.length; i += 1) {
        this.writeValue(value[i], depth + 1)
      }
      return
    }
    if (typeof value === 'object') {
      const entries = Object.entries(value as Record<string, unknown>)
      this.writeU8(TAG_OBJECT)
      this.writeU32(entries.length)
      for (let i = 0; i < entries.length; i += 1) {
        this.writeString(entries[i][0])
        this.writeValue(entries[i][1], depth + 1)
      }
      return
    }
    throw new Error(`lanCluster: unsupported value type ${typeof value}`)
  }

  finish(): Uint8Array {
    return this.buf.slice(0, this.pos)
  }
}

class BinaryReader {
  private readonly buf: Uint8Array
  private readonly view: DataView
  private pos = 0

  constructor(buf: Uint8Array) {
    this.buf = buf
    this.view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
  }

  get remaining(): number {
    return this.buf.byteLength - this.pos
  }

  private require(bytes: number): void {
    if (bytes < 0 || this.pos + bytes > this.buf.byteLength) {
      throw new Error(`lanCluster: truncated binary payload (need ${bytes} bytes, have ${this.remaining})`)
    }
  }

  readU8(): number {
    this.require(1)
    const v = this.buf[this.pos]
    this.pos += 1
    return v
  }

  readI32(): number {
    this.require(4)
    const v = this.view.getInt32(this.pos, true)
    this.pos += 4
    return v
  }

  readU32(): number {
    this.require(4)
    const v = this.view.getUint32(this.pos, true)
    this.pos += 4
    return v
  }

  readF64(): number {
    this.require(8)
    const v = this.view.getFloat64(this.pos, true)
    this.pos += 8
    return v
  }

  readBytes(): Uint8Array {
    const len = this.readU32()
    this.require(len)
    const slice = this.buf.slice(this.pos, this.pos + len)
    this.pos += len
    return slice
  }

  readString(): string {
    const len = this.readU32()
    this.require(len)
    const slice = this.buf.subarray(this.pos, this.pos + len)
    this.pos += len
    return TEXT_DECODER.decode(slice)
  }

  private readAlignedBuffer(elemSize: number): ArrayBuffer {
    const len = this.readU32()
    this.require(len)
    if (len % elemSize !== 0) {
      throw new Error(`lanCluster: misaligned typed array length ${len} for ${elemSize}-byte elements`)
    }
    const copy = new Uint8Array(len)
    copy.set(this.buf.subarray(this.pos, this.pos + len))
    this.pos += len
    return copy.buffer
  }

  readValue(depth = 0): unknown {
    if (depth > MAX_BINARY_DEPTH) {
      throw new Error('lanCluster: decoded value exceeds max nesting depth')
    }
    const tag = this.readU8()
    switch (tag) {
      case TAG_NULL:
        return null
      case TAG_UNDEFINED:
        return undefined
      case TAG_FALSE:
        return false
      case TAG_TRUE:
        return true
      case TAG_I32:
        return this.readI32()
      case TAG_F64:
        return this.readF64()
      case TAG_STRING:
        return this.readString()
      case TAG_ARRAY_BUFFER:
        return this.readBytes().buffer
      case TAG_U8:
        return this.readBytes()
      case TAG_I8:
        return new Int8Array(this.readAlignedBuffer(1))
      case TAG_U8_CLAMPED:
        return new Uint8ClampedArray(this.readAlignedBuffer(1))
      case TAG_U16:
        return new Uint16Array(this.readAlignedBuffer(2))
      case TAG_I16:
        return new Int16Array(this.readAlignedBuffer(2))
      case TAG_U32:
        return new Uint32Array(this.readAlignedBuffer(4))
      case TAG_I32_ARRAY:
        return new Int32Array(this.readAlignedBuffer(4))
      case TAG_F32:
        return new Float32Array(this.readAlignedBuffer(4))
      case TAG_F64_ARRAY:
        return new Float64Array(this.readAlignedBuffer(8))
      case TAG_ARRAY: {
        const count = this.readU32()
        if (count > MAX_CONTAINER_ITEMS || count > this.remaining) {
          throw new Error(`lanCluster: invalid array length ${count}`)
        }
        const out = new Array<unknown>(count)
        for (let i = 0; i < count; i += 1) {
          out[i] = this.readValue(depth + 1)
        }
        return out
      }
      case TAG_OBJECT: {
        const count = this.readU32()
        if (count > MAX_CONTAINER_ITEMS || count * 5 > this.remaining) {
          throw new Error(`lanCluster: invalid object property count ${count}`)
        }
        const out: Record<string, unknown> = {}
        for (let i = 0; i < count; i += 1) {
          const key = this.readString()
          if (key === '__proto__' || key === 'constructor' || key === 'prototype') {
            throw new Error(`lanCluster: forbidden object key ${key}`)
          }
          out[key] = this.readValue(depth + 1)
        }
        return out
      }
      default:
        throw new Error(`lanCluster: unknown value tag ${tag}`)
    }
  }
}

export function encodeStructuredBinary(value: unknown): Uint8Array {
  const writer = new BinaryWriter()
  writer.writeValue(value)
  return writer.finish()
}

export function decodeStructuredBinary(bytes: Uint8Array): unknown {
  const reader = new BinaryReader(bytes)
  const value = reader.readValue()
  if (reader.remaining !== 0) {
    throw new Error(`lanCluster: ${reader.remaining} trailing bytes after structured value`)
  }
  return value
}

// ── Frame Header & Payload Encoding ────────────────────────────────────

export interface EncodeUnauthenticatedFrameOptions {
  readonly compress?: boolean
  readonly maxFrameBytes?: number
  readonly macKey?: undefined
  readonly seq?: undefined
}

export interface EncodeAuthenticatedFrameOptions {
  readonly compress?: boolean
  readonly maxFrameBytes?: number
  readonly macKey: CryptoKey
  readonly seq: number
}

export type EncodeFrameOptions =
  | EncodeUnauthenticatedFrameOptions
  | EncodeAuthenticatedFrameOptions

export interface DecodeUnauthenticatedFrameOptions {
  readonly maxFrameBytes?: number
  readonly macKey?: undefined
  readonly expectedMinSeq?: undefined
  readonly onSeq?: undefined
}

export interface DecodeAuthenticatedFrameOptions {
  readonly maxFrameBytes?: number
  readonly macKey: CryptoKey
  readonly expectedMinSeq?: number
  readonly onSeq?: (seq: number) => void
}

export type DecodeFrameOptions =
  | DecodeUnauthenticatedFrameOptions
  | DecodeAuthenticatedFrameOptions

function serializeLanPayload(
  message: LanMessage,
  maxFrameBytes: number,
  compress: boolean,
): { readonly wirePayload: Uint8Array; readonly rawLen: number; readonly flags: number } {
  const writer = new BinaryWriter()

  switch (message.opcode) {
    case LAN_OPCODES.HELLO:
      writer.writeU32(message.protocolVersion)
      writer.writeString(message.buildHash)
      writer.writeString(message.role)
      writer.writeBytes(message.challengeNonce)
      writer.writeValue(message.capabilities)
      break
    case LAN_OPCODES.AUTH:
      writer.writeU32(message.protocolVersion)
      writer.writeString(message.buildHash)
      writer.writeBytes(message.clientNonce)
      writer.writeBytes(message.hmac)
      break
    case LAN_OPCODES.AUTH_OK:
      writer.writeU32(message.protocolVersion)
      writer.writeString(message.buildHash)
      writer.writeValue(message.capabilities)
      writer.writeBytes(message.serverProof)
      break
    case LAN_OPCODES.AUTH_ERR:
      writer.writeString(message.reason)
      break
    case LAN_OPCODES.HAVE_BLOB:
      writer.writeString(message.sha256)
      break
    case LAN_OPCODES.HAVE_BLOB_REPLY:
      writer.writeString(message.sha256)
      writer.writeU8(message.has ? 1 : 0)
      break
    case LAN_OPCODES.PUT_BLOB:
      writer.writeString(message.sha256)
      writer.writeBytes(message.data)
      break
    case LAN_OPCODES.PUT_BLOB_ACK:
      writer.writeString(message.sha256)
      writer.writeU8(message.ok ? 1 : 0)
      break
    case LAN_OPCODES.COMPUTE_INSTALL:
      writer.writeString(message.kernelId)
      writer.writeU32(message.computeProtocolVersion)
      writer.writeI32(message.epoch)
      writer.writeValue(message.setup)
      break
    case LAN_OPCODES.COMPUTE_INSTALLED:
      writer.writeU32(message.computeProtocolVersion)
      writer.writeI32(message.epoch)
      break
    case LAN_OPCODES.COMPUTE_BATCH:
      writer.writeI32(message.epoch)
      writer.writeI32(message.batchId)
      writer.writeValue(message.jobs)
      break
    case LAN_OPCODES.COMPUTE_RESULT:
      writer.writeI32(message.epoch)
      writer.writeI32(message.batchId)
      writer.writeValue(message.results)
      break
    case LAN_OPCODES.COMPUTE_ERROR:
      writer.writeI32(message.epoch)
      writer.writeI32(message.batchId)
      writer.writeString(message.phase)
      writer.writeString(message.message)
      break
    case LAN_OPCODES.COMPUTE_RELEASE:
      writer.writeI32(message.epoch)
      break
    case LAN_OPCODES.PING:
    case LAN_OPCODES.PONG:
      writer.writeU32(message.seq)
      writer.writeF64(message.sentAtMs)
      break
    case LAN_OPCODES.DISPOSE:
      break
  }

  const rawPayload = writer.finish()
  if (rawPayload.byteLength > maxFrameBytes) {
    throw new RangeError(
      `lanCluster: frame payload ${rawPayload.byteLength} exceeds max ${maxFrameBytes}`,
    )
  }

  const shouldCompress = compress && rawPayload.byteLength >= 256
  let flags = 0
  let wirePayload = rawPayload
  if (shouldCompress) {
    const compressed = encodeLz4Frame(rawPayload, maxFrameBytes)
    if (compressed.byteLength < rawPayload.byteLength) {
      wirePayload = compressed
      flags = LAN_FRAME_FLAG_COMPRESSED
    }
  }
  return { wirePayload, rawLen: rawPayload.byteLength, flags }
}

function writeFrameHeader(
  frame: Uint8Array,
  opcode: number,
  flags: number,
  payloadLen: number,
  rawLen: number,
): void {
  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength)
  view.setUint32(0, LAN_FRAME_MAGIC, false)
  view.setUint16(4, LAN_PROTOCOL_VERSION, true)
  view.setUint8(6, opcode)
  view.setUint8(7, flags)
  view.setUint32(8, payloadLen, true)
  view.setUint32(12, rawLen, true)
}

function buildFrameMacInput(
  seq: number,
  header: Uint8Array,
  wirePayload: Uint8Array,
): Uint8Array<ArrayBuffer> {
  const macInput = new Uint8Array(4 + LAN_FRAME_HEADER_BYTES + wirePayload.byteLength)
  const seqView = new DataView(macInput.buffer, macInput.byteOffset, 4)
  seqView.setUint32(0, seq >>> 0, true)
  macInput.set(header, 4)
  macInput.set(wirePayload, 4 + LAN_FRAME_HEADER_BYTES)
  return macInput
}

async function encodeAuthenticatedLanFrame(
  message: LanMessage,
  options: EncodeAuthenticatedFrameOptions,
): Promise<Uint8Array> {
  const maxFrameBytes = options.maxFrameBytes ?? LAN_MAX_FRAME_BYTES
  if (
    typeof options.seq !== 'number'
    || !Number.isInteger(options.seq)
    || options.seq < 0
    || options.seq > 0xffffffff
  ) {
    throw new RangeError(`lanCluster: invalid authenticated frame seq ${options.seq}`)
  }
  const { wirePayload, rawLen, flags: baseFlags } = serializeLanPayload(
    message,
    maxFrameBytes,
    options.compress !== false,
  )
  const flags = baseFlags | LAN_FRAME_FLAG_AUTHENTICATED
  const frame = new Uint8Array(
    LAN_FRAME_HEADER_BYTES + wirePayload.byteLength + LAN_AUTH_TRAILER_BYTES,
  )
  writeFrameHeader(frame, message.opcode, flags, wirePayload.byteLength, rawLen)
  frame.set(wirePayload, LAN_FRAME_HEADER_BYTES)

  const trailerOffset = LAN_FRAME_HEADER_BYTES + wirePayload.byteLength
  new DataView(frame.buffer, frame.byteOffset + trailerOffset, 4).setUint32(0, options.seq >>> 0, true)

  const headerSlice = frame.subarray(0, LAN_FRAME_HEADER_BYTES)
  const macInput = buildFrameMacInput(options.seq, headerSlice, wirePayload)
  const sig = await getSubtleCrypto().sign('HMAC', options.macKey, macInput)
  frame.set(new Uint8Array(sig), trailerOffset + 4)
  return frame
}

export function encodeLanMessage(
  message: LanMessage,
  options?: EncodeUnauthenticatedFrameOptions,
): Uint8Array
export function encodeLanMessage(
  message: LanMessage,
  options: EncodeAuthenticatedFrameOptions,
): Promise<Uint8Array>
export function encodeLanMessage(
  message: LanMessage,
  options: EncodeFrameOptions = {},
): Uint8Array | Promise<Uint8Array> {
  if (options.macKey !== undefined) {
    return encodeAuthenticatedLanFrame(message, options as EncodeAuthenticatedFrameOptions)
  }
  const maxFrameBytes = options.maxFrameBytes ?? LAN_MAX_FRAME_BYTES
  const { wirePayload, rawLen, flags } = serializeLanPayload(
    message,
    maxFrameBytes,
    options.compress !== false,
  )
  const frame = new Uint8Array(LAN_FRAME_HEADER_BYTES + wirePayload.byteLength)
  writeFrameHeader(frame, message.opcode, flags, wirePayload.byteLength, rawLen)
  frame.set(wirePayload, LAN_FRAME_HEADER_BYTES)
  return frame
}

export interface DecodedFrameHeader {
  readonly protocolVersion: number
  readonly opcode: number
  readonly flags: number
  readonly payloadLen: number
  readonly rawLen: number
}

export function decodeLanFrameHeader(
  bytes: Uint8Array,
  maxFrameBytes: number = LAN_MAX_FRAME_BYTES,
): DecodedFrameHeader {
  if (bytes.byteLength < LAN_FRAME_HEADER_BYTES) {
    throw new Error(`lanCluster: frame too short (${bytes.byteLength} bytes)`)
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const magic = view.getUint32(0, false)
  if (magic !== LAN_FRAME_MAGIC) {
    throw new Error(`lanCluster: bad frame magic 0x${magic.toString(16)}`)
  }
  const protocolVersion = view.getUint16(4, true)
  if (protocolVersion !== LAN_PROTOCOL_VERSION) {
    throw new Error(
      `lanCluster: unsupported wire protocol version ${protocolVersion} (expected ${LAN_PROTOCOL_VERSION})`,
    )
  }
  const opcode = view.getUint8(6)
  const flags = view.getUint8(7)
  if ((flags & ~(LAN_FRAME_FLAG_COMPRESSED | LAN_FRAME_FLAG_AUTHENTICATED)) !== 0) {
    throw new Error(`lanCluster: unsupported frame flags 0x${flags.toString(16)}`)
  }
  const payloadLen = view.getUint32(8, true)
  const rawLen = view.getUint32(12, true)
  if (payloadLen > maxFrameBytes || rawLen > maxFrameBytes) {
    throw new RangeError(
      `lanCluster: frame length claim (${payloadLen}/${rawLen}) exceeds max ${maxFrameBytes}`,
    )
  }
  const trailerBytes = (flags & LAN_FRAME_FLAG_AUTHENTICATED) !== 0 ? LAN_AUTH_TRAILER_BYTES : 0
  if (LAN_FRAME_HEADER_BYTES + payloadLen + trailerBytes !== bytes.byteLength) {
    throw new Error(
      `lanCluster: truncated or mismatched frame (header claims ${LAN_FRAME_HEADER_BYTES + payloadLen + trailerBytes}, got ${bytes.byteLength})`,
    )
  }
  return { protocolVersion, opcode, flags, payloadLen, rawLen }
}

function isCapabilities(value: unknown): value is LanPeerCapabilities {
  if (value === null || typeof value !== 'object') return false
  const rec = value as Record<string, unknown>
  return (
    typeof rec.cores === 'number'
    && Number.isInteger(rec.cores)
    && rec.cores >= 1
    && typeof rec.hasGpu === 'boolean'
    && Array.isArray(rec.kernels)
    && rec.kernels.every((k) => typeof k === 'string')
  )
}

function parseDecodedPayload(
  header: DecodedFrameHeader,
  wirePayload: Uint8Array,
  maxFrameBytes: number,
): LanMessage {
  const rawPayload = (header.flags & LAN_FRAME_FLAG_COMPRESSED) !== 0
    ? decodeLz4Frame(wirePayload, maxFrameBytes)
    : wirePayload
  if (rawPayload.byteLength !== header.rawLen) {
    throw new Error(
      `lanCluster: decoded payload length ${rawPayload.byteLength} mismatches header rawLen ${header.rawLen}`,
    )
  }

  const reader = new BinaryReader(rawPayload)
  let msg: LanMessage
  switch (header.opcode) {
    case LAN_OPCODES.HELLO: {
      const protocolVersion = reader.readU32()
      const buildHash = reader.readString()
      const role = reader.readString()
      if (role !== 'coordinator' && role !== 'worker') {
        throw new Error(`lanCluster: invalid HELLO role ${role}`)
      }
      const challengeNonce = reader.readBytes()
      const capabilities = reader.readValue()
      if (!isCapabilities(capabilities)) {
        throw new Error('lanCluster: malformed HELLO capabilities')
      }
      msg = {
        opcode: LAN_OPCODES.HELLO,
        protocolVersion,
        buildHash,
        role,
        challengeNonce,
        capabilities,
      }
      break
    }
    case LAN_OPCODES.AUTH: {
      const protocolVersion = reader.readU32()
      const buildHash = reader.readString()
      const clientNonce = reader.readBytes()
      const hmac = reader.readBytes()
      msg = { opcode: LAN_OPCODES.AUTH, protocolVersion, buildHash, clientNonce, hmac }
      break
    }
    case LAN_OPCODES.AUTH_OK: {
      const protocolVersion = reader.readU32()
      const buildHash = reader.readString()
      const capabilities = reader.readValue()
      if (!isCapabilities(capabilities)) {
        throw new Error('lanCluster: malformed AUTH_OK capabilities')
      }
      const serverProof = reader.readBytes()
      msg = { opcode: LAN_OPCODES.AUTH_OK, protocolVersion, buildHash, capabilities, serverProof }
      break
    }
    case LAN_OPCODES.AUTH_ERR:
      msg = { opcode: LAN_OPCODES.AUTH_ERR, reason: reader.readString() }
      break
    case LAN_OPCODES.HAVE_BLOB:
      msg = { opcode: LAN_OPCODES.HAVE_BLOB, sha256: reader.readString() }
      break
    case LAN_OPCODES.HAVE_BLOB_REPLY: {
      const sha256 = reader.readString()
      const has = reader.readU8() !== 0
      msg = { opcode: LAN_OPCODES.HAVE_BLOB_REPLY, sha256, has }
      break
    }
    case LAN_OPCODES.PUT_BLOB: {
      const sha256 = reader.readString()
      const data = reader.readBytes()
      msg = { opcode: LAN_OPCODES.PUT_BLOB, sha256, data }
      break
    }
    case LAN_OPCODES.PUT_BLOB_ACK: {
      const sha256 = reader.readString()
      const ok = reader.readU8() !== 0
      msg = { opcode: LAN_OPCODES.PUT_BLOB_ACK, sha256, ok }
      break
    }
    case LAN_OPCODES.COMPUTE_INSTALL: {
      const kernelId = reader.readString()
      const computeProtocolVersion = reader.readU32()
      const epoch = reader.readI32()
      const setup = reader.readValue()
      msg = {
        opcode: LAN_OPCODES.COMPUTE_INSTALL,
        kernelId,
        computeProtocolVersion,
        epoch,
        setup,
      }
      break
    }
    case LAN_OPCODES.COMPUTE_INSTALLED: {
      const computeProtocolVersion = reader.readU32()
      const epoch = reader.readI32()
      msg = { opcode: LAN_OPCODES.COMPUTE_INSTALLED, computeProtocolVersion, epoch }
      break
    }
    case LAN_OPCODES.COMPUTE_BATCH: {
      const epoch = reader.readI32()
      const batchId = reader.readI32()
      const jobs = reader.readValue()
      if (!Array.isArray(jobs)) {
        throw new Error('lanCluster: COMPUTE_BATCH jobs must be an array')
      }
      for (const job of jobs) {
        if (
          job === null
          || typeof job !== 'object'
          || typeof (job as ComputeJob<unknown>).jobIndex !== 'number'
          || !Number.isInteger((job as ComputeJob<unknown>).jobIndex)
          || !('payload' in (job as ComputeJob<unknown>))
        ) {
          throw new Error('lanCluster: malformed COMPUTE_BATCH job')
        }
      }
      msg = {
        opcode: LAN_OPCODES.COMPUTE_BATCH,
        epoch,
        batchId,
        jobs: jobs as ComputeJob<unknown>[],
      }
      break
    }
    case LAN_OPCODES.COMPUTE_RESULT: {
      const epoch = reader.readI32()
      const batchId = reader.readI32()
      const results = reader.readValue()
      if (!Array.isArray(results)) {
        throw new Error('lanCluster: COMPUTE_RESULT results must be an array')
      }
      msg = {
        opcode: LAN_OPCODES.COMPUTE_RESULT,
        epoch,
        batchId,
        results: results as ComputeJobResult<unknown>[],
      }
      break
    }
    case LAN_OPCODES.COMPUTE_ERROR: {
      const epoch = reader.readI32()
      const batchId = reader.readI32()
      const phase = reader.readString()
      if (phase !== 'setup' && phase !== 'compute') {
        throw new Error(`lanCluster: invalid error phase ${phase}`)
      }
      const message = reader.readString()
      msg = { opcode: LAN_OPCODES.COMPUTE_ERROR, epoch, batchId, phase, message }
      break
    }
    case LAN_OPCODES.COMPUTE_RELEASE:
      msg = { opcode: LAN_OPCODES.COMPUTE_RELEASE, epoch: reader.readI32() }
      break
    case LAN_OPCODES.PING: {
      const seq = reader.readU32()
      const sentAtMs = reader.readF64()
      msg = { opcode: LAN_OPCODES.PING, seq, sentAtMs }
      break
    }
    case LAN_OPCODES.PONG: {
      const seq = reader.readU32()
      const sentAtMs = reader.readF64()
      msg = { opcode: LAN_OPCODES.PONG, seq, sentAtMs }
      break
    }
    case LAN_OPCODES.DISPOSE:
      msg = { opcode: LAN_OPCODES.DISPOSE }
      break
    default:
      throw new Error(`lanCluster: unknown opcode ${header.opcode}`)
  }

  if (reader.remaining !== 0) {
    throw new Error(`lanCluster: ${reader.remaining} trailing bytes in opcode ${header.opcode}`)
  }
  return msg
}

async function decodeAuthenticatedLanFrame(
  bytes: Uint8Array,
  options: DecodeAuthenticatedFrameOptions,
): Promise<LanMessage> {
  const maxFrameBytes = options.maxFrameBytes ?? LAN_MAX_FRAME_BYTES
  const header = decodeLanFrameHeader(bytes, maxFrameBytes)
  if ((header.flags & LAN_FRAME_FLAG_AUTHENTICATED) === 0) {
    throw new Error('lanCluster: unauthenticated frame received on authenticated session')
  }
  const wirePayload = bytes.subarray(
    LAN_FRAME_HEADER_BYTES,
    LAN_FRAME_HEADER_BYTES + header.payloadLen,
  )
  const trailerOffset = LAN_FRAME_HEADER_BYTES + header.payloadLen
  const seq = new DataView(bytes.buffer, bytes.byteOffset + trailerOffset, 4).getUint32(0, true)
  if (options.expectedMinSeq !== undefined && seq < options.expectedMinSeq) {
    throw new Error(
      `lanCluster: replayed or out-of-order frame seq ${seq} (expected >= ${options.expectedMinSeq})`,
    )
  }
  const candidateTag = bytes.subarray(trailerOffset + 4, trailerOffset + LAN_AUTH_TRAILER_BYTES)
  const headerSlice = bytes.subarray(0, LAN_FRAME_HEADER_BYTES)
  const macInput = buildFrameMacInput(seq, headerSlice, wirePayload)
  const expectedSig = new Uint8Array(await getSubtleCrypto().sign('HMAC', options.macKey, macInput))
  if (!constantTimeEqual(expectedSig, candidateTag)) {
    throw new Error('lanCluster: frame HMAC verification failed')
  }
  options.onSeq?.(seq)
  return parseDecodedPayload(header, wirePayload, maxFrameBytes)
}

export function decodeLanMessage(
  bytes: Uint8Array,
  maxFrameBytesOrOptions?: number | DecodeUnauthenticatedFrameOptions,
): LanMessage
export function decodeLanMessage(
  bytes: Uint8Array,
  options: DecodeAuthenticatedFrameOptions,
): Promise<LanMessage>
export function decodeLanMessage(
  bytes: Uint8Array,
  maxFrameBytesOrOptions: number | DecodeFrameOptions = LAN_MAX_FRAME_BYTES,
): LanMessage | Promise<LanMessage> {
  if (typeof maxFrameBytesOrOptions === 'object' && maxFrameBytesOrOptions.macKey !== undefined) {
    return decodeAuthenticatedLanFrame(
      bytes,
      maxFrameBytesOrOptions as DecodeAuthenticatedFrameOptions,
    )
  }
  const maxFrameBytes = typeof maxFrameBytesOrOptions === 'number'
    ? maxFrameBytesOrOptions
    : (maxFrameBytesOrOptions.maxFrameBytes ?? LAN_MAX_FRAME_BYTES)
  const header = decodeLanFrameHeader(bytes, maxFrameBytes)
  if ((header.flags & LAN_FRAME_FLAG_AUTHENTICATED) !== 0) {
    throw new Error('lanCluster: authenticated frame requires macKey')
  }
  const wirePayload = bytes.subarray(
    LAN_FRAME_HEADER_BYTES,
    LAN_FRAME_HEADER_BYTES + header.payloadLen,
  )
  return parseDecodedPayload(header, wirePayload, maxFrameBytes)
}

// ── 64 KiB SCTP-Safe Chunking & Reassembly ───────────────────────────

export function chunkLanFrame(
  frameBytes: Uint8Array,
  messageId: number,
  maxChunkBytes: number = LAN_SCTP_CHUNK_BYTES,
): Uint8Array[] {
  if (maxChunkBytes <= LAN_CHUNK_HEADER_BYTES) {
    throw new RangeError(`lanCluster: maxChunkBytes ${maxChunkBytes} must exceed ${LAN_CHUNK_HEADER_BYTES}`)
  }
  const maxPayloadPerChunk = maxChunkBytes - LAN_CHUNK_HEADER_BYTES
  const totalChunks = Math.max(1, Math.ceil(frameBytes.byteLength / maxPayloadPerChunk))
  const chunks: Uint8Array[] = new Array(totalChunks)
  for (let i = 0; i < totalChunks; i += 1) {
    const start = i * maxPayloadPerChunk
    const end = Math.min(frameBytes.byteLength, start + maxPayloadPerChunk)
    const slice = frameBytes.subarray(start, end)
    const packet = new Uint8Array(LAN_CHUNK_HEADER_BYTES + slice.byteLength)
    const view = new DataView(packet.buffer, packet.byteOffset, packet.byteLength)
    view.setUint32(0, LAN_CHUNK_MAGIC, false)
    view.setUint32(4, messageId >>> 0, true)
    view.setUint32(8, i, true)
    view.setUint32(12, totalChunks, true)
    packet.set(slice, LAN_CHUNK_HEADER_BYTES)
    chunks[i] = packet
  }
  return chunks
}

export const LAN_CHUNK_DEFAULT_TTL_MS = 30_000

interface PendingChunkAssembly {
  readonly totalChunks: number
  readonly chunks: Map<number, Uint8Array>
  totalBytes: number
  updatedAtMs: number
}

export class LanChunkReassembler {
  private readonly pending = new Map<number, PendingChunkAssembly>()
  private readonly maxFrameBytes: number
  private readonly maxConcurrentMessages: number
  private readonly entryTtlMs: number
  private readonly maxBufferedBytes: number
  private readonly now: () => number
  private totalBufferedBytes = 0

  constructor(
    maxFrameBytes: number = LAN_MAX_FRAME_BYTES,
    maxConcurrentMessages: number = 64,
    entryTtlMs: number = LAN_CHUNK_DEFAULT_TTL_MS,
    maxBufferedBytes?: number,
    now: () => number = Date.now,
  ) {
    this.maxFrameBytes = maxFrameBytes
    this.maxConcurrentMessages = maxConcurrentMessages
    this.entryTtlMs = entryTtlMs
    this.maxBufferedBytes = maxBufferedBytes ?? Math.min(2 * LAN_MAX_FRAME_BYTES, Math.max(maxFrameBytes, maxFrameBytes * 4))
    this.now = now
  }

  private deletePending(messageId: number, entry: PendingChunkAssembly): void {
    this.pending.delete(messageId)
    this.totalBufferedBytes = Math.max(0, this.totalBufferedBytes - entry.totalBytes)
  }

  private pruneExpired(nowMs: number): void {
    for (const [id, entry] of this.pending) {
      if (nowMs - entry.updatedAtMs > this.entryTtlMs) {
        this.deletePending(id, entry)
      }
    }
  }

  push(packet: Uint8Array): Uint8Array | null {
    if (packet.byteLength < LAN_CHUNK_HEADER_BYTES) {
      throw new Error(`lanCluster: chunk packet too short (${packet.byteLength} bytes)`)
    }
    const view = new DataView(packet.buffer, packet.byteOffset, packet.byteLength)
    const magic = view.getUint32(0, false)
    if (magic !== LAN_CHUNK_MAGIC) {
      throw new Error(`lanCluster: invalid chunk magic 0x${magic.toString(16)}`)
    }
    const messageId = view.getUint32(4, true)
    const chunkIndex = view.getUint32(8, true)
    const totalChunks = view.getUint32(12, true)
    const payloadBytes = packet.byteLength - LAN_CHUNK_HEADER_BYTES
    if (totalChunks === 0 || chunkIndex >= totalChunks) {
      throw new Error(`lanCluster: invalid chunk index ${chunkIndex}/${totalChunks}`)
    }
    if (payloadBytes > this.maxFrameBytes) {
      throw new RangeError(`lanCluster: chunk payload ${payloadBytes} exceeds maxFrameBytes ${this.maxFrameBytes}`)
    }
    if (totalChunks === 1) {
      return packet.slice(LAN_CHUNK_HEADER_BYTES)
    }
    if (payloadBytes === 0) {
      throw new Error(`lanCluster: empty chunk payload in multi-chunk frame ${messageId}`)
    }
    const maxAllowedChunks = Math.ceil(this.maxFrameBytes / 16) + 1
    if (totalChunks > maxAllowedChunks) {
      throw new RangeError(`lanCluster: excessive totalChunks ${totalChunks}`)
    }

    const nowMs = this.now()
    this.pruneExpired(nowMs)

    let entry = this.pending.get(messageId)
    if (entry !== undefined) {
      if (entry.totalChunks !== totalChunks) {
        this.deletePending(messageId, entry)
        throw new Error(`lanCluster: mismatched totalChunks for message ${messageId}`)
      }
      if (entry.chunks.has(chunkIndex)) {
        throw new Error(`lanCluster: duplicate chunk ${chunkIndex} for message ${messageId}`)
      }
      if (entry.totalBytes + payloadBytes > this.maxFrameBytes) {
        this.deletePending(messageId, entry)
        throw new RangeError(
          `lanCluster: assembled message ${messageId} exceeds maxFrameBytes ${this.maxFrameBytes}`,
        )
      }
    } else {
      if (payloadBytes > this.maxBufferedBytes) {
        throw new RangeError(`lanCluster: chunk payload ${payloadBytes} exceeds maxBufferedBytes ${this.maxBufferedBytes}`)
      }
      while (
        (this.pending.size >= this.maxConcurrentMessages
          || this.totalBufferedBytes + payloadBytes > this.maxBufferedBytes)
        && this.pending.size > 0
      ) {
        const oldestKey = this.pending.keys().next().value
        if (oldestKey === undefined) break
        const oldest = this.pending.get(oldestKey)!
        this.deletePending(oldestKey, oldest)
      }
      entry = {
        totalChunks,
        chunks: new Map<number, Uint8Array>(),
        totalBytes: 0,
        updatedAtMs: nowMs,
      }
      this.pending.set(messageId, entry)
    }

    const payload = packet.slice(LAN_CHUNK_HEADER_BYTES)
    entry.chunks.set(chunkIndex, payload)
    entry.totalBytes += payload.byteLength
    entry.updatedAtMs = nowMs
    this.totalBufferedBytes += payload.byteLength

    if (entry.chunks.size < entry.totalChunks) return null

    this.deletePending(messageId, entry)
    const assembled = new Uint8Array(entry.totalBytes)
    let offset = 0
    for (let i = 0; i < entry.totalChunks; i += 1) {
      const part = entry.chunks.get(i)!
      assembled.set(part, offset)
      offset += part.byteLength
    }
    return assembled
  }

  getPendingCount(): number {
    return this.pending.size
  }

  getBufferedBytes(): number {
    return this.totalBufferedBytes
  }

  clear(): void {
    this.pending.clear()
    this.totalBufferedBytes = 0
  }
}

// ── SHA-256 Content-Addressed Geometry Blob Cache ──────────────────────

export interface LanBlobCacheStats {
  readonly hits: number
  readonly misses: number
  readonly evictions: number
  readonly residentBytes: number
  readonly entryCount: number
  readonly maxBytes: number
}

function bytesToHex(bytes: Uint8Array): string {
  let out = ''
  for (let i = 0; i < bytes.length; i += 1) {
    out += bytes[i].toString(16).padStart(2, '0')
  }
  return out
}

function getSubtleCrypto(): SubtleCrypto {
  const cryptoObj = globalThis.crypto
  if (!cryptoObj || !cryptoObj.subtle) {
    throw new Error('lanCluster: WebCrypto SubtleCrypto is unavailable in this environment')
  }
  return cryptoObj.subtle
}

export function randomChallengeNonce(byteLength = 32): Uint8Array {
  const out = new Uint8Array(byteLength)
  globalThis.crypto.getRandomValues(out)
  return out
}

export async function sha256Hex(data: Uint8Array): Promise<string> {
  const copy = new Uint8Array(data.byteLength)
  copy.set(data)
  const digest = await getSubtleCrypto().digest('SHA-256', copy.buffer)
  return bytesToHex(new Uint8Array(digest))
}

export class LanBlobCache {
  private readonly entries = new Map<string, Uint8Array>()
  private readonly maxBytes: number
  private residentBytes = 0
  private hits = 0
  private misses = 0
  private evictions = 0

  constructor(maxBytes: number = LAN_BLOB_CACHE_MAX_BYTES) {
    this.maxBytes = maxBytes
  }

  has(sha256: string): boolean {
    const existing = this.entries.get(sha256)
    if (existing === undefined) {
      this.misses += 1
      return false
    }
    // Touch LRU order.
    this.entries.delete(sha256)
    this.entries.set(sha256, existing)
    this.hits += 1
    return true
  }

  get(sha256: string): Uint8Array | undefined {
    const existing = this.entries.get(sha256)
    if (existing === undefined) {
      this.misses += 1
      return undefined
    }
    this.entries.delete(sha256)
    this.entries.set(sha256, existing)
    this.hits += 1
    return existing
  }

  put(sha256: string, data: Uint8Array): boolean {
    if (data.byteLength > this.maxBytes) return false
    const existing = this.entries.get(sha256)
    if (existing !== undefined) {
      this.residentBytes -= existing.byteLength
      this.entries.delete(sha256)
    }
    while (this.residentBytes + data.byteLength > this.maxBytes && this.entries.size > 0) {
      const oldestKey = this.entries.keys().next().value
      if (oldestKey === undefined) break
      const oldest = this.entries.get(oldestKey)!
      this.entries.delete(oldestKey)
      this.residentBytes -= oldest.byteLength
      this.evictions += 1
    }
    const stored = data.slice()
    this.entries.set(sha256, stored)
    this.residentBytes += stored.byteLength
    return true
  }

  async putVerified(sha256: string, data: Uint8Array): Promise<boolean> {
    if (typeof sha256 !== 'string' || !/^[0-9a-f]{64}$/i.test(sha256)) {
      return false
    }
    const actualSha = await sha256Hex(data)
    if (actualSha !== sha256.toLowerCase()) {
      return false
    }
    return this.put(actualSha, data)
  }

  clear(): void {
    this.entries.clear()
    this.residentBytes = 0
  }

  stats(): LanBlobCacheStats {
    return {
      hits: this.hits,
      misses: this.misses,
      evictions: this.evictions,
      residentBytes: this.residentBytes,
      entryCount: this.entries.size,
      maxBytes: this.maxBytes,
    }
  }
}

type BlobViewKind =
  | 'ArrayBuffer'
  | 'Uint8Array'
  | 'Int8Array'
  | 'Uint8ClampedArray'
  | 'Uint16Array'
  | 'Int16Array'
  | 'Uint32Array'
  | 'Int32Array'
  | 'Float32Array'
  | 'Float64Array'

export interface LanBlobDescriptor {
  readonly __lanBlobRef: 1
  readonly sha256: string
  readonly viewKind: BlobViewKind
  readonly byteLength: number
}

export interface ExtractedSetupBlobs {
  readonly dehydratedSetup: unknown
  readonly blobs: ReadonlyMap<string, Uint8Array>
}

function viewKindOf(value: ArrayBufferView): BlobViewKind {
  if (value instanceof Uint8Array) return 'Uint8Array'
  if (value instanceof Int8Array) return 'Int8Array'
  if (value instanceof Uint8ClampedArray) return 'Uint8ClampedArray'
  if (value instanceof Uint16Array) return 'Uint16Array'
  if (value instanceof Int16Array) return 'Int16Array'
  if (value instanceof Uint32Array) return 'Uint32Array'
  if (value instanceof Int32Array) return 'Int32Array'
  if (value instanceof Float32Array) return 'Float32Array'
  if (value instanceof Float64Array) return 'Float64Array'
  return 'Uint8Array'
}

function reconstructTypedView(bytes: Uint8Array, viewKind: BlobViewKind): ArrayBuffer | ArrayBufferView {
  const copy = new Uint8Array(bytes.byteLength)
  copy.set(bytes)
  switch (viewKind) {
    case 'ArrayBuffer':
      return copy.buffer
    case 'Uint8Array':
      return copy
    case 'Int8Array':
      return new Int8Array(copy.buffer)
    case 'Uint8ClampedArray':
      return new Uint8ClampedArray(copy.buffer)
    case 'Uint16Array':
      return new Uint16Array(copy.buffer)
    case 'Int16Array':
      return new Int16Array(copy.buffer)
    case 'Uint32Array':
      return new Uint32Array(copy.buffer)
    case 'Int32Array':
      return new Int32Array(copy.buffer)
    case 'Float32Array':
      return new Float32Array(copy.buffer)
    case 'Float64Array':
      return new Float64Array(copy.buffer)
  }
}

export async function extractSetupBlobs(
  setup: unknown,
  thresholdBytes: number = LAN_DEFAULT_BLOB_THRESHOLD_BYTES,
): Promise<ExtractedSetupBlobs> {
  const blobs = new Map<string, Uint8Array>()

  const walk = async (value: unknown, depth: number): Promise<unknown> => {
    if (depth > MAX_BINARY_DEPTH || value === null || typeof value !== 'object') return value
    if (value instanceof ArrayBuffer) {
      if (value.byteLength < thresholdBytes) return value
      const bytes = new Uint8Array(value)
      const sha256 = await sha256Hex(bytes)
      if (!blobs.has(sha256)) blobs.set(sha256, bytes.slice())
      const ref: LanBlobDescriptor = {
        __lanBlobRef: 1,
        sha256,
        viewKind: 'ArrayBuffer',
        byteLength: bytes.byteLength,
      }
      return ref
    }
    if (ArrayBuffer.isView(value)) {
      if (value.byteLength < thresholdBytes) return value
      const bytes = new Uint8Array(value.buffer, value.byteOffset, value.byteLength)
      const sha256 = await sha256Hex(bytes)
      if (!blobs.has(sha256)) blobs.set(sha256, bytes.slice())
      const ref: LanBlobDescriptor = {
        __lanBlobRef: 1,
        sha256,
        viewKind: viewKindOf(value),
        byteLength: bytes.byteLength,
      }
      return ref
    }
    if (Array.isArray(value)) {
      const out = new Array<unknown>(value.length)
      for (let i = 0; i < value.length; i += 1) {
        out[i] = await walk(value[i], depth + 1)
      }
      return out
    }
    const out: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      out[k] = await walk(v, depth + 1)
    }
    return out
  }

  const dehydratedSetup = await walk(setup, 0)
  return { dehydratedSetup, blobs }
}

function isLanBlobDescriptor(value: unknown): value is LanBlobDescriptor {
  if (value === null || typeof value !== 'object') return false
  const rec = value as Record<string, unknown>
  return (
    rec.__lanBlobRef === 1
    && typeof rec.sha256 === 'string'
    && rec.sha256.length === 64
    && typeof rec.viewKind === 'string'
    && typeof rec.byteLength === 'number'
  )
}

export function hydrateSetupBlobs(setup: unknown, cache: LanBlobCache): unknown {
  const walk = (value: unknown, depth: number): unknown => {
    if (depth > MAX_BINARY_DEPTH || value === null || typeof value !== 'object') return value
    if (value instanceof ArrayBuffer || ArrayBuffer.isView(value)) return value
    if (isLanBlobDescriptor(value)) {
      const cached = cache.get(value.sha256)
      if (cached === undefined) {
        throw new Error(`lanCluster: missing cached blob ${value.sha256}`)
      }
      if (cached.byteLength !== value.byteLength) {
        throw new Error(
          `lanCluster: blob ${value.sha256} length mismatch (expected ${value.byteLength}, got ${cached.byteLength})`,
        )
      }
      return reconstructTypedView(cached, value.viewKind)
    }
    if (Array.isArray(value)) {
      return value.map((item) => walk(item, depth + 1))
    }
    const out: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      out[k] = walk(v, depth + 1)
    }
    return out
  }
  return walk(setup, 0)
}

// ── WebCrypto HMAC-SHA256 Session Authentication ───────────────────────

export interface LanAuthInput {
  readonly token: string
  readonly challengeNonce: Uint8Array
  readonly clientNonce?: Uint8Array
  readonly protocolVersion?: number
  readonly buildHash?: string
  readonly role?: 'coordinator' | 'worker'
}

function buildAuthTranscript(input: LanAuthInput): Uint8Array<ArrayBuffer> {
  const pv = input.protocolVersion ?? LAN_PROTOCOL_VERSION
  const bh = input.buildHash ?? LAN_PROTOCOL_BUILD_HASH
  const role = input.role ?? 'coordinator'
  const prefix = TEXT_ENCODER.encode(`purecut-lan-auth-v${pv}|${bh}|${role}|`)
  const clientNonceLen = input.clientNonce ? 4 + input.clientNonce.byteLength : 0
  const out = new Uint8Array(prefix.byteLength + input.challengeNonce.byteLength + clientNonceLen)
  out.set(prefix, 0)
  out.set(input.challengeNonce, prefix.byteLength)
  if (input.clientNonce) {
    const off = prefix.byteLength + input.challengeNonce.byteLength
    new DataView(out.buffer, off, 4).setUint32(0, input.clientNonce.byteLength, true)
    out.set(input.clientNonce, off + 4)
  }
  return out
}

export async function computeLanAuthMac(input: LanAuthInput): Promise<Uint8Array> {
  const subtle = getSubtleCrypto()
  const keyBytes = TEXT_ENCODER.encode(input.token)
  const key = await subtle.importKey(
    'raw',
    keyBytes,
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign'],
  )
  const transcript = buildAuthTranscript(input)
  const sig = await subtle.sign('HMAC', key, transcript)
  return new Uint8Array(sig)
}

export function constantTimeEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) return false
  let diff = 0
  for (let i = 0; i < a.byteLength; i += 1) {
    diff |= a[i] ^ b[i]
  }
  return diff === 0
}

export async function verifyLanAuthMac(
  input: LanAuthInput,
  candidateHmac: Uint8Array,
): Promise<boolean> {
  if (input.token.length === 0 || candidateHmac.byteLength !== 32) return false
  const expected = await computeLanAuthMac(input)
  return constantTimeEqual(expected, candidateHmac)
}

export async function deriveLanSessionMacKey(
  token: string,
  challengeNonce: Uint8Array,
  clientNonce: Uint8Array,
): Promise<CryptoKey> {
  if (token.length === 0) {
    throw new Error('lanCluster: cannot derive session key from empty token')
  }
  const subtle = getSubtleCrypto()
  const baseKey = await subtle.importKey(
    'raw',
    TEXT_ENCODER.encode(token),
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign'],
  )
  const prefix = TEXT_ENCODER.encode('purecut-lan-session-key-v1|')
  const kdfInput = new Uint8Array(
    prefix.byteLength + 4 + challengeNonce.byteLength + 4 + clientNonce.byteLength,
  )
  let off = 0
  kdfInput.set(prefix, off)
  off += prefix.byteLength
  new DataView(kdfInput.buffer, off, 4).setUint32(0, challengeNonce.byteLength, true)
  off += 4
  kdfInput.set(challengeNonce, off)
  off += challengeNonce.byteLength
  new DataView(kdfInput.buffer, off, 4).setUint32(0, clientNonce.byteLength, true)
  off += 4
  kdfInput.set(clientNonce, off)

  const sessionKeyBytes = await subtle.sign('HMAC', baseKey, kdfInput)
  return await subtle.importKey(
    'raw',
    sessionKeyBytes,
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign', 'verify'],
  )
}

export function isSupportedComputeProtocolVersion(version: number): boolean {
  return version === COMPUTE_POOL_PROTOCOL_VERSION
}
