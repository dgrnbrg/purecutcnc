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
 * Headless Node LAN worker daemon for PureCutCNC Compute Cluster.
 *
 * Usage:
 *   ./node_modules/.bin/tsx scripts/lan-worker-daemon.ts [--port 48720] [--host 127.0.0.1] [--token <token>] [--allow-origin <origin>] [--tls-cert <path> --tls-key <path>] [--max-workers <n>]
 *
 * Security & architecture:
 * - Zero external WebSocket packages: implements RFC 6455 binary framing over `node:http` / `node:https`.
 * - CSPRNG default token (`randomBytes(18).toString('base64url')`, 144 bits) when `--token` is omitted.
 * - CSWSH `Origin` allowlist check during HTTP upgrade (`--allow-origin`).
 * - Pre-auth frame cap (`LAN_PRE_AUTH_MAX_FRAME_BYTES = 4096`) and `5_000 ms` handshake deadline.
 * - Per-IP exponential backoff (`100 ms -> ... -> 5_000 ms`) and disconnect on repeated auth failures.
 * - Post-handshake `u32 seq + 32-byte HMAC-SHA256` framing (`LAN_FRAME_FLAG_AUTHENTICATED`) with
 *   strict monotonic sequence tracking and immediate `1008` policy close on replay/tamper.
 * - Verifies `SHA-256(msg.data)` before inserting `PUT_BLOB` entries into `LanBlobCache`.
 * - Initializes WASM SIMD (`initMeshSimdWasm`) and registers both Stream 03 CAM kernels and
 *   Stream 04 Simulation/Verify kernels executed via Seam 1 (`createNodeComputeWorkerSource`).
 */

import { createHash, randomBytes } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { createServer as createHttpServer, type IncomingMessage, type Server as HttpServer } from 'node:http'
import { createServer as createHttpsServer, type Server as HttpsServer } from 'node:https'
import type { Duplex } from 'node:stream'
import { availableParallelism } from 'node:os'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

import {
  COMPUTE_POOL_BUDGET_BYTES,
  COMPUTE_POOL_PROTOCOL_VERSION,
  getRegisteredComputeKernel,
  listRegisteredComputeKernels,
  registerComputeKernel,
  type ComputeKernel,
} from '../src/engine/computePool/protocol'
import {
  createComputeMultiplexer,
  createComputePool,
  type ComputePool,
} from '../src/engine/computePool/pool'
import { createNodeComputeWorkerSource } from '../src/engine/computePool/nodeTransport'
import { initClipper2Wasm } from '../src/engine/clipper2Wasm'
import { initMeshSimdWasm } from '../src/engine/meshSimdWasm'
import { registerAllSurfaceParallelKernels } from '../src/engine/toolpaths/surfaceParallelKernels'
import { registerAllSimulationKernels } from '../src/engine/simulation/tiledReplay'
import {
  LAN_BLOB_CACHE_MAX_BYTES,
  LAN_MAX_FRAME_BYTES,
  LAN_OPCODES,
  LAN_PRE_AUTH_MAX_FRAME_BYTES,
  LAN_PROTOCOL_BUILD_HASH,
  LAN_PROTOCOL_VERSION,
  LanBlobCache,
  computeLanAuthMac,
  decodeLanMessage,
  deriveLanSessionMacKey,
  encodeLanMessage,
  hydrateSetupBlobs,
  measureLanCpuBenchmarkScore,
  randomChallengeNonce,
  verifyLanAuthMac,
  type LanMessage,
  type LanPeerCapabilities,
} from '../src/engine/lanCluster/protocol'

const WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'
const DEFAULT_HANDSHAKE_TIMEOUT_MS = 5_000
const MAX_TRACKED_AUTH_IPS = 1024

const ECHO_KERNEL: ComputeKernel<unknown, unknown, unknown> = {
  kernelId: 'compute-pool:echo',
  create() {
    return {
      run(jobs) {
        return jobs.map((job) => ({ jobIndex: job.jobIndex, payload: job.payload }))
      },
    }
  },
}
registerComputeKernel(ECHO_KERNEL)

export function generateLanDaemonToken(): string {
  return randomBytes(18).toString('base64url')
}

function encodeWsFrame(opcode: number, payload: Uint8Array): Buffer {
  const len = payload.byteLength
  let headerLen = 2
  if (len >= 126 && len <= 0xffff) headerLen = 4
  else if (len > 0xffff) headerLen = 10

  const frame = Buffer.allocUnsafe(headerLen + len)
  frame[0] = 0x80 | (opcode & 0x0f)
  if (len < 126) {
    frame[1] = len
  } else if (len <= 0xffff) {
    frame[1] = 126
    frame.writeUInt16BE(len, 2)
  } else {
    frame[1] = 127
    frame.writeBigUInt64BE(BigInt(len), 2)
  }
  frame.set(payload, headerLen)
  return frame
}

class WsServerFrameDecoder {
  private buffer: Buffer = Buffer.alloc(0)
  private fragmentedOpcode = 0
  private fragments: Buffer[] = []
  private fragmentedBytes = 0
  private maxFrameBytes: number

  constructor(maxFrameBytes: number = LAN_PRE_AUTH_MAX_FRAME_BYTES) {
    this.maxFrameBytes = maxFrameBytes
  }

  setMaxFrameBytes(nextMax: number): void {
    this.maxFrameBytes = nextMax
  }

  push(chunk: Buffer): Array<{ readonly opcode: number; readonly payload: Buffer }> {
    this.buffer = this.buffer.length === 0 ? chunk : Buffer.concat([this.buffer, chunk])
    const frames: Array<{ readonly opcode: number; readonly payload: Buffer }> = []

    while (this.buffer.length >= 2) {
      const b0 = this.buffer[0]
      const b1 = this.buffer[1]
      const fin = (b0 & 0x80) !== 0
      const opcode = b0 & 0x0f
      const masked = (b1 & 0x80) !== 0
      let payloadLen = b1 & 0x7f
      let offset = 2

      if (payloadLen === 126) {
        if (this.buffer.length < 4) break
        payloadLen = this.buffer.readUInt16BE(2)
        offset = 4
      } else if (payloadLen === 127) {
        if (this.buffer.length < 10) break
        const bigLen = this.buffer.readBigUInt64BE(2)
        if (bigLen > BigInt(this.maxFrameBytes)) {
          throw new RangeError(`ws: frame length ${bigLen} exceeds max ${this.maxFrameBytes}`)
        }
        payloadLen = Number(bigLen)
        offset = 10
      }

      if (payloadLen > this.maxFrameBytes) {
        throw new RangeError(`ws: frame length ${payloadLen} exceeds max ${this.maxFrameBytes}`)
      }

      const maskBytes = masked ? 4 : 0
      const totalFrameBytes = offset + maskBytes + payloadLen
      if (this.buffer.length < totalFrameBytes) break

      let payload = this.buffer.subarray(offset + maskBytes, totalFrameBytes)
      if (masked) {
        const maskKey = this.buffer.subarray(offset, offset + 4)
        const unmasked = Buffer.allocUnsafe(payloadLen)
        for (let i = 0; i < payloadLen; i += 1) {
          unmasked[i] = payload[i] ^ maskKey[i & 3]
        }
        payload = unmasked
      } else {
        payload = Buffer.from(payload)
      }

      this.buffer = this.buffer.subarray(totalFrameBytes)

      if (opcode >= 0x8) {
        frames.push({ opcode, payload })
        continue
      }

      if (opcode !== 0x0) {
        if (this.fragments.length > 0) {
          throw new Error('ws: unexpected non-continuation frame during fragmented message')
        }
        if (fin) {
          frames.push({ opcode, payload })
        } else {
          this.fragmentedOpcode = opcode
          this.fragments.push(payload)
          this.fragmentedBytes = payload.byteLength
        }
      } else {
        if (this.fragments.length === 0) {
          throw new Error('ws: unexpected continuation frame')
        }
        if (this.fragmentedBytes + payload.byteLength > this.maxFrameBytes) {
          throw new RangeError('ws: fragmented message exceeds maxFrameBytes')
        }
        this.fragments.push(payload)
        this.fragmentedBytes += payload.byteLength
        if (fin) {
          frames.push({
            opcode: this.fragmentedOpcode,
            payload: Buffer.concat(this.fragments, this.fragmentedBytes),
          })
          this.fragments = []
          this.fragmentedBytes = 0
          this.fragmentedOpcode = 0
        }
      }
    }

    return frames
  }
}

export interface LanWorkerDaemonOptions {
  readonly port?: number
  readonly host?: string
  readonly token: string
  readonly maxWorkers?: number
  readonly maxFrameBytes?: number
  readonly blobCacheBytes?: number
  readonly allowedOrigins?: readonly string[]
  readonly handshakeTimeoutMs?: number
  readonly tlsCertPath?: string
  readonly tlsKeyPath?: string
  readonly tlsCert?: string | Buffer
  readonly tlsKey?: string | Buffer
}

export interface LanWorkerDaemonHandle {
  readonly port: number
  readonly host: string
  readonly url: string
  readonly blobCache: LanBlobCache
  close(): Promise<void>
}

interface AuthFailureRecord {
  failures: number
  blockedUntilMs: number
}

function delayMs(ms: number): Promise<void> {
  if (ms <= 0) return Promise.resolve()
  return new Promise((resolveDelay) => {
    const timer = setTimeout(resolveDelay, ms)
    ;(timer as unknown as { unref?: () => void }).unref?.()
  })
}

export async function startLanWorkerDaemon(
  options: LanWorkerDaemonOptions,
): Promise<LanWorkerDaemonHandle> {
  if (!options.token || options.token.length === 0) {
    throw new Error('lan-worker-daemon: non-empty --token is required')
  }

  const hasCertInput = options.tlsCert !== undefined || options.tlsCertPath !== undefined
  const hasKeyInput = options.tlsKey !== undefined || options.tlsKeyPath !== undefined
  if (hasCertInput !== hasKeyInput) {
    throw new Error('lan-worker-daemon: both --tls-cert and --tls-key are required for TLS')
  }
  const tlsCert = options.tlsCert ?? (options.tlsCertPath ? readFileSync(options.tlsCertPath) : undefined)
  const tlsKey = options.tlsKey ?? (options.tlsKeyPath ? readFileSync(options.tlsKeyPath) : undefined)
  const useTls = tlsCert !== undefined && tlsKey !== undefined

  await Promise.all([initMeshSimdWasm(), initClipper2Wasm()])
  registerAllSurfaceParallelKernels()
  registerAllSimulationKernels()

  const host = options.host ?? '127.0.0.1'
  const requestedPort = options.port ?? 48720
  const maxFrameBytes = options.maxFrameBytes ?? LAN_MAX_FRAME_BYTES
  const preAuthMaxFrameBytes = Math.min(maxFrameBytes, LAN_PRE_AUTH_MAX_FRAME_BYTES)
  const handshakeTimeoutMs = options.handshakeTimeoutMs ?? DEFAULT_HANDSHAKE_TIMEOUT_MS
  const maxWorkers = Math.max(1, options.maxWorkers ?? availableParallelism())
  const allowedOrigins = new Set(
    (options.allowedOrigins ?? []).map((origin) => origin.trim()).filter((origin) => origin.length > 0),
  )

  const blobCache = new LanBlobCache(options.blobCacheBytes ?? LAN_BLOB_CACHE_MAX_BYTES)
  const surfaceKernelsUrl = new URL('../src/engine/toolpaths/surfaceParallelKernels.ts', import.meta.url).href
  const simulationKernelsUrl = new URL('../src/engine/simulation/tiledReplay.ts', import.meta.url).href
  const nodeSource = createNodeComputeWorkerSource({
    availableParallelism: maxWorkers + 2,
    kernelModules: [surfaceKernelsUrl, simulationKernelsUrl],
  })
  const workerMultiplexer = createComputeMultiplexer({
    maxWorkers,
    maxBufferBytes: COMPUTE_POOL_BUDGET_BYTES,
    availableParallelism: () => maxWorkers + 2,
    supportsSharedMemory: Boolean(nodeSource.supportsSharedMemory),
    createPhysicalPort: (index) => nodeSource.create(index),
  })

  const capabilities: LanPeerCapabilities = {
    cores: maxWorkers,
    hasGpu: false,
    kernels: listRegisteredComputeKernels(),
    benchmarkScore: measureLanCpuBenchmarkScore(),
  }

  const sockets = new Set<Duplex>()
  const connectionCleanups = new Set<() => Promise<void>>()
  const authFailuresByIp = new Map<string, AuthFailureRecord>()

  const recordIpAuthFailure = (ip: string): number => {
    const existing = authFailuresByIp.get(ip)
    const nextFailures = (existing?.failures ?? 0) + 1
    const backoff = Math.min(5_000, 100 * (2 ** Math.min(6, nextFailures - 1)))
    if (!existing && authFailuresByIp.size >= MAX_TRACKED_AUTH_IPS) {
      const oldest = authFailuresByIp.keys().next().value
      if (oldest !== undefined) authFailuresByIp.delete(oldest)
    }
    authFailuresByIp.set(ip, {
      failures: nextFailures,
      blockedUntilMs: Date.now() + backoff,
    })
    return backoff
  }

  const handleUpgrade = (req: IncomingMessage, socket: Duplex): void => {
    const originHeader = req.headers.origin
    if (originHeader !== undefined) {
      const normalizedOrigin = originHeader.trim()
      if (!allowedOrigins.has(normalizedOrigin)) {
        socket.write('HTTP/1.1 403 Forbidden\r\n\r\n')
        socket.destroy()
        return
      }
    }

    const keyHeader = req.headers['sec-websocket-key']
    if (typeof keyHeader !== 'string' || keyHeader.length === 0) {
      socket.write('HTTP/1.1 400 Bad Request\r\n\r\n')
      socket.destroy()
      return
    }
    const acceptKey = createHash('sha1').update(`${keyHeader}${WS_GUID}`).digest('base64')
    socket.write(
      'HTTP/1.1 101 Switching Protocols\r\n'
      + 'Upgrade: websocket\r\n'
      + 'Connection: Upgrade\r\n'
      + `Sec-WebSocket-Accept: ${acceptKey}\r\n\r\n`,
    )

    sockets.add(socket)
    const remoteIp = req.socket.remoteAddress ?? 'unknown'
    const decoder = new WsServerFrameDecoder(preAuthMaxFrameBytes)
    const challengeNonce = randomChallengeNonce(32)
    let authenticated = false
    let sessionMacKey: CryptoKey | null = null
    let nextOutboundSeq = 1
    let expectedInboundSeq = 1
    const MAX_DAEMON_CONTEXTS = 16
    interface DaemonInstalledContext {
      readonly epoch: number
      readonly kernelId: string
      readonly poolKey: string
      readonly pool: ComputePool<unknown, unknown, unknown>
      readonly setup: unknown
      readonly contextKey: string
      inFlightBatches: number
      pendingRelease: boolean
    }

    let closed = false
    const installedContexts = new Map<number, DaemonInstalledContext>()
    const poolsByKernel = new Map<string, ComputePool<unknown, unknown, unknown>>()
    let messageChain: Promise<void> = Promise.resolve()
    let wireSendChain: Promise<void> = Promise.resolve()

    const releaseDaemonContext = async (ctx: DaemonInstalledContext): Promise<void> => {
      poolsByKernel.delete(ctx.poolKey)
      try {
        ctx.pool.releaseContext()
        await ctx.pool.dispose()
      } catch {
        // Best-effort logical pool disposal (keeps daemon multiplexer workers warm).
      }
    }

    const sendLan = (msg: LanMessage, useSessionMac: boolean): Promise<void> => {
      const task = wireSendChain.then(async () => {
        if (closed || socket.destroyed) return
        if (useSessionMac) {
          if (!sessionMacKey) {
            throw new Error('lan-worker-daemon: missing session MAC key')
          }
          const seq = nextOutboundSeq
          nextOutboundSeq += 1
          const payload = await encodeLanMessage(msg, {
            maxFrameBytes,
            macKey: sessionMacKey,
            seq,
          })
          if (closed || socket.destroyed) return
          socket.write(encodeWsFrame(0x2, payload))
        } else {
          const payload = encodeLanMessage(msg, { maxFrameBytes })
          socket.write(encodeWsFrame(0x2, payload))
        }
      })
      wireSendChain = task.catch(() => {})
      return task
    }

    let handshakeTimer: ReturnType<typeof setTimeout> | null = setTimeout(() => {
      if (!authenticated && !closed) {
        void closeWithPolicy('authentication handshake timeout')
      }
    }, handshakeTimeoutMs)
    ;(handshakeTimer as unknown as { unref?: () => void }).unref?.()

    const clearHandshakeTimer = (): void => {
      if (handshakeTimer !== null) {
        clearTimeout(handshakeTimer)
        handshakeTimer = null
      }
    }

    const cleanupConnection = async (): Promise<void> => {
      if (closed) return
      closed = true
      clearHandshakeTimer()
      sockets.delete(socket)
      connectionCleanups.delete(cleanupConnection)
      sessionMacKey = null
      installedContexts.clear()
      const pools = [...poolsByKernel.values()]
      poolsByKernel.clear()
      for (const pool of pools) {
        try {
          await pool.dispose()
        } catch {
          // Best-effort logical pool disposal (keeps daemon multiplexer workers warm).
        }
      }
      if (!socket.destroyed) socket.destroy()
    }
    connectionCleanups.add(cleanupConnection)

    const closeWithPolicy = async (reason: string): Promise<void> => {
      try {
        if (!socket.destroyed && !closed) {
          if (!authenticated) {
            await sendLan({ opcode: LAN_OPCODES.AUTH_ERR, reason }, false)
          }
          const reasonBuf = Buffer.from(reason, 'utf8').subarray(0, 100)
          const closePayload = Buffer.allocUnsafe(2 + reasonBuf.length)
          closePayload.writeUInt16BE(1008, 0)
          reasonBuf.copy(closePayload, 2)
          socket.write(encodeWsFrame(0x8, closePayload))
        }
      } catch {
        // Best-effort close frame.
      }
      await cleanupConnection()
    }

    const processLanMessage = async (msg: LanMessage): Promise<void> => {
      if (!authenticated) {
        if (msg.opcode !== LAN_OPCODES.AUTH) {
          await closeWithPolicy('authentication required')
          return
        }
        const ipRecord = authFailuresByIp.get(remoteIp)
        if (ipRecord) {
          const remaining = ipRecord.blockedUntilMs - Date.now()
          if (remaining > 0) {
            await delayMs(Math.min(5_000, remaining))
            if (closed) return
          }
          if (ipRecord.failures >= 8) {
            await closeWithPolicy('too many failed authentication attempts')
            return
          }
        }
        if (
          msg.protocolVersion !== LAN_PROTOCOL_VERSION
          || msg.buildHash !== LAN_PROTOCOL_BUILD_HASH
        ) {
          await closeWithPolicy('protocol version mismatch')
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
          const backoffMs = recordIpAuthFailure(remoteIp)
          await delayMs(backoffMs)
          await closeWithPolicy('invalid pairing token')
          return
        }
        authFailuresByIp.delete(remoteIp)
        clearHandshakeTimer()
        sessionMacKey = await deriveLanSessionMacKey(
          options.token,
          challengeNonce,
          msg.clientNonce,
        )
        const serverProof = await computeLanAuthMac({
          token: options.token,
          challengeNonce,
          clientNonce: msg.clientNonce,
          protocolVersion: LAN_PROTOCOL_VERSION,
          buildHash: LAN_PROTOCOL_BUILD_HASH,
          role: 'worker',
        })
        nextOutboundSeq = 1
        expectedInboundSeq = 1
        authenticated = true
        decoder.setMaxFrameBytes(maxFrameBytes)
        await sendLan({
          opcode: LAN_OPCODES.AUTH_OK,
          protocolVersion: LAN_PROTOCOL_VERSION,
          buildHash: LAN_PROTOCOL_BUILD_HASH,
          capabilities,
          serverProof,
        }, false)
        return
      }

      switch (msg.opcode) {
        case LAN_OPCODES.PING:
          await sendLan({ opcode: LAN_OPCODES.PONG, seq: msg.seq, sentAtMs: msg.sentAtMs }, true)
          return
        case LAN_OPCODES.HAVE_BLOB:
          await sendLan({
            opcode: LAN_OPCODES.HAVE_BLOB_REPLY,
            sha256: msg.sha256,
            has: blobCache.has(msg.sha256),
          }, true)
          return
        case LAN_OPCODES.PUT_BLOB: {
          const ok = await blobCache.putVerified(msg.sha256, msg.data)
          await sendLan({ opcode: LAN_OPCODES.PUT_BLOB_ACK, sha256: msg.sha256, ok }, true)
          if (!ok) {
            await sendLan({
              opcode: LAN_OPCODES.COMPUTE_ERROR,
              epoch: -1,
              batchId: -1,
              phase: 'setup',
              message: `lanCluster: PUT_BLOB SHA-256 verification failed for ${msg.sha256}`,
            }, true)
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
              if (existing.inFlightBatches === 0) {
                void releaseDaemonContext(existing)
              } else {
                existing.pendingRelease = true
              }
            }
            while (installedContexts.size >= MAX_DAEMON_CONTEXTS) {
              let evictedEpoch: number | undefined
              for (const [candidateEpoch, candidate] of installedContexts) {
                if (candidate.inFlightBatches === 0) {
                  evictedEpoch = candidateEpoch
                  break
                }
              }
              if (evictedEpoch === undefined) break
              const evicted = installedContexts.get(evictedEpoch)!
              installedContexts.delete(evictedEpoch)
              void releaseDaemonContext(evicted)
            }

            const hydrated = hydrateSetupBlobs(msg.setup, blobCache)
            const poolKey = `${msg.kernelId}::${msg.epoch}`
            let pool = poolsByKernel.get(poolKey)
            if (!pool) {
              pool = createComputePool(kernel, workerMultiplexer.createLogicalSource(kernel), {
                maxWorkers,
              })
              poolsByKernel.set(poolKey, pool)
            }
            const contextKey = `${msg.kernelId}:${msg.epoch}`
            await pool.installContext(hydrated, contextKey, maxWorkers)
            installedContexts.set(msg.epoch, {
              epoch: msg.epoch,
              kernelId: msg.kernelId,
              poolKey,
              pool,
              setup: hydrated,
              contextKey,
              inFlightBatches: 0,
              pendingRelease: false,
            })
            await sendLan({
              opcode: LAN_OPCODES.COMPUTE_INSTALLED,
              computeProtocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
              epoch: msg.epoch,
            }, true)
          } catch (err) {
            await sendLan({
              opcode: LAN_OPCODES.COMPUTE_ERROR,
              epoch: msg.epoch,
              batchId: -1,
              phase: 'setup',
              message: err instanceof Error ? err.message : String(err),
            }, true)
          }
          return
        }
        case LAN_OPCODES.COMPUTE_BATCH: {
          const ctx = installedContexts.get(msg.epoch)
          if (!ctx) {
            await sendLan({
              opcode: LAN_OPCODES.COMPUTE_ERROR,
              epoch: msg.epoch,
              batchId: msg.batchId,
              phase: 'setup',
              message: 'batch arrived without matching installed context',
            }, true)
            return
          }
          // Touch LRU order.
          installedContexts.delete(msg.epoch)
          installedContexts.set(msg.epoch, ctx)
          ctx.inFlightBatches += 1
          // Dispatch batch off serial `messageChain` so pipelined chunks and PING/HAVE_BLOB
          // frames never stall behind a running compute batch.
          void (async () => {
            try {
              const results = await ctx.pool.runBatch(msg.jobs, {
                setup: ctx.setup,
                contextKey: ctx.contextKey,
              })
              if (closed) return
              await sendLan({
                opcode: LAN_OPCODES.COMPUTE_RESULT,
                epoch: msg.epoch,
                batchId: msg.batchId,
                results,
              }, true)
            } catch (err) {
              if (closed) return
              await sendLan({
                opcode: LAN_OPCODES.COMPUTE_ERROR,
                epoch: msg.epoch,
                batchId: msg.batchId,
                phase: 'compute',
                message: err instanceof Error ? err.message : String(err),
              }, true)
            } finally {
              ctx.inFlightBatches = Math.max(0, ctx.inFlightBatches - 1)
              if (ctx.pendingRelease && ctx.inFlightBatches === 0) {
                void releaseDaemonContext(ctx)
              }
            }
          })()
          return
        }
        case LAN_OPCODES.COMPUTE_RELEASE: {
          const ctx = installedContexts.get(msg.epoch)
          if (ctx) {
            installedContexts.delete(msg.epoch)
            if (ctx.inFlightBatches === 0) {
              void releaseDaemonContext(ctx)
            } else {
              ctx.pendingRelease = true
            }
          }
          return
        }
        case LAN_OPCODES.DISPOSE:
          await cleanupConnection()
          return
        default:
          return
      }
    }

    socket.on('data', (chunk: Buffer) => {
      messageChain = messageChain.then(async () => {
        if (closed) return
        const frames = decoder.push(chunk)
        for (const frame of frames) {
          if (frame.opcode === 0x8) {
            await cleanupConnection()
            return
          }
          if (frame.opcode === 0x9) {
            if (!socket.destroyed) socket.write(encodeWsFrame(0xA, frame.payload))
            continue
          }
          if (frame.opcode === 0xA) continue
          if (frame.opcode !== 0x2) {
            throw new Error(`ws: unexpected non-binary opcode 0x${frame.opcode.toString(16)}`)
          }
          const msg = authenticated && sessionMacKey !== null
            ? await decodeLanMessage(frame.payload, {
                maxFrameBytes,
                macKey: sessionMacKey,
                expectedMinSeq: expectedInboundSeq,
                onSeq: (seq) => {
                  expectedInboundSeq = seq + 1
                },
              })
            : decodeLanMessage(frame.payload, preAuthMaxFrameBytes)
          await processLanMessage(msg)
        }
      }).catch(async (err) => {
        await closeWithPolicy(err instanceof Error ? err.message : String(err))
      })
    })

    socket.on('error', () => {
      void cleanupConnection()
    })
    socket.on('close', () => {
      void cleanupConnection()
    })

    // Initiate authenticated handshake.
    void sendLan({
      opcode: LAN_OPCODES.HELLO,
      protocolVersion: LAN_PROTOCOL_VERSION,
      buildHash: LAN_PROTOCOL_BUILD_HASH,
      role: 'worker',
      challengeNonce,
      capabilities,
    }, false).catch(() => {
      void cleanupConnection()
    })
  }

  const requestHandler = (_req: IncomingMessage, res: { writeHead(status: number, headers: Record<string, string>): void; end(body: string): void }): void => {
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(
      JSON.stringify({
        service: 'purecutcnc-lan-worker',
        protocolVersion: LAN_PROTOCOL_VERSION,
        buildHash: LAN_PROTOCOL_BUILD_HASH,
        cores: maxWorkers,
      }),
    )
  }

  const server: HttpServer | HttpsServer = useTls
    ? createHttpsServer({ cert: tlsCert, key: tlsKey }, requestHandler)
    : createHttpServer(requestHandler)
  server.on('upgrade', handleUpgrade)

  await new Promise<void>((resolveListen, rejectListen) => {
    server.once('error', rejectListen)
    server.listen(requestedPort, host, () => {
      server.removeListener('error', rejectListen)
      resolveListen()
    })
  })

  const addr = server.address()
  const boundPort = typeof addr === 'object' && addr ? addr.port : requestedPort
  const scheme = useTls ? 'wss' : 'ws'
  const url = `${scheme}://${host}:${boundPort}`

  return {
    port: boundPort,
    host,
    url,
    blobCache,
    async close() {
      for (const cleanup of [...connectionCleanups]) {
        await cleanup()
      }
      for (const sock of [...sockets]) {
        sock.destroy()
      }
      sockets.clear()
      await workerMultiplexer.dispose()
      await new Promise<void>((resolveClose) => {
        server.close(() => resolveClose())
      })
    },
  }
}

function parseCliArgs(argv: readonly string[]): {
  readonly port: number
  readonly host: string
  readonly token: string
  readonly maxWorkers?: number
  readonly allowedOrigins: string[]
  readonly tlsCertPath?: string
  readonly tlsKeyPath?: string
  readonly help: boolean
} {
  let port = 48720
  let host = '127.0.0.1'
  let token = ''
  let maxWorkers: number | undefined
  const allowedOrigins: string[] = []
  let tlsCertPath: string | undefined
  let tlsKeyPath: string | undefined
  let help = false

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    if (arg === '--help' || arg === '-h') {
      help = true
    } else if (arg === '--port' && i + 1 < argv.length) {
      port = Number(argv[++i])
    } else if ((arg === '--token' || arg === '--pin') && i + 1 < argv.length) {
      token = argv[++i]
    } else if (arg === '--host' && i + 1 < argv.length) {
      host = argv[++i]
    } else if (arg === '--max-workers' && i + 1 < argv.length) {
      maxWorkers = Number(argv[++i])
    } else if (arg === '--allow-origin' && i + 1 < argv.length) {
      for (const origin of argv[++i].split(',')) {
        const trimmed = origin.trim()
        if (trimmed.length > 0) allowedOrigins.push(trimmed)
      }
    } else if (arg === '--tls-cert' && i + 1 < argv.length) {
      tlsCertPath = argv[++i]
    } else if (arg === '--tls-key' && i + 1 < argv.length) {
      tlsKeyPath = argv[++i]
    }
  }

  if (!token) {
    token = generateLanDaemonToken()
  }
  return { port, host, token, maxWorkers, allowedOrigins, tlsCertPath, tlsKeyPath, help }
}

const isEntrypoint = process.argv[1]
  ? import.meta.url === pathToFileURL(resolve(process.argv[1])).href
  : false

if (isEntrypoint) {
  const args = parseCliArgs(process.argv.slice(2))
  if (args.help) {
    console.log(
      'Usage: tsx scripts/lan-worker-daemon.ts [--port 48720] [--host 127.0.0.1] [--token <token>] [--allow-origin <origin>] [--tls-cert <path> --tls-key <path>] [--max-workers <n>]',
    )
    process.exit(0)
  }

  void startLanWorkerDaemon({
    port: args.port,
    host: args.host,
    token: args.token,
    maxWorkers: args.maxWorkers,
    allowedOrigins: args.allowedOrigins,
    tlsCertPath: args.tlsCertPath,
    tlsKeyPath: args.tlsKeyPath,
  }).then((handle) => {
    console.log(
      JSON.stringify({
        event: 'listening',
        url: handle.url,
        port: handle.port,
        host: handle.host,
        token: args.token,
      }),
    )

    const shutdown = (): void => {
      void handle.close().finally(() => {
        process.exit(0)
      })
    }
    process.on('SIGINT', shutdown)
    process.on('SIGTERM', shutdown)
  }).catch((err) => {
    console.error(err instanceof Error ? err.message : String(err))
    process.exit(1)
  })
}
