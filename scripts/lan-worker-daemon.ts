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
 * Headless Node LAN worker daemon for PureCutCNC Compute Cluster (Plan E, WS-11B).
 *
 * Usage:
 *   ./node_modules/.bin/tsx scripts/lan-worker-daemon.ts --port 48720 --token 123456
 *
 * Security & architecture:
 * - Zero external WebSocket packages: implements RFC 6455 binary framing over `node:http`.
 * - Rejects unauthenticated peers and HMAC-SHA256 token mismatches before any compute.
 * - Enforces `LAN_MAX_FRAME_BYTES` before buffering frames.
 * - Executes only locally registered pure-data `ComputeKernel`s via Seam 1
 *   (`createComputePool` + `createNodeComputeWorkerSource`).
 */

import { createHash } from 'node:crypto'
import { createServer, type IncomingMessage, type Server } from 'node:http'
import type { Duplex } from 'node:stream'
import { availableParallelism } from 'node:os'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

import {
  COMPUTE_POOL_PROTOCOL_VERSION,
  getRegisteredComputeKernel,
  listRegisteredComputeKernels,
  registerComputeKernel,
  type ComputeKernel,
} from '../src/engine/computePool/protocol'
import { createComputePool, type ComputePool } from '../src/engine/computePool/pool'
import { createNodeComputeWorkerSource } from '../src/engine/computePool/nodeTransport'
import { initClipperWasm } from '../src/engine/clipperWasm'
import '../src/engine/toolpaths/surfaceParallelKernels'
import {
  LAN_BLOB_CACHE_MAX_BYTES,
  LAN_MAX_FRAME_BYTES,
  LAN_OPCODES,
  LAN_PROTOCOL_BUILD_HASH,
  LAN_PROTOCOL_VERSION,
  LanBlobCache,
  decodeLanMessage,
  encodeLanMessage,
  hydrateSetupBlobs,
  randomChallengeNonce,
  verifyLanAuthMac,
  type LanMessage,
  type LanPeerCapabilities,
} from '../src/engine/lanCluster/protocol'

const WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'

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
  private readonly maxFrameBytes: number

  constructor(maxFrameBytes: number = LAN_MAX_FRAME_BYTES) {
    this.maxFrameBytes = maxFrameBytes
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

      // Control frames (ping/pong/close) cannot be fragmented.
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
}

export interface LanWorkerDaemonHandle {
  readonly port: number
  readonly host: string
  readonly url: string
  readonly blobCache: LanBlobCache
  close(): Promise<void>
}

export async function startLanWorkerDaemon(
  options: LanWorkerDaemonOptions,
): Promise<LanWorkerDaemonHandle> {
  if (!options.token || options.token.length === 0) {
    throw new Error('lan-worker-daemon: non-empty --token is required')
  }

  await initClipperWasm()

  const host = options.host ?? '127.0.0.1'
  const requestedPort = options.port ?? 48720
  const maxFrameBytes = options.maxFrameBytes ?? LAN_MAX_FRAME_BYTES
  const maxWorkers = Math.max(1, options.maxWorkers ?? availableParallelism())
  const blobCache = new LanBlobCache(options.blobCacheBytes ?? LAN_BLOB_CACHE_MAX_BYTES)
  const surfaceKernelsUrl = new URL('../src/engine/toolpaths/surfaceParallelKernels.ts', import.meta.url).href
  const nodeSource = createNodeComputeWorkerSource({
    availableParallelism: maxWorkers,
    kernelModules: [surfaceKernelsUrl],
  })

  const capabilities: LanPeerCapabilities = {
    cores: maxWorkers,
    hasGpu: false,
    kernels: listRegisteredComputeKernels(),
  }

  const sockets = new Set<Duplex>()
  const connectionCleanups = new Set<() => Promise<void>>()

  const handleUpgrade = (req: IncomingMessage, socket: Duplex): void => {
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
    const decoder = new WsServerFrameDecoder(maxFrameBytes)
    const challengeNonce = randomChallengeNonce(32)
    let authenticated = false
    let closed = false
    let installedEpoch = -1
    let activeKernelId: string | null = null
    let activePool: ComputePool<unknown, unknown, unknown> | null = null
    let messageChain: Promise<void> = Promise.resolve()

    const sendLan = (msg: LanMessage): void => {
      if (closed || socket.destroyed) return
      const payload = encodeLanMessage(msg, { maxFrameBytes })
      socket.write(encodeWsFrame(0x2, payload))
    }

    const cleanupConnection = async (): Promise<void> => {
      if (closed) return
      closed = true
      sockets.delete(socket)
      connectionCleanups.delete(cleanupConnection)
      if (activePool) {
        const pool = activePool
        activePool = null
        try {
          await pool.dispose()
        } catch {
          // Best-effort pool disposal.
        }
      }
      installedEpoch = -1
      activeKernelId = null
      if (!socket.destroyed) socket.destroy()
    }
    connectionCleanups.add(cleanupConnection)

    const closeWithPolicy = async (reason: string): Promise<void> => {
      try {
        if (!socket.destroyed) {
          sendLan({ opcode: LAN_OPCODES.AUTH_ERR, reason })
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
            protocolVersion: msg.protocolVersion,
            buildHash: msg.buildHash,
            role: 'coordinator',
          },
          msg.hmac,
        )
        if (!ok) {
          await closeWithPolicy('invalid pairing token')
          return
        }
        authenticated = true
        sendLan({
          opcode: LAN_OPCODES.AUTH_OK,
          protocolVersion: LAN_PROTOCOL_VERSION,
          buildHash: LAN_PROTOCOL_BUILD_HASH,
          capabilities,
        })
        return
      }

      switch (msg.opcode) {
        case LAN_OPCODES.PING:
          sendLan({ opcode: LAN_OPCODES.PONG, seq: msg.seq, sentAtMs: msg.sentAtMs })
          return
        case LAN_OPCODES.HAVE_BLOB:
          sendLan({
            opcode: LAN_OPCODES.HAVE_BLOB_REPLY,
            sha256: msg.sha256,
            has: blobCache.has(msg.sha256),
          })
          return
        case LAN_OPCODES.PUT_BLOB: {
          const ok = blobCache.put(msg.sha256, msg.data)
          sendLan({ opcode: LAN_OPCODES.PUT_BLOB_ACK, sha256: msg.sha256, ok })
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
            const hydrated = hydrateSetupBlobs(msg.setup, blobCache)
            if (activePool && activeKernelId !== msg.kernelId) {
              await activePool.dispose()
              activePool = null
            }
            if (!activePool) {
              activePool = createComputePool(kernel, nodeSource, { maxWorkers })
              activeKernelId = msg.kernelId
            }
            const contextKey = `epoch:${msg.epoch}:${Date.now()}`
            await activePool.installContext(hydrated, contextKey, maxWorkers)
            installedEpoch = msg.epoch
            sendLan({
              opcode: LAN_OPCODES.COMPUTE_INSTALLED,
              computeProtocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
              epoch: msg.epoch,
            })
          } catch (err) {
            sendLan({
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
          if (!activePool || installedEpoch !== msg.epoch) {
            sendLan({
              opcode: LAN_OPCODES.COMPUTE_ERROR,
              epoch: msg.epoch,
              batchId: msg.batchId,
              phase: 'setup',
              message: 'batch arrived without matching installed context',
            })
            return
          }
          try {
            const results = await activePool.runBatch(msg.jobs)
            sendLan({
              opcode: LAN_OPCODES.COMPUTE_RESULT,
              epoch: msg.epoch,
              batchId: msg.batchId,
              results,
            })
          } catch (err) {
            sendLan({
              opcode: LAN_OPCODES.COMPUTE_ERROR,
              epoch: msg.epoch,
              batchId: msg.batchId,
              phase: 'compute',
              message: err instanceof Error ? err.message : String(err),
            })
          }
          return
        }
        case LAN_OPCODES.COMPUTE_RELEASE:
          if (msg.epoch === installedEpoch || installedEpoch === -1) {
            activePool?.releaseContext()
            installedEpoch = -1
          }
          return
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
          const msg = decodeLanMessage(frame.payload, maxFrameBytes)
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
    sendLan({
      opcode: LAN_OPCODES.HELLO,
      protocolVersion: LAN_PROTOCOL_VERSION,
      buildHash: LAN_PROTOCOL_BUILD_HASH,
      role: 'worker',
      challengeNonce,
      capabilities,
    })
  }

  const server: Server = createServer((_req, res) => {
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(
      JSON.stringify({
        service: 'purecutcnc-lan-worker',
        protocolVersion: LAN_PROTOCOL_VERSION,
        buildHash: LAN_PROTOCOL_BUILD_HASH,
        cores: maxWorkers,
      }),
    )
  })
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
  const url = `ws://${host}:${boundPort}`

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
  readonly help: boolean
} {
  let port = 48720
  let host = '127.0.0.1'
  let token = ''
  let maxWorkers: number | undefined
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
    }
  }

  if (!token) {
    token = String(100000 + (randomChallengeNonce(4).reduce((a, b) => (a * 256 + b) >>> 0, 0) % 900000))
  }
  return { port, host, token, maxWorkers, help }
}

const isEntrypoint = process.argv[1]
  ? import.meta.url === pathToFileURL(resolve(process.argv[1])).href
  : false

if (isEntrypoint) {
  const args = parseCliArgs(process.argv.slice(2))
  if (args.help) {
    console.log(
      'Usage: tsx scripts/lan-worker-daemon.ts [--port 48720] [--host 127.0.0.1] [--token <pin>] [--max-workers <n>]',
    )
    process.exit(0)
  }

  void startLanWorkerDaemon({
    port: args.port,
    host: args.host,
    token: args.token,
    maxWorkers: args.maxWorkers,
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
