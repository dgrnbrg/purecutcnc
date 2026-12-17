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
 * Standalone zero-dependency Node RFC 6455 binary WebSocket client (`node:http` /
 * `node:https` + `node:crypto`) implementing `LanWebSocketLike`.
 *
 * Kept separate from `wsTransport.ts` so Vite/Rollup worker bundles (`toolpath.worker.ts`)
 * never resolve `node:*` imports, while Node callers and integration tests can
 * inject `createNodeWsClientSocketFactory()` (including `wss://` TLS options).
 */

import { createHash, randomBytes } from 'node:crypto'
import { request as httpRequest, type ClientRequest } from 'node:http'
import { request as httpsRequest } from 'node:https'
import type { Duplex } from 'node:stream'
import { LAN_MAX_FRAME_BYTES } from './protocol'
import type { LanWebSocketFactory, LanWebSocketLike } from './wsTransport'

const WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'

export interface NodeWsClientFactoryOptions {
  readonly maxFrameBytes?: number
  readonly ca?: string | Buffer | readonly (string | Buffer)[]
  readonly rejectUnauthorized?: boolean
}

function encodeClientWsFrame(opcode: number, payload: Uint8Array): Buffer {
  const len = payload.byteLength
  let headerLen = 2
  if (len >= 126 && len <= 0xffff) headerLen = 4
  else if (len > 0xffff) headerLen = 10

  const maskKey = randomBytes(4)
  const frame = Buffer.allocUnsafe(headerLen + 4 + len)
  frame[0] = 0x80 | (opcode & 0x0f)
  if (len < 126) {
    frame[1] = 0x80 | len
  } else if (len <= 0xffff) {
    frame[1] = 0x80 | 126
    frame.writeUInt16BE(len, 2)
  } else {
    frame[1] = 0x80 | 127
    frame.writeBigUInt64BE(BigInt(len), 2)
  }
  maskKey.copy(frame, headerLen)
  const dataOffset = headerLen + 4
  for (let i = 0; i < len; i += 1) {
    frame[dataOffset + i] = payload[i] ^ maskKey[i & 3]
  }
  return frame
}

class WsClientFrameDecoder {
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
      const totalBytes = offset + maskBytes + payloadLen
      if (this.buffer.length < totalBytes) break

      let payload = this.buffer.subarray(offset + maskBytes, totalBytes)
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
      this.buffer = this.buffer.subarray(totalBytes)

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

export function createNodeWsClientSocketFactory(
  factoryOptions: NodeWsClientFactoryOptions = {},
): LanWebSocketFactory {
  const maxFrameBytes = factoryOptions.maxFrameBytes ?? LAN_MAX_FRAME_BYTES

  return (url: string): LanWebSocketLike => {
    const parsed = new URL(url)
    if (parsed.protocol !== 'ws:' && parsed.protocol !== 'wss:') {
      throw new Error(`ws: unsupported protocol ${parsed.protocol}`)
    }
    const isTls = parsed.protocol === 'wss:'
    const wsKey = randomBytes(16).toString('base64')
    const expectedAccept = createHash('sha1').update(`${wsKey}${WS_GUID}`).digest('base64')

    let activeSocket: Duplex | null = null
    let closedByCloseFrame = false
    const decoder = new WsClientFrameDecoder(maxFrameBytes)

    const ws: LanWebSocketLike = {
      binaryType: 'arraybuffer',
      readyState: 0,
      onopen: null,
      onmessage: null,
      onerror: null,
      onclose: null,
      send(data) {
        if (ws.readyState !== 1 || !activeSocket || activeSocket.destroyed) {
          throw new Error('ws: cannot send on non-open WebSocket')
        }
        const bytes = data instanceof ArrayBuffer
          ? new Uint8Array(data)
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
        activeSocket.write(encodeClientWsFrame(0x2, bytes))
      },
      close(code = 1000, reason = '') {
        if (ws.readyState >= 2) return
        ws.readyState = 2
        if (activeSocket && !activeSocket.destroyed) {
          const reasonBuf = Buffer.from(reason, 'utf8').subarray(0, 123)
          const payload = Buffer.allocUnsafe(2 + reasonBuf.length)
          payload.writeUInt16BE(code, 0)
          reasonBuf.copy(payload, 2)
          try {
            activeSocket.write(encodeClientWsFrame(0x8, payload))
          } catch {
            // Best-effort close frame.
          }
          activeSocket.end()
        }
        ws.readyState = 3
        if (!closedByCloseFrame) {
          closedByCloseFrame = true
          ws.onclose?.({ code, reason })
        }
      },
    }

    const reqOptions = {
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
      ...(isTls && factoryOptions.ca !== undefined
        ? { ca: Array.isArray(factoryOptions.ca) ? [...factoryOptions.ca] : factoryOptions.ca as string | Buffer }
        : {}),
      ...(isTls && factoryOptions.rejectUnauthorized !== undefined
        ? { rejectUnauthorized: factoryOptions.rejectUnauthorized }
        : {}),
    }

    const req: ClientRequest = isTls
      ? httpsRequest(reqOptions)
      : httpRequest(reqOptions)

    const failSocket = (err: unknown, code = 1006, reason?: string): void => {
      if (ws.readyState === 3) return
      ws.readyState = 3
      if (activeSocket && !activeSocket.destroyed) {
        activeSocket.destroy()
      }
      ws.onerror?.(err)
      if (!closedByCloseFrame) {
        closedByCloseFrame = true
        ws.onclose?.({
          code,
          reason: reason ?? (err instanceof Error ? err.message : String(err)),
        })
      }
    }

    req.on('response', (res) => {
      res.resume()
      failSocket(new Error(`ws: unexpected HTTP ${res.statusCode ?? 0}`), 1006, `HTTP ${res.statusCode ?? 0}`)
    })

    req.on('error', (err) => {
      failSocket(err)
    })

    req.on('upgrade', (res, socket, head) => {
      const accept = res.headers['sec-websocket-accept']
      if (accept !== expectedAccept) {
        socket.destroy()
        failSocket(new Error('ws: Sec-WebSocket-Accept mismatch'), 1002, 'invalid Sec-WebSocket-Accept')
        return
      }

      activeSocket = socket
      ws.readyState = 1
      ws.onopen?.({})

      const handleChunk = (chunk: Buffer): void => {
        if (ws.readyState === 3) return
        try {
          const frames = decoder.push(chunk)
          for (const frame of frames) {
            if (frame.opcode === 0x8) {
              const closeCode = frame.payload.length >= 2 ? frame.payload.readUInt16BE(0) : 1005
              const closeReason = frame.payload.length > 2
                ? frame.payload.subarray(2).toString('utf8')
                : ''
              ws.readyState = 3
              if (!socket.destroyed) socket.destroy()
              if (!closedByCloseFrame) {
                closedByCloseFrame = true
                ws.onclose?.({ code: closeCode, reason: closeReason })
              }
              return
            }
            if (frame.opcode === 0x9) {
              if (!socket.destroyed) socket.write(encodeClientWsFrame(0xA, frame.payload))
              continue
            }
            if (frame.opcode === 0xA) continue
            const copy = new Uint8Array(frame.payload.byteLength)
            copy.set(frame.payload)
            ws.onmessage?.({ data: copy.buffer })
          }
        } catch (err) {
          failSocket(err, 1002, err instanceof Error ? err.message : String(err))
        }
      }

      socket.on('data', handleChunk)
      socket.on('error', (err) => failSocket(err))
      socket.on('close', () => {
        if (ws.readyState !== 3) {
          ws.readyState = 3
          if (!closedByCloseFrame) {
            closedByCloseFrame = true
            ws.onclose?.({ code: 1006, reason: '' })
          }
        }
      })

      if (head && head.length > 0) {
        handleChunk(head)
      }
    })

    req.end()
    return ws
  }
}
