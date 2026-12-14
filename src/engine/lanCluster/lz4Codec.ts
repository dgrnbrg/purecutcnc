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
 * Deterministic pure-TypeScript LZ4 block & frame codec for LAN cluster framing.
 *
 * Security / memory bounds:
 * - `decodeLz4Frame` validates the magic, flags, and claimed uncompressed size
 *   against `maxUncompressedBytes` BEFORE allocating the output buffer.
 * - `decompressLz4Block` bounds-checks every literal run, extended varint,
 *   match offset (`1 <= offset <= outPos`), match length, and final output size.
 */

export const LZ4_FRAME_MAGIC = 0x4c5a3431 // 'LZ41'
export const LZ4_FRAME_HEADER_BYTES = 13
export const DEFAULT_MAX_LZ4_FRAME_BYTES = 64 * 1024 * 1024

const MIN_MATCH = 4
const LAST_LITERALS = 5
const MF_LIMIT = 12
const MAX_DISTANCE = 65535
const HASH_BITS = 12
const HASH_SIZE = 1 << HASH_BITS

function readU32Hash(src: Uint8Array, pos: number): number {
  const v =
    src[pos]
    | (src[pos + 1] << 8)
    | (src[pos + 2] << 16)
    | (src[pos + 3] << 24)
  return ((Math.imul(v, 2654435761) >>> (32 - HASH_BITS)) & (HASH_SIZE - 1))
}

function writeVarLen(out: Uint8Array, pos: number, len: number): number {
  let rem = len
  while (rem >= 255) {
    out[pos] = 255
    pos += 1
    rem -= 255
  }
  out[pos] = rem
  return pos + 1
}

export function maxLz4BlockBound(inputLength: number): number {
  if (!Number.isInteger(inputLength) || inputLength < 0) {
    throw new RangeError(`lz4: invalid inputLength ${inputLength}`)
  }
  return inputLength + Math.floor(inputLength / 255) + 16
}

/**
 * Compress `input` into a raw LZ4 block.
 */
export function compressLz4Block(input: Uint8Array): Uint8Array {
  const len = input.length
  if (len === 0) return new Uint8Array(0)

  const out = new Uint8Array(maxLz4BlockBound(len))
  if (len < MF_LIMIT) {
    let outPos = 0
    const token = len < 15 ? (len << 4) : (15 << 4)
    out[outPos] = token
    outPos += 1
    if (len >= 15) outPos = writeVarLen(out, outPos, len - 15)
    out.set(input, outPos)
    return out.subarray(0, outPos + len)
  }

  const hashTable = new Int32Array(HASH_SIZE)
  hashTable.fill(-1)

  let inPos = 0
  let anchor = 0
  let outPos = 0
  const mflimit = len - MF_LIMIT
  const matchLimit = len - LAST_LITERALS

  while (inPos <= mflimit) {
    const h = readU32Hash(input, inPos)
    const ref = hashTable[h]
    hashTable[h] = inPos

    if (
      ref < 0
      || inPos - ref > MAX_DISTANCE
      || input[ref] !== input[inPos]
      || input[ref + 1] !== input[inPos + 1]
      || input[ref + 2] !== input[inPos + 2]
      || input[ref + 3] !== input[inPos + 3]
    ) {
      inPos += 1
      continue
    }

    // Emit pending literals before match.
    const literalLen = inPos - anchor
    const tokenPos = outPos
    outPos += 1
    let token = literalLen >= 15 ? (15 << 4) : (literalLen << 4)
    if (literalLen >= 15) {
      outPos = writeVarLen(out, outPos, literalLen - 15)
    }
    if (literalLen > 0) {
      out.set(input.subarray(anchor, inPos), outPos)
      outPos += literalLen
    }

    // Write 16-bit LE offset.
    const offset = inPos - ref
    out[outPos] = offset & 0xff
    out[outPos + 1] = (offset >>> 8) & 0xff
    outPos += 2

    // Extend match forward within matchLimit.
    let matchLen = MIN_MATCH
    while (
      inPos + matchLen < matchLimit
      && input[ref + matchLen] === input[inPos + matchLen]
    ) {
      matchLen += 1
    }

    const encodedMatchLen = matchLen - MIN_MATCH
    if (encodedMatchLen >= 15) {
      token |= 15
      outPos = writeVarLen(out, outPos, encodedMatchLen - 15)
    } else {
      token |= encodedMatchLen
    }
    out[tokenPos] = token

    inPos += matchLen
    anchor = inPos

    if (inPos <= mflimit) {
      hashTable[readU32Hash(input, inPos - 2)] = inPos - 2
    }
  }

  // Trailing literals (mandatory final sequence).
  const lastLiterals = len - anchor
  if (lastLiterals >= 15) {
    out[outPos] = 15 << 4
    outPos += 1
    outPos = writeVarLen(out, outPos, lastLiterals - 15)
  } else {
    out[outPos] = lastLiterals << 4
    outPos += 1
  }
  if (lastLiterals > 0) {
    out.set(input.subarray(anchor, len), outPos)
    outPos += lastLiterals
  }

  return out.subarray(0, outPos)
}

/**
 * Decompress a raw LZ4 block into an exact-size output buffer.
 * Validates bounds BEFORE allocating `new Uint8Array(uncompressedSize)`.
 */
export function decompressLz4Block(
  src: Uint8Array,
  uncompressedSize: number,
  maxUncompressedBytes: number = DEFAULT_MAX_LZ4_FRAME_BYTES,
): Uint8Array {
  if (!Number.isInteger(uncompressedSize) || uncompressedSize < 0) {
    throw new RangeError(`lz4: invalid uncompressedSize ${uncompressedSize}`)
  }
  if (uncompressedSize > maxUncompressedBytes) {
    throw new RangeError(
      `lz4: uncompressed size ${uncompressedSize} exceeds max ${maxUncompressedBytes}`,
    )
  }
  if (uncompressedSize === 0) {
    if (src.length !== 0) {
      throw new Error('lz4: non-empty block for zero uncompressed size')
    }
    return new Uint8Array(0)
  }
  if (src.length === 0) {
    throw new Error('lz4: truncated empty block')
  }

  const out = new Uint8Array(uncompressedSize)
  let inPos = 0
  let outPos = 0

  while (inPos < src.length) {
    const token = src[inPos]
    inPos += 1

    let literalLen = token >>> 4
    if (literalLen === 15) {
      while (true) {
        if (inPos >= src.length) {
          throw new Error('lz4: truncated literal length')
        }
        const ext = src[inPos]
        inPos += 1
        literalLen += ext
        if (literalLen > uncompressedSize - outPos) {
          throw new Error('lz4: literal length exceeds output capacity')
        }
        if (ext !== 255) break
      }
    }

    if (inPos + literalLen > src.length) {
      throw new Error('lz4: literal run exceeds input length')
    }
    if (outPos + literalLen > uncompressedSize) {
      throw new Error('lz4: literal run exceeds output capacity')
    }
    if (literalLen > 0) {
      out.set(src.subarray(inPos, inPos + literalLen), outPos)
      inPos += literalLen
      outPos += literalLen
    }

    if (inPos >= src.length) break

    if (inPos + 2 > src.length) {
      throw new Error('lz4: truncated match offset')
    }
    const offset = src[inPos] | (src[inPos + 1] << 8)
    inPos += 2
    if (offset <= 0 || offset > outPos) {
      throw new Error(`lz4: invalid match offset ${offset} at output position ${outPos}`)
    }

    let matchLen = (token & 0x0f) + MIN_MATCH
    if ((token & 0x0f) === 15) {
      while (true) {
        if (inPos >= src.length) {
          throw new Error('lz4: truncated match length')
        }
        const ext = src[inPos]
        inPos += 1
        matchLen += ext
        if (matchLen > uncompressedSize - outPos) {
          throw new Error('lz4: match length exceeds output capacity')
        }
        if (ext !== 255) break
      }
    }

    if (outPos + matchLen > uncompressedSize) {
      throw new Error('lz4: match run exceeds output capacity')
    }

    let matchPos = outPos - offset
    for (let i = 0; i < matchLen; i += 1) {
      out[outPos] = out[matchPos]
      outPos += 1
      matchPos += 1
    }
  }

  if (outPos !== uncompressedSize) {
    throw new Error(`lz4: decoded ${outPos} bytes, expected ${uncompressedSize}`)
  }
  return out
}

/**
 * Encode `input` into a length-prefixed LZ4 frame (falling back to uncompressed
 * flag `0` when compression does not shrink the payload).
 */
export function encodeLz4Frame(
  input: Uint8Array,
  maxUncompressedBytes: number = DEFAULT_MAX_LZ4_FRAME_BYTES,
): Uint8Array {
  if (input.length > maxUncompressedBytes) {
    throw new RangeError(`lz4: input size ${input.length} exceeds max ${maxUncompressedBytes}`)
  }
  const compressed = input.length >= 32 ? compressLz4Block(input) : input
  const useCompressed = input.length >= 32 && compressed.length < input.length
  const payload = useCompressed ? compressed : input
  const frame = new Uint8Array(LZ4_FRAME_HEADER_BYTES + payload.length)
  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength)
  view.setUint32(0, LZ4_FRAME_MAGIC, false)
  view.setUint8(4, useCompressed ? 1 : 0)
  view.setUint32(5, input.length, true)
  view.setUint32(9, payload.length, true)
  frame.set(payload, LZ4_FRAME_HEADER_BYTES)
  return frame
}

/**
 * Decode a length-prefixed LZ4 frame, checking magic and bounds BEFORE
 * allocating the output buffer.
 */
export function decodeLz4Frame(
  frame: Uint8Array,
  maxUncompressedBytes: number = DEFAULT_MAX_LZ4_FRAME_BYTES,
): Uint8Array {
  if (frame.byteLength < LZ4_FRAME_HEADER_BYTES) {
    throw new Error(`lz4: frame too short (${frame.byteLength} bytes)`)
  }
  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength)
  const magic = view.getUint32(0, false)
  if (magic !== LZ4_FRAME_MAGIC) {
    throw new Error(`lz4: invalid frame magic 0x${magic.toString(16)}`)
  }
  const flags = view.getUint8(4)
  if (flags !== 0 && flags !== 1) {
    throw new Error(`lz4: unsupported frame flags ${flags}`)
  }
  const uncompressedSize = view.getUint32(5, true)
  const payloadLen = view.getUint32(9, true)
  if (uncompressedSize > maxUncompressedBytes) {
    throw new RangeError(
      `lz4: claimed uncompressed size ${uncompressedSize} exceeds max ${maxUncompressedBytes}`,
    )
  }
  if (payloadLen > maxUncompressedBytes) {
    throw new RangeError(
      `lz4: claimed payload size ${payloadLen} exceeds max ${maxUncompressedBytes}`,
    )
  }
  if (LZ4_FRAME_HEADER_BYTES + payloadLen !== frame.byteLength) {
    throw new Error(
      `lz4: frame length mismatch (expected ${LZ4_FRAME_HEADER_BYTES + payloadLen}, got ${frame.byteLength})`,
    )
  }
  const payload = frame.subarray(LZ4_FRAME_HEADER_BYTES, LZ4_FRAME_HEADER_BYTES + payloadLen)
  if (flags === 0) {
    if (payloadLen !== uncompressedSize) {
      throw new Error('lz4: raw frame length mismatch')
    }
    return payload.slice()
  }
  return decompressLz4Block(payload, uncompressedSize, maxUncompressedBytes)
}
