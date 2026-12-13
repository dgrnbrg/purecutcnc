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
 * Deterministic single-translation-unit WebAssembly relocatable object (`.o`)
 * linker for standalone no-libc WASM modules when `wasm-ld` is unavailable.
 *
 * Consumes a `clang --target=wasm32 -nostdlib -fno-builtin -c` relocatable
 * object file, places active data segments sequentially above a 1 KiB null-guard
 * region, provisions a linear memory + `__stack_pointer` + `__heap_base`,
 * patches `reloc.CODE` / `reloc.DATA` relocations in place, validates the
 * resulting module with `WebAssembly.validate()`, and writes a standalone
 * `.wasm` binary.
 */

import { readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'

const WASM_MAGIC = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00] as const

const SEC_CUSTOM = 0
const SEC_TYPE = 1
const SEC_IMPORT = 2
const SEC_FUNCTION = 3
const SEC_TABLE = 4
const SEC_MEMORY = 5
const SEC_GLOBAL = 6
const SEC_EXPORT = 7
const SEC_START = 8
const SEC_ELEM = 9
const SEC_CODE = 10
const SEC_DATA = 11

// Linking subsection IDs
const WASM_SEGMENT_INFO = 5
const WASM_INIT_FUNCS = 6
const WASM_SYMBOL_TABLE = 8

// Symbol kinds
const SYMTAB_FUNCTION = 0
const SYMTAB_DATA = 1
const SYMTAB_GLOBAL = 2
const SYMTAB_SECTION = 3
const SYMTAB_EVENT = 4
const SYMTAB_TABLE = 5

const WASM_SYM_UNDEFINED = 0x10
const WASM_SYM_EXPORTED = 0x20

// Relocation types
const R_WASM_FUNCTION_INDEX_LEB = 0
const R_WASM_TABLE_INDEX_SLEB = 1
const R_WASM_TABLE_INDEX_I32 = 2
const R_WASM_MEMORY_ADDR_LEB = 3
const R_WASM_MEMORY_ADDR_SLEB = 4
const R_WASM_MEMORY_ADDR_I32 = 5
const R_WASM_TYPE_INDEX_LEB = 6
const R_WASM_GLOBAL_INDEX_LEB = 7
const R_WASM_GLOBAL_INDEX_I32 = 13

const DATA_BASE = 1024
const DEFAULT_STACK_SIZE = 65536
const PAGE_SIZE = 65536

class ByteReader {
  offset = 0
  private readonly bytes: Uint8Array

  constructor(bytes: Uint8Array) {
    this.bytes = bytes
  }

  get remaining(): number {
    return this.bytes.length - this.offset
  }

  u8(): number {
    if (this.offset >= this.bytes.length) throw new Error('Unexpected EOF reading u8')
    return this.bytes[this.offset++]
  }

  slice(len: number): Uint8Array {
    if (this.offset + len > this.bytes.length) throw new Error('Unexpected EOF reading slice')
    const out = this.bytes.subarray(this.offset, this.offset + len)
    this.offset += len
    return out
  }

  uleb(): number {
    let result = 0
    let shift = 0
    while (true) {
      const b = this.u8()
      result |= (b & 0x7f) << shift
      if ((b & 0x80) === 0) return result >>> 0
      shift += 7
    }
  }

  sleb(): number {
    let result = 0
    let shift = 0
    let b = 0
    while (true) {
      b = this.u8()
      result |= (b & 0x7f) << shift
      shift += 7
      if ((b & 0x80) === 0) break
    }
    if (shift < 32 && (b & 0x40) !== 0) {
      result |= (~0) << shift
    }
    return result | 0
  }

  str(): string {
    const len = this.uleb()
    return new TextDecoder().decode(this.slice(len))
  }
}

class ByteWriter {
  private buf: number[] = []

  u8(v: number): void {
    this.buf.push(v & 0xff)
  }

  bytes(data: ArrayLike<number>): void {
    for (let i = 0; i < data.length; i += 1) {
      this.buf.push(data[i] & 0xff)
    }
  }

  uleb(value: number): void {
    let v = value >>> 0
    while (true) {
      const b = v & 0x7f
      v >>>= 7
      if (v === 0) {
        this.u8(b)
        break
      }
      this.u8(b | 0x80)
    }
  }

  sleb(value: number): void {
    let v = value | 0
    while (true) {
      const b = v & 0x7f
      v >>= 7
      const done = (v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)
      if (done) {
        this.u8(b)
        break
      }
      this.u8(b | 0x80)
    }
  }

  str(s: string): void {
    const enc = new TextEncoder().encode(s)
    this.uleb(enc.length)
    this.bytes(enc)
  }

  section(id: number, payload: Uint8Array): void {
    this.u8(id)
    this.uleb(payload.length)
    this.bytes(payload)
  }

  toUint8Array(): Uint8Array {
    return new Uint8Array(this.buf)
  }
}

function writeUleb5(target: Uint8Array, offset: number, value: number): void {
  let v = value >>> 0
  for (let i = 0; i < 4; i += 1) {
    target[offset + i] = (v & 0x7f) | 0x80
    v >>>= 7
  }
  target[offset + 4] = v & 0x7f
}

function writeSleb5(target: Uint8Array, offset: number, value: number): void {
  let v = value | 0
  for (let i = 0; i < 4; i += 1) {
    target[offset + i] = (v & 0x7f) | 0x80
    v >>= 7
  }
  target[offset + 4] = v & 0x7f
}

function writeI32LE(target: Uint8Array, offset: number, value: number): void {
  const v = value | 0
  target[offset] = v & 0xff
  target[offset + 1] = (v >>> 8) & 0xff
  target[offset + 2] = (v >>> 16) & 0xff
  target[offset + 3] = (v >>> 24) & 0xff
}

function alignTo(value: number, alignment: number): number {
  const mask = alignment - 1
  return (value + mask) & ~mask
}

interface ParsedSection {
  id: number
  name: string
  payload: Uint8Array
}

interface ImportEntry {
  module: string
  field: string
  kind: number
  indexInKind: number
}

interface ExportEntry {
  name: string
  kind: number
  index: number
}

interface DataSegment {
  flags: number
  data: Uint8Array
}

interface SegmentInfo {
  name: string
  alignLog2: number
  flags: number
}

interface SymbolEntry {
  kind: number
  flags: number
  name: string
  elementIndex: number
  segment: number
  offset: number
  size: number
}

interface RelocationEntry {
  type: number
  offset: number
  index: number
  addend: number
}

interface LocalGlobal {
  valType: number
  mutability: number
  initExpr: Uint8Array
}

function hasRelocAddend(type: number): boolean {
  return (
    type === R_WASM_MEMORY_ADDR_LEB
    || type === R_WASM_MEMORY_ADDR_SLEB
    || type === R_WASM_MEMORY_ADDR_I32
    || type === 8 // R_WASM_FUNCTION_OFFSET_I32
    || type === 9 // R_WASM_SECTION_OFFSET_I32
    || type === 11 // R_WASM_MEMORY_ADDR_REL_SLEB
    || type === 14 // R_WASM_MEMORY_ADDR_LEB64
    || type === 15 // R_WASM_MEMORY_ADDR_SLEB64
    || type === 16 // R_WASM_MEMORY_ADDR_I64
    || type === 18 // R_WASM_MEMORY_ADDR_REL_SLEB64
    || type === 24 // R_WASM_MEMORY_ADDR_LOCREL_I32
  )
}

function parseInitExpr(r: ByteReader): Uint8Array {
  const start = r.offset
  while (true) {
    const op = r.u8()
    if (op === 0x0b) break
    if (op === 0x41) {
      r.sleb()
    } else if (op === 0x42) {
      // i64.const
      while ((r.u8() & 0x80) !== 0) {
        // consume sleb64
      }
    } else if (op === 0x43) {
      r.slice(4)
    } else if (op === 0x44) {
      r.slice(8)
    } else if (op === 0x23) {
      r.uleb()
    } else {
      throw new Error(`Unsupported init_expr opcode 0x${op.toString(16)}`)
    }
  }
  const end = r.offset
  r.offset = start
  return r.slice(end - start)
}

export function linkWasmObject(objectBytes: Uint8Array, stackSize = DEFAULT_STACK_SIZE): Uint8Array {
  for (let i = 0; i < WASM_MAGIC.length; i += 1) {
    if (objectBytes[i] !== WASM_MAGIC[i]) {
      throw new Error('Input is not a valid WebAssembly v1 object file')
    }
  }

  const rootReader = new ByteReader(objectBytes.subarray(8))
  const sections: ParsedSection[] = []

  while (rootReader.remaining > 0) {
    const id = rootReader.u8()
    const size = rootReader.uleb()
    const raw = rootReader.slice(size)
    if (id === SEC_CUSTOM) {
      const sr = new ByteReader(raw)
      const name = sr.str()
      sections.push({ id, name, payload: raw.subarray(sr.offset) })
    } else {
      sections.push({ id, name: '', payload: raw })
    }
  }

  const findSection = (id: number, name = ''): ParsedSection | undefined => (
    sections.find((s) => s.id === id && (id !== SEC_CUSTOM || s.name === name))
  )

  const typeSec = findSection(SEC_TYPE)
  const importSec = findSection(SEC_IMPORT)
  const funcSec = findSection(SEC_FUNCTION)
  const globalSec = findSection(SEC_GLOBAL)
  const exportSec = findSection(SEC_EXPORT)
  const startSec = findSection(SEC_START)
  const codeSec = findSection(SEC_CODE)
  const dataSec = findSection(SEC_DATA)
  const linkingSec = findSection(SEC_CUSTOM, 'linking')

  if (startSec) {
    throw new Error('Unexpected start section in relocatable object')
  }
  if (!typeSec || !funcSec || !codeSec) {
    throw new Error('Relocatable object missing required TYPE, FUNCTION, or CODE section')
  }

  // Parse imports
  const imports: ImportEntry[] = []
  let importedFuncCount = 0
  let importedTableCount = 0
  let importedMemCount = 0
  let importedGlobalCount = 0
  let stackPointerImportIndex = -1

  if (importSec) {
    const r = new ByteReader(importSec.payload)
    const count = r.uleb()
    for (let i = 0; i < count; i += 1) {
      const mod = r.str()
      const field = r.str()
      const kind = r.u8()
      let indexInKind = 0
      if (kind === 0) {
        r.uleb()
        indexInKind = importedFuncCount++
        throw new Error(`Unresolved external function import: ${mod}.${field}`)
      } else if (kind === 1) {
        r.u8() // elemType
        const flags = r.uleb()
        r.uleb() // min
        if (flags & 1) r.uleb() // max
        indexInKind = importedTableCount++
        if (mod !== 'env' || field !== '__indirect_function_table') {
          throw new Error(`Unsupported table import: ${mod}.${field}`)
        }
      } else if (kind === 2) {
        const flags = r.uleb()
        r.uleb() // min
        if (flags & 1) r.uleb() // max
        indexInKind = importedMemCount++
        if (mod !== 'env' || field !== '__linear_memory') {
          throw new Error(`Unsupported memory import: ${mod}.${field}`)
        }
      } else if (kind === 3) {
        r.u8() // valType
        r.u8() // mut
        indexInKind = importedGlobalCount++
        if (mod !== 'env' || field !== '__stack_pointer') {
          throw new Error(`Unsupported global import: ${mod}.${field}`)
        }
        stackPointerImportIndex = indexInKind
      } else {
        throw new Error(`Unsupported import kind ${kind}: ${mod}.${field}`)
      }
      imports.push({ module: mod, field, kind, indexInKind })
    }
  }

  // Parse local globals
  const localGlobals: LocalGlobal[] = []
  if (globalSec) {
    const r = new ByteReader(globalSec.payload)
    const count = r.uleb()
    for (let i = 0; i < count; i += 1) {
      const valType = r.u8()
      const mutability = r.u8()
      const initExpr = parseInitExpr(r)
      localGlobals.push({ valType, mutability, initExpr })
    }
  }

  // Parse exports
  const exportsList: ExportEntry[] = []
  if (exportSec) {
    const r = new ByteReader(exportSec.payload)
    const count = r.uleb()
    for (let i = 0; i < count; i += 1) {
      const name = r.str()
      const kind = r.u8()
      const index = r.uleb()
      exportsList.push({ name, kind, index })
    }
  }

  // Parse DATA segments
  const dataSegments: DataSegment[] = []
  if (dataSec) {
    const r = new ByteReader(dataSec.payload)
    const count = r.uleb()
    for (let i = 0; i < count; i += 1) {
      const flags = r.uleb()
      if ((flags & 1) === 0) {
        if ((flags & 2) !== 0) r.uleb() // memidx
        parseInitExpr(r)
      }
      const len = r.uleb()
      const data = new Uint8Array(r.slice(len))
      dataSegments.push({ flags, data })
    }
  }

  // Parse linking metadata
  const segmentInfos: SegmentInfo[] = []
  const symbols: SymbolEntry[] = []
  if (linkingSec) {
    const r = new ByteReader(linkingSec.payload)
    const version = r.uleb()
    if (version !== 2) {
      throw new Error(`Unsupported linking metadata version: ${version}`)
    }
    while (r.remaining > 0) {
      const subType = r.u8()
      const subLen = r.uleb()
      const subSlice = r.slice(subLen)
      const sr = new ByteReader(subSlice)
      if (subType === WASM_SEGMENT_INFO) {
        const count = sr.uleb()
        for (let i = 0; i < count; i += 1) {
          const name = sr.str()
          const alignLog2 = sr.uleb()
          const flags = sr.uleb()
          segmentInfos.push({ name, alignLog2, flags })
        }
      } else if (subType === WASM_INIT_FUNCS) {
        const count = sr.uleb()
        if (count > 0) {
          throw new Error('Static constructors (WASM_INIT_FUNCS) are not supported in no-libc kernel')
        }
      } else if (subType === WASM_SYMBOL_TABLE) {
        const count = sr.uleb()
        for (let i = 0; i < count; i += 1) {
          const kind = sr.u8()
          const flags = sr.uleb()
          const isDefined = (flags & WASM_SYM_UNDEFINED) === 0
          let name = ''
          let elementIndex = 0
          let segment = 0
          let offset = 0
          let size = 0

          if (kind === SYMTAB_FUNCTION || kind === SYMTAB_GLOBAL || kind === SYMTAB_EVENT || kind === SYMTAB_TABLE) {
            elementIndex = sr.uleb()
            if (isDefined || (flags & 0x04) !== 0) {
              // explicit name if defined or WASM_SYM_EXPLICIT_NAME
            }
            if (isDefined || (flags & 0x40) !== 0) {
              name = sr.str()
            } else {
              // Wait: in linking v2 spec, undefined non-explicit-name symbols STILL have a name if NOT explicit? No:
              // Actually in LLVM linking v2: for func/global/event/table, name is present iff isDefined || (flags & WASM_SYM_EXPLICIT_NAME 0x40).
              // When undefined and no explicit name, LLVM omits name OR wait: earlier llvm-readobj printed ImportModule: env!
            }
            // Wait: verify whether LLVM writes name for undefined symbols without WASM_SYM_EXPLICIT_NAME:
            // Earlier test2.o had __stack_pointer with flags 0x10 (UNDEFINED, not 0x40), let's handle both cleanly:
          } else if (kind === SYMTAB_DATA) {
            name = sr.str()
            if (isDefined) {
              segment = sr.uleb()
              offset = sr.uleb()
              size = sr.uleb()
            }
          } else if (kind === SYMTAB_SECTION) {
            segment = sr.uleb()
          } else {
            throw new Error(`Unknown symbol kind ${kind}`)
          }
          symbols.push({ kind, flags, name, elementIndex, segment, offset, size })
        }
      }
    }
  }

  // Compute segment addresses sequentially starting at DATA_BASE
  const segmentAddrs: number[] = []
  let addrCursor = DATA_BASE
  for (let i = 0; i < dataSegments.length; i += 1) {
    const info = segmentInfos[i]
    const alignment = Math.max(16, info ? (1 << info.alignLog2) : 16)
    addrCursor = alignTo(addrCursor, alignment)
    segmentAddrs.push(addrCursor)
    addrCursor += dataSegments[i].data.length
  }
  const dataEnd = alignTo(addrCursor, 16)
  const stackBottom = dataEnd
  const stackTop = alignTo(stackBottom + stackSize, 16)
  const heapBase = stackTop
  const initialPages = Math.max(4, Math.ceil(heapBase / PAGE_SIZE))

  // Global index remapping:
  // If __stack_pointer was imported, it becomes local global 0; otherwise we reserve global 0 for __stack_pointer anyway
  // and shift any existing local globals.
  const stackGlobalIndex = 0
  const hasStackImport = stackPointerImportIndex >= 0
  const remapGlobalIndex = (origIdx: number): number => {
    if (hasStackImport && origIdx === stackPointerImportIndex) return stackGlobalIndex
    const localIdx = origIdx - importedGlobalCount
    return localIdx + 1
  }
  const heapBaseGlobalIndex = 1 + localGlobals.length

  // Function index remapping (all imports were non-function, so importedFuncCount === 0)
  const remapFuncIndex = (origIdx: number): number => origIdx - importedFuncCount

  // Parse relocations for CODE and DATA
  const codeBytes = new Uint8Array(codeSec.payload)
  const parseRelocs = (secName: string): RelocationEntry[] => {
    const sec = findSection(SEC_CUSTOM, secName)
    if (!sec) return []
    const r = new ByteReader(sec.payload)
    r.uleb() // section index
    const count = r.uleb()
    const out: RelocationEntry[] = []
    for (let i = 0; i < count; i += 1) {
      const type = r.u8()
      const offset = r.uleb()
      const index = r.uleb()
      const addend = hasRelocAddend(type) ? r.sleb() : 0
      out.push({ type, offset, index, addend })
    }
    return out
  }

  const codeRelocs = parseRelocs('reloc.CODE')
  const dataRelocs = parseRelocs('reloc.DATA')

  // Collect indirect function table entries if any table relocations exist
  const elemFuncIndices: number[] = []
  const funcToTableSlot = new Map<number, number>()
  const assignTableSlot = (funcIdx: number): number => {
    const existing = funcToTableSlot.get(funcIdx)
    if (existing !== undefined) return existing
    const slot = elemFuncIndices.length
    elemFuncIndices.push(funcIdx)
    funcToTableSlot.set(funcIdx, slot)
    return slot
  }

  const applyReloc = (target: Uint8Array, rel: RelocationEntry): void => {
    if (rel.type === R_WASM_TYPE_INDEX_LEB) {
      writeUleb5(target, rel.offset, rel.index)
      return
    }
    const sym = symbols[rel.index]
    if (!sym) {
      throw new Error(`Relocation references missing symbol index ${rel.index}`)
    }
    switch (rel.type) {
      case R_WASM_FUNCTION_INDEX_LEB: {
        writeUleb5(target, rel.offset, remapFuncIndex(sym.elementIndex))
        break
      }
      case R_WASM_TABLE_INDEX_SLEB: {
        const slot = assignTableSlot(remapFuncIndex(sym.elementIndex))
        writeSleb5(target, rel.offset, slot)
        break
      }
      case R_WASM_TABLE_INDEX_I32: {
        const slot = assignTableSlot(remapFuncIndex(sym.elementIndex))
        writeI32LE(target, rel.offset, slot)
        break
      }
      case R_WASM_MEMORY_ADDR_LEB: {
        const base = sym.name === '__heap_base' ? heapBase : segmentAddrs[sym.segment] + sym.offset
        if (sym.name !== '__heap_base' && sym.segment >= segmentAddrs.length) {
          throw new Error(`Symbol ${sym.name} references out-of-range segment ${sym.segment}`)
        }
        writeUleb5(target, rel.offset, base + rel.addend)
        break
      }
      case R_WASM_MEMORY_ADDR_SLEB: {
        const base = sym.name === '__heap_base' ? heapBase : segmentAddrs[sym.segment] + sym.offset
        if (sym.name !== '__heap_base' && sym.segment >= segmentAddrs.length) {
          throw new Error(`Symbol ${sym.name} references out-of-range segment ${sym.segment}`)
        }
        writeSleb5(target, rel.offset, base + rel.addend)
        break
      }
      case R_WASM_MEMORY_ADDR_I32: {
        const base = sym.name === '__heap_base' ? heapBase : segmentAddrs[sym.segment] + sym.offset
        if (sym.name !== '__heap_base' && sym.segment >= segmentAddrs.length) {
          throw new Error(`Symbol ${sym.name} references out-of-range segment ${sym.segment}`)
        }
        writeI32LE(target, rel.offset, base + rel.addend)
        break
      }
      case R_WASM_GLOBAL_INDEX_LEB: {
        writeUleb5(target, rel.offset, remapGlobalIndex(sym.elementIndex))
        break
      }
      case R_WASM_GLOBAL_INDEX_I32: {
        writeI32LE(target, rel.offset, remapGlobalIndex(sym.elementIndex))
        break
      }
      default:
        throw new Error(`Unsupported WASM relocation type ${rel.type} for symbol ${sym.name}`)
    }
  }

  for (const rel of codeRelocs) {
    applyReloc(codeBytes, rel)
  }

  // Apply DATA relocations (note reloc.DATA offsets are relative to DATA section payload!)
  if (dataRelocs.length > 0 && dataSec) {
    const patchedDataSec = new Uint8Array(dataSec.payload)
    for (const rel of dataRelocs) {
      applyReloc(patchedDataSec, rel)
    }
    const pr = new ByteReader(patchedDataSec)
    const count = pr.uleb()
    dataSegments.length = 0
    for (let i = 0; i < count; i += 1) {
      const flags = pr.uleb()
      if ((flags & 1) === 0) {
        if ((flags & 2) !== 0) pr.uleb()
        parseInitExpr(pr)
      }
      const len = pr.uleb()
      dataSegments.push({ flags, data: new Uint8Array(pr.slice(len)) })
    }
  }

  // Assemble standalone WASM binary
  const out = new ByteWriter()
  out.bytes(WASM_MAGIC)

  // 1. TYPE
  out.section(SEC_TYPE, typeSec.payload)

  // 3. FUNCTION
  out.section(SEC_FUNCTION, funcSec.payload)

  // 4. TABLE (only if needed by indirect calls)
  if (elemFuncIndices.length > 0) {
    const tw = new ByteWriter()
    tw.uleb(1)
    tw.u8(0x70) // funcref
    tw.u8(0x00) // min only
    tw.uleb(elemFuncIndices.length)
    out.section(SEC_TABLE, tw.toUint8Array())
  }

  // 5. MEMORY
  {
    const mw = new ByteWriter()
    mw.uleb(1)
    mw.u8(0x00) // min only (unbounded grow up to runtime limit)
    mw.uleb(initialPages)
    out.section(SEC_MEMORY, mw.toUint8Array())
  }

  // 6. GLOBAL: [__stack_pointer (mut i32), ...localGlobals, __heap_base (const i32)]
  {
    const gw = new ByteWriter()
    gw.uleb(2 + localGlobals.length)
    // __stack_pointer
    gw.u8(0x7f) // i32
    gw.u8(0x01) // mutable
    gw.u8(0x41) // i32.const
    gw.sleb(stackTop)
    gw.u8(0x0b) // end
    for (const g of localGlobals) {
      gw.u8(g.valType)
      gw.u8(g.mutability)
      gw.bytes(g.initExpr)
    }
    // __heap_base
    gw.u8(0x7f) // i32
    gw.u8(0x00) // const
    gw.u8(0x41) // i32.const
    gw.sleb(heapBase)
    gw.u8(0x0b) // end
    out.section(SEC_GLOBAL, gw.toUint8Array())
  }

  // 7. EXPORT
  {
    const finalExports: ExportEntry[] = [
      { name: 'memory', kind: 2, index: 0 },
      { name: '__heap_base', kind: 3, index: heapBaseGlobalIndex },
    ]
    const seenNames = new Set<string>(['memory', '__heap_base'])
    for (const exp of exportsList) {
      if (seenNames.has(exp.name)) continue
      seenNames.add(exp.name)
      const mappedIdx = exp.kind === 0
        ? remapFuncIndex(exp.index)
        : exp.kind === 3
          ? remapGlobalIndex(exp.index)
          : exp.index
      finalExports.push({ name: exp.name, kind: exp.kind, index: mappedIdx })
    }
    for (const sym of symbols) {
      if (sym.kind === SYMTAB_FUNCTION && (sym.flags & WASM_SYM_EXPORTED) !== 0 && sym.name && !seenNames.has(sym.name)) {
        seenNames.add(sym.name)
        finalExports.push({ name: sym.name, kind: 0, index: remapFuncIndex(sym.elementIndex) })
      }
    }
    const ew = new ByteWriter()
    ew.uleb(finalExports.length)
    for (const exp of finalExports) {
      ew.str(exp.name)
      ew.u8(exp.kind)
      ew.uleb(exp.index)
    }
    out.section(SEC_EXPORT, ew.toUint8Array())
  }

  // 9. ELEM
  if (elemFuncIndices.length > 0) {
    const elw = new ByteWriter()
    elw.uleb(1)
    elw.uleb(0) // active table 0
    elw.u8(0x41) // i32.const 0
    elw.sleb(0)
    elw.u8(0x0b)
    elw.uleb(elemFuncIndices.length)
    for (const funcIdx of elemFuncIndices) {
      elw.uleb(funcIdx)
    }
    out.section(SEC_ELEM, elw.toUint8Array())
  }

  // 10. CODE
  out.section(SEC_CODE, codeBytes)

  // 11. DATA
  if (dataSegments.length > 0) {
    const dw = new ByteWriter()
    dw.uleb(dataSegments.length)
    for (let i = 0; i < dataSegments.length; i += 1) {
      dw.u8(0x00) // active memory 0
      dw.u8(0x41) // i32.const segAddr
      dw.sleb(segmentAddrs[i])
      dw.u8(0x0b) // end
      dw.uleb(dataSegments[i].data.length)
      dw.bytes(dataSegments[i].data)
    }
    out.section(SEC_DATA, dw.toUint8Array())
  }

  const wasmBytes = out.toUint8Array()
  const copy = new Uint8Array(wasmBytes.length)
  copy.set(wasmBytes)
  if (!WebAssembly.validate(copy)) {
    throw new Error('Linked WebAssembly module failed WebAssembly.validate()')
  }
  return wasmBytes
}

function main(): void {
  const args = process.argv.slice(2)
  if (args.length < 2) {
    console.error('Usage: npx tsx scripts/link-wasm-obj.ts <input.o> <output.wasm> [--stack-size=65536]')
    process.exit(1)
  }
  const inputPath = resolve(args[0])
  const outputPath = resolve(args[1])
  let stackSize = DEFAULT_STACK_SIZE
  for (const arg of args.slice(2)) {
    if (arg.startsWith('--stack-size=')) {
      const parsed = Number(arg.slice('--stack-size='.length))
      if (!Number.isInteger(parsed) || parsed < 4096) {
        throw new Error(`Invalid --stack-size value: ${arg}`)
      }
      stackSize = parsed
    }
  }
  const objBytes = readFileSync(inputPath)
  const wasmBytes = linkWasmObject(objBytes, stackSize)
  writeFileSync(outputPath, wasmBytes)
  console.log(`link-wasm-obj: linked ${outputPath} (${wasmBytes.length} bytes)`)
}

if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.endsWith('link-wasm-obj.ts')) {
  main()
}
