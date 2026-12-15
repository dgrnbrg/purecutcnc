/*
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

/*
 * Single-translation-unit freestanding WASM SIMD128 wrapper around unaltered
 * upstream Clipper2 (Boost-1.0, src/engine/clipper2Wasm/vendor/clipper2/).
 */

#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <new>

#define WASM_EXPORT(name) __attribute__((export_name(name)))

/* -------------------------------------------------------------------------- */
/* Freestanding C runtime symbols & coalescing 16-byte allocator              */
/* -------------------------------------------------------------------------- */

extern "C" {

void* memcpy(void* dst, const void* src, size_t n) {
  uint8_t* d = static_cast<uint8_t*>(dst);
  const uint8_t* s = static_cast<const uint8_t*>(src);
  while (n >= 8) {
    uint64_t w;
    __builtin_memcpy(&w, s, 8);
    __builtin_memcpy(d, &w, 8);
    d += 8;
    s += 8;
    n -= 8;
  }
  while (n > 0) {
    *d++ = *s++;
    --n;
  }
  return dst;
}

void* memmove(void* dst, const void* src, size_t n) {
  uint8_t* d = static_cast<uint8_t*>(dst);
  const uint8_t* s = static_cast<const uint8_t*>(src);
  if (d == s || n == 0) return dst;
  if (d < s) {
    return memcpy(dst, src, n);
  }
  d += n;
  s += n;
  while (n >= 8) {
    d -= 8;
    s -= 8;
    uint64_t w;
    __builtin_memcpy(&w, s, 8);
    __builtin_memcpy(d, &w, 8);
    n -= 8;
  }
  while (n > 0) {
    *--d = *--s;
    --n;
  }
  return dst;
}

void* memset(void* dst, int c, size_t n) {
  uint8_t* d = static_cast<uint8_t*>(dst);
  uint8_t v = static_cast<uint8_t>(c);
  if (n >= 8) {
    uint64_t w = static_cast<uint64_t>(v) * 0x0101010101010101ULL;
    while (n >= 8) {
      __builtin_memcpy(d, &w, 8);
      d += 8;
      n -= 8;
    }
  }
  while (n > 0) {
    *d++ = v;
    --n;
  }
  return dst;
}

int memcmp(const void* s1, const void* s2, size_t n) {
  const uint8_t* a = static_cast<const uint8_t*>(s1);
  const uint8_t* b = static_cast<const uint8_t*>(s2);
  for (size_t i = 0; i < n; ++i) {
    if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
  }
  return 0;
}

size_t strlen(const char* s) {
  size_t len = 0;
  if (!s) return 0;
  while (s[len] != '\0') ++len;
  return len;
}

void abort(void) {
  __builtin_trap();
}

void __cxa_pure_virtual(void) {
  __builtin_trap();
}

} // extern "C"

extern unsigned char __heap_base;

namespace {

constexpr uint32_t kBlockAllocFlag = 1u;
constexpr uint32_t kBlockSizeMask = ~15u;
constexpr uint32_t kBlockHdrBytes = 16u;
constexpr uint32_t kBlockMagic = 0x434C5032u; // 'CLP2'

struct BlockHeader {
  uint32_t size_and_flags;
  uint32_t prev_size;
  uint32_t req_bytes;
  uint32_t magic;
};

struct FreeLinks {
  uint32_t prev_free;
  uint32_t next_free;
};

constexpr uint32_t kNumFreeBins = 32u;

static uint32_t g_heap_start = 0;
static uint32_t g_heap_end = 0;
static uint32_t g_last_blk_size = 0;
static uint32_t g_allocated_bytes = 0;
static uint32_t g_free_heads[kNumFreeBins] = {0};
static uint32_t g_free_mask = 0;

inline uint32_t align16(uint32_t v) {
  return (v + 15u) & ~15u;
}

inline FreeLinks* free_links_at(uint32_t blk_addr) {
  return reinterpret_cast<FreeLinks*>(static_cast<uintptr_t>(blk_addr + kBlockHdrBytes));
}

inline uint32_t bin_for_size(uint32_t blk_size) {
  // Exact 16-byte bins for small Clipper2 nodes: 32..144 bytes -> bins 0..7.
  if (blk_size <= 144u) {
    return (blk_size >> 4) - 2u;
  }
  // Logarithmic bins for > 144 bytes -> bins 8..31.
  uint32_t log2_floor = 31u - static_cast<uint32_t>(__builtin_clz(blk_size));
  uint32_t bin = log2_floor + 1u;
  if (bin < 8u) bin = 8u;
  if (bin >= kNumFreeBins) bin = kNumFreeBins - 1u;
  return bin;
}

inline void free_list_insert(uint32_t blk_addr, uint32_t blk_size) {
  uint32_t bin = bin_for_size(blk_size);
  FreeLinks* links = free_links_at(blk_addr);
  uint32_t head = g_free_heads[bin];
  links->prev_free = 0u;
  links->next_free = head;
  if (head != 0u) {
    free_links_at(head)->prev_free = blk_addr;
  }
  g_free_heads[bin] = blk_addr;
  g_free_mask |= (1u << bin);
}

inline void free_list_remove(uint32_t blk_addr, uint32_t blk_size) {
  uint32_t bin = bin_for_size(blk_size);
  FreeLinks* links = free_links_at(blk_addr);
  uint32_t prev = links->prev_free;
  uint32_t next = links->next_free;
  if (prev != 0u) {
    free_links_at(prev)->next_free = next;
  } else {
    g_free_heads[bin] = next;
  }
  if (next != 0u) {
    free_links_at(next)->prev_free = prev;
  }
  if (g_free_heads[bin] == 0u) {
    g_free_mask &= ~(1u << bin);
  }
}

void heap_ensure_init() {
  if (g_heap_start == 0) {
    uint32_t base = align16(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&__heap_base)));
    g_heap_start = base;
    g_heap_end = base;
    g_last_blk_size = 0;
  }
}

bool grow_memory_to(uint32_t target_end) {
  uint64_t cur_bytes = static_cast<uint64_t>(__builtin_wasm_memory_size(0)) * 65536ULL;
  if (static_cast<uint64_t>(target_end) <= cur_bytes) return true;
  uint64_t diff = static_cast<uint64_t>(target_end) - cur_bytes;
  uint64_t pages = (diff + 65535ULL) / 65536ULL;
  if (pages > 65535ULL) return false;
  return __builtin_wasm_memory_grow(0, static_cast<int32_t>(pages)) >= 0;
}

void* k_malloc(uint32_t bytes) {
  if (static_cast<uint64_t>(bytes) > 0x7FFFFFF0ULL) return nullptr;
  heap_ensure_init();
  uint64_t payload64 = (static_cast<uint64_t>(bytes == 0u ? 16u : bytes) + 15ULL) & ~15ULL;
  uint64_t needed64 = static_cast<uint64_t>(kBlockHdrBytes) + payload64;
  if (needed64 > 0x7FFFFFF0ULL) return nullptr;
  uint32_t needed = static_cast<uint32_t>(needed64);

  uint32_t found_addr = 0u;
  uint32_t start_bin = bin_for_size(needed);
  if ((g_free_mask & (1u << start_bin)) != 0u) {
    uint32_t cand = g_free_heads[start_bin];
    if (start_bin < 8u) {
      found_addr = cand;
    } else {
      uint32_t probes = 0u;
      while (cand != 0u && (probes < 16u || start_bin == kNumFreeBins - 1u)) {
        BlockHeader* cblk = reinterpret_cast<BlockHeader*>(static_cast<uintptr_t>(cand));
        if ((cblk->size_and_flags & kBlockSizeMask) >= needed) {
          found_addr = cand;
          break;
        }
        cand = free_links_at(cand)->next_free;
        ++probes;
      }
    }
  }
  if (found_addr == 0u && start_bin + 1u < kNumFreeBins) {
    uint32_t higher_mask = g_free_mask & (~0u << (start_bin + 1u));
    if (higher_mask != 0u) {
      uint32_t bin = static_cast<uint32_t>(__builtin_ctz(higher_mask));
      uint32_t cand = g_free_heads[bin];
      while (cand != 0u) {
        BlockHeader* cblk = reinterpret_cast<BlockHeader*>(static_cast<uintptr_t>(cand));
        if ((cblk->size_and_flags & kBlockSizeMask) >= needed) {
          found_addr = cand;
          break;
        }
        cand = free_links_at(cand)->next_free;
      }
    }
  }

  if (found_addr == 0u && g_last_blk_size >= needed) {
    uint32_t last_addr = g_heap_end - g_last_blk_size;
    BlockHeader* last = reinterpret_cast<BlockHeader*>(static_cast<uintptr_t>(last_addr));
    if ((last->size_and_flags & kBlockAllocFlag) == 0u) {
      found_addr = last_addr;
    }
  }

  if (found_addr != 0u) {
    BlockHeader* blk = reinterpret_cast<BlockHeader*>(static_cast<uintptr_t>(found_addr));
    uint32_t blk_size = blk->size_and_flags & kBlockSizeMask;
    free_list_remove(found_addr, blk_size);
    uint32_t rem = blk_size - needed;
    if (rem >= 32u) {
      blk->size_and_flags = needed | kBlockAllocFlag;
      blk->req_bytes = bytes;
      uint32_t split_addr = found_addr + needed;
      BlockHeader* split = reinterpret_cast<BlockHeader*>(static_cast<uintptr_t>(split_addr));
      split->size_and_flags = rem;
      split->prev_size = needed;
      split->req_bytes = 0;
      split->magic = kBlockMagic;
      uint32_t after = split_addr + rem;
      if (after < g_heap_end) {
        BlockHeader* next_blk = reinterpret_cast<BlockHeader*>(static_cast<uintptr_t>(after));
        next_blk->prev_size = rem;
      } else {
        g_last_blk_size = rem;
      }
      free_list_insert(split_addr, rem);
      g_allocated_bytes += needed;
    } else {
      blk->size_and_flags = blk_size | kBlockAllocFlag;
      blk->req_bytes = bytes;
      g_allocated_bytes += blk_size;
    }
    return reinterpret_cast<void*>(static_cast<uintptr_t>(found_addr + kBlockHdrBytes));
  }

  if (g_last_blk_size > 0u && g_last_blk_size < needed) {
    uint32_t last_addr = g_heap_end - g_last_blk_size;
    BlockHeader* last = reinterpret_cast<BlockHeader*>(static_cast<uintptr_t>(last_addr));
    if ((last->size_and_flags & kBlockAllocFlag) == 0u) {
      uint32_t extra = needed - g_last_blk_size;
      if (static_cast<uint64_t>(extra) > 0x7FFFFFF0ULL - static_cast<uint64_t>(g_heap_end)) return nullptr;
      uint32_t new_end = g_heap_end + extra;
      if (new_end < g_heap_end || !grow_memory_to(new_end)) return nullptr;
      free_list_remove(last_addr, g_last_blk_size);
      g_heap_end = new_end;
      g_last_blk_size = needed;
      last->size_and_flags = needed | kBlockAllocFlag;
      last->req_bytes = bytes;
      g_allocated_bytes += needed;
      return reinterpret_cast<void*>(static_cast<uintptr_t>(last_addr + kBlockHdrBytes));
    }
  }

  if (static_cast<uint64_t>(needed) > 0x7FFFFFF0ULL - static_cast<uint64_t>(g_heap_end)) return nullptr;
  uint32_t new_end = g_heap_end + needed;
  if (new_end < g_heap_end || !grow_memory_to(new_end)) return nullptr;
  BlockHeader* blk = reinterpret_cast<BlockHeader*>(static_cast<uintptr_t>(g_heap_end));
  blk->size_and_flags = needed | kBlockAllocFlag;
  blk->prev_size = g_last_blk_size;
  blk->req_bytes = bytes;
  blk->magic = kBlockMagic;
  g_heap_end = new_end;
  g_last_blk_size = needed;
  g_allocated_bytes += needed;
  return reinterpret_cast<void*>(static_cast<uintptr_t>(reinterpret_cast<uintptr_t>(blk) + kBlockHdrBytes));
}

void k_free(void* ptr) {
  if (!ptr) return;
  uint32_t addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr));
  if (addr < g_heap_start + kBlockHdrBytes || addr >= g_heap_end) return;
  uint32_t blk_addr = addr - kBlockHdrBytes;
  BlockHeader* blk = reinterpret_cast<BlockHeader*>(static_cast<uintptr_t>(blk_addr));
  if (blk->magic != kBlockMagic || (blk->size_and_flags & kBlockAllocFlag) == 0) return;

  uint32_t blk_size = blk->size_and_flags & kBlockSizeMask;
  g_allocated_bytes -= blk_size;
  blk->size_and_flags = blk_size;
  blk->req_bytes = 0;

  // Coalesce with next block if free.
  uint32_t next_addr = blk_addr + blk_size;
  if (next_addr < g_heap_end) {
    BlockHeader* next_blk = reinterpret_cast<BlockHeader*>(static_cast<uintptr_t>(next_addr));
    if ((next_blk->size_and_flags & kBlockAllocFlag) == 0) {
      uint32_t next_size = next_blk->size_and_flags & kBlockSizeMask;
      free_list_remove(next_addr, next_size);
      blk_size += next_size;
      blk->size_and_flags = blk_size;
      uint32_t after_addr = blk_addr + blk_size;
      if (after_addr < g_heap_end) {
        BlockHeader* after_blk = reinterpret_cast<BlockHeader*>(static_cast<uintptr_t>(after_addr));
        after_blk->prev_size = blk_size;
      } else {
        g_last_blk_size = blk_size;
      }
    }
  }

  // Coalesce with previous block if free.
  if (blk->prev_size > 0) {
    uint32_t prev_addr = blk_addr - blk->prev_size;
    BlockHeader* prev_blk = reinterpret_cast<BlockHeader*>(static_cast<uintptr_t>(prev_addr));
    if ((prev_blk->size_and_flags & kBlockAllocFlag) == 0) {
      uint32_t prev_size = prev_blk->size_and_flags & kBlockSizeMask;
      free_list_remove(prev_addr, prev_size);
      uint32_t merged_size = prev_size + blk_size;
      prev_blk->size_and_flags = merged_size;
      blk_addr = prev_addr;
      blk_size = merged_size;
      uint32_t after_addr = blk_addr + blk_size;
      if (after_addr < g_heap_end) {
        BlockHeader* after_blk = reinterpret_cast<BlockHeader*>(static_cast<uintptr_t>(after_addr));
        after_blk->prev_size = blk_size;
      } else {
        g_last_blk_size = blk_size;
      }
    }
  }

  free_list_insert(blk_addr, blk_size);
}

} // namespace

extern "C" {

void* malloc(size_t size) {
  return k_malloc(static_cast<uint32_t>(size));
}

void* calloc(size_t count, size_t size) {
  uint64_t total = static_cast<uint64_t>(count) * static_cast<uint64_t>(size);
  if (total > 0x7FFFFFF0ULL) return nullptr;
  void* ptr = k_malloc(static_cast<uint32_t>(total));
  if (ptr && total > 0) {
    memset(ptr, 0, static_cast<size_t>(total));
  }
  return ptr;
}

void* realloc(void* ptr, size_t size) {
  if (!ptr) return malloc(size);
  if (size == 0) {
    free(ptr);
    return nullptr;
  }
  uint32_t addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr));
  BlockHeader* blk = reinterpret_cast<BlockHeader*>(static_cast<uintptr_t>(addr - kBlockHdrBytes));
  uint32_t old_payload = (blk->size_and_flags & kBlockSizeMask) - kBlockHdrBytes;
  if (size <= old_payload) {
    blk->req_bytes = static_cast<uint32_t>(size);
    return ptr;
  }
  void* next = malloc(size);
  if (!next) return nullptr;
  uint32_t copy_bytes = blk->req_bytes < size ? blk->req_bytes : static_cast<uint32_t>(size);
  if (copy_bytes > 0) memcpy(next, ptr, copy_bytes);
  free(ptr);
  return next;
}

void free(void* ptr) {
  k_free(ptr);
}

} // extern "C"

void* operator new(std::size_t size) {
  void* ptr = k_malloc(static_cast<uint32_t>(size));
  if (!ptr) __builtin_trap();
  return ptr;
}
void* operator new[](std::size_t size) {
  void* ptr = k_malloc(static_cast<uint32_t>(size));
  if (!ptr) __builtin_trap();
  return ptr;
}
void operator delete(void* ptr) noexcept {
  k_free(ptr);
}
void operator delete[](void* ptr) noexcept {
  k_free(ptr);
}
void operator delete(void* ptr, std::size_t) noexcept {
  k_free(ptr);
}
void operator delete[](void* ptr, std::size_t) noexcept {
  k_free(ptr);
}

/* -------------------------------------------------------------------------- */
/* Unaltered Upstream Clipper2 Sources (Boost-1.0)                            */
/* -------------------------------------------------------------------------- */

#define CLIPPER2_HI_PRECISION 0
#include "vendor/clipper2/src/clipper.engine.cpp"
#include "vendor/clipper2/src/clipper.offset.cpp"
#include "vendor/clipper2/src/clipper.rectclip.cpp"

/* -------------------------------------------------------------------------- */
/* Packed C ABI Exports                                                       */
/* -------------------------------------------------------------------------- */

namespace {

using namespace Clipper2Lib;

// Result header layout (8 x int32 = 32 bytes, 8-byte aligned):
//   [0] pathCount
//   [1] totalPointCount
//   [2] coordsPtr (double[totalPointCount * 2])
//   [3] countsPtr (int32_t[pathCount])
//   [4] isHolePtr (uint8_t[pathCount] or 0)
//   [5] parentIdxPtr (int32_t[pathCount] or 0)
//   [6] succeeded (1 or 0)
//   [7] reserved (0)
constexpr uint32_t kResultHeaderBytes = 32u;

Paths64 readPathsFromWasm(uint32_t coordsPtr, uint32_t countsPtr, int32_t pathCount) {
  Paths64 out;
  if (pathCount <= 0 || coordsPtr == 0 || countsPtr == 0) return out;
  const double* coords = reinterpret_cast<const double*>(static_cast<uintptr_t>(coordsPtr));
  const int32_t* counts = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(countsPtr));
  out.reserve(static_cast<size_t>(pathCount));
  size_t cIdx = 0;
  for (int32_t i = 0; i < pathCount; ++i) {
    int32_t n = counts[i];
    Path64 path;
    if (n > 0) {
      path.reserve(static_cast<size_t>(n));
      for (int32_t k = 0; k < n; ++k) {
        int64_t x = static_cast<int64_t>(std::round(coords[cIdx++]));
        int64_t y = static_cast<int64_t>(std::round(coords[cIdx++]));
        path.emplace_back(x, y);
      }
    }
    out.emplace_back(std::move(path));
  }
  return out;
}

uint32_t packFlatPathsResult(const Paths64& paths, bool succeeded) {
  int32_t pathCount = static_cast<int32_t>(paths.size());
  size_t totalPoints = 0;
  for (const Path64& p : paths) {
    totalPoints += p.size();
  }
  uint64_t coordsBytes = static_cast<uint64_t>(totalPoints) * 2ULL * sizeof(double);
  uint64_t countsBytes = static_cast<uint64_t>(pathCount) * sizeof(int32_t);
  uint64_t totalBytes = kResultHeaderBytes + coordsBytes + countsBytes;
  if (totalBytes > 0x7FFFFFF0ULL) return 0;

  uint8_t* buf = static_cast<uint8_t*>(k_malloc(static_cast<uint32_t>(totalBytes)));
  if (!buf) return 0;

  uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(buf));
  uint32_t coordsAddr = totalPoints > 0 ? (baseAddr + kResultHeaderBytes) : 0u;
  uint32_t countsAddr = pathCount > 0 ? (baseAddr + kResultHeaderBytes + static_cast<uint32_t>(coordsBytes)) : 0u;

  double* outCoords = coordsAddr ? reinterpret_cast<double*>(static_cast<uintptr_t>(coordsAddr)) : nullptr;
  int32_t* outCounts = countsAddr ? reinterpret_cast<int32_t*>(static_cast<uintptr_t>(countsAddr)) : nullptr;

  size_t cIdx = 0;
  for (int32_t i = 0; i < pathCount; ++i) {
    const Path64& p = paths[static_cast<size_t>(i)];
    outCounts[i] = static_cast<int32_t>(p.size());
    for (const Point64& pt : p) {
      outCoords[cIdx++] = static_cast<double>(pt.x);
      outCoords[cIdx++] = static_cast<double>(pt.y);
    }
  }

  int32_t* hdr = reinterpret_cast<int32_t*>(buf);
  hdr[0] = pathCount;
  hdr[1] = static_cast<int32_t>(totalPoints);
  hdr[2] = static_cast<int32_t>(coordsAddr);
  hdr[3] = static_cast<int32_t>(countsAddr);
  hdr[4] = 0;
  hdr[5] = 0;
  hdr[6] = succeeded ? 1 : 0;
  hdr[7] = 0;
  return baseAddr;
}

struct FlattenedPolyNode {
  const Path64* path;
  uint8_t isHole;
  int32_t parentIdx;
};

void flattenPolyTree(const PolyPath64& node, int32_t parentIdx, std::vector<FlattenedPolyNode>& out) {
  for (size_t i = 0; i < node.Count(); ++i) {
    const PolyPath64* child = node.Child(i);
    if (!child) continue;
    int32_t myIdx = static_cast<int32_t>(out.size());
    out.push_back(FlattenedPolyNode{
      &child->Polygon(),
      static_cast<uint8_t>(child->IsHole() ? 1 : 0),
      parentIdx,
    });
    flattenPolyTree(*child, myIdx, out);
  }
}

uint32_t packPolyTreeResult(const PolyTree64& tree, bool succeeded) {
  std::vector<FlattenedPolyNode> nodes;
  flattenPolyTree(tree, -1, nodes);

  int32_t pathCount = static_cast<int32_t>(nodes.size());
  size_t totalPoints = 0;
  for (const FlattenedPolyNode& n : nodes) {
    totalPoints += n.path->size();
  }

  uint64_t coordsBytes = static_cast<uint64_t>(totalPoints) * 2ULL * sizeof(double);
  uint64_t countsBytes = static_cast<uint64_t>(pathCount) * sizeof(int32_t);
  uint64_t parentBytes = static_cast<uint64_t>(pathCount) * sizeof(int32_t);
  uint64_t isHoleBytes = static_cast<uint64_t>(pathCount) * sizeof(uint8_t);
  uint64_t totalBytes = kResultHeaderBytes + coordsBytes + countsBytes + parentBytes + isHoleBytes;
  if (totalBytes > 0x7FFFFFF0ULL) return 0;

  uint8_t* buf = static_cast<uint8_t*>(k_malloc(static_cast<uint32_t>(totalBytes)));
  if (!buf) return 0;

  uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(buf));
  uint32_t cursor = baseAddr + kResultHeaderBytes;
  uint32_t coordsAddr = totalPoints > 0 ? cursor : 0u;
  cursor += static_cast<uint32_t>(coordsBytes);
  uint32_t countsAddr = pathCount > 0 ? cursor : 0u;
  cursor += static_cast<uint32_t>(countsBytes);
  uint32_t parentAddr = pathCount > 0 ? cursor : 0u;
  cursor += static_cast<uint32_t>(parentBytes);
  uint32_t isHoleAddr = pathCount > 0 ? cursor : 0u;

  double* outCoords = coordsAddr ? reinterpret_cast<double*>(static_cast<uintptr_t>(coordsAddr)) : nullptr;
  int32_t* outCounts = countsAddr ? reinterpret_cast<int32_t*>(static_cast<uintptr_t>(countsAddr)) : nullptr;
  int32_t* outParents = parentAddr ? reinterpret_cast<int32_t*>(static_cast<uintptr_t>(parentAddr)) : nullptr;
  uint8_t* outIsHole = isHoleAddr ? reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(isHoleAddr)) : nullptr;

  size_t cIdx = 0;
  for (int32_t i = 0; i < pathCount; ++i) {
    const FlattenedPolyNode& n = nodes[static_cast<size_t>(i)];
    outCounts[i] = static_cast<int32_t>(n.path->size());
    outParents[i] = n.parentIdx;
    outIsHole[i] = n.isHole;
    for (const Point64& pt : *n.path) {
      outCoords[cIdx++] = static_cast<double>(pt.x);
      outCoords[cIdx++] = static_cast<double>(pt.y);
    }
  }

  int32_t* hdr = reinterpret_cast<int32_t*>(buf);
  hdr[0] = pathCount;
  hdr[1] = static_cast<int32_t>(totalPoints);
  hdr[2] = static_cast<int32_t>(coordsAddr);
  hdr[3] = static_cast<int32_t>(countsAddr);
  hdr[4] = static_cast<int32_t>(isHoleAddr);
  hdr[5] = static_cast<int32_t>(parentAddr);
  hdr[6] = succeeded ? 1 : 0;
  hdr[7] = 0;
  return baseAddr;
}

ClipType mapClipType(int32_t clipType) {
  switch (clipType) {
    case 0: return ClipType::Union;
    case 1: return ClipType::Intersection;
    case 2: return ClipType::Difference;
    case 3: return ClipType::Xor;
    default: return ClipType::NoClip;
  }
}

FillRule mapFillRule(int32_t fillRule) {
  switch (fillRule) {
    case 0: return FillRule::EvenOdd;
    case 1: return FillRule::NonZero;
    case 2: return FillRule::Positive;
    case 3: return FillRule::Negative;
    default: return FillRule::NonZero;
  }
}

JoinType mapJoinType(int32_t joinType) {
  switch (joinType) {
    case 0: return JoinType::Square;
    case 1: return JoinType::Round;
    case 2: return JoinType::Miter;
    default: return JoinType::Miter;
  }
}

EndType mapEndType(int32_t endType) {
  switch (endType) {
    case 0: return EndType::Square;
    case 1: return EndType::Round;
    case 2: return EndType::Butt;
    case 3: return EndType::Joined;
    case 4: return EndType::Polygon;
    default: return EndType::Polygon;
  }
}

} // namespace

extern "C" {

WASM_EXPORT("wasm_heap_base")
uint32_t wasm_heap_base() {
  heap_ensure_init();
  return g_heap_start;
}

WASM_EXPORT("wasm_allocated_bytes")
uint32_t wasm_allocated_bytes() {
  return g_allocated_bytes;
}

WASM_EXPORT("wasm_memory_bytes")
uint32_t wasm_memory_bytes() {
  return static_cast<uint32_t>(__builtin_wasm_memory_size(0)) * 65536u;
}

WASM_EXPORT("wasm_alloc")
uint32_t wasm_alloc(uint32_t bytes) {
  return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(k_malloc(bytes)));
}

WASM_EXPORT("wasm_free")
void wasm_free(uint32_t ptr) {
  k_free(reinterpret_cast<void*>(static_cast<uintptr_t>(ptr)));
}

WASM_EXPORT("wasm_clipper_free_result")
void wasm_clipper_free_result(uint32_t resultPtr) {
  k_free(reinterpret_cast<void*>(static_cast<uintptr_t>(resultPtr)));
}

WASM_EXPORT("wasm_clipper_boolean")
uint32_t wasm_clipper_boolean(
  uint32_t subjCoordsPtr,
  uint32_t subjCountsPtr,
  int32_t subjPathCount,
  uint32_t clipCoordsPtr,
  uint32_t clipCountsPtr,
  int32_t clipPathCount,
  int32_t clipType,
  int32_t fillRule,
  int32_t outPolyTree
) {
  Paths64 subj = readPathsFromWasm(subjCoordsPtr, subjCountsPtr, subjPathCount);
  Paths64 clip = readPathsFromWasm(clipCoordsPtr, clipCountsPtr, clipPathCount);

  Clipper64 clipper;
  clipper.PreserveCollinear(false);
  if (!subj.empty()) clipper.AddSubject(subj);
  if (!clip.empty()) clipper.AddClip(clip);

  ClipType ct = mapClipType(clipType);
  FillRule fr = mapFillRule(fillRule);

  if (outPolyTree != 0) {
    PolyTree64 tree;
    bool ok = clipper.Execute(ct, fr, tree);
    return packPolyTreeResult(tree, ok);
  }
  Paths64 sol;
  bool ok = clipper.Execute(ct, fr, sol);
  return packFlatPathsResult(sol, ok);
}

WASM_EXPORT("wasm_clipper_offset")
uint32_t wasm_clipper_offset(
  uint32_t coordsPtr,
  uint32_t countsPtr,
  int32_t pathCount,
  double delta,
  int32_t joinType,
  int32_t endType,
  double miterLimit,
  double arcTolerance
) {
  Paths64 paths = readPathsFromWasm(coordsPtr, countsPtr, pathCount);
  JoinType jt = mapJoinType(joinType);
  EndType et = mapEndType(endType);

  // Match Clipper1 ClipperOffset::FixOrientations(): when EndType::Polygon is
  // used and the lowest-Y path is wound negatively, reverse all closed paths
  // BEFORE offsetting rather than toggling ReverseSolution. That keeps
  // DoRound arc sweep direction, fractional-step placement, and polygon seam
  // identical to Clipper1.
  if (et == EndType::Polygon && !paths.empty()) {
    std::optional<size_t> lowestIdx;
    bool isNegArea = false;
    GetLowestClosedPathInfo(paths, lowestIdx, isNegArea);
    if (lowestIdx.has_value() && isNegArea) {
      for (Path64& p : paths) {
        std::reverse(p.begin(), p.end());
      }
    }
  }

  ClipperOffset offsetter(miterLimit > 0.0 ? miterLimit : 2.0, arcTolerance > 0.0 ? arcTolerance : 0.25, false, false);
  if (!paths.empty()) {
    offsetter.AddPaths(paths, jt, et);
  }

  Paths64 sol;
  offsetter.Execute(delta, sol);
  return packFlatPathsResult(sol, offsetter.ErrorCode() == 0);
}

WASM_EXPORT("wasm_clipper_point_in_polygon")
int32_t wasm_clipper_point_in_polygon(
  double x,
  double y,
  uint32_t coordsPtr,
  int32_t pointCount
) {
  if (pointCount < 3 || coordsPtr == 0) return 0;
  const double* coords = reinterpret_cast<const double*>(static_cast<uintptr_t>(coordsPtr));
  Path64 poly;
  poly.reserve(static_cast<size_t>(pointCount));
  for (int32_t i = 0; i < pointCount; ++i) {
    poly.emplace_back(
      static_cast<int64_t>(std::round(coords[i * 2])),
      static_cast<int64_t>(std::round(coords[i * 2 + 1]))
    );
  }
  Point64 pt(static_cast<int64_t>(std::round(x)), static_cast<int64_t>(std::round(y)));
  PointInPolygonResult res = PointInPolygon(pt, poly);
  switch (res) {
    case PointInPolygonResult::IsOutside: return 0;
    case PointInPolygonResult::IsOn: return -1;
    case PointInPolygonResult::IsInside: return 1;
  }
  return 0;
}

WASM_EXPORT("wasm_clipper_area")
double wasm_clipper_area(
  uint32_t coordsPtr,
  int32_t pointCount
) {
  if (pointCount < 3 || coordsPtr == 0) return 0.0;
  const double* coords = reinterpret_cast<const double*>(static_cast<uintptr_t>(coordsPtr));
  Path64 poly;
  poly.reserve(static_cast<size_t>(pointCount));
  for (int32_t i = 0; i < pointCount; ++i) {
    poly.emplace_back(
      static_cast<int64_t>(std::round(coords[i * 2])),
      static_cast<int64_t>(std::round(coords[i * 2 + 1]))
    );
  }
  return Area(poly);
}

} // extern "C"
