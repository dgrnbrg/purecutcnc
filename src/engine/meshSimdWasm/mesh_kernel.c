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
 * Zero-libc, dual-target WebAssembly SIMD128 / Relaxed-SIMD mesh kernel for
 * PureCutCNC:
 *   1. Resident SoA triangle mesh storage with explicit alloc/free & exact
 *      byte accounting for workerGeometryCache 128 MiB LRU eviction.
 *   2. Single-sweep multi-Z mesh slicing (`wasm_slice_mesh_batch`) with
 *      binary search over sorted Z levels and #689 bidirectional linear-time
 *      O(E) chain stitching.
 *   3. 4-wide SIMD ExactCutterSupport (`wasm_support_query_batch`) over
 *      triMaxZ-descending TriBlock4 spatial buckets with -Infinity remainder
 *      padding for ball, flat, V-bit, and tapered-ball endmills.
 */

#include <stdint.h>
#include <stddef.h>
#include <wasm_simd128.h>

#define WASM_EXPORT(name) __attribute__((export_name(name)))

#define K_POS_INF (__builtin_inff())
#define K_NEG_INF (-__builtin_inff())
#define K_D_POS_INF (__builtin_inf())
#define K_D_NEG_INF (-__builtin_inf())

/* -------------------------------------------------------------------------- */
/* Freestanding intrinsics (no libc)                                          */
/* -------------------------------------------------------------------------- */

void *memcpy(void *dst, const void *src, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  for (size_t i = 0; i < n; i++) {
    d[i] = s[i];
  }
  return dst;
}

void *memmove(void *dst, const void *src, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  if (d == s || n == 0) return dst;
  if (d < s) {
    for (size_t i = 0; i < n; i++) d[i] = s[i];
  } else {
    for (size_t i = n; i > 0; i--) d[i - 1] = s[i - 1];
  }
  return dst;
}

void *memset(void *dst, int c, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  uint8_t v = (uint8_t)c;
  for (size_t i = 0; i < n; i++) {
    d[i] = v;
  }
  return dst;
}

static inline double k_fabs(double x) { return __builtin_fabs(x); }
static inline float k_fabsf(float x) { return __builtin_fabsf(x); }
static inline double k_sqrt(double x) { return __builtin_sqrt(x); }
static inline double k_floor(double x) { return __builtin_floor(x); }
static inline double k_ceil(double x) { return __builtin_ceil(x); }

static inline double k_min(double a, double b) { return a < b ? a : b; }
static inline double k_max(double a, double b) { return a > b ? a : b; }
static inline float k_minf(float a, float b) { return a < b ? a : b; }
static inline float k_maxf(float a, float b) { return a > b ? a : b; }

static inline double k_hypot2(double a, double b) {
  double ax = k_fabs(a);
  double ay = k_fabs(b);
  if (ax < ay) {
    double t = ax;
    ax = ay;
    ay = t;
  }
  if (ax == 0.0) return 0.0;
  double r = ay / ax;
  return ax * k_sqrt(1.0 + r * r);
}

static inline double k_hypot3(double a, double b, double c) {
  double ax = k_fabs(a);
  double ay = k_fabs(b);
  double az = k_fabs(c);
  double m = k_max(ax, k_max(ay, az));
  if (m == 0.0) return 0.0;
  double x = ax / m;
  double y = ay / m;
  double z = az / m;
  return m * k_sqrt(x * x + y * y + z * z);
}

static inline double k_hypot2_fast(double a, double b) {
  double ax = k_fabs(a);
  double ay = k_fabs(b);
  double maxv = ax > ay ? ax : ay;
  if ((maxv > 1e-100 && maxv < 1e100) || maxv == 0.0) {
    return k_sqrt(a * a + b * b);
  }
  return k_hypot2(a, b);
}

static inline double k_hypot3_fast(double a, double b, double c) {
  double ax = k_fabs(a);
  double ay = k_fabs(b);
  double az = k_fabs(c);
  double maxv = k_max(ax, k_max(ay, az));
  if ((maxv > 1e-100 && maxv < 1e100) || maxv == 0.0) {
    return k_sqrt(a * a + b * b + c * c);
  }
  return k_hypot3(a, b, c);
}

static inline int32_t k_isfinite(double x) {
  return (x == x) && (x != K_D_POS_INF) && (x != K_D_NEG_INF);
}

/* -------------------------------------------------------------------------- */
/* Coalescing 16-byte-aligned block allocator rooted at __heap_base           */
/* -------------------------------------------------------------------------- */

extern unsigned char __heap_base;

#define BLOCK_ALLOC_FLAG 1u
#define BLOCK_SIZE_MASK (~15u)
#define BLOCK_HDR_BYTES 16u

typedef struct {
  uint32_t size_and_flags; /* 16-byte aligned size | BLOCK_ALLOC_FLAG */
  uint32_t prev_size;      /* size of physically previous block, 0 if first */
  uint32_t req_bytes;      /* exact user byte request for diagnostics */
  uint32_t magic;
} BlockHeader;

#define BLOCK_MAGIC 0x4D534842u

static uint32_t g_heap_start = 0;
static uint32_t g_heap_end = 0;
static uint32_t g_allocated_bytes = 0;
static uint32_t g_active_handles = 0;

static inline uint32_t align16(uint32_t v) {
  return (v + 15u) & ~15u;
}

static void heap_ensure_init(void) {
  if (g_heap_start == 0) {
    uint32_t base = align16((uint32_t)(uintptr_t)&__heap_base);
    g_heap_start = base;
    g_heap_end = base;
  }
}

static int grow_memory_to(uint32_t target_end) {
  uint64_t cur_bytes = (uint64_t)__builtin_wasm_memory_size(0) * 65536ULL;
  if ((uint64_t)target_end <= cur_bytes) return 1;
  uint64_t diff = (uint64_t)target_end - cur_bytes;
  uint64_t pages = (diff + 65535ULL) / 65536ULL;
  if (pages > 65535ULL) return 0;
  if (__builtin_wasm_memory_grow(0, (int32_t)pages) < 0) {
    return 0;
  }
  return 1;
}

static void *k_malloc(uint32_t bytes, uint32_t *out_block_bytes) {
  if ((uint64_t)bytes > 0x7FFFFFF0ULL) return (void *)0;
  heap_ensure_init();
  uint64_t payload64 = ((uint64_t)(bytes == 0u ? 16u : bytes) + 15ULL) & ~15ULL;
  uint64_t needed64 = (uint64_t)BLOCK_HDR_BYTES + payload64;
  if (needed64 > 0x7FFFFFF0ULL) return (void *)0;
  uint32_t needed = (uint32_t)needed64;

  /* Scan for first-fit free block, splitting if remainder >= 32 bytes. */
  uint32_t cursor = g_heap_start;
  uint32_t prev_sz = 0;
  while (cursor < g_heap_end) {
    BlockHeader *blk = (BlockHeader *)(uintptr_t)cursor;
    uint32_t blk_size = blk->size_and_flags & BLOCK_SIZE_MASK;
    uint32_t is_alloc = blk->size_and_flags & BLOCK_ALLOC_FLAG;
    if (blk_size == 0) break;
    if (!is_alloc && blk_size >= needed) {
      uint32_t rem = blk_size - needed;
      if (rem >= 32u) {
        blk->size_and_flags = needed | BLOCK_ALLOC_FLAG;
        blk->req_bytes = bytes;
        BlockHeader *split = (BlockHeader *)(uintptr_t)(cursor + needed);
        split->size_and_flags = rem;
        split->prev_size = needed;
        split->req_bytes = 0;
        split->magic = BLOCK_MAGIC;
        uint32_t after = cursor + needed + rem;
        if (after < g_heap_end) {
          BlockHeader *next_blk = (BlockHeader *)(uintptr_t)after;
          next_blk->prev_size = rem;
        }
        g_allocated_bytes += needed;
        if (out_block_bytes) *out_block_bytes = needed;
      } else {
        blk->size_and_flags = blk_size | BLOCK_ALLOC_FLAG;
        blk->req_bytes = bytes;
        g_allocated_bytes += blk_size;
        if (out_block_bytes) *out_block_bytes = blk_size;
      }
      return (void *)(uintptr_t)(cursor + BLOCK_HDR_BYTES);
    }
    prev_sz = blk_size;
    cursor += blk_size;
  }

  /* Extend heap at g_heap_end. If last block is free, coalesce with new tail. */
  if (prev_sz > 0) {
    uint32_t last_addr = g_heap_end - prev_sz;
    BlockHeader *last = (BlockHeader *)(uintptr_t)last_addr;
    if ((last->size_and_flags & BLOCK_ALLOC_FLAG) == 0) {
      uint32_t extra = needed - prev_sz;
      if ((uint64_t)extra > 0x7FFFFFF0ULL - (uint64_t)g_heap_end) return (void *)0;
      uint32_t new_end = g_heap_end + extra;
      if (new_end < g_heap_end || !grow_memory_to(new_end)) return (void *)0;
      g_heap_end = new_end;
      last->size_and_flags = needed | BLOCK_ALLOC_FLAG;
      last->req_bytes = bytes;
      g_allocated_bytes += needed;
      if (out_block_bytes) *out_block_bytes = needed;
      return (void *)(uintptr_t)(last_addr + BLOCK_HDR_BYTES);
    }
  }

  if ((uint64_t)needed > 0x7FFFFFF0ULL - (uint64_t)g_heap_end) return (void *)0;
  uint32_t new_end = g_heap_end + needed;
  if (new_end < g_heap_end || !grow_memory_to(new_end)) {
    return (void *)0;
  }
  BlockHeader *fresh = (BlockHeader *)(uintptr_t)g_heap_end;
  fresh->size_and_flags = needed | BLOCK_ALLOC_FLAG;
  fresh->prev_size = prev_sz;
  fresh->req_bytes = bytes;
  fresh->magic = BLOCK_MAGIC;
  uint32_t ptr_addr = g_heap_end + BLOCK_HDR_BYTES;
  g_heap_end = new_end;
  g_allocated_bytes += needed;
  if (out_block_bytes) *out_block_bytes = needed;
  return (void *)(uintptr_t)ptr_addr;
}

static void k_free(void *ptr) {
  if (!ptr) return;
  uint32_t addr = (uint32_t)(uintptr_t)ptr;
  if (addr < g_heap_start + BLOCK_HDR_BYTES || addr >= g_heap_end) return;
  uint32_t blk_addr = addr - BLOCK_HDR_BYTES;
  BlockHeader *blk = (BlockHeader *)(uintptr_t)blk_addr;
  if (blk->magic != BLOCK_MAGIC) return;
  if ((blk->size_and_flags & BLOCK_ALLOC_FLAG) == 0) return;

  uint32_t blk_size = blk->size_and_flags & BLOCK_SIZE_MASK;
  blk->size_and_flags = blk_size;
  blk->req_bytes = 0;
  if (g_allocated_bytes >= blk_size) {
    g_allocated_bytes -= blk_size;
  } else {
    g_allocated_bytes = 0;
  }

  /* Coalesce with physically next block if free */
  uint32_t next_addr = blk_addr + blk_size;
  if (next_addr < g_heap_end) {
    BlockHeader *next = (BlockHeader *)(uintptr_t)next_addr;
    if ((next->size_and_flags & BLOCK_ALLOC_FLAG) == 0) {
      uint32_t next_size = next->size_and_flags & BLOCK_SIZE_MASK;
      blk_size += next_size;
      blk->size_and_flags = blk_size;
      next->magic = 0;
      uint32_t after = blk_addr + blk_size;
      if (after < g_heap_end) {
        ((BlockHeader *)(uintptr_t)after)->prev_size = blk_size;
      }
    }
  }

  /* Coalesce with physically previous block if free */
  if (blk->prev_size > 0 && blk_addr >= g_heap_start + blk->prev_size) {
    uint32_t prev_addr = blk_addr - blk->prev_size;
    BlockHeader *prev = (BlockHeader *)(uintptr_t)prev_addr;
    if ((prev->size_and_flags & BLOCK_ALLOC_FLAG) == 0) {
      uint32_t prev_size = prev->size_and_flags & BLOCK_SIZE_MASK;
      uint32_t merged = prev_size + blk_size;
      prev->size_and_flags = merged;
      blk->magic = 0;
      uint32_t after = prev_addr + merged;
      if (after < g_heap_end) {
        ((BlockHeader *)(uintptr_t)after)->prev_size = merged;
      }
      blk_addr = prev_addr;
      blk_size = merged;
    }
  }

  /* Reclaim trailing free block into heap tail */
  if (blk_addr + blk_size == g_heap_end) {
    ((BlockHeader *)(uintptr_t)blk_addr)->magic = 0;
    g_heap_end = blk_addr;
  }
}

WASM_EXPORT("wasm_heap_base")
int32_t wasm_heap_base(void) {
  heap_ensure_init();
  return (int32_t)g_heap_start;
}

WASM_EXPORT("wasm_allocated_bytes")
int32_t wasm_allocated_bytes(void) {
  return (int32_t)g_allocated_bytes;
}

WASM_EXPORT("wasm_active_handles")
int32_t wasm_active_handles(void) {
  return (int32_t)g_active_handles;
}

WASM_EXPORT("wasm_memory_bytes")
int32_t wasm_memory_bytes(void) {
  return (int32_t)((uint32_t)__builtin_wasm_memory_size(0) * 65536u);
}

WASM_EXPORT("wasm_alloc")
int32_t wasm_alloc(int32_t bytes) {
  if (bytes < 0) return 0;
  void *p = k_malloc((uint32_t)bytes, (uint32_t *)0);
  return (int32_t)(uintptr_t)p;
}

WASM_EXPORT("wasm_free")
void wasm_free(int32_t ptr) {
  if (ptr == 0) return;
  k_free((void *)(uintptr_t)(uint32_t)ptr);
}

/* -------------------------------------------------------------------------- */
/* SIMD helpers (abstracting Relaxed-SIMD vs IEEE-754 SIMD128)                */
/* -------------------------------------------------------------------------- */

static inline v128_t simd_f32x4_madd(v128_t a, v128_t b, v128_t c) {
#ifdef __wasm_relaxed_simd__
  return wasm_f32x4_relaxed_madd(a, b, c);
#else
  return wasm_f32x4_add(wasm_f32x4_mul(a, b), c);
#endif
}

static inline v128_t simd_f32x4_nmadd(v128_t a, v128_t b, v128_t c) {
#ifdef __wasm_relaxed_simd__
  return wasm_f32x4_relaxed_nmadd(a, b, c);
#else
  return wasm_f32x4_sub(c, wasm_f32x4_mul(a, b));
#endif
}

static inline v128_t simd_f32x4_min(v128_t a, v128_t b) {
#ifdef __wasm_relaxed_simd__
  return wasm_f32x4_relaxed_min(a, b);
#else
  return wasm_f32x4_min(a, b);
#endif
}

static inline v128_t simd_f32x4_max(v128_t a, v128_t b) {
#ifdef __wasm_relaxed_simd__
  return wasm_f32x4_relaxed_max(a, b);
#else
  return wasm_f32x4_max(a, b);
#endif
}

static inline v128_t simd_laneselect(v128_t a, v128_t b, v128_t mask) {
#ifdef __wasm_relaxed_simd__
  return wasm_i32x4_relaxed_laneselect(a, b, mask);
#else
  return wasm_v128_bitselect(a, b, mask);
#endif
}

WASM_EXPORT("wasm_is_relaxed_simd")
int32_t wasm_is_relaxed_simd(void) {
#ifdef __wasm_relaxed_simd__
  return 1;
#else
  return 0;
#endif
}

/* -------------------------------------------------------------------------- */
/* Resident SoA Mesh Handle & 4-Wide Support Bucket Index                     */
/* -------------------------------------------------------------------------- */

typedef struct __attribute__((aligned(16))) {
  float min_x[4], min_y[4], max_x[4], max_y[4];
  float tri_max_z[4];
  int32_t tri_id[4];
} TriBlock4;

typedef struct {
  uint32_t tri_count;
  uint32_t padded_tri_count;
  float mesh_min_x, mesh_max_x;
  float mesh_min_y, mesh_max_y;
  float mesh_min_z, mesh_max_z;
  /* Contiguous SoA slab: 11 * padded_tri_count floats */
  float *soa_slab;
  float *ax, *ay, *az;
  float *bx, *by, *bz;
  float *cx, *cy, *cz;
  float *tri_min_z, *tri_max_z;

  /* Optional spatial bucket index for ExactCutterSupport */
  int32_t has_support;
  double bucket_radius;
  double bucket_size;
  int32_t bucket_cols;
  int32_t bucket_rows;
  int32_t *bucket_block_start; /* (cols * rows + 1) ints */
  float *bucket_top_z;         /* (cols * rows) floats */
  TriBlock4 *blocks;
  TriBlock4 *wide_blocks;
  uint32_t wide_block_count;
  int32_t *seen;
  int32_t query_id;
  uint32_t total_blocks;

  /* Exact WASM heap bytes owned by this handle (block headers included) */
  uint32_t self_bytes;
  uint32_t soa_bytes;
  uint32_t support_buf_bytes;
  uint32_t total_bytes;
} MeshHandle;

static void update_handle_total_bytes(MeshHandle *h) {
  h->total_bytes = h->self_bytes + h->soa_bytes + h->support_buf_bytes;
}

static void free_support_buffers(MeshHandle *h) {
  if (!h->has_support) return;
  k_free(h->bucket_block_start);
  k_free(h->bucket_top_z);
  k_free(h->blocks);
  k_free(h->wide_blocks);
  k_free(h->seen);
  h->bucket_block_start = (int32_t *)0;
  h->bucket_top_z = (float *)0;
  h->blocks = (TriBlock4 *)0;
  h->wide_blocks = (TriBlock4 *)0;
  h->wide_block_count = 0u;
  h->seen = (int32_t *)0;
  h->has_support = 0;
  h->support_buf_bytes = 0;
  update_handle_total_bytes(h);
}

WASM_EXPORT("wasm_mesh_create")
int32_t wasm_mesh_create(
  int32_t positions_ptr,
  int32_t vertex_float_count,
  int32_t index_ptr,
  int32_t tri_count_in
) {
  if (tri_count_in < 0 || vertex_float_count < 0) return 0;
  uint64_t tri_count64 = (uint64_t)(uint32_t)tri_count_in;
  uint64_t padded64 = (tri_count64 + 3ULL) & ~3ULL;
  if (padded64 == 0ULL) padded64 = 4ULL;
  uint64_t slab_bytes64 = 11ULL * padded64 * (uint64_t)sizeof(float);
  if (slab_bytes64 > 0x7FFFFFF0ULL) return 0;
  uint32_t tri_count = (uint32_t)tri_count64;
  uint32_t padded = (uint32_t)padded64;

  uint32_t self_bytes = 0;
  MeshHandle *h = (MeshHandle *)k_malloc((uint32_t)sizeof(MeshHandle), &self_bytes);
  if (!h) return 0;
  memset(h, 0, sizeof(MeshHandle));
  h->self_bytes = self_bytes;
  h->tri_count = tri_count;
  h->padded_tri_count = padded;

  uint32_t soa_bytes = 0;
  float *slab = (float *)k_malloc((uint32_t)slab_bytes64, &soa_bytes);
  if (!slab) {
    k_free(h);
    return 0;
  }
  h->soa_slab = slab;
  h->soa_bytes = soa_bytes;
  h->ax = slab + 0u * padded;
  h->ay = slab + 1u * padded;
  h->az = slab + 2u * padded;
  h->bx = slab + 3u * padded;
  h->by = slab + 4u * padded;
  h->bz = slab + 5u * padded;
  h->cx = slab + 6u * padded;
  h->cy = slab + 7u * padded;
  h->cz = slab + 8u * padded;
  h->tri_min_z = slab + 9u * padded;
  h->tri_max_z = slab + 10u * padded;

  const float *pos = (const float *)(uintptr_t)(uint32_t)positions_ptr;
  const uint32_t *idx = (const uint32_t *)(uintptr_t)(uint32_t)index_ptr;

  float mn_x = K_POS_INF, mx_x = K_NEG_INF;
  float mn_y = K_POS_INF, mx_y = K_NEG_INF;
  float mn_z = K_POS_INF, mx_z = K_NEG_INF;
  for (int32_t i = 0; i + 2 < vertex_float_count; i += 3) {
    float x = pos[i];
    float y = pos[i + 1];
    if (x < mn_x) mn_x = x;
    if (x > mx_x) mx_x = x;
    if (y < mn_y) mn_y = y;
    if (y > mx_y) mx_y = y;
  }

  for (uint32_t t = 0; t < tri_count; t++) {
    uint32_t a = idx[t * 3u] * 3u;
    uint32_t b = idx[t * 3u + 1u] * 3u;
    uint32_t c = idx[t * 3u + 2u] * 3u;
    float ax = pos[a], ay = pos[a + 1u], az = pos[a + 2u];
    float bx = pos[b], by = pos[b + 1u], bz = pos[b + 2u];
    float cx = pos[c], cy = pos[c + 1u], cz = pos[c + 2u];
    h->ax[t] = ax; h->ay[t] = ay; h->az[t] = az;
    h->bx[t] = bx; h->by[t] = by; h->bz[t] = bz;
    h->cx[t] = cx; h->cy[t] = cy; h->cz[t] = cz;
    float tmin = k_minf(az, k_minf(bz, cz));
    float tmax = k_maxf(az, k_maxf(bz, cz));
    h->tri_min_z[t] = tmin;
    h->tri_max_z[t] = tmax;
    if (tmin < mn_z) mn_z = tmin;
    if (tmax > mx_z) mx_z = tmax;
  }

  for (uint32_t t = tri_count; t < padded; t++) {
    h->ax[t] = 0.0f; h->ay[t] = 0.0f; h->az[t] = K_NEG_INF;
    h->bx[t] = 0.0f; h->by[t] = 0.0f; h->bz[t] = K_NEG_INF;
    h->cx[t] = 0.0f; h->cy[t] = 0.0f; h->cz[t] = K_NEG_INF;
    h->tri_min_z[t] = K_POS_INF;
    h->tri_max_z[t] = K_NEG_INF;
  }

  h->mesh_min_x = mn_x;
  h->mesh_max_x = mx_x;
  h->mesh_min_y = mn_y;
  h->mesh_max_y = mx_y;
  h->mesh_min_z = mn_z;
  h->mesh_max_z = mx_z;

  update_handle_total_bytes(h);
  g_active_handles += 1u;
  return (int32_t)(uintptr_t)h;
}

WASM_EXPORT("wasm_mesh_free")
void wasm_mesh_free(int32_t handle_ptr) {
  if (handle_ptr == 0) return;
  MeshHandle *h = (MeshHandle *)(uintptr_t)(uint32_t)handle_ptr;
  free_support_buffers(h);
  k_free(h->soa_slab);
  k_free(h);
  if (g_active_handles > 0u) g_active_handles -= 1u;
}

WASM_EXPORT("wasm_mesh_byte_size")
int32_t wasm_mesh_byte_size(int32_t handle_ptr) {
  if (handle_ptr == 0) return 0;
  MeshHandle *h = (MeshHandle *)(uintptr_t)(uint32_t)handle_ptr;
  return (int32_t)h->total_bytes;
}

/* -------------------------------------------------------------------------- */
/* Build 4-Wide Spatial Buckets Sorted Descending by triMaxZ                  */
/* -------------------------------------------------------------------------- */

static void sort_triangles_desc_by_max_z(
  int32_t *order,
  const float *tri_max_z,
  uint32_t n
) {
  /* Build min-heap in order[] so popping places highest at the start via heapsort.
     Wait: max-heap on (low tri_max_z, high index) puts smallest tri_max_z at the end,
     giving descending order by tri_max_z with ascending index tie-break. */
  if (n == 0u) return;
  for (uint32_t i = 0; i < n; i++) order[i] = (int32_t)i;
  if (n == 1u) return;

  #define CMP_WORSE(ia, ib) ( \
    (tri_max_z[ia] > tri_max_z[ib]) ? -1 : \
    (tri_max_z[ia] < tri_max_z[ib]) ? 1 : \
    ((ia) < (ib) ? -1 : ((ia) > (ib) ? 1 : 0)) \
  )

  /* Build heap where "greater" (to move down to end) means lower tri_max_z or higher index */
  for (int32_t start = (int32_t)(n / 2u) - 1; start >= 0; start--) {
    uint32_t root = (uint32_t)start;
    while (root * 2u + 1u < n) {
      uint32_t child = root * 2u + 1u;
      if (child + 1u < n && CMP_WORSE(order[child], order[child + 1u]) < 0) {
        child += 1u;
      }
      if (CMP_WORSE(order[root], order[child]) < 0) {
        int32_t tmp = order[root];
        order[root] = order[child];
        order[child] = tmp;
        root = child;
      } else {
        break;
      }
    }
  }

  for (uint32_t end = n - 1u; end > 0u; end--) {
    int32_t tmp = order[0];
    order[0] = order[end];
    order[end] = tmp;
    uint32_t root = 0u;
    while (root * 2u + 1u < end) {
      uint32_t child = root * 2u + 1u;
      if (child + 1u < end && CMP_WORSE(order[child], order[child + 1u]) < 0) {
        child += 1u;
      }
      if (CMP_WORSE(order[root], order[child]) < 0) {
        int32_t t2 = order[root];
        order[root] = order[child];
        order[child] = t2;
        root = child;
      } else {
        break;
      }
    }
  }
  #undef CMP_WORSE
}

WASM_EXPORT("wasm_mesh_build_support")
int32_t wasm_mesh_build_support(int32_t handle_ptr, double radius_in) {
  if (handle_ptr == 0 || !(radius_in > 0.0)) return 0;
  MeshHandle *h = (MeshHandle *)(uintptr_t)(uint32_t)handle_ptr;
  if (h->has_support && k_fabs(h->bucket_radius - radius_in) <= 1e-12) {
    return 1;
  }
  free_support_buffers(h);

  uint32_t T = h->tri_count;
  double minX = (double)h->mesh_min_x;
  double maxX = (double)h->mesh_max_x;
  double minY = (double)h->mesh_min_y;
  double maxY = (double)h->mesh_max_y;
  if (!(maxX >= minX && maxY >= minY) || T == 0u) {
    /* Empty mesh: 1 empty bucket */
    uint32_t b1 = 0, b2 = 0, b3 = 0, b4 = 0;
    h->bucket_cols = 1;
    h->bucket_rows = 1;
    h->bucket_radius = radius_in;
    h->bucket_size = radius_in;
    h->bucket_block_start = (int32_t *)k_malloc(8u, &b1);
    h->bucket_top_z = (float *)k_malloc(4u, &b2);
    h->blocks = (TriBlock4 *)k_malloc((uint32_t)sizeof(TriBlock4), &b3);
    h->seen = (int32_t *)k_malloc(4u, &b4);
    if (!h->bucket_block_start || !h->bucket_top_z || !h->blocks || !h->seen) {
      k_free(h->bucket_block_start);
      k_free(h->bucket_top_z);
      k_free(h->blocks);
      k_free(h->seen);
      return 0;
    }
    h->bucket_block_start[0] = 0;
    h->bucket_block_start[1] = 0;
    h->bucket_top_z[0] = K_NEG_INF;
    h->seen[0] = -1;
    h->has_support = 1;
    h->support_buf_bytes = b1 + b2 + b3 + b4;
    update_handle_total_bytes(h);
    return 1;
  }

  double maxSpan = k_max(maxX - minX, maxY - minY);
  double bucket = (T > 1000u && maxSpan > 0.0)
    ? k_max(radius_in / 8.0, k_min(radius_in, maxSpan / 256.0))
    : radius_in;
  double cols_d = k_max(1.0, k_ceil((maxX - minX) / bucket) + 1.0);
  double rows_d = k_max(1.0, k_ceil((maxY - minY) / bucket) + 1.0);
  if (!k_isfinite(cols_d) || !k_isfinite(rows_d) || cols_d > 2147483647.0 || rows_d > 2147483647.0) {
    return 0;
  }
  int32_t cols = (int32_t)cols_d;
  int32_t rows = (int32_t)rows_d;
  uint64_t cell_count64 = (uint64_t)(uint32_t)cols * (uint64_t)(uint32_t)rows;
  uint64_t t64 = (uint64_t)T;
  if (
    (cell_count64 + 1ULL) * 4ULL > 0x7FFFFFF0ULL
    || t64 * 16ULL > 0x7FFFFFF0ULL
  ) {
    return 0;
  }
  uint32_t cell_count = (uint32_t)cell_count64;

  int32_t *counts = (int32_t *)k_malloc((cell_count + 1u) * 4u, (uint32_t *)0);
  int32_t *spans = (int32_t *)k_malloc(T * 4u * 4u, (uint32_t *)0);
  float *tri_bbox = (float *)k_malloc(T * 4u * 4u, (uint32_t *)0);
  int32_t *order = (int32_t *)k_malloc(T * 4u, (uint32_t *)0);
  if (!counts || !spans || !tri_bbox || !order) {
    k_free(counts);
    k_free(spans);
    k_free(tri_bbox);
    k_free(order);
    return 0;
  }
  memset(counts, 0, (cell_count + 1u) * 4u);

  uint32_t wide_count = 0u;
  for (uint32_t t = 0; t < T; t++) {
    float x0 = k_minf(h->ax[t], k_minf(h->bx[t], h->cx[t]));
    float x1 = k_maxf(h->ax[t], k_maxf(h->bx[t], h->cx[t]));
    float y0 = k_minf(h->ay[t], k_minf(h->by[t], h->cy[t]));
    float y1 = k_maxf(h->ay[t], k_maxf(h->by[t], h->cy[t]));
    tri_bbox[t * 4u + 0u] = x0;
    tri_bbox[t * 4u + 1u] = y0;
    tri_bbox[t * 4u + 2u] = x1;
    tri_bbox[t * 4u + 3u] = y1;
    int32_t c0 = (int32_t)k_floor(((double)x0 - minX) / bucket);
    int32_t c1 = (int32_t)k_floor(((double)x1 - minX) / bucket);
    int32_t r0 = (int32_t)k_floor(((double)y0 - minY) / bucket);
    int32_t r1 = (int32_t)k_floor(((double)y1 - minY) / bucket);
    if (c0 < 0) c0 = 0;
    if (r0 < 0) r0 = 0;
    if (c1 >= cols) c1 = cols - 1;
    if (r1 >= rows) r1 = rows - 1;
    uint64_t span_cells = (uint64_t)(c1 - c0 + 1) * (uint64_t)(r1 - r0 + 1);
    if (span_cells > 64ULL) {
      spans[t * 4u + 0u] = -1;
      spans[t * 4u + 1u] = c1;
      spans[t * 4u + 2u] = r0;
      spans[t * 4u + 3u] = r1;
      wide_count += 1u;
      continue;
    }
    spans[t * 4u + 0u] = c0;
    spans[t * 4u + 1u] = c1;
    spans[t * 4u + 2u] = r0;
    spans[t * 4u + 3u] = r1;
    for (int32_t r = r0; r <= r1; r++) {
      for (int32_t c = c0; c <= c1; c++) {
        counts[(uint32_t)(r * cols + c) + 1u] += 1;
      }
    }
  }

  /* Compute TriBlock4 counts per cell */
  uint32_t b_block_bytes = 0;
  int32_t *block_start = (int32_t *)k_malloc((cell_count + 1u) * 4u, &b_block_bytes);
  uint32_t b_top_bytes = 0;
  float *bucket_top_z = (float *)k_malloc(cell_count * 4u, &b_top_bytes);
  int32_t *cell_fill = (int32_t *)k_malloc(cell_count * 4u, (uint32_t *)0);
  if (!block_start || !bucket_top_z || !cell_fill) {
    k_free(block_start);
    k_free(bucket_top_z);
    k_free(cell_fill);
    k_free(counts);
    k_free(spans);
    k_free(tri_bbox);
    k_free(order);
    return 0;
  }

  uint64_t block_acc = 0ULL;
  block_start[0] = 0;
  for (uint32_t cell = 0; cell < cell_count; cell++) {
    int32_t cnt = counts[cell + 1u];
    int32_t nblk = (cnt + 3) >> 2;
    block_acc += (uint64_t)(uint32_t)nblk;
    if (block_acc * (uint64_t)sizeof(TriBlock4) > 0x7FFFFFF0ULL) {
      k_free(block_start);
      k_free(bucket_top_z);
      k_free(cell_fill);
      k_free(counts);
      k_free(spans);
      k_free(tri_bbox);
      k_free(order);
      return 0;
    }
    block_start[cell + 1u] = (int32_t)block_acc;
    bucket_top_z[cell] = K_NEG_INF;
    cell_fill[cell] = 0;
  }
  uint32_t total_blocks = (uint32_t)block_acc;
  uint32_t alloc_blocks = total_blocks == 0u ? 1u : total_blocks;
  uint64_t wide_block_count64 = ((uint64_t)wide_count + 3ULL) >> 2;
  uint64_t alloc_wide64 = wide_block_count64 == 0ULL ? 1ULL : wide_block_count64;
  if (
    (uint64_t)alloc_blocks * (uint64_t)sizeof(TriBlock4) > 0x7FFFFFF0ULL
    || alloc_wide64 * (uint64_t)sizeof(TriBlock4) > 0x7FFFFFF0ULL
  ) {
    k_free(block_start);
    k_free(bucket_top_z);
    k_free(cell_fill);
    k_free(counts);
    k_free(spans);
    k_free(tri_bbox);
    k_free(order);
    return 0;
  }
  uint32_t wide_block_count = (uint32_t)wide_block_count64;
  uint32_t alloc_wide_blocks = (uint32_t)alloc_wide64;

  uint32_t b_blocks_bytes = 0;
  TriBlock4 *blocks = (TriBlock4 *)k_malloc(alloc_blocks * (uint32_t)sizeof(TriBlock4), &b_blocks_bytes);
  uint32_t b_wide_bytes = 0;
  TriBlock4 *wide_blocks = (TriBlock4 *)k_malloc(alloc_wide_blocks * (uint32_t)sizeof(TriBlock4), &b_wide_bytes);
  uint32_t b_seen_bytes = 0;
  int32_t *seen = (int32_t *)k_malloc(T * 4u, &b_seen_bytes);
  if (!blocks || !wide_blocks || !seen) {
    k_free(blocks);
    k_free(wide_blocks);
    k_free(seen);
    k_free(block_start);
    k_free(bucket_top_z);
    k_free(cell_fill);
    k_free(counts);
    k_free(spans);
    k_free(tri_bbox);
    k_free(order);
    return 0;
  }

  for (uint32_t b = 0; b < alloc_blocks; b++) {
    for (int lane = 0; lane < 4; lane++) {
      blocks[b].min_x[lane] = K_POS_INF;
      blocks[b].min_y[lane] = K_POS_INF;
      blocks[b].max_x[lane] = K_NEG_INF;
      blocks[b].max_y[lane] = K_NEG_INF;
      blocks[b].tri_max_z[lane] = K_NEG_INF;
      blocks[b].tri_id[lane] = -1;
    }
  }
  for (uint32_t b = 0; b < alloc_wide_blocks; b++) {
    for (int lane = 0; lane < 4; lane++) {
      wide_blocks[b].min_x[lane] = K_POS_INF;
      wide_blocks[b].min_y[lane] = K_POS_INF;
      wide_blocks[b].max_x[lane] = K_NEG_INF;
      wide_blocks[b].max_y[lane] = K_NEG_INF;
      wide_blocks[b].tri_max_z[lane] = K_NEG_INF;
      wide_blocks[b].tri_id[lane] = -1;
    }
  }
  for (uint32_t t = 0; t < T; t++) seen[t] = -1;

  sort_triangles_desc_by_max_z(order, h->tri_max_z, T);

  uint32_t wide_fill = 0u;
  for (uint32_t k = 0; k < T; k++) {
    uint32_t t = (uint32_t)order[k];
    int32_t c0 = spans[t * 4u + 0u];
    int32_t c1 = spans[t * 4u + 1u];
    int32_t r0 = spans[t * 4u + 2u];
    int32_t r1 = spans[t * 4u + 3u];
    float x0 = tri_bbox[t * 4u + 0u];
    float y0 = tri_bbox[t * 4u + 1u];
    float x1 = tri_bbox[t * 4u + 2u];
    float y1 = tri_bbox[t * 4u + 3u];
    float tmax = h->tri_max_z[t];

    if (c0 < 0) {
      uint32_t wblk = wide_fill >> 2u;
      int wlane = (int)(wide_fill & 3u);
      TriBlock4 *blk = &wide_blocks[wblk];
      blk->min_x[wlane] = x0; blk->min_y[wlane] = y0;
      blk->max_x[wlane] = x1; blk->max_y[wlane] = y1;
      blk->tri_max_z[wlane] = tmax;
      blk->tri_id[wlane] = (int32_t)t;
      wide_fill += 1u;
      continue;
    }

    for (int32_t r = r0; r <= r1; r++) {
      for (int32_t c = c0; c <= c1; c++) {
        uint32_t cell = (uint32_t)(r * cols + c);
        int32_t pos = cell_fill[cell]++;
        if (pos == 0) bucket_top_z[cell] = tmax;
        uint32_t blk_idx = (uint32_t)block_start[cell] + (uint32_t)(pos >> 2);
        int lane = pos & 3;
        TriBlock4 *blk = &blocks[blk_idx];
        blk->min_x[lane] = x0; blk->min_y[lane] = y0;
        blk->max_x[lane] = x1; blk->max_y[lane] = y1;
        blk->tri_max_z[lane] = tmax;
        blk->tri_id[lane] = (int32_t)t;
      }
    }
  }

  k_free(cell_fill);
  k_free(counts);
  k_free(spans);
  k_free(tri_bbox);
  k_free(order);

  h->has_support = 1;
  h->bucket_radius = radius_in;
  h->bucket_size = bucket;
  h->bucket_cols = cols;
  h->bucket_rows = rows;
  h->bucket_block_start = block_start;
  h->bucket_top_z = bucket_top_z;
  h->blocks = blocks;
  h->wide_blocks = wide_blocks;
  h->wide_block_count = wide_block_count;
  h->seen = seen;
  h->query_id = 0;
  h->total_blocks = total_blocks;
  h->support_buf_bytes = b_block_bytes + b_top_bytes + b_blocks_bytes + b_wide_bytes + b_seen_bytes;
  update_handle_total_bytes(h);
  return 1;
}

/* -------------------------------------------------------------------------- */
/* Exact Cutter Contact Math (double precision, matching exactCutterSupport)  */
/* -------------------------------------------------------------------------- */

#define TOOL_FLAT 0
#define TOOL_BALL 1
#define TOOL_VBIT 2
#define TOOL_TAPERED_BALL 3

static inline int32_t inside_triangle_d(
  double ax, double ay,
  double bx, double by,
  double cx, double cy,
  double px, double py
) {
  double d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by);
  double d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy);
  double d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay);
  int neg = (d1 < 0.0) || (d2 < 0.0) || (d3 < 0.0);
  int pos = (d1 > 0.0) || (d2 > 0.0) || (d3 > 0.0);
  return !(neg && pos);
}

static double ball_edge_contact(
  double px, double py, double pz,
  double qx, double qy, double qz,
  double x, double y,
  double radius, double radius_sq
) {
  double ex = qx - px, ey = qy - py, ez = qz - pz;
  double length = k_hypot2(ex, ey);
  if (length < 1e-12) return K_D_NEG_INF;
  double tx = ex / length, ty = ey / length;
  double fx = x - px, fy = y - py;
  double along = fx * tx + fy * ty;
  double across_sq = fx * fx + fy * fy - along * along;
  double section_sq = radius_sq - across_sq;
  if (!(section_sq > 0.0)) return K_D_NEG_INF;
  double section = k_sqrt(section_sq);
  double slope = ez / length;
  double low = k_max(-along, -section);
  double high = k_min(length - along, section);
  if (low > high) return K_D_NEG_INF;
  double ideal = slope * section / k_sqrt(1.0 + slope * slope);
  double u = k_min(high, k_max(low, ideal));
  return pz + slope * (along + u) + k_sqrt(k_max(0.0, section_sq - u * u)) - radius;
}

static double ball_contact_d(
  double ax, double ay, double az,
  double bx, double by, double bz,
  double cx, double cy, double cz,
  double x, double y,
  double radius, double radius_sq,
  double min_best
) {
  double best = min_best;
  double vx[3] = { ax, bx, cx };
  double vy[3] = { ay, by, cy };
  double vz[3] = { az, bz, cz };
  for (int i = 0; i < 3; i++) {
    if (vz[i] > best) {
      double dx = vx[i] - x, dy = vy[i] - y;
      double d_sq = dx * dx + dy * dy;
      if (d_sq <= radius_sq) {
        double z = vz[i] - radius + k_sqrt(radius_sq - d_sq);
        if (z > best) best = z;
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    int j = (i + 1) % 3;
    if (vz[i] > best || vz[j] > best) {
      double ez = ball_edge_contact(vx[i], vy[i], vz[i], vx[j], vy[j], vz[j], x, y, radius, radius_sq);
      if (ez > best) best = ez;
    }
  }

  double ux = bx - ax, uy = by - ay, uz = bz - az;
  double wx = cx - ax, wy = cy - ay, wz = cz - az;
  double nx = uy * wz - uz * wy;
  double ny = uz * wx - ux * wz;
  double nz = ux * wy - uy * wx;
  double length = k_hypot3(nx, ny, nz);
  if (length > 1e-18) {
    nx /= length; ny /= length; nz /= length;
    if (nz < 0.0) { nx = -nx; ny = -ny; nz = -nz; }
    if (nz > 1e-9) {
      double px = x - radius * nx;
      double py = y - radius * ny;
      if (inside_triangle_d(ax, ay, bx, by, cx, cy, px, py)) {
        double plane_z = az - (nx * (px - ax) + ny * (py - ay)) / nz;
        double fz = plane_z + radius * nz - radius;
        if (fz > best) best = fz;
      }
    }
  }
  return best;
}

static double flat_edge_crossing_top(
  double px, double py, double pz,
  double qx, double qy, double qz,
  double x, double y,
  double radius_sq
) {
  double ex = qx - px, ey = qy - py, ez = qz - pz;
  double fx = px - x, fy = py - y;
  double qa = ex * ex + ey * ey;
  if (qa < 1e-18) return K_D_NEG_INF;
  double qb = 2.0 * (fx * ex + fy * ey);
  double qc = fx * fx + fy * fy - radius_sq;
  double disc = qb * qb - 4.0 * qa * qc;
  if (disc < 0.0) return K_D_NEG_INF;
  double root = k_sqrt(disc);
  double top = K_D_NEG_INF;
  double near_t = (-qb - root) / (2.0 * qa);
  if (near_t >= 0.0 && near_t <= 1.0) {
    top = pz + ez * near_t;
  }
  double far_t = (-qb + root) / (2.0 * qa);
  if (far_t >= 0.0 && far_t <= 1.0) {
    double fz = pz + ez * far_t;
    if (fz > top) top = fz;
  }
  return top;
}

static double flat_contact_d(
  double ax, double ay, double az,
  double bx, double by, double bz,
  double cx, double cy, double cz,
  double x, double y,
  double radius, double radius_sq,
  double min_best
) {
  double best = min_best;
  double vx[3] = { ax, bx, cx };
  double vy[3] = { ay, by, cy };
  double vz[3] = { az, bz, cz };
  for (int i = 0; i < 3; i++) {
    if (vz[i] > best) {
      double dx = vx[i] - x, dy = vy[i] - y;
      if (dx * dx + dy * dy <= radius_sq) {
        best = vz[i];
      }
    }
    int j = (i + 1) % 3;
    if (vz[i] > best || vz[j] > best) {
      double ez = flat_edge_crossing_top(vx[i], vy[i], vz[i], vx[j], vy[j], vz[j], x, y, radius_sq);
      if (ez > best) best = ez;
    }
  }
  double ux = bx - ax, uy = by - ay, uz = bz - az;
  double wx = cx - ax, wy = cy - ay, wz = cz - az;
  double nx = uy * wz - uz * wy;
  double ny = uz * wx - ux * wz;
  double nz = ux * wy - uy * wx;
  if (k_fabs(nz) > 1e-18) {
    double gx = -nx / nz, gy = -ny / nz;
    double g = k_hypot2_fast(gx, gy);
    double px = g > 1e-12 ? x + radius * gx / g : x;
    double py = g > 1e-12 ? y + radius * gy / g : y;
    if (inside_triangle_d(ax, ay, bx, by, cx, cy, px, py)) {
      double fz = az + gx * (px - ax) + gy * (py - ay);
      if (fz > best) best = fz;
    }
  }
  return best;
}

static double vbit_edge_contact(
  double px, double py, double pz,
  double qx, double qy, double qz,
  double x, double y,
  double radius_sq, double inv_slope
) {
  double ex = qx - px, ey = qy - py, ez = qz - pz;
  double length = k_hypot2_fast(ex, ey);
  if (length < 1e-12) return K_D_NEG_INF;
  double tx = ex / length, ty = ey / length;
  double fx = x - px, fy = y - py;
  double along = fx * tx + fy * ty;
  double across_sq = k_max(0.0, fx * fx + fy * fy - along * along);
  double section_sq = radius_sq - across_sq;
  if (section_sq < 0.0) return K_D_NEG_INF;
  double section = k_sqrt(section_sq);
  double low = k_max(-along, -section);
  double high = k_min(length - along, section);
  if (low > high) return K_D_NEG_INF;
  double slope = ez / length;
  double best = pz + slope * (along + low) - inv_slope * k_sqrt(across_sq + low * low);
  if (high > low) {
    double z_high = pz + slope * (along + high) - inv_slope * k_sqrt(across_sq + high * high);
    if (z_high > best) best = z_high;
  }
  if (k_fabs(slope) < inv_slope) {
    double denom = inv_slope * inv_slope - slope * slope;
    if (denom > 0.0) {
      double u_star = (slope / k_sqrt(denom)) * k_sqrt(across_sq);
      if (u_star > low && u_star < high) {
        double z_star = pz + slope * (along + u_star) - inv_slope * k_sqrt(across_sq + u_star * u_star);
        if (z_star > best) best = z_star;
      }
    }
  }
  return best;
}

static double vbit_contact_d(
  double ax, double ay, double az,
  double bx, double by, double bz,
  double cx, double cy, double cz,
  double x, double y,
  double radius, double radius_sq, double inv_slope,
  double min_best
) {
  double best = min_best;
  double vx[3] = { ax, bx, cx };
  double vy[3] = { ay, by, cy };
  double vz[3] = { az, bz, cz };
  for (int i = 0; i < 3; i++) {
    if (vz[i] > best) {
      double dx = vx[i] - x, dy = vy[i] - y;
      double d_sq = dx * dx + dy * dy;
      if (d_sq <= radius_sq) {
        double z = vz[i] - inv_slope * k_sqrt(d_sq);
        if (z > best) best = z;
      }
    }
    int j = (i + 1) % 3;
    if (vz[i] > best || vz[j] > best) {
      double ez = vbit_edge_contact(vx[i], vy[i], vz[i], vx[j], vy[j], vz[j], x, y, radius_sq, inv_slope);
      if (ez > best) best = ez;
    }
  }
  double ux = bx - ax, uy = by - ay, uz = bz - az;
  double wx = cx - ax, wy = cy - ay, wz = cz - az;
  double nx = uy * wz - uz * wy;
  double ny = uz * wx - ux * wz;
  double nz = ux * wy - uy * wx;
  double length = k_hypot3_fast(nx, ny, nz);
  if (length > 1e-18) {
    nx /= length; ny /= length; nz /= length;
    if (nz < 0.0) { nx = -nx; ny = -ny; nz = -nz; }
    if (nz > 1e-12) {
      double gx = -nx / nz, gy = -ny / nz;
      if (inside_triangle_d(ax, ay, bx, by, cx, cy, x, y)) {
        double apex_z = az + gx * (x - ax) + gy * (y - ay);
        if (apex_z > best) best = apex_z;
      }
      double g = k_hypot2_fast(gx, gy);
      if (g > inv_slope) {
        double px = x + radius * (gx / g);
        double py = y + radius * (gy / g);
        if (inside_triangle_d(ax, ay, bx, by, cx, cy, px, py)) {
          double plane_z = az + gx * (px - ax) + gy * (py - ay);
          double rim_z = plane_z - inv_slope * radius;
          if (rim_z > best) best = rim_z;
        }
      }
    }
  }
  return best;
}

typedef struct {
  double outer_radius;
  double tip_radius;
  double cutting_length;
  double tan_radius;
  double cot_beta;
  double apex_offset;
  double flute_top_radius;
} TaperedBallParams;

static inline double tb_surface_offset(const TaperedBallParams *p, double radial_distance) {
  double d = k_min(p->outer_radius, k_max(0.0, radial_distance));
  if (d <= p->tan_radius) {
    return p->tip_radius - k_sqrt(k_max(0.0, p->tip_radius * p->tip_radius - d * d));
  }
  return k_min(p->cutting_length, p->apex_offset + p->cot_beta * d);
}

static double tapered_ball_edge_contact(
  double px, double py, double pz,
  double qx, double qy, double qz,
  double x, double y,
  const TaperedBallParams *p
) {
  double ex = qx - px, ey = qy - py, ez = qz - pz;
  double length = k_hypot2_fast(ex, ey);
  if (length < 1e-12) return K_D_NEG_INF;
  double tx = ex / length, ty = ey / length;
  double fx = x - px, fy = y - py;
  double along = fx * tx + fy * ty;
  double across_sq = k_max(0.0, fx * fx + fy * fy - along * along);
  double flute_sq = p->flute_top_radius * p->flute_top_radius;
  double section_flute_sq = flute_sq - across_sq;
  if (section_flute_sq < 0.0) return K_D_NEG_INF;
  double section_flute = k_sqrt(section_flute_sq);
  double low = k_max(-along, -section_flute);
  double high = k_min(length - along, section_flute);
  if (low > high) return K_D_NEG_INF;

  double slope = ez / length;
  double z_low = pz + slope * (along + low) - tb_surface_offset(p, k_sqrt(across_sq + low * low));
  double z_high = pz + slope * (along + high) - tb_surface_offset(p, k_sqrt(across_sq + high * high));
  double best = k_max(z_low, z_high);

  double tan_sq = p->tan_radius * p->tan_radius;
  if (across_sq <= tan_sq) {
    double section_tan = k_sqrt(tan_sq - across_sq);
    double s_low = k_max(low, -section_tan);
    double s_high = k_min(high, section_tan);
    if (s_low <= s_high) {
      double r_tip_sq = p->tip_radius * p->tip_radius;
      double ball_section = k_sqrt(k_max(0.0, r_tip_sq - across_sq));
      double u_sphere = (slope * ball_section) / k_sqrt(1.0 + slope * slope);
      double u_clamped = k_min(s_high, k_max(s_low, u_sphere));
      double zs_low = pz + slope * (along + s_low) - tb_surface_offset(p, k_sqrt(across_sq + s_low * s_low));
      double zs_high = pz + slope * (along + s_high) - tb_surface_offset(p, k_sqrt(across_sq + s_high * s_high));
      double zs_clamped = pz + slope * (along + u_clamped) - tb_surface_offset(p, k_sqrt(across_sq + u_clamped * u_clamped));
      best = k_max(best, k_max(zs_low, k_max(zs_high, zs_clamped)));
    }
  }

  double k = p->cot_beta;
  if (k_fabs(slope) < k && across_sq > 0.0) {
    double denom = k * k - slope * slope;
    if (denom > 0.0) {
      double u_cone = (slope / k_sqrt(denom)) * k_sqrt(across_sq);
      if (u_cone > low && u_cone < high && across_sq + u_cone * u_cone >= tan_sq) {
        double z_cone = pz + slope * (along + u_cone) - tb_surface_offset(p, k_sqrt(across_sq + u_cone * u_cone));
        if (z_cone > best) best = z_cone;
      }
    }
  }
  return best;
}

static double tapered_ball_contact_d(
  double ax, double ay, double az,
  double bx, double by, double bz,
  double cx, double cy, double cz,
  double x, double y,
  const TaperedBallParams *p,
  int32_t *out_shank_hit
) {
  *out_shank_hit = 0;
  double flute_sq = p->flute_top_radius * p->flute_top_radius;
  double flute_best = K_D_NEG_INF;
  double vx[3] = { ax, bx, cx };
  double vy[3] = { ay, by, cy };
  double vz[3] = { az, bz, cz };

  for (int i = 0; i < 3; i++) {
    double dx = vx[i] - x, dy = vy[i] - y;
    double d_sq = dx * dx + dy * dy;
    if (d_sq <= flute_sq) {
      double z = vz[i] - tb_surface_offset(p, k_sqrt(d_sq));
      if (z > flute_best) flute_best = z;
    }
    int j = (i + 1) % 3;
    double ez = tapered_ball_edge_contact(vx[i], vy[i], vz[i], vx[j], vy[j], vz[j], x, y, p);
    if (ez > flute_best) flute_best = ez;
  }

  double ux = bx - ax, uy = by - ay, uz = bz - az;
  double wx = cx - ax, wy = cy - ay, wz = cz - az;
  double nx = uy * wz - uz * wy;
  double ny = uz * wx - ux * wz;
  double nz = ux * wy - uy * wx;
  double length = k_hypot3_fast(nx, ny, nz);
  if (length > 1e-18) {
    nx /= length; ny /= length; nz /= length;
    if (nz < 0.0) { nx = -nx; ny = -ny; nz = -nz; }
    if (nz > 1e-12) {
      double gx = -nx / nz, gy = -ny / nz;
      double g = k_hypot2_fast(gx, gy);
      if (g <= p->cot_beta + 1e-9) {
        double px = x - p->tip_radius * nx;
        double py = y - p->tip_radius * ny;
        if (inside_triangle_d(ax, ay, bx, by, cx, cy, px, py)) {
          double plane_z = az + gx * (px - ax) + gy * (py - ay);
          double z = plane_z + p->tip_radius * nz - p->tip_radius;
          if (z > flute_best) flute_best = z;
        }
      }
      if (g >= p->cot_beta - 1e-9 && g > 1e-12) {
        double px = x + p->flute_top_radius * (gx / g);
        double py = y + p->flute_top_radius * (gy / g);
        if (inside_triangle_d(ax, ay, bx, by, cx, cy, px, py)) {
          double plane_z = az + gx * (px - ax) + gy * (py - ay);
          double z = plane_z - tb_surface_offset(p, p->flute_top_radius);
          if (z > flute_best) flute_best = z;
        }
      }
    }
  }

  if (p->flute_top_radius < p->outer_radius - 1e-12) {
    double shank_z = flat_contact_d(
      ax, ay, az, bx, by, bz, cx, cy, cz,
      x, y, p->outer_radius, p->outer_radius * p->outer_radius,
      K_D_NEG_INF
    ) - p->cutting_length;
    if (shank_z > flute_best + 1e-9) {
      *out_shank_hit = 1;
      return shank_z;
    }
  }
  return flute_best;
}

/* -------------------------------------------------------------------------- */
/* 4-Wide SIMD Batch ExactCutterSupport Query                                 */
/* -------------------------------------------------------------------------- */

static inline void eval_tri_block4(
  MeshHandle *h,
  const TriBlock4 *blk,
  int32_t qid,
  double x,
  double y,
  int32_t tool_type,
  double radius,
  double radius_sq,
  double vbit_inv_slope,
  const TaperedBallParams *tb,
  v128_t vqx,
  v128_t vqy,
  v128_t vzero,
  v128_t vxy_slack,
  v128_t vr,
  v128_t vr_sq,
  v128_t vr_sq_slack,
  v128_t vinv_slope,
  v128_t vtb_tip_r,
  v128_t vtb_tip_r_sq,
  v128_t vtb_tan_r,
  v128_t vtb_cot_beta,
  v128_t vtb_apex_off,
  v128_t vtb_cut_len,
  double *io_best,
  float *io_best_lo,
  v128_t *io_vbest_lo,
  int32_t *out_shank_hit
) {
  v128_t vtmax = wasm_v128_load(blk->tri_max_z);
  v128_t vminx = wasm_v128_load(blk->min_x);
  v128_t vminy = wasm_v128_load(blk->min_y);
  v128_t vmaxx = wasm_v128_load(blk->max_x);
  v128_t vmaxy = wasm_v128_load(blk->max_y);

  v128_t dx_raw = simd_f32x4_max(
    vzero,
    simd_f32x4_max(wasm_f32x4_sub(vminx, vqx), wasm_f32x4_sub(vqx, vmaxx))
  );
  v128_t dy_raw = simd_f32x4_max(
    vzero,
    simd_f32x4_max(wasm_f32x4_sub(vminy, vqy), wasm_f32x4_sub(vqy, vmaxy))
  );
  v128_t dx = simd_f32x4_max(vzero, wasm_f32x4_sub(dx_raw, vxy_slack));
  v128_t dy = simd_f32x4_max(vzero, wasm_f32x4_sub(dy_raw, vxy_slack));
  v128_t d_sq = simd_f32x4_madd(dx, dx, wasm_f32x4_mul(dy, dy));

  v128_t vbest_lo = *io_vbest_lo;
  v128_t pre_mask = wasm_v128_and(wasm_f32x4_le(d_sq, vr_sq_slack), wasm_f32x4_gt(vtmax, vbest_lo));
  int32_t pre_bits = wasm_i32x4_bitmask(pre_mask);
  if (pre_bits == 0) return;

  int32_t mask;
  if (tool_type == TOOL_FLAT) {
    mask = pre_bits;
  } else {
    v128_t vbound;
    if (tool_type == TOOL_BALL) {
      v128_t rem = simd_f32x4_max(vzero, wasm_f32x4_sub(vr_sq, d_sq));
      vbound = wasm_f32x4_add(wasm_f32x4_sub(vtmax, vr), wasm_f32x4_sqrt(rem));
    } else if (tool_type == TOOL_VBIT) {
      v128_t d = wasm_f32x4_sqrt(d_sq);
      vbound = simd_f32x4_nmadd(vinv_slope, d, vtmax);
    } else {
      v128_t d = wasm_f32x4_sqrt(d_sq);
      v128_t sphere_rem = simd_f32x4_max(vzero, simd_f32x4_nmadd(d, d, vtb_tip_r_sq));
      v128_t sphere_off = wasm_f32x4_sub(vtb_tip_r, wasm_f32x4_sqrt(sphere_rem));
      v128_t cone_off = simd_f32x4_min(vtb_cut_len, simd_f32x4_madd(vtb_cot_beta, d, vtb_apex_off));
      v128_t is_sphere = wasm_f32x4_le(d, vtb_tan_r);
      v128_t off = simd_laneselect(sphere_off, cone_off, is_sphere);
      vbound = wasm_f32x4_sub(vtmax, off);
    }
    v128_t vmask = wasm_v128_and(pre_mask, wasm_f32x4_gt(vbound, vbest_lo));
    mask = wasm_i32x4_bitmask(vmask);
    if (mask == 0) return;
  }

  for (int lane = 0; lane < 4; lane++) {
    if ((mask & (1 << lane)) == 0) continue;
    int32_t tid = blk->tri_id[lane];
    if (tid < 0) continue;
    if (h->seen[tid] == qid) continue;
    h->seen[tid] = qid;

    uint32_t utid = (uint32_t)tid;
    double cur_best = *io_best;
    double tmax_d = (double)blk->tri_max_z[lane];
    if (tmax_d <= cur_best) continue;

    double tax = (double)h->ax[utid], tay = (double)h->ay[utid], taz = (double)h->az[utid];
    double tbx = (double)h->bx[utid], tby = (double)h->by[utid], tbz = (double)h->bz[utid];
    double tcx = (double)h->cx[utid], tcy = (double)h->cy[utid], tcz = (double)h->cz[utid];

    double bx0 = (double)blk->min_x[lane], bx1 = (double)blk->max_x[lane];
    double by0 = (double)blk->min_y[lane], by1 = (double)blk->max_y[lane];
    double dbx = bx0 > x ? bx0 - x : (x > bx1 ? x - bx1 : 0.0);
    double dby = by0 > y ? by0 - y : (y > by1 ? y - by1 : 0.0);
    double d_sq_d = dbx * dbx + dby * dby;
    if (d_sq_d > radius_sq) continue;
    if (d_sq_d > 0.0) {
      double tri_bound;
      if (tool_type == TOOL_BALL) {
        tri_bound = tmax_d - radius + k_sqrt(radius_sq - d_sq_d);
      } else if (tool_type == TOOL_TAPERED_BALL) {
        double bd = k_sqrt(d_sq_d);
        tri_bound = bd <= tb->flute_top_radius
          ? tmax_d - tb_surface_offset(tb, bd)
          : tmax_d - tb->cutting_length;
      } else if (tool_type == TOOL_VBIT) {
        tri_bound = tmax_d - vbit_inv_slope * k_sqrt(d_sq_d);
      } else {
        tri_bound = tmax_d;
      }
      if (tri_bound <= cur_best) continue;
    }

    double z = K_D_NEG_INF;
    int32_t shank_hit = 0;
    if (tool_type == TOOL_BALL) {
      z = ball_contact_d(tax, tay, taz, tbx, tby, tbz, tcx, tcy, tcz, x, y, radius, radius_sq, cur_best);
    } else if (tool_type == TOOL_TAPERED_BALL) {
      z = tapered_ball_contact_d(tax, tay, taz, tbx, tby, tbz, tcx, tcy, tcz, x, y, tb, &shank_hit);
    } else if (tool_type == TOOL_VBIT) {
      z = vbit_contact_d(tax, tay, taz, tbx, tby, tbz, tcx, tcy, tcz, x, y, radius, radius_sq, vbit_inv_slope, cur_best);
    } else {
      z = flat_contact_d(tax, tay, taz, tbx, tby, tbz, tcx, tcy, tcz, x, y, radius, radius_sq, cur_best);
    }

    if (z > cur_best) {
      *io_best = z;
      if (tool_type == TOOL_TAPERED_BALL) *out_shank_hit = shank_hit;
      float best_f32 = (float)z;
      float z_slack = 1e-4f * (1.0f + k_fabsf(best_f32));
      float best_lo = k_isfinite(z) ? (best_f32 - z_slack) : (float)z;
      *io_best_lo = best_lo;
      *io_vbest_lo = wasm_f32x4_splat(best_lo);
    }
  }
}

static double query_single_point(
  MeshHandle *h,
  double x,
  double y,
  double at_least,
  int32_t tool_type,
  double radius,
  double vbit_inv_slope,
  const TaperedBallParams *tb,
  int32_t *out_shank_hit
) {
  *out_shank_hit = 0;
  if (!h->has_support || h->tri_count == 0u) return at_least;

  h->query_id += 1;
  if (h->query_id <= 0) {
    for (uint32_t t = 0; t < h->tri_count; t++) h->seen[t] = -1;
    h->query_id = 1;
  }
  int32_t qid = h->query_id;

  double best = at_least;
  double radius_sq = radius * radius;
  double minX = (double)h->mesh_min_x;
  double minY = (double)h->mesh_min_y;
  double bucket = h->bucket_size;
  int32_t cols = h->bucket_cols;
  int32_t rows = h->bucket_rows;

  int32_t c0 = (int32_t)k_floor((x - radius - minX) / bucket);
  int32_t c1 = (int32_t)k_floor((x + radius - minX) / bucket);
  int32_t r0 = (int32_t)k_floor((y - radius - minY) / bucket);
  int32_t r1 = (int32_t)k_floor((y + radius - minY) / bucket);
  if (c0 < 0) c0 = 0;
  if (r0 < 0) r0 = 0;
  if (c1 >= cols) c1 = cols - 1;
  if (r1 >= rows) r1 = rows - 1;

  float fx = (float)x;
  float fy = (float)y;
  float xy_slack = 1e-4f * (1.0f + k_maxf(k_fabsf(fx), k_fabsf(fy)));
  float fr = (float)radius + xy_slack;
  float fr_sq = fr * fr;

  v128_t vqx = wasm_f32x4_splat(fx);
  v128_t vqy = wasm_f32x4_splat(fy);
  v128_t vzero = wasm_f32x4_splat(0.0f);
  v128_t vxy_slack = wasm_f32x4_splat(xy_slack);
  v128_t vr = wasm_f32x4_splat((float)radius);
  v128_t vr_sq = wasm_f32x4_splat((float)radius_sq);
  v128_t vr_sq_slack = wasm_f32x4_splat(fr_sq);
  v128_t vinv_slope = wasm_f32x4_splat((float)vbit_inv_slope);
  v128_t vtb_tip_r = vzero;
  v128_t vtb_tip_r_sq = vzero;
  v128_t vtb_tan_r = vzero;
  v128_t vtb_cot_beta = vzero;
  v128_t vtb_apex_off = vzero;
  v128_t vtb_cut_len = vzero;
  if (tool_type == TOOL_TAPERED_BALL) {
    vtb_tip_r = wasm_f32x4_splat((float)tb->tip_radius);
    vtb_tip_r_sq = wasm_f32x4_splat((float)(tb->tip_radius * tb->tip_radius));
    vtb_tan_r = wasm_f32x4_splat((float)tb->tan_radius);
    vtb_cot_beta = wasm_f32x4_splat((float)tb->cot_beta);
    vtb_apex_off = wasm_f32x4_splat((float)tb->apex_offset);
    vtb_cut_len = wasm_f32x4_splat((float)tb->cutting_length);
  }

  float best_f32 = (float)best;
  float z_slack = 1e-4f * (1.0f + k_fabsf(best_f32));
  float best_lo = k_isfinite(best) ? (best_f32 - z_slack) : (float)best;
  v128_t vbest_lo = wasm_f32x4_splat(best_lo);

  int32_t cc = (int32_t)k_floor((x - minX) / bucket);
  int32_t rc = (int32_t)k_floor((y - minY) / bucket);
  int32_t has_center = (cc >= c0 && cc <= c1 && rc >= r0 && rc <= r1) ? 1 : 0;

  for (int32_t pass = 0; pass < 2; pass++) {
    if (pass == 1 && h->wide_block_count > 0u) {
      for (uint32_t wb = 0u; wb < h->wide_block_count; wb++) {
        const TriBlock4 *blk = &h->wide_blocks[wb];
        if (blk->tri_max_z[0] <= best_lo) break;
        eval_tri_block4(
          h, blk, qid, x, y, tool_type, radius, radius_sq, vbit_inv_slope, tb,
          vqx, vqy, vzero, vxy_slack, vr, vr_sq, vr_sq_slack, vinv_slope,
          vtb_tip_r, vtb_tip_r_sq, vtb_tan_r, vtb_cot_beta, vtb_apex_off, vtb_cut_len,
          &best, &best_lo, &vbest_lo, out_shank_hit
        );
      }
    }
    int32_t rs = pass == 0 ? (has_center ? rc : 0) : r0;
    int32_t re = pass == 0 ? (has_center ? rc : -1) : r1;
    int32_t cs = pass == 0 ? (has_center ? cc : 0) : c0;
    int32_t ce = pass == 0 ? (has_center ? cc : -1) : c1;
    for (int32_t r = rs; r <= re; r++) {
      double bY0 = minY + (double)r * bucket;
      double bDy = bY0 > y ? bY0 - y : (y > bY0 + bucket ? y - (bY0 + bucket) : 0.0);
      double bDySq = bDy * bDy;
      if (bDySq > radius_sq) continue;

      for (int32_t col = cs; col <= ce; col++) {
        if (pass == 1 && has_center && r == rc && col == cc) continue;
        int32_t cell = r * cols + col;
        double top_tri_max_z = (double)h->bucket_top_z[cell];
        if (top_tri_max_z <= best) continue;

        int32_t blk_start = h->bucket_block_start[cell];
        int32_t blk_end = h->bucket_block_start[cell + 1];
        if (blk_start >= blk_end) continue;

        double bX0 = minX + (double)col * bucket;
        double bDx = bX0 > x ? bX0 - x : (x > bX0 + bucket ? x - (bX0 + bucket) : 0.0);
        double bDSq = bDx * bDx + bDySq;
        if (bDSq > radius_sq) continue;

        if (bDSq > 0.0) {
          double bucket_bound;
          if (tool_type == TOOL_BALL) {
            bucket_bound = top_tri_max_z - radius + k_sqrt(radius_sq - bDSq);
          } else if (tool_type == TOOL_TAPERED_BALL) {
            double bd = k_sqrt(bDSq);
            bucket_bound = bd <= tb->flute_top_radius
              ? top_tri_max_z - tb_surface_offset(tb, bd)
              : top_tri_max_z - tb->cutting_length;
          } else if (tool_type == TOOL_VBIT) {
            bucket_bound = top_tri_max_z - vbit_inv_slope * k_sqrt(bDSq);
          } else {
            bucket_bound = top_tri_max_z;
          }
          if (bucket_bound <= best) continue;
        }

        for (int32_t b = blk_start; b < blk_end; b++) {
          const TriBlock4 *blk = &h->blocks[b];
          if (blk->tri_max_z[0] <= best_lo) break;
          eval_tri_block4(
            h, blk, qid, x, y, tool_type, radius, radius_sq, vbit_inv_slope, tb,
            vqx, vqy, vzero, vxy_slack, vr, vr_sq, vr_sq_slack, vinv_slope,
            vtb_tip_r, vtb_tip_r_sq, vtb_tan_r, vtb_cot_beta, vtb_apex_off, vtb_cut_len,
            &best, &best_lo, &vbest_lo, out_shank_hit
          );
        }
      }
    }
  }

  return best;
}

WASM_EXPORT("wasm_support_query_one")
double wasm_support_query_one(
  int32_t handle_ptr,
  double x,
  double y,
  double at_least,
  int32_t tool_type,
  double radius,
  double vbit_inv_slope,
  double tb_tip_radius,
  double tb_tan_radius,
  double tb_cot_beta,
  double tb_apex_offset,
  double tb_flute_top_radius,
  double tb_cutting_length,
  int32_t out_shank_ptr
) {
  if (handle_ptr == 0) return at_least;
  MeshHandle *h = (MeshHandle *)(uintptr_t)(uint32_t)handle_ptr;
  TaperedBallParams tb = {
    .outer_radius = radius,
    .tip_radius = tb_tip_radius,
    .cutting_length = tb_cutting_length,
    .tan_radius = tb_tan_radius,
    .cot_beta = tb_cot_beta,
    .apex_offset = tb_apex_offset,
    .flute_top_radius = tb_flute_top_radius,
  };
  int32_t shank = 0;
  double res = query_single_point(h, x, y, at_least, tool_type, radius, vbit_inv_slope, &tb, &shank);
  if (out_shank_ptr != 0) {
    *(int32_t *)(uintptr_t)(uint32_t)out_shank_ptr = shank;
  }
  return res;
}

WASM_EXPORT("wasm_support_query_batch")
void wasm_support_query_batch(
  int32_t handle_ptr,
  int32_t count,
  int32_t xs_ptr,
  int32_t ys_ptr,
  int32_t at_leasts_ptr,
  int32_t out_zs_ptr,
  int32_t out_shanks_ptr,
  int32_t tool_type,
  double radius,
  double vbit_inv_slope,
  double tb_tip_radius,
  double tb_tan_radius,
  double tb_cot_beta,
  double tb_apex_offset,
  double tb_flute_top_radius,
  double tb_cutting_length
) {
  if (handle_ptr == 0 || count <= 0) return;
  MeshHandle *h = (MeshHandle *)(uintptr_t)(uint32_t)handle_ptr;
  const double *xs = (const double *)(uintptr_t)(uint32_t)xs_ptr;
  const double *ys = (const double *)(uintptr_t)(uint32_t)ys_ptr;
  const double *at_leasts = (const double *)(uintptr_t)(uint32_t)at_leasts_ptr;
  double *out_zs = (double *)(uintptr_t)(uint32_t)out_zs_ptr;
  uint8_t *out_shanks = out_shanks_ptr != 0 ? (uint8_t *)(uintptr_t)(uint32_t)out_shanks_ptr : (uint8_t *)0;

  TaperedBallParams tb = {
    .outer_radius = radius,
    .tip_radius = tb_tip_radius,
    .cutting_length = tb_cutting_length,
    .tan_radius = tb_tan_radius,
    .cot_beta = tb_cot_beta,
    .apex_offset = tb_apex_offset,
    .flute_top_radius = tb_flute_top_radius,
  };

  for (int32_t i = 0; i < count; i++) {
    int32_t shank = 0;
    out_zs[i] = query_single_point(
      h, xs[i], ys[i], at_leasts[i],
      tool_type, radius, vbit_inv_slope, &tb, &shank
    );
    if (out_shanks) out_shanks[i] = (uint8_t)shank;
  }
}

/* -------------------------------------------------------------------------- */
/* Single-Sweep Multi-Z Mesh Slicer + #689 Bidirectional O(E) Chain Stitcher  */
/* -------------------------------------------------------------------------- */

#define SLICE_Z_EPS 1e-8
#define SLICE_PT_EPS 1e-6
#define SLICE_STITCH_SCALE 1e-5

typedef struct {
  double x, y, z;
} SliceVec3;

typedef struct {
  SliceVec3 a;
  SliceVec3 b;
} SliceSeg;

static inline int32_t edge_cross_z(SliceVec3 a, SliceVec3 b, double z, SliceVec3 *out) {
  double dzA = a.z - z;
  double dzB = b.z - z;
  if (k_fabs(dzA) < SLICE_Z_EPS) { *out = a; return 1; }
  if (k_fabs(dzB) < SLICE_Z_EPS) { *out = b; return 1; }
  if (dzA * dzB > 0.0) return 0;
  double t = -dzA / (dzB - dzA);
  out->x = a.x + (b.x - a.x) * t;
  out->y = a.y + (b.y - a.y) * t;
  out->z = a.z + (b.z - a.z) * t;
  return 1;
}

static inline int64_t quantize_pt_coord(double v) {
  double scaled = v * 1000000.0;
  return (int64_t)k_floor(scaled + 0.5);
}

static inline uint64_t hash_node_key(int64_t qx, int64_t qy, int64_t qz) {
  uint64_t h = 14695981039346656037ULL;
  uint64_t ux = (uint64_t)qx;
  uint64_t uy = (uint64_t)qy;
  uint64_t uz = (uint64_t)qz;
  h = (h ^ ux) * 1099511628211ULL;
  h = (h ^ uy) * 1099511628211ULL;
  h = (h ^ uz) * 1099511628211ULL;
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return h;
}

static inline double dist3d(SliceVec3 a, SliceVec3 b) {
  return k_hypot3(a.x - b.x, a.y - b.y, a.z - b.z);
}

typedef struct {
  int32_t offset; /* start in pool_pts */
  int32_t len;
  int32_t closed;
} SliceChain;

typedef struct {
  int32_t a;
  int32_t b;
  uint8_t visited;
} ChainEdge;

/* Dynamic growth helpers for per-level chain points and output buffers */
typedef struct {
  int32_t *meta;
  int32_t meta_len;
  int32_t meta_cap;
  double *coords;
  int32_t coords_len;
  int32_t coords_cap;
} SliceOutBuf;

static int out_push_meta(SliceOutBuf *buf, int32_t v) {
  if (buf->meta_len >= buf->meta_cap) {
    uint64_t new_cap64 = buf->meta_cap == 0 ? 256ULL : (uint64_t)(uint32_t)buf->meta_cap * 2ULL;
    if (new_cap64 * 4ULL > 0x7FFFFFF0ULL) return 0;
    int32_t new_cap = (int32_t)new_cap64;
    int32_t *next = (int32_t *)k_malloc((uint32_t)new_cap * 4u, (uint32_t *)0);
    if (!next) return 0;
    if (buf->meta && buf->meta_len > 0) {
      memcpy(next, buf->meta, (size_t)buf->meta_len * 4u);
    }
    k_free(buf->meta);
    buf->meta = next;
    buf->meta_cap = new_cap;
  }
  buf->meta[buf->meta_len++] = v;
  return 1;
}

static int out_ensure_coords(SliceOutBuf *buf, int32_t extra) {
  if (extra < 0) return 0;
  uint64_t need64 = (uint64_t)(uint32_t)buf->coords_len + (uint64_t)(uint32_t)extra;
  if (need64 <= (uint64_t)(uint32_t)buf->coords_cap) return 1;
  uint64_t new_cap64 = buf->coords_cap == 0 ? 1024ULL : (uint64_t)(uint32_t)buf->coords_cap;
  while (new_cap64 < need64) {
    if (new_cap64 > 0x7FFFFFF0ULL / 16ULL) return 0;
    new_cap64 *= 2ULL;
  }
  if (new_cap64 * 8ULL > 0x7FFFFFF0ULL) return 0;
  int32_t new_cap = (int32_t)new_cap64;
  double *next = (double *)k_malloc((uint32_t)new_cap * 8u, (uint32_t *)0);
  if (!next) return 0;
  if (buf->coords && buf->coords_len > 0) {
    memcpy(next, buf->coords, (size_t)buf->coords_len * 8u);
  }
  k_free(buf->coords);
  buf->coords = next;
  buf->coords_cap = new_cap;
  return 1;
}

static int chain_pts_push(SliceVec3 **pts, int32_t *len, int32_t *cap, SliceVec3 p) {
  if (*len >= *cap) {
    uint64_t new_cap64 = *cap == 0 ? 256ULL : ((uint64_t)(uint32_t)(*cap) * 2ULL);
    if (new_cap64 * (uint64_t)sizeof(SliceVec3) > 0x7FFFFFF0ULL) return 0;
    int32_t new_cap = (int32_t)new_cap64;
    SliceVec3 *next = (SliceVec3 *)k_malloc((uint32_t)new_cap * (uint32_t)sizeof(SliceVec3), (uint32_t *)0);
    if (!next) return 0;
    if (*pts && *len > 0) {
      memcpy(next, *pts, (size_t)(*len) * sizeof(SliceVec3));
    }
    k_free(*pts);
    *pts = next;
    *cap = new_cap;
  }
  (*pts)[(*len)++] = p;
  return 1;
}

static int chains_push(SliceChain **chains, int32_t *len, int32_t *cap, SliceChain c) {
  if (*len >= *cap) {
    uint64_t new_cap64 = *cap == 0 ? 64ULL : ((uint64_t)(uint32_t)(*cap) * 2ULL);
    if (new_cap64 * (uint64_t)sizeof(SliceChain) > 0x7FFFFFF0ULL) return 0;
    int32_t new_cap = (int32_t)new_cap64;
    SliceChain *next = (SliceChain *)k_malloc((uint32_t)new_cap * (uint32_t)sizeof(SliceChain), (uint32_t *)0);
    if (!next) return 0;
    if (*chains && *len > 0) {
      memcpy(next, *chains, (size_t)(*len) * sizeof(SliceChain));
    }
    k_free(*chains);
    *chains = next;
    *cap = new_cap;
  }
  (*chains)[(*len)++] = c;
  return 1;
}

static int chain_and_emit_level(const SliceSeg *segs, int32_t seg_count, SliceOutBuf *out) {
  if (seg_count <= 0) {
    if (!out_push_meta(out, 0)) return 0; /* segmentCount */
    if (!out_push_meta(out, 0)) return 0; /* openChainCount */
    if (!out_push_meta(out, 0)) return 0; /* polygonCount */
    return 1;
  }

  /* Open-addressing hash table for endpoint nodes */
  uint64_t seg_count64 = (uint64_t)(uint32_t)seg_count;
  uint64_t max_nodes64 = seg_count64 * 2ULL;
  uint64_t ht_cap64 = 16ULL;
  while (ht_cap64 < max_nodes64 * 2ULL) {
    if (ht_cap64 > 0x7FFFFFF0ULL / 8ULL) return 0;
    ht_cap64 <<= 1;
  }
  if (
    ht_cap64 * 4ULL > 0x7FFFFFF0ULL
    || max_nodes64 * (uint64_t)sizeof(SliceVec3) > 0x7FFFFFF0ULL
    || seg_count64 * (uint64_t)sizeof(ChainEdge) > 0x7FFFFFF0ULL
    || (max_nodes64 + 4ULL) * 4ULL > 0x7FFFFFF0ULL
  ) {
    return 0;
  }
  uint32_t max_nodes = (uint32_t)max_nodes64;
  uint32_t ht_cap = (uint32_t)ht_cap64;

  int32_t *ht_node = (int32_t *)k_malloc(ht_cap * 4u, (uint32_t *)0);
  int64_t *node_qx = (int64_t *)k_malloc(max_nodes * 8u, (uint32_t *)0);
  int64_t *node_qy = (int64_t *)k_malloc(max_nodes * 8u, (uint32_t *)0);
  int64_t *node_qz = (int64_t *)k_malloc(max_nodes * 8u, (uint32_t *)0);
  SliceVec3 *node_pt = (SliceVec3 *)k_malloc(max_nodes * (uint32_t)sizeof(SliceVec3), (uint32_t *)0);
  int32_t *node_deg = (int32_t *)k_malloc(max_nodes * 4u, (uint32_t *)0);
  ChainEdge *edges = (ChainEdge *)k_malloc((uint32_t)seg_count * (uint32_t)sizeof(ChainEdge), (uint32_t *)0);

  if (!ht_node || !node_qx || !node_qy || !node_qz || !node_pt || !node_deg || !edges) {
    k_free(ht_node); k_free(node_qx); k_free(node_qy); k_free(node_qz);
    k_free(node_pt); k_free(node_deg); k_free(edges);
    return 0;
  }
  for (uint32_t i = 0; i < ht_cap; i++) ht_node[i] = -1;
  memset(node_deg, 0, max_nodes * 4u);

  int32_t node_count = 0;
  int32_t edge_count = 0;
  uint32_t ht_mask = ht_cap - 1u;

  double minX = K_D_POS_INF, maxX = K_D_NEG_INF;
  double minY = K_D_POS_INF, maxY = K_D_NEG_INF;
  double minZ = K_D_POS_INF, maxZ = K_D_NEG_INF;

  for (int32_t s = 0; s < seg_count; s++) {
    SliceVec3 pa = segs[s].a;
    SliceVec3 pb = segs[s].b;
    if (pa.x < minX) minX = pa.x; if (pa.x > maxX) maxX = pa.x;
    if (pa.y < minY) minY = pa.y; if (pa.y > maxY) maxY = pa.y;
    if (pa.z < minZ) minZ = pa.z; if (pa.z > maxZ) maxZ = pa.z;
    if (pb.x < minX) minX = pb.x; if (pb.x > maxX) maxX = pb.x;
    if (pb.y < minY) minY = pb.y; if (pb.y > maxY) maxY = pb.y;
    if (pb.z < minZ) minZ = pb.z; if (pb.z > maxZ) maxZ = pb.z;

    int32_t nodes_ab[2];
    SliceVec3 pts_ab[2] = { pa, pb };
    for (int side = 0; side < 2; side++) {
      SliceVec3 p = pts_ab[side];
      int64_t qx = quantize_pt_coord(p.x);
      int64_t qy = quantize_pt_coord(p.y);
      int64_t qz = quantize_pt_coord(p.z);
      uint32_t slot = (uint32_t)(hash_node_key(qx, qy, qz) & ht_mask);
      int32_t found = -1;
      while (ht_node[slot] >= 0) {
        int32_t nid = ht_node[slot];
        if (node_qx[nid] == qx && node_qy[nid] == qy && node_qz[nid] == qz) {
          found = nid;
          break;
        }
        slot = (slot + 1u) & ht_mask;
      }
      if (found < 0) {
        found = node_count++;
        node_qx[found] = qx;
        node_qy[found] = qy;
        node_qz[found] = qz;
        node_pt[found] = p;
        ht_node[slot] = found;
      }
      nodes_ab[side] = found;
    }

    if (nodes_ab[0] == nodes_ab[1]) continue;
    edges[edge_count].a = nodes_ab[0];
    edges[edge_count].b = nodes_ab[1];
    edges[edge_count].visited = 0u;
    node_deg[nodes_ab[0]] += 1;
    node_deg[nodes_ab[1]] += 1;
    edge_count += 1;
  }

  k_free(ht_node);
  k_free(node_qx);
  k_free(node_qy);
  k_free(node_qz);

  /* Build CSR adjacency list in insertion order */
  int32_t *adj_off = (int32_t *)k_malloc((uint32_t)(node_count + 1) * 4u, (uint32_t *)0);
  int32_t *adj_fill = (int32_t *)k_malloc((uint32_t)(node_count + 1) * 4u, (uint32_t *)0);
  int32_t *adj_edges = (int32_t *)k_malloc((uint32_t)(edge_count * 2 + 1) * 4u, (uint32_t *)0);
  int32_t *walk_buf = (int32_t *)k_malloc((uint32_t)(seg_count * 2 + 4) * 4u, (uint32_t *)0);
  int32_t *walk_back = (int32_t *)k_malloc((uint32_t)(seg_count * 2 + 4) * 4u, (uint32_t *)0);

  if (!adj_off || !adj_fill || !adj_edges || !walk_buf || !walk_back) {
    k_free(adj_off); k_free(adj_fill); k_free(adj_edges); k_free(walk_buf); k_free(walk_back);
    k_free(node_pt); k_free(node_deg); k_free(edges);
    return 0;
  }

  adj_off[0] = 0;
  for (int32_t n = 0; n < node_count; n++) {
    adj_off[n + 1] = adj_off[n] + node_deg[n];
    adj_fill[n] = adj_off[n];
  }
  for (int32_t e = 0; e < edge_count; e++) {
    int32_t a = edges[e].a;
    int32_t b = edges[e].b;
    adj_edges[adj_fill[a]++] = e;
    adj_edges[adj_fill[b]++] = e;
  }
  k_free(adj_fill);

  SliceVec3 *pool_pts = (SliceVec3 *)0;
  int32_t pool_len = 0, pool_cap = 0;
  SliceChain *chains = (SliceChain *)0;
  int32_t chain_len = 0, chain_cap = 0;

  /* Walk chains with #689 bidirectional linear-time O(E) traversal */
  for (int32_t e0 = 0; e0 < edge_count; e0++) {
    if (edges[e0].visited) continue;
    int32_t start_node = (node_deg[edges[e0].a] != 2)
      ? edges[e0].a
      : ((node_deg[edges[e0].b] != 2) ? edges[e0].b : edges[e0].a);

    /* Forward walk */
    int32_t fwd_len = 0;
    int32_t fwd_closed = 0;
    int32_t cur = start_node;
    int32_t prev = -1;
    walk_buf[fwd_len++] = cur;
    while (1) {
      int32_t a_start = adj_off[cur];
      int32_t a_end = adj_off[cur + 1];
      int32_t chosen = -1;
      int32_t fallback_to_prev = -1;
      for (int32_t k = a_start; k < a_end; k++) {
        int32_t ce = adj_edges[k];
        if (edges[ce].visited) continue;
        int32_t nxt = (edges[ce].a == cur) ? edges[ce].b : edges[ce].a;
        if (nxt != prev) {
          chosen = ce;
          break;
        }
        if (fallback_to_prev < 0) fallback_to_prev = ce;
      }
      if (chosen < 0) chosen = fallback_to_prev;
      if (chosen < 0) break;

      edges[chosen].visited = 1u;
      int32_t nxt = (edges[chosen].a == cur) ? edges[chosen].b : edges[chosen].a;
      if (nxt == start_node) {
        fwd_closed = 1;
        break;
      }
      walk_buf[fwd_len++] = nxt;
      prev = cur;
      cur = nxt;
      if (fwd_len > seg_count * 2) break;
    }

    if (fwd_closed) {
      int32_t off = pool_len;
      for (int32_t i = 0; i < fwd_len; i++) {
        if (!chain_pts_push(&pool_pts, &pool_len, &pool_cap, node_pt[walk_buf[i]])) goto fail_mem;
      }
      if (!chains_push(&chains, &chain_len, &chain_cap, (SliceChain){ off, fwd_len, 1 })) goto fail_mem;
      continue;
    }

    /* Backward walk from the same start_node (#689) */
    int32_t bwd_len = 0;
    int32_t bwd_closed = 0;
    cur = start_node;
    prev = -1;
    walk_back[bwd_len++] = cur;
    while (1) {
      int32_t a_start = adj_off[cur];
      int32_t a_end = adj_off[cur + 1];
      int32_t chosen = -1;
      int32_t fallback_to_prev = -1;
      for (int32_t k = a_start; k < a_end; k++) {
        int32_t ce = adj_edges[k];
        if (edges[ce].visited) continue;
        int32_t nxt = (edges[ce].a == cur) ? edges[ce].b : edges[ce].a;
        if (nxt != prev) {
          chosen = ce;
          break;
        }
        if (fallback_to_prev < 0) fallback_to_prev = ce;
      }
      if (chosen < 0) chosen = fallback_to_prev;
      if (chosen < 0) break;

      edges[chosen].visited = 1u;
      int32_t nxt = (edges[chosen].a == cur) ? edges[chosen].b : edges[chosen].a;
      if (nxt == start_node) {
        bwd_closed = 1;
        break;
      }
      walk_back[bwd_len++] = nxt;
      prev = cur;
      cur = nxt;
      if (bwd_len > seg_count * 2) break;
    }

    if (bwd_closed) {
      int32_t off1 = pool_len;
      for (int32_t i = 0; i < fwd_len; i++) {
        if (!chain_pts_push(&pool_pts, &pool_len, &pool_cap, node_pt[walk_buf[i]])) goto fail_mem;
      }
      if (!chains_push(&chains, &chain_len, &chain_cap, (SliceChain){ off1, fwd_len, 0 })) goto fail_mem;
      int32_t off2 = pool_len;
      for (int32_t i = 0; i < bwd_len; i++) {
        if (!chain_pts_push(&pool_pts, &pool_len, &pool_cap, node_pt[walk_back[i]])) goto fail_mem;
      }
      if (!chains_push(&chains, &chain_len, &chain_cap, (SliceChain){ off2, bwd_len, 1 })) goto fail_mem;
      continue;
    }

    /* Combine reversed(backward[1..]) + forward */
    int32_t off = pool_len;
    for (int32_t i = bwd_len - 1; i >= 1; i--) {
      if (!chain_pts_push(&pool_pts, &pool_len, &pool_cap, node_pt[walk_back[i]])) goto fail_mem;
    }
    for (int32_t i = 0; i < fwd_len; i++) {
      if (!chain_pts_push(&pool_pts, &pool_len, &pool_cap, node_pt[walk_buf[i]])) goto fail_mem;
    }
    int32_t total_len = (bwd_len - 1) + fwd_len;
    if (!chains_push(&chains, &chain_len, &chain_cap, (SliceChain){ off, total_len, 0 })) goto fail_mem;
  }

  k_free(adj_off); k_free(adj_edges); k_free(walk_buf); k_free(walk_back);
  k_free(node_pt); k_free(node_deg); k_free(edges);

  /* Stitch open chains within stitchTolerance (matching meshSlicing.ts) */
  double diagonal = k_hypot3(maxX - minX, maxY - minY, maxZ - minZ);
  double stitch_tol = k_max(diagonal * SLICE_STITCH_SCALE, SLICE_PT_EPS * 2.0);

  while (1) {
    int32_t best_a = -1, best_b = -1, best_a_end = 0, best_b_end = 0;
    double best_dist = stitch_tol + 1.0;

    for (int32_t i = 0; i < chain_len; i++) {
      if (chains[i].closed || chains[i].len < 2) continue;
      SliceVec3 a_start = pool_pts[chains[i].offset];
      SliceVec3 a_end = pool_pts[chains[i].offset + chains[i].len - 1];
      double self_d = dist3d(a_start, a_end);
      if (self_d <= stitch_tol && self_d < best_dist) {
        best_dist = self_d;
        best_a = i; best_b = i; best_a_end = 0; best_b_end = 1;
      }

      for (int32_t j = i + 1; j < chain_len; j++) {
        if (chains[j].closed || chains[j].len < 2) continue;
        SliceVec3 b_start = pool_pts[chains[j].offset];
        SliceVec3 b_end = pool_pts[chains[j].offset + chains[j].len - 1];
        SliceVec3 a_pts[2] = { a_start, a_end };
        SliceVec3 b_pts[2] = { b_start, b_end };
        for (int ae = 0; ae < 2; ae++) {
          for (int be = 0; be < 2; be++) {
            double d = dist3d(a_pts[ae], b_pts[be]);
            if (d <= stitch_tol && d < best_dist) {
              best_dist = d;
              best_a = i; best_b = j; best_a_end = ae; best_b_end = be;
            }
          }
        }
      }
    }

    if (best_a < 0) break;

    if (best_a == best_b) {
      chains[best_a].closed = 1;
      SliceVec3 first = pool_pts[chains[best_a].offset];
      SliceVec3 last = pool_pts[chains[best_a].offset + chains[best_a].len - 1];
      if (dist3d(first, last) <= SLICE_PT_EPS && chains[best_a].len > 1) {
        chains[best_a].len -= 1;
      }
      continue;
    }

    SliceChain ca = chains[best_a];
    SliceChain cb = chains[best_b];
    int32_t new_off = pool_len;
    int32_t new_len = ca.len + cb.len;

    if (best_a_end == 1 && best_b_end == 0) {
      for (int32_t k = 0; k < ca.len; k++) if (!chain_pts_push(&pool_pts, &pool_len, &pool_cap, pool_pts[ca.offset + k])) { k_free(pool_pts); k_free(chains); return 0; }
      for (int32_t k = 0; k < cb.len; k++) if (!chain_pts_push(&pool_pts, &pool_len, &pool_cap, pool_pts[cb.offset + k])) { k_free(pool_pts); k_free(chains); return 0; }
    } else if (best_a_end == 1 && best_b_end == 1) {
      for (int32_t k = 0; k < ca.len; k++) if (!chain_pts_push(&pool_pts, &pool_len, &pool_cap, pool_pts[ca.offset + k])) { k_free(pool_pts); k_free(chains); return 0; }
      for (int32_t k = cb.len - 1; k >= 0; k--) if (!chain_pts_push(&pool_pts, &pool_len, &pool_cap, pool_pts[cb.offset + k])) { k_free(pool_pts); k_free(chains); return 0; }
    } else if (best_a_end == 0 && best_b_end == 0) {
      for (int32_t k = ca.len - 1; k >= 0; k--) if (!chain_pts_push(&pool_pts, &pool_len, &pool_cap, pool_pts[ca.offset + k])) { k_free(pool_pts); k_free(chains); return 0; }
      for (int32_t k = 0; k < cb.len; k++) if (!chain_pts_push(&pool_pts, &pool_len, &pool_cap, pool_pts[cb.offset + k])) { k_free(pool_pts); k_free(chains); return 0; }
    } else {
      for (int32_t k = 0; k < cb.len; k++) if (!chain_pts_push(&pool_pts, &pool_len, &pool_cap, pool_pts[cb.offset + k])) { k_free(pool_pts); k_free(chains); return 0; }
      for (int32_t k = 0; k < ca.len; k++) if (!chain_pts_push(&pool_pts, &pool_len, &pool_cap, pool_pts[ca.offset + k])) { k_free(pool_pts); k_free(chains); return 0; }
    }

    int32_t closed = dist3d(pool_pts[new_off], pool_pts[new_off + new_len - 1]) <= stitch_tol;
    if (closed && dist3d(pool_pts[new_off], pool_pts[new_off + new_len - 1]) <= SLICE_PT_EPS && new_len > 1) {
      new_len -= 1;
    }
    chains[best_a] = (SliceChain){ new_off, new_len, closed };
    for (int32_t k = best_b; k + 1 < chain_len; k++) chains[k] = chains[k + 1];
    chain_len -= 1;
  }

  /* Count polygons & open chains, emit to SliceOutBuf */
  int32_t poly_count = 0;
  int32_t open_chain_count = 0;
  for (int32_t i = 0; i < chain_len; i++) {
    if (!chains[i].closed) {
      open_chain_count += 1;
    } else if (chains[i].len >= 3) {
      poly_count += 1;
    }
  }

  if (!out_push_meta(out, seg_count)) { k_free(pool_pts); k_free(chains); return 0; }
  if (!out_push_meta(out, open_chain_count)) { k_free(pool_pts); k_free(chains); return 0; }
  if (!out_push_meta(out, poly_count)) { k_free(pool_pts); k_free(chains); return 0; }

  for (int32_t i = 0; i < chain_len; i++) {
    if (!chains[i].closed || chains[i].len < 3) continue;
    int32_t off = chains[i].offset;
    int32_t n = chains[i].len;
    SliceVec3 first = pool_pts[off];
    SliceVec3 last = pool_pts[off + n - 1];
    int32_t snap_last = dist3d(first, last) <= SLICE_PT_EPS;
    int32_t emit_len = snap_last ? n : (n + 1);
    if (!out_push_meta(out, emit_len)) { k_free(pool_pts); k_free(chains); return 0; }
    if (!out_ensure_coords(out, emit_len * 2)) { k_free(pool_pts); k_free(chains); return 0; }
    for (int32_t k = 0; k < n - 1; k++) {
      out->coords[out->coords_len++] = pool_pts[off + k].x;
      out->coords[out->coords_len++] = pool_pts[off + k].y;
    }
    if (snap_last) {
      out->coords[out->coords_len++] = first.x;
      out->coords[out->coords_len++] = first.y;
    } else {
      out->coords[out->coords_len++] = last.x;
      out->coords[out->coords_len++] = last.y;
      out->coords[out->coords_len++] = first.x;
      out->coords[out->coords_len++] = first.y;
    }
  }

  k_free(pool_pts);
  k_free(chains);
  return 1;

fail_mem:
  k_free(adj_off); k_free(adj_edges); k_free(walk_buf); k_free(walk_back);
  k_free(node_pt); k_free(node_deg); k_free(edges);
  k_free(pool_pts); k_free(chains);
  return 0;
}

static void sort_z_order(int32_t *order, const double *zs, int32_t n) {
  for (int32_t i = 0; i < n; i++) order[i] = i;
  for (int32_t i = 1; i < n; i++) {
    int32_t key_idx = order[i];
    double key_z = zs[key_idx];
    int32_t j = i - 1;
    while (j >= 0 && zs[order[j]] > key_z) {
      order[j + 1] = order[j];
      j -= 1;
    }
    order[j + 1] = key_idx;
  }
}

static inline int32_t lower_bound_d(const double *arr, int32_t n, double target) {
  int32_t lo = 0, hi = n;
  while (lo < hi) {
    int32_t mid = lo + ((hi - lo) >> 1);
    if (arr[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

static inline int32_t upper_bound_d(const double *arr, int32_t n, double target) {
  int32_t lo = 0, hi = n;
  while (lo < hi) {
    int32_t mid = lo + ((hi - lo) >> 1);
    if (arr[mid] <= target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

WASM_EXPORT("wasm_slice_mesh_batch")
int32_t wasm_slice_mesh_batch(
  int32_t handle_ptr,
  int32_t z_levels_ptr,
  int32_t z_count
) {
  if (handle_ptr == 0 || z_count <= 0) return 0;
  uint64_t zc64 = (uint64_t)(uint32_t)z_count;
  if ((zc64 + 1ULL) * 8ULL > 0x7FFFFFF0ULL) return 0;
  MeshHandle *h = (MeshHandle *)(uintptr_t)(uint32_t)handle_ptr;
  const double *z_levels = (const double *)(uintptr_t)(uint32_t)z_levels_ptr;

  int32_t *z_order = (int32_t *)k_malloc((uint32_t)z_count * 4u, (uint32_t *)0);
  int32_t *inv_order = (int32_t *)k_malloc((uint32_t)z_count * 4u, (uint32_t *)0);
  double *sorted_zs = (double *)k_malloc((uint32_t)z_count * 8u, (uint32_t *)0);
  int32_t *counts = (int32_t *)k_malloc((uint32_t)(z_count + 1) * 4u, (uint32_t *)0);
  int32_t *offsets = (int32_t *)k_malloc((uint32_t)(z_count + 1) * 4u, (uint32_t *)0);
  int32_t *write_pos = (int32_t *)k_malloc((uint32_t)z_count * 4u, (uint32_t *)0);
  if (!z_order || !inv_order || !sorted_zs || !counts || !offsets || !write_pos) {
    k_free(z_order); k_free(inv_order); k_free(sorted_zs);
    k_free(counts); k_free(offsets); k_free(write_pos);
    return 0;
  }

  sort_z_order(z_order, z_levels, z_count);
  for (int32_t i = 0; i < z_count; i++) {
    sorted_zs[i] = z_levels[z_order[i]];
    inv_order[z_order[i]] = i;
    counts[i] = 0;
  }
  counts[z_count] = 0;

  double batch_min_z = sorted_zs[0];
  double batch_max_z = sorted_zs[z_count - 1];
  double z_pad = 1e-4 * (1.0 + k_max(k_fabs(batch_min_z), k_fabs(batch_max_z)));
  float f_batch_min_z = (float)(batch_min_z - z_pad);
  float f_batch_max_z = (float)(batch_max_z + z_pad);
  v128_t vf_min = wasm_f32x4_splat(f_batch_min_z);
  v128_t vf_max = wasm_f32x4_splat(f_batch_max_z);

  uint32_t T = h->tri_count;
  /* Pass 1: single sweep over triangles binary-searching [triMinZ, triMaxZ] into sorted_zs */
  for (uint32_t t_base = 0; t_base < T; t_base += 4u) {
    v128_t vtmin = wasm_v128_load(h->tri_min_z + t_base);
    v128_t vtmax = wasm_v128_load(h->tri_max_z + t_base);
    v128_t active = wasm_v128_and(wasm_f32x4_ge(vtmax, vf_min), wasm_f32x4_le(vtmin, vf_max));
    int32_t mask = wasm_i32x4_bitmask(active);
    if (mask == 0) continue;

    for (int lane = 0; lane < 4; lane++) {
      if ((mask & (1 << lane)) == 0) continue;
      uint32_t t = t_base + (uint32_t)lane;
      if (t >= T) break;
      double az = (double)h->az[t], bz = (double)h->bz[t], cz = (double)h->cz[t];
      double tmin = (double)h->tri_min_z[t];
      double tmax = (double)h->tri_max_z[t];
      int32_t first_l = lower_bound_d(sorted_zs, z_count, tmin - SLICE_Z_EPS);
      int32_t end_l = upper_bound_d(sorted_zs, z_count, tmax + SLICE_Z_EPS);
      for (int32_t l = first_l; l < end_l; l++) {
        double z = sorted_zs[l];
        double dz0 = az - z, dz1 = bz - z, dz2 = cz - z;
        int32_t above = (dz0 > SLICE_Z_EPS ? 1 : 0) + (dz1 > SLICE_Z_EPS ? 1 : 0) + (dz2 > SLICE_Z_EPS ? 1 : 0);
        int32_t below = (dz0 < -SLICE_Z_EPS ? 1 : 0) + (dz1 < -SLICE_Z_EPS ? 1 : 0) + (dz2 < -SLICE_Z_EPS ? 1 : 0);
        if (above > 0 && below > 0) counts[l] += 1;
      }
    }
  }

  uint64_t total_segs64 = 0ULL;
  offsets[0] = 0;
  for (int32_t i = 0; i < z_count; i++) {
    total_segs64 += (uint64_t)(uint32_t)counts[i];
    if (total_segs64 * (uint64_t)sizeof(SliceSeg) > 0x7FFFFFF0ULL) {
      k_free(z_order); k_free(inv_order); k_free(sorted_zs);
      k_free(counts); k_free(offsets); k_free(write_pos);
      return 0;
    }
    offsets[i + 1] = (int32_t)total_segs64;
    write_pos[i] = offsets[i];
  }
  int32_t total_segs = offsets[z_count];

  SliceSeg *segs = total_segs > 0
    ? (SliceSeg *)k_malloc((uint32_t)total_segs * (uint32_t)sizeof(SliceSeg), (uint32_t *)0)
    : (SliceSeg *)0;
  if (total_segs > 0 && !segs) {
    k_free(z_order); k_free(inv_order); k_free(sorted_zs);
    k_free(counts); k_free(offsets); k_free(write_pos);
    return 0;
  }

  /* Pass 2: single sweep emitting segments into CSR level buckets */
  if (total_segs > 0) {
    for (uint32_t t_base = 0; t_base < T; t_base += 4u) {
      v128_t vtmin = wasm_v128_load(h->tri_min_z + t_base);
      v128_t vtmax = wasm_v128_load(h->tri_max_z + t_base);
      v128_t active = wasm_v128_and(wasm_f32x4_ge(vtmax, vf_min), wasm_f32x4_le(vtmin, vf_max));
      int32_t mask = wasm_i32x4_bitmask(active);
      if (mask == 0) continue;

      for (int lane = 0; lane < 4; lane++) {
        if ((mask & (1 << lane)) == 0) continue;
        uint32_t t = t_base + (uint32_t)lane;
        if (t >= T) break;
        SliceVec3 p0 = { (double)h->ax[t], (double)h->ay[t], (double)h->az[t] };
        SliceVec3 p1 = { (double)h->bx[t], (double)h->by[t], (double)h->bz[t] };
        SliceVec3 p2 = { (double)h->cx[t], (double)h->cy[t], (double)h->cz[t] };
        double tmin = (double)h->tri_min_z[t];
        double tmax = (double)h->tri_max_z[t];
        int32_t first_l = lower_bound_d(sorted_zs, z_count, tmin - SLICE_Z_EPS);
        int32_t end_l = upper_bound_d(sorted_zs, z_count, tmax + SLICE_Z_EPS);
        for (int32_t l = first_l; l < end_l; l++) {
          double z = sorted_zs[l];
          double dz0 = p0.z - z, dz1 = p1.z - z, dz2 = p2.z - z;
          int32_t above = (dz0 > SLICE_Z_EPS ? 1 : 0) + (dz1 > SLICE_Z_EPS ? 1 : 0) + (dz2 > SLICE_Z_EPS ? 1 : 0);
          int32_t below = (dz0 < -SLICE_Z_EPS ? 1 : 0) + (dz1 < -SLICE_Z_EPS ? 1 : 0) + (dz2 < -SLICE_Z_EPS ? 1 : 0);
          if (above == 0 || below == 0) continue;

          SliceVec3 pts[3];
          int32_t npts = 0;
          if (edge_cross_z(p0, p1, z, &pts[npts])) npts++;
          if (edge_cross_z(p1, p2, z, &pts[npts])) npts++;
          if (npts < 2 && edge_cross_z(p2, p0, z, &pts[npts])) npts++;
          if (npts >= 2) {
            int32_t dst = write_pos[l]++;
            segs[dst].a = pts[0];
            segs[dst].b = pts[1];
          }
        }
      }
    }
  }

  SliceOutBuf out = { (int32_t *)0, 0, 0, (double *)0, 0, 0 };
  int ok = 1;
  for (int32_t q = 0; q < z_count; q++) {
    int32_t l = inv_order[q];
    if (!chain_and_emit_level(segs + offsets[l], counts[l], &out)) {
      ok = 0;
      break;
    }
  }

  k_free(segs);
  k_free(z_order);
  k_free(inv_order);
  k_free(sorted_zs);
  k_free(counts);
  k_free(offsets);
  k_free(write_pos);

  if (!ok) {
    k_free(out.meta);
    k_free(out.coords);
    return 0;
  }

  int32_t *hdr = (int32_t *)k_malloc(16u, (uint32_t *)0);
  if (!hdr) {
    k_free(out.meta);
    k_free(out.coords);
    return 0;
  }
  hdr[0] = out.meta_len;
  hdr[1] = out.coords_len;
  hdr[2] = (int32_t)(uintptr_t)out.meta;
  hdr[3] = (int32_t)(uintptr_t)out.coords;
  return (int32_t)(uintptr_t)hdr;
}
