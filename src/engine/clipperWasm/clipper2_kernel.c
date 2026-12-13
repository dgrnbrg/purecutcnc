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
 * Zero-libc, arena-allocated, native-i64 WebAssembly Clipper2 boolean & offset
 * kernel for PureCutCNC.
 *
 * Arithmetic:
 *   - All coordinates are signed 64-bit integers (`int64_t`).
 *   - Cross-products, slope comparisons, and line intersections use 128-bit
 *     integer arithmetic (`__int128`) and exact 192/128-bit binary long division
 *     without compiler-rt libcalls (`__divti3` etc.).
 *   - Transcendental helpers (`sin`, `cos`, `atan2`, `acos`) for round joins
 *     and open-round caps are self-contained in double precision (`< 1e-15`).
 *
 * Memory:
 *   - Bump/arena allocator rooted at `__heap_base`, growing WASM linear memory
 *     only when peak demand exceeds current pages.
 *   - Every exported operation restores the working arena watermark before
 *     returning and `wasm_arena_reset()` resets the arena to `__heap_base`,
 *     guaranteeing zero linear-memory leaks across unbounded calls.
 */

#include <stdint.h>
#include <stddef.h>

#define WASM_EXPORT(name) __attribute__((export_name(name)))

/* -------------------------------------------------------------------------- */
/* Minimal freestanding memory intrinsics (no libc)                           */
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

/* -------------------------------------------------------------------------- */
/* Arena allocator                                                            */
/* -------------------------------------------------------------------------- */

extern unsigned char __heap_base;

static uint32_t g_arena_ptr = 0;

static inline uint32_t arena_base_addr(void) {
  return (uint32_t)(uintptr_t)&__heap_base;
}

static inline void arena_ensure_init(void) {
  if (g_arena_ptr == 0) {
    g_arena_ptr = arena_base_addr();
  }
}

static inline uint32_t arena_mark(void) {
  arena_ensure_init();
  return g_arena_ptr;
}

static inline void arena_restore(uint32_t mark) {
  g_arena_ptr = mark;
}

static void *arena_alloc_bytes(uint32_t bytes) {
  arena_ensure_init();
  uint32_t aligned = (bytes + 15u) & ~15u;
  if (aligned == 0) aligned = 16u;
  uint32_t next = g_arena_ptr + aligned;
  if (next < g_arena_ptr) return (void *)0;
  uint32_t cur_bytes = (uint32_t)__builtin_wasm_memory_size(0) * 65536u;
  if (next > cur_bytes) {
    uint32_t diff = next - cur_bytes;
    uint32_t pages = (diff + 65535u) / 65536u;
    if (__builtin_wasm_memory_grow(0, (int32_t)pages) < 0) {
      return (void *)0;
    }
  }
  void *ptr = (void *)(uintptr_t)g_arena_ptr;
  g_arena_ptr = next;
  return ptr;
}

WASM_EXPORT("wasm_heap_base")
int32_t wasm_heap_base(void) {
  return (int32_t)arena_base_addr();
}

WASM_EXPORT("wasm_arena_used")
int32_t wasm_arena_used(void) {
  arena_ensure_init();
  return (int32_t)(g_arena_ptr - arena_base_addr());
}

WASM_EXPORT("wasm_arena_reset")
void wasm_arena_reset(void) {
  g_arena_ptr = arena_base_addr();
}

WASM_EXPORT("wasm_arena_alloc")
int32_t wasm_arena_alloc(int32_t bytes) {
  if (bytes <= 0) return (int32_t)arena_mark();
  void *p = arena_alloc_bytes((uint32_t)bytes);
  return (int32_t)(uintptr_t)p;
}

/* -------------------------------------------------------------------------- */
/* Freestanding double math & exact 128-bit integer helpers                   */
/* -------------------------------------------------------------------------- */

static const double K_PI = 3.14159265358979323846;
static const double K_HALF_PI = 1.57079632679489661923;
static const double K_TWO_PI = 6.28318530717958647692;

static inline double k_fabs(double x) { return __builtin_fabs(x); }
static inline double k_sqrt(double x) { return __builtin_sqrt(x); }

static inline int64_t k_round_i64(double v) {
  if (v >= 0.0) {
    return (int64_t)(v + 0.5);
  }
  return -(int64_t)(-v + 0.5);
}

/* High-accuracy sin/cos via Cody-Waite range reduction on [-pi/4, pi/4] */
static void k_sincos(double x, double *out_sin, double *out_cos) {
  /* Cody-Waite split of PI/2: C1 + C2 + C3 */
  static const double C1 = 1.5707963267948966;
  static const double C2 = 6.123233995736766e-17;
  double k = __builtin_rint(x * (2.0 / K_PI));
  double r = (x - k * C1) - k * C2;
  double r2 = r * r;

  /* Minimax / Taylor degree-13 sin, degree-14 cos on [-pi/4, pi/4] */
  double s = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362880.0 + r2 * (-1.0 / 39916800.0 + r2 * (1.0 / 6227020800.0)))))));
  double c = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0 + r2 * (1.0 / 40320.0 + r2 * (-1.0 / 3628800.0 + r2 * (1.0 / 479001600.0 - r2 / 87178291200.0))))));

  int32_t q = ((int32_t)k) & 3;
  if (q == 0) {
    *out_sin = s;
    *out_cos = c;
  } else if (q == 1) {
    *out_sin = c;
    *out_cos = -s;
  } else if (q == 2) {
    *out_sin = -s;
    *out_cos = -c;
  } else {
    *out_sin = -c;
    *out_cos = s;
  }
}

/* Accurate atan(z) for z in [0, 1] using rational/polynomial approximation */
static double k_atan_unit(double z) {
  /* Split [0, 1] at tan(pi/8) = 0.41421356237309505 via identity:
     atan(z) = pi/4 + atan((z - 1)/(z + 1)) for z > 0.414213562 */
  double offset = 0.0;
  if (z > 0.41421356237309505) {
    z = (z - 1.0) / (z + 1.0);
    offset = 0.78539816339744830962;
  }
  double z2 = z * z;
  /* Taylor series converges rapidly for |z| <= 0.4142 (0.4142^19 / 19 < 2e-9,
     add two more terms for < 1e-13) */
  double p = z * (1.0 + z2 * (-1.0 / 3.0 + z2 * (1.0 / 5.0 + z2 * (-1.0 / 7.0 + z2 * (1.0 / 9.0 + z2 * (-1.0 / 11.0 + z2 * (1.0 / 13.0 + z2 * (-1.0 / 15.0 + z2 * (1.0 / 17.0 + z2 * (-1.0 / 19.0 + z2 * (1.0 / 21.0 - z2 / 23.0)))))))))));
  return offset + p;
}

static double k_atan2(double y, double x) {
  if (x == 0.0 && y == 0.0) return 0.0;
  double ax = k_fabs(x);
  double ay = k_fabs(y);
  double base;
  if (ax >= ay) {
    base = k_atan_unit(ay / ax);
  } else {
    base = K_HALF_PI - k_atan_unit(ax / ay);
  }
  if (x < 0.0) base = K_PI - base;
  if (y < 0.0) base = -base;
  return base;
}

static double k_acos(double x) {
  if (x <= -1.0) return K_PI;
  if (x >= 1.0) return 0.0;
  return k_atan2(k_sqrt((1.0 - x) * (1.0 + x)), x);
}

typedef __int128 i128_t;
typedef unsigned __int128 u128_t;

static inline u128_t umul64_u128(uint64_t a, uint64_t b) {
  uint64_t al = (uint32_t)a, ah = a >> 32;
  uint64_t bl = (uint32_t)b, bh = b >> 32;
  uint64_t p0 = al * bl;
  uint64_t p1 = al * bh;
  uint64_t p2 = ah * bl;
  uint64_t p3 = ah * bh;
  uint64_t mid = (p0 >> 32) + (uint32_t)p1 + (uint32_t)p2;
  uint64_t lo = (p0 & 0xffffffffULL) | (mid << 32);
  uint64_t hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
  return ((u128_t)hi << 64) | (u128_t)lo;
}

static inline uint64_t abs_i64(int64_t v) {
  return v < 0 ? (uint64_t)(-(v + 1)) + 1u : (uint64_t)v;
}

static inline i128_t smul64_i128(int64_t a, int64_t b) {
  u128_t p = umul64_u128(abs_i64(a), abs_i64(b));
  return ((a < 0) ^ (b < 0)) ? -(i128_t)p : (i128_t)p;
}

static inline i128_t cross_i128(int64_t ax, int64_t ay, int64_t bx, int64_t by) {
  return smul64_i128(ax, by) - smul64_i128(ay, bx);
}

static inline u128_t abs_i128(i128_t v) {
  return v < 0 ? (u128_t)(-(v + 1)) + 1u : (u128_t)v;
}

/* Exact rounded (scale * num / den) via 192-by-128 shift-subtract division.
   Zero compiler-rt libcalls (__udivti3/__divti3/__multi3 never emitted). */
static int64_t mul_div_round_i64(int64_t scale, i128_t num, i128_t den) {
  if (scale == 0 || num == 0 || den == 0) return 0;
  int neg = ((scale < 0) ^ (num < 0) ^ (den < 0)) ? 1 : 0;
  uint64_t s = abs_i64(scale);
  u128_t n = abs_i128(num);
  u128_t d = abs_i128(den);

  /* 192-bit product = s * n = (hi64, mid64, lo64) */
  uint64_t n_lo = (uint64_t)n;
  uint64_t n_hi = (uint64_t)(n >> 64);
  u128_t p0 = umul64_u128(s, n_lo);
  u128_t p1 = umul64_u128(s, n_hi) + (p0 >> 64);
  uint64_t w0 = (uint64_t)p0;
  uint64_t w1 = (uint64_t)p1;
  uint64_t w2 = (uint64_t)(p1 >> 64);

  /* Fast path when numerator fits in 64 bits and d fits in 64 bits */
  if (w2 == 0 && w1 == 0 && d <= (u128_t)0xffffffffffffffffULL) {
    uint64_t d64 = (uint64_t)d;
    uint64_t q = w0 / d64;
    uint64_t r = w0 % d64;
    if (r >= (d64 - r)) q += 1u;
    return neg ? -(int64_t)q : (int64_t)q;
  }

  /* 192-bit by 128-bit binary long division */
  u128_t rem = 0;
  uint64_t q_lo = 0;
  uint64_t q_hi = 0;
  int top_bit = w2 != 0 ? 191 : (w1 != 0 ? 127 : 63);
  for (int bit = top_bit; bit >= 0; bit--) {
    uint64_t cur_bit;
    if (bit >= 128) {
      cur_bit = (w2 >> (bit - 128)) & 1u;
    } else if (bit >= 64) {
      cur_bit = (w1 >> (bit - 64)) & 1u;
    } else {
      cur_bit = (w0 >> bit) & 1u;
    }
    int rem_overflow = (rem >> 127) != 0;
    rem = (rem << 1) | (u128_t)cur_bit;
    if (rem_overflow || rem >= d) {
      rem -= d;
      if (bit < 64) {
        q_lo |= (1ULL << bit);
      } else if (bit < 128) {
        q_hi |= (1ULL << (bit - 64));
      }
    }
  }
  /* Round half away from zero: rem >= ceil(d / 2) <=> rem >= d - rem */
  if (rem >= d - rem) {
    q_lo += 1u;
  }
  (void)q_hi;
  return neg ? -(int64_t)q_lo : (int64_t)q_lo;
}

/* -------------------------------------------------------------------------- */
/* Core polygon containers                                                    */
/* -------------------------------------------------------------------------- */

typedef struct {
  int64_t x;
  int64_t y;
} Point64;

typedef struct {
  int32_t start;
  int32_t len;
  i128_t area2; /* 2 * signed area (128-bit to avoid int64 overflow above ~3e9 coords) */
  int64_t min_x, min_y, max_x, max_y;
} PolySlice;

typedef struct {
  Point64 *pts;
  int32_t pt_count;
  int32_t pt_cap;
  PolySlice *polys;
  int32_t poly_count;
  int32_t poly_cap;
} PolyList;

static void polylist_init(PolyList *pl, int32_t init_pts, int32_t init_polys) {
  pl->pt_count = 0;
  pl->pt_cap = init_pts > 16 ? init_pts : 16;
  pl->pts = (Point64 *)arena_alloc_bytes((uint32_t)pl->pt_cap * (uint32_t)sizeof(Point64));
  pl->poly_count = 0;
  pl->poly_cap = init_polys > 8 ? init_polys : 8;
  pl->polys = (PolySlice *)arena_alloc_bytes((uint32_t)pl->poly_cap * (uint32_t)sizeof(PolySlice));
}

static void polylist_ensure_pts(PolyList *pl, int32_t extra) {
  if (pl->pt_count + extra <= pl->pt_cap) return;
  int32_t next_cap = pl->pt_cap * 2;
  while (next_cap < pl->pt_count + extra) next_cap *= 2;
  Point64 *next = (Point64 *)arena_alloc_bytes((uint32_t)next_cap * (uint32_t)sizeof(Point64));
  memcpy(next, pl->pts, (size_t)pl->pt_count * sizeof(Point64));
  pl->pts = next;
  pl->pt_cap = next_cap;
}

static void polylist_ensure_polys(PolyList *pl, int32_t extra) {
  if (pl->poly_count + extra <= pl->poly_cap) return;
  int32_t next_cap = pl->poly_cap * 2;
  while (next_cap < pl->poly_count + extra) next_cap *= 2;
  PolySlice *next = (PolySlice *)arena_alloc_bytes((uint32_t)next_cap * (uint32_t)sizeof(PolySlice));
  memcpy(next, pl->polys, (size_t)pl->poly_count * sizeof(PolySlice));
  pl->polys = next;
  pl->poly_cap = next_cap;
}

static i128_t compute_area2(const Point64 *pts, int32_t n) {
  if (n < 3) return 0;
  i128_t sum = 0;
  for (int32_t i = 0; i < n; i++) {
    int32_t j = (i + 1 == n) ? 0 : i + 1;
    sum += cross_i128(pts[i].x, pts[i].y, pts[j].x, pts[j].y);
  }
  return sum;
}

static void polylist_push_poly(PolyList *pl, const Point64 *pts, int32_t n) {
  if (n <= 0) return;
  polylist_ensure_pts(pl, n);
  polylist_ensure_polys(pl, 1);
  int32_t start = pl->pt_count;
  memcpy(pl->pts + start, pts, (size_t)n * sizeof(Point64));
  pl->pt_count += n;
  PolySlice *s = &pl->polys[pl->poly_count++];
  s->start = start;
  s->len = n;
  s->area2 = compute_area2(pts, n);
  int64_t minx = pts[0].x, maxx = pts[0].x;
  int64_t miny = pts[0].y, maxy = pts[0].y;
  for (int32_t i = 1; i < n; i++) {
    if (pts[i].x < minx) minx = pts[i].x;
    if (pts[i].x > maxx) maxx = pts[i].x;
    if (pts[i].y < miny) miny = pts[i].y;
    if (pts[i].y > maxy) maxy = pts[i].y;
  }
  s->min_x = minx;
  s->min_y = miny;
  s->max_x = maxx;
  s->max_y = maxy;
}

static void polylist_unpack_i32(PolyList *pl, const int32_t *buf) {
  if (!buf) {
    polylist_init(pl, 16, 4);
    return;
  }
  int32_t count = buf[0];
  if (count <= 0) {
    polylist_init(pl, 16, 4);
    return;
  }
  int32_t total_pts = 0;
  int32_t idx = 1;
  for (int32_t p = 0; p < count; p++) {
    int32_t len = buf[idx++];
    if (len < 0) len = 0;
    total_pts += len;
    idx += len * 2;
  }
  polylist_init(pl, total_pts + 8, count + 4);
  idx = 1;
  for (int32_t p = 0; p < count; p++) {
    int32_t len = buf[idx++];
    if (len <= 0) continue;
    polylist_ensure_pts(pl, len);
    polylist_ensure_polys(pl, 1);
    int32_t start = pl->pt_count;
    int64_t minx = buf[idx], maxx = buf[idx];
    int64_t miny = buf[idx + 1], maxy = buf[idx + 1];
    for (int32_t k = 0; k < len; k++) {
      int64_t x = (int64_t)buf[idx++];
      int64_t y = (int64_t)buf[idx++];
      pl->pts[start + k].x = x;
      pl->pts[start + k].y = y;
      if (x < minx) minx = x;
      if (x > maxx) maxx = x;
      if (y < miny) miny = y;
      if (y > maxy) maxy = y;
    }
    pl->pt_count += len;
    PolySlice *s = &pl->polys[pl->poly_count++];
    s->start = start;
    s->len = len;
    s->area2 = compute_area2(pl->pts + start, len);
    s->min_x = minx;
    s->min_y = miny;
    s->max_x = maxx;
    s->max_y = maxy;
  }
}

static void polylist_unpack_i64(PolyList *pl, const int64_t *buf) {
  if (!buf) {
    polylist_init(pl, 16, 4);
    return;
  }
  int32_t count = (int32_t)buf[0];
  if (count <= 0) {
    polylist_init(pl, 16, 4);
    return;
  }
  int32_t total_pts = 0;
  int32_t idx = 1;
  for (int32_t p = 0; p < count; p++) {
    int32_t len = (int32_t)buf[idx++];
    if (len < 0) len = 0;
    total_pts += len;
    idx += len * 2;
  }
  polylist_init(pl, total_pts + 8, count + 4);
  idx = 1;
  for (int32_t p = 0; p < count; p++) {
    int32_t len = (int32_t)buf[idx++];
    if (len <= 0) continue;
    polylist_ensure_pts(pl, len);
    polylist_ensure_polys(pl, 1);
    int32_t start = pl->pt_count;
    int64_t minx = buf[idx], maxx = buf[idx];
    int64_t miny = buf[idx + 1], maxy = buf[idx + 1];
    for (int32_t k = 0; k < len; k++) {
      int64_t x = buf[idx++];
      int64_t y = buf[idx++];
      pl->pts[start + k].x = x;
      pl->pts[start + k].y = y;
      if (x < minx) minx = x;
      if (x > maxx) maxx = x;
      if (y < miny) miny = y;
      if (y > maxy) maxy = y;
    }
    pl->pt_count += len;
    PolySlice *s = &pl->polys[pl->poly_count++];
    s->start = start;
    s->len = len;
    s->area2 = compute_area2(pl->pts + start, len);
    s->min_x = minx;
    s->min_y = miny;
    s->max_x = maxx;
    s->max_y = maxy;
  }
}

static int32_t *polylist_pack_i32_at_mark(const PolyList *pl, uint32_t dest_mark) {
  int32_t total_i32 = 1;
  for (int32_t i = 0; i < pl->poly_count; i++) {
    total_i32 += 1 + pl->polys[i].len * 2;
  }
  int32_t *tmp = (int32_t *)arena_alloc_bytes((uint32_t)total_i32 * 4u);
  int32_t idx = 0;
  tmp[idx++] = pl->poly_count;
  for (int32_t i = 0; i < pl->poly_count; i++) {
    const PolySlice *s = &pl->polys[i];
    tmp[idx++] = s->len;
    for (int32_t k = 0; k < s->len; k++) {
      tmp[idx++] = (int32_t)pl->pts[s->start + k].x;
      tmp[idx++] = (int32_t)pl->pts[s->start + k].y;
    }
  }
  uint32_t bytes = (uint32_t)total_i32 * 4u;
  uint32_t aligned = (bytes + 15u) & ~15u;
  void *dest = (void *)(uintptr_t)dest_mark;
  memmove(dest, tmp, bytes);
  arena_restore(dest_mark + aligned);
  return (int32_t *)dest;
}

static int64_t *polylist_pack_i64_at_mark(const PolyList *pl, uint32_t dest_mark) {
  int32_t total_i64 = 1;
  for (int32_t i = 0; i < pl->poly_count; i++) {
    total_i64 += 1 + pl->polys[i].len * 2;
  }
  int64_t *tmp = (int64_t *)arena_alloc_bytes((uint32_t)total_i64 * 8u);
  int32_t idx = 0;
  tmp[idx++] = (int64_t)pl->poly_count;
  for (int32_t i = 0; i < pl->poly_count; i++) {
    const PolySlice *s = &pl->polys[i];
    tmp[idx++] = (int64_t)s->len;
    for (int32_t k = 0; k < s->len; k++) {
      tmp[idx++] = pl->pts[s->start + k].x;
      tmp[idx++] = pl->pts[s->start + k].y;
    }
  }
  uint32_t bytes = (uint32_t)total_i64 * 8u;
  uint32_t aligned = (bytes + 7u) & ~7u;
  void *dest = (void *)(uintptr_t)dest_mark;
  memmove(dest, tmp, bytes);
  arena_restore(dest_mark + aligned);
  return (int64_t *)dest;
}

/* -------------------------------------------------------------------------- */
/* Vatti Scanline Polygon Clipping                                            */
/* -------------------------------------------------------------------------- */

enum {
  CLIP_INTERSECTION = 0,
  CLIP_UNION = 1,
  CLIP_DIFFERENCE = 2,
  CLIP_XOR = 3
};

enum {
  FILL_EVEN_ODD = 0,
  FILL_NON_ZERO = 1,
  FILL_POSITIVE = 2,
  FILL_NEGATIVE = 3
};

enum {
  PT_SUBJECT = 0,
  PT_CLIP = 1
};

typedef struct {
  int64_t x, y;
  int32_t next;
  int32_t prev;
} VVertex;

typedef struct {
  int64_t y;
  int64_t min_x;
  int32_t left_v;
  int32_t left_dir;  /* +1 = follow next, -1 = follow prev */
  int32_t right_v;
  int32_t right_dir; /* +1 = follow next, -1 = follow prev */
  int32_t poly_id;
  uint8_t polytype;
} LocalMin;

typedef struct {
  Point64 bot;
  Point64 top;
  int64_t curr_x;
  int64_t top_x;
  double dx;         /* dx / dy (large sentinel for horizontal) */
  int32_t vert_top;
  int32_t dir;       /* +1 = follow next, -1 = follow prev */
  int32_t poly_id;
  int32_t wind_dx;   /* +1 if ascending along prev, -1 if ascending along next */
  int32_t wind_cnt;
  int32_t wind_cnt2;
  int32_t outrec;
  int32_t prev_ael;
  int32_t next_ael;
  uint8_t polytype;
  uint8_t is_horiz;
  uint8_t waiting_top_max;
  uint8_t active;
} ActiveEdge;

typedef struct {
  int64_t x, y;
  int32_t next;
  int32_t prev;
} OutPt;

typedef struct {
  int32_t pts;        /* head OutPt index (front) */
  int32_t front_edge; /* active edge index adding to front */
  int32_t back_edge;  /* active edge index adding to back */
  uint8_t closed;
} OutRec;

typedef struct {
  int32_t e1;
  int32_t e2;
  Point64 pt;
} IntersectNode;

typedef struct {
  int32_t clip_type;
  int32_t subj_fill;
  int32_t clip_fill;
  uint8_t reverse_solution;

  VVertex *verts;
  int32_t vert_count;
  int32_t vert_cap;

  LocalMin *loc_mins;
  int32_t loc_min_count;
  int32_t loc_min_cap;

  int64_t *scanbeam;
  int32_t sb_count;
  int32_t sb_cap;

  ActiveEdge *edges;
  int32_t edge_count;
  int32_t edge_cap;
  int32_t ael_head;

  OutPt *out_pts;
  int32_t out_pt_count;
  int32_t out_pt_cap;

  OutRec *out_recs;
  int32_t out_rec_count;
  int32_t out_rec_cap;

  IntersectNode *isects;
  int32_t isect_count;
  int32_t isect_cap;

  int32_t *sel;
  int32_t sel_cap;

  int32_t next_poly_id;
} VattiCtx;

static void vatti_init(VattiCtx *c, int32_t est_verts, int32_t clip_type, int32_t subj_fill, int32_t clip_fill, uint8_t rev) {
  int32_t vcap = est_verts > 64 ? est_verts + 16 : 64;
  c->clip_type = clip_type;
  c->subj_fill = subj_fill;
  c->clip_fill = clip_fill;
  c->reverse_solution = rev;

  c->vert_cap = vcap;
  c->vert_count = 0;
  c->verts = (VVertex *)arena_alloc_bytes((uint32_t)vcap * (uint32_t)sizeof(VVertex));

  c->loc_min_cap = vcap / 2 + 16;
  c->loc_min_count = 0;
  c->loc_mins = (LocalMin *)arena_alloc_bytes((uint32_t)c->loc_min_cap * (uint32_t)sizeof(LocalMin));

  c->sb_cap = vcap + 16;
  c->sb_count = 0;
  c->scanbeam = (int64_t *)arena_alloc_bytes((uint32_t)c->sb_cap * 8u);

  c->edge_cap = vcap + 16;
  c->edge_count = 0;
  c->edges = (ActiveEdge *)arena_alloc_bytes((uint32_t)c->edge_cap * (uint32_t)sizeof(ActiveEdge));
  c->ael_head = -1;

  c->out_pt_cap = vcap * 2 + 64;
  c->out_pt_count = 0;
  c->out_pts = (OutPt *)arena_alloc_bytes((uint32_t)c->out_pt_cap * (uint32_t)sizeof(OutPt));

  c->out_rec_cap = vcap / 2 + 32;
  c->out_rec_count = 0;
  c->out_recs = (OutRec *)arena_alloc_bytes((uint32_t)c->out_rec_cap * (uint32_t)sizeof(OutRec));

  c->isect_cap = 256;
  c->isect_count = 0;
  c->isects = (IntersectNode *)arena_alloc_bytes((uint32_t)c->isect_cap * (uint32_t)sizeof(IntersectNode));

  c->sel_cap = 128;
  c->sel = (int32_t *)arena_alloc_bytes((uint32_t)c->sel_cap * 4u);

  c->next_poly_id = 1;
}

static void sb_push(VattiCtx *c, int64_t y) {
  if (c->sb_count >= c->sb_cap) {
    int32_t ncap = c->sb_cap * 2;
    int64_t *nb = (int64_t *)arena_alloc_bytes((uint32_t)ncap * 8u);
    memcpy(nb, c->scanbeam, (size_t)c->sb_count * 8u);
    c->scanbeam = nb;
    c->sb_cap = ncap;
  }
  int32_t i = c->sb_count++;
  c->scanbeam[i] = y;
  while (i > 0) {
    int32_t p = (i - 1) >> 1;
    if (c->scanbeam[p] <= c->scanbeam[i]) break;
    int64_t t = c->scanbeam[p];
    c->scanbeam[p] = c->scanbeam[i];
    c->scanbeam[i] = t;
    i = p;
  }
}

static int64_t sb_pop_min(VattiCtx *c) {
  int64_t val = c->scanbeam[0];
  while (c->sb_count > 0 && c->scanbeam[0] == val) {
    c->sb_count--;
    if (c->sb_count > 0) {
      c->scanbeam[0] = c->scanbeam[c->sb_count];
      int32_t i = 0;
      while (1) {
        int32_t l = (i << 1) + 1;
        int32_t r = l + 1;
        int32_t sm = i;
        if (l < c->sb_count && c->scanbeam[l] < c->scanbeam[sm]) sm = l;
        if (r < c->sb_count && c->scanbeam[r] < c->scanbeam[sm]) sm = r;
        if (sm == i) break;
        int64_t t = c->scanbeam[i];
        c->scanbeam[i] = c->scanbeam[sm];
        c->scanbeam[sm] = t;
        i = sm;
      }
    }
  }
  return val;
}

static int32_t alloc_edge(VattiCtx *c) {
  if (c->edge_count >= c->edge_cap) {
    int32_t ncap = c->edge_cap * 2;
    ActiveEdge *ne = (ActiveEdge *)arena_alloc_bytes((uint32_t)ncap * (uint32_t)sizeof(ActiveEdge));
    memcpy(ne, c->edges, (size_t)c->edge_count * sizeof(ActiveEdge));
    c->edges = ne;
    c->edge_cap = ncap;
  }
  return c->edge_count++;
}

static int32_t alloc_outpt(VattiCtx *c, int64_t x, int64_t y) {
  if (c->out_pt_count >= c->out_pt_cap) {
    int32_t ncap = c->out_pt_cap * 2;
    OutPt *np = (OutPt *)arena_alloc_bytes((uint32_t)ncap * (uint32_t)sizeof(OutPt));
    memcpy(np, c->out_pts, (size_t)c->out_pt_count * sizeof(OutPt));
    c->out_pts = np;
    c->out_pt_cap = ncap;
  }
  int32_t idx = c->out_pt_count++;
  c->out_pts[idx].x = x;
  c->out_pts[idx].y = y;
  c->out_pts[idx].next = idx;
  c->out_pts[idx].prev = idx;
  return idx;
}

static int32_t alloc_outrec(VattiCtx *c) {
  if (c->out_rec_count >= c->out_rec_cap) {
    int32_t ncap = c->out_rec_cap * 2;
    OutRec *nr = (OutRec *)arena_alloc_bytes((uint32_t)ncap * (uint32_t)sizeof(OutRec));
    memcpy(nr, c->out_recs, (size_t)c->out_rec_count * sizeof(OutRec));
    c->out_recs = nr;
    c->out_rec_cap = ncap;
  }
  int32_t idx = c->out_rec_count++;
  c->out_recs[idx].pts = -1;
  c->out_recs[idx].front_edge = -1;
  c->out_recs[idx].back_edge = -1;
  c->out_recs[idx].closed = 0;
  return idx;
}

static void push_loc_min(VattiCtx *c, LocalMin lm) {
  if (c->loc_min_count >= c->loc_min_cap) {
    int32_t ncap = c->loc_min_cap * 2;
    LocalMin *nl = (LocalMin *)arena_alloc_bytes((uint32_t)ncap * (uint32_t)sizeof(LocalMin));
    memcpy(nl, c->loc_mins, (size_t)c->loc_min_count * sizeof(LocalMin));
    c->loc_mins = nl;
    c->loc_min_cap = ncap;
  }
  c->loc_mins[c->loc_min_count++] = lm;
}

static void push_isect(VattiCtx *c, int32_t e1, int32_t e2, Point64 pt) {
  if (c->isect_count >= c->isect_cap) {
    int32_t ncap = c->isect_cap * 2;
    IntersectNode *ni = (IntersectNode *)arena_alloc_bytes((uint32_t)ncap * (uint32_t)sizeof(IntersectNode));
    memcpy(ni, c->isects, (size_t)c->isect_count * sizeof(IntersectNode));
    c->isects = ni;
    c->isect_cap = ncap;
  }
  c->isects[c->isect_count].e1 = e1;
  c->isects[c->isect_count].e2 = e2;
  c->isects[c->isect_count].pt = pt;
  c->isect_count++;
}

/* Clean duplicates and collinear/spike vertices from closed polygon. */
static int32_t clean_closed_ring(const Point64 *in, int32_t n, Point64 *out) {
  if (n < 3) return 0;
  int32_t m = 0;
  for (int32_t i = 0; i < n; i++) {
    if (m > 0 && in[i].x == out[m - 1].x && in[i].y == out[m - 1].y) continue;
    out[m++] = in[i];
  }
  while (m > 1 && out[m - 1].x == out[0].x && out[m - 1].y == out[0].y) {
    m--;
  }
  if (m < 3) return 0;

  int changed = 1;
  while (changed && m >= 3) {
    changed = 0;
    int32_t i = 0;
    while (i < m && m >= 3) {
      int32_t prev = (i == 0) ? m - 1 : i - 1;
      int32_t next = (i + 1 == m) ? 0 : i + 1;
      i128_t cr = cross_i128(
        out[i].x - out[prev].x, out[i].y - out[prev].y,
        out[next].x - out[i].x, out[next].y - out[i].y
      );
      if (cr == 0) {
        /* Remove vertex i (collinear or 180-deg spike) */
        for (int32_t k = i; k < m - 1; k++) out[k] = out[k + 1];
        m--;
        changed = 1;
        if (i >= m) i = 0;
      } else {
        i++;
      }
    }
  }
  return m >= 3 ? m : 0;
}

static void vatti_add_paths(VattiCtx *c, const PolyList *pl, uint8_t polytype) {
  if (pl->poly_count == 0) return;
  int32_t max_len = 0;
  for (int32_t i = 0; i < pl->poly_count; i++) {
    if (pl->polys[i].len > max_len) max_len = pl->polys[i].len;
  }
  if (max_len < 3) return;
  Point64 *tmp = (Point64 *)arena_alloc_bytes((uint32_t)max_len * (uint32_t)sizeof(Point64));

  for (int32_t p = 0; p < pl->poly_count; p++) {
    const PolySlice *s = &pl->polys[p];
    int32_t n = clean_closed_ring(pl->pts + s->start, s->len, tmp);
    if (n < 3) continue;

    /* Ensure vertex buffer capacity */
    if (c->vert_count + n > c->vert_cap) {
      int32_t ncap = c->vert_cap * 2;
      while (ncap < c->vert_count + n) ncap *= 2;
      VVertex *nv = (VVertex *)arena_alloc_bytes((uint32_t)ncap * (uint32_t)sizeof(VVertex));
      memcpy(nv, c->verts, (size_t)c->vert_count * sizeof(VVertex));
      c->verts = nv;
      c->vert_cap = ncap;
    }

    int32_t base = c->vert_count;
    for (int32_t i = 0; i < n; i++) {
      c->verts[base + i].x = tmp[i].x;
      c->verts[base + i].y = tmp[i].y;
      c->verts[base + i].next = base + ((i + 1 == n) ? 0 : i + 1);
      c->verts[base + i].prev = base + ((i == 0) ? n - 1 : i - 1);
    }
    c->vert_count += n;

    /* Find a starting vertex where prev->y != cur->y */
    int32_t start = -1;
    for (int32_t i = 0; i < n; i++) {
      int32_t v = base + i;
      if (c->verts[c->verts[v].prev].y != c->verts[v].y) {
        start = v;
        break;
      }
    }
    if (start < 0) continue;

    int32_t cur = start;
    for (int32_t step = 0; step < n; step++) {
      int32_t prev_v = c->verts[cur].prev;
      int32_t next_v = c->verts[cur].next;
      int64_t cy = c->verts[cur].y;
      if (c->verts[prev_v].y > cy) {
        if (c->verts[next_v].y > cy) {
          /* Point local minimum at cur */
          int64_t dxp = c->verts[prev_v].x - c->verts[cur].x;
          int64_t dyp = c->verts[prev_v].y - cy;
          int64_t dxn = c->verts[next_v].x - c->verts[cur].x;
          int64_t dyn = c->verts[next_v].y - cy;
          i128_t cmp = cross_i128(dxp, dyp, dxn, dyn);
          LocalMin lm;
          lm.y = cy;
          lm.min_x = c->verts[cur].x;
          lm.polytype = polytype;
          lm.poly_id = c->next_poly_id++;
          if (cmp <= 0) {
            lm.left_v = cur;
            lm.left_dir = -1; /* follow prev */
            lm.right_v = cur;
            lm.right_dir = 1; /* follow next */
          } else {
            lm.left_v = cur;
            lm.left_dir = 1;
            lm.right_v = cur;
            lm.right_dir = -1;
          }
          push_loc_min(c, lm);
          sb_push(c, cy);
        } else if (c->verts[next_v].y == cy) {
          /* Horizontal plateau cur -> next_v */
          int32_t after = c->verts[next_v].next;
          if (c->verts[after].y > cy) {
            LocalMin lm;
            lm.y = cy;
            lm.polytype = polytype;
            lm.poly_id = c->next_poly_id++;
            if (c->verts[cur].x < c->verts[next_v].x) {
              lm.min_x = c->verts[cur].x;
              lm.left_v = cur;
              lm.left_dir = -1;
              lm.right_v = cur;
              lm.right_dir = 1;
            } else {
              lm.min_x = c->verts[next_v].x;
              lm.left_v = next_v;
              lm.left_dir = 1;
              lm.right_v = next_v;
              lm.right_dir = -1;
            }
            push_loc_min(c, lm);
            sb_push(c, cy);
          }
        }
      }
      cur = c->verts[cur].next;
    }
  }
}

/* Sort local minima by (y ascending, min_x ascending) using iterative bottom-up mergesort */
static void sort_local_minima(VattiCtx *c) {
  int32_t n = c->loc_min_count;
  if (n <= 1) return;
  LocalMin *tmp = (LocalMin *)arena_alloc_bytes((uint32_t)n * (uint32_t)sizeof(LocalMin));
  LocalMin *a = c->loc_mins;
  LocalMin *b = tmp;
  for (int32_t width = 1; width < n; width *= 2) {
    for (int32_t i = 0; i < n; i += 2 * width) {
      int32_t left = i;
      int32_t mid = i + width;
      int32_t right = i + 2 * width;
      if (mid > n) mid = n;
      if (right > n) right = n;
      int32_t p = left, q = mid, k = left;
      while (p < mid && q < right) {
        int take_p = (a[p].y < a[q].y) || (a[p].y == a[q].y && a[p].min_x <= a[q].min_x);
        b[k++] = take_p ? a[p++] : a[q++];
      }
      while (p < mid) b[k++] = a[p++];
      while (q < right) b[k++] = a[q++];
    }
    LocalMin *swp = a;
    a = b;
    b = swp;
  }
  if (a != c->loc_mins) {
    memcpy(c->loc_mins, a, (size_t)n * sizeof(LocalMin));
  }
}

static inline int32_t vert_step(const VattiCtx *c, int32_t v, int32_t dir) {
  return dir > 0 ? c->verts[v].next : c->verts[v].prev;
}

static void setup_edge_segment(VattiCtx *c, ActiveEdge *e, int32_t v_bot, int32_t dir) {
  int32_t v_top = vert_step(c, v_bot, dir);
  e->bot.x = c->verts[v_bot].x;
  e->bot.y = c->verts[v_bot].y;
  e->top.x = c->verts[v_top].x;
  e->top.y = c->verts[v_top].y;
  e->curr_x = e->bot.x;
  e->vert_top = v_top;
  e->dir = dir;
  e->waiting_top_max = 0;
  if (e->top.y == e->bot.y) {
    e->is_horiz = 1;
    e->dx = (e->top.x >= e->bot.x) ? 1e30 : -1e30;
    e->top_x = e->top.x;
  } else {
    e->is_horiz = 0;
    e->dx = (double)(e->top.x - e->bot.x) / (double)(e->top.y - e->bot.y);
    e->top_x = e->top.x;
    sb_push(c, e->top.y);
  }
}

static int64_t calc_top_x(const ActiveEdge *e, int64_t y) {
  if (y == e->top.y) return e->top.x;
  if (y == e->bot.y) return e->bot.x;
  return e->bot.x + mul_div_round_i64(e->top.x - e->bot.x, y - e->bot.y, e->top.y - e->bot.y);
}

static inline int is_even_odd(int32_t fill) {
  return fill == FILL_EVEN_ODD;
}

static inline int fill_satisfied(int32_t fill, int32_t w) {
  switch (fill) {
    case FILL_EVEN_ODD: return (w & 1) != 0;
    case FILL_NON_ZERO: return w != 0;
    case FILL_POSITIVE: return w > 0;
    case FILL_NEGATIVE: return w < 0;
    default: return w != 0;
  }
}

static inline int op_filled(int32_t clip_type, int32_t subj_fill, int32_t clip_fill, int32_t ws, int32_t wc) {
  int sf = fill_satisfied(subj_fill, ws);
  int cf = fill_satisfied(clip_fill, wc);
  switch (clip_type) {
    case CLIP_INTERSECTION: return sf && cf;
    case CLIP_UNION: return sf || cf;
    case CLIP_DIFFERENCE: return sf && !cf;
    case CLIP_XOR: return sf != cf;
    default: return sf;
  }
}

static void edge_side_states(const VattiCtx *c, const ActiveEdge *e, int *out_left, int *out_right) {
  int32_t ws_r, wc_r, ws_l, wc_l;
  if (e->polytype == PT_SUBJECT) {
    ws_r = e->wind_cnt;
    wc_r = e->wind_cnt2;
    ws_l = is_even_odd(c->subj_fill) ? (1 - e->wind_cnt) : (e->wind_cnt - e->wind_dx);
    wc_l = e->wind_cnt2;
  } else {
    ws_r = e->wind_cnt2;
    wc_r = e->wind_cnt;
    ws_l = e->wind_cnt2;
    wc_l = is_even_odd(c->clip_fill) ? (1 - e->wind_cnt) : (e->wind_cnt - e->wind_dx);
  }
  *out_left = op_filled(c->clip_type, c->subj_fill, c->clip_fill, ws_l, wc_l);
  *out_right = op_filled(c->clip_type, c->subj_fill, c->clip_fill, ws_r, wc_r);
}

static inline int is_contributing(const VattiCtx *c, const ActiveEdge *e) {
  int lf, rf;
  edge_side_states(c, e, &lf, &rf);
  return lf != rf;
}

/* True when interior is to the right of e (left boundary of filled output, directed downward) */
static inline int is_left_side_of_output(const VattiCtx *c, const ActiveEdge *e) {
  int lf, rf;
  edge_side_states(c, e, &lf, &rf);
  return !lf && rf;
}

static void outrec_add_pt(VattiCtx *c, int32_t edge_idx, int64_t x, int64_t y) {
  ActiveEdge *e = &c->edges[edge_idx];
  int32_t r = e->outrec;
  if (r < 0) return;
  OutRec *rec = &c->out_recs[r];
  int32_t head = rec->pts;
  int to_front = (rec->front_edge == edge_idx);
  if (head >= 0) {
    int32_t existing = to_front ? head : c->out_pts[head].prev;
    if (c->out_pts[existing].x == x && c->out_pts[existing].y == y) return;
  }
  int32_t np = alloc_outpt(c, x, y);
  if (head < 0) {
    rec->pts = np;
    return;
  }
  int32_t tail = c->out_pts[head].prev;
  c->out_pts[np].next = head;
  c->out_pts[np].prev = tail;
  c->out_pts[head].prev = np;
  c->out_pts[tail].next = np;
  if (to_front) {
    rec->pts = np;
  }
}

static void add_local_min_poly(VattiCtx *c, int32_t e1_idx, int32_t e2_idx, Point64 pt) {
  int32_t r = alloc_outrec(c);
  int32_t op = alloc_outpt(c, pt.x, pt.y);
  c->out_recs[r].pts = op;
  if (is_left_side_of_output(c, &c->edges[e1_idx])) {
    c->out_recs[r].front_edge = e1_idx;
    c->out_recs[r].back_edge = e2_idx;
  } else {
    c->out_recs[r].front_edge = e2_idx;
    c->out_recs[r].back_edge = e1_idx;
  }
  c->edges[e1_idx].outrec = r;
  c->edges[e2_idx].outrec = r;
}

static void add_local_max_poly(VattiCtx *c, int32_t e1_idx, int32_t e2_idx, Point64 pt) {
  int32_t r1 = c->edges[e1_idx].outrec;
  int32_t r2 = c->edges[e2_idx].outrec;
  if (r1 < 0 || r2 < 0) return;

  outrec_add_pt(c, e1_idx, pt.x, pt.y);

  if (r1 == r2) {
    c->out_recs[r1].closed = 1;
    c->out_recs[r1].front_edge = -1;
    c->out_recs[r1].back_edge = -1;
    c->edges[e1_idx].outrec = -1;
    c->edges[e2_idx].outrec = -1;
    return;
  }

  /* Two distinct OutRecs joining at top:
     e1 and e2 meet at pt. One is a front_edge (top is rec.pts) and one is a
     back_edge (top is rec.pts->prev). */
  int32_t r_front, r_back, front_partner, back_partner;
  if (c->out_recs[r1].front_edge == e1_idx) {
    /* e1 is front of r1, e2 is back of r2 */
    r_front = r1;
    r_back = r2;
    front_partner = c->out_recs[r1].back_edge;
    back_partner = c->out_recs[r2].front_edge;
  } else {
    /* e1 is back of r1, e2 is front of r2 */
    r_front = r2;
    r_back = r1;
    front_partner = c->out_recs[r2].back_edge;
    back_partner = c->out_recs[r1].front_edge;
  }

  /* Connect r_back's tail (head_b->prev) -> r_front's head (head_f) */
  int32_t hf = c->out_recs[r_front].pts;
  int32_t tf = c->out_pts[hf].prev;
  int32_t hb = c->out_recs[r_back].pts;
  int32_t tb = c->out_pts[hb].prev;

  c->out_pts[tb].next = hf;
  c->out_pts[hf].prev = tb;
  c->out_pts[tf].next = hb;
  c->out_pts[hb].prev = tf;

  /* Surviving OutRec is r_back (so head = hb, tail = tf):
     - back_partner (which was front of r_back) stays front of r_back!
     - front_partner (which was back of r_front) becomes back of r_back! */
  c->out_recs[r_back].front_edge = back_partner;
  c->out_recs[r_back].back_edge = front_partner;
  if (front_partner >= 0) {
    c->edges[front_partner].outrec = r_back;
  }

  c->out_recs[r_front].pts = -1;
  c->out_recs[r_front].front_edge = -1;
  c->out_recs[r_front].back_edge = -1;
  c->out_recs[r_front].closed = 1;

  c->edges[e1_idx].outrec = -1;
  c->edges[e2_idx].outrec = -1;
}

static void transfer_outrec_edge(VattiCtx *c, int32_t old_edge, int32_t new_edge) {
  int32_t r = c->edges[old_edge].outrec;
  if (r < 0) return;
  if (c->out_recs[r].front_edge == old_edge) c->out_recs[r].front_edge = new_edge;
  if (c->out_recs[r].back_edge == old_edge) c->out_recs[r].back_edge = new_edge;
  c->edges[new_edge].outrec = r;
  c->edges[old_edge].outrec = -1;
}

static void ael_insert_before(VattiCtx *c, int32_t new_e, int32_t before_e) {
  ActiveEdge *ne = &c->edges[new_e];
  if (c->ael_head < 0) {
    ne->prev_ael = -1;
    ne->next_ael = -1;
    c->ael_head = new_e;
    return;
  }
  if (before_e < 0) {
    int32_t tail = c->ael_head;
    while (c->edges[tail].next_ael >= 0) tail = c->edges[tail].next_ael;
    c->edges[tail].next_ael = new_e;
    ne->prev_ael = tail;
    ne->next_ael = -1;
    return;
  }
  int32_t prev = c->edges[before_e].prev_ael;
  ne->prev_ael = prev;
  ne->next_ael = before_e;
  c->edges[before_e].prev_ael = new_e;
  if (prev >= 0) {
    c->edges[prev].next_ael = new_e;
  } else {
    c->ael_head = new_e;
  }
}

static void ael_remove(VattiCtx *c, int32_t e_idx) {
  ActiveEdge *e = &c->edges[e_idx];
  if (!e->active) return;
  e->active = 0;
  if (e->prev_ael >= 0) {
    c->edges[e->prev_ael].next_ael = e->next_ael;
  } else {
    c->ael_head = e->next_ael;
  }
  if (e->next_ael >= 0) {
    c->edges[e->next_ael].prev_ael = e->prev_ael;
  }
  e->prev_ael = -1;
  e->next_ael = -1;
}

/* Swap adjacent pair (e1 directly left of e2) in AEL */
static void ael_swap_adjacent(VattiCtx *c, int32_t e1_idx, int32_t e2_idx) {
  ActiveEdge *e1 = &c->edges[e1_idx];
  ActiveEdge *e2 = &c->edges[e2_idx];
  int32_t prev = e1->prev_ael;
  int32_t next = e2->next_ael;
  if (prev >= 0) c->edges[prev].next_ael = e2_idx;
  else c->ael_head = e2_idx;
  if (next >= 0) c->edges[next].prev_ael = e1_idx;
  e2->prev_ael = prev;
  e2->next_ael = e1_idx;
  e1->prev_ael = e2_idx;
  e1->next_ael = next;
}

static void set_wind_count(VattiCtx *c, int32_t e_idx) {
  ActiveEdge *e = &c->edges[e_idx];
  int32_t fill = (e->polytype == PT_SUBJECT) ? c->subj_fill : c->clip_fill;
  int32_t prev = e->prev_ael;
  while (prev >= 0 && c->edges[prev].polytype != e->polytype) {
    prev = c->edges[prev].prev_ael;
  }
  if (prev < 0) {
    e->wind_cnt = is_even_odd(fill) ? 1 : e->wind_dx;
  } else if (is_even_odd(fill)) {
    e->wind_cnt = (c->edges[prev].wind_cnt == 0) ? 1 : 0;
  } else {
    e->wind_cnt = c->edges[prev].wind_cnt + e->wind_dx;
  }

  /* Other polytype winding count */
  int32_t prev2 = e->prev_ael;
  while (prev2 >= 0 && c->edges[prev2].polytype == e->polytype) {
    prev2 = c->edges[prev2].prev_ael;
  }
  if (prev2 < 0) {
    e->wind_cnt2 = 0;
  } else {
    e->wind_cnt2 = c->edges[prev2].wind_cnt;
  }
}

/* Swap e1 (was left) and e2 (was right) in AEL, update windings and OutRecs */
static void intersect_edges(VattiCtx *c, int32_t e1_idx, int32_t e2_idx, Point64 pt) {
  int e1_was_out = c->edges[e1_idx].outrec >= 0;
  int e2_was_out = c->edges[e2_idx].outrec >= 0;

  /* Perform AEL swap first */
  ael_swap_adjacent(c, e1_idx, e2_idx);

  /* Update winding counts: e2 is now on the LEFT, e1 is now on the RIGHT */
  ActiveEdge *e1 = &c->edges[e1_idx];
  ActiveEdge *e2 = &c->edges[e2_idx];

  if (e1->polytype == e2->polytype) {
    int32_t fill = (e1->polytype == PT_SUBJECT) ? c->subj_fill : c->clip_fill;
    if (is_even_odd(fill)) {
      int32_t tmp = e1->wind_cnt;
      e1->wind_cnt = e2->wind_cnt;
      e2->wind_cnt = tmp;
    } else {
      /* Before swap: M = e1->wind_cnt, R = e2->wind_cnt.
         After swap:  M' = e1->wind_cnt - e1->wind_dx + e2->wind_dx, R' = e2->wind_cnt */
      int32_t old_r = e2->wind_cnt;
      e2->wind_cnt = e1->wind_cnt - e1->wind_dx + e2->wind_dx;
      e1->wind_cnt = old_r;
    }
  } else {
    int32_t e1_fill = (e1->polytype == PT_SUBJECT) ? c->subj_fill : c->clip_fill;
    int32_t e2_fill = (e2->polytype == PT_SUBJECT) ? c->subj_fill : c->clip_fill;
    int32_t w1_left = is_even_odd(e1_fill) ? (1 - e1->wind_cnt) : (e1->wind_cnt - e1->wind_dx);
    (void)e2_fill;
    e1->wind_cnt2 = e2->wind_cnt;
    e2->wind_cnt2 = w1_left;
  }

  /* Note: e2 is now left, e1 is now right */
  int e2_now_out = is_contributing(c, e2);
  int e1_now_out = is_contributing(c, e1);

  if (e1_was_out && e2_was_out) {
    if (!e1_now_out && !e2_now_out) {
      add_local_max_poly(c, e1_idx, e2_idx, pt);
    } else if (e1_now_out && e2_now_out) {
      /* Check whether L is filled (touching) or empty (pinch & reopen) */
      int l_filled, m_filled;
      edge_side_states(c, e2, &l_filled, &m_filled);
      if (!l_filled) {
        add_local_max_poly(c, e1_idx, e2_idx, pt);
        add_local_min_poly(c, e2_idx, e1_idx, pt);
      } else {
        outrec_add_pt(c, e1_idx, pt.x, pt.y);
        outrec_add_pt(c, e2_idx, pt.x, pt.y);
        /* Swap OutRec ownership between e1 and e2 */
        int32_t r1 = e1->outrec;
        int32_t r2 = e2->outrec;
        if (r1 != r2) {
          if (c->out_recs[r1].front_edge == e1_idx) c->out_recs[r1].front_edge = e2_idx;
          if (c->out_recs[r1].back_edge == e1_idx) c->out_recs[r1].back_edge = e2_idx;
          if (c->out_recs[r2].front_edge == e2_idx) c->out_recs[r2].front_edge = e1_idx;
          if (c->out_recs[r2].back_edge == e2_idx) c->out_recs[r2].back_edge = e1_idx;
          e1->outrec = r2;
          e2->outrec = r1;
        }
      }
    }
  } else if (!e1_was_out && !e2_was_out) {
    if (e1_now_out && e2_now_out) {
      add_local_min_poly(c, e2_idx, e1_idx, pt);
    }
  } else if (e1_was_out && !e2_was_out) {
    if (e2_now_out && !e1_now_out) {
      outrec_add_pt(c, e1_idx, pt.x, pt.y);
      transfer_outrec_edge(c, e1_idx, e2_idx);
    }
  } else {
    /* !e1_was_out && e2_was_out */
    if (e1_now_out && !e2_now_out) {
      outrec_add_pt(c, e2_idx, pt.x, pt.y);
      transfer_outrec_edge(c, e2_idx, e1_idx);
    }
  }
}

static int ael_insert_compare(const ActiveEdge *ne, const ActiveEdge *existing) {
  if (ne->curr_x != existing->curr_x) {
    return ne->curr_x < existing->curr_x;
  }
  if (ne->dx != existing->dx) {
    return ne->dx < existing->dx;
  }
  return ne->wind_dx > existing->wind_dx;
}

static void insert_local_minima_at_y(VattiCtx *c, int64_t y, int32_t *lm_cursor) {
  while (*lm_cursor < c->loc_min_count && c->loc_mins[*lm_cursor].y == y) {
    const LocalMin *lm = &c->loc_mins[*lm_cursor];
    (*lm_cursor)++;

    int32_t lb_idx = alloc_edge(c);
    int32_t rb_idx = alloc_edge(c);

    ActiveEdge *lb = &c->edges[lb_idx];
    memset(lb, 0, sizeof(ActiveEdge));
    lb->poly_id = lm->poly_id;
    lb->polytype = lm->polytype;
    lb->wind_dx = (lm->left_dir < 0) ? 1 : -1;
    lb->outrec = -1;
    lb->prev_ael = -1;
    lb->next_ael = -1;
    lb->active = 1;
    setup_edge_segment(c, lb, lm->left_v, lm->left_dir);

    ActiveEdge *rb = &c->edges[rb_idx];
    memset(rb, 0, sizeof(ActiveEdge));
    rb->poly_id = lm->poly_id;
    rb->polytype = lm->polytype;
    rb->wind_dx = (lm->right_dir < 0) ? 1 : -1;
    rb->outrec = -1;
    rb->prev_ael = -1;
    rb->next_ael = -1;
    rb->active = 1;
    setup_edge_segment(c, rb, lm->right_v, lm->right_dir);

    /* Find insertion point in AEL for lb, and insert rb immediately after lb */
    int32_t cur = c->ael_head;
    while (cur >= 0 && !ael_insert_compare(&c->edges[lb_idx], &c->edges[cur])) {
      cur = c->edges[cur].next_ael;
    }
    ael_insert_before(c, lb_idx, cur);
    ael_insert_before(c, rb_idx, c->edges[lb_idx].next_ael);

    set_wind_count(c, lb_idx);
    set_wind_count(c, rb_idx);

    if (is_contributing(c, &c->edges[lb_idx])) {
      add_local_min_poly(c, lb_idx, rb_idx, c->edges[lb_idx].bot);
    }

    /* Advance non-horizontal rb rightwards past any coincident-X edges with smaller dx */
    if (!c->edges[rb_idx].is_horiz) {
      while (1) {
        int32_t nb = c->edges[rb_idx].next_ael;
        if (nb < 0) break;
        if (ael_insert_compare(&c->edges[rb_idx], &c->edges[nb])) break;
        intersect_edges(c, rb_idx, nb, c->edges[rb_idx].bot);
      }
    }
  }
}

static Point64 intersect_segments(const ActiveEdge *e1, const ActiveEdge *e2, int64_t bot_y, int64_t top_y) {
  int64_t dx1 = e1->top.x - e1->bot.x;
  int64_t dy1 = e1->top.y - e1->bot.y;
  int64_t dx2 = e2->top.x - e2->bot.x;
  int64_t dy2 = e2->top.y - e2->bot.y;
  i128_t d = cross_i128(dx1, dy1, dx2, dy2);
  Point64 pt;
  if (d == 0) {
    pt.y = (bot_y + top_y) / 2;
    pt.x = calc_top_x(e1, pt.y);
    return pt;
  }
  i128_t t_num = cross_i128(e2->bot.x - e1->bot.x, e2->bot.y - e1->bot.y, dx2, dy2);
  pt.x = e1->bot.x + mul_div_round_i64(dx1, t_num, d);
  pt.y = e1->bot.y + mul_div_round_i64(dy1, t_num, d);
  if (pt.y < bot_y) {
    pt.y = bot_y;
    pt.x = calc_top_x(e1, bot_y);
  } else if (pt.y > top_y) {
    pt.y = top_y;
    pt.x = calc_top_x(e1, top_y);
  }
  return pt;
}

static void sort_isects(IntersectNode *arr, int32_t n) {
  if (n <= 1) return;
  for (int32_t i = 1; i < n; i++) {
    IntersectNode key = arr[i];
    int32_t j = i - 1;
    while (j >= 0 && (arr[j].pt.y > key.pt.y || (arr[j].pt.y == key.pt.y && arr[j].pt.x > key.pt.x))) {
      arr[j + 1] = arr[j];
      j--;
    }
    arr[j + 1] = key;
  }
}

static void process_intersections(VattiCtx *c, int64_t bot_y, int64_t top_y) {
  if (c->ael_head < 0) return;
  int32_t count = 0;
  for (int32_t e = c->ael_head; e >= 0; e = c->edges[e].next_ael) {
    c->edges[e].top_x = calc_top_x(&c->edges[e], top_y);
    count++;
  }
  if (count < 2) return;
  if (count > c->sel_cap) {
    int32_t ncap = c->sel_cap * 2;
    while (ncap < count) ncap *= 2;
    c->sel = (int32_t *)arena_alloc_bytes((uint32_t)ncap * 4u);
    c->sel_cap = ncap;
  }
  int32_t idx = 0;
  for (int32_t e = c->ael_head; e >= 0; e = c->edges[e].next_ael) {
    c->sel[idx++] = e;
  }

  c->isect_count = 0;
  for (int32_t i = 1; i < count; i++) {
    int32_t key = c->sel[i];
    int32_t j = i - 1;
    while (j >= 0 && c->edges[c->sel[j]].top_x > c->edges[key].top_x) {
      int32_t left_e = c->sel[j];
      Point64 pt = intersect_segments(&c->edges[left_e], &c->edges[key], bot_y, top_y);
      push_isect(c, left_e, key, pt);
      c->sel[j + 1] = c->sel[j];
      j--;
    }
    c->sel[j + 1] = key;
  }

  if (c->isect_count == 0) return;
  sort_isects(c->isects, c->isect_count);

  for (int32_t i = 0; i < c->isect_count; i++) {
    int32_t e1 = c->isects[i].e1;
    int32_t e2 = c->isects[i].e2;
    if (c->edges[e1].next_ael != e2) {
      int32_t found = -1;
      for (int32_t k = i + 1; k < c->isect_count; k++) {
        if (c->edges[c->isects[k].e1].next_ael == c->isects[k].e2) {
          found = k;
          break;
        }
      }
      if (found < 0) continue;
      IntersectNode tmp = c->isects[i];
      c->isects[i] = c->isects[found];
      c->isects[found] = tmp;
      e1 = c->isects[i].e1;
      e2 = c->isects[i].e2;
    }
    intersect_edges(c, e1, e2, c->isects[i].pt);
  }
}

static void process_edges_at_top(VattiCtx *c, int64_t top_y) {
  int32_t e_idx = c->ael_head;
  while (e_idx >= 0) {
    int32_t next_e = c->edges[e_idx].next_ael;
    ActiveEdge *e = &c->edges[e_idx];
    e->curr_x = e->top_x;

    if (!e->is_horiz && !e->waiting_top_max && e->top.y == top_y) {
      int32_t nv = vert_step(c, e->vert_top, e->dir);
      int64_t ny = c->verts[nv].y;
      if (ny > top_y) {
        /* Normal ascending continuation */
        Point64 join_pt = e->top;
        if (e->outrec >= 0) {
          outrec_add_pt(c, e_idx, join_pt.x, join_pt.y);
        }
        setup_edge_segment(c, e, e->vert_top, e->dir);
      } else if (ny == top_y) {
        /* Entering horizontal edge at top_y */
        int32_t nnv = vert_step(c, nv, e->dir);
        int is_top_plateau = (c->verts[nnv].y < top_y);
        if (is_top_plateau && c->verts[e->vert_top].x > c->verts[nv].x) {
          /* Right end of top horizontal plateau waits for left end to sweep across */
          Point64 join_pt = e->top;
          if (e->outrec >= 0) {
            outrec_add_pt(c, e_idx, join_pt.x, join_pt.y);
          }
          e->bot = e->top;
          e->curr_x = e->top.x;
          e->waiting_top_max = 1;
        } else {
          Point64 join_pt = e->top;
          if (e->outrec >= 0) {
            outrec_add_pt(c, e_idx, join_pt.x, join_pt.y);
          }
          setup_edge_segment(c, e, e->vert_top, e->dir);
        }
      } else {
        /* Local maximum at e->vert_top: find partner in AEL */
        int32_t partner = -1;
        for (int32_t p = c->ael_head; p >= 0; p = c->edges[p].next_ael) {
          if (p == e_idx) continue;
          if (c->edges[p].vert_top == e->vert_top) {
            partner = p;
            break;
          }
        }
        if (partner >= 0) {
          /* Determine left_e and right_e in AEL, then swap adjacent across any
             intervening edges (Clipper2 DoMaxima) so winding counts and OutRec
             ownership transfer cleanly before removing the local max pair. */
          int32_t left_e = partner;
          int32_t right_e = e_idx;
          for (int32_t scan = c->edges[e_idx].next_ael; scan >= 0; scan = c->edges[scan].next_ael) {
            if (scan == partner) {
              left_e = e_idx;
              right_e = partner;
              break;
            }
          }
          int32_t anchor_prev = c->edges[left_e].prev_ael;
          while (c->edges[left_e].next_ael != right_e && c->edges[left_e].next_ael >= 0) {
            int32_t nb = c->edges[left_e].next_ael;
            intersect_edges(c, left_e, nb, c->edges[left_e].top);
          }
          if (c->edges[left_e].outrec >= 0 && c->edges[right_e].outrec >= 0) {
            add_local_max_poly(c, left_e, right_e, c->edges[left_e].top);
          }
          ael_remove(c, left_e);
          ael_remove(c, right_e);
          next_e = (anchor_prev >= 0) ? c->edges[anchor_prev].next_ael : c->ael_head;
        } else {
          ael_remove(c, e_idx);
        }
      }
    }
    e_idx = next_e;
  }
}

static void process_horizontals(VattiCtx *c, int64_t y) {
  while (1) {
    int32_t h_idx = -1;
    for (int32_t e = c->ael_head; e >= 0; e = c->edges[e].next_ael) {
      if (c->edges[e].is_horiz) {
        h_idx = e;
        break;
      }
    }
    if (h_idx < 0) break;

    ActiveEdge *h = &c->edges[h_idx];
    int64_t hx1 = h->bot.x;
    int64_t hx2 = h->top.x;
    int32_t nv = vert_step(c, h->vert_top, h->dir);
    int64_t ny = c->verts[nv].y;
    int is_top_max = (ny < y);
    double next_dx = (ny > y) ? (double)(c->verts[nv].x - hx2) / (double)(ny - y) : 0.0;
    int32_t next_vert_v = h->vert_top;

    if (hx2 >= hx1) {
      /* Sweep left to right */
      while (1) {
        int32_t nb = c->edges[h_idx].next_ael;
        if (nb < 0) break;
        ActiveEdge *nbe = &c->edges[nb];
        if (is_top_max && nbe->vert_top == next_vert_v) {
          /* Reached top-plateau local max partner! */
          break;
        }
        if (nbe->curr_x > hx2) break;
        if (nbe->curr_x == hx2) {
          if (is_top_max) {
            /* Only continue past nb if our local-max partner is further right */
            int partner_ahead = 0;
            for (int32_t scan = nbe->next_ael; scan >= 0; scan = c->edges[scan].next_ael) {
              if (c->edges[scan].vert_top == next_vert_v) {
                partner_ahead = 1;
                break;
              }
            }
            if (!partner_ahead) break;
          } else {
            if (nbe->is_horiz) break;
            if (next_dx < nbe->dx) break;
            if (next_dx == nbe->dx && c->edges[h_idx].wind_dx >= nbe->wind_dx) break;
          }
        }
        Point64 pt = { nbe->curr_x, y };
        intersect_edges(c, h_idx, nb, pt);
      }
    } else {
      /* Sweep right to left */
      while (1) {
        int32_t nb = c->edges[h_idx].prev_ael;
        if (nb < 0) break;
        ActiveEdge *nbe = &c->edges[nb];
        if (is_top_max && nbe->vert_top == next_vert_v) {
          break;
        }
        if (nbe->curr_x < hx2) break;
        if (nbe->curr_x == hx2) {
          if (is_top_max) {
            int partner_ahead = 0;
            for (int32_t scan = nbe->prev_ael; scan >= 0; scan = c->edges[scan].prev_ael) {
              if (c->edges[scan].vert_top == next_vert_v) {
                partner_ahead = 1;
                break;
              }
            }
            if (!partner_ahead) break;
          } else {
            if (nbe->is_horiz) break;
            if (next_dx > nbe->dx) break;
            if (next_dx == nbe->dx && c->edges[h_idx].wind_dx <= nbe->wind_dx) break;
          }
        }
        Point64 pt = { nbe->curr_x, y };
        intersect_edges(c, nb, h_idx, pt);
      }
    }

    h = &c->edges[h_idx];
    if (is_top_max) {
      int32_t partner = -1;
      for (int32_t p = c->ael_head; p >= 0; p = c->edges[p].next_ael) {
        if (p == h_idx) continue;
        if (c->edges[p].vert_top == next_vert_v) {
          partner = p;
          break;
        }
      }
      if (partner >= 0) {
        if (h->outrec >= 0 && c->edges[partner].outrec >= 0) {
          add_local_max_poly(c, h_idx, partner, h->top);
        }
        ael_remove(c, h_idx);
        ael_remove(c, partner);
      } else {
        ael_remove(c, h_idx);
      }
    } else {
      if (h->outrec >= 0) {
        outrec_add_pt(c, h_idx, h->top.x, h->top.y);
      }
      setup_edge_segment(c, h, h->vert_top, h->dir);
    }
  }
}

static void vatti_execute(VattiCtx *c, PolyList *out) {
  sort_local_minima(c);
  int32_t lm_cursor = 0;
  int64_t prev_y = 0;
  int has_prev = 0;

  while (c->sb_count > 0) {
    int64_t y = sb_pop_min(c);
    if (has_prev && y > prev_y) {
      process_intersections(c, prev_y, y);
      process_edges_at_top(c, y);
    }
    insert_local_minima_at_y(c, y, &lm_cursor);
    process_horizontals(c, y);
    prev_y = y;
    has_prev = 1;
  }

  /* Extract non-degenerate OutRecs */
  int32_t max_out_pts = 0;
  for (int32_t r = 0; r < c->out_rec_count; r++) {
    if (c->out_recs[r].pts < 0) continue;
    int32_t cnt = 0;
    int32_t start = c->out_recs[r].pts;
    int32_t cur = start;
    do {
      cnt++;
      cur = c->out_pts[cur].next;
    } while (cur != start && cnt <= c->out_pt_count);
    if (cnt > max_out_pts) max_out_pts = cnt;
  }

  polylist_init(out, c->out_pt_count + 16, c->out_rec_count + 8);
  if (max_out_pts < 3) return;
  Point64 *raw = (Point64 *)arena_alloc_bytes((uint32_t)max_out_pts * (uint32_t)sizeof(Point64));
  Point64 *cleaned = (Point64 *)arena_alloc_bytes((uint32_t)max_out_pts * (uint32_t)sizeof(Point64));

  for (int32_t r = 0; r < c->out_rec_count; r++) {
    int32_t start = c->out_recs[r].pts;
    if (start < 0) continue;
    int32_t cnt = 0;
    int32_t cur = start;
    do {
      raw[cnt].x = c->out_pts[cur].x;
      raw[cnt].y = c->out_pts[cur].y;
      cnt++;
      cur = c->out_pts[cur].next;
    } while (cur != start && cnt < max_out_pts);

    int32_t n = clean_closed_ring(raw, cnt, cleaned);
    if (n < 3) continue;
    i128_t area2 = compute_area2(cleaned, n);
    if (area2 == 0) continue;
    if (c->reverse_solution) {
      for (int32_t i = 0; i < n / 2; i++) {
        Point64 t = cleaned[i];
        cleaned[i] = cleaned[n - 1 - i];
        cleaned[n - 1 - i] = t;
      }
    }
    polylist_push_poly(out, cleaned, n);
  }
}

static void clip_polylists(
  int32_t clip_type,
  int32_t subj_fill,
  int32_t clip_fill,
  uint8_t reverse_solution,
  const PolyList *subj,
  const PolyList *clip,
  PolyList *out
) {
  int32_t est = (subj ? subj->pt_count : 0) + (clip ? clip->pt_count : 0);
  if (est == 0 || (subj && subj->poly_count == 0 && (!clip || clip->poly_count == 0))) {
    polylist_init(out, 16, 4);
    return;
  }
  VattiCtx ctx;
  vatti_init(&ctx, est, clip_type, subj_fill, clip_fill, reverse_solution);
  if (subj) vatti_add_paths(&ctx, subj, PT_SUBJECT);
  if (clip) vatti_add_paths(&ctx, clip, PT_CLIP);
  vatti_execute(&ctx, out);
}

/* -------------------------------------------------------------------------- */
/* ClipperOffset                                                              */
/* -------------------------------------------------------------------------- */

enum {
  JOIN_SQUARE = 0,
  JOIN_ROUND = 1,
  JOIN_MITER = 2
};

enum {
  END_OPEN_SQUARE = 0,
  END_OPEN_ROUND = 1,
  END_OPEN_BUTT = 2,
  END_CLOSED_LINE = 3,
  END_CLOSED_POLYGON = 4
};

typedef struct {
  double x;
  double y;
} DVec2;

static DVec2 get_unit_normal(Point64 a, Point64 b) {
  double dx = (double)(b.x - a.x);
  double dy = (double)(b.y - a.y);
  if (dx == 0.0 && dy == 0.0) {
    DVec2 z = { 0.0, 0.0 };
    return z;
  }
  double inv = 1.0 / k_sqrt(dx * dx + dy * dy);
  DVec2 u = { dy * inv, -dx * inv };
  return u;
}

typedef struct {
  Point64 *pts;
  int32_t count;
  int32_t cap;
} PtBuf;

static void ptbuf_init(PtBuf *b, int32_t cap) {
  b->count = 0;
  b->cap = cap > 16 ? cap : 16;
  b->pts = (Point64 *)arena_alloc_bytes((uint32_t)b->cap * (uint32_t)sizeof(Point64));
}

static void ptbuf_push(PtBuf *b, int64_t x, int64_t y) {
  if (b->count >= b->cap) {
    int32_t ncap = b->cap * 2;
    Point64 *np = (Point64 *)arena_alloc_bytes((uint32_t)ncap * (uint32_t)sizeof(Point64));
    memcpy(np, b->pts, (size_t)b->count * sizeof(Point64));
    b->pts = np;
    b->cap = ncap;
  }
  b->pts[b->count].x = x;
  b->pts[b->count].y = y;
  b->count++;
}

typedef struct {
  double delta;
  double miter_lim;
  double steps_per_rad;
  double sin_step;
  double cos_step;
  double sin_a;
  const Point64 *src;
  DVec2 *normals;
  PtBuf *dest;
} OffsetState;

static void do_square(OffsetState *s, int32_t j, int32_t k) {
  double dot = s->normals[k].x * s->normals[j].x + s->normals[k].y * s->normals[j].y;
  double a = k_atan2(s->sin_a, dot) * 0.25;
  double sc, cc;
  k_sincos(a, &sc, &cc);
  double dx = (cc != 0.0) ? (sc / cc) : 0.0;
  ptbuf_push(
    s->dest,
    k_round_i64((double)s->src[j].x + s->delta * (s->normals[k].x - s->normals[k].y * dx)),
    k_round_i64((double)s->src[j].y + s->delta * (s->normals[k].y + s->normals[k].x * dx))
  );
  ptbuf_push(
    s->dest,
    k_round_i64((double)s->src[j].x + s->delta * (s->normals[j].x + s->normals[j].y * dx)),
    k_round_i64((double)s->src[j].y + s->delta * (s->normals[j].y - s->normals[j].x * dx))
  );
}

static void do_miter(OffsetState *s, int32_t j, int32_t k, double r) {
  double q = s->delta / r;
  ptbuf_push(
    s->dest,
    k_round_i64((double)s->src[j].x + (s->normals[k].x + s->normals[j].x) * q),
    k_round_i64((double)s->src[j].y + (s->normals[k].y + s->normals[j].y) * q)
  );
}

static void do_round(OffsetState *s, int32_t j, int32_t k) {
  double dot = s->normals[k].x * s->normals[j].x + s->normals[k].y * s->normals[j].y;
  double a = k_atan2(s->sin_a, dot);
  int32_t steps = (int32_t)k_round_i64(s->steps_per_rad * k_fabs(a));
  if (steps < 1) steps = 1;
  double X = s->normals[k].x;
  double Y = s->normals[k].y;
  for (int32_t i = 0; i < steps; i++) {
    ptbuf_push(
      s->dest,
      k_round_i64((double)s->src[j].x + X * s->delta),
      k_round_i64((double)s->src[j].y + Y * s->delta)
    );
    double X2 = X;
    X = X * s->cos_step - s->sin_step * Y;
    Y = X2 * s->sin_step + Y * s->cos_step;
  }
  ptbuf_push(
    s->dest,
    k_round_i64((double)s->src[j].x + s->normals[j].x * s->delta),
    k_round_i64((double)s->src[j].y + s->normals[j].y * s->delta)
  );
}

static int32_t offset_point(OffsetState *s, int32_t j, int32_t k, int32_t join_type) {
  s->sin_a = s->normals[k].x * s->normals[j].y - s->normals[j].x * s->normals[k].y;
  if (k_fabs(s->sin_a * s->delta) < 1.0) {
    double cos_a = s->normals[k].x * s->normals[j].x + s->normals[j].y * s->normals[k].y;
    if (cos_a > 0.0) {
      ptbuf_push(
        s->dest,
        k_round_i64((double)s->src[j].x + s->normals[k].x * s->delta),
        k_round_i64((double)s->src[j].y + s->normals[k].y * s->delta)
      );
      return k;
    }
  } else if (s->sin_a > 1.0) {
    s->sin_a = 1.0;
  } else if (s->sin_a < -1.0) {
    s->sin_a = -1.0;
  }

  if (s->sin_a * s->delta < 0.0) {
    ptbuf_push(
      s->dest,
      k_round_i64((double)s->src[j].x + s->normals[k].x * s->delta),
      k_round_i64((double)s->src[j].y + s->normals[k].y * s->delta)
    );
    ptbuf_push(s->dest, s->src[j].x, s->src[j].y);
    ptbuf_push(
      s->dest,
      k_round_i64((double)s->src[j].x + s->normals[j].x * s->delta),
      k_round_i64((double)s->src[j].y + s->normals[j].y * s->delta)
    );
  } else if (join_type == JOIN_MITER) {
    double r = 1.0 + (s->normals[j].x * s->normals[k].x + s->normals[j].y * s->normals[k].y);
    if (r >= s->miter_lim) {
      do_miter(s, j, k, r);
    } else {
      do_square(s, j, k);
    }
  } else if (join_type == JOIN_SQUARE) {
    do_square(s, j, k);
  } else {
    do_round(s, j, k);
  }
  return j;
}

static void offset_polylist(
  const PolyList *in,
  int32_t join_type,
  int32_t end_type,
  double delta,
  double miter_limit,
  double arc_tolerance,
  PolyList *out
) {
  if (in->poly_count == 0) {
    polylist_init(out, 16, 4);
    return;
  }
  if (k_fabs(delta) < 1e-9) {
    if (end_type == END_CLOSED_POLYGON) {
      clip_polylists(CLIP_UNION, FILL_NON_ZERO, FILL_NON_ZERO, 0, in, (const PolyList *)0, out);
    } else {
      polylist_init(out, 16, 4);
    }
    return;
  }

  int is_closed = (end_type == END_CLOSED_POLYGON || end_type == END_CLOSED_LINE);

  /* Copy & strip consecutive duplicate vertices (matching ClipperOffset.AddPath) */
  PolyList cleaned_in;
  polylist_init(&cleaned_in, in->pt_count + 8, in->poly_count + 4);
  for (int32_t p = 0; p < in->poly_count; p++) {
    const PolySlice *s = &in->polys[p];
    if (s->len <= 0) continue;
    const Point64 *sp = in->pts + s->start;
    Point64 *buf = (Point64 *)arena_alloc_bytes((uint32_t)s->len * (uint32_t)sizeof(Point64));
    int32_t m = 0;
    for (int32_t i = 0; i < s->len; i++) {
      if (m > 0 && sp[i].x == buf[m - 1].x && sp[i].y == buf[m - 1].y) continue;
      buf[m++] = sp[i];
    }
    if (is_closed && m > 1 && buf[m - 1].x == buf[0].x && buf[m - 1].y == buf[0].y) {
      m--;
    }
    if (end_type == END_CLOSED_POLYGON && m < 3) continue;
    if (end_type != END_CLOSED_POLYGON && m < 1) continue;
    polylist_push_poly(&cleaned_in, buf, m);
  }

  if (cleaned_in.poly_count == 0) {
    polylist_init(out, 16, 4);
    return;
  }

  /* FixOrientations: if outermost closed polygon has negative area, reverse all closed paths */
  if (end_type == END_CLOSED_POLYGON) {
    int32_t lowest_poly = -1;
    int64_t lowest_y = 0;
    int64_t lowest_x = 0;
    for (int32_t p = 0; p < cleaned_in.poly_count; p++) {
      const PolySlice *s = &cleaned_in.polys[p];
      for (int32_t i = 0; i < s->len; i++) {
        Point64 pt = cleaned_in.pts[s->start + i];
        if (lowest_poly < 0 || pt.y > lowest_y || (pt.y == lowest_y && pt.x < lowest_x)) {
          lowest_poly = p;
          lowest_y = pt.y;
          lowest_x = pt.x;
        }
      }
    }
    if (lowest_poly >= 0 && cleaned_in.polys[lowest_poly].area2 < 0) {
      for (int32_t p = 0; p < cleaned_in.poly_count; p++) {
        PolySlice *s = &cleaned_in.polys[p];
        Point64 *pts = cleaned_in.pts + s->start;
        for (int32_t i = 0; i < s->len / 2; i++) {
          Point64 t = pts[i];
          pts[i] = pts[s->len - 1 - i];
          pts[s->len - 1 - i] = t;
        }
        s->area2 = -s->area2;
      }
    }
  }

  OffsetState st;
  st.delta = delta;
  st.miter_lim = (miter_limit > 2.0) ? (2.0 / (miter_limit * miter_limit)) : 0.5;
  double abs_d = k_fabs(delta);
  double y_tol;
  if (arc_tolerance <= 0.0) y_tol = 0.25;
  else if (arc_tolerance > abs_d * 0.25) y_tol = abs_d * 0.25;
  else y_tol = arc_tolerance;

  double cos_arg = 1.0 - y_tol / abs_d;
  if (cos_arg < -1.0) cos_arg = -1.0;
  if (cos_arg > 1.0) cos_arg = 1.0;
  double denom_acos = k_acos(cos_arg);
  double steps = (denom_acos > 1e-12) ? (K_PI / denom_acos) : 4.0;
  if (steps < 4.0) steps = 4.0;
  k_sincos(K_TWO_PI / steps, &st.sin_step, &st.cos_step);
  st.steps_per_rad = steps / K_TWO_PI;
  if (delta < 0.0) st.sin_step = -st.sin_step;

  PolyList raw_polys;
  polylist_init(&raw_polys, cleaned_in.pt_count * 4 + 64, cleaned_in.poly_count * 2 + 4);

  for (int32_t p = 0; p < cleaned_in.poly_count; p++) {
    const PolySlice *s = &cleaned_in.polys[p];
    int32_t len = s->len;
    if (len == 0 || (delta <= 0.0 && (len < 3 || end_type != END_CLOSED_POLYGON))) continue;

    PtBuf dest;
    ptbuf_init(&dest, len * 2 + 16);
    st.src = cleaned_in.pts + s->start;
    st.dest = &dest;

    if (len == 1) {
      if (join_type == JOIN_ROUND || end_type == END_OPEN_ROUND) {
        double X = 1.0, Y = 0.0;
        int32_t isteps = (int32_t)steps;
        if (isteps < 4) isteps = 4;
        for (int32_t j = 1; j <= isteps; j++) {
          ptbuf_push(&dest, k_round_i64((double)st.src[0].x + X * delta), k_round_i64((double)st.src[0].y + Y * delta));
          double X2 = X;
          X = X * st.cos_step - st.sin_step * Y;
          Y = X2 * st.sin_step + Y * st.cos_step;
        }
      } else {
        double X = -1.0, Y = -1.0;
        for (int32_t j = 0; j < 4; j++) {
          ptbuf_push(&dest, k_round_i64((double)st.src[0].x + X * delta), k_round_i64((double)st.src[0].y + Y * delta));
          if (X < 0.0) X = 1.0;
          else if (Y < 0.0) Y = 1.0;
          else X = -1.0;
        }
      }
      polylist_push_poly(&raw_polys, dest.pts, dest.count);
      continue;
    }

    DVec2 *normals = (DVec2 *)arena_alloc_bytes((uint32_t)len * (uint32_t)sizeof(DVec2));
    st.normals = normals;
    for (int32_t j = 0; j < len - 1; j++) {
      normals[j] = get_unit_normal(st.src[j], st.src[j + 1]);
    }
    if (end_type == END_CLOSED_LINE || end_type == END_CLOSED_POLYGON) {
      normals[len - 1] = get_unit_normal(st.src[len - 1], st.src[0]);
    } else {
      normals[len - 1] = normals[len - 2];
    }

    if (end_type == END_CLOSED_POLYGON) {
      int32_t k = len - 1;
      for (int32_t j = 0; j < len; j++) {
        k = offset_point(&st, j, k, join_type);
      }
      polylist_push_poly(&raw_polys, dest.pts, dest.count);
    } else if (end_type == END_CLOSED_LINE) {
      int32_t k = len - 1;
      for (int32_t j = 0; j < len; j++) {
        k = offset_point(&st, j, k, join_type);
      }
      polylist_push_poly(&raw_polys, dest.pts, dest.count);

      ptbuf_init(&dest, len * 2 + 16);
      st.dest = &dest;
      DVec2 n_last = normals[len - 1];
      for (int32_t j = len - 1; j > 0; j--) {
        normals[j].x = -normals[j - 1].x;
        normals[j].y = -normals[j - 1].y;
      }
      normals[0].x = -n_last.x;
      normals[0].y = -n_last.y;
      k = 0;
      for (int32_t j = len - 1; j >= 0; j--) {
        k = offset_point(&st, j, k, join_type);
      }
      polylist_push_poly(&raw_polys, dest.pts, dest.count);
    } else {
      /* Open path */
      int32_t k = 0;
      for (int32_t j = 1; j < len - 1; j++) {
        k = offset_point(&st, j, k, join_type);
      }
      if (end_type == END_OPEN_BUTT) {
        int32_t j = len - 1;
        ptbuf_push(&dest, k_round_i64((double)st.src[j].x + normals[j].x * delta), k_round_i64((double)st.src[j].y + normals[j].y * delta));
        ptbuf_push(&dest, k_round_i64((double)st.src[j].x - normals[j].x * delta), k_round_i64((double)st.src[j].y - normals[j].y * delta));
      } else {
        int32_t j = len - 1;
        k = len - 2;
        st.sin_a = 0.0;
        normals[j].x = -normals[j].x;
        normals[j].y = -normals[j].y;
        if (end_type == END_OPEN_SQUARE) do_square(&st, j, k);
        else do_round(&st, j, k);
      }
      for (int32_t j = len - 1; j > 0; j--) {
        normals[j].x = -normals[j - 1].x;
        normals[j].y = -normals[j - 1].y;
      }
      normals[0].x = -normals[1].x;
      normals[0].y = -normals[1].y;
      k = len - 1;
      for (int32_t j = k - 1; j > 0; j--) {
        k = offset_point(&st, j, k, join_type);
      }
      if (end_type == END_OPEN_BUTT) {
        ptbuf_push(&dest, k_round_i64((double)st.src[0].x - normals[0].x * delta), k_round_i64((double)st.src[0].y - normals[0].y * delta));
        ptbuf_push(&dest, k_round_i64((double)st.src[0].x + normals[0].x * delta), k_round_i64((double)st.src[0].y + normals[0].y * delta));
      } else {
        k = 1;
        st.sin_a = 0.0;
        if (end_type == END_OPEN_SQUARE) do_square(&st, 0, 1);
        else do_round(&st, 0, 1);
      }
      polylist_push_poly(&raw_polys, dest.pts, dest.count);
    }
  }

  if (raw_polys.poly_count == 0) {
    polylist_init(out, 16, 4);
    return;
  }

  if (delta > 0.0) {
    clip_polylists(CLIP_UNION, FILL_POSITIVE, FILL_POSITIVE, 0, &raw_polys, (const PolyList *)0, out);
  } else {
    /* Negative delta: add enclosing CW bounding box, run Union with FILL_NEGATIVE + ReverseSolution, then drop box */
    int64_t minx = raw_polys.polys[0].min_x, maxx = raw_polys.polys[0].max_x;
    int64_t miny = raw_polys.polys[0].min_y, maxy = raw_polys.polys[0].max_y;
    for (int32_t i = 1; i < raw_polys.poly_count; i++) {
      if (raw_polys.polys[i].min_x < minx) minx = raw_polys.polys[i].min_x;
      if (raw_polys.polys[i].max_x > maxx) maxx = raw_polys.polys[i].max_x;
      if (raw_polys.polys[i].min_y < miny) miny = raw_polys.polys[i].min_y;
      if (raw_polys.polys[i].max_y > maxy) maxy = raw_polys.polys[i].max_y;
    }
    Point64 box[4] = {
      { minx - 10, maxy + 10 },
      { maxx + 10, maxy + 10 },
      { maxx + 10, miny - 10 },
      { minx - 10, miny - 10 }
    };
    polylist_push_poly(&raw_polys, box, 4);
    PolyList tmp_out;
    clip_polylists(CLIP_UNION, FILL_NEGATIVE, FILL_NEGATIVE, 1, &raw_polys, (const PolyList *)0, &tmp_out);

    /* Remove the outermost enclosing box (matching box bounds / largest area) */
    polylist_init(out, tmp_out.pt_count + 8, tmp_out.poly_count + 4);
    int32_t box_idx = -1;
    u128_t best_area = 0;
    int has_best = 0;
    for (int32_t i = 0; i < tmp_out.poly_count; i++) {
      const PolySlice *s = &tmp_out.polys[i];
      if (s->min_x <= minx - 10 && s->max_x >= maxx + 10 && s->min_y <= miny - 10 && s->max_y >= maxy + 10) {
        u128_t a = abs_i128(s->area2);
        if (!has_best || a > best_area) {
          best_area = a;
          box_idx = i;
          has_best = 1;
        }
      }
    }
    for (int32_t i = 0; i < tmp_out.poly_count; i++) {
      if (i == box_idx) continue;
      polylist_push_poly(out, tmp_out.pts + tmp_out.polys[i].start, tmp_out.polys[i].len);
    }
  }
}

/* -------------------------------------------------------------------------- */
/* Point-in-polygon & PolyTree region hierarchy extraction                    */
/* -------------------------------------------------------------------------- */

static int32_t point_in_polygon(int64_t px, int64_t py, const Point64 *pts, int32_t n) {
  if (n < 3) return 0;
  int32_t result = 0;
  Point64 ip = pts[0];
  for (int32_t i = 1; i <= n; i++) {
    Point64 ip_next = (i == n) ? pts[0] : pts[i];
    if (ip_next.y == py) {
      if ((ip_next.x == px) || (ip.y == py && ((ip_next.x > px) == (ip.x < px)))) {
        return -1;
      }
    }
    if ((ip.y < py) != (ip_next.y < py)) {
      if (ip.x >= px) {
        if (ip_next.x > px) {
          result = 1 - result;
        } else {
          i128_t d = cross_i128(ip.x - px, ip.y - py, ip_next.x - px, ip_next.y - py);
          if (d == 0) return -1;
          if ((d > 0) == (ip_next.y > ip.y)) result = 1 - result;
        }
      } else {
        if (ip_next.x > px) {
          i128_t d = cross_i128(ip.x - px, ip.y - py, ip_next.x - px, ip_next.y - py);
          if (d == 0) return -1;
          if ((d > 0) == (ip_next.y > ip.y)) result = 1 - result;
        }
      }
    }
    ip = ip_next;
  }
  return result;
}

static int32_t poly_inside_poly(const PolyList *pl, int32_t inner_idx, int32_t outer_idx) {
  const PolySlice *si = &pl->polys[inner_idx];
  const PolySlice *so = &pl->polys[outer_idx];
  if (si->min_x < so->min_x || si->max_x > so->max_x || si->min_y < so->min_y || si->max_y > so->max_y) {
    return 0;
  }
  const Point64 *pi = pl->pts + si->start;
  const Point64 *po = pl->pts + so->start;
  for (int32_t k = 0; k < si->len; k++) {
    int32_t pip = point_in_polygon(pi[k].x, pi[k].y, po, so->len);
    if (pip > 0) return 1;
    if (pip == 0) return 0;
  }
  /* All vertices lie on boundary; test edge midpoint */
  for (int32_t k = 0; k < si->len; k++) {
    int32_t kn = (k + 1 == si->len) ? 0 : k + 1;
    int64_t mx = (pi[k].x / 2) + (pi[kn].x / 2) + ((pi[k].x & 1) & (pi[kn].x & 1));
    int64_t my = (pi[k].y / 2) + (pi[kn].y / 2) + ((pi[k].y & 1) & (pi[kn].y & 1));
    int32_t pip = point_in_polygon(mx, my, po, so->len);
    if (pip > 0) return 1;
    if (pip == 0) return 0;
  }
  return 0;
}

static void compute_polytree_parents(const PolyList *pl, int32_t *parent) {
  int32_t n = pl->poly_count;
  if (n <= 0) return;
  int32_t *order = (int32_t *)arena_alloc_bytes((uint32_t)n * 4u);
  for (int32_t i = 0; i < n; i++) {
    order[i] = i;
    parent[i] = -1;
  }
  for (int32_t i = 1; i < n; i++) {
    int32_t key = order[i];
    u128_t ka = abs_i128(pl->polys[key].area2);
    int32_t j = i - 1;
    while (j >= 0) {
      u128_t ja = abs_i128(pl->polys[order[j]].area2);
      if (ja <= ka) break;
      order[j + 1] = order[j];
      j--;
    }
    order[j + 1] = key;
  }
  for (int32_t oi = 0; oi < n; oi++) {
    int32_t child = order[oi];
    int child_is_hole = (pl->polys[child].area2 < 0);
    for (int32_t oj = oi + 1; oj < n; oj++) {
      int32_t cand = order[oj];
      int cand_is_hole = (pl->polys[cand].area2 < 0);
      if (child_is_hole == cand_is_hole) continue;
      if (poly_inside_poly(pl, child, cand)) {
        parent[child] = cand;
        break;
      }
    }
  }
}

/* Pack PolyList into flat PolyTree regions:
   [regionCount, for each outer: islandCount, outerLen, x0, y0, ..., island0Len, ...] */
static int32_t *pack_polytree_regions_i32_at_mark(const PolyList *pl, uint32_t dest_mark) {
  int32_t n = pl->poly_count;
  if (n == 0) {
    int32_t *res = (int32_t *)(uintptr_t)dest_mark;
    res[0] = 0;
    arena_restore(dest_mark + 16u);
    return res;
  }

  int32_t *parent = (int32_t *)arena_alloc_bytes((uint32_t)n * 4u);
  compute_polytree_parents(pl, parent);

  /* Count outers and compute output size */
  int32_t region_count = 0;
  int32_t total_i32 = 1;
  for (int32_t i = 0; i < n; i++) {
    if (pl->polys[i].area2 <= 0) continue;
    region_count++;
    total_i32 += 2 + pl->polys[i].len * 2; /* islandCount + outerLen + pts */
    for (int32_t h = 0; h < n; h++) {
      if (parent[h] == i && pl->polys[h].area2 < 0) {
        total_i32 += 1 + pl->polys[h].len * 2;
      }
    }
  }

  int32_t *tmp = (int32_t *)arena_alloc_bytes((uint32_t)total_i32 * 4u);
  int32_t idx = 0;
  tmp[idx++] = region_count;
  for (int32_t i = 0; i < n; i++) {
    if (pl->polys[i].area2 <= 0) continue;
    int32_t ic_pos = idx++;
    int32_t ic = 0;
    const PolySlice *so = &pl->polys[i];
    tmp[idx++] = so->len;
    for (int32_t k = 0; k < so->len; k++) {
      tmp[idx++] = (int32_t)pl->pts[so->start + k].x;
      tmp[idx++] = (int32_t)pl->pts[so->start + k].y;
    }
    for (int32_t h = 0; h < n; h++) {
      if (parent[h] == i && pl->polys[h].area2 < 0) {
        ic++;
        const PolySlice *sh = &pl->polys[h];
        tmp[idx++] = sh->len;
        for (int32_t k = 0; k < sh->len; k++) {
          tmp[idx++] = (int32_t)pl->pts[sh->start + k].x;
          tmp[idx++] = (int32_t)pl->pts[sh->start + k].y;
        }
      }
    }
    tmp[ic_pos] = ic;
  }

  uint32_t bytes = (uint32_t)total_i32 * 4u;
  uint32_t aligned = (bytes + 15u) & ~15u;
  void *dest = (void *)(uintptr_t)dest_mark;
  memmove(dest, tmp, bytes);
  arena_restore(dest_mark + aligned);
  return (int32_t *)dest;
}

/* -------------------------------------------------------------------------- */
/* Exported core primitives (i32 & i64)                                       */
/* -------------------------------------------------------------------------- */

WASM_EXPORT("wasm_boolean_i32")
int32_t wasm_boolean_i32(int32_t clip_type, int32_t subj_fill, int32_t clip_fill, int32_t subj_ptr, int32_t clip_ptr) {
  uint32_t mark = arena_mark();
  PolyList subj, clip, out;
  polylist_unpack_i32(&subj, (const int32_t *)(uintptr_t)subj_ptr);
  polylist_unpack_i32(&clip, (const int32_t *)(uintptr_t)clip_ptr);
  clip_polylists(clip_type, subj_fill, clip_fill, 0, &subj, &clip, &out);
  int32_t *res = polylist_pack_i32_at_mark(&out, mark);
  return (int32_t)(uintptr_t)res;
}

WASM_EXPORT("wasm_boolean_i64")
int32_t wasm_boolean_i64(int32_t clip_type, int32_t subj_fill, int32_t clip_fill, int32_t subj_ptr, int32_t clip_ptr) {
  uint32_t mark = arena_mark();
  PolyList subj, clip, out;
  polylist_unpack_i64(&subj, (const int64_t *)(uintptr_t)subj_ptr);
  polylist_unpack_i64(&clip, (const int64_t *)(uintptr_t)clip_ptr);
  clip_polylists(clip_type, subj_fill, clip_fill, 0, &subj, &clip, &out);
  int64_t *res = polylist_pack_i64_at_mark(&out, mark);
  return (int32_t)(uintptr_t)res;
}

WASM_EXPORT("wasm_boolean_polytree_i32")
int32_t wasm_boolean_polytree_i32(int32_t clip_type, int32_t subj_fill, int32_t clip_fill, int32_t subj_ptr, int32_t clip_ptr) {
  uint32_t mark = arena_mark();
  PolyList subj, clip, out;
  polylist_unpack_i32(&subj, (const int32_t *)(uintptr_t)subj_ptr);
  polylist_unpack_i32(&clip, (const int32_t *)(uintptr_t)clip_ptr);
  clip_polylists(clip_type, subj_fill, clip_fill, 0, &subj, &clip, &out);
  int32_t *res = pack_polytree_regions_i32_at_mark(&out, mark);
  return (int32_t)(uintptr_t)res;
}

WASM_EXPORT("wasm_offset_i32")
int32_t wasm_offset_i32(int32_t join_type, int32_t end_type, double delta, double miter_limit, double arc_tolerance, int32_t paths_ptr) {
  uint32_t mark = arena_mark();
  PolyList in, out;
  polylist_unpack_i32(&in, (const int32_t *)(uintptr_t)paths_ptr);
  offset_polylist(&in, join_type, end_type, delta, miter_limit, arc_tolerance, &out);
  int32_t *res = polylist_pack_i32_at_mark(&out, mark);
  return (int32_t)(uintptr_t)res;
}

WASM_EXPORT("wasm_offset_i64")
int32_t wasm_offset_i64(int32_t join_type, int32_t end_type, double delta, double miter_limit, double arc_tolerance, int32_t paths_ptr) {
  uint32_t mark = arena_mark();
  PolyList in, out;
  polylist_unpack_i64(&in, (const int64_t *)(uintptr_t)paths_ptr);
  offset_polylist(&in, join_type, end_type, delta, miter_limit, arc_tolerance, &out);
  int64_t *res = polylist_pack_i64_at_mark(&out, mark);
  return (int32_t)(uintptr_t)res;
}

WASM_EXPORT("wasm_point_in_polygon_i32")
int32_t wasm_point_in_polygon_i32(int32_t x, int32_t y, int32_t paths_ptr) {
  const int32_t *buf = (const int32_t *)(uintptr_t)paths_ptr;
  if (!buf || buf[0] <= 0) return 0;
  int32_t count = buf[0];
  int32_t idx = 1;
  int32_t inside = 0;
  uint32_t mark = arena_mark();
  for (int32_t p = 0; p < count; p++) {
    int32_t len = buf[idx++];
    if (len < 3) {
      idx += len * 2;
      continue;
    }
    Point64 *pts = (Point64 *)arena_alloc_bytes((uint32_t)len * (uint32_t)sizeof(Point64));
    for (int32_t k = 0; k < len; k++) {
      pts[k].x = (int64_t)buf[idx++];
      pts[k].y = (int64_t)buf[idx++];
    }
    int32_t r = point_in_polygon((int64_t)x, (int64_t)y, pts, len);
    arena_restore(mark);
    if (r != 0) inside = !inside;
  }
  return inside;
}

/* -------------------------------------------------------------------------- */
/* Chained In-WASM Pipelines (Zero JS object allocations between stages)      */
/* -------------------------------------------------------------------------- */

/* 1. LinkedRest: batch open-stroke etOpenRound capsules + Union */
WASM_EXPORT("wasm_swept_union_i32")
int32_t wasm_swept_union_i32(int32_t group_count, int32_t radii_ptr, int32_t groups_ptr, double arc_tol) {
  uint32_t mark = arena_mark();
  if (group_count <= 0 || !radii_ptr || !groups_ptr) {
    int32_t *empty = (int32_t *)(uintptr_t)mark;
    empty[0] = 0;
    arena_restore(mark + 8u);
    return (int32_t)(uintptr_t)empty;
  }
  const double *radii = (const double *)(uintptr_t)radii_ptr;
  const int32_t *group_ptrs = (const int32_t *)(uintptr_t)groups_ptr;

  PolyList accum;
  polylist_init(&accum, 256, 32);

  for (int32_t g = 0; g < group_count; g++) {
    double rad = radii[g];
    if (rad <= 1.0) continue;
    PolyList src, swept;
    polylist_unpack_i32(&src, (const int32_t *)(uintptr_t)group_ptrs[g]);
    if (src.poly_count == 0) continue;
    offset_polylist(&src, JOIN_ROUND, END_OPEN_ROUND, rad, 2.0, arc_tol, &swept);
    for (int32_t i = 0; i < swept.poly_count; i++) {
      polylist_push_poly(&accum, swept.pts + swept.polys[i].start, swept.polys[i].len);
    }
  }

  PolyList unioned;
  clip_polylists(CLIP_UNION, FILL_NON_ZERO, FILL_NON_ZERO, 0, &accum, (const PolyList *)0, &unioned);
  int32_t *res = polylist_pack_i32_at_mark(&unioned, mark);
  return (int32_t)(uintptr_t)res;
}

/* 2. LinkedRest: full coverage step (union prev -> dilate crumb -> diff eligible ->
      search dilate -> intersect centres -> reach dilate -> intersect residual).
   Returns packed [allowed_poly_block, remember_poly_block, residual_poly_block] */
WASM_EXPORT("wasm_rest_coverage_step_i32")
int32_t wasm_rest_coverage_step_i32(
  int32_t prev_swept_ptr,
  int32_t eligible_ptr,
  int32_t centres_ptr,
  double tool_radius_scaled,
  double sweep_tol_scaled
) {
  uint32_t mark = arena_mark();
  PolyList prev_swept, eligible, centres;
  polylist_unpack_i32(&prev_swept, (const int32_t *)(uintptr_t)prev_swept_ptr);
  polylist_unpack_i32(&eligible, (const int32_t *)(uintptr_t)eligible_ptr);
  polylist_unpack_i32(&centres, (const int32_t *)(uintptr_t)centres_ptr);

  PolyList covered_union, covered, residual;
  if (prev_swept.poly_count > 0) {
    clip_polylists(CLIP_UNION, FILL_NON_ZERO, FILL_NON_ZERO, 0, &prev_swept, (const PolyList *)0, &covered_union);
    if (sweep_tol_scaled > 1.0 && covered_union.poly_count > 0) {
      offset_polylist(&covered_union, JOIN_ROUND, END_CLOSED_POLYGON, sweep_tol_scaled, 2.0, 1.0, &covered);
    } else {
      covered = covered_union;
    }
  } else {
    polylist_init(&covered, 16, 4);
  }

  if (covered.poly_count > 0) {
    clip_polylists(CLIP_DIFFERENCE, FILL_NON_ZERO, FILL_NON_ZERO, 0, &eligible, &covered, &residual);
  } else {
    residual = eligible;
  }

  PolyList allowed, remember;
  polylist_init(&allowed, 16, 4);
  polylist_init(&remember, 16, 4);

  if (centres.poly_count > 0 && residual.poly_count > 0) {
    PolyList search;
    double search_r = tool_radius_scaled + sweep_tol_scaled;
    if (search_r > 1.0) {
      offset_polylist(&residual, JOIN_ROUND, END_CLOSED_POLYGON, search_r, 2.0, 1.0, &search);
    } else {
      search = residual;
    }
    clip_polylists(CLIP_INTERSECTION, FILL_NON_ZERO, FILL_NON_ZERO, 0, &centres, &search, &allowed);
    if (allowed.poly_count > 0) {
      PolyList reachable;
      if (tool_radius_scaled > 1.0) {
        offset_polylist(&allowed, JOIN_ROUND, END_CLOSED_POLYGON, tool_radius_scaled, 2.0, 1.0, &reachable);
      } else {
        reachable = allowed;
      }
      clip_polylists(CLIP_INTERSECTION, FILL_NON_ZERO, FILL_NON_ZERO, 0, &residual, &reachable, &remember);
    }
  }

  /* Pack 3 sequential PolyLists [allowed, remember, residual] */
  int32_t len_a = 1;
  for (int32_t i = 0; i < allowed.poly_count; i++) len_a += 1 + allowed.polys[i].len * 2;
  int32_t len_m = 1;
  for (int32_t i = 0; i < remember.poly_count; i++) len_m += 1 + remember.polys[i].len * 2;
  int32_t len_r = 1;
  for (int32_t i = 0; i < residual.poly_count; i++) len_r += 1 + residual.polys[i].len * 2;

  int32_t total_i32 = len_a + len_m + len_r;
  int32_t *tmp = (int32_t *)arena_alloc_bytes((uint32_t)total_i32 * 4u);
  int32_t idx = 0;

  const PolyList *lists[3] = { &allowed, &remember, &residual };
  for (int l = 0; l < 3; l++) {
    const PolyList *pl = lists[l];
    tmp[idx++] = pl->poly_count;
    for (int32_t i = 0; i < pl->poly_count; i++) {
      const PolySlice *s = &pl->polys[i];
      tmp[idx++] = s->len;
      for (int32_t k = 0; k < s->len; k++) {
        tmp[idx++] = (int32_t)pl->pts[s->start + k].x;
        tmp[idx++] = (int32_t)pl->pts[s->start + k].y;
      }
    }
  }

  uint32_t bytes = (uint32_t)total_i32 * 4u;
  uint32_t aligned = (bytes + 7u) & ~7u;
  void *dest = (void *)(uintptr_t)mark;
  memmove(dest, tmp, bytes);
  arena_restore(mark + aligned);
  return (int32_t)(uintptr_t)dest;
}

/* 3. RestRegions: 6-attempt back-off erode -> dilate -> union -> bbox component rebuild */
WASM_EXPORT("wasm_split_rest_regions_i32")
int32_t wasm_split_rest_regions_i32(int32_t rest_ptr, double clearance_scaled, double expansion_scaled) {
  uint32_t mark = arena_mark();
  PolyList rest;
  polylist_unpack_i32(&rest, (const int32_t *)(uintptr_t)rest_ptr);
  if (rest.poly_count == 0 || clearance_scaled <= 0.0) {
    int32_t *res = polylist_pack_i32_at_mark(&rest, mark);
    return (int32_t)(uintptr_t)res;
  }

  double active = clearance_scaled;
  PolyList eroded;
  polylist_init(&eroded, 16, 4);
  for (int attempt = 0; attempt < 6; attempt++) {
    double d = -((double)k_round_i64(active));
    if (k_fabs(d) >= 1.0) {
      offset_polylist(&rest, JOIN_MITER, END_CLOSED_POLYGON, d, 2.0, 0.25, &eroded);
      if (eroded.poly_count > 0) break;
    }
    active *= 0.5;
  }

  PolyList split;
  if (eroded.poly_count == 0) {
    split = rest;
  } else {
    PolyList restored;
    double dp = (double)k_round_i64(active);
    offset_polylist(&eroded, JOIN_MITER, END_CLOSED_POLYGON, dp, 2.0, 0.25, &restored);
    if (restored.poly_count > 0) {
      clip_polylists(CLIP_UNION, FILL_NON_ZERO, FILL_NON_ZERO, 0, &restored, (const PolyList *)0, &split);
    } else {
      split = rest;
    }
  }

  /* Rebuild original rest components around each split blob */
  int64_t exp_i = k_round_i64(expansion_scaled);
  PolyList rebuilt;
  polylist_init(&rebuilt, rest.pt_count + 32, rest.poly_count + 8);
  for (int32_t i = 0; i < split.poly_count; i++) {
    const PolySlice *s = &split.polys[i];
    if (s->len <= 0) continue;
    PolyList rect_list, local_rest;
    polylist_init(&rect_list, 8, 2);
    Point64 rect[4] = {
      { s->min_x - exp_i, s->min_y - exp_i },
      { s->max_x + exp_i, s->min_y - exp_i },
      { s->max_x + exp_i, s->max_y + exp_i },
      { s->min_x - exp_i, s->max_y + exp_i }
    };
    polylist_push_poly(&rect_list, rect, 4);
    clip_polylists(CLIP_INTERSECTION, FILL_NON_ZERO, FILL_NON_ZERO, 0, &rest, &rect_list, &local_rest);
    for (int32_t j = 0; j < local_rest.poly_count; j++) {
      polylist_push_poly(&rebuilt, local_rest.pts + local_rest.polys[j].start, local_rest.polys[j].len);
    }
  }

  PolyList rebuilt_union, expanded_rebuilt, missing, combined, final_out;
  clip_polylists(CLIP_UNION, FILL_NON_ZERO, FILL_NON_ZERO, 0, &rebuilt, (const PolyList *)0, &rebuilt_union);

  if (exp_i > 0 && rebuilt_union.poly_count > 0) {
    offset_polylist(&rebuilt_union, JOIN_MITER, END_CLOSED_POLYGON, (double)exp_i, 2.0, 0.25, &expanded_rebuilt);
    clip_polylists(CLIP_DIFFERENCE, FILL_NON_ZERO, FILL_NON_ZERO, 0, &rest, &expanded_rebuilt, &missing);
  } else if (rebuilt_union.poly_count == 0) {
    missing = rest;
  } else {
    clip_polylists(CLIP_DIFFERENCE, FILL_NON_ZERO, FILL_NON_ZERO, 0, &rest, &rebuilt_union, &missing);
  }

  polylist_init(&combined, rebuilt_union.pt_count + missing.pt_count + 8, rebuilt_union.poly_count + missing.poly_count + 4);
  for (int32_t i = 0; i < rebuilt_union.poly_count; i++) {
    polylist_push_poly(&combined, rebuilt_union.pts + rebuilt_union.polys[i].start, rebuilt_union.polys[i].len);
  }
  for (int32_t i = 0; i < missing.poly_count; i++) {
    polylist_push_poly(&combined, missing.pts + missing.polys[i].start, missing.polys[i].len);
  }
  clip_polylists(CLIP_UNION, FILL_NON_ZERO, FILL_NON_ZERO, 0, &combined, (const PolyList *)0, &final_out);
  int32_t *res = polylist_pack_i32_at_mark(&final_out, mark);
  return (int32_t)(uintptr_t)res;
}

/* Helper: build inset regions from PolyList (outers area2 > 0, holes area2 < 0).
   When outer_join != island_join, extracts PolyTree regions (outer + its direct
   child holes only) and offsets/differences each region independently so a
   parent hole's expansion never covers a nested island at depth 3+. */
static void build_inset_step(
  const PolyList *current,
  double delta_scaled,
  int32_t outer_join,
  int32_t island_join,
  PolyList *next_out
) {
  double abs_d = k_fabs(delta_scaled);
  double arc_tol = abs_d * 0.01;
  if (arc_tol < 1.0) arc_tol = 1.0;
  if (arc_tol > 100.0) arc_tol = 100.0;

  if (outer_join == island_join) {
    /* Single ClipperOffset pass handles outers (>0) shrinking & holes (<0) expanding */
    offset_polylist(current, outer_join, END_CLOSED_POLYGON, -delta_scaled, 2.0, arc_tol, next_out);
    return;
  }

  int32_t n = current->poly_count;
  if (n == 0) {
    polylist_init(next_out, 8, 2);
    return;
  }

  int32_t *parent = (int32_t *)arena_alloc_bytes((uint32_t)n * 4u);
  compute_polytree_parents(current, parent);

  polylist_init(next_out, current->pt_count + 16, current->poly_count + 4);

  for (int32_t i = 0; i < n; i++) {
    if (current->polys[i].area2 <= 0) continue;

    PolyList reg_outer, reg_holes;
    polylist_init(&reg_outer, current->polys[i].len + 4, 2);
    polylist_push_poly(&reg_outer, current->pts + current->polys[i].start, current->polys[i].len);

    PolyList inset_outer;
    offset_polylist(&reg_outer, outer_join, END_CLOSED_POLYGON, -delta_scaled, 2.0, arc_tol, &inset_outer);
    if (inset_outer.poly_count == 0) continue;

    int32_t direct_hole_count = 0;
    int32_t direct_hole_pts = 0;
    for (int32_t h = 0; h < n; h++) {
      if (parent[h] == i && current->polys[h].area2 < 0) {
        direct_hole_count++;
        direct_hole_pts += current->polys[h].len;
      }
    }

    if (direct_hole_count == 0) {
      for (int32_t k = 0; k < inset_outer.poly_count; k++) {
        polylist_push_poly(next_out, inset_outer.pts + inset_outer.polys[k].start, inset_outer.polys[k].len);
      }
      continue;
    }

    polylist_init(&reg_holes, direct_hole_pts + 4, direct_hole_count + 2);
    for (int32_t h = 0; h < n; h++) {
      if (parent[h] == i && current->polys[h].area2 < 0) {
        const PolySlice *sh = &current->polys[h];
        Point64 *rev = (Point64 *)arena_alloc_bytes((uint32_t)sh->len * (uint32_t)sizeof(Point64));
        for (int32_t k = 0; k < sh->len; k++) {
          rev[k] = current->pts[sh->start + sh->len - 1 - k];
        }
        polylist_push_poly(&reg_holes, rev, sh->len);
      }
    }

    PolyList exp_holes, reg_diff;
    offset_polylist(&reg_holes, island_join, END_CLOSED_POLYGON, delta_scaled, 2.0, arc_tol, &exp_holes);
    clip_polylists(CLIP_DIFFERENCE, FILL_NON_ZERO, FILL_NON_ZERO, 0, &inset_outer, &exp_holes, &reg_diff);
    for (int32_t k = 0; k < reg_diff.poly_count; k++) {
      polylist_push_poly(next_out, reg_diff.pts + reg_diff.polys[k].start, reg_diff.polys[k].len);
    }
  }
}

/* 4. Iterative inward inset ring loop returning packed ring PolyTrees:
   [ringCount, ring0_polytree..., ring1_polytree...] */
WASM_EXPORT("wasm_inset_ring_loop_i32")
int32_t wasm_inset_ring_loop_i32(
  int32_t base_ptr,
  double initial_inset_scaled,
  double stepover_scaled,
  int32_t max_rings,
  int32_t outer_join,
  int32_t island_join
) {
  uint32_t mark = arena_mark();
  if (max_rings <= 0 || stepover_scaled <= 0.0) {
    int32_t *empty = (int32_t *)(uintptr_t)mark;
    empty[0] = 0;
    arena_restore(mark + 8u);
    return (int32_t)(uintptr_t)empty;
  }

  PolyList base;
  polylist_unpack_i32(&base, (const int32_t *)(uintptr_t)base_ptr);
  if (base.poly_count == 0) {
    int32_t *empty = (int32_t *)(uintptr_t)mark;
    empty[0] = 0;
    arena_restore(mark + 8u);
    return (int32_t)(uintptr_t)empty;
  }

  int32_t out_cap = 4096;
  int32_t out_len = 1; /* reserve index 0 for ringCount */
  int32_t *out_buf = (int32_t *)arena_alloc_bytes((uint32_t)out_cap * 4u);
  int32_t ring_count = 0;

  /* Copy base to a persistent working buffer below temporary step arena */
  PolyList cur;
  polylist_init(&cur, base.pt_count + 8, base.poly_count + 4);
  for (int32_t i = 0; i < base.poly_count; i++) {
    polylist_push_poly(&cur, base.pts + base.polys[i].start, base.polys[i].len);
  }

  for (int32_t ring = 0; ring < max_rings; ring++) {
    double delta = (ring == 0) ? initial_inset_scaled : stepover_scaled;
    uint32_t step_mark = arena_mark();
    PolyList next_pl;
    if (ring == 0 && k_fabs(delta) < 1e-9) {
      next_pl = cur;
    } else {
      build_inset_step(&cur, delta, outer_join, island_join, &next_pl);
    }
    if (next_pl.poly_count == 0) {
      arena_restore(step_mark);
      break;
    }

    uint32_t tree_mark = arena_mark();
    int32_t *tree = pack_polytree_regions_i32_at_mark(&next_pl, tree_mark);
    /* Calculate packed int32 length of this PolyTree */
    int32_t reg_count = tree[0];
    int32_t tree_words = 1;
    for (int32_t r = 0; r < reg_count; r++) {
      int32_t ic = tree[tree_words++];
      int32_t olen = tree[tree_words++];
      tree_words += olen * 2;
      for (int32_t h = 0; h < ic; h++) {
        int32_t hlen = tree[tree_words++];
        tree_words += hlen * 2;
      }
    }

    if (reg_count == 0) {
      arena_restore(step_mark);
      break;
    }

    if (out_len + tree_words > out_cap) {
      int32_t ncap = out_cap * 2;
      while (ncap < out_len + tree_words) ncap *= 2;
      int32_t *nb = (int32_t *)arena_alloc_bytes((uint32_t)ncap * 4u);
      memcpy(nb, out_buf, (size_t)out_len * 4u);
      out_buf = nb;
      out_cap = ncap;
    }
    memcpy(out_buf + out_len, tree, (size_t)tree_words * 4u);
    out_len += tree_words;
    ring_count++;

    /* Save next_pl cleanly before restoring step_mark for next iteration */
    int32_t n_pts = next_pl.pt_count;
    int32_t n_polys = next_pl.poly_count;
    Point64 *saved_pts = (Point64 *)arena_alloc_bytes((uint32_t)n_pts * (uint32_t)sizeof(Point64));
    PolySlice *saved_polys = (PolySlice *)arena_alloc_bytes((uint32_t)n_polys * (uint32_t)sizeof(PolySlice));
    memcpy(saved_pts, next_pl.pts, (size_t)n_pts * sizeof(Point64));
    memcpy(saved_polys, next_pl.polys, (size_t)n_polys * sizeof(PolySlice));

    /* Compact out_buf + saved next_pl down to mark so memory doesn't grow across rings */
    uint32_t out_bytes = (uint32_t)out_len * 4u;
    uint32_t out_aligned = (out_bytes + 15u) & ~15u;
    int32_t *compact_out = (int32_t *)(uintptr_t)mark;
    memmove(compact_out, out_buf, out_bytes);
    out_buf = compact_out;
    out_cap = (int32_t)(out_aligned / 4u);

    uint32_t pts_bytes = (uint32_t)n_pts * (uint32_t)sizeof(Point64);
    uint32_t pts_aligned = (pts_bytes + 15u) & ~15u;
    uint32_t polys_bytes = (uint32_t)n_polys * (uint32_t)sizeof(PolySlice);
    uint32_t polys_aligned = (polys_bytes + 15u) & ~15u;
    cur.pts = (Point64 *)(uintptr_t)(mark + out_aligned);
    memmove(cur.pts, saved_pts, pts_bytes);
    cur.pt_count = n_pts;
    cur.pt_cap = n_pts;
    cur.polys = (PolySlice *)(uintptr_t)(mark + out_aligned + pts_aligned);
    memmove(cur.polys, saved_polys, polys_bytes);
    cur.poly_count = n_polys;
    cur.poly_cap = n_polys;

    arena_restore(mark + out_aligned + pts_aligned + polys_aligned);
  }

  out_buf[0] = ring_count;
  uint32_t final_bytes = (uint32_t)out_len * 4u;
  uint32_t final_aligned = (final_bytes + 15u) & ~15u;
  arena_restore(mark + final_aligned);
  return (int32_t)(uintptr_t)out_buf;
}

/* 5. Chained level inset tree: difference(silhouette, keepOut) -> optional open/close -> insetRingLoop */
WASM_EXPORT("wasm_level_inset_tree_i32")
int32_t wasm_level_inset_tree_i32(
  int32_t silhouette_ptr,
  int32_t keep_out_ptr,
  double decimation_margin_scaled,
  double initial_inset_scaled,
  double stepover_scaled,
  int32_t max_rings,
  int32_t outer_join,
  int32_t island_join
) {
  uint32_t mark = arena_mark();
  PolyList sil, keep_out, clearable;
  polylist_unpack_i32(&sil, (const int32_t *)(uintptr_t)silhouette_ptr);
  polylist_unpack_i32(&keep_out, (const int32_t *)(uintptr_t)keep_out_ptr);

  if (keep_out.poly_count > 0 && decimation_margin_scaled > 1.0) {
    PolyList expanded_ko;
    offset_polylist(&keep_out, JOIN_MITER, END_CLOSED_POLYGON, decimation_margin_scaled, 2.0, 1.0, &expanded_ko);
    clip_polylists(CLIP_DIFFERENCE, FILL_NON_ZERO, FILL_NON_ZERO, 0, &sil, &expanded_ko, &clearable);
  } else if (keep_out.poly_count > 0) {
    clip_polylists(CLIP_DIFFERENCE, FILL_NON_ZERO, FILL_NON_ZERO, 0, &sil, &keep_out, &clearable);
  } else {
    clip_polylists(CLIP_UNION, FILL_NON_ZERO, FILL_NON_ZERO, 0, &sil, (const PolyList *)0, &clearable);
  }

  int32_t *packed_base = polylist_pack_i32_at_mark(&clearable, mark);
  int32_t base_addr = (int32_t)(uintptr_t)packed_base;
  int32_t rings_ptr = wasm_inset_ring_loop_i32(
    base_addr,
    initial_inset_scaled,
    stepover_scaled,
    max_rings,
    outer_join,
    island_join
  );
  /* Move rings_ptr down to mark */
  const int32_t *src = (const int32_t *)(uintptr_t)rings_ptr;
  int32_t ring_count = src[0];
  int32_t words = 1;
  for (int32_t r = 0; r < ring_count; r++) {
    int32_t reg_count = src[words++];
    for (int32_t g = 0; g < reg_count; g++) {
      int32_t ic = src[words++];
      int32_t olen = src[words++];
      words += olen * 2;
      for (int32_t h = 0; h < ic; h++) {
        int32_t hlen = src[words++];
        words += hlen * 2;
      }
    }
  }
  uint32_t bytes = (uint32_t)words * 4u;
  uint32_t aligned = (bytes + 7u) & ~7u;
  void *dest = (void *)(uintptr_t)mark;
  memmove(dest, src, bytes);
  arena_restore(mark + aligned);
  return (int32_t)(uintptr_t)dest;
}
