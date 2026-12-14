# INDEX — src/engine/meshSimdWasm/

Zero-libc dual-target WebAssembly SIMD128 + Relaxed-SIMD mesh support and batch Z-slicing adapter (Plan D2, Stream `#31`).

## Files
- [`mesh_kernel.c`](mesh_kernel.c) — standalone C kernel (`<wasm_simd128.h>`, 16-byte coalescing block allocator) implementing:
  - Resident SoA triangle mesh handles (`wasm_mesh_create`, `wasm_mesh_free`, `wasm_mesh_byte_size`, `wasm_mesh_build_support`) with 4-wide `TriBlock4` buckets sorted descending by `triMaxZ` and `-Infinity` remainder-lane padding (`1..3`).
  - Double-precision face, edge (`t in [0, 1]` cylinder clamp), and vertex contacts for `flat`, `ball`, `v_bit`, and `tapered_ball_endmill` (including cylindrical shank shoulder), bounded by `<= 1e-6 mm` (`< 0.001 um` cross-ISA FMA variance) and zero downward gouges.
  - Single-sweep multi-Z mesh slicer (`wasm_mesh_slice_batch`) binary-searching `[triMinZ, triMaxZ]` into sorted `zLevels` plus `#689` bidirectional linear-time `O(E)` chain stitching.
- [`mesh_kernel_simd128.wasm`](mesh_kernel_simd128.wasm) — portable SIMD128 binary built with `-msimd128` (baseline for Chrome 91+, Firefox 89+, Safari 16.4+, Node 16+).
- [`mesh_kernel_relaxed.wasm`](mesh_kernel_relaxed.wasm) — Relaxed-SIMD FMA/minmax binary built with `-msimd128 -mrelaxed-simd` (selected when `WebAssembly.validate()` accepts `f32x4.relaxed_madd`, e.g., Chrome 114+, Firefox 144+, Node 22+; Safari and Node 20 fall back transparently to `simd128`).
- [`index.ts`](index.ts) — capability probe (`validateRelaxedSimd`, `setRelaxedSimdValidatorForTest`, `setMeshSimdTierForTest`), static relative URL loading + Node `fs` auto-init, resident handle lifecycle + exact byte accounting (`getMeshSimdMemoryStats`), `sliceMeshBatchAtZsWasm`, `queryExactCutterSupportOneWasm`, and `queryExactCutterSupportBatchWasm`.
- [`meshSimdWasm.test.ts`](meshSimdWasm.test.ts) — cross-tier verification (`relaxed` / `simd128` / `ts`) for remainder-lane `-Infinity` padding, face/edge/vertex/crest/tapered-ball parity (`<= 1e-6 mm`), batch slicing + `#781` open/closed classification + `|Z| > 2000` padding, `#689` 10k-edge linear `cpuRatio`, Relaxed-SIMD fallback, and `workerGeometryCache` `128 MiB` LRU eviction freeing WASM bytes.
