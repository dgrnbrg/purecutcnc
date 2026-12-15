# INDEX — src/engine/clipper2Wasm/

Vendored upstream Boost-1.0 Clipper2 (`C++17`) compiled to standalone WebAssembly SIMD128 (`clipper2_simd128.wasm`) with a freestanding C++17 shim and transparent JS `clipper-lib` fallback.

## Files
- [`BOOST_LICENSE_1_0.txt`](BOOST_LICENSE_1_0.txt) — Boost Software License 1.0 for vendored upstream Clipper2 (`vendor/clipper2/**`, mirrored in `public/licenses/clipper2-BOOST_LICENSE_1_0.txt`).
- `vendor/clipper2/` — unaltered upstream Clipper2 C++17 headers and sources (`clipper.engine.cpp`, `clipper.offset.cpp`, `clipper.rectclip.cpp`).
- `shim/` — minimal freestanding C++17 header shim (`-isystem` only, zero libc/libstdc++, `constexpr` `numeric_limits` so `WASM_INIT_FUNCS == 0`).
- [`clipper2_wasm.cpp`](clipper2_wasm.cpp) — single-translation-unit freestanding wrapper (`CLIPPER2_HI_PRECISION=0`) defining `extern "C"` memory intrinsics, 32-bin segregated `O(1)` coalescing free-list allocator on `__heap_base`, and packed C ABI exports (`wasm_clipper_boolean`, `wasm_clipper_offset`, `wasm_clipper_point_in_polygon`, `wasm_clipper_area`, `wasm_clipper_free_result`).
- [`clipper2_simd128.wasm`](clipper2_simd128.wasm) — deterministic WASM SIMD128 binary built with `scripts/build-clipper2-wasm.sh` via `scripts/link-wasm-obj.ts`.
- [`index.ts`](index.ts) — capability probe, browser/worker/Node loader (`initClipper2Wasm`), `2^30` coordinate safety check, Clipper1-compatible `PolyTree` / `Offset` adapters, zero-alloc JS `PointInPolygon` / origin-shifted `Area`, and automatic JS `clipper-lib` fallback (`setClipper2WasmDisabledForTest`).
- [`clipper2Wasm.test.ts`](clipper2Wasm.test.ts) — parity suite against `clipper-lib` (booleans, nested island PolyTree, `PointInPolygon`, `Area`, `Offset` `JoinType`/`EndType`/`arcTolerance=0.25`, negative-winding parity, `> 2^30` / `> 2^52` fallback, and heap leak checks).
