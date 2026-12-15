# INDEX — src/engine/clipper2Wasm/

Vendored upstream Boost-1.0 Clipper2 (`C++17`) compiled to a pure zero-import standalone WebAssembly SIMD128 binary (`clipper2_simd128.wasm`) via pinned `wasi-sdk-35.0` (`wasi-libc` + `noeh` `libc++` + `wasm-ld`) with transparent JS `clipper-lib` fallback.

## Files
- [`BOOST_LICENSE_1_0.txt`](BOOST_LICENSE_1_0.txt) — Boost Software License 1.0 for vendored upstream Clipper2 (`vendor/clipper2/**`, mirrored in `public/licenses/clipper2-BOOST_LICENSE_1_0.txt`).
- `vendor/clipper2/` — unaltered upstream Clipper2 C++17 headers and sources (`clipper.engine.cpp`, `clipper.offset.cpp`, `clipper.rectclip.cpp`).
- [`clipper2_wasm.cpp`](clipper2_wasm.cpp) — single-translation-unit WASM wrapper (`CLIPPER2_HI_PRECISION=0`) defining trap-only abort hooks (keeping zero WASI imports), 32-bin segregated `O(1)` coalescing free-list allocator on `__heap_base`, and packed C ABI exports (`wasm_clipper_boolean`, `wasm_clipper_offset`, `wasm_clipper_point_in_polygon`, `wasm_clipper_area`, `wasm_clipper_free_result`).
- [`clipper2_simd128.wasm`](clipper2_simd128.wasm) — deterministic zero-import WASM SIMD128 binary built with `scripts/build-clipper2-wasm.sh` via `wasi-sdk-35.0` (`wasm-ld`).
- [`index.ts`](index.ts) — capability probe, browser/worker/Node loader (`initClipper2Wasm`), `2^30` coordinate safety check, Clipper1-compatible `PolyTree` / `Offset` adapters, zero-alloc JS `PointInPolygon` / origin-shifted `Area`, and automatic JS `clipper-lib` fallback (`setClipper2WasmDisabledForTest`).
- [`clipper2Wasm.test.ts`](clipper2Wasm.test.ts) — parity suite against `clipper-lib` (booleans, nested island PolyTree, `PointInPolygon`, `Area`, `Offset` `JoinType`/`EndType`/`arcTolerance=0.25`, negative-winding parity, `> 2^30` / `> 2^52` fallback, and heap leak checks).
