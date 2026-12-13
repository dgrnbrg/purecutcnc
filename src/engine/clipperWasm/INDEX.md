# INDEX — src/engine/clipperWasm/

Seam 4 — single polygon-engine adapter encapsulating the arena-allocated native-`i64` WebAssembly Clipper2 kernel (`clipper2_kernel.wasm`) with transparent JS `clipper-lib` fallback.

## Files
- [`clipper2_kernel.c`](clipper2_kernel.c) — zero-libc, arena-allocated native-`i64` Vatti boolean (`Intersection`, `Union`, `Difference`, `Xor`, `EvenOdd`/`NonZero`/`Positive`/`Negative`), `ClipperOffset` (`Square`/`Round`/`Miter`, closed polygons & `etOpenRound` open-stroke capsules), `PolyTree` nesting, and chained in-WASM pipelines (`wasm_swept_union_i32`, `wasm_rest_coverage_step_i32`, `wasm_split_rest_regions_i32`, `wasm_inset_ring_loop_i32`, `wasm_level_inset_tree_i32`).
- `clipper2_kernel.wasm` — compiled standalone WASM binary (`< 150 KB`, reproduced via `scripts/build-clipper-wasm.sh`), loaded via static relative `new URL('./clipper2_kernel.wasm', import.meta.url)`.
- [`index.ts`](index.ts) — `initClipperWasm()`, `initClipperWasmSync()`, flat `Int32Array` / `BigInt64Array` contour packing (`±2e9` `WASM_I32_SAFE_LIMIT` overflow guard), `booleanOp`, `booleanOpPolyTree`, `offsetPolygons`, `runSweptUnionWasm`, `runRestCoveragePipelineWasm`, `runSplitRestRegionsWasm`, `runInsetRingLoopWasm`, `runLevelInsetTreeWasm`, and automatic `clipper-lib` fallback.
- [`clipperWasm.test.ts`](clipperWasm.test.ts) — binary `WebAssembly.validate()` + size gate, 270+ seeded differential oracle checks against `clipper-lib` (`<= 0.2 um` Hausdorff on booleans & closed offsets, `< 1e-4 mm^2` symmetric area diff, hole winding parity), `±2e9` `BigInt64Array` overflow guard, 10,000-call linear-memory non-growth check, corrupted-WASM fallback test, and `PURECUT_PERF=1` `cpuRatio` gate.
