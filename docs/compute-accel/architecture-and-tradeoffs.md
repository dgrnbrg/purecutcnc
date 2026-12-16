# Compute Acceleration: Architecture, Trade-Offs & Constraints

Deep-dive companion to [README.md](README.md) covering abandoned paths, per-technique architectural barriers, determinism guarantees, and PureCutCNC product boundaries.

---

## 1. Abandoned Paths & Post-Mortems

Every abandoned experiment was cut after profiling proved negative ROI, high maintenance risk, or structural mismatch with real 3D carves (see [plans/v1-staff-audit.md](plans/v1-staff-audit.md) and [plans/v4-surgical-fix-plan.md](plans/v4-surgical-fix-plan.md)):

1. **WebGL2 GPU HeightMap & Argmax (`v1` `#32`, `gpuCompute/**`)**
   - *Goal:* Rasterize model heightmaps and evaluate cutter-drop argmax on the GPU.
   - *Why abandoned:* Fixed-magnitude `rimSlack` in inch projects triggered `nearTie` CPU fallback on almost every smooth cell; single-threaded JS triangle prep scanned `750k` triangles multiple times and tore down the WebGL2 context per call. Unified CPU Max-Z pyramid + WASM SIMD beat it cleanly.
2. **WebGL2 GPU Model Verify Pass 4 (`v1` `#33`, `gpuVerify.ts`)**
   - *Goal:* Run deviation classification on the GPU after heightfield replay.
   - *Why abandoned:* Sub-cell triangle clipping ran on 1 CPU core, full `RGBA32F` readback stalled PCIe, and post-readback region extraction ran single-threaded—losing decisively to multi-worker tiled CPU Verify (`B7`: `3.27x` vs. `base`).
3. **Hand-Rolled C Vatti Clipper (`v1` `#30`, `clipper2_kernel.c`)**
   - *Goal:* Replace JS `clipper-lib` with a custom C polygon clipper in WASM.
   - *Why abandoned:* High correctness and maintenance risk for a safety-critical CNC geometry kernel. Replaced in `v3`/`v4` with unaltered vendored upstream Boost-1.0 Clipper2 C++, compiled with `CLIPPER2_HI_PRECISION=0` (guarded to `±2^30` with JS fallback) and a hardened `O(1)` segregated free-list allocator.
4. **Per-Kernel Worker Pools, Single-Item `AtomicsWorkQueue` & Per-Batch SAB Copying (`v1` `#27`/`#34`)**
   - *Goal:* Parallelize every CAM kernel independently with fine-grained atomic work stealing and zero-copy SAB setup.
   - *Why abandoned:* Separate pools spawned up to 80 workers; single-item atomic claims forced `jobs.length === 1`, silently disabling WASM batch mesh slicing; cloning all jobs to all workers multiplied IPC `6x–8x`; copying plain buffers into fresh SABs per batch regressed scallop and roughing. Replaced in `v2` by one shared `<=6`-worker multiplexed pool with chunked claims and persistent `HeightMap` SABs.
5. **Fast-Sweeping Geodesic (`v1`, `fastSweepingGeodesic.ts`)**
   - *Why abandoned:* Net-neutral to regressing vs. Dial-bucketed `ConstantScallop` on real reliefs; pruned in `v2`.
6. **Per-Point WASM FFI & Mesh-Carrying Peel Setup (`v3`)**
   - *Goal:* Route `pointInPolygon` through Clipper2 WASM and run peel endpoint lifting inside `restPeelScanlines`.
   - *Why abandoned:* Marshaling whole polygons into WASM linear memory per ray-cast point was slower than zero-alloc JS + `WeakMap` AABBs (with adaptive 128-bit `BigInt` cross-product fallback); attaching mesh buffers to `RestPeelScanlineSetup` forced massive structured-clone copies on light STLs. `v4` stripped meshes from `RestPeelScanlineSetup` and routed endpoint lifting onto the already-warm `rest-plan-drops` kernel (`0` setup bytes cloned).

---

## 2. Technique Trade-Off Matrix (Barriers vs. Benefits)

| Technique | Best Fit in PureCutCNC | Primary Architectural Benefit | Primary Barrier / Failure Mode |
| :--- | :--- | :--- | :--- |
| **WASM SIMD (`meshSimdWasm`, `clipper2Wasm`)** | Dense triangle slicing, BVH/SoA cutter drops, heavy polygon booleans/offsets | Near-native scalar/SIMD throughput inside any browser or Node worker; clean `simd128` fallback on older x64 CPUs | FFI marshaling overhead destroys wins on tiny per-point calls; freestanding WASM requires hardened heap allocator & coordinate guards |
| **Multiplexed Web Workers (`ComputePool` + SAB)** | Independent scanlines, Z-level rough emission, peel passes, tiled CPU Sim/Verify, ball-contact chunks | Scales linearly across `4–16` cores once coordinator serial floors are removed; warm context reuse avoids repeated mesh uploads | Structured-clone cost for large JS object graphs (fixed via flat TypedArray packing); Amdahl's Law when linking/post-processing stays on coordinator |
| **WebGL2 GPU (`gpuReplay.ts`)** | Uniform-grid heightfield material removal (`R32F` `MIN_EXT` + depth-packed winners) | Massive data-parallel speedup (`35x–49x`) with persistent PBO `gl.RED` readback | No compute shaders or `f64`/`i64` in WebGL2; unsuitable for branchy `int64` Clipper booleans, BVH traversal, or exact `Float64` CAM |
| **Opt-In LAN Cluster (`lanCluster/**`)** | Heavy multi-pass 3D rest & tiled Verify when client has few cores (`2w`) and peer is faster | Adds remote CPU cores over authenticated WS/WebRTC with `SHA-256` content-addressed `HAVE_BLOB` caching | Reverse-offload regressions if uncalibrated; oversized `COMPUTE_BATCH` frames (`>32 MiB`) and multimodal calibration mixing require sub-batching and `${kernelId}:${mode}` isolation |

---

## 3. Determinism & Parity Model

PureCutCNC does **not** trade determinism for speed and has **no nondeterminism toggle**:

- **Strict reassembly:** `runSurfaceKernelBatch`, parallel roughing emission (`roughSurface.ts`), and parallel peel pass linking (`surfaceRest3dPeel.ts`) sort and stitch all worker/LAN outputs strictly by `jobIndex`, `levelIndex`, or pass index.
- **Order-independent GPU winners:** `gpuReplay.ts` Pass 2 encodes `(marginBand, moveIndex)` into IEEE-754 mantissa bits gated by `DEPTH_COMPONENT32F` `GL_LESS`, making winner IDs independent of GPU triangle rasterization order.
- **Exact cache keys:** Stride-sampled hashes were replaced in `v4` with full-buffer 64-bit signatures (`exactTypedViewSignature`, `exactContoursSignature`, `exactFloat32Signature`) so warm worker caches never serve stale stock or heightmap data.
- **Subtle non-bugs to distinguish from nondeterminism:**
  1. *Dynamic scheduling, deterministic output:* LAN work-stealing and EWMA routing choose *which* peer executes a chunk dynamically, while `assertLanParity` verifies identical move counts and Verify cell counts against local execution.
  2. *Deterministic shifts vs. `base`:* Pre-chaining deterministic roughing start anchors per level and using Clipper2 WASM produce slightly different (still 100% reproducible) move counts than legacy `clipper-lib`.
  3. *Cross-CPU FMA & Single `simd128` Tier:* Relaxed SIMD (`f32x4.relaxed_madd`) is deterministic on any given CPU, though heterogeneous LAN peers (one with Relaxed SIMD, one on `simd128`) can theoretically differ by 1 ULP on fused multiply-add. `meshSimdWasm` was simplified to a single `simd128` tier after Apple M4 Max ARM64 A/B testing (`n = 3`) showed negligible difference (`-1.25%` cold, `+1.11%` warm), which also eliminates that cross-peer drift; however, x86-64 CPUs with AVX2/FMA (e.g., `i5-9600K`) have not been A/B benchmarked and could potentially benefit from `f32x4.relaxed_madd` if revisited.

---

## 4. PureCutCNC Product & Architectural Goals Bounding Future Avenues

Several optimization techniques used in desktop-only industrial CAM suites are intentionally constrained by [PROJECT.md](../../PROJECT.md) and [ARCHITECTURE.md](../../ARCHITECTURE.md):

1. **Browser-First + Tablet Surface (`PROJECT.md`):** PureCutCNC must run identically on Web, Tauri desktop, and iPad-class tablets. This precludes native-only Rust/C++ Rayon/CUDA/Metal CAM engines (unless maintained as a duplicate backend, violating single-codebase maintainability) and constrains GPU work to broadly supported WebGL2 rather than WebGPU compute shaders.
2. **CNC Safety & Precision Contract (`PROJECT.md`):** Toolpaths must never sacrifice gouge safety, coordinate precision, or explainable warnings. Exact `Float64` coordinates and `int64`/`BigInt` polygon predicates rule out `Float32`-only GPU CAM or approximate/nondeterministic parallel heuristics.
3. **Road to 1.0 Scope (`PROJECT.md`):** Streams `01`–`04` must remain completely self-contained and free of networked/distributed dependencies so they can land cleanly before 1.0. Distributed LAN compute (`Stream 05`) is intentionally isolated as opt-in / post-1.0 infrastructure.
4. **Immutable Project Store & Worker Boundary (`ARCHITECTURE.md`):** State flows through Zustand and `.camj` snapshots rather than shared mutable C++ scene graphs, requiring explicit TypedArray/SAB serialization hygiene and snapshot-scoped invalidation.

---

## 5. Prioritized Next Steps & Lower-Hanging Fruit

Measured on Apple M4 Max (`v4 04` Cold vs. Warm deltas and `v4 05` `2w` vs. `6w` Amdahl serial floor, which is `56.1%` of `6w` Warm time on `JOIN_29+30`):

| Opportunity | Scope | Realistic `6w` Amdahl Gain | Absolute Ceiling |
| :--- | :--- | :---: | :---: |
| **Cold HeightMap + BVH parallelization** | Cold first-load only (`1.00x` Warm) | `1.26x–1.36x` (light) / `1.09x–1.10x` (heavy) | `1.49x–1.74x` (light) / `1.16x` (heavy) |
| **Coordinator post-processing offload** (`optimizeLinearMoves`, chip-load, tiny fringes) | Heavy Warm & Cold (`40%–65%` of serial floor parallelizable) | `1.23x–1.44x` (`6w`) / `1.74x–2.24x` (`12w`) | `2.28x` (zero serial floor) |

1. **Ship `Streams 01–04` First & Tighten LAN Break-Even Gates (`Stream 05`):** Physical Gigabit LAN testing (`7%` `opRoot` / `8%` `opRest`, `1.23M` moves) confirmed `100%` cross-OS parity and clean reverse-offload gating (`1.00x` M4→i5), while showing that local `v4` (`11x–16x`) leaves thin headroom over `1 Gbps` Ethernet for `4w` desktop clients (`1.10x` Warm at `2w`, `0.93x` at `4w`, `1.07x` on Verify). Raising the remote-result wire-cost weight in `LanCostModelRouter` will prevent `4w` clients from offloading dense `linkPass` payloads over `1 Gbps` links.
2. **Parallelize Cold HeightMap Rasterization & BVH Setup:** Cold-minus-Warm setup is `33%–43%` of Cold time on light STLs (`ONLAY_10`, `ONLAY_01`) and `13.5%–14%` on heavy STLs (`JOIN_04+05`, `JOIN_29+30`). Assuming `~75%` of that setup parallelizes cleanly across `6` workers (with `~25%` serial tree-merge/allocation), realistic Cold gains are `1.26x–1.36x` on light STLs and `1.09x–1.10x` on heavy STLs (`1.00x` Warm).
3. **Optimize Coordinator Post-Processing (`500k+` moves):** On `JOIN_29+30` Warm, `56.1%` of `6w` runtime remains in the coordinator serial floor (`optimizeLinearMoves`, `applyFinishSurfaceChipLoadFeed`, `buildRestRegionsAndMask`, IPC stitching, and JS GC). Offloading `40%–65%` of that serial share yields a realistic `1.23x–1.44x` local `6w` gain—and matters most for `12w+` LAN scaling (`1.74x–2.24x` vs. current `6w`).
4. **Eliminate Tiny `fringeJobs` Round-Trips:** Inline small `< 2,048`-cell fringes in `planSurfaceRest3dAsync` when coordinator support is already warm.
5. **Re-Evaluate WebGPU Compute Later:** Once WebGPU is universally stable across Safari/iPadOS, Chromium, and Tauri WebViews, dense grid sweeps (`restPlanDrops`) are the cleanest candidate for a future GPU CAM kernel.

---

## 6. Evidence-Gated Simplification & A/B Ablation Log (`-1,866` Authored Prod LoC)

Every optimization candidate on `9128cbc2..73979309` was empirically A/B-tested (`n = 3` / `n = 5` on Apple M4 Max) before pruning; only zero-regression structural deduplications, dead-export cleanups, and cache-key hardening fixes were committed (`e0a66dfc`, `c79ee77e`, `b35ef756`, `00a068b6`).

### 6.1 Empirically Verified Optimizations Retained (Failed `<= 2%` Regression or Gate/Test Criteria)

| Probe | Candidate Evaluated | Measured Ablation Impact / Gate Constraint | Decision |
| :--- | :--- | :--- | :--- |
| **A1** | `heightMapPyramid.ts`: `computeSeparableLowerBoundSeed` | Disabling regressed `B2_53k_scallop` by **`+15.79%`** (`53.00 -> 61.37 ms`) | **KEEP** |
| **A1b** | `heightMapPyramid.ts`: flat-cutter `fillInscribedSquareFlatMax` + `verifyFlatCornersAt` | Disabling regressed flat `buildCutterLocationGrid` (`256x256`, `r=3.175`) by **`+58.6%`** (`17.48 -> 27.73 ms`) | **KEEP** |
| **A2** | `pool.ts` / `sharedMemory.ts`: `AtomicsWorkQueue` work-stealing | Disabling regressed `B3` **`+3.08%`**, `B4` **`+7.45%`**, and `B8` **`+11.43%`** | **KEEP** |
| **A3** | `linearMoveOptimization.ts`: `optimizeLinearMovesAsync` | Disabling regressed all 4 Warm CAM runs (`JOIN_29+30` **`+2.23%`**) | **KEEP** |
| **A4** | `ballContactAnalyzer.ts`: `analyzeBallContactAsync` | Disabling regressed Warm CAM **`+35.7%` to `+69.1%`** and `B8` **`+131.6%`** | **KEEP** (deduplicated `<128` scalar fallback instead) |
| **A5** | `finishSurfaceParallel.ts`: `buildHeightMapAsync` | Disabling regressed `ONLAY_01` Cold **`+4.36%`**, `JOIN_29+30` Cold **`+4.86%`**, `B8` **`+8.35%`** | **KEEP** |
| **A6** | `surfaceStockMap.ts`: `buildSurfaceInProcessStockMapAsync` | Disabling regressed Warm CAM **`+5.84%` to `+8.49%`**, `ONLAY_01` Cold **`+11.45%`**, `B8` **`+11.41%`** | **KEEP** (unified duplicated rasterizers instead) |
| **A7** | `finishSurfaceConstantScallop.ts`: `generateFinishSurfaceConstantScallopAsync` | Disabling regressed `B2_53k_scallop` **`+27.15%`** and `B8` **`+6.31%`** | **KEEP** |
| **A8** | `SimulationViewport.tsx`: `prewarmGpuReplayPrograms` / `scheduleGpuReplayProgramPrewarm` | Metal `n=3` GPU variance (`5–15%`) exceeded `2%`, and idle prewarm protects Windows D3D11 cold-link stalls not exercised by headless `OffscreenCanvas` | **KEEP** |
| **Micro A** | `chipLoadFeed.ts`: `applyFinishSurfaceChipLoadFeedAsync` | Async path ran **`2.10x` faster** (`41.90 ms` vs. `88.12 ms` sync on 500k moves) | **KEEP** |
| **Micro B** | `constantScallopField.ts`: `DistanceHeap` (`124 LoC`) | Below `150` LoC drop threshold and required by `constantScallopAdaptive.test.ts` as its `< 1e-9` parity & `runPerfGate` oracle | **KEEP** |
| **Gate ABI** | `clipper2_wasm.cpp`: `wasm_clipper_point_in_polygon`, `wasm_clipper_area` | Required on `clipper2_simd128.wasm` by `scripts/check-worker-production.ts` | **KEEP** |

### 6.2 Structural Deduplications & Dead-Code Pruning Committed (`-1,866` Net Authored Prod LoC)

- **Stream `01` (`e0a66dfc`, `-34` authored prod LoC):** Pruned dead `initMeshSimdWasmSync`, `queryExactCutterSupportOneWasm`, `queryExactCutterSupportBatchWasm`, and unused `instantiateWasmAsync` export; migrated test caller to `*IntoWasm` and synced `src/engine/meshSimdWasm/INDEX.md`.
- **Stream `02` (`c79ee77e`, `-82` authored prod LoC):** Pruned unused `protocol.ts` / `pool.ts` / `sharedMemory.ts` exports while preserving `createComputePool`, `createComputeMultiplexer`, `AtomicsWorkQueue`, `isSharedBuffer`/`isSharedBufferView`, and all Stream `05` imports; deduplicated view cloning and serial metrics, and synced `src/engine/computePool/INDEX.md`.
- **Stream `03` (`b35ef756`, `-1,337` authored prod LoC):** Unified `surfaceStockMap.ts` full-grid and band rasterizers onto one parameterized band kernel; routed `ballContactAnalyzer.ts` `<128`-move fallback through packed evaluation; shared the `linkedRest.ts` sync/async level loop; pruned dead `initClipper2WasmSync` and unused `roughSurface.ts` / `surfaceRest3dPeel.ts` exports; and hardened `|sm:` / `|bc:` `contextKey` suffixes (`36263b0f` + `b35ef756` regression tests) with full-buffer `exactTypedViewSignature(priorStockMap)` (replacing 32-stride sampling), `tool.cuttingLength` and `computeRemainingStockRatio` in `|bc:`, and `tool.cuttingLength` + `tool.bowlTray` fields in `|sm:`.
- **Stream `04` (`00a068b6`, `-413` authored prod LoC):** Shared deviation helpers, window classification, and component extraction across `tiledVerify.ts` and `modelDeviation.ts`; deduplicated `gpuReplay.ts` / `gpuMesh.ts` PBO readback and staging loops; removed dead `tiledSimulateReplayItemsSync` and `bindGpuSimulationTextures` exports.
- **Matched `n = 5` Verification (`081590bd` vs. `73979309`, Apple M4 Max):** **100% exact move-count and `gpuMinTopZ` parity** across all CAM, `B1`–`B8` matrix, and WebGL2 GPU benchmarks, **`1.02x` Cold / `0.99x` Warm** 4-STL CAM average, and faster GPU Replay on **9/12** cells.
