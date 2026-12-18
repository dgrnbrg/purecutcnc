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
| **Coordinator post-processing offload** (deferred `analyzeBallContactAsync`, tested & pruned `optimizeLinearMovesAsync`/`chipLoadFeed`) | Heavy Warm & Cold (`40%–65%` of serial floor parallelizable) | `1.23x–1.44x` (`6w`) / `1.74x–2.24x` (`12w`) | `2.28x` (zero serial floor) |

1. **Ship `Streams 01–04` First & Tighten LAN Break-Even Gates (`Stream 05`):** Physical Gigabit LAN testing (`7%` `opRoot` / `8%` `opRest`, `1.23M` moves) confirmed `100%` cross-OS parity and clean reverse-offload gating (`1.00x` M4→i5), while showing that local `v4` (`11x–16x`) leaves thin headroom over `1 Gbps` Ethernet for `4w` desktop clients (`1.10x` Warm at `2w`, `0.93x` at `4w`, `1.07x` on Verify). Raising the remote-result wire-cost weight in `LanCostModelRouter` will prevent `4w` clients from offloading dense `linkPass` payloads over `1 Gbps` links.
2. **Parallelize Cold HeightMap Rasterization & BVH Setup:** Cold-minus-Warm setup is `33%–43%` of Cold time on light STLs (`ONLAY_10`, `ONLAY_01`) and `13.5%–14%` on heavy STLs (`JOIN_04+05`, `JOIN_29+30`). Assuming `~75%` of that setup parallelizes cleanly across `6` workers (with `~25%` serial tree-merge/allocation), realistic Cold gains are `1.26x–1.36x` on light STLs and `1.09x–1.10x` on heavy STLs (`1.00x` Warm).
3. **Optimize Coordinator Post-Processing (`500k+` moves):** On `v4` `JOIN_29+30` Warm, `56.1%` of `6w` runtime sat in the coordinator serial floor (`optimizeLinearMoves`, `applyFinishSurfaceChipLoadFeed`, `buildRestRegionsAndMask`, IPC stitching, and JS GC). `v5` deferred single-pass `analyzeBallContactAsync` captured the dominant post-processing gain (`1.25x` Warm on `JOIN_29+30`), while subsequent Tier B ablation proved synchronous `optimizeLinearMoves` (`B1`) and `applyFinishSurfaceChipLoadFeed` (`B2`) match or beat pooled worker dispatch end-to-end once structured-clone/IPC overhead is counted.
4. **Eliminate Tiny `fringeJobs` Round-Trips:** Inline small `< 2,048`-cell fringes in `planSurfaceRest3dAsync` when coordinator support is already warm.
5. **Re-Evaluate WebGPU Compute Later:** Once WebGPU is universally stable across Safari/iPadOS, Chromium, and Tauri WebViews, dense grid sweeps (`restPlanDrops`) are the cleanest candidate for a future GPU CAM kernel.

---

## 6. Evidence-Gated Simplification & A/B Ablation Log (`-4,425` Authored Prod LoC)

Every optimization candidate on `9128cbc2..73979309` was empirically A/B-tested (`n = 3` / `n = 5` on Apple M4 Max) across three simplification waves: Phase 1 structural deduplication and dead-export pruning (`e0a66dfc`, `c79ee77e`, `b35ef756`, `00a068b6`: `+31,619` -> `+29,753`, `-1,866` authored prod LoC), Tier A + Recommended Tier B (`B1`–`B4`) worker-offload and oracle simplification (`2d75af65`, `2bf14cc8`, `adc3d344`, `0597026b`: `+29,753` -> `+28,194`, `-1,559` vs. `00a068b6`), and Tiers 1–4 dead-code/scope pruning and cross-stream modular consolidation (`9128cbc2..197a281f`: `+28,194` -> **`+27,194`** across `91` distinct files, **`-1,000`** vs. `0597026b`, **`-4,425` total vs. `73979309`**).

### 6.1 Empirically Verified Optimizations & Ablation Outcomes

| Probe | Candidate Evaluated | Measured Ablation Impact / Gate Constraint | Decision |
| :--- | :--- | :--- | :--- |
| **A1** | `heightMapPyramid.ts`: `computeSeparableLowerBoundSeed` | Disabling regressed `B2_53k_scallop` by **`+15.79%`** (`53.00 -> 61.37 ms`) | **KEEP** |
| **A1b** | `heightMapPyramid.ts`: flat-cutter `fillInscribedSquareFlatMax` + `verifyFlatCornersAt` | Disabling regressed flat `buildCutterLocationGrid` (`256x256`, `r=3.175`) by **`+58.6%`** (`17.48 -> 27.73 ms`) | **KEEP** |
| **A2** | `pool.ts` / `sharedMemory.ts`: `AtomicsWorkQueue` work-stealing | Disabling regressed `B3` **`+3.08%`**, `B4` **`+7.45%`**, and `B8` **`+11.43%`** | **KEEP** |
| **A3 / B1** | `linearMoveOptimization.ts`: `optimizeLinearMovesAsync` (`-583` prod LoC) | Phase 0 `n=3` saw `+2.23%` on `JOIN_29+30`, but full `n=5` Tier A/B removal ran `-1.31%` faster on `JOIN_29+30` Warm (`-0.99%` Warm wall-time overall) | **PRUNED in `B1`** (`9d896246`) |
| **A4** | `ballContactAnalyzer.ts`: `analyzeBallContactAsync` | Disabling regressed Warm CAM **`+35.7%` to `+69.1%`** and `B8` **`+131.6%`** | **KEEP** (deduplicated `<128` scalar fallback instead) |
| **A5** | `finishSurfaceParallel.ts`: `buildHeightMapAsync` | Disabling regressed `ONLAY_01` Cold **`+4.36%`**, `JOIN_29+30` Cold **`+4.86%`**, `B8` **`+8.35%`** | **KEEP** |
| **A6** | `surfaceStockMap.ts`: `buildSurfaceInProcessStockMapAsync` | Disabling regressed Warm CAM **`+5.84%` to `+8.49%`**, `ONLAY_01` Cold **`+11.45%`**, `B8` **`+11.41%`** | **KEEP** (unified duplicated rasterizers instead) |
| **A7** | `finishSurfaceConstantScallop.ts`: `generateFinishSurfaceConstantScallopAsync` | Disabling regressed `B2_53k_scallop` **`+27.15%`** and `B8` **`+6.31%`** | **KEEP** |
| **A8 / B3** | `SimulationViewport.tsx` / `gpuReplay.ts`: `prewarmGpuReplayPrograms` / `scheduleGpuReplayProgramPrewarm` (`-219` prod LoC) | Headless/Metal GPU variance exceeded `2%` and `gpuProgramCache.ts` already caches per-context GL programs on first use; idle prewarm removed cleanly | **PRUNED in `B3`** (`9fbf80b7`) |
| **Micro A / B2** | `chipLoadFeed.ts`: `applyFinishSurfaceChipLoadFeedAsync` (`-543` prod LoC) | Standalone microbench was `2.10x` on `500k` synthetic moves, but `0` production ops regressed when run synchronously (`-543` prod LoC removed) | **PRUNED in `B2`** (`29bb572a`) |
| **Micro B / A1** | `constantScallopField.ts`: `DistanceHeap` + `relaxFromLegacy` (`-130` prod LoC) | Replaced test oracle in `constantScallopAdaptive.test.ts` with a test-local binary-heap Dijkstra oracle (`< 1e-9` parity & `cpuRatio < 0.85`), leaving `DialRadixQueue` as sole production queue | **PRUNED in `A1`** (`9a88af5d`) |
| **B4** | `finishSurfaceCleanup.ts`: `cleanupLevels` worker kernel (`-110` prod LoC) | Floor planning runs sequentially (`computeCleanupLevelFloorPlan`) while retaining parallel `resolve3DSurfaceStepdownAsync` | **PRUNED in `B4`** (`d6df7175`) |
| **B5** | `linkedRest.ts`: `warmLinkedRestCoverageAsync` / `surface:linked-rest-sweep` | Unused async pre-warm sweep kernel removed while keeping `generateLinkedRestAsync` + snapshot cache (`generateOperation.ts` & `surfaceMultiWorkerParity.test.ts` §15 unchanged) | **PRUNED in `T4.1`** (`49e27cbd`) |
| **B6** | `gpuReplay.ts`: `!hasFloatBlend` `DEPTH_COMPONENT32F` Pass 1 fallback | Requires `EXT_float_blend` in `probeGlCapabilities` / `evaluateGpuSimulationEligibility` with clean CPU fallback when absent (Pass 2 `R32UI` + `DEPTH_COMPONENT32F` retained; tests updated) | **PRUNED in `T4.2`** (`197a281f`) |
| **Gate ABI** | `clipper2_wasm.cpp`: `wasm_clipper_point_in_polygon`, `wasm_clipper_area`, `wasm_memory_bytes`, `wasm_clipper_free_result` | `scripts/check-worker-production.ts` converted to `probeWasmAsset(..., ['wasm_clipper_boolean', 'wasm_clipper_offset'])`; `wasm_free` replaces `wasm_clipper_free_result` | **PRUNED in `T1.1`** (`49e27cbd`) |

### 6.2 Phase 1 Structural Deduplications & Dead-Code Pruning (`00a068b6`, `-1,866` Net Authored Prod LoC vs. `73979309`)

- **Stream `01` (`e0a66dfc`, `-34` authored prod LoC):** Pruned dead `initMeshSimdWasmSync`, `queryExactCutterSupportOneWasm`, `queryExactCutterSupportBatchWasm`, and unused `instantiateWasmAsync` export; migrated test caller to `*IntoWasm` and synced `src/engine/meshSimdWasm/INDEX.md`.
- **Stream `02` (`c79ee77e`, `-82` authored prod LoC):** Pruned unused `protocol.ts` / `pool.ts` / `sharedMemory.ts` exports while preserving `createComputePool`, `createComputeMultiplexer`, `AtomicsWorkQueue`, `isSharedBuffer`/`isSharedBufferView`, and all Stream `05` imports; deduplicated view cloning and serial metrics, and synced `src/engine/computePool/INDEX.md`.
- **Stream `03` (`b35ef756`, `-1,337` authored prod LoC):** Unified `surfaceStockMap.ts` full-grid and band rasterizers onto one parameterized band kernel; routed `ballContactAnalyzer.ts` `<128`-move fallback through packed evaluation; shared the `linkedRest.ts` sync/async level loop; pruned dead `initClipper2WasmSync` and unused `roughSurface.ts` / `surfaceRest3dPeel.ts` exports; and hardened `|sm:` / `|bc:` `contextKey` suffixes (`78d6d098` + `8bca5ec6` regression tests) with full-buffer `exactTypedViewSignature(priorStockMap)` (replacing 32-stride sampling), `tool.cuttingLength` and `computeRemainingStockRatio` in `|bc:`, and `tool.cuttingLength` + `tool.bowlTray` fields in `|sm:`.
- **Stream `04` (`00a068b6`, `-413` authored prod LoC):** Shared deviation helpers, window classification, and component extraction across `tiledVerify.ts` and `modelDeviation.ts`; deduplicated `gpuReplay.ts` / `gpuMesh.ts` PBO readback and staging loops; removed dead `tiledSimulateReplayItemsSync` and `bindGpuSimulationTextures` exports.

### 6.3 Tier A + Recommended Tier B (`B1`–`B4`) Simplification & Final `n = 5` Verification (`0597026b`, `-1,629` Uniform / `-1,559` vs. `00a068b6`, `-3,425` Total vs. `73979309`)

- **Stream `01` (`2d75af65`, `-134` authored prod LoC):**
  - **`A1` (`9a88af5d`, `-130` prod LoC):** Removed `DistanceHeap`, `relaxFromLegacy`, and `queueMode` from `constantScallopField.ts` (and `queueMode: 'dial'` in `finishSurfaceConstantScallop.ts`); moved the binary-heap Dijkstra reference oracle into `constantScallopAdaptive.test.ts` (`< 1e-9` parity and `cpuRatio < 0.85`).
  - **`A4` (`c15d5624`, `-4` prod LoC):** Removed dead `selectPreferredMeshSimdTier` from `meshSimdWasm/index.ts` and unexported internal `ensureSoaMeshSupportBuckets` and `workerGeometryCache.ts::freezeCachedArtifact`.
- **Stream `03` (`adc3d344`, `-1,236` authored prod LoC; `18 -> 15` pooled `ComputePool` kernels):**
  - **`B1` (`9d896246`, `-583` prod LoC):** Removed `optimizeLinearMovesAsync` and `createLinearMoveOptimizeKernelInstance` from `linearMoveOptimization.ts` and `surfaceParallelKernels.ts`; switched `generateOperation.ts` to synchronous `optimizeLinearMoves`.
  - **`B2` (`29bb572a`, `-543` prod LoC):** Removed `applyFinishSurfaceChipLoadFeedAsync` and `createChipLoadFeedKernelInstance` from `chipLoadFeed.ts` and `surfaceParallelKernels.ts`; switched `finishSurface.ts` to synchronous `applyFinishSurfaceChipLoadFeed`.
  - **`B4` (`d6df7175`, `-110` prod LoC):** Removed `cleanupLevels` worker kernel (`createCleanupLevelKernelInstance` / `batchCleanupLevelJobs`) from `finishSurfaceCleanup.ts` and `surfaceParallelKernels.ts`; runs `computeCleanupLevelFloorPlan` sequentially while keeping `resolve3DSurfaceStepdownAsync`.
- **Stream `04` (`0597026b`, `-259` authored prod LoC; optional `A5` `modelDeviation.ts` kept intact because `verifyAgainstModel` and `tiledVerify.test.ts` consume those helpers directly):**
  - **`A3` (`347fbf5b`, `-36` prod LoC):** Replaced duplicate `subdividePlaybackMoves`, `moveLen`, and `interpolateMovePoint` in `gpuReplay.ts` with shared `playback.ts` exports (`subdivideMoves`, `moveLength`, `interpolatePoint`).
  - **`A4` (`d9018ddf`, `-4` prod LoC):** Removed dead `decodeCrossingAngle` and unexported `encodeCrossingPosition` / `encodeCrossingAngle` in `edgeCrossings.ts` (preserving `decodeCrossingPosition` for `taperedBallSimulation.test.ts`).
  - **`B3` (`9fbf80b7`, `-219` prod LoC):** Removed idle GPU shader prewarm helpers (`prewarmGpuReplayPrograms`, `scheduleGpuReplayProgramPrewarm`) from `gpuReplay.ts` and `SimulationViewport.tsx` while keeping `MessageChannel` fast PBO polling and `!hasFloatBlend` (`B6`).
- **Final `n = 5` Verification (`0597026b` vs. `73979309` and `00a068b6`, Apple M4 Max):** **100% exact move-count parity** across all 4 CAM STLs (`ONLAY_10`: `1,811 / 3,550 / 32,085`; `JOIN_04+05`: `10,996 / 47,231 / 423,075`; `JOIN_29+30`: `9,745 / 26,869 / 553,196`; `ONLAY_01`: `2,826 / 10,956 / 79,713`) and all `B1`–`B8` workloads (`20,342 / 19,919 / 38,631 / 55,063 / 2,337 / 58,973 / 58,973 / 34,698`), **`100%` exact `gpuMinTopZ` parity** (`0.012 / 0.000146 / 0.012 / 0.0045520000000000005`), **faster 4-STL CAM wall-time** (`14,330.8 ms` Cold / `11,472.2 ms` Warm: **`-2.44%` / `-1.04%`** vs. `73979309` and **`-1.37%` / `-0.99%`** vs. `00a068b6`), and `B1`–`B5`/`B7`–`B8` deltas `-0.10%` to `-13.69%` vs. `73979309` (`B6_53k_sim_replay_d1200` median `451.17 ms` reflected cold-pool bimodal warmup across its 5 samples `[535.53, 483.91, 451.17, 256.59, 256.04] ms`, with steady-state samples `256.59` / `256.04 ms` ~`10%` faster than `73979309`'s `283.88 ms` and `00a068b6`'s `284.60 ms`).

### 6.4 Tiers 1–4 Consolidation, Scope Cuts & Final `n = 5` Verification (`197a281f`, `-1,000` Net Authored Prod LoC vs. `0597026b`, `-4,425` Total vs. `73979309`)

Executed all 20 items across **Tier 1** (`T1.1`–`T1.5`), **Tier 2** (`T2.1`–`T2.7`), **Tier 3** (`T3.1`–`T3.6`), and **Tier 4** (`T4.1`–`T4.2`) atomically across Streams `01`–`04` (`fdac500a`, `b55656da`, `49e27cbd`, `197a281f`), reaching **`+27,194`** net authored prod LoC across `91` distinct files (**`-1,000`** vs. `0597026b`, **`-4,425`** vs. `73979309`, **`-9,358`** vs. pre-refactor `v5`):

- **Tier 1 (`T1.1`–`T1.5` — Dead-Code/ABI Pruning & `4` Latent Bugfixes):**
  - **Stream `01` (`fdac500a`, `+254` prod LoC vs. `2d75af65` from modular extraction of `surfacePyramid.ts`, `wasmLoader.ts`, `scripts/wasm-build-common.sh`):** Pruned `wasm_memory_bytes`, `resetMeshSimdWasmForTest`, 5 unused `simd_*` C wrappers, and default Branch 2 `seedTipZ` allocation (`includeSeedTipZ?: boolean`); preserved `0-ULP` `Object.is` pyramid boundaries in `heightMapPyramid.ts` and `surfacePyramid.ts`.
  - **Stream `02` (`b55656da`, `-155` prod LoC vs. `2bf14cc8`):** Pruned dead `protocol.ts` (`leaseToken`, 5 unused `ComputeKernel` hooks, 4 unused `ComputePoolOptions` fields), `sharedMemory.ts` (`nextCursor`, `claimNext`, `markCompleted`, `completedCount`, `isAborted`, non-SAB `AtomicsWorkQueue` fallback), `webLockPoolHost.ts::releaseLockAndStopPings`, and `nestedWorkerTransport.ts::sharedSource`; replaced prefix sniffing with explicit `shareSetupViaSab` / `immutableSharedSetupCache` / `mutableSetupBufferKeys` metadata flags and eliminated eager `planForSetup` setup-byte re-walks (`listRegisteredComputeKernels()` and `installContext()` preserved for Stream `05`).
  - **Stream `03` (`49e27cbd`, `-748` prod LoC vs. `adc3d344`; `15 -> 13` pooled `ComputePool` kernels):** `T1.1` dropped unused `clipper2_wasm.cpp` ABI (`wasm_clipper_point_in_polygon`, `wasm_clipper_area`, `wasm_memory_bytes`, `wasm_clipper_free_result`) with `k_free` bounds/magic checks in `realloc`; `T1.3` pruned `roughLevels` + `runOrderedPoolKernelBatch`; `T1.5` fixed `surfaceRest3dPeel.ts` worker floor predicate derivation (`asyncOptions.floor` + `retainedBands`) and `finishSurface.ts::resolveFeedStockMapInputs` (`getCachedHeightMapAsync` in async mode).
  - **Stream `04` (`197a281f`, `-351` prod LoC vs. `0597026b`):** `T1.4` dropped dead `gpuMesh.ts::gpuTestCpuVerifyFromTarget` (removing a `manifold-3d` UI bundle leak); `T1.5` reused a single scratch `ToolpathMove` in `wrappedReplayKernel.ts::replayMoveStreamOnWindow` while bypassing `sweepSchedules` `WeakMap` (avoiding per-move GC without corrupting cached schedules), hoisted `CLEAR_DEPTH_ONE` / `CLEAR_ZERO_VEC4`, and batched a single `gl.fenceSync` + `gl.flush()` across PBO reads in `gpuReplay.ts::readbackIntoGridAsync`.
- **Tier 2 (`T2.1`–`T2.7` — Cross-Stream & Intra-Stream Deduplication):** Shared `surfacePyramid.ts` `cutterOuterRadius` / `taperedBallMinOffset` / `queryBlockPyramidSmoothContact` across `01`→`03`; unified `surfaceRest3dPeel` / `surfaceRest3d` / `finishSurfaceParallel` interval/run-linking helpers (`03`); consolidated GPU move-unpacking GLSL prologues, FBO/draw helpers, `moveTable.ts` packing, and `replayKernel.ts::computeSimulationStats` (`04`); shared `createWasmScratchArena` across `meshSimdWasm` and `clipper2Wasm` (`01`→`03`); unified `generateOperation`/`finishSurface`/chunked surface jobs (`03`), recursive `computePool` payload walker + `createPortDeliveryChannel` (`02`), and `scripts/wasm-build-common.sh` + `probeWasmAsset` (`01`→`03`).
- **Tier 3 (`T3.1`–`T3.6` — Pool Multiplexing, Partition Extraction & Coordinator Cleanup):** Extracted `src/engine/simulation/stripPartition.ts` and replaced `SIMULATION_TILED_MULTIPLEX_KERNEL` with `createComputeMultiplexer` logical sub-pools + `dispatchSimulationStripKernel` (`04`, updating `tiledReplay.test.ts` / `tiledVerify.test.ts` to test direct sub-kernels and multiplexer residency, and removing the temporary `'surface:'`/`'simulation:'` fallback in `pool.ts`); consolidated `replayKernel.ts` / `wrappedReplayKernel.ts` clip/coord/writeback tails (`04`); extracted `MoveTimelineCursor`, `ensureMaterializedCpuGrid`, `assertCpuTopZAllocated`, and `tryCreateViewportGpuContext` (`04`); removed `setActiveSignal` / `combineSignals` / `createAdHocPort` in favor of direct `AbortSignal` forwarding, `PROBE_ECHO_KERNEL`, and `runComputeSubWorkerHandshake` (`02`→`03`/`04`); unified `mesh_kernel.c` loops (`01`) and replaced `exactCutterSupport.ts` `SharedWasmSupportEntry` sidecar with `workerGeometryCache` SoA caching (`03`).
- **Tier 4 (`T4.1`–`T4.2` — Optional Scope Cuts):** Dropped unused `surface:linked-rest-sweep` (`T4.1`, `49e27cbd`, keeping `generateLinkedRestAsync` + snapshot cache) and `!hasFloatBlend` `DEPTH_COMPONENT32F` Pass 1 fallback (`T4.2`, `197a281f`, requiring `EXT_float_blend` with clean CPU fallback and updating `gpuReplayMath.test.ts` + `e2e/simulationGpuCompute.smoke.spec.ts` `6/6` E2E).
- **Final `n = 5` Verification (`197a281f` vs. `0597026b` and `73979309`, Apple M4 Max):** **100% exact CAM & `B1`–`B8` move-count and `gpuMinTopZ` parity**, faster 4-STL CAM wall-time (`14,032.2 ms` Cold / `11,182.9 ms` Warm: **`-2.08%` / `-2.52%`** vs. `0597026b`, **`-4.47%` / `-3.54%`** vs. `73979309`), `0` Matrix or GPU regressions `> +3.0%` (`B6` steady at `277.96 ms`, `-38.39%` vs. `0597026b`), and **`-7.0%` to `-15.6%`** faster WebGL2 GPU render/readback (`32.59x` render / `33.35x` readback avg vs. local CPU).
