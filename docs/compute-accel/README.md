# PureCutCNC Compute Acceleration (`compute-accel`)

A concise engineering retrospective on accelerating PureCutCNC's 3D CAM, simulation, and verification pipeline from baseline to **14.2x wall-time reduction** (`17.3x` 4-STL Warm avg) and **33x–88x** GPU heightfield replay without sacrificing determinism or browser portability.

- **PR-by-PR shipping recommendation (`01`–`04` + LoC & per-op breakdowns):** [shipping-recommendation.md](shipping-recommendation.md)
- **Relative-multiple benchmark breakdown:** [benchmarks-summary.md](benchmarks-summary.md)
- **Abandoned paths, technique trade-offs, determinism & constraints:** [architecture-and-tradeoffs.md](architecture-and-tradeoffs.md)
- **Archived engineering plans, audits & raw reports:** [plans/INDEX.md](plans/INDEX.md)

---

## 1. The Path to 12x+

We reached `v5` through five distinct iterations—each driven by profiling real `346k–750k`-triangle 3D rest-machining STLs rather than microbenchmarks alone.

| Generation | Architecture & Key Milestones | 4-STL Warm CAM (Apple M4 Max) | Reference |
| :--- | :--- | :---: | :--- |
| **`v1` (`wave5`)** | 11-PR exploration: WASM SIMD, custom C Clipper, per-kernel pools, GPU C1/C2, SAB | `1.5x–1.8x` | [v1-profiling-and-loc.md](plans/v1-profiling-and-loc.md) |
| **`v2` (`01`–`05`)** | Pruned ~half of `v1` LoC; unified pyramid, shared `<=6w` pool, `O(1)` peel mask, snapshot cache, WebGL2 GPU replay | `7.4x` geom / `9.9x` avg | [v2-benchmarks.md](plans/v2-benchmarks.md) |
| **`v3` (`03`–`05`)** | Vendored upstream Boost-1.0 Clipper2 WASM SIMD; calibrated LAN router fixing reverse offload | `7.1x` geom / `8.6x` avg | [v4-benchmark-and-pr-report.md](plans/v4-benchmark-and-pr-report.md) |
| **`v4` (`03`–`05`)** | Zero-alloc JS PIP, `CLIPPER2_HI_PRECISION=0`, parallel rough emission, zero-mesh peel setup, packed peel pass linking, async ball-contact, LAN sub-batching | `12.4x` wall / `15.8x` avg | [v4-surgical-fix-plan.md](plans/v4-surgical-fix-plan.md) |
| **`v5` (`03`–`05`)** | Deferred single-pass ball-contact telemetry, inline warm `< 2,048`-cell `fringeJobs`, parallel SAB `buildHeightMapAsync`, shared `SoaMeshHandle` + `bucketTopZ` reuse (with synchronous `optimizeLinearMoves`, `chipLoadFeed`, and `cleanupLevels` after Tier A/B pruning) | **`14.2x` wall / `17.3x` avg** | [benchmarks-summary.md](benchmarks-summary.md) |

| Subsystem (`v5` vs. Baseline) | Relative Multiple | Hardware Architecture |
| :--- | :---: | :--- |
| 4-STL 3D CAM (Cold / Warm wall-time) | **`11.1x` / `14.2x`** (`12.1x` / `17.3x` avg; `1.10x` / `1.15x` wall over `v4`) | Apple M4 Max (`16` cores, `6w`, Relaxed SIMD) |
| 4-STL 3D CAM (`v4` cross-arch reference, Cold / Warm wall-time) | **`9.8x` / `11.1x`** (`13.6x` avg) | Intel Core i5-9600K (`6` cores, `4w`, Relaxed SIMD) |
| WebGL2 GPU Heightfield Replay (Render / Readback) | **`33.4x` / `34.0x`** | Apple M4 Max (ANGLE Metal WebGL2) |
| WebGL2 GPU Heightfield Replay (`v4` cross-arch reference) | **`84.9x` / `88.0x`** | NVIDIA RTX 2070 SUPER (ANGLE D3D11 WebGL2) |
| Physical LAN (`v4`, `i5-9600K` `2w`→`M4 Max` `12w`, `7%/8%`) | **`1.10x` Warm** (`0.93x` at `4w`) | Gigabit Ethernet (`1.00x` reverse) |

---

## 2. What Didn't Work & Why We Abandoned It

The turning point was the [v1 Staff Audit](plans/v1-staff-audit.md): `v1` added massive code complexity yet left nearly all of 3D rest machining single-threaded. We deleted roughly half of `v1` and reworked two `v3` regressions:

- **WebGL2 GPU HeightMap & Argmax (`v1` `#32`):** Abandoned in `v2`. A fixed `rimSlack` fell back to 1-core CPU on nearly all smooth cells, while single-threaded JS triangle prep and per-call context teardown erased GPU gains.
- **WebGL2 GPU Verify Pass 4 (`v1` `#33`):** Abandoned in `v2`. Single-core JS sub-cell clipping, `RGBA32F` readback, and 1-core deviation classification lost to tiled multi-worker CPU Verify.
- **Hand-Rolled C Vatti Clipper (`v1` `#30`):** Abandoned in `v2` for maintenance and safety risk; replaced in `v3`/`v4` with unaltered vendored upstream Clipper2 C++ (Boost-1.0) compiled with `CLIPPER2_HI_PRECISION=0` and an `O(1)` free-list allocator.
- **Per-Kernel Pools & Single-Item `AtomicsWorkQueue` (`v1` `#27`/`#34`):** Replaced in `v2`. Spawning up to 80 workers and cloning full job arrays to every worker broke WASM batch slicing and caused light-STL regressions.
- **Per-Point WASM FFI & Heavy Peel Setup (`v3`):** Replaced in `v4`. Marshaling whole polygons across WASM FFI to ray-cast one point was slower than zero-alloc JS + `WeakMap` AABBs; shipping mesh buffers into `RestPeelScanlineSetup` penalized light STLs until endpoint lifting moved onto the already-warm `rest-plan-drops` kernel.

---

## 3. What Paid Off Most & Key Surprises

- **Algorithmic & cache waste beat raw parallelism first:** Replacing `O(N·V)` brute-force `pointInPeelRegions` with an `O(1)` 2-bit raster mask and caching completed prior operations per snapshot (`linkedRest`) delivered the single largest jump from `v1` to `v2`.
- **Amdahl's Law hid in coordinator post-processing:** Even after parallelizing scanlines, serial roughing emission and peel pass linking capped worker and LAN scaling until `v4` moved both into workers with flat TypedArray buffers (`4.8x` lower serial floor).
- **Surprising wins:** WebGL2 GPU heightfield replay hit `35x–49x` with exact parity; cutting ~half of `v1`'s LoC made the app dramatically faster; zero-alloc JS beat WASM FFI for single-point predicates.
- **Surprising traps:** Naive LAN offloading *slowed down* fast hosts (`0.70x` in `v2`) until EWMA calibration was added; even after fixing reverse offload (`1.00x` M4→i5), **making local `v4` 11x–16x faster shrank the compute-to-byte ratio** so physical Gigabit LAN (`i5-9600K` → `M4 Max` on `1.23M` moves) yielded only **`1.10x` Warm at `2w`** and **`0.93x` at `4w`** (`1.07x` on Verify)—confirming local `Streams 01–04` deliver almost all practical value on desktop hardware. Stride-sampled cache hashes also silently poisoned warm worker caches until replaced with exact 64-bit signatures.

---

## 4. Determinism Guarantee

We did **not** introduce run-to-run nondeterminism or a nondeterminism toggle. All worker and LAN batches reassemble strictly by `jobIndex`/`levelIndex`/pass index, GPU winner selection uses order-independent depth-buffered bit-packing, and LAN runs enforce exact move-count and Verify parity against local execution. See [architecture-and-tradeoffs.md](architecture-and-tradeoffs.md#3-determinism--parity-model) for the cross-CPU Relaxed SIMD FMA 1-ULP nuance.

---

## 5. Next Steps & Lower-Hanging Fruit

`v5` captured the primary local Amdahl follow-ups identified after `v4` (deferred single-pass ball-contact telemetry reaching **`1.25x` Warm** on `JOIN_29+30` and **`14.24x` Warm wall-time** overall, plus parallel SAB `buildHeightMapAsync` and shared `SoaMeshHandle` reuse; Tier A/B ablation later pruned the marginal `optimizeLinearMovesAsync`, `applyFinishSurfaceChipLoadFeedAsync`, and `cleanupLevels` worker paths with `100%` parity and no regression). Remaining opportunities carry modest local Amdahl ceilings compared to the **`14.2x` Warm wall-time** already captured:

| Next-Step Opportunity | Measured Target Share (M4 Max, `v5`) | Realistic `6w` Gain | Notes |
| :--- | :---: | :---: | :--- |
| **SAB-backed mesh triangles for cold `opRough` + `opRoot`** (`buildMeshSliceIndex`, `buildHeightMapAsync`, `decodeBase64Data`) | `~15%–20%` of Cold (`0%` Warm) | `1.08x–1.15x` Cold (`ONLAY_01`) | Eliminates cold structured-clone overhead for `750k`-tri meshes without regressing Warm or light STLs |
| **Opt-in `Stream 05` LAN (`#54`, post-1.0)** | `1–2w` tablets & slow clients | `1.10x+` Warm (`2w` client) | Tighter remote wire-cost weights for `4w+` desktop clients; `surface:heightmap-bands` & SAB jobs strictly local-only |
| **Future WebGPU dense grid sweeps** | `restPlanDrops` dense grids | TBD once WebGPU is baseline | Blocked by current WebGL2 browser/iPadOS target |

1. **Ship `Streams 01–04` first (Road-to-1.0 clean; physical LAN validation complete):** Local WASM SIMD + `<=6w` pool + `v5` deferred ball-contact / SAB heightmap / shared SoA reuse + WebGL2 GPU replay already deliver `11x–17x` CAM (`14.2x` Warm wall-time) and `33x–88x` GPU replay across both ARM64 and x64 with zero network overhead; keep `Stream 05` LAN opt-in/post-1.0 for `1–2w` tablets or tighter break-even thresholds (see [shipping-recommendation.md](shipping-recommendation.md)).
2. **SAB-backed mesh triangles for remaining cold setup:** On `ONLAY_01` Cold (`1.11x` over `v4 04`), remaining cold setup sits in `buildHeightMap` and `buildMeshSliceIndex` / base64 decode; migrating decoded mesh buffers to persistent `SharedArrayBuffer` backing avoids cold worker clone copies without regressing Warm or light STLs.
3. **Future WebGPU grid sweeps:** Revisit GPU offload only for dense unpruned grid sweeps (`restPlanDrops`) if WebGPU becomes a baseline browser/Tauri requirement.

---

## 6. PureCutCNC Product & Architectural Constraints

Several high-speed avenues are intentionally off-limits today due to [PROJECT.md](../../PROJECT.md) and [ARCHITECTURE.md](../../ARCHITECTURE.md):

- **Browser-first & cross-device (Web + Tauri + iPad tablets):** Rules out native-only C++/Rust/CUDA/Metal CAM backends and keeps us on WebGL2 (no compute shaders or `f64`/`i64`) rather than WebGPU or native GPU APIs.
- **CNC safety & precision contract:** Demands exact `Float64`/`int64` (`BigInt` fallback) gouge-safe geometry and deterministic output—ruling out lossy `Float32` GPU CAM or nondeterministic parallel heuristics.
- **Road to 1.0 scope (`PROJECT.md`):** Keeps Streams `01`–`04` self-contained and upstream-ready while quarantining distributed LAN compute (`Stream 05`) as opt-in / post-1.0.
- **Single-source-of-truth `.camj` / worker isolation:** Requires explicit structured-clone/SAB boundaries and snapshot-scoped cache invalidation rather than shared mutable scene graphs.
