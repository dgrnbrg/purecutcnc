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
  3. *Cross-CPU FMA:* Relaxed SIMD (`f32x4.relaxed_madd`) is deterministic on any given CPU, though heterogeneous LAN peers (one with Relaxed SIMD, one on `simd128`) can theoretically differ by 1 ULP on fused multiply-add.

---

## 4. PureCutCNC Product & Architectural Goals Bounding Future Avenues

Several optimization techniques used in desktop-only industrial CAM suites are intentionally constrained by [PROJECT.md](../../PROJECT.md) and [ARCHITECTURE.md](../../ARCHITECTURE.md):

1. **Browser-First + Tablet Surface (`PROJECT.md`):** PureCutCNC must run identically on Web, Tauri desktop, and iPad-class tablets. This precludes native-only Rust/C++ Rayon/CUDA/Metal CAM engines (unless maintained as a duplicate backend, violating single-codebase maintainability) and constrains GPU work to broadly supported WebGL2 rather than WebGPU compute shaders.
2. **CNC Safety & Precision Contract (`PROJECT.md`):** Toolpaths must never sacrifice gouge safety, coordinate precision, or explainable warnings. Exact `Float64` coordinates and `int64`/`BigInt` polygon predicates rule out `Float32`-only GPU CAM or approximate/nondeterministic parallel heuristics.
3. **Road to 1.0 Scope (`PROJECT.md`):** Streams `01`–`04` must remain completely self-contained and free of networked/distributed dependencies so they can land cleanly before 1.0. Distributed LAN compute (`Stream 05`) is intentionally isolated as opt-in / post-1.0 infrastructure.
4. **Immutable Project Store & Worker Boundary (`ARCHITECTURE.md`):** State flows through Zustand and `.camj` snapshots rather than shared mutable C++ scene graphs, requiring explicit TypedArray/SAB serialization hygiene and snapshot-scoped invalidation.

---

## 5. Prioritized Next Steps & Lower-Hanging Fruit

1. **Physical Two-Machine LAN Benchmarks (`v4 05`):** Measure bidirectional Ethernet/Wi-Fi performance between Apple M4 Max and Intel Core i5-9600K at realistic production finish stepovers (`7%` `opRoot`, `8%` `opRest`) to verify EWMA adaptation under real network RTT.
2. **Parallelize Cold HeightMap Rasterization & BVH Setup:** Cold `opRoot` and `opRest` still spend a noticeable fraction of startup time building the heightmap and `ExactCutterSupport` on one thread.
3. **Optimize Coordinator Post-Processing (`500k+` moves):** Vectorize or chunk `optimizeLinearMoves` and `applyFinishSurfaceChipLoadFeed` across workers when move counts exceed a threshold.
4. **Eliminate Tiny `fringeJobs` Round-Trips:** Inline small `< 2,048`-cell fringes in `planSurfaceRest3dAsync` when coordinator support is already warm.
5. **Re-Evaluate WebGPU Compute Later:** Once WebGPU is universally stable across Safari/iPadOS, Chromium, and Tauri WebViews, dense grid sweeps (`restPlanDrops`) are the cleanest candidate for a future GPU CAM kernel.
