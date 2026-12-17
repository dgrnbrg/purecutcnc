# Shipping Recommendation: Streams 01–04 (Road-to-1.0 Core Stack)

**Recommendation:** Ship **Streams 01–04** (`PR #47`, `PR #48`, `PR #52`, `PR #53`) as a clean, linear, Road-to-1.0 stack, and keep **Stream 05** (`PR #54`, opt-in LAN Compute Cluster) deferred / post-1.0.

Across two completely different hardware architectures (`Apple M4 Max` macOS ARM64 and `Intel Core i5-9600K` + `NVIDIA RTX 2070 SUPER` Windows 11 x64), Streams `01`–`04` (`v5` on M4 Max; `v4` cross-arch on i5-9600K) deliver **`11x–17x` 3D CAM speedups** (`12.07x` Cold / `17.34x` Warm 4-STL avg and `11.10x` Cold / `14.24x` Warm wall-time on M4 Max), **`33x–88x` WebGL2 GPU heightfield simulation replay**, **100% deterministic move parity**, and **zero `PROJECT.md` Road-to-1.0 scope violations**. Physical Gigabit LAN testing (`Stream 05`) confirmed exact parity and clean reverse-offload gating, but showed thin net headroom over `4` local desktop cores (`1.10x` Warm at `2w`, `0.93x` at `4w`)—confirming Streams `01`–`04` capture nearly all practical value for 1.0 users.

All performance figures below are **relative multiples** against `agentco/compute-accel/base` (`9128cbc2`) or the preceding stream (`n = 5` on Apple M4 Max; `n = 5` `v4 04` vs. `n = 3` matched `base` on Intel i5-9600K).

---

## 1. PR-by-PR Plan & Value Summary

### PR 1 — Stream 01: WASM SIMD Mesh Kernel & Unified Pyramid (`PR #47`, `fdac500a`)
- **What it does:** Adds the hardened WebAssembly `simd128` mesh drop/slice kernel (`meshSimdWasm`, built via Clang `wasm32` + `wasm-ld`, using shared `wasmLoader.ts` with automatic `simd128` → JS fallback), unifies four duplicate heightmap pyramids into one `reach >= 8` Max-Z pyramid (with deduplicated branch-and-bound traversal), adds WeakMap mesh fingerprinting, and upgrades `ConstantScallop` to Dial-only radix bucketing (`DialRadixQueue`).
- **Why it is valuable:** Delivers an immediate **`1.64x` Cold / `1.71x` Warm** 4-STL CAM speedup on a single thread with zero worker-pool complexity, establishing the fast inner loop that every downstream worker multiplies.

### PR 2 — Stream 02: Multiplexed `<=6`-Worker `ComputePool` & SAB (`PR #48`, `b55656da`)
- **What it does:** Introduces one shared, memory-governed (`512 MiB` LRU) multiplexed `ComputePool` capped at `<= 6` workers (`min(6, max(1, cores - 2))`), shared `subWorkerRunner.ts` + `webLockPoolHost.ts` transport helpers, `SharedArrayBuffer` backing for `HeightMap.data`, chunked `AtomicsWorkQueue` claims, and `COOP`/`COEP` headers.
- **Why it is valuable:** Pure infrastructure (`1.00x–1.01x` incremental on its own), designed to prevent the `v1` 80-worker explosion and per-batch clone overhead so Streams `03` and `04` scale cleanly within browser/tablet memory budgets.

### PR 3 — Stream 03 (`v5`): Parallel 3D CAM, Clipper2 WASM SIMD, Deferred Ball-Contact & Cold-Start Accel (`PR #52`, `49e27cbd`)
- **What it does:** Builds on `v4` (parallel roughing/finishing/rest planning/peeling/pass-linking across `13` pooled `ComputePool` kernels after `roughLevels` and `linkedRestSweep` cuts, `O(1)` 2-bit raster peel mask, snapshot `linkedRest` cache, Boost-1.0 Clipper2 WASM SIMD built against pinned `wasi-sdk-35.0` + `wasm-ld` with zero WASI imports and `O(1)` free-list via shared `wasmLoader.ts`, zero-alloc JS PIP + 128-bit fallback, exact 64-bit cache signatures) with `v5` local Amdahl reductions: deferred single-pass `analyzeBallContactAsync` after synchronous `optimizeLinearMoves` + `applyClampWarnings` (plus synchronous `applyFinishSurfaceChipLoadFeed` and sequential `computeCleanupLevelFloorPlan` floor planning after Tier B `B1`/`B2`/`B4` ablation), inline warm `< 2,048`-cell `fringeJobs`, parallel SAB `buildHeightMapAsync` (`surface:heightmap-bands` with non-SAB fallback), and shared mesh-level `SoaMeshHandle` + `bucketTopZ` reuse across tools with matching `supportBucketRadius`.
- **Why it is valuable:** Delivers **`1.08x` Cold / `1.11x` Warm** 4-STL avg (**`1.10x` Cold / `1.15x` Warm** wall-time; **`1.25x` Warm** on `JOIN_29+30`) incremental over `v4`, reaching **`12.07x` Cold / `17.34x` Warm** 4-STL avg (**`11.10x` Cold / `14.24x` Warm** wall-time) cumulative vs. `base` on Apple M4 Max with 100% exact move parity.

### PR 4 — Stream 04 (`v5`): Tiled CPU Sim/Verify & WebGL2 GPU Heightfield Replay (`PR #53`, `197a281f`)
- **What it does:** Adds modular tiled multi-worker CPU Simulation/Verify via `createComputeMultiplexer` tiled Sim/Verify sub-pools and extracted `stripPartition.ts` (`B6`: `4.35x`, `B7`: `3.36x` on M4 Max), single-path `EXT_float_blend` WebGL2 GPU heightfield material removal (`gpuReplay.ts`, sharing `playback.ts` `subdivideMoves`/`moveLength`/`interpolatePoint`) with order-independent depth-packed winner IDs and clean CPU fallback when `EXT_float_blend` is absent (after dropping the `!hasFloatBlend` `DEPTH_COMPONENT32F` Pass 1 fallback), persistent `gl.RED` PBO async readback, `MessageChannel` fast PBO polling, and `P0` tapered-ball shank/9th-tool fixes.
- **Why it is valuable:** Turns Detail-1200 simulation playback from seconds into interactive frames—**`33.40x` render / `34.03x` readback** on Apple M4 Max (ANGLE Metal) and **`84.85x` render / `88.00x` readback** on NVIDIA RTX 2070 SUPER (ANGLE D3D11)—with `100%` exact `minTopZ` parity and clean CPU fallback.

---

## 2. Line-of-Code (LoC) Impact Across Streams 01–04

Measured directly via `git diff --numstat` across `9128cbc2` → `fdac500a` → `b55656da` → `49e27cbd` → `197a281f` (after `wasi-sdk-35.0` + `wasm-ld`, shared `wasmLoader.ts` + single `simd128` tier, shared sub-worker/Web-Lock/Node transport, pyramid traversal deduplication, CAM worker marshaling cleanup, simulation pool/kernel cleanup, Phase 1 structural deduplication to `00a068b6`, Tier A + Recommended Tier B `B1`–`B4` simplification to `0597026b`, and Tiers 1–4 dead-code/scope pruning and modular consolidation to `197a281f`). Vendored unaltered upstream Boost-1.0 Clipper2 C++ (`12` files, `+8,636`), docs/meta/scripts/bins (`18` files across `docs/`, `planning/`, `INDEX.md`, `scripts/`, `.wasm`, and `vite.config.ts`, `+204` net), and authored test/production splits are separated below.

| Stream (PR) | Total Diff (`+Add / -Del`, Net) | Authored Prod (`+Add / -Del`, Net, Delta vs. Prior / `73979309` / Pre-Refactor `v5`) | Tests / E2E (Net) | Vendored Upstream |
| :--- | :---: | :---: | :---: | :---: |
| **01** (`#47`, `fdac500a`) vs. `base` | `41f` (`+11,751 / -767`, net `+10,984`) | `23f` (`+8,245 / -729`, net `+7,516`; **`+254`** vs. `2d75af65` from extracted `surfacePyramid`/`wasmLoader`/`wasm-build-common` modules) | `12f` (`+3,433`) | `0` |
| **02** (`#48`, `b55656da`) vs. `01` | `30f` (`+6,453 / -1,428`, net `+5,025`) | `16f` (`+3,844 / -636`, net `+3,208`; **`-155`** vs. `2bf14cc8`) | `7f` (`+1,778`) | `0` |
| **03** (`#52`, `49e27cbd`) vs. `02` | `63f` (`+26,999 / -4,354`, net `+22,645`) | `32f` (`+14,756 / -4,318`, net `+10,438`; **`-748`** vs. `adc3d344`) | `10f` (`+3,503`) | `12f` (`+8,636`) |
| **04** (`#53`, `197a281f`) vs. `03` | `49f` (`+12,873 / -2,874`, net `+9,999`) | `36f` (`+8,887 / -2,855`, net `+6,032`; **`-351`** vs. `0597026b`) | `8f` (`+3,905`) | `0` |
| **Total `01`–`04` (`v5`)** vs. `base` | **`155f`** (`+57,636 / -8,983`, net `+48,653`) | **`91f`** distinct (`+35,297 / -8,103`, net **`+27,194`**; **`-1,000`** vs. `0597026b` `+28,194`, **`-4,425`** vs. `73979309` `+31,619`, **`-9,358`** vs. pre-refactor `v5` `+36,552`) | **`34f`** (`+12,619`) | **`12f`** (`+8,636`) |

*Matched `n = 5` re-verification (`197a281f` vs. `0597026b` and `73979309`, Apple M4 Max):* preserved **100% exact CAM & `B1`–`B8` move-count parity and `gpuMinTopZ` parity**, improved overall 4-STL CAM wall-time (`14,032.2 ms` Cold / `11,182.9 ms` Warm: **`-2.08%` / `-2.52%`** vs. `0597026b`, **`-4.47%` / `-3.54%`** vs. `73979309`), and reached **`32.59x` render / `33.35x` readback avg** on WebGL2 GPU Replay (`-7.0%` to `-15.6%` faster vs. `0597026b`; see [architecture-and-tradeoffs.md §6](architecture-and-tradeoffs.md#6-evidence-gated-simplification--ab-ablation-log--4425-authored-prod-loc)).

---

## 3. Benchmark Summaries by Stream

### 3.1 4-STL CAM Rollup by Stream (Apple M4 Max, `6` Sub-Workers)

| Stream (PR) | Mode | Overall Cold (Avg / Geom) | Overall Warm (Avg / Geom) |
| :--- | :---: | :---: | :---: |
| **01** (`#47`) vs. `base` | Cumul = Incr | `1.64x` (`1.60x`) | `1.71x` (`1.67x`) |
| **02** (`#48`) vs. `01` | Incremental | `1.00x` (`1.00x`) | `1.01x` (`1.01x`) |
| **03** (`#52`) vs. `02` | Incremental | **`6.69x`** (`6.52x`) | **`9.15x`** (`8.93x`) |
| **04** (`#53`) vs. `03` (CAM) | Incremental | `1.03x` (`1.03x`) | `0.99x` (`0.99x`) |
| **04 (`v4`)** (`#53`) vs. `base` (CAM) | Cumulative | `11.09x` (`10.82x`) | `15.77x` (`14.85x`) |
| **04 (`v5`)** (`#53`) vs. `04 (v4)` (CAM) | **Incremental (`v5/v4`)** | **`1.08x`** (`1.08x`) | **`1.11x`** (`1.11x`; `1.25x` `JOIN_29+30`) |
| **04 (`v5`)** (`#53`) vs. `base` (CAM) | **Cumulative (`v5`)** | **`12.07x`** (`11.69x`) | **`17.34x`** (`16.42x`) |

### 3.2 Final `01`–`04` Stack Across Hardware Architectures

| Hardware Architecture | 4-STL CAM Cold (Avg / Wall) | 4-STL CAM Warm (Avg / Wall) | `B1`–`B8` Matrix | GPU Replay (Render / Readback) |
| :--- | :---: | :---: | :---: | :---: |
| **Apple M4 Max** (`16` cores, `6w`, Metal, **`v5`**) | **`12.07x` / `11.10x`** | **`17.34x` / `14.24x`** | **`2.75x`** (`2.58x` geom) | **`33.40x` / `34.03x`** |
| **Intel i5-9600K + RTX 2070 SUPER** (`6` cores, `4w`, D3D11) | **`10.71x` / `9.82x`** | **`13.56x` / `11.06x`** | **`2.00x`** (`1.94x` geom) | **`84.85x` / `88.00x`** |

---

## 4. Per-Operation Breakdowns (`v4` Reference: `opRough`, `opRoot`, `opRest`)

*(Cross-architecture `v4 04` per-op reference; `v5 04` adds an incremental `1.08x` Cold / `1.11x` Warm 4-STL avg and `1.25x` Warm on `JOIN_29+30` on top of these figures—see Section 3.1 and [benchmarks-summary.md](benchmarks-summary.md).)*

### 4.1 Per-Stream Cumulative Per-Op Progression (`v4`, Apple M4 Max, 4-STL Equal-Weighted Avg vs. `base`)

| Stream (PR) | `opRough` (Cold / Warm) | `opRoot` (Cold / Warm) | `opRest` (Cold / Warm) |
| :--- | :---: | :---: | :---: |
| **01** (`#47`) | `1.01x` / `1.19x` | `1.36x` / `1.93x` | `1.70x` / `1.73x` |
| **02** (`#48`) | `1.02x` / `1.20x` | `1.40x` / `1.91x` | `1.72x` / `1.76x` |
| **03** (`#52`) | **`2.76x` / `5.15x`** | **`1.80x` / `4.16x`** | **`14.71x` / `17.98x`** |
| **04** (`#53`) | **`2.83x` / `5.19x`** | **`1.90x` / `4.11x`** | **`14.76x` / `17.71x`** |

### 4.2 `v4 04` Per-Op Breakdown by Hardware Architecture (4-STL Avg vs. `base`)

| CPU Architecture | `opRough` (Cold / Warm) | `opRoot` (Cold / Warm) | `opRest` (Cold / Warm) |
| :--- | :---: | :---: | :---: |
| **Apple M4 Max** (`6w`) | `2.83x` / **`5.19x`** | `1.90x` / **`4.11x`** | `14.76x` / **`17.71x`** |
| **Intel Core i5-9600K** (`4w`) | `2.61x` / **`4.89x`** | `2.22x` / **`4.51x`** | `14.42x` / **`14.96x`** |

### 4.3 `v4 04` Per-STL Warm Per-Op Multiples (`M4 Max` | `i5-9600K`)

| Production STL (`Tris`) | Overall Warm (`M4` \| `i5`) | `opRough` Warm (`M4` \| `i5`) | `opRoot` Warm (`M4` \| `i5`) | `opRest` Warm (`M4` \| `i5`) |
| :--- | :---: | :---: | :---: | :---: |
| **`ONLAY_10`** (`347k`) | `21.29x` \| `19.18x` | `5.14x` \| `3.53x` | `4.83x` \| `4.44x` | `23.39x` \| `20.83x` |
| **`JOIN_04+05`** (`396k`) | `8.77x` \| `7.90x` | `3.49x` \| `3.27x` | `3.33x` \| `3.78x` | `11.08x` \| `9.70x` |
| **`JOIN_29+30`** (`750k`) | `13.05x` \| `11.56x` | `8.94x` \| `9.01x` | `2.98x` \| `3.28x` | `14.54x` \| `12.75x` |
| **`ONLAY_01`** (`750k`) | `19.97x` \| `15.57x` | `3.19x` \| `3.76x` | `5.31x` \| `6.54x` | `21.85x` \| `16.56x` |

---

## 5. Post-Shipping Next Steps (Post-`v5` & LAN Validation)

With `v5` deferred single-pass ball-contact telemetry (`1.25x` Warm on `JOIN_29+30`), parallel SAB `buildHeightMapAsync`, shared `SoaMeshHandle` reuse, and bidirectional physical Gigabit LAN validation complete, the remaining follow-ups on top of `v5` Streams `01`–`04` (`197a281f`) are strictly **incremental**:

| Follow-Up Opportunity | Realistic Incremental `6w` Gain (M4 Max) | Scope & Effort |
| :--- | :---: | :--- |
| **1. SAB-backed mesh triangles for cold `opRough` / `opRoot`** (`buildMeshSliceIndex`, `buildHeightMapAsync`, base64 decode) | **`1.08x–1.15x` Cold** on `750k`-tri STLs (`1.00x` Warm) | First-load UX only; avoids cold structured-clone copies |
| **2. Opt-in `Stream 05` LAN (`#54`, post-1.0)** | `1.10x` Warm (`2w` i5→M4) today; tighten wire-cost weight | Best reserved for `1–2w` tablets; `surface:heightmap-bands` & SAB jobs forced local-only |
| **3. Future WebGPU dense grid sweeps** | Revisit once WebGPU is baseline on Safari/iPadOS & Tauri | `restPlanDrops` only; blocked by current WebGL2 browser target |
