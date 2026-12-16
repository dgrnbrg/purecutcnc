# Shipping Recommendation: Streams 01–04 (Road-to-1.0 Core Stack)

**Recommendation:** Ship **Streams 01–04** (`PR #47`, `PR #48`, `PR #52`, `PR #53`) as a clean, linear, Road-to-1.0 stack, and keep **Stream 05** (`PR #54`, opt-in LAN Compute Cluster) deferred / post-1.0.

Across two completely different hardware architectures (`Apple M4 Max` macOS ARM64 and `Intel Core i5-9600K` + `NVIDIA RTX 2070 SUPER` Windows 11 x64), Streams `01`–`04` (`v5` on M4 Max; `v4` cross-arch on i5-9600K) deliver **`11x–17x` 3D CAM speedups** (`12.07x` Cold / `17.34x` Warm 4-STL avg and `11.10x` Cold / `14.24x` Warm wall-time on M4 Max), **`33x–88x` WebGL2 GPU heightfield simulation replay**, **100% deterministic move parity**, and **zero `PROJECT.md` Road-to-1.0 scope violations**. Physical Gigabit LAN testing (`Stream 05`) confirmed exact parity and clean reverse-offload gating, but showed thin net headroom over `4` local desktop cores (`1.10x` Warm at `2w`, `0.93x` at `4w`)—confirming Streams `01`–`04` capture nearly all practical value for 1.0 users.

All performance figures below are **relative multiples** against `agentco/compute-accel/base` (`9128cbc2`) or the preceding stream (`n = 5` on Apple M4 Max; `n = 5` `v4 04` vs. `n = 3` matched `base` on Intel i5-9600K).

---

## 1. PR-by-PR Plan & Value Summary

### PR 1 — Stream 01: WASM SIMD Mesh Kernel & Unified Pyramid (`PR #47`, `2d75af65`)
- **What it does:** Adds the hardened WebAssembly `simd128` mesh drop/slice kernel (`meshSimdWasm`, built via Clang `wasm32` + `wasm-ld`, using shared `wasmLoader.ts` with automatic `simd128` → JS fallback), unifies four duplicate heightmap pyramids into one `reach >= 8` Max-Z pyramid (with deduplicated branch-and-bound traversal), adds WeakMap mesh fingerprinting, and upgrades `ConstantScallop` to Dial-only radix bucketing (`DialRadixQueue`).
- **Why it is valuable:** Delivers an immediate **`1.64x` Cold / `1.71x` Warm** 4-STL CAM speedup on a single thread with zero worker-pool complexity, establishing the fast inner loop that every downstream worker multiplies.

### PR 2 — Stream 02: Multiplexed `<=6`-Worker `ComputePool` & SAB (`PR #48`, `2bf14cc8`)
- **What it does:** Introduces one shared, memory-governed (`512 MiB` LRU) multiplexed `ComputePool` capped at `<= 6` workers (`min(6, max(1, cores - 2))`), shared `subWorkerRunner.ts` + `webLockPoolHost.ts` transport helpers, `SharedArrayBuffer` backing for `HeightMap.data`, chunked `AtomicsWorkQueue` claims, and `COOP`/`COEP` headers.
- **Why it is valuable:** Pure infrastructure (`1.00x–1.01x` incremental on its own), designed to prevent the `v1` 80-worker explosion and per-batch clone overhead so Streams `03` and `04` scale cleanly within browser/tablet memory budgets.

### PR 3 — Stream 03 (`v5`): Parallel 3D CAM, Clipper2 WASM SIMD, Deferred Ball-Contact & Cold-Start Accel (`PR #52`, `adc3d344`)
- **What it does:** Builds on `v4` (parallel roughing/finishing/rest planning/peeling/pass-linking across `15` pooled `ComputePool` kernels, `O(1)` 2-bit raster peel mask, snapshot `linkedRest` cache, Boost-1.0 Clipper2 WASM SIMD built against pinned `wasi-sdk-35.0` + `wasm-ld` with zero WASI imports and `O(1)` free-list via shared `wasmLoader.ts`, zero-alloc JS PIP + 128-bit fallback, exact 64-bit cache signatures) with `v5` local Amdahl reductions: deferred single-pass `analyzeBallContactAsync` after synchronous `optimizeLinearMoves` + `applyClampWarnings` (plus synchronous `applyFinishSurfaceChipLoadFeed` and sequential `computeCleanupLevelFloorPlan` floor planning after Tier B `B1`/`B2`/`B4` ablation), inline warm `< 2,048`-cell `fringeJobs`, parallel SAB `buildHeightMapAsync` (`surface:heightmap-bands` with non-SAB fallback), and shared mesh-level `SoaMeshHandle` + `bucketTopZ` reuse across tools with matching `supportBucketRadius`.
- **Why it is valuable:** Delivers **`1.08x` Cold / `1.11x` Warm** 4-STL avg (**`1.10x` Cold / `1.15x` Warm** wall-time; **`1.25x` Warm** on `JOIN_29+30`) incremental over `v4`, reaching **`12.07x` Cold / `17.34x` Warm** 4-STL avg (**`11.10x` Cold / `14.24x` Warm** wall-time) cumulative vs. `base` on Apple M4 Max with 100% exact move parity.

### PR 4 — Stream 04 (`v5`): Tiled CPU Sim/Verify & WebGL2 GPU Heightfield Replay (`PR #53`, `0597026b`)
- **What it does:** Adds modular tiled multi-worker CPU Simulation/Verify (`B6`: `4.35x`, `B7`: `3.36x` on M4 Max), full WebGL2 GPU heightfield material removal (`gpuReplay.ts`, sharing `playback.ts` `subdivideMoves`/`moveLength`/`interpolatePoint`) with order-independent depth-packed winner IDs, `DEPTH_COMPONENT32F` `!hasFloatBlend` compatibility fallback, persistent `gl.RED` PBO async readback, `MessageChannel` fast PBO polling, and `P0` tapered-ball shank/9th-tool fixes.
- **Why it is valuable:** Turns Detail-1200 simulation playback from seconds into interactive frames—**`33.40x` render / `34.03x` readback** on Apple M4 Max (ANGLE Metal) and **`84.85x` render / `88.00x` readback** on NVIDIA RTX 2070 SUPER (ANGLE D3D11)—with `100%` exact `minTopZ` parity and clean CPU fallback.

---

## 2. Line-of-Code (LoC) Impact Across Streams 01–04

Measured directly via `git diff --numstat` across `9128cbc2` → `2d75af65` → `2bf14cc8` → `adc3d344` → `0597026b` (after `wasi-sdk-35.0` + `wasm-ld`, shared `wasmLoader.ts` + single `simd128` tier, shared sub-worker/Web-Lock/Node transport, pyramid traversal deduplication, CAM worker marshaling cleanup, simulation pool/kernel cleanup, Phase 1 structural deduplication / dead-export pruning to `00a068b6`, and Tier A + Recommended Tier B `B1`–`B4` simplification to `0597026b`). Vendored unaltered upstream Boost-1.0 Clipper2 C++ (`12` files, `+8,636`), docs/meta (`12` files across `docs/`, `planning/`, `INDEX.md`, `vite.config.ts`, `+155 / -36`, net `+119`), and `2` `.wasm` binaries are separated from authored production and test code.

| Stream (PR) | Total Diff (`+Add / -Del`) | Authored Prod (`+Add / -Del`, Net, Delta vs. `00a068b6` / `73979309` / Pre-Refactor `v5`) | Tests / E2E (Net) | Vendored Upstream |
| :--- | :---: | :---: | :---: | :---: |
| **01** (`#47`, `2d75af65`) vs. `base` | `38f` (`+11,281 / -753`) | `22f` (`+7,978 / -716`, net `+7,262`; **`-134`** vs. `e0a66dfc`, **`-1,224`** vs. pre-refactor `v5` `+8,486`) | `11f` (`+3,246`) | `0` |
| **02** (`#48`, `2bf14cc8`) vs. `01` | `30f` (`+6,589 / -1,428`) | `18f` (`+4,003 / -640`, net `+3,363`; **`-85`** vs. `04c5eb49` `+3,448`) | `7f` (`+1,769`) | `0` |
| **03** (`#52`, `adc3d344`) vs. `02` | `63f` (`+26,894 / -3,560`) | `35f` (`+14,710 / -3,524`, net `+11,186`; **`-1,236`** vs. `b35ef756`, **`-2,524`** vs. `d77cde10`, **`-5,682`** vs. pre-refactor `v5` `+16,868`) | `10f` (`+3,493`) | `12f` (`+8,636`) |
| **04** (`#53`, `0597026b`) vs. `03` | `44f` (`+12,919 / -2,591`) | `32f` (`+8,955 / -2,572`, net `+6,383`; **`-259`** vs. `00a068b6`, **`-663`** vs. `73979309`, **`-1,384`** vs. pre-refactor `v5` `+7,767`) | `8f` (`+3,894`) | `0` |
| **Total `01`–`04` (`v5`)** vs. `base` | **`148f`** (`+57,427 / -8,076`) | **`89f`** distinct (`+35,395 / -7,201`, net **`+28,194`**; **`-1,559`** vs. `00a068b6` `+29,753`, **`-3,425`** vs. `9128cbc2..73979309` `+31,619`, **`-8,358`** vs. pre-refactor `v5` `+36,552`) | **`33f`** (`+12,402`) | **`12f`** (`+8,636`) |

*Matched `n = 5` re-verification (`0597026b` vs. `73979309` and `00a068b6`, Apple M4 Max):* preserved **100% exact CAM & `B1`–`B8` move-count parity and `gpuMinTopZ` parity**, improved overall 4-STL CAM wall-time (`-2.44%` Cold / `-1.04%` Warm vs. `73979309`; `-1.37%` Cold / `-0.99%` Warm vs. `00a068b6`), and stayed within Metal `n = 5` variance on WebGL2 GPU Replay (see [architecture-and-tradeoffs.md §6](architecture-and-tradeoffs.md#6-evidence-gated-simplification--ab-ablation-log--3425-authored-prod-loc)).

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

With `v5` deferred single-pass ball-contact telemetry (`1.25x` Warm on `JOIN_29+30`), parallel SAB `buildHeightMapAsync`, shared `SoaMeshHandle` reuse, and bidirectional physical Gigabit LAN validation complete, the remaining follow-ups on top of `v5` Streams `01`–`04` (`0597026b`) are strictly **incremental**:

| Follow-Up Opportunity | Realistic Incremental `6w` Gain (M4 Max) | Scope & Effort |
| :--- | :---: | :--- |
| **1. SAB-backed mesh triangles for cold `opRough` / `opRoot`** (`buildMeshSliceIndex`, `buildHeightMapAsync`, base64 decode) | **`1.08x–1.15x` Cold** on `750k`-tri STLs (`1.00x` Warm) | First-load UX only; avoids cold structured-clone copies |
| **2. Opt-in `Stream 05` LAN (`#54`, post-1.0)** | `1.10x` Warm (`2w` i5→M4) today; tighten wire-cost weight | Best reserved for `1–2w` tablets; `surface:heightmap-bands` & SAB jobs forced local-only |
| **3. Future WebGPU dense grid sweeps** | Revisit once WebGPU is baseline on Safari/iPadOS & Tauri | `restPlanDrops` only; blocked by current WebGL2 browser target |
