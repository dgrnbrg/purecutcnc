# `compute-accel-v4` Surgical Regression Fix & Amdahl Serial-Wall Elimination Plan

**Base Stack:** `agentco/compute-accel-v3/03..05` (`PRs #52`–`#54` on `dgrnbrg/purecutcnc`) compared against `v2 04` (`PR #50`, `ead45523`) and `base` (`9128cbc2`)  
**Benchmark Reference:** [compute_accel_v3_benchmark_and_pr_report.md](v4-benchmark-and-pr-report.md)

> [!IMPORTANT]
> **`v3` solved two real problems (`JOIN_29+30` Warm `-5.50 s` / `1.31x`, and `0.99x` zero reverse-LAN slowdown vs. `v2`'s `0.70x`), but introduced two concrete regressions on light/medium STLs and hit an `~80%` coordinator-thread Amdahl ceiling that caps both local worker scaling (`1.29x` from `2w → 6w`) and LAN scaling (`1.20x` from `2w → 2w + 12w`).** Every regression and bottleneck below is traced to exact lines in `v3` and can be fixed surgically in `~350–500` LoC without architectural churn.

---

## 1. Exact Diagnosis: Where `v3` Won, Regressed, and Hit Amdahl's Wall

### 1.1 Per-Operation Warm `ms` Delta (`v2 04` → `v3 04`, `n = 5` M4 Max)

| STL (`Tris`, `Rough / Rest` Moves) | `Rough` (`v2 → v3`) | `Root` (`v2 → v3`) | `Rest` (`v2 → v3`) | `Total Warm` (`v2 → v3`) | Verdict & Root Cause |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`ONLAY_10`** (`347k`, `1.7k / 32k`) | `62.3 → 51.1 ms` (**`1.22x`**) | `71.6 → 77.9 ms` (`0.92x`) | `457.7 → 526.0 ms` (`0.87x`, **`+68 ms`**) | `590.7 → 682.2 ms` (`0.87x`) | Light `Rest` penalized by extra `fringeJobs` + `peelSetup` mesh clone |
| **`JOIN_04+05`** (`396k`, `10.8k / 420k`) | `3,865.9 → 4,544.2 ms` (`0.85x`, **`+678 ms`**) | `333.4 → 347.0 ms` (`0.96x`) | `8,917.3 → 8,507.7 ms` (**`1.05x`**, `-410 ms`) | `13,147.6 → 13,470.2 ms` (`0.98x`) | `Rough` hurt by `pointInPolygonWasm` per-point FFI copies + `HI_PRECISION` |
| **`JOIN_29+30`** (`750k`, `9.6k / 552k`) | `6,116.0 → 5,115.7 ms` (**`1.20x`**, `-1.00 s`) | `422.6 → 424.0 ms` (`1.00x`) | `16,694.3 → 12,184.9 ms` (**`1.37x`**, **`-4.51 s`**) | `23,222.4 → 17,724.8 ms` (**`1.31x`**, **`-5.50 s`**) | Big win from `cellSurfaceZCache` + deduped lift, but `~15.6 s` serial remains |
| **`ONLAY_01`** (`750k`, `2.8k / 80k`) | `161.5 → 377.8 ms` (`0.43x`, **`+216 ms`**) | `182.6 → 188.0 ms` (`0.97x`) | `1,634.2 → 2,082.3 ms` (`0.78x`, **`+448 ms`**) | `1,972.6 → 2,659.0 ms` (`0.74x`) | `>= 2` level worker clone (`+216 ms`) + `6 × 27 MB` `peelSetup` clone (`+448 ms`) |
| **4-STL Wall-Time Sum (`ms`)** | `10,205.6 → 10,088.8` (`1.01x`) | `1,010.2 → 1,037.0` (`0.97x`) | `27,703.5 → 23,300.9` (**`1.19x`**, **`-4.40 s`**) | `38,933.3 → 34,536.2` (**`1.13x`**, **`-4.40 s`**) | Heavy jobs faster; light-STL overhead & serial roughing masked gains |

### 1.2 Why the LAN Numbers Were `1.20x` (`2w + 12w`) and `0.99x` (`6w + 12w`)

1. **Loopback Contention Explains `6w + 12w = 0.99x` (Success, Not Failure):** On M4 Max `--suite lan`, both client and `12w` daemon ran on `ws://127.0.0.1:48729` sharing the same 16 CPU cores. At `6w` local, the calibrated router measured equal per-worker speed locally vs. loopback, sent **`0` blobs over WebSocket**, and finished at `0.99x–1.00x`—proving `v2`'s `0.66x–0.74x` reverse-offload bug is completely fixed.
2. **Amdahl's Law Explains `2w + 12w = 1.20x`:** Comparing **`local_2w_alone` (`23.45 s` Warm CAM)** against **`local_6w_alone` (`18.21 s` Warm CAM)** on `JOIN_29+30` (zero network!) isolates how much of `JOIN_29+30` is actually parallelized today using $T(N) = S + P / N$:

| Stage (`JOIN_29+30` Warm) | `2w` Solo (`ms`) | `6w` Solo (`ms`) | `2w + 12w` LAN (`ms`) | Implied Coordinator Serial $S$ (`ms`) | Implied Parallel $P$ at `1w` (`ms`) | Serial Share at `6w` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`opRough`** | `6,158` | `5,123` | `5,351` (`1.15x`) | **`~4,605 ms`** | `~3,106 ms` | **`90%` serial!** |
| **`opRoot`** | `500` | `444` | `479` (`1.04x`) | `~416 ms` | `~167 ms` | `94%` serial (cached) |
| **`opRest`** | `16,789` | `12,657` | `13,755` (`1.22x`) | **`~10,591 ms`** | `~12,396 ms` | **`84%` serial!** |
| **`Verify D1200`** | `1,991` | `1,444` | `1,584` (`1.26x`) | `~1,170 ms` | `~1,642 ms` | `81%` serial |
| **Total CAM** | **`23,447`** | **`18,212` (`1.29x`)** | **`19,589` (`1.20x`)** | **`~15,595 ms`** | **`~15,705 ms`** | **`85.6%` serial!** |

```mermaid
flowchart LR
  subgraph CurrentV3["Current v3 JOIN_29+30 Warm CAM: 18.21 s (6w M4 Max)"]
    SR["opRough Coordinator Serial: ~4.61 s\nemitRoughSurfaceFromPlans + pointInPolygonWasm\n+ foldSliceResults unions"]
    SP["opRest Coordinator Serial: ~10.59 s\nlinkCollectedRunsToPassMoves (552k moves)\n+ buildRestRegionsAndMask + chipLoadFeed"]
    PW["Actual Parallel Worker Pool: ~3.01 s\n(15.7 s / 6 workers — already fast!)"]
  end
```

Because `15.60 s` out of `18.21 s` (`85.6%`) never enters `ComputePool`, **even an infinite-core `0 ms` LAN cluster is mathematically capped at `23.45 / 15.60 = 1.50x` from `2w` (and `18.21 / 15.60 = 1.17x` from `6w`)** until we move `emitRoughSurfaceFromPlans` and `linkCollectedRunsToPassMoves` off the coordinator thread.

---

## 2. Surgical 4-Patch Fix Plan (`compute-accel-v4`)

### Patch 1 — Eliminate `opRough` Regressions (`pointInPolygonWasm` FFI Bug, `HI_PRECISION`, Shallow Dispatch Gate)
- **Files:** [index.ts](../../../src/engine/clipper2Wasm/index.ts#L770-L837), [clipper2_wasm.cpp](../../../src/engine/clipper2Wasm/clipper2_wasm.cpp#L319), [modelProtection.ts](../../../src/engine/toolpaths/modelProtection.ts), [roughSurface.ts](../../../src/engine/toolpaths/roughSurface.ts#L483), [surfaceStepdown3d.ts](../../../src/engine/toolpaths/surfaceStepdown3d.ts#L1679).
- **Exact Fixes:**
  1. **Kill per-point WASM polygon marshaling (`pointInPolygonWasm` & `clipperAreaWasm`):** In [index.ts](../../../src/engine/clipper2Wasm/index.ts#L770-L807), every single sample point along every pocket link (`safeLinkCheck` → `segmentInsideClipperPaths`) validates `isSafeCoord` (`O(N)`), copies all `2N` polygon vertices into WASM linear memory, and heap-allocates a C++ `Path64` just to raycast **1 point**. Replace single-point `pointInPolygon` and `area` with zero-allocation JS + a cached `WeakMap<ClipperPath, { minX, maxX, minY, maxY }>` AABB pre-filter in `segmentInsideClipperPaths` so `>90%` of rings reject in 4 scalar comparisons (`O(1)`).
  2. **Disable unnecessary software 128-bit integer math in WASM32 (`CLIPPER2_HI_PRECISION`):** Change `#define CLIPPER2_HI_PRECISION 1` → `0` in [clipper2_wasm.cpp](../../../src/engine/clipper2Wasm/clipper2_wasm.cpp#L319), tightening `MAX_SAFE_CLIPPER_COORD` in `index.ts` from `2^52` to `2^30` (`1.07e9`, which covers `±10,700 mm` at `DEFAULT_CLIPPER_SCALE = 1e5` with exact `int64_t` cross-products and clean fallback above `2^30`).
  3. **Complexity-gate worker dispatch:** Replace `levelWorkItems.length >= 2` ([roughSurface.ts](../../../src/engine/toolpaths/roughSurface.ts#L483), [surfaceStepdown3d.ts](../../../src/engine/toolpaths/surfaceStepdown3d.ts#L1679)) with `levels >= 6 || totalContourPoints >= 4000`, restoring `ONLAY_01` Warm `opRough` from `378 ms` back below `160 ms`.

### Patch 2 — Parallelize `emitRoughSurfaceFromPlans` (`cutOffsetRegionNode` + `safeLinkCheck` + `applyLevelFeed`) Across Workers & LAN
- **Files:** [roughSurface.ts](../../../src/engine/toolpaths/roughSurface.ts#L528-L900), [surfaceParallelKernels.ts](../../../src/engine/toolpaths/surfaceParallelKernels.ts#L481-L498).
- **Why It Works Cleanly:** As documented in [roughSurface.ts](../../../src/engine/toolpaths/roughSurface.ts#L664-L678), 3D roughing has **no cross-level footprint inheritance** (`entries synthesize against this level's own regions`) and `applyLevelFeed` runs strictly over each level's own moves ([roughSurface.ts](../../../src/engine/toolpaths/roughSurface.ts#L556-L588)). Only `currentPosition` (greedy region start anchor + inter-level `safeZ` rapid) and optional `trochoidalBudget` cross levels.
- **Exact Fix:** When `!coverage.trochoidal` (the standard offset/raster 3D roughing case), pre-chain deterministic per-level greedy anchor hints `(hintX, hintY)` on the coordinator in `< 0.5 ms`, then execute **both** `computeRoughLevelPlan` **and** per-level move emission (`cutOffsetRegionNode` / raster contours + `safeLinkCheck` + `applyLevelFeed`) inside `surface:rough-level-clear` workers! Return compact typed-array-packed `levelMoves`, deduplicated warning codes, and additive `EngagementTelemetry` stats, then stitch the `L - 1` inter-level `safeZ` transitions on the coordinator in `< 2 ms`.
- **Expected Win:** Eliminates `~3.8–4.0 s` of `opRough`'s `4.6 s` coordinator serial floor on M4 Max (`~10 s` on `DESKTOP-KL479RJ`), driving `opRough` to **`2.5x–3.5x` faster** and making `opRough` genuinely scale over LAN.

### Patch 3 — Eliminate Light-STL `opRest` Regressions (`-162 MB` `peelSetup` Clone + Zero-Setup Endpoint Lift + Single-Batch Fringe)
- **Files:** [surfaceRest3d.ts](../../../src/engine/toolpaths/surfaceRest3d.ts#L1018-L1153), [surfaceRest3dPeel.ts](../../../src/engine/toolpaths/surfaceRest3dPeel.ts#L2234-L2473).
- **Exact Fixes:**
  1. **Strip `positions`, `index`, and `heightMap` (`27 MB` on 750k-tri STLs) out of `RestPeelScanlineSetup`:** `restPeelScanlines` scanline generation only reads `stockZ`, `residualGrid`, and `rotatedContours`—it did **not** touch `positions`/`index` until `v3` bolted `mode: 'liftEndpoints'` onto `restPeelScanlines`, forcing `6 × 27 MB = 162 MB` of `postMessage` structured-clone copies on `ONLAY_01`!
  2. **Dispatch `liftEndpoints` onto the ALREADY-WARM `surface:rest-plan-drops` (`restDropContextKey`) kernel:** Every local and LAN worker already installed `dropSetup` (`positions` + `index` + `heightMap` + warm `ExactCutterSupport`) milliseconds earlier during `planSurfaceRest3dAsync`! Adding a `liftEndpoints` job mode to `surface:rest-plan-drops` transfers **`0` setup bytes** and builds **`0` extra `ExactCutterSupport` instances** (and for small jobs `< 8,192` unique endpoints when coordinator `supportCached` is warm, runs inline without a pool round-trip).
  3. **Fold 1-cell fringe dilation into the single `restPlanDrops` pass:** In [surfaceRest3d.ts](../../../src/engine/toolpaths/surfaceRest3d.ts#L1083-L1153), dilate candidate cells by 1 neighbor ring up front (or threshold tiny fringes `< 2,048` cells) instead of firing a second `restPlanDrops` batch.

### Patch 4 — Break `opRest`'s `~10.6 s` Coordinator Serial Wall (Sub-Phase Timing + Parallel Per-Pass Peel Linking & Chip-Load Feed)
- **Files:** [surfaceRest3dPeel.ts](../../../src/engine/toolpaths/surfaceRest3dPeel.ts#L2342-L2370), [surfaceRest3d.ts](../../../src/engine/toolpaths/surfaceRest3d.ts#L1082), [finishSurface.ts](../../../src/engine/toolpaths/finishSurface.ts#L1398-L1445).
- **Exact Fixes:**
  1. **First 10 minutes — Measure exact sub-phase ms on `JOIN_29+30`:** Log exact timings for `stockMap`, `restPlanDrops`, `buildRestRegionsAndMask`, `peelScanlines`, `linkCollectedRunsToPassMoves`, `strategyFinish`, `applyFinishSurfaceChipLoadFeed`, and `analyzeBallContact` so we attack the largest real consumers first.
  2. **Parallelize `linkCollectedRunsToPassMoves` per peel pass (`surfaceRest3dPeel.ts:2344`):** Each peel pass `p` (`layer 1 .. K-1`) links `runsByPass[p]` into `layerMoves` **completely independently** (`appendAll(allMoves, layerMoves)` at line `2369` has zero cross-pass state!). Run `linkCollectedRunsToPassMoves` across workers in parallel per pass (and chunked row-bands for large passes) using `precomputedCellFinal` + `rasterMask`.
  3. **Accelerate `buildRestRegionsAndMask` & `applyFinishSurfaceChipLoadFeed`:** Use `Clipper2` WASM for heavy rest-region polygon union/offsetting in `buildRestRegionsAndMask` (above complexity threshold) and vectorize/parallelize `applyFinishSurfaceChipLoadFeed` over `552k`-move arrays if sub-phase timing shows `> 1.5 s`.

---

## 3. Recommended Execution Mode: `/boost` vs. `/teamwork` vs. `/swarm`

| Mode | Fit for `v4` | Why |
| :--- | :---: | :--- |
| **`/boost`** | **Best Fit (Recommended)** | `v4` is a surgical `~400` LoC performance-tuning pass touching tightly coupled files (`roughSurface.ts`, `surfaceRest3d.ts`, `surfaceRest3dPeel.ts`, `surfaceParallelKernels.ts`). `/boost` enforces profile-first hypothesis testing, avoids cross-agent merge churn on shared kernel files, and gates **every single patch** on before/after `ms` measurement (keep only if faster, revert/adjust immediately if any STL regresses). |
| **`/teamwork`** | **Good Runner-Up** | Use `[skip-interview]` if you prefer parallel workers (Worker 1: `opRough` Patches 1–2; Worker 2: `opRest` Patches 3–4; Worker 3: rebase `04 → 05` + `n = 5` benchmark gate). Requires strict file boundaries on `surfaceParallelKernels.ts`. |
| **`/swarm`** | **Not Recommended Here** | Native swarm workers do not auto-mount MCP tools or workspace rules without extra CLI plumbing and add coordination overhead for a 4-file surgical optimization pass. |

---

## 4. Ready-to-Paste Prompts

### Option A (Recommended): `/boost` Surgical Pass

````markdown
/boost Execute the `compute-accel-v4` surgical regression-fix & Amdahl serial-wall elimination pass based on `docs/compute-accel/plans/v4-surgical-fix-plan.md`.

### Hard Guardrails
- **Never push to `upstream` (`PureCutCNC/purecutcnc`)** and **never edit `<main-repo>`**. Work strictly in `<worktrees>/compute-accel-v3-*` (updating `agentco/compute-accel-v3/03..05` + `bench-harness` and PRs `#52`–`#54` on `origin` `dgrnbrg/purecutcnc`, keeping `01`–`04` `PROJECT.md` Road-to-1.0 clean).
- **Empirical Keep-or-Revert Gate on Every Patch:** Profile sub-phase `ms` BEFORE editing, and verify every patch on all 4 STLs (`ONLAY_10`, `JOIN_04+05`, `JOIN_29+30`, `ONLAY_01`): zero light-STL regressions vs `v2 04` (`ead45523` — `ONLAY_01` Warm `<= 2,000 ms`, `ONLAY_10` Warm `<= 600 ms`), `JOIN_04+05` & `JOIN_29+30` `opRough` `>= 2.0x` vs `v2 04`, and `JOIN_29+30` coordinator serial floor cut from `~15.6 s` to `< 6 s`.

### Execution Steps
1. **Profile First (10 min):** Instrument sub-phase timings inside `opRough` (`stepdown`, `roughLevelPlan`, `emitRoughSurfaceFromPlans`, `safeLinkCheck`, `applyLevelFeed`) and `opRest` (`stockMap`, `restPlanDrops`, `buildRestRegionsAndMask`, `peelScanlines`, `linkCollectedRunsToPassMoves`, `liftEndpoints`, `strategyFinish`, `chipLoadFeed`, `ballContact`) on `JOIN_29+30` and `ONLAY_01` (`n = 1` Warm) to confirm exact millisecond weights.
2. **Patch 1 (`opRough` Regressions):** Replace WASM FFI `pointInPolygonWasm` / `clipperAreaWasm` single-point calls (`src/engine/clipper2Wasm/index.ts:770-837`) with zero-alloc JS + `WeakMap<ClipperPath, BBox>` AABB pre-filtering in `segmentInsideClipperPaths`; compile `clipper2_wasm.cpp` with `CLIPPER2_HI_PRECISION 0` (safe `2^30` coord guard + fallback); gate `roughLevelClear` / `stepdownLevels` worker dispatch on `levels >= 6 || totalContourPoints >= 4000`.
3. **Patch 2 (Parallel `emitRoughSurfaceFromPlans`):** For non-trochoidal 3D roughing, pre-chain deterministic per-level greedy start anchors on the coordinator and move per-level `cutOffsetRegionNode` / raster contour emission + `safeLinkCheck` + `applyLevelFeed` inside `surface:rough-level-clear` workers (returning packed move buffers, warnings, and additive `EngagementTelemetry`), stitching inter-level `safeZ` rapids on the coordinator.
4. **Patch 3 (`opRest` Light-STL Regressions):** Remove `positions`, `index`, and `heightMap` (`27 MB`) from `RestPeelScanlineSetup`; dispatch `liftEndpoints` (`tipZBatch`) onto the already-warm `surface:rest-plan-drops` (`restDropContextKey`) kernel (`0` setup bytes cloned; inline fast-path below threshold); eliminate the second `fringeJobs` pool round-trip in `planSurfaceRest3dAsync`.
5. **Patch 4 (`opRest` Coordinator Serial Wall):** Parallelize independent per-pass `linkCollectedRunsToPassMoves` across workers (`surface:rest-peel-scanlines`) and optimize the top remaining serial `opRest` sub-phase surfaced in Step 1 (`buildRestRegionsAndMask` / `applyFinishSurfaceChipLoadFeed`).
6. **Rebase, Verify & Re-Benchmark (`n = 5`):** Rebase `03 -> 04 -> 05` (updating LAN binary result codecs if `rough-level-clear` / `rest-plan-drops` payloads changed), pass `npm test`, `build:gates`, `check:worker-production`, Node-20 compat, and targeted E2E `6/6`, re-run `bench-compute-accel-v2.ts` (`n = 5` on `04` `cam,matrix,gpu` and `05` `lan --local-workers 2,6`), push to `origin` (`dgrnbrg/purecutcnc`), and update PRs `#52`–`#54` plus the cumulative/incremental report against the saved `base` and `v2 01..05` datasets.
````

### Option B (Alternative): `/teamwork [skip-interview]` Parallel Pass

````markdown
/teamwork [skip-interview] Execute the `compute-accel-v4` surgical regression-fix & Amdahl serial-wall elimination pass in `docs/compute-accel/plans/v4-surgical-fix-plan.md` across `<worktrees>/compute-accel-v3-*` (never touch `upstream` or `<main-repo>`; push only to `origin` `dgrnbrg/purecutcnc` updating PRs `#52`–`#54`; keep `01`–`04` Road-to-1.0 clean):
1. Stream A (`opRough` Fix & Full Level Parallelization): Fix `pointInPolygonWasm` per-point FFI copies (zero-alloc JS + `WeakMap` AABB pre-filter in `segmentInsideClipperPaths`), set `CLIPPER2_HI_PRECISION 0` (`2^30` guard), complexity-gate worker dispatch (`levels >= 6 || points >= 4000`), and move non-trochoidal per-level `cutOffsetRegionNode` + `safeLinkCheck` + `applyLevelFeed` into `surface:rough-level-clear` workers (`>= 2.0x` Warm `opRough` on `JOIN_04+05` & `JOIN_29+30`, `ONLAY_01` Warm `rough <= 165 ms`).
2. Stream B (`opRest` Zero-Clone Lift & Serial-Wall Elimination): Strip `27 MB` `positions`/`index`/`heightMap` from `RestPeelScanlineSetup`, route `liftEndpoints` onto warm `surface:rest-plan-drops` (`restDropContextKey`), remove the second `fringeJobs` round-trip, and parallelize independent per-pass `linkCollectedRunsToPassMoves` + top profiled `opRest` serial consumer (`ONLAY_01` Warm total `<= 2,000 ms`, `ONLAY_10` Warm `<= 600 ms`, `JOIN_29+30` coordinator serial `< 6 s`).
3. Stream C (Stack Rebase, LAN Binary Codec Sync & `n = 5` Report): Rebase `03 -> 04 -> 05`, sync Stream 05 LAN codecs/tests, pass all Gate 1/2 suites, run `n = 5` `04` (`cam,matrix,gpu`) and `05` (`lan --local-workers 2,6`), push `origin`, update PRs `#52`–`#54`, and publish updated cumulative/incremental tables against the saved `base` and `v2` JSON datasets.
````
