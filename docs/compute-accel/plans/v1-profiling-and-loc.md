# `compute-accel` Unified Per-PR LoC, Incremental & Cumulative Speedup Matrix

**Environment:** Apple M4 Max (16 physical/logical cores), ANGLE Metal WebGL2 (`Apple M4 Max`), Node `v26.14.0`.
**Baseline:** `agentco/compute-accel/base` (`9128cbc2`, tip of `relief-1395`).
**Unified head:** `agentco/compute-accel/wave5-merged` (`b90fdb22`, Gate 1 + Gate 2 `PASS`).
**Methodology:** Every branch in the DAG was timed in an isolated process on the **exact same 8 workloads** (median of 3 timed iterations after 1 warmup), enabling all engines shipped by that branch (`clipperWasm`, `meshSimdWasm`, warm 6-worker `NodeComputePool`, persistent multiplexed `simulation:tiled` pool). Browser GPU streams (`#32`, `#33`) were timed on real headless Chromium ANGLE Metal WebGL2. Multi-machine PR #46 (`#35`) is excluded from profiling as requested.

### Benchmark Columns & Large-3D-Carve Weights (Sum = `100%`)
Weighted aggregate speedup is the **weighted geometric mean** $\exp\!\left(\sum w_i \ln S_i\right)$ so that $\text{Cumulative} = \prod \text{Incremental}$ holds exactly and large detailed 3D carves carry **95%** of total weight:

| Col | Workload (from recent perf-regression bugfix PRs) | Weight | Baseline (`9128cbc2`) |
| --- | --- | ---: | ---: |
| **B1** | `synthetic-53k-relief` (`120×120 mm`, 4 mm ball, stepover 0.15) Parallel (`#1375`) | **15%** | `164.17 ms` |
| **B2** | `synthetic-53k-relief` (`120×120 mm`, 4 mm ball, stepover 0.15) Constant Scallop (`#1375`) | **15%** | `488.37 ms` |
| **B3** | `synthetic-53k-relief` (`120×120 mm`, 4 mm ball) Waterline (`#1375`) | **15%** | `190.44 ms` |
| **B4** | `synthetic-53k-relief` 60° V-bit Waterline (`#1379` + `#1375`) | **15%** | `141.91 ms` |
| **B5** | `94k-tri undercut relief` (`4"×3"`, 1/8" flat, 6 levels) 3D Rough (`#1378`) | **15%** | `161.84 ms` |
| **B6** | `synthetic-53k-relief` (`40,202` moves, Detail 1200) Sim Replay (`#1374`) | **10%** | `281.24 ms` (`278.6 ms` browser CPU) |
| **B7** | `synthetic-53k-relief` (`40,202` moves, Detail 1200) Model Verify (`#1374`/`#1268`) | **10%** | `1,014.46 ms` (`81.1 ms` Pass-4 browser CPU) |
| **B8** | `issue-401-cone-finish.camj` Parallel + Waterline combined (`#1375`/`#1379`) | **5%** | `290.42 ms` |

---

## 1. Unified Per-PR LoC & Speedup Table (Incremental vs Direct Parent & Cumulative vs Baseline `9128cbc2`)

Each PR with a hard dependency shows **two rows**: **`Inc`** (this PR alone vs its direct stack parent) and **`Cum`** (total speedup of this PR + its dependency stack vs baseline `9128cbc2`). Root Wave 1 PRs (`#36`, `#37`, `#38`) and `#39` (parent `#27` is neutral infrastructure) have identical Inc and Cum.

| PR / Issue | Stream (`@SHA`) & Hard Dependency | Mode | LoC (`+Add / -Del`) [Prod / Test] | B1: 53k Par (15%) | B2: 53k Scallop (15%) | B3: 53k WL (15%) | B4: 53k V60° WL (15%) | B5: 94k Rough+UC (15%) | B6: Sim Replay D1200 (10%) | B7: Sim Verify D1200 (10%) | B8: Cone 401 (5%) | **Weighted Agg** |
| --- | --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **#36 (`#25`)** | `heightmap-parabola-pyramid` (`f86c74d6`) ← `base` | Inc=Cum | `+2,897 / -154` (net `+2,743`, 7f)<br>P: `+2,302/-154` · T: `+595/-0` | `0.86×` | `1.04×` | `1.08×` | `1.05×` | `1.05×` | `1.03×` | `1.07×` | `1.07×` | **`1.02×`** |
| **#37 (`#27`)** | `nested-subworker-pool` (`0f002dd0`) ← `base` | Inc=Cum | `+3,378 / -42` (net `+3,336`, 15f)<br>P: `+2,362/-5` · T: `+1,016/-37` | `1.00×`\* | `1.00×`\* | `1.00×`\* | `1.00×`\* | `1.00×`\* | `1.00×`\* | `1.00×`\* | `1.00×`\* | **`1.00×`**\* |
| **#38 (`#26`)** | `worker-cache-scallop-rest` (`0bdb400b`) ← `base` | Inc=Cum | `+2,166 / -302` (net `+1,864`, 12f)<br>P: `+1,232/-300` · T: `+934/-2` | `0.89×` | `1.03×` | `1.08×` | `1.06×` | **`1.63×`** | `1.00×` | `1.10×` | `1.04×` | **`1.10×`** |
| *(Wave 1)* | `wave1-merged` (`6a8ae2a1`: `#25`+`#26`+`#27`) | Cum | *(merge checkpoint)* | `0.83×` | `0.98×` | `1.00×` | `0.94×` | **`1.67×`** | `0.99×` | `1.07×` | `0.98×` | **`1.05×`** |
| **#40 (`#28`)** | `parallel-finish-rest-rough` (`f01a9d99`) ← `wave1` | **Inc** | `+7,261 / -2,011` (net `+5,250`, 20f)<br>P: `+6,008/-2,011` · T: `+1,253/-0` | **`1.35×`** | `1.09×` | `1.01×` | **`1.49×`** | `0.78×` | `0.95×` | `0.99×` | **`1.16×`** | **`1.09×`** |
| **#40 (`#28`)** | *(cumulative stack: `base` → `wave1` → `#28`)* | **Cum** | — | **`1.13×`** | `1.07×` | `1.02×` | **`1.40×`** | **`1.30×`** | `0.94×` | `1.06×` | **`1.14×`** | **`1.14×`** |
| **#39 (`#29`)** | `tiled-cpu-sim-verify` (`c0668294`) ← `#27` | Inc=Cum | `+7,074 / -1,737` (net `+5,337`, 15f)<br>P: `+5,713/-1,731` · T: `+1,361/-6` | `0.82×` | `0.91×` | `0.96×` | `0.95×` | `1.06×` | **`2.56×`** | **`1.79×`** | `0.98×` | **`1.11×`** |
| **#42 (`#30`)** | `wasm-clipper2-kernel` (`67d2de23`) ← `#28` | **Inc** | `+8,062 / -170` (net `+7,892`, 24f)<br>P: `+6,086/-170` · T: `+1,976/-0` | `0.97×` | `1.10×` | **`1.23×`** | **`1.26×`** | **`1.19×`** | `1.02×` | `1.00×` | `0.98×` | **`1.11×`** |
| **#42 (`#30`)** | *(cumulative stack: `base` → `wave1` → `#28` → `#30`)* | **Cum** | — | `1.09×` | **`1.19×`** | **`1.25×`** | **`1.76×`** | **`1.54×`** | `0.96×` | `1.07×` | `1.11×` | **`1.26×`** |
| **#44 (`#31`)** | `wasm-simd-mesh-drop` (`e60e4351`) ← `#30` | **Inc** | `+5,321 / -74` (net `+5,247`, 21f)<br>P: `+4,265/-74` · T: `+1,056/-0` | `1.06×` | `0.99×` | `1.02×` | **`1.13×`** | **`1.27×`** | `1.02×` | `1.03×` | `1.05×` | **`1.07×`** |
| **#44 (`#31`)** | *(cumulative stack: `base` → `#28` → `#30` → `#31`)* | **Cum** | — | **`1.16×`** | **`1.18×`** | **`1.28×`** | **`1.99×`** | **`1.96×`** | `0.98×` | `1.09×` | **`1.17×`** | **`1.35×`** |
| **#41 (`#32`)** | `gpu-heightmap-argmax` (`16c0f8bc`) ← `#28` *(GPU)*† | **Inc** | `+7,211 / -67` (net `+7,144`, 16f)<br>P: `+4,951/-67` · T: `+2,260/-0` | `1.15× / 1.71×`† | `1.00×` | `1.00×` | `1.00×` | `1.00×`† | `1.00×` | `1.00×` | `1.00×` | **`1.00×`**† |
| **#41 (`#32`)** | *(cumulative stack: `base` → `wave1` → `#28` → `#32`)* | **Cum** | — | `1.13×`† | `1.07×` | `1.02×` | `1.40×` | `1.30×` | `0.94×` | `1.06×` | `1.14×` | **`1.14×`**† |
| **#43 (`#33`)** | `full-gpu-heightfield-sim` (`77d34aac`) ← `#32`+`#29` *(GPU)*‡ | **Inc** | Own: `+5,212 / -87` (net `+5,125`)<br>P: `+4,024/-87` · T: `+1,188/-0`<br>*(PR diff `+12,286/-1,824` incl. `#29`)* | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | **`2.85×`** *(rb)*<br>**`6.36×`** *(rn)* | `0.84×`‡ | `1.00×` | **`1.09×`** *(rb)*<br>**`1.18×`** *(rn)* |
| **#43 (`#33`)** | *(cumulative stack: `base` → `#28`/`#32`+`#29` → `#33`)* | **Cum** | — | `1.13×` | `1.07×` | `1.02×` | `1.40×` | `1.30×` | **`7.22×`** *(rb)*<br>**`16.10×`** *(rn)* | `1.50×`‡ | `1.14×` | **`1.44×`** *(rb)*<br>**`1.56×`** *(rn)* |
| *(Wave 4)* | `wave4-merged` (`3f33f5e2`, Node CPU+WASM+Tiled) | Cum | *(merge checkpoint, pre-`#31`/`#34`)* | **`1.26×`** | **`1.18×`** | **`1.25×`** | **`1.70×`** | **`1.68×`** | **`2.52×`** | **`1.98×`** | `1.05×` | **`1.51×`** |
| **#45 (`#34`)** | `sab-atomics-fastmath` (`7480770a`) ← `wave4` | **Inc** | `+3,134 / -115` (net `+3,019`, 21f)<br>P: `+1,655/-114` · T: `+1,479/-1` | `0.96×` | `0.88×` | `0.99×` | `0.96×` | `0.77×` | `0.94×` | **`1.15×`** | `1.00×` | **`0.94×`** |
| **#45 (`#34`)** | *(cumulative stack: `base` → `wave4` → `#34`)* | **Cum** | — | **`1.21×`** | `1.04×` | **`1.24×`** | **`1.62×`** | **`1.29×`** | **`2.36×`** | **`2.28×`** | `1.05×` | **`1.42×`** |
| **#46 (`#35`)** | `lan-compute-cluster` (`17ece2a0`) ← `wave4` | — | `+8,226 / -31` (net `+8,195`, 36f)<br>P: `+6,784/-31` · T: `+1,442/-0` | *(skip)* | *(skip)* | *(skip)* | *(skip)* | *(skip)* | *(skip)* | *(skip)* | *(skip)* | *(multi-machine)* |
| **All (`wave5`)** | **`wave5-merged` (`b90fdb22`) — CPU+WASM+Tiled (Node)** | **Cum** | **Unique Total: `+59,942 / -4,790`**<br>**Net `+55,152`** (P: `+45,382/-4,744`, T: `+14,560/-46`) | `1.06×` | `0.96×` | **`1.16×`** | **`1.81×`** | **`1.80×`** | **`2.53×`** | **`2.13×`** | `1.09×` | **`1.45×`** |
| **All (`wave5`)** | **`wave5-merged` + Metal WebGL2 GPU Replay (`#33`)** | **Cum** | *(same unique total)* | `1.06×` | `0.96×` | **`1.16×`** | **`1.81×`** | **`1.80×`** | **`7.22×`** *(rb)*<br>**`16.10×`** *(rn)* | **`2.13×`** | `1.09×` | **`1.61×`** *(rb)*<br>**`1.75×`** *(rn)* |

> [!NOTE]
> - **\*PR #37 (`#27`)** is pure `ComputePool` infrastructure (unwired until `#28` and `#29`); its standalone warm-pool micro-benchmark is **`4.76×` vs serial** (`84.56 → 17.78 ms`) and **`14.79×` vs cold spawn** (`263.03 → 17.78 ms`).
> - **†PR #41 (`#32`, GPU C1)** runs in browser WebGL2 (inactive in Node): on `53k` tris in Chromium Metal WebGL2 (`16c0f8bc`), standalone `512²` HeightMap is **`1.15×`** (`10.9 → 9.5 ms`), `1024²` HeightMap is **`1.05×`** (`15.4 → 14.6 ms`), `512²` Argmax CL grid is **`1.71×`** (`36.0 → 21.0 ms`), and combined `batchScope` HM+Argmax is **`0.93×`** (`26.6 → 28.5 ms`) against fast M4 Max CPU; at larger scale (`208k` tris / `R/cell = 21.3`), developer profiling measured **`20.22×`** HM and **`7.81×`** Argmax.
> - **‡PR #43 (`#33`, GPU C2)** Metal WebGL2 (`77d34aac`): B6 Sim Replay D1200 is **`7.22×`** with full synchronous readback (`rb`: `278.6 → 38.6 ms`, **`2.85×`** incremental over `#29`'s `110.1 ms`) and **`16.10×`** live viewport render-only (`rn`: `278.6 → 17.3 ms`, **`6.36×`** over `#29`). B7 standalone `runGpuModelVerifyAsync` Pass 4 is **`0.84×`** at D1200 (`81.1 → 96.2 ms`, **`1.00×`** at D800 `61.2 → 61.5 ms`), yielding **`1.50×`** cumulative vs baseline when stacked on `#29`'s `1.79×` Verify speedup.
> - **PR #45 (`#34`) note:** Pre-`planForSetup` SAB wrapping in `7480770a` reduced worker inflight RAM by `36%` and sped up B7 Verify **`1.15×`** (`512 → 446 ms`), but copying plain setup buffers into fresh `SharedArrayBuffer`s before each batch caused a `0.88×` / `0.77×` dip on B2 Scallop and B5 Rough in Node (`wave4-merged` CPU WGM `1.51×` vs `pr45` `1.42×` and `wave5-merged` `1.45×`).

---

## 2. Raw Measured Medians (`ms`, Unified Matrix)

| Branch | B1: 53k Par | B2: 53k Scallop | B3: 53k WL | B4: 53k V60° WL | B5: 94k Rough+UC | B6: Replay D1200 | B7: Verify D1200 | B8: Cone 401 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` (`9128cbc2`) | `164.17` | `488.37` | `190.44` | `141.91` | `161.84` | `281.24` | `1,014.46` | `290.42` |
| `pr36` (`#25` `f86c74d6`) | `191.95` | `471.65` | `175.67` | `135.65` | `154.86` | `272.34` | `946.59` | `270.47` |
| `pr38` (`#26` `0bdb400b`) | `184.80` | `472.39` | `176.48` | `134.29` | `99.39` | `280.04` | `922.40` | `279.75` |
| `wave1` (`6a8ae2a1`) | `196.76` | `496.79` | `189.64` | `150.95` | `96.74` | `282.81` | `946.23` | `295.98` |
| `pr40` (`#28` `f01a9d99`) | `145.39` | `454.41` | `187.41` | `101.53` | `124.48` | `297.76` | `953.11` | `254.40` |
| `pr39` (`#29` `c0668294`) | `199.79` | `535.07` | `197.89` | `149.82` | `152.54` | `110.07` | `567.45` | `295.32` |
| `pr42` (`#30` `67d2de23`) | `150.01` | `411.68` | `151.85` | `80.45` | `104.83` | `293.31` | `952.41` | `260.62` |
| `pr44` (`#31` `e60e4351`) | `141.86` | `413.92` | `149.12` | `71.35` | `82.68` | `287.33` | `928.06` | `248.38` |
| `wave4` (`3f33f5e2`) | `129.87` | `412.84` | `151.87` | `83.67` | `96.37` | `111.63` | `511.96` | `277.11` |
| `pr45` (`#34` `7480770a`) | `135.15` | `469.14` | `153.26` | `87.36` | `125.67` | `119.08` | `445.62` | `276.56` |
| `wave5` (`b90fdb22`) | `155.55` | `508.13` | `164.67` | `78.40` | `89.94` | `111.25` | `475.47` | `265.25` |
| `pr43` Metal WebGL2 (`77d34aac`) | — | — | — | — | — | `17.30` (rn) / `38.60` (rb) | `96.20` (Pass 4 vs `81.10` CPU) | — |

---

## 3. Targeted Kernel & GPU Benchmarks (Isolated Component Gains)

| PR / Issue | Component Benchmark | Before | After | Speedup |
| --- | --- | ---: | ---: | ---: |
| #37 (`#27`) | 32 CPU tiles (`256×256`, 300 passes) warm `ComputePool` vs serial / cold spawn | `84.56 / 263.03 ms` | `17.78 ms` | **`4.76× / 14.79×`** |
| #42 (`#30`) | Chained in-WASM Clipper2 (`runInsetRingLoopWasm` / `runRestCoveragePipelineWasm`) | `3.88 ms` | `1.28 ms` | **`3.02× / 2.43×`** |
| #44 (`#31`) | `94k-tri undercut` 24-level Mesh Slice (`sliceMeshAtLevelsBatch` Relaxed-SIMD) | `15.83 ms` | `2.28 ms` | **`6.94×`** |
| #44 (`#31`) | `ExactCutterSupport.tipZBatch` 8,192 60° V-bit cliff queries (post-fix `e60e4351`) | `30.61 ms` | `9.73 ms` | **`3.15×`** |
| #41 (`#32`) | Metal WebGL2 `512²` Argmax CL grid (`16c0f8bc`, `53k` tris) | `36.00 ms` | `21.00 ms` | **`1.71×`** |
| #41 (`#32`) | Metal WebGL2 `208k`-tri `1024²` HeightMap / `R/cell=21.3` Argmax *(dev profile)* | `376.0 / 200.7 ms` | `18.6 / 25.7 ms` | **`20.22× / 7.81×`** |
| #43 (`#33`) | Metal WebGL2 Sim Replay D800 (`40,202` moves, render / readback) | `122.00 ms` | `14.60 / 24.50 ms` | **`8.36× / 4.98×`** |
| #43 (`#33`) | Metal WebGL2 Sim Replay D1200 (`40,202` moves, render / readback) | `278.60 ms` | `17.30 / 38.60 ms` | **`16.10× / 7.22×`** |
| #45 (`#34`) | `linkedRest` 64-pass binary-tree Blelloch union vs sequential `O(N²)` | `2.22 ms` | `0.88 ms` | **`2.52×`** |

---

## 4. Developer Deep-Dive Answers (PRs #39, #42, #41) & Umbrella `#24`
- **PR #39 (`#29`)**: Replaced 4 per-call `createComputePool`/`dispose` cycles with one persistent multiplexed `simulation:tiled` pool (`<= 8` workers, Web-Lock `parentLockName`, `pendingRefs` `unref()`, concurrent `AbortSignal` safe), turning Replay D1200 from `0.69×` cold into **`2.56×`** (`281 → 110 ms`) in the unified matrix and Verify D1200 into **`1.79×`** (`1,014 → 567 ms`).
- **PR #42 (`#30`)**: Amdahl's Law (`node:inspector`): `clipper.js` is only **34%** of `53k` Waterline (`66%` is `ballContactAnalyzer`, `surfacePathCliffs`, clustering, `surfacePyramid`) and **39.3%** of `94k` undercut roughing (`43.8%` is `modelSection.ts` rasterization). WASM cuts Clipper+GC `~2.2×`, yielding **`1.23×`** Waterline / **`1.26×`** V-bit WL / **`1.19×`** Rough incremental gains (`1.76×` / `1.54×` cumulative).
- **PR #41 (`#32`)**: On `53k` tris / `R/cell <= 8`, M4 Max CPU finishes in `10–15 ms`, so fixed WebGL2 context/compile + `readPixels` + mandatory `Float64` `3×3` refiner keeps `53k` gains modest (`1.05×–1.71×`); GPU pulls far ahead at larger scale (`208k`-tri `1024²` HM `20.22×`, `R/cell = 21.3` Argmax `7.81×`).
- **Umbrella `#24` closing comment:** Posted at https://github.com/dgrnbrg/purecutcnc/issues/24#issuecomment-7680716643.

---

## 5. Real Production STL 3D Rest-Machining Matrix (4 Equal Columns: 25% Each)

**Exact 3-op production setup run on every STL** (inches, matching `linkedRest3d.test.ts`):
1. **3D Rough**: `1/4"` flat endmill (`stepdown 0.08"`, `stepover 0.4`, `0.012"` radial/axial stock to leave)
2. **3D Finish (root)**: `1/4"` ball nose (`parallel`, `stepover 0.12`)
3. **3D Linked Rest Finish**: `1/16"` 5° tapered ball nose ("Skinny Jenny", `tapered_ball_endmill`, `0.25"` shank, `0.03125"` tip radius, `5°` half-angle, `parallel`, `stepover 0.15`, `chainLink: { role: 'rest' }`)
4. **Simulation Replay (Detail 1200)** across all 3 operations (`CPU` / `Tiled CPU` / `Metal WebGL2 GPU` on `PR #43 @ 609bc881`).

Each of the **4 equal benchmark columns (`25%` weight each)** reports the combined end-to-end speedup (`Rough + Finish/Rest chain + Sim Replay D1200`), with toolpath-generation-only (`Gen`) shown in parentheses where relevant and equal-weighted geometric mean in the aggregate column.

### 5.1 The 4 Production STLs (Equal Weight: `25%` Each)

| STL Column | Geometry (`in`) | 3-Op Moves (`Rough + 1/4" Ball + 1/16" 5° TBN`) | Baseline `9128cbc2` E2E (`Gen + Sim`) | `wave5` `0d136eac` E2E (`Gen + Sim`) | `wave5` + Metal GPU Replay |
| --- | --- | --- | ---: | ---: | ---: |
| **ONLAY_10** (`25%`) | `346,554` tris · `2.0 × 2.0 × 0.4` | `1,735 + 3,550 + 1,583 = 6,868` | `2,287 ms` (`1,225 + 1,062`) | `1,101 ms` (`764 + 337`) | `792 ms` (rb) / `770 ms` (rn) |
| **JOIN_04+05** (`25%`) | `396,430` tris · `27.8 × 4.1 × 0.4` | `10,831 + 47,231 + 14,916 = 72,978` | `11,300 ms` (`11,087 + 213`) | `6,377 ms` (`6,300 + 77`) | `6,306 ms` (rb) / `6,301 ms` (rn) |
| **JOIN_29+30** (`25%`) | `750,000` tris · `18.7 × 1.7 × 0.4` (`306k` downward tris) | `9,622 + 26,869 + 107,547 = 144,038` | `30,150 ms` (`29,390 + 760`) | `17,146 ms` (`16,937 + 209`) | `16,942 ms` (rb) / `16,938 ms` (rn) |
| **ONLAY_01** (`25%`) | `749,998` tris · `1.7 × 7.3 × 0.2` | `2,804 + 10,956 + 0 = 13,760` | `2,329 ms` (`2,196 + 133`) | `1,597 ms` (`1,548 + 49`) | `1,555 ms` (rb) / `1,549 ms` (rn) |

### 5.2 Unified 4-STL Per-PR LoC & Speedup Table (Incremental vs Direct Parent & Cumulative vs Baseline `9128cbc2`)

| PR / Issue | Stream (`@SHA`) & Hard Dependency | Mode | LoC (`+Add / -Del`) [Prod / Test] | ONLAY_10 (25%) | JOIN_04+05 (25%) | JOIN_29+30 (25%) | ONLAY_01 (25%) | **Equal-Weighted Agg** |
| --- | --- | :---: | --- | ---: | ---: | ---: | ---: | ---: |
| **#36 (`#25`)** | `heightmap-parabola-pyramid` (`f86c74d6`) ← `base` | Inc=Cum | `+2,897 / -154` (net `+2,743`, 7f)<br>P: `+2,302/-154` · T: `+595/-0` | `0.99×` | `1.01×` | `0.94×` | `1.02×` | **`0.99×`** (`0.98×` gen) |
| **#37 (`#27`)** | `nested-subworker-pool` (`0f002dd0`) ← `base` | Inc=Cum | `+3,378 / -42` (net `+3,336`, 15f)<br>P: `+2,362/-5` · T: `+1,016/-37` | `1.00×`\* | `1.00×`\* | `1.00×`\* | `1.00×`\* | **`1.00×`**\* |
| **#38 (`#26`)** | `worker-cache-scallop-rest` (`0bdb400b`) ← `base` | Inc=Cum | `+2,166 / -302` (net `+1,864`, 12f)<br>P: `+1,232/-300` · T: `+934/-2` | `1.01×` | `1.04×` | `0.95×` | `0.97×` | **`0.99×`** (`0.99×` gen) |
| *(Wave 1)* | `wave1-merged` (`6a8ae2a1`: `#25`+`#26`+`#27`) | Cum | *(merge checkpoint)* | `1.01×` | `1.04×` | `0.97×` | `0.97×` | **`1.00×`** (`0.99×` gen) |
| **#40 (`#28`)** | `parallel-finish-rest-rough` (`f01a9d99`) ← `wave1` | **Inc** | `+7,261 / -2,011` (net `+5,250`, 20f)<br>P: `+6,008/-2,011` · T: `+1,253/-0` | `1.02×` | **`1.20×`** | **`1.31×`** | `0.80×` | **`1.06×`** (`1.08×` gen) |
| **#40 (`#28`)** | *(cumulative stack: `base` → `wave1` → `#28`)* | **Cum** | — | `1.04×` | **`1.24×`** | **`1.27×`** | `0.78×` | **`1.06×`** (`1.08×` gen) |
| **#39 (`#29`)** | `tiled-cpu-sim-verify` (`c0668294`) ← `#27` | Inc=Cum | `+7,074 / -1,737` (net `+5,337`, 15f)<br>P: `+5,713/-1,731` · T: `+1,361/-6` | **`1.41×`** | `1.06×` | `0.90×` | `1.06×` | **`1.09×`** *(Sim alone `1.90×–2.85×`)* |
| **#42 (`#30`)** | `wasm-clipper2-kernel` (`67d2de23`) ← `#28` | **Inc** | `+8,062 / -170` (net `+7,892`, 24f)<br>P: `+6,086/-170` · T: `+1,976/-0` | `1.02×` | **`1.30×`** | **`1.16×`** | **`1.12×`** | **`1.15×`** (`1.16×` gen) |
| **#42 (`#30`)** | *(cumulative stack: `base` → `wave1` → `#28` → `#30`)* | **Cum** | — | `1.06×` | **`1.62×`** | **`1.47×`** | `0.87×` | **`1.22×`** (`1.25×` gen) |
| **#44 (`#31`)** | `wasm-simd-mesh-drop` (`e60e4351`) ← `#30` | **Inc** | `+5,321 / -74` (net `+5,247`, 21f)<br>P: `+4,265/-74` · T: `+1,056/-0` | **`1.18×`** | `1.05×` | **`1.18×`** | **`1.51×`** | **`1.22×`** (`1.29×` gen) |
| **#44 (`#31`)** | *(cumulative stack: `base` → `#28` → `#30` → `#31`)* | **Cum** | — | **`1.25×`** | **`1.70×`** | **`1.73×`** | **`1.31×`** | **`1.48×`** (`1.61×` gen) |
| **#41 (`#32`)** | `gpu-heightmap-argmax` (`16c0f8bc`) ← `#28` *(GPU)*† | **Inc** | `+7,211 / -67` (net `+7,144`, 16f)<br>P: `+4,951/-67` · T: `+2,260/-0` | `1.26× / 0.89×`† | `1.25× / 1.13×`† | `1.05× / 0.96×`† | `1.11× / 1.26×`† | **`1.00×`**† *(E2E Node)* |
| **#41 (`#32`)** | *(cumulative stack: `base` → `wave1` → `#28` → `#32`)* | **Cum** | — | `1.04×`† | `1.24×`† | `1.27×`† | `0.78×`† | **`1.06×`**† |
| **#43 (`#33`)** | `full-gpu-heightfield-sim` (`609bc881`) ← `#32`+`#29` *(GPU)*‡ | **Inc** | Own: `+6,648 / -192` (net `+6,456`)<br>P: `+4,636/-187` · T: `+2,012/-5`<br>*(PR diff `+13,722/-1,929` incl. `#29`)* | **`1.30×`** (rb)<br>**`1.32×`** (rn) | `1.01×` | `1.02×` | `1.02×` | **`1.08×`** (rb)<br>**`1.09×`** (rn) |
| **#43 (`#33`)** | *(cumulative stack: `base` → `#28`/`#32`+`#29` → `#33`)* | **Cum** | — | **`1.97×`** (rb)<br>**`2.01×`** (rn) | **`1.28×`** | **`1.31×`** | `0.82×` | **`1.28×`** (rb)<br>**`1.29×`** (rn) |
| *(Wave 4)* | `wave4-merged` (`66f81852`, Node CPU+WASM+Tiled) | Cum | *(merge checkpoint, pre-`#31`/`#34`)* | **`1.63×`** | **`1.60×`** | **`1.51×`** | `0.90×` | **`1.37×`** (`1.25×` gen) |
| **#45 (`#34`)** | `sab-atomics-fastmath` (`d8335094`) ← `wave4` | **Inc** | `+3,134 / -115` (net `+3,019`, 21f)<br>P: `+1,655/-114` · T: `+1,479/-1` | `1.03×` | `0.99×` | `0.98×` | **`1.13×`** | **`1.03×`** (`1.03×` gen) |
| **#45 (`#34`)** | *(cumulative stack: `base` → `wave4` → `#34`)* | **Cum** | — | **`1.68×`** | **`1.57×`** | **`1.48×`** | `1.02×` | **`1.41×`** (`1.29×` gen) |
| **#46 (`#35`)** | `lan-compute-cluster` (`99ca089c`) ← `wave4` | — | `+8,226 / -31` (net `+8,195`, 36f)<br>P: `+6,784/-31` · T: `+1,442/-0` | *(skip)* | *(skip)* | *(skip)* | *(skip)* | *(multi-machine)* |
| **All (`wave5`)** | **`wave5-merged` (`0d136eac`) — CPU+WASM+Tiled (Node)** | **Cum** | **Unique Total: `+61,378 / -4,895`**<br>**Net `+56,483`** (P: `+45,994/-4,844`, T: `+15,384/-51`) | **`2.08×`** | **`1.77×`** | **`1.76×`** | **`1.46×`** | **`1.75×`** (`1.62×` gen) |
| **All (`wave5`)** | **`wave5-merged` + Metal GPU Replay (`#33` @ `609bc881`)** | **Cum** | *(same unique total)* | **`2.89×`** (rb)<br>**`2.97×`** (rn) | **`1.79×`** | **`1.78×`** | **`1.50×`** | **`1.93×`** (rb)<br>**`1.94×`** (rn) |

### 5.3 Per-Stage Breakdown (`base` `9128cbc2` vs `wave5` `0d136eac` & Metal GPU Replay `609bc881`, `ms`)

| STL | 1/4" Flat Rough (`base → wave5`) | 1/4" Ball → 1/16" 5° TBN Rest (`base → wave5`) | Sim Replay D1200 (`base CPU → wave5 Tiled → GPU Readback / Render`) |
| --- | ---: | ---: | ---: |
| **ONLAY_10** | `88 → 149 ms` (`0.59×`) | `1,137 → 615 ms` (`1.85×`) | `1,062 → 337 ms` (`3.15×`) → **`28.2 / 5.5 ms`** (**`36.9× / 189.2×`**) |
| **JOIN_04+05** | `3,856 → 2,162 ms` (`1.78×`) | `7,231 → 4,138 ms` (`1.75×`) | `213 → 77 ms` (`2.76×`) → **`5.8 / 0.9 ms`** (**`25.8× / 166.2×`**) |
| **JOIN_29+30** | `5,942 → 2,805 ms` (`2.12×`) | `23,448 → 14,132 ms` (`1.66×`) | `760 → 209 ms` (`3.63×`) → **`4.7 / 0.6 ms`** (**`151.2× / 1,184.5×`**) |
| **ONLAY_01** | `153 → 379 ms` (`0.40×`) | `2,043 → 1,169 ms` (`1.75×`) | `133 → 49 ms` (`2.72×`) → **`7.5 / 0.9 ms`** (**`17.2× / 143.0×`**) |

> [!IMPORTANT]
> **Critical bottlenecks exposed by the real 3-op rest workflow (`1/4"` Rough + `1/4"` Ball + `1/16"` 5° TBN Rest):**
> - **82% of `JOIN_29+30`'s remaining wall time (`14.13 s` of `17.15 s`) is inside the `1/4"` Ball → `1/16"` 5° Tapered Ball (`tapered_ball_endmill`) finish/rest chain!** Notably, `finishSurfaceParallel.ts:2406` explicitly disables `parallelCliffOracle` when `tool.type === 'tapered_ball_endmill'`, and `surfaceStockMap` / tapered-ball contact evaluation are still largely serial JS.
> - **Shallow 2–4 level roughs regress under worker dispatch:** `ONLAY_01` (`0.2"` thick, `750k` tris) regressed from `153 → 379 ms` (`0.40×`) and `ONLAY_10` regressed `88 → 149 ms` (`0.59×`) because serializing a 750k-tri mesh across 6 workers costs more than roughing 2–4 levels serially.
> - **†PR #41 (`#32` GPU HeightMap / Argmax) on these 4 STLs:** `heightMap / argmaxCL` Metal WebGL2 ratios are `1.26× / 0.89×` (`ONLAY_10`), `1.25× / 1.13×` (`JOIN_04+05`), `1.05× / 0.96×` (`JOIN_29+30`), `1.11× / 1.26×` (`ONLAY_01`)—barely beating M4 Max CPU even at `750k` triangles.
> - **‡PR #43 (`#33` Metal WebGL2 GPU Replay @ `609bc881`)** crushes CPU Replay (**`17×–151×`** with full readback, **`143×–1,185×`** render-only), cutting `ONLAY_10`'s E2E nearly in half (`2.08× → 2.89×–2.97×`); on `JOIN_04+05` and `JOIN_29+30`, toolpath generation (`6.3 s` / `16.9 s`) dominates E2E.
