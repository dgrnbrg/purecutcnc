# PureCutCNC `compute-accel` Staff Code & Performance Audit

**Audited Unified Tip:** `agentco/compute-accel/wave5-merged` @ `0d136eac` (`+61,135 / -4,646` LoC across 141 files vs `agentco/compute-accel/base` @ `9128cbc2`; `main` @ `25545617`)  
**Audited Stream Tips:** `#36` (`f86c74d6`), `#37` (`0f002dd0`), `#38` (`0bdb400b`), `#39` (`c0668294`), `#40` (`f01a9d99`), `#41` (`16c0f8bc`), `#42` (`67d2de23`), `#43` (`609bc881`), `#44` (`e60e4351`), `#45` (`d8335094`), `#46` (`99ca089c`)  
**Audit Profiling Artifacts:** `profile_4stl_stages.json`, `profile_join2930_substages.ts`

> [!IMPORTANT]
> Out of `+56.5k` net LoC across 11 PRs, **roughly half (`~28k` LoC)** is either unshippable/insecure (`#35` LAN cluster), net-neutral/regressing (`#32` Worker GPU C1, `gpuVerify.ts` Pass 4, `fastSweepingGeodesic.ts`), duplicated (4 separate heightmap pyramids, 3 worker pools), or high-risk bespoke C (`clipper2_kernel.c` is a hand-rolled C Vatti rewrite, not upstream Clipper2). Pruning that half and fixing the concrete Amdahl & worker-pool bottlenecks below can move the real 4-STL rest workflow from **`1.75×` (`17.15 s` on `JOIN_29+30`)** to **`5×–9×+` (`< 3.5 s` on `JOIN_29+30`)** on `~25k` clean LoC.

---

## 1. Biggest "How to Make It Much Faster" Opportunities (Ranked by Measured Impact on Real `346k–750k`-Tri 3D Carves)

### Why 16 Cores + WASM + GPU Only Delivered `1.75×` (`1.93×–1.94×` w/ GPU Replay)

Live `node:inspector` (`200 µs` sampling) and instrumented sub-stage timing on `JOIN_29+30.stl` (`750,000` tris, `18.7" × 1.7" × 0.4"`, `144,011` moves, `wave5-merged` @ `0d136eac`) explain the Amdahl ceiling: out of `14,132 ms` warm (`16,177 ms` cold) in `opRestFinish`, **only `~192 ms` (`1.3%`) executes on the multi-worker `ComputePool`**. The remaining **`98.7%`** either **re-computes preceding operations from scratch** or executes **100% single-threaded `O(N · V)` / scalar loops on `toolpath.worker.ts`**:

| Measured `JOIN_29+30` Rest Sub-Stage (`0d136eac`) | Cold (`ms`) | Warm-Cache (`ms`) | Share (Warm) | Threads Used | Root Bottleneck |
| --- | ---: | ---: | ---: | :---: | --- |
| **0. Redundant re-run of `1/4"` Rough + `1/4"` Ball** | `5,776.2` | `3,422.0` | **24.2%** | 1 + 6 | `linkedRest.ts` re-runs `opRough` and `opRootFinish` from scratch inside `opRestFinish` |
| **1. `planSurfaceRest3d` (`pointInPeelRegions` + `172k` drops)** | `7,098.7` | `~6,950.0` | **49.2%** | **1** | `400k` samples × `8,108`-vertex brute-force ray-cast + `172,115` scalar `safeToolTipZAt`/`tipZAt` |
| **2. `generateSurfaceRest3dPeelMoves` + `67k` `tipZAt` lifts** | `1,184.7` | `~1,180.0` | **8.4%** | **1** | 3 peel layers (`68,814` moves) + candidate link ray-casts + `67,329` scalar `tipZAt` calls on 1 core |
| **3. `analyzeBallContact` (`108k` moves)** | `781.6` | `~780.0` | **5.5%** | **1** | Uncached `4×4` pyramid + 36 bilinear `cutterSurfaceOffset` probes/move on 1 core |
| **4. Fine `3270×306` HeightMap + `surfaceStockMap` + `ExactSupport`** | `794.9` | `~540.0` | **3.8%** | **1** | `1.0M`-cell fine map + `36,456`-move swept-cutter stock map + SoA build all serial on 1 core |
| **5. `generateFinishSurfaceParallelAsync` + `97`-island `liftedLink`** | `541.1` | `~540.0` | **3.8%** | 6 (`~192 ms`) + **1 (`~348 ms`)** | `parallelCliffOracle` disabled for `tapered_ball_endmill`; rest-island `liftedLink` serial |
| **Total `opRestFinish`** | **`16,177.2`** | **`~13,412–14,132`** | **100%** | — | **Achievable target on same hardware: `~650–850 ms` (`16×–20×` faster)** |

### Ranked Architectural Speedups Left on the Table

1. **Eliminate `O(N · V)` Brute-Force `pointInPeelRegions` (`7.87 s` / `54.3%` of `JOIN_29+30` Main-Thread CPU!) + Parallelize 3D Peel Layers (`~8.5 s → < 180 ms`)**
   - **Evidence**: `node:inspector` measured **`7,874.33 ms` self-time (`54.3%` of `JOIN_29+30` and `659.76 ms` / `15.3%` of `JOIN_04+05`)** inside `pointInPeelRegions` in [surfaceRest3dPeel.ts](../../../src/engine/toolpaths/surfaceRest3dPeel.ts#L229-L294) (`0d136eac`). `maskToClipperPaths` in [surfaceRest3d.ts](../../../src/engine/toolpaths/surfaceRest3d.ts#L262-L306) turns a `Uint8Array` raster mask into `97` pixel-staircase polygons (`8,108` vertices), then `computeLocalizedMaxResidual` (`400,000` grid points) and `canLinkDirectly`/`buildLiftedPeelLink` (`surfaceRest3dPeel.ts:710, 730, 853–870`) ray-cast all `8,108` edges per point (`>3.5 billion` edge tests on 1 core) without per-loop AABBs—and when a link chord exits a region, `buildLiftedPeelLink` immediately re-tests the exact same XY chord that `canLinkDirectly` just rejected.
   - **Fix**:
     - Pass a 2-bit rasterized cell classification (`0 = exterior`, `1 = strictly interior`, `2 = boundary cell` backed by Y-bucketed sorted X-intervals) or the existing `dilated` `Uint8Array` cell mask into `planSurfaceRest3dPeel` and `generateSurfaceRest3dPeelMoves` (`7,874 ms → < 10 ms`).
     - Compute `maxResidualDepth` directly on the raster grid in `planSurfaceRest3d` rather than re-sampling `400,000` points.
     - Dispatch peel scanlines across `SURFACE_KERNEL_IDS.parallelScanlines` and batch the `67,329` peel-move exact support lifts via `support.tipZBatch` instead of scalar `support.tipZAt` ([finishSurface.ts](../../../src/engine/toolpaths/finishSurface.ts#L944-L980)).

2. **Stop Re-Generating `opRough` and `opRootFinish` Inside `generateLinkedRestAsync` (`3.42 s` Warm / `5.78 s` Cold Saved on `JOIN_29+30`; `2.75 s` on `JOIN_04+05`; `0.64 s` on `ONLAY_01`)**
   - **Evidence**: In [linkedRest.ts](../../../src/engine/toolpaths/linkedRest.ts#L534-L598) (`runGenerateLinkedRestPipeline` @ `0d136eac`), generating `opRestFinish` calls `await generate(precedingOp)` on `opRough` (`2,086 ms` kernel time on `JOIN_29+30`, `1,357 ms` on `JOIN_04+05`, `403 ms` on `ONLAY_01`) and then calls `await generate(opRootFinish)` on `1/4"` Ball—even though [service.ts](../../../src/app/toolpathGeneration/service.ts) just generated both operations on the same snapshot (`O(K²)` regenerations for a `K`-tool chain).
   - **Fix**: Store a snapshot-scoped `Map<operationId, readonly ToolpathMove[]>` on `InstalledSnapshot` in [toolpath.worker.ts](../../../src/app/toolpathGeneration/toolpath.worker.ts#L115-L122) (cleared in `handleLoadSnapshot` alongside `clearImportedModelCaches()`), and short-circuit already-computed prior/prefix operations in [generateOperation.ts](../../../src/engine/toolpaths/generateOperation.ts#L627-L636) (`L627, 834`).

3. **Full Tapered-Ball Acceleration: Enable `parallelCliffOracle`, Lower Pyramid Gate `24 → 8`, Parallelize `planSurfaceRest3d` + `surfaceStockMap` + `ballContactAnalyzer` (`~3.1 s → ~250 ms`)**
   - **Evidence**:
     - On `JOIN_29+30`, `1/16"` tip (`r = 0.03125"`) on a `1/4"` shank (`R = 0.125"`) sets `cellSize = 0.00572"`, so `reachCells = ceil(R / cellSize) = 22`—**2 cells below `#25`'s `reach >= 24` multi-level pyramid gate** in [finishSurfaceParallel.ts](../../../src/engine/toolpaths/finishSurfaceParallel.ts#L1203-L1235) and `smoothToolTipZAt` (`L1591`), forcing `172,115` single-threaded drops in `planSurfaceRest3d` (`finishSurface.ts:846–847`) onto `4×4` blocks + scalar JS→WASM `wasm_support_query_one` (`927 ms` WASM + `627 ms` JS self-time).
     - [finishSurfaceParallel.ts](../../../src/engine/toolpaths/finishSurfaceParallel.ts#L2406) (`createParallelScanlineKernelInstance`) and `L2712` disable `parallelCliffOracle` when `tool.type === 'tapered_ball_endmill'` because [surfacePathCliffs.ts](../../../src/engine/toolpaths/surfacePathCliffs.ts#L1505-L1542) (`activeWorstTop`) lacks a `tapered_ball_endmill` profile—forcing recursive 5-point `smoothToolTipZAt` (`81` bilinear `sqrt` evaluations/point) on every scanline chord.
   - **Fix**:
     - Add `taperedBallSurfaceOffset` lower-envelope pruning to `activeWorstTop` / `buildHeightMapCliffOracle` in `surfacePathCliffs.ts` and enable `parallelCliffOracle` for `tapered_ball_endmill`.
     - Lower `#25`'s multi-level pyramid threshold from `reach >= 24` to `reach >= 8` and unify the **4 duplicate heightmap pyramids** (`surfacePyramid.ts`, `heightMapPyramid.ts`, `surfacePathCliffs.ts`, `ballContactAnalyzer.ts`).
     - Tile `planSurfaceRest3d` candidate drops across `ComputePool` using batched `support.tipZBatch`, add a `segmentClearsPyramid` fast-path to [liftedLink.ts](../../../src/engine/toolpaths/liftedLink.ts), and tile `applyToolpathToSurfaceStockMap` ([surfaceStockMap.ts](../../../src/engine/toolpaths/surfaceStockMap.ts#L125)) + `analyzeBallContact` (`781 ms → ~110 ms`).

4. **Fix Worker-Pool & SAB Architecture Bugs Causing Shallow-Rough (`0.40×`) & Scallop (`0.88×`) Regressions (`379 ms → ~65 ms` on `ONLAY_01`)**
   - **Evidence**:
     - **Shallow rough `0.40×` regression (`153 → 379 ms` on `ONLAY_01`, `88 → 149 ms` on `ONLAY_10`)**: [surfaceStepdown3d.ts](../../../src/engine/toolpaths/surfaceStepdown3d.ts#L1107) builds `MeshSliceIndex` over `750k` triangles on `toolpath.worker.ts` (`70 ms`), then ships `27 MB` of mesh buffers to `surface:stepdown-slices` where **each of 3–6 sub-workers rebuilds `exactMeshBufferFingerprint` + `buildMeshSliceIndex` + WASM SoA upload over all `750k` triangles (`188–276 ms`)** ([surfaceStepdown3d.ts](../../../src/engine/toolpaths/surfaceStepdown3d.ts#L235-L247)) just to slice **1 Z-level each**. Calling `sliceMeshAtLevelsBatch` locally in WASM Relaxed-SIMD on `toolpath.worker.ts` slices 3–5 levels in **`< 15 ms`**.
     - **PR #45 (`#34`) `AtomicsWorkQueue` broke `#31` WASM SIMD batch slicing AND multiplied IPC `6×–8×`**: [computeSub.worker.ts](../../../src/app/toolpathGeneration/computeSub.worker.ts#L238-L250) claims 1 job at a time and calls `activeKernel.run([job])` (`jobs.length === 1`), **100% disabling `if (jobs.length > 1) sliceMeshAtLevelsBatch(...)`** in `surfaceStepdown3d.ts:250` and `finishSurfaceWaterline.ts:777`. Meanwhile [pool.ts](../../../src/engine/computePool/pool.ts#L690-L701) (`dispatchBatch`) deep-clones and `postMessage`s **all `J` jobs to every worker `0..W-1` (`W × J` = `6×–8×` serialization of nested polygon graphs)**.
     - **Zero warm context reuse + 80-worker explosion**: [surfaceParallelKernels.ts](../../../src/engine/toolpaths/surfaceParallelKernels.ts#L112-L122) (`runSurfaceKernelBatch`) drops `contextKey`, while [nestedWorkerTransport.ts](../../../src/app/toolpathGeneration/nestedWorkerTransport.ts#L310-L325) spawns a separate 8-worker `ComputePool` **per `kernelId`** (up to **80 nested Web Workers** across 10 kernels).
   - **Fix**: Multiplex **1 shared pool of `<= 6` workers** across all `kernelId`s; pass deterministic `contextKey`s; slice `< 8` Z-levels locally via 1-sweep WASM SIMD `sliceMeshAtLevelsBatch`; restrict `AtomicsWorkQueue` to scalar descriptors / chunked claims (`jobs.length > 1`).

5. **Why GPU HeightMap/Argmax (`#32`, `0.89×–1.26×`) and GPU Verify (`#33`, `0.56×`) Failed to Beat CPU**
   - **`#32` (`heightMapGpu.ts` / `argmaxCutterDropGpu.ts`)**: (a) `ARGMAX_FS_GLSL` ([argmaxCutterDropGpu.ts](../../../src/engine/gpuCompute/argmaxCutterDropGpu.ts#L307)) hardcodes `rimSlack = max(1e-3, ...)` (`0.001"` = `25.4 µm` in inch projects), setting `nearTie = 1u` on ~100% of smooth cells and forcing 1-core CPU pyramid fallback; (b) `prepareHeightMapTiles` + `runThinFeatureHybridPass` ([heightMapGpu.ts](../../../src/engine/gpuCompute/heightMapGpu.ts#L664-L948)) scans all `750k` sub-cell triangles **3 times in single-threaded JS** + expands `108 MB` of `gl.LINES` + destroys its WebGL2 context via `loseContext()` per call (`withWebgl2GpuBatchScope` has 0 production callers).
   - **`#33` GPU Verify (`gpuVerify.ts`)**: `runGpuModelVerifyAsync` ([gpuVerify.ts](../../../src/engine/simulation/gpuVerify.ts#L1181-L1182)) clips hundreds of thousands of sub-cell triangles in 1-core JS (`triangleMaxZInCell`), defaults `skipDeviationPass ?? true` (`L1391`, leaving `externalTopZTex` dead), reads `23.04 MB` (`RGBA32F`), and runs `classifyModelDeviation` + `cellsSweptByCutter` + `releaseScrap` + `modelDeviationRegions` on **1 CPU thread** (losing to `#29`'s 8-worker CPU Verify).

---

## 2. Executive Verdict & Keep / Fix / Rethink Matrix (`PR #36`–`#46`)

| PR / Issue | Stream (`@SHA`) | Net Unique LoC | Measured 4-STL / Bugfix ROI | Verdict | Action |
| --- | --- | ---: | --- | :---: | --- |
| **PR #36 (`#25`)** | `heightmap-parabola-pyramid` (`f86c74d6`) | `+2,743` | `0.99×` 4-STL (`0.86×` B1 53k Par) | **Re-architect / Trim** | Unify the 4 heightmap pyramids into one canonical pyramid active at `reach >= 8`; prune duplicate profile/pyramid wrappers. |
| **PR #37 (`#27`)** | `nested-subworker-pool` (`0f002dd0`) | `+3,336` | `4.76×` micro (`1.00×` infra) | **Fix before merge** | Multiplex 1 shared `<= 6`-worker pool across all `kernelId`s; clear sub-worker geometry cache on `releaseContext`; fix Web-Lock & `AbortSignal`. |
| **PR #38 (`#26`)** | `worker-cache-scallop-rest` (`0bdb400b`) | `+1,864` | `0.99×` 4-STL (`1.63×` B5 Rough) | **Fix before merge** | Keep active-tile undercut (`1.63×`) & `taperedBallReach`; remove collision-prone `meshBufferFingerprint`; default non-adaptive Scallop to `'dial'`. |
| **PR #39 (`#29`)** | `tiled-cpu-sim-verify` (`c0668294`) | `+5,337` | **`2.72×–3.63×`** Sim (`1.79×` Verify) | **Fix before merge** | Split `4,402`-LoC `tiledReplay.ts`; add `tapered_ball` `cuttingLength` shoulder clamp (**P0**); wire `contextKey` + `AtomicsWorkQueue` in `simulationSub.worker`. |
| **PR #40 (`#28`)** | `parallel-finish-rest-rough` (`f01a9d99`) | `+5,250` | **`1.20×–1.31×`** JOIN, **`0.80×`** ONLAY_01 | **Fix before merge** | Thread `contextKey`; fix `0.40×` shallow roughing; cache snapshot op moves for `linkedRest`; replace `pointInPeelRegions` with raster mask & parallelize 3D rest/peel. |
| **PR #41 (`#32`)** | `gpu-heightmap-argmax` (`16c0f8bc`) | `+7,144` | `0.89×–1.26×` 4-STL (`0.93×` batch) | **Drop / Defer** | Remove `src/engine/gpuCompute/**` & `e2e/gpuComputeParity.smoke.spec.ts` (`~1.3k` dead WebGPU LoC, `#683` 14-context breach, 3× CPU triangle scans). |
| **PR #42 (`#30`)** | `wasm-clipper2-kernel` (`67d2de23`) | `+7,892` | `1.15×` 4-STL (`+40` move drift) | **Drop / Re-architect** | Remove bespoke `2,971`-LoC C Vatti `clipper2_kernel.c` (topological hole/3-way intersection bugs, `<10k`-tri test bypass, move drift); re-introduce later only with genuine upstream Clipper2. |
| **PR #43 (`#33`)** | `full-gpu-heightfield-sim` (`609bc881`) | `+6,456` *(own)* | **`17×–151×` rb / `143×–1,185×` rn**; Verify `0.56×` | **Fix before merge** | **Keep GPU Replay/Playback**; drop `gpuVerify.ts` (`0.56×`, 0 callers); fix 9th-tool zero-cut bug, `tapered_ball` shoulder clamp, and 10 Hz `360 MB/s` PCIe playback readback storm. |
| **PR #44 (`#31`)** | `wasm-simd-mesh-drop` (`e60e4351`) | `+5,247` | **`1.22×`** 4-STL (**`6.94×`** slice, **`3.15×`** V-bit) | **Fix before merge** | Fix Linux Node-20 CI (`meshSimdWasm.test.ts` Relaxed-SIMD check), `|Z| > 1678` f32 slicer cull, `-0.5` `quantize_pt_coord` rounding, `k_malloc` overflow, and AVX2 NaN operand order. |
| **PR #45 (`#34`)** | `sab-atomics-fastmath` (`d8335094`) | `+3,019` | `0.94×` bugfix WGM / `1.03×` 4-STL | **Re-architect / Trim** | Drop dead `fastSweepingGeodesic.ts` (`4.03×` slower), `SharedBufferArena`, `toConservativeUpperF32Grid`; keep zero-copy SAB setup sharing + `blellochUnionClipperPaths`; fix `W × J` job broadcast. |
| **PR #46 (`#35`)** | `lan-compute-cluster` (`99ca089c`) | `+8,195` | Unprofiled; **4 CI jobs failing** | **Drop / Defer** | Remove completely: Linux CI broken, severe CSWSH / 6-digit PIN / cleartext Z-tampering / SHA-256 poisoning vulnerabilities, and conflicts with `PROJECT.md` Road to 1.0. |

---

## 3. Findings Ranked by Severity (`P0` → `P3`)

### `P0` — CNC Safety, Silent Wrong Geometry / Zero-Cut Simulation, Memory Corruption & Remote Tampering

- **[P0-1] Simulation & Verify Miss Shank-Shoulder Wall Gouges on Short-Flute `tapered_ball_endmill` (`d > fluteTopRadius`)**
  - **PR/Stream**: PR #39 (`#29`) + PR #43 (`#33`) (latent from `#1374`)
  - **Cite**: [winnerShader.ts](../../../src/engine/simulation/winnerShader.ts#L150-L158) (`WINNER_CUT_GLSL` / `winnerCutZ`), [winnerShading.ts](../../../src/engine/simulation/winnerShading.ts#L68-L70) (`packMoveToolUniformTuple`), [tiledReplay.ts](../../../src/engine/simulation/tiledReplay.ts#L429-L434) (`applyMoveKernel`, lines 432 & 568), [edgeCrossings.ts](../../../src/engine/simulation/edgeCrossings.ts#L330-L334) (`SweptCutter.slopedCutAtUC`) @ `0d136eac`.
  - **Mechanism**: When `cuttingLength` gives `fluteTopRadius < outerRadius`, the shank shoulder cuts horizontally at `centerZ + cuttingLength` for `d ∈ (fluteTopRadius, outerRadius]`. CAM drop-cutter kernels enforce `Math.min(cuttingLength, apexOffset + cotBeta * d)`, **but** `uMoveTools` (`vec4`) omits `cuttingLength`, and both CPU `tiledReplay.ts` and GPU `winnerCutZ`/`gpuReplay.ts` extrapolate `coneOffset + d * cotBeta` to `outerRadius`—under-reporting shank-shoulder gouges by millimeters in Simulation and Verify.
  - **Verify/Repro**: Simulate a horizontal cut at `Z = 0` with `diameter = 6.35 mm`, `tipRadius = 0.5 mm`, `taperAngle = 5°`, `cuttingLength = 10 mm` (`fluteTopRadius = 1.37 mm`) past a `25 mm` wall at `d = 2.5 mm`: Sim/Verify computes `cutZ = 23.33 mm` instead of physical `10.0 mm`.
  - **Fix**: Clamp `Math.min(cuttingLength, coneOffset + d * cotBeta)` in `tiledReplay.ts` (`L432, 568`) and `edgeCrossings.ts:333` (including endpoint flat-shoulder checks on sloped moves), and pass `cuttingLength` via `uMoveToolAux[8]` into `WINNER_CUT_GLSL`.

- **[P0-2] Custom Hand-Rolled C Vatti Kernel (`clipper2_kernel.c`) Drops Boundary-Touching Island Holes, Skips Non-Adjacent 3-Way Intersections, Wraps `int32` Miter Offsets, and Overwrites Address `0` on OOM**
  - **PR/Stream**: PR #42 (`#30` `wasm-clipper2-kernel`)
  - **Cite**: [clipper2_kernel.c](../../../src/engine/clipperWasm/clipper2_kernel.c#L103-L120) (`arena_alloc_bytes`, `polylist_pack_i32_at_mark` L523, `process_intersections` L1521–1529, `vatti_execute` L1767–1792, `offset_polylist` L2049–2060, `poly_inside_poly` L2286–2309, `pack_polytree_regions_i32_at_mark` L2384–2394), [clipperWasm/index.ts](../../../src/engine/clipperWasm/index.ts#L463-L494) (`packClipperPathsChecked`) @ `67d2de23` / `0d136eac`.
  - **Mechanism**: `clipper2_kernel.c` is a bespoke `2,971`-line C Vatti rewrite (not upstream Clipper2) that: (1) drops island holes in `poly_inside_poly` when all hole vertices touch the outer boundary and a 1-unit edge midpoint rounds onto the boundary (`pip == -1 → return 0`, machining straight through the island); (2) executes `if (found < 0) continue;` on non-adjacent 3-way scanband intersections (`L1529`); (3) lacks Clipper2's `SplitOp` for figure-8/keyhole pinched offsets; (4) reverses all sibling outers in `offset_polylist` (`L2055`) if the single max-Y ring has negative area; (5) checks `WASM_I32_SAFE_LIMIT` on inputs without `|delta| * miterLimit`, wrapping `(int32_t)` outputs; and (6) returns `(void*)0` from `arena_alloc_bytes` with zero caller NULL checks, overwriting `.bss` at `DATA_BASE = 1024` on OOM. Commit `67d2de23` hid Waterline drift below `10,000` triangles while real meshes drift (`+40` moves on `B3`, `-35` on `JOIN_29+30` rough, `+29` on `ONLAY_01` rough).
  - **Verify/Repro**: Call `booleanOpPolyTree` Union on CCW outer `[0,0]-[100,0]-[100,100]-[0,100]` with CW hole `[0,50]-[0,51]-[1,50]`: WASM drops the hole (`islands.length === 0`).
  - **Fix**: Drop `src/engine/clipperWasm/**` from this train; re-introduce later only by compiling genuine upstream Angus Johnson `Clipper2`.

- **[P0-3] 9th-Tool GPU Playback Silently Animates With Zero Material Removal**
  - **PR/Stream**: PR #43 (`#33` `full-gpu-heightfield-sim`)
  - **Cite**: [SimulationViewport.tsx](../../../src/components/simulation/SimulationViewport.tsx#L1188-L1192) & [gpuReplay.ts](../../../src/engine/simulation/gpuReplay.ts#L1792-L1797) (`createGpuPlaybackDriver`) @ `609bc881` / `0d136eac`.
  - **Mechanism**: When 8 prior tools fill `MOVE_TABLE_MAX_TOOLS = 8` and playback uses a 9th tool, `canUseGpuSimulation` (called without `playbackTool`) returns `true`, `moveTableToolSlot` returns `-1`, `L1796` skips every cutting move, and GPU playback animates the tool while removing zero material.
  - **Verify/Repro**: Play Op 9 (using a 9th distinct tool) on a flat project: `removedCells` never increments.
  - **Fix**: Return `null` in `createGpuPlaybackDriver` whenever `slot < 0` or subdivided `table.count > MOVE_TABLE_MAX_MOVES`, and pass `playbackTool` to `canUseGpuSimulation`.

- **[P0-4] GPU Depth-Fallback `zMin` Float32 Underflow (`#32`/`#33`) & Sub-Pixel Thin-Fin Drop (`#32`) Corrupt Solid Floors/Fins**
  - **PR/Stream**: PR #41 (`#32`) & PR #43 (`#33`)
  - **Cite**: [heightMapGpu.ts](../../../src/engine/gpuCompute/heightMapGpu.ts#L750-L767) (`prepareHeightMapTiles` L750, `zMin` L1157), [gpuVerify.ts](../../../src/engine/simulation/gpuVerify.ts#L237-L247) (`collectSubCellVerifyTriangles`), [argmaxCutterDropGpu.ts](../../../src/engine/gpuCompute/argmaxCutterDropGpu.ts#L238) (`evalCutter` L238) @ `0d136eac`.
  - **Mechanism**: Without `EXT_float_blend`, `zMin = rawMin - rawSpan * 1e-5` underflows `f32` when `|rawMin| / rawSpan >= 170`, mapping floor triangles to `zNorm = 0.0`, failing `gl.GREATER`, and turning solid floor pixels into `-Infinity` overhang holes; 8-bit sub-pixel snapping drops `0.001–0.003 * cellSize` center-covering ridges.
  - **Fix**: Resolved by dropping `#32` (`gpuCompute/**`) and `gpuVerify.ts`; in `gpuReplay.ts` depth fallback, pad `zLow`/`zHigh` by `Math.max(zSpan * 1e-4, Math.abs(zLow) * 1e-5, 1e-4)`.

- **[P0-5] `runGpuModelVerifyAsync` Leaves `externalTopZTex` Dead (`skipDeviationPass ?? true`), Classifying Virgin Uncut Stock on GPU-Deferred Grids**
  - **PR/Stream**: PR #43 (`#33`)
  - **Cite**: [gpuVerify.ts](../../../src/engine/simulation/gpuVerify.ts#L1387-L1408) (`runGpuModelVerifyAsync`) @ `609bc881` / `0d136eac`.
  - **Mechanism**: `skipDeviationPass ?? true` (`L1391`) skips Pass 4B so `externalTopZTex` is never read, and `L1402` classifies CPU `grid.topZ` (virgin `stockTopZ` on GPU-deferred grids).
  - **Fix**: Drop `gpuVerify.ts` (0 production callers, `0.56×` slower than `#29` 8-worker CPU Verify).

- **[P0-6] LAN Compute Daemon & Protocol Security/Safety Flaws (CSWSH, 6-Digit PIN, Pre-Auth DoS, Cleartext Z-Tampering, SHA-256 Blob Poisoning)**
  - **PR/Stream**: PR #46 (`#35`)
  - **Cite**: `lan-worker-daemon.ts`, [lanCluster/protocol.ts](../../../src/engine/lanCluster/protocol.ts#L450-L473) (`L450, 1113`), [lanComputePreference.ts](../../../src/app/toolpathGeneration/lanComputePreference.ts#L413-L512) @ `99ca089c` / `0d136eac`.
  - **Fix**: Drop `#35` (`lan-compute-cluster`) from pre-1.0 scope.

---

### `P1` — Failing CI Jobs, Broken Accelerations, `#683` Context Eviction, Memory Leaks & Concurrency Races

- **[P1-1] Three Active Linux Node-20 / SwiftShader GitHub Actions CI Failures (`PRs #44, #45, #46`)**
  - **Cite**: [meshSimdWasm.test.ts](../../../src/engine/meshSimdWasm/meshSimdWasm.test.ts#L164-L170), [LanComputeDialog.tsx](../../../src/components/settings/LanComputeDialog.tsx#L37-L39), [wsTransport.ts](../../../src/engine/lanCluster/wsTransport.ts#L76), `gpuComputeParity.smoke.spec.ts` @ `0d136eac`.
  - **Mechanism**: (1) `Node v20.20.2` on Linux CI lacks unflagged WASM Relaxed-SIMD, failing `meshSimdWasm.test.ts:164, 323, 405, 447` on PR #44; (2) `import './LanComputeDialog.css'` crashes Node ESM component tests across 3/4 Linux shards on PR #46, and Node 20 lacks `globalThis.WebSocket` (`lanDaemonIntegration.test.ts`); (3) `gpuComputeParity.smoke.spec.ts:382` exceeds `60s` on 2-vCPU SwiftShader on PRs #45 & #46.
  - **Fix**: Gate `'relaxed'` test tiers in `meshSimdWasm.test.ts` on `validateRelaxedSimd()` (dropping `#32` and `#35` eliminates the other two CI failures cleanly).

- **[P1-2] `#683` 3-Viewport WebGL Cap Breached (`Up to 14 Simultaneous Contexts`) & Missing `powerPreference: 'high-performance'`**
  - **Cite**: [modelSection.ts](../../../src/engine/toolpaths/modelSection.ts#L536-L556), [lease.ts](../../../src/engine/gpuCompute/lease.ts#L412), [surfaceCurvatureShader.ts](../../../src/engine/toolpaths/surfaceCurvatureShader.ts#L81) (`L81, 588`) @ `0d136eac`.
  - **Mechanism**: 8 sub-workers simultaneously opening WebGL2 contexts in `modelSlabUndercutPaths` + 4 un-released `surfaceCurvatureShader.ts` contexts + 2 main-thread viewports = 14 contexts; `surfaceCurvatureShader.ts` also omits `powerPreference: 'high-performance'`, binding onto Intel iGPUs on Optimus machines.
  - **Fix**: Drop `#32`; add `powerPreference: 'high-performance'` + `WEBGL_lose_context.loseContext()` cleanup (plus SwiftShader blacklist) in `surfaceCurvatureShader.ts`.

- **[P1-3] Per-`kernelId` Nested Worker Explosion (`Up to 80 Sub-Workers / 5 GiB`) + Unfreed `128 MiB` Sub-Worker Geometry/WASM Cache Leak**
  - **Cite**: [nestedWorkerTransport.ts](../../../src/app/toolpathGeneration/nestedWorkerTransport.ts#L310-L331), [computeSub.worker.ts](../../../src/app/toolpathGeneration/computeSub.worker.ts#L268-L272) @ `0d136eac`.
  - **Fix**: Multiplex **one** shared physical worker pool (`<= 6` workers) across all `SURFACE_KERNEL_IDS` under a single `512 MiB` budget, and call `clearWorkerGeometryCache()` on `releaseContext` in `computeSub.worker.ts`.

- **[P1-4] `simulationSub.worker.ts` Lacks `AtomicsWorkQueue` Handling (`duplicate result` Crash If SAB Enabled) & `tiledReplay.ts` Omits `supportsSharedMemory` + `contextKey`**
  - **Cite**: [simulationSub.worker.ts](../../../src/engine/simulation/simulationSub.worker.ts#L237), [tiledReplay.ts](../../../src/engine/simulation/tiledReplay.ts#L2053-L2056) (`L2053, 4382`) @ `0d136eac`.
  - **Fix**: Unify sub-worker batch/queue handling, enable `supportsSharedMemory: isSharedMemoryAvailable()`, and pass deterministic `contextKey`s in `tiledReplay.ts`.

- **[P1-5] Inch-Unit `rimSlack = 1e-3` Bug in `ARGMAX_FS_GLSL` (`100%` CPU Fallback on Smooth Inch Grids)**
  - **Cite**: [argmaxCutterDropGpu.ts](../../../src/engine/gpuCompute/argmaxCutterDropGpu.ts#L307-L309) @ `16c0f8bc` / `0d136eac`. (Eliminated by dropping `#32`.)

- **[P1-6] Main-Thread UI Freezes & Permanent GPU-Fallback Stranding on Profiled-Tool Switch and `webglcontextlost`**
  - **Cite**: [useSimulationModel.ts](../../../src/app/useSimulationModel.ts#L558-L564), [SimulationViewport.tsx](../../../src/components/simulation/SimulationViewport.tsx#L772-L777) (`L773, 1209`), [gpuDeferredReplay.ts](../../../src/engine/simulation/gpuDeferredReplay.ts#L225-L227) @ `609bc881` / `0d136eac`.
  - **Fix**: Prewarm unmaterialized `isGpuDeferredGrid` `baseKey` entries asynchronously via `tiledSimulateReplayItemsAsync` when `selectedIsProfiled`; remove synchronous `materializeGpuDeferredGrid` from `webglcontextlost` and preserve `grid.moveTable` on flat round bars so `webglcontextrestored` recovers GPU replay.

- **[P1-7] Concurrency Races: Web-Lock Spurious Sub-Worker Suicide, Unaborted Superseded `ComputePool` Batches, and Node `pendingRefs` Premature `unref()`**
  - **Cite**: [nestedWorkerTransport.ts](../../../src/app/toolpathGeneration/nestedWorkerTransport.ts#L152-L170), [toolpath.worker.ts](../../../src/app/toolpathGeneration/toolpath.worker.ts#L394-L437), [nodeTransport.ts](../../../src/engine/computePool/nodeTransport.ts#L243-L282) @ `0d136eac`.
  - **Fix**: Await `navigator.locks.request` grant before attaching `parentLockName` (minting a fresh lock name per cycle in `tiledReplay.ts`); pass `AbortSignal` to `ComputePool.runBatch` to abort superseded batches; track active `(epoch, batchId)` tokens in `nodeTransport.ts`.

---

### `P2` — Performance Regressions, PCIe Cliffs, WASM Edge Cases & Benchmark Flaws

- **[P2-1] 10 Hz `360 MB/s` `RGBA32F` PCIe Readback Storm During Active GPU Playback + Duplicate `moveTable` Texture & Un-Debounced Detail Slider**
  - **Cite**: [SimulationViewport.tsx](../../../src/components/simulation/SimulationViewport.tsx#L1100-L1111) (`L1100, 1417, 1768`), [gpuReplay.ts](../../../src/engine/simulation/gpuReplay.ts#L1448-L1659), [zoomTileCache.ts](../../../src/engine/simulation/zoomTileCache.ts#L559-L579), [gpuDeferredReplay.ts](../../../src/engine/simulation/gpuDeferredReplay.ts#L154-L190) @ `0d136eac`.
  - **Fix**: Stop 100 ms full-grid `readbackStatsAsync` during active GPU playback (read on pause/end/seek-settle); use `gl.RED` (`4 B/px`) + persistent PBO capacity + `1 → 2 → 4 ms` timer fence polling; share `gpuSession.moveTableTex` with `zoomTileCache.ts`; debounce the Detail slider; lazily allocate CPU `topZ`/`winners`/`edgeCrossings` only if CPU materialization is actually triggered.
- **[P2-2] `AtomicsWorkQueue` (`#34`) Disabled `#31` WASM SIMD Multi-Z Slicing (`jobs.length === 1`) & Multiplied Job Cloning `6×–8×`**
  - **Cite**: [pool.ts](../../../src/engine/computePool/pool.ts#L690-L701), [computeSub.worker.ts](../../../src/app/toolpathGeneration/computeSub.worker.ts#L245), [surfaceStepdown3d.ts](../../../src/engine/toolpaths/surfaceStepdown3d.ts#L250) @ `0d136eac`.
- **[P2-3] WASM SIMD Mesh Edge Cases (`|Z| > 1678` Float32 Slicer Cull, `-0.5` Quantization Drift, `k_malloc` 32-Bit Wrap, AVX2 vs NEON NaN Order)**
  - **Cite**: [mesh_kernel.c](../../../src/engine/meshSimdWasm/mesh_kernel.c#L185-L186) (`L185, 1340–1370, 1706, 2247, 2288`) @ `e60e4351` / `0d136eac`.
- **[P2-4] Benchmark Flaws**: Warm `128 MiB` `workerGeometryCache` hits on `wave5` vs uncached `base` (`n = 1` in `bench_4stl_rest.ts`); GPU-vs-GPU timing in `bench_real_stls_gpu_c1.ts` (missing `__pcDisableGpuCompute = true` and `{ batchScope }`); pre-`t0` `MoveTable` build vs 1-thread CPU in `bench_4stl_gpu_c2.ts`; wrong `rasterTrianglesWindow` arg order (`0 ms` no-op) in `bench_gpu_c2_entry.ts:121`.
- **[P2-5] COOP/COEP & Dead Bloat**: `vite.config.ts:29` `COEP: credentialless` is ignored by Safari/iPadOS and absent on GitHub Pages; `analytics.ts:32` (`https://gc.zgo.at/count.js`) lacks `crossorigin="anonymous"` under `require-corp`; `fastSweepingGeodesic.ts`, `SharedBufferArena`, `toConservativeUpperF32Grid`, `parallelUnionClipperPaths`, and `surfaceComputePool.ts` have zero production callers.

### `P3` — Upstreaming Friction & Guardrails
- **[P3-1] Merge Spaghetti**: `33` merge commits in `67` commits; PR #43 double-counts PR #39 (`+7k` LoC).
- **[P3-2] Monoliths & Line Caps**: `tiledReplay.ts` (`4,402` LoC), `App.tsx` (`530/530` non-blank lines with 251-char stuffed callbacks at `L261, 265`).
- **[P3-3] Non-Reproducible Dual WASM Linker Branch & Unmeasured `test-weights.json`**: `build-mesh-simd-wasm.sh` branches on `wasm-ld` vs `scripts/link-wasm-obj.ts` (emitting different SHA-256s across machines); `scripts/test-weights.json` uses hand-typed round estimates (`600, 1200, 3500, 62300`).

---

## 4. What to Measure on the Intel + Dedicated GPU Machine

1. **Dual-GPU Optimus Adapter Routing & ANGLE D3D11 Float-Blend Probe**: Log `UNMASKED_RENDERER_WEBGL` separately in `SimulationViewport` and inside `toolpath.worker.ts` `OffscreenCanvas`, plus `EXT_color_buffer_float` and `EXT_float_blend`.
2. **PCIe Readback vs Render-Only Cliff + 60fps Active Playback Frame P99**: Compare `gpuReplay` render-only (`1×1` fence) vs `gl.RGBA` (`16 B/px`) vs `gl.RED` (`4 B/px`) readback at D1200/D1500, and measure active playback frame-time P50/P99 with `100 ms` `syncPlaybackStats` ON vs OFF.
3. **Windows ANGLE D3D11 (`FXC` `d3dcompiler_47.dll`) Cold Shader Link Time**: Measure cold `gl.linkProgram` latency on `PASS3_CROSSINGS_FS_GLSL`, `WINNER_SURFACE_GLSL`, and `CURVATURE_SCALAR_GLSL`.
4. **Honest Cold vs Warm `workerGeometryCache` + Worker Count Sweep (`W ∈ {1, 2, 4, 6, 8, 12}`)**: Call `clearImportedModelCaches()` + `clearWorkerGeometryCache()` before every Cold run to see where DDR4/DDR5 bandwidth, smaller L3 (`24–36 MB`), and Intel P→E core spillover saturate.
5. **x86-64 AVX2/FMA `relaxed` vs `simd128` vs `ts` Differential & Throughput**: Run `meshSimdWasm` across all 3 tiers on `JOIN_29+30` (`tipZBatch` + 24-level `sliceMeshAtLevelsBatch`) under Node `22+` / Chrome and verify `<= 1e-6` parity against M4 Max.

---

## 5. Top 5 Highest-Leverage Actions Before Upstreaming to `PureCutCNC/purecutcnc`

1. **Drop `#35` (LAN Cluster), `#32` (Worker GPU C1), Custom C `clipperWasm` (`#30`), `gpuVerify.ts`, `surfaceComputePool.ts`, and Dead `#34` Fast-Sweep/Arena Code (`~28k` LoC removed)**.
2. **Eliminate the `14.13 s` 3D Linked-Rest & Tapered-Ball Amdahl Bottlenecks** (snapshot-scoped prior-op move cache, raster-mask replacement for `7.87 s` `pointInPeelRegions`, `tapered_ball` `parallelCliffOracle`, unified `reach >= 8` pyramid, parallel peel + batched `tipZBatch` + parallel stock-map/contact analyzer).
3. **Fix the Multi-Worker & SAB Core** (1 shared `<= 6`-worker pool across all `kernelId`s, sub-worker cache eviction on `releaseContext`, `contextKey` threading, local 1-sweep WASM SIMD slicing for `< 8` roughing levels, zero `W × J` job-clone broadcasts).
4. **Harden GPU Heightfield Simulation (`#33`) & Fix `P0` Sim/Safety Bugs** (`tapered_ball` `cuttingLength` shoulder clamp in CPU & GLSL, 9th-tool playback fallback, no 10 Hz `360 MB/s` PCIe playback readback, `gl.RED` persistent PBOs, async profiled-tool prewarm).
5. **Fix Linux Node-20 CI, Split `tiledReplay.ts` & `App.tsx`, Run Honest Cold+Warm (`n >= 5`) Benchmarks, and Build a Clean Linear Branch Stack off `base` (`9128cbc2`)**.
