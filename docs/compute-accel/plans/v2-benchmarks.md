# `compute-accel-v2` Complete Benchmark Tables & Profiling Commentary

**Baseline:** `agentco/compute-accel/base` (`9128cbc2`) | **Legacy Merged Reference:** `agentco/compute-accel/wave5-merged` (`0d136eac`, 33 merges, `+61,135 / -4,646` LoC)  
**Hardware & Protocol:** Apple M4 Max, `n = 5` timed iterations (+1 untimed warmup) per workload/mode. **Cold** wipes `clearImportedModelCaches()`, `clearWorkerGeometryCache()`, and rekeys snapshot IDs before every timed iteration (`0` cache leakage). **Warm** measures same-snapshot CAM parameter edits.

> [!IMPORTANT]
> By pruning `~20k` LoC of negative/zero-ROI and unsafe code (`gpuCompute/**` C1, bespoke C `clipperWasm/**`, `gpuVerify.ts`, `fastSweepingGeodesic.ts`, `SharedBufferArena`, `surfaceComputePool.ts`) and fixing the Amdahl bottlenecks identified in [compute_accel_staff_audit.md](v1-staff-audit.md), the upstream-ready core tip (`Stream 04` @ `ead45523`) reaches a **4-STL equal-weighted average CAM speedup of `3.05x` Cold / `4.97x` Warm** (`18.06x` Warm on 3D `restFinish`), **`34.26x` Render-Only / `14.69x` `gl.RED` Readback** on Metal WebGL2 GPU Heightfield Replay, and **`1.57x–2.68x` (`0` regressions, `0` move drift)** across `B1`–`B8`.

---

## 1. Linear Branch Stack Overview

| Stream | Branch | Commit | Diff vs. `base` (`9128cbc2`) | Primary Architectural Scope |
| :--- | :--- | :--- | :--- | :--- |
| **01** | `agentco/compute-accel-v2/01-wasm-simd-and-pyramid` | `4d0264b1` | `35 files, +11,937 / -616` | Hardened WASM SIMD mesh kernel (`#31`), unified `reach >= 8` Max-Z pyramid (`#25`/`#26`), WeakMap mesh fingerprint cache, Dial `ConstantScallop`, Node-20 CI fix |
| **02** | `agentco/compute-accel-v2/02-multiplexed-worker-pool-and-sab` | `27a98049` | `57 files, +18,509 / -2,044` | Shared `<= 6`-worker multiplexed `ComputePool` + `512 MiB` LRU governor (`#27`), `SharedArrayBuffer` `HeightMap.data`, chunked `AtomicsWorkQueue` (`#34` slim), COOP/COEP |
| **03** | `agentco/compute-accel-v2/03-parallel-cam-and-3d-rest-accel` | `a313fede` | `71 files, +30,469 / -4,550` | Parallel CAM (`#28`), snapshot completed-moves cache (`linkedRest` dedup), `O(1)` 2-bit peel region mask, tapered-ball cliff oracle, parallel 3D rest/peel/stock-map/ball-contact |
| **04** | `agentco/compute-accel-v2/04-tiled-and-gpu-heightfield-sim` | `ead45523` | `110 files, +43,743 / -6,727` | Modular tiled CPU Sim/Verify (`#29`), hardened WebGL2 GPU heightfield replay (`#33`), `P0` tapered-ball shank shoulder & 9th-tool fixes, `gl.RED` persistent PBO readback |
| **05** | `agentco/compute-accel-v2/05-lan-compute-cluster` | `e2e70bb6` | `143 files, +55,158 / -6,743` (`+11,437 / -38` vs `04`) | Opt-in security-hardened LAN compute cluster (`#35`): SHA-256 `PUT_BLOB` verification, CSWSH/pre-auth/128-bit token/`HMAC-SHA256`/TLS, Node-20 RFC 6455 WS client, multi-core WebRTC helper |

Verification artifacts: `GATE_RESULT.md` and `BENCHMARK_AND_PR_HANDOFF.md`.

---

## 2. Executive Rollup — 4-STL Equal-Weighted Averages Across All Streams

Equal-weighted arithmetic averages (with geometric means in parentheses) across the 4 real production STLs (`ONLAY_10`, `JOIN_04+05`, `JOIN_29+30`, `ONLAY_01`):

### 2A. Cumulative Speedup vs. `base` (`9128cbc2`) — 4-STL Equal-Weighted Average

| Stream | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stream 01 vs. `base`** | **`1.34x`** (`1.32x`) | **`1.71x`** (`1.63x`) | `0.92x` (`0.91x`) | `1.06x` (`1.06x`) | `1.40x` (`1.38x`) | `1.80x` (`1.79x`) | `1.62x` (`1.58x`) | `1.91x` (`1.80x`) |
| **Stream 02 vs. `base`** | **`1.37x`** (`1.35x`) | **`1.71x`** (`1.63x`) | `0.92x` (`0.91x`) | `1.05x` (`1.05x`) | `1.42x` (`1.41x`) | `1.81x` (`1.81x`) | `1.67x` (`1.62x`) | `1.90x` (`1.79x`) |
| **Stream 03 vs. `base`** | **`2.84x`** (`2.80x`) | **`4.81x`** (`4.41x`) | `1.04x` (`1.03x`) | `0.99x` (`0.99x`) | `1.85x` (`1.81x`) | `2.83x` (`2.82x`) | `8.60x` (`8.39x`) | `18.15x` (`17.13x`) |
| **Stream 04 vs. `base`** | **`3.05x`** (`3.00x`) | **`4.97x`** (`4.59x`) | `1.18x` (`1.16x`) | `1.07x` (`1.07x`) | `1.83x` (`1.79x`) | `2.79x` (`2.78x`) | `8.58x` (`8.35x`) | `18.06x` (`17.08x`) |

### 2B. Incremental Stream-over-Stream Speedup — 4-STL Equal-Weighted Average

| Comparison | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stream 01 vs. `base`** | **`1.34x`** | **`1.71x`** | `0.92x` | `1.06x` | `1.40x` | `1.80x` | `1.62x` | `1.91x` |
| **Stream 02 vs. Stream 01** | **`1.02x`** | **`1.00x`** | `1.01x` | `0.99x` | `1.02x` | `1.01x` | `1.03x` | `1.00x` |
| **Stream 03 vs. Stream 02** | **`2.09x`** | **`2.73x`** | `1.16x` | `0.95x` | `1.29x` | `1.56x` | **`5.75x`** | **`9.93x`** |
| **Stream 04 vs. Stream 03** *(CAM)* | **`1.07x`** | **`1.04x`** | `1.12x` | `1.08x` | `0.99x` | `0.99x` | `1.00x` | `1.00x` |
| **Stream 04 vs. Stream 03** *(GPU Sim Render / Readback)* | **`34.26x`** render | **`14.69x`** readback | — | — | — | — | — | — |
| **Stream 05 (disabled) vs. Stream 04** *(`JOIN_29+30`)* | **`0.99x`** | **`1.01x`** | — | — | — | — | — | — |

---

## 3. Cumulative Per-Stream CAM Tables (`vs. base` @ `9128cbc2`)

### 3.1 Baseline Raw Medians (`base` @ `9128cbc2`, `ms`)

| Job (`Triangles`) | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm | Moves (`Rough / Root / Rest`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (`346,554`) | `1620.73` | `1428.78` | `222.22` | `70.92` | `211.77` | `205.59` | `1192.28` | `1149.57` | `1,735 / 3,550 / 1,583` |
| `JOIN_04+05` (`396,430`) | `12280.45` | `11928.24` | `3899.74` | `3715.33` | `1204.11` | `1064.61` | `7250.85` | `7156.94` | `10,831 / 47,231 / 14,916` |
| `JOIN_29+30` (`750,000`) | `33019.51` | `32219.16` | `6614.49` | `6209.30` | `906.40` | `1059.86` | `25465.30` | `24894.04` | `9,622 / 26,869 / 107,547` |
| `ONLAY_01` (`749,998`) | `3134.84` | `2684.66` | `694.85` | `184.99` | `417.57` | `480.45` | `2013.33` | `2019.70` | `2,804 / 10,956 / 0` |
| **Equal-Weighted Avg (`ms`)** | **`12513.88`** | **`12065.21`** | **`2857.83`** | **`2545.14`** | **`684.96`** | **`702.63`** | **`8980.44`** | **`8805.06`** | — |

### 3.2 Stream 01 (`4d0264b1`) vs. `base` (`9128cbc2`) — Cumulative (Single-Thread WASM SIMD + Unified Pyramid)

| Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `1.70x` (`951.8 ms`) | `2.26x` (`631.2 ms`) | `1.05x` (`210.8`) | `1.13x` (`62.7`) | `1.38x` (`153.4`) | `1.89x` (`108.7`) | `2.07x` (`575.9`) | `2.53x` (`453.9`) |
| `JOIN_04+05` (396k) | `1.09x` (`11275.4 ms`) | `1.13x` (`10584.0 ms`) | `0.90x` (`4313.6`) | `0.95x` (`3900.4`) | `1.67x` (`720.1`) | `1.75x` (`610.1`) | `1.15x` (`6296.7`) | `1.18x` (`6086.2`) |
| `JOIN_29+30` (750k) | `1.28x` (`25814.2 ms`) | `1.29x` (`25036.9 ms`) | `0.99x` (`6668.1`) | `0.99x` (`6258.2`) | `1.40x` (`646.6`) | `1.84x` (`575.9`) | `1.37x` (`18520.8`) | `1.37x` (`18146.8`) |
| `ONLAY_01` (750k) | `1.29x` (`2421.3 ms`) | `2.17x` (`1235.2 ms`) | `0.71x` (`977.5`) | `1.18x` (`157.0`) | `1.13x` (`368.8`) | `1.71x` (`281.1`) | `1.90x` (`1059.1`) | `2.56x` (`790.1`) |
| **Equal-Weighted Avg (4 STLs)** | **`1.34x`** | **`1.71x`** | **`0.92x`** | **`1.06x`** | **`1.40x`** | **`1.80x`** | **`1.62x`** | **`1.91x`** |
| *Geometric Mean (4 STLs)* | *`1.32x`* | *`1.63x`* | *`0.91x`* | *`1.06x`* | *`1.38x`* | *`1.79x`* | *`1.58x`* | *`1.80x`* |

### 3.3 Stream 02 (`27a98049`) vs. `base` (`9128cbc2`) — Cumulative (Multiplexed Pool Plumbing + SAB HeightMap)

| Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `1.77x` (`916.3 ms`) | `2.28x` (`626.1 ms`) | `1.03x` (`214.9`) | `1.11x` (`63.7`) | `1.43x` (`148.1`) | `1.88x` (`109.3`) | `2.18x` (`547.4`) | `2.54x` (`452.6`) |
| `JOIN_04+05` (396k) | `1.11x` (`11109.2 ms`) | `1.14x` (`10447.7 ms`) | `0.92x` (`4257.1`) | `0.96x` (`3874.9`) | `1.69x` (`710.7`) | `1.79x` (`594.3`) | `1.18x` (`6135.9`) | `1.21x` (`5909.9`) |
| `JOIN_29+30` (750k) | `1.27x` (`26038.4 ms`) | `1.25x` (`25805.5 ms`) | `0.96x` (`6906.6`) | `0.98x` (`6327.0`) | `1.39x` (`651.3`) | `1.87x` (`567.2`) | `1.38x` (`18514.2`) | `1.33x` (`18744.1`) |
| `ONLAY_01` (750k) | `1.35x` (`2326.7 ms`) | `2.17x` (`1238.9 ms`) | `0.75x` (`921.3`) | `1.14x` (`161.6`) | `1.16x` (`358.8`) | `1.72x` (`279.6`) | `1.94x` (`1035.3`) | `2.52x` (`800.1`) |
| **Equal-Weighted Avg (4 STLs)** | **`1.37x`** | **`1.71x`** | **`0.92x`** | **`1.05x`** | **`1.42x`** | **`1.81x`** | **`1.67x`** | **`1.90x`** |
| *Geometric Mean (4 STLs)* | *`1.35x`* | *`1.63x`* | *`0.91x`* | *`1.05x`* | *`1.41x`* | *`1.81x`* | *`1.62x`* | *`1.79x`* |

### 3.4 Stream 03 (`a313fede`) vs. `base` (`9128cbc2`) — Cumulative (Parallel CAM + Snapshot Op Cache + `O(1)` Peel Mask)

| Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `3.34x` (`484.9 ms`) | `6.93x` (`206.3 ms`) | `1.18x` (`188.9`) | `1.05x` (`67.4`) | `1.74x` (`121.4`) | `2.70x` (`76.1`) | `7.44x` (`160.3`) | `18.47x` (`62.2`) |
| `JOIN_04+05` (396k) | `2.20x` (`5579.3 ms`) | `2.47x` (`4832.2 ms`) | `0.88x` (`4451.8`) | `0.91x` (`4095.4`) | `2.50x` (`480.8`) | `3.15x` (`337.5`) | `10.99x` (`659.6`) | `17.23x` (`415.4`) |
| `JOIN_29+30` (750k) | `3.30x` (`10000.9 ms`) | `3.45x` (`9340.2 ms`) | `0.96x` (`6891.4`) | `0.96x` (`6448.1`) | `1.78x` (`508.4`) | `2.54x` (`417.8`) | `9.72x` (`2621.2`) | `10.08x` (`2470.0`) |
| `ONLAY_01` (750k) | `2.53x` (`1239.7 ms`) | `6.40x` (`419.3 ms`) | `1.16x` (`600.4`) | `1.04x` (`177.3`) | `1.38x` (`302.6`) | `2.92x` (`164.7`) | `6.24x` (`322.6`) | `26.83x` (`75.3`) |
| **Equal-Weighted Avg (4 STLs)** | **`2.84x`** | **`4.81x`** | **`1.04x`** | **`0.99x`** | **`1.85x`** | **`2.83x`** | **`8.60x`** | **`18.15x`** |
| *Geometric Mean (4 STLs)* | *`2.80x`* | *`4.41x`* | *`1.03x`* | *`0.99x`* | *`1.81x`* | *`2.82x`* | *`8.39x`* | *`17.13x`* |

### 3.5 Stream 04 (`ead45523`) vs. `base` (`9128cbc2`) — Cumulative Upstreamable Core Tip

| Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `3.59x` (`451.3 ms`) | `7.02x` (`203.5 ms`) | `1.35x` (`164.3`) | `1.09x` (`64.9`) | `1.64x` (`129.1`) | `2.72x` (`75.7`) | `7.16x` (`166.4`) | `18.01x` (`63.8`) |
| `JOIN_04+05` (396k) | `2.32x` (`5286.6 ms`) | `2.64x` (`4519.4 ms`) | `0.94x` (`4151.0`) | `0.98x` (`3791.2`) | `2.47x` (`486.5`) | `3.12x` (`340.8`) | `11.19x` (`647.8`) | `17.52x` (`408.6`) |
| `JOIN_29+30` (750k) | `3.53x` (`9361.3 ms`) | `3.62x` (`8888.7 ms`) | `1.06x` (`6236.3`) | `1.03x` (`6001.1`) | `1.84x` (`492.1`) | `2.51x` (`422.7`) | `9.70x` (`2624.3`) | `10.16x` (`2450.8`) |
| `ONLAY_01` (750k) | `2.77x` (`1131.5 ms`) | `6.60x` (`406.6 ms`) | `1.35x` (`514.7`) | `1.16x` (`159.3`) | `1.38x` (`303.1`) | `2.81x` (`171.0`) | `6.25x` (`322.3`) | `26.54x` (`76.1`) |
| **Equal-Weighted Avg (4 STLs)** | **`3.05x`** | **`4.97x`** | **`1.18x`** | **`1.07x`** | **`1.83x`** | **`2.79x`** | **`8.58x`** | **`18.06x`** |
| *Geometric Mean (4 STLs)* | *`3.00x`* | *`4.59x`* | *`1.16x`* | *`1.07x`* | *`1.79x`* | *`2.78x`* | *`8.35x`* | *`17.08x`* |

---

## 4. Incremental Stream-over-Stream Tables (Pure Speedup Multipliers)

### 4.1 Stream 01 (`4d0264b1`) vs. `base` (`9128cbc2`) — Incremental

| Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `1.70x` | `2.26x` | `1.05x` | `1.13x` | `1.38x` | `1.89x` | `2.07x` | `2.53x` |
| `JOIN_04+05` (396k) | `1.09x` | `1.13x` | `0.90x` | `0.95x` | `1.67x` | `1.75x` | `1.15x` | `1.18x` |
| `JOIN_29+30` (750k) | `1.28x` | `1.29x` | `0.99x` | `0.99x` | `1.40x` | `1.84x` | `1.37x` | `1.37x` |
| `ONLAY_01` (750k) | `1.29x` | `2.17x` | `0.71x` | `1.18x` | `1.13x` | `1.71x` | `1.90x` | `2.56x` |
| **Equal-Weighted Avg (4 STLs)** | **`1.34x`** | **`1.71x`** | **`0.92x`** | **`1.06x`** | **`1.40x`** | **`1.80x`** | **`1.62x`** | **`1.91x`** |

### 4.2 Stream 02 (`27a98049`) vs. Stream 01 (`4d0264b1`) — Incremental

| Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `1.04x` | `1.01x` | `0.98x` | `0.98x` | `1.04x` | `0.99x` | `1.05x` | `1.00x` |
| `JOIN_04+05` (396k) | `1.01x` | `1.01x` | `1.01x` | `1.01x` | `1.01x` | `1.03x` | `1.03x` | `1.03x` |
| `JOIN_29+30` (750k) | `0.99x` | `0.97x` | `0.97x` | `0.99x` | `0.99x` | `1.02x` | `1.00x` | `0.97x` |
| `ONLAY_01` (750k) | `1.04x` | `1.00x` | `1.06x` | `0.97x` | `1.03x` | `1.01x` | `1.02x` | `0.99x` |
| **Equal-Weighted Avg (4 STLs)** | **`1.02x`** | **`1.00x`** | **`1.01x`** | **`0.99x`** | **`1.02x`** | **`1.01x`** | **`1.03x`** | **`1.00x`** |

### 4.3 Stream 03 (`a313fede`) vs. Stream 02 (`27a98049`) — Incremental

| Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `1.89x` | `3.04x` | `1.14x` | `0.95x` | `1.22x` | `1.44x` | `3.41x` | `7.27x` |
| `JOIN_04+05` (396k) | `1.99x` | `2.16x` | `0.96x` | `0.95x` | `1.48x` | `1.76x` | `9.30x` | `14.23x` |
| `JOIN_29+30` (750k) | `2.60x` | `2.76x` | `1.00x` | `0.98x` | `1.28x` | `1.36x` | `7.06x` | `7.59x` |
| `ONLAY_01` (750k) | `1.88x` | `2.95x` | `1.53x` | `0.91x` | `1.19x` | `1.70x` | `3.21x` | `10.63x` |
| **Equal-Weighted Avg (4 STLs)** | **`2.09x`** | **`2.73x`** | **`1.16x`** | **`0.95x`** | **`1.29x`** | **`1.56x`** | **`5.75x`** | **`9.93x`** |

### 4.4 Stream 04 (`ead45523`) vs. Stream 03 (`a313fede`) — Incremental (CAM + Sim/GPU Replay)

| Job | CAM Overall Cold | CAM Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm | GPU Sim Render vs. `03` | GPU Sim `gl.RED` Readback vs. `03` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `1.07x` | `1.01x` | `1.15x` | `1.04x` | `0.94x` | `1.01x` | `0.96x` | `0.98x` | **`59.56x`** | **`26.68x`** |
| `JOIN_04+05` (396k) | `1.06x` | `1.07x` | `1.07x` | `1.08x` | `0.99x` | `0.99x` | `1.02x` | `1.02x` | **`16.03x`** | **`5.96x`** |
| `JOIN_29+30` (750k) | `1.07x` | `1.05x` | `1.11x` | `1.07x` | `1.03x` | `0.99x` | `1.00x` | `1.01x` | **`40.47x`** | **`14.34x`** |
| `ONLAY_01` (750k) | `1.10x` | `1.03x` | `1.17x` | `1.11x` | `1.00x` | `0.96x` | `1.00x` | `0.99x` | **`20.98x`** | **`11.79x`** |
| **Equal-Weighted Avg (4 STLs)** | **`1.07x`** | **`1.04x`** | **`1.12x`** | **`1.08x`** | **`0.99x`** | **`0.99x`** | **`1.00x`** | **`1.00x`** | **`34.26x`** | **`14.69x`** |

---

## 5. Simulation, Bugfix Matrix (`B1`–`B8`), & Stream 05 LAN Offload Tables

### 5.1 Metal WebGL2 GPU Heightfield Replay (`Stream 04` vs. `base` & `wave5`, `createMoveTable` Included)

| Job (`Grid`, `Moves`) | `base` CPU Replay | `wave5` Render-Only | `04` Render-Only | `04` Render Speedup (`vs. base` / `vs. wave5`) | `wave5` `RGBA` Readback | `04` `gl.RED` Readback | `04` Readback Speedup (`vs. base` / `vs. wave5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (`1200x1200`, `6,868`) | `1000.6 ms` | `24.4 ms` | `16.8 ms` | **`59.56x`** / `1.45x` | `48.2 ms` | `37.5 ms` | **`26.68x`** / `1.29x` |
| `JOIN_04+05` (`1200x179`, `72,978`) | `145.9 ms` | `9.4 ms` | `9.1 ms` | **`16.03x`** / `1.03x` | `23.4 ms` | `24.5 ms` | **`5.96x`** / `0.96x` |
| `JOIN_29+30` (`1200x113`, `144,038`) | `708.2 ms` | `18.9 ms` | `17.5 ms` | **`40.47x`** / `1.08x` | `40.6 ms` | `49.4 ms` | **`14.34x`** / `0.82x` |
| `ONLAY_01` (`275x1200`, `13,760`) | `123.8 ms` | `7.1 ms` | `5.9 ms` | **`20.98x`** / `1.20x` | `11.9 ms` | `10.5 ms` | **`11.79x`** / `1.13x` |
| **Equal-Weighted Avg (4 STLs)** | **`494.6 ms`** | **`15.0 ms`** | **`12.3 ms`** | **`34.26x`** / **`1.19x`** | **`31.0 ms`** | **`30.5 ms`** | **`14.69x`** / **`1.05x`** |

### 5.2 Bugfix Matrix (`B1`–`B8`, `Stream 04` vs. `base` & `wave5`)

| Workload | `base` (`9128cbc2`) | `wave5` (`0d136eac`) | `Stream 04` (`ead45523`) | `04` vs. `base` | `04` vs. `wave5` | Move Parity (`base` / `04`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_53k_parallel` | `183.69 ms` | `126.89 ms` (`1.45x`) | `80.30 ms` | **`2.29x`** | `1.58x` | `12,298 / 12,298` (exact) |
| `B2_53k_scallop` | `514.11 ms` | `454.29 ms` (`1.13x`) | `274.74 ms` | **`1.87x`** | `1.65x` | `81,404 / 81,404` (exact) |
| `B3_53k_waterline` | `189.27 ms` | `148.30 ms` (`1.28x`, `+40` drift) | `101.34 ms` | **`1.87x`** | `1.46x` | `29,658 / 29,658` (exact, `0` drift) |
| `B4_53k_vbit60_wl` | `140.34 ms` | `79.86 ms` (`1.76x`) | `81.16 ms` | **`1.73x`** | `0.98x` | `28,013 / 28,013` (exact) |
| `B5_94k_undercut_rough` | `163.30 ms` | `97.10 ms` (`1.68x`) | `104.05 ms` | **`1.57x`** | `0.93x` | `3,004 / 3,004` (exact) |
| `B6_53k_sim_replay_d1200` | `277.16 ms` | `106.06 ms` (`2.61x`) | `118.53 ms` | **`2.34x`** | `0.89x` | `40,202 / 40,202` (exact) |
| `B7_53k_sim_verify_d1200` | `923.10 ms` | `419.95 ms` (`2.20x`) | `466.69 ms` | **`1.98x`** | `0.90x` | `40,202 / 40,202` (exact) |
| `B8_cone401_par_wl` | `294.90 ms` | `250.92 ms` (`1.18x`) | `110.22 ms` | **`2.68x`** | `2.28x` | `34,697 / 34,697` (exact) |
| **Equal-Weighted Avg (`B1`–`B8`)** | **`335.73 ms`** | **`210.42 ms`** | **`167.13 ms`** | **`2.04x`** | **`1.33x`** | **`100%` exact parity** |

### 5.3 Stream 05 (`e2e70bb6`) Asymmetric LAN Offload & Disabled-Overhead Table (`JOIN_29+30`, `750k` Tris)

| Configuration | CAM Cold (`vs. base`) | CAM Warm (`vs. base`) | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm | Verify D1200 (Cold / Warm) | LAN Telemetry |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `04` baseline (`6w` local) | `3.53x` (`9361.3 ms`) | `3.62x` (`8888.7 ms`) | `1.06x` (`6236.3`) | `1.03x` (`6001.1`) | `1.84x` (`492.1`) | `2.51x` (`422.7`) | `9.70x` (`2624.3`) | `10.16x` (`2450.8`) | `485.0 / 375.0 ms` | N/A |
| `05` `lan_disabled` (`6w` local) | `3.44x` (`9591.0 ms`) | `3.69x` (`8735.0 ms`) | — | — | — | — | — | — | `474.0 / 369.0 ms` | `0` sockets, `~0%` overhead |
| `local_2w_alone` | `3.23x` (`10217.9 ms`) | `3.43x` (`9400.9 ms`) | `1.04x` (`6371.4`) | `1.06x` (`5864.0`) | `1.50x` (`604.2`) | `2.09x` (`506.8`) | `7.91x` (`3221.3`) | `8.33x` (`2990.2`) | `676.8 / 630.2 ms` | Local only |
| `local_2w + lan_12w` | `2.69x` (`12274.5 ms`) | `3.34x` (`9648.9 ms`) | `1.05x` (`6299.4`) | `1.03x` (`6015.2`) | `0.46x` (`1986.6`) | `2.03x` (`521.0`) | `6.36x` (`4004.3`) | `7.98x` (`3118.7`) | `1129.4 / 1126.2 ms` | Cold: `11` hits (`124.6 MB`); Warm: **`96` hits (`987.1 MB` saved)** |
| `local_4w_alone` | `3.46x` (`9534.4 ms`) | `3.58x` (`9009.0 ms`) | `1.06x` (`6241.6`) | `1.04x` (`5973.7`) | `1.69x` (`537.3`) | `2.26x` (`470.0`) | `9.23x` (`2759.0`) | `9.67x` (`2575.2`) | `560.5 / 483.0 ms` | Local only |
| `local_4w + lan_12w` | `2.70x` (`12209.0 ms`) | `3.34x` (`9646.8 ms`) | `1.05x` (`6282.3`) | `1.04x` (`5985.0`) | `0.45x` (`2001.4`) | `1.98x` (`536.1`) | `6.50x` (`3918.1`) | `8.02x` (`3102.2`) | `1121.1 / 1128.5 ms` | Warm: **`96` hits (`987.1 MB` saved)**, `0` gouges / `282` regions |

---

## 6. Staff Profiling Commentary: Underperformers, Surprises, & Next-Step Prototypes

### 6.1 What Is Underperforming (The New Amdahl Wall)

1. **Deep Multi-Level 3D Roughing (`opRough` is only `1.07x` Warm / `1.18x` Cold on average — and now consumes `67.5%` of `JOIN_29+30` and `83.9%` of `JOIN_04+05`!):**
   - Look at `Stream 04` Warm wall times on the two deep joinery parts:
     - `JOIN_04+05`: Total `4,519.4 ms` = **`3,791.2 ms` Rough (`83.9%`)** + `340.8 ms` Root (`7.5%`) + `408.6 ms` Rest (`9.0%`).
     - `JOIN_29+30`: Total `8,888.7 ms` = **`6,001.1 ms` Rough (`67.5%`)** + `422.7 ms` Root (`4.8%`) + `2,450.8 ms` Rest (`27.6%`).
   - **Why `opRough` barely moved on deep parts (`0.98x–1.03x` Warm):** WASM Relaxed-SIMD `sliceMeshAtLevelsBatch` reduced the actual 3D triangle-plane Z-slicing to **`< 25 ms`**, meaning **3D mesh slicing is no longer the bottleneck in `opRough`**. The remaining `3.8–6.0 s` is spent in **single-threaded JavaScript `clipper-lib` 2D polygon offsetting, boolean unions, cumulative level-to-level protection/undercut shadow carries, and adaptive pocket clearing** across dozens of Z stepdowns. Because we dropped the buggy bespoke C Vatti rewrite (`clipper2_kernel.c`, `P0-2`), all 2D polygon booleans reverted to exact JS `clipper-lib`.
   - **Why shallow roughing (`ONLAY_10` `64.9 ms` Warm, `ONLAY_01` `159.3 ms` Warm) fared better (`1.35x` Cold):** Fewer Z levels mean far less JS `clipper-lib` pocket-clearing amplification, though `ONLAY_01` Warm (`159.3 ms`) still sits above the `< 90 ms` stretch target because `ONLAY_01` (`750k` tris) runs `modelSlabUndercutPaths` + `clipper-lib` offsets across a wider 750k-triangle relief footprint.

2. **Single-Host Loopback LAN Offload (`Stream 05` `local_2w + lan_12w` at `0.97x` Warm / `0.83x` Cold vs. `local_2w_alone` on M4 Max):**
   - On M4 Max loopback, `HAVE_BLOB` worked as designed (`96` cache hits saving `987.1 MB` of mesh uploads and collapsing `rootFinish` from `1,986.6 ms` Cold back to `521.0 ms` Warm), **but** pairing `2` local workers with `12` loopback daemon workers did not beat `2` local M4 Max workers alone (`9,648.9 ms` vs. `9,400.9 ms` Warm).
   - **Two structural reasons:**
     1. **`62%` of the job (`opRough` = `6.0 s`) has no offloaded `ComputeKernel` batches** (local WASM slicing + JS `clipper-lib`), leaving only `~3.50 s` of `root + rest` (`506.8 + 2,990.2 ms`) offloaded across LAN.
     2. **M4 Max P-cores vs. WebSocket + `HMAC-SHA256` serialization:** Two unthrottled M4 Max P-cores compute those batches so quickly that structured-payload serialization, `HMAC-SHA256` per-frame MACs, coordinator result validation, and 14-worker memory-bus contention on the same machine equal the compute saved (`~248 ms`). On the actual target hardware (**2-core Intel N100 / Chromebook / tablet** at `3x–5x` lower single-core throughput talking to a separate desktop over LAN), that `3.5 s` local slice takes `12–16 s` locally vs. `~1.5 s` offloaded.

3. **`JOIN_29+30` `opRestFinish` Serial Tail (`2,450.8 ms` Warm vs. `64–409 ms` on the other 3 STLs):**
   - While `10.16x` faster than `base` (`24.89 s → 2.45 s`), `JOIN_29+30` emits **`107,555` rest moves across `97` disjoint rest islands** (`7x` more rest moves than `JOIN_04+05`). After parallelizing peel scanlines, `tipZBatch`, stock-map tiles, and `analyzeBallContact`, the remaining `~2.45 s` sits in serial 97-island ordering, inter-island `liftedLink` stitching, and JS `clipper-lib` rest-boundary erosion/dilation.

---

### 6.2 Positive & Diagnostic Surprises

1. **`restFinish` Hit `18.06x` Warm Average (`26.54x` on `ONLAY_01`, `18.01x` on `ONLAY_10`, `17.52x` on `JOIN_04+05`):**
   - Combining snapshot op-move deduplication (`§1.2`), the `O(1)` 2-bit rasterized peel-region mask (`§1.1`, eliminating `3.5 billion` scalar polygon ray-cast edge tests), `reach >= 8` unified Max-Z pyramids, and tapered-ball `parallelCliffOracle` turned `7.16 s` (`JOIN_04+05`) into `408.6 ms` and `2.02 s` (`ONLAY_01`) into `76.1 ms` — making iterative rest-finishing edits genuinely sub-second on 3 of the 4 production STLs.
2. **Dropping `clipperWasm` (`#30`) and `gpuCompute` C1 (`#32`) *Improved* `B1`–`B3` & `B8` by `1.46x–2.28x` Over `wave5` With Zero Move Drift:**
   - `Stream 04` beats `wave5-merged` (`0d136eac`) on `B1` (`80.3` vs `126.9 ms`, `1.58x`), `B2` (`274.7` vs `454.3 ms`, `1.65x`), `B3` (`101.3` vs `148.3 ms`, `1.46x` with `0` move drift vs `wave5`'s `+40`), and `B8` (`110.2` vs `250.9 ms`, `2.28x`) despite deleting `~20,000` LoC — proving that `wave5`'s worker-explosion (`80` workers), `W × J` job-clone broadcasts, and `reach >= 24` pyramid gate were actively throttling the core WASM SIMD + CPU pyramid pipeline.
3. **Stream 04 Passively Accelerated CAM Roughing by `+12%` Cold / `+8%` Warm Over Stream 03:**
   - Unifying `AtomicsWorkQueue` / shared-memory transport handling and tightening worker memory lifecycle reduced V8 GC / worker scheduling jitter on Cold roughing (`JOIN_29+30` `6,891 → 6,236 ms`, `ONLAY_01` `600 → 515 ms`).
4. **Two Subtle Bugs Only Surfaced Under Honest `n = 5` Multi-STL & Loopback Stress:**
   - Crossing the `512 MiB` multiplexer budget across `n = 5` runs exposed an un-settled batch promise on `{ kind: 'evicted' }` in `pool.ts`; and `n = 1` LAN smoke caught `registerPeer()` caching pre-`HELLO` `cores = 2` before `client.connect()` resolved. Both were fixed and covered before Gate 1/2 sign-off.

---

### 6.3 High-Leverage Next-Step Prototypes (Ranked by Expected ROI)

> [!TIP]
> Because `opRough` is now `68%–84%` of total runtime on deep 3D parts (`JOIN_29+30` and `JOIN_04+05`), **Prototype 1 alone can cut remaining end-to-end 3-op wall time nearly in half (`8.89 s → ~4.3 s` on `JOIN_29+30`, `4.52 s → ~1.7 s` on `JOIN_04+05`)**.

1. **Compile Genuine Upstream Angus Johnson `Clipper2` (C++17 → WASM) + Parallelize Per-Level Pocket Offsetting (`opRough` `3.8–6.0 s → ~0.9–1.5 s`):**
   - Do **not** write custom C Vatti code; vendor unaltered upstream `Clipper2` (`clipper.engine.cpp` + `clipper.offset.cpp`) compiled with `clang++ --target=wasm32 -O3 -msimd128` behind PureCutCNC's `curveChordEvidence` parity suite.
   - Once `sliceMeshAtLevelsBatch` computes all `L` Z-level model sections in one `< 25 ms` WASM sweep, decouple per-level pocket offset trees (`level 0..L-1`) onto `ComputePool` (`surface:rough-level-clear`) so both local 6-worker and Stream 05 LAN 12-worker daemons parallelize `opRough`.
2. **Eliminate the `750,000`-Object JS `SliceTriangle[]` Heap Allocation on Cold STL Import (`~350 ms` Cold Savings + `-140 MB` V8 Heap):**
   - On Cold runs (`ONLAY_01` Cold `1,131 ms` vs Warm `407 ms`), `buildMeshSliceIndex` still allocates `750,000` JS `{ p0, p1, p2, minZ, maxZ }` objects and `exactMeshBufferFingerprint` hashes `18 MB` in JS. Moving SIMD FNV-1a/xxHash64 fingerprinting and Z-slab undercut clipping (`modelSlabUndercutPaths`) onto the existing WASM `MeshSimdHandle` SoA buffer removes every per-triangle JS object allocation on Cold import.
3. **Batch Inter-Island `liftedLink` Clearance Queries on `100k+`-Move Rest Toolpaths (`JOIN_29+30` `restFinish` `2.45 s → ~1.1 s`):**
   - Collect candidate inter-island and inter-pass rapid/lift chords across the `97` rest islands on `JOIN_29+30`, filter with vectorized `segmentClearsPyramid`, and evaluate surviving exact drops in one batched `support.tipZBatch` call rather than serial per-link probes.
4. **`MessageChannel` Fast-Poll Before Timer Backoff on WebGL2 PBO Readback (`JOIN_29+30` Readback `49.4 ms → ~38 ms`):**
   - Replacing `requestAnimationFrame` with `1 → 2 → 4 ms` `setTimeout` fence polling made GPU readback 100% safe in backgrounded tabs, but browser timer clamping adds `~8 ms` across multi-pass `144k`-move readbacks (`JOIN_29+30`: `40.6 ms` in `wave5` → `49.4 ms` in `04`, while single-pass `1200x1200` `ONLAY_10` dropped `48.2 → 37.5 ms`). Polling twice via `MessageChannel` (`~0.05 ms` macrotask, still background-tab safe) before falling back to `1 → 2 → 4 ms` timers recovers that latency cleanly.
5. **Background Pre-Upload of `PUT_BLOB` on STL Import + Binary TypedArray `ComputeResult` Framing for Stream 05 LAN:**
   - Start `HAVE_BLOB` / `PUT_BLOB` synchronization as soon as an STL is imported into the store (while the user configures CAM operations) so the very first toolpath generation already runs at Warm `HAVE_BLOB` speed, and pack `ToolpathMove[]` / `Float32Array` kernel outputs into flat binary frames to cut loopback/LAN serialization overhead by `~3x–5x`.
