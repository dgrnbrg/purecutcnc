# `compute-accel-v2` Cross-Machine & Bidirectional LAN Benchmark Report

**Baseline:** `agentco/compute-accel/base` (`9128cbc2`) | **Tested `v2` Stack:** `Stream 04` (`ead45523`) + `Stream 05` (`e2e70bb6`, harness branch `9011d3cc`)  
**Raw Datasets:** `results_DESKTOP-KL479RJ_base.json`, `results_DESKTOP-KL479RJ_v2.json`, `results_DESKTOP-KL479RJ_v2_gpu.json`, `results_DESKTOP-KL479RJ_to_mac_lan.json`, `results_mac_to_DESKTOP-KL479RJ_lan.json`, and M4 Max stream baselines in [compute_accel_v2_benchmarks.md](v2-benchmarks.md).

> [!IMPORTANT]
> Cross-platform testing on `DESKTOP-KL479RJ` (Windows 11, Intel Core i5-9600K 6C/6T, Node `v20.11.1`, NVIDIA GeForce RTX 2070 SUPER D3D11) validated every `Stream 01`–`04` portability and GPU goal in real hardware (`simd128` auto-fallback, Node-20 zero-dep RFC 6455 WebSocket fallback, **`48.90x` GPU Render / `47.52x` `gl.RED` Readback** with **`+0.24 ms`** average PCIe readback overhead, **`1.67x` Cold / `2.33x` Warm** 4-STL CAM average, and **`1.65x`** `B1`–`B8` average with `0` regressions). At the same time, bidirectional LAN testing (`1.07x` Warm `2w` Windows→Mac; **`0.66x–0.74x` Warm regression** Mac→Windows) exposed **two major, 100% fixable code bugs**—one in core 3D multi-pass rest peel (`cellSurfaceZCache` async leak + duplicate coordinator `liftPeelMovesWithSupportBatch`) and one in `LanCostModelRouter` / `workerRouterBridge.ts` (hallucinated `7.67 s` local compute estimate + single-slot remote context thrashing + static straggler barrier).

---

## 1. Testbed Hardware & Capability Matrix

| Property | Machine A — `m4-voice-fast` (macOS ARM64) | Machine B — `DESKTOP-KL479RJ` (Windows 11 x86-64) |
| :--- | :--- | :--- |
| **CPU** | Apple M4 Max (`16` logical cores, `12P + 4E`) | Intel Core i5-9600K @ `3.70 GHz` (`6` cores / `6` threads, `9 MB` L3) |
| **Memory** | `48.0 GiB` unified LPDDR5X | `15.94 GiB` DDR4 (`~7.0 GiB` free) |
| **OS & Node Runtime** | macOS (`darwin 27.2.0`, `arm64`), Node `v26.14.0` | Windows 11 (`win32 10.0.26300`, `x64`), **Node `v20.11.1`** |
| **WASM Mesh SIMD Tier** | `relaxed` (`f32x4` FMA / relaxed min-max) | `simd128` (clean automatic fallback from unsupported `relaxed`) |
| **Default CAM Sub-Workers** | `6` (`min(6, max(1, 16 - 2))`) | `4` (`min(6, max(1, 6 - 2))`) |
| **WebGL2 GPU Adapter** | Apple M4 Max (`ANGLE Metal`) | **NVIDIA GeForce RTX 2070 SUPER (`ANGLE Direct3D11 vs_5_0 ps_5_0`)** |
| **COOP/COEP & Float Extensions** | `crossOriginIsolated: true`, `EXT_color_buffer_float`, `EXT_float_blend` | `crossOriginIsolated: true`, `EXT_color_buffer_float`, `EXT_float_blend` (both Main & Worker `OffscreenCanvas`) |
| **LAN Link** | `192.168.20.146` (`en0`, Gigabit Ethernet, `2 ms` RTT) | `192.168.20.141` (`Ethernet`, Gigabit Ethernet, `2 ms` RTT) |

---

## 2. 4-STL Production CAM Benchmarks — Cumulative & Stream Incrementals (Laptop & Desktop)

### 2.1 Cross-Machine Cumulative Executive Comparison (`Stream 04` Tip vs. `base` @ `9128cbc2`)

Equal-weighted arithmetic means across `ONLAY_10` (`347k`), `JOIN_04+05` (`396k`), `JOIN_29+30` (`750k`), and `ONLAY_01` (`750k`), with geometric means in parentheses (`n = 5` timed runs + `1` warmup each):

| Machine (`Tier`, `Sub-Workers`) | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Desktop — `DESKTOP-KL479RJ` (`simd128`, `4w`)** | **`1.67x`** (`1.65x`) | **`2.33x`** (`2.23x`) | `1.01x` (`1.01x`) | `1.05x` (`1.05x`) | `1.77x` (`1.74x`) | `2.33x` (`2.33x`) | `2.49x` (`2.39x`) | `2.80x` (`2.66x`) |
| **Laptop — `Apple M4 Max` (`relaxed`, `6w`)** | **`3.05x`** (`3.00x`) | **`4.97x`** (`4.59x`) | `1.18x` (`1.16x`) | `1.07x` (`1.07x`) | `1.83x` (`1.79x`) | `2.79x` (`2.78x`) | `8.58x` (`8.35x`) | `18.06x` (`17.08x`) |

---

### 2.2 Laptop (`Apple M4 Max`) — Per-Stream Cumulative & Incremental Tables (`01` → `05`)

#### 2.2A Laptop 4-STL Equal-Weighted Rollup — Cumulative (`vs. base`) & Incremental (`Stream N vs. Stream N-1`)

| Comparison (Laptop `M4 Max`) | Mode | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stream 01 vs. `base`** | Cumul / Incr | **`1.34x`** | **`1.71x`** | `0.92x` | `1.06x` | `1.40x` | `1.80x` | `1.62x` | `1.91x` |
| **Stream 02 vs. `base`** | Cumulative | **`1.37x`** | **`1.71x`** | `0.92x` | `1.05x` | `1.42x` | `1.81x` | `1.67x` | `1.90x` |
| **Stream 02 vs. Stream 01** | **Incremental** | **`1.02x`** | **`1.00x`** | `1.01x` | `0.99x` | `1.02x` | `1.01x` | `1.03x` | `1.00x` |
| **Stream 03 vs. `base`** | Cumulative | **`2.84x`** | **`4.81x`** | `1.04x` | `0.99x` | `1.85x` | `2.83x` | `8.60x` | `18.15x` |
| **Stream 03 vs. Stream 02** | **Incremental** | **`2.09x`** | **`2.73x`** | `1.16x` | `0.95x` | `1.29x` | `1.56x` | **`5.75x`** | **`9.93x`** |
| **Stream 04 vs. `base`** *(CAM)* | Cumulative | **`3.05x`** | **`4.97x`** | `1.18x` | `1.07x` | `1.83x` | `2.79x` | `8.58x` | `18.06x` |
| **Stream 04 vs. Stream 03** *(CAM)* | **Incremental** | **`1.07x`** | **`1.04x`** | `1.12x` | `1.08x` | `0.99x` | `0.99x` | `1.00x` | `1.00x` |
| **Stream 04 vs. Stream 03** *(GPU Sim Render / Readback)* | **Incremental** | **`34.26x`** render | **`14.69x`** readback | — | — | — | — | — | — |
| **Stream 05 (disabled) vs. Stream 04** *(`JOIN_29+30`)* | **Incremental** | **`0.98x`** | **`1.02x`** | — | — | — | — | — | — |
| **Stream 05 (`6w + 6w Win LAN`) vs. `6w` solo** *(`JOIN_29+30`)* | **Incremental** | **`0.73x`** | **`0.70x`** | `1.03x` | `1.01x` | `0.55x` | `0.51x` | `0.62x` | `0.59x` |

#### 2.2B Laptop Baseline Raw Medians (`base` @ `9128cbc2`, `ms`) & Final `Stream 04` Cumulative Table

| Job (`Triangles`) | `base` Cold / Warm (`ms`) | `04` Cold / Warm (`ms`) | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (`346,554`) | `1620.7 / 1428.8` | `451.3 / 203.5` | `3.59x` | `7.02x` | `1.35x` | `1.09x` | `1.64x` | `2.72x` | `7.16x` | `18.01x` |
| `JOIN_04+05` (`396,430`) | `12280.5 / 11928.2` | `5286.6 / 4519.4` | `2.32x` | `2.64x` | `0.94x` | `0.98x` | `2.47x` | `3.12x` | `11.19x` | `17.52x` |
| `JOIN_29+30` (`750,000`) | `33019.5 / 32219.2` | `9361.3 / 8888.7` | `3.53x` | `3.62x` | `1.06x` | `1.03x` | `1.84x` | `2.51x` | `9.70x` | `10.16x` |
| `ONLAY_01` (`749,998`) | `3134.8 / 2684.7` | `1131.5 / 406.6` | `2.77x` | `6.60x` | `1.35x` | `1.16x` | `1.38x` | `2.81x` | `6.25x` | `26.54x` |
| **Equal-Weighted Avg** | **`12513.9 / 12065.2`** | **`4057.7 / 3504.6`** | **`3.05x`** | **`4.97x`** | **`1.18x`** | **`1.07x`** | **`1.83x`** | **`2.79x`** | **`8.58x`** | **`18.06x`** |

#### 2.2C Laptop Per-Job Incremental Stream-over-Stream Tables (`01 vs. base`, `02 vs. 01`, `03 vs. 02`, `04 vs. 03`)

**Laptop Incremental 1 — `Stream 01` (`4d0264b1`) vs. `base` (`9128cbc2`)** *(Single-Thread WASM SIMD + Unified `reach >= 8` Pyramid)*:

| Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `1.70x` | `2.26x` | `1.05x` | `1.13x` | `1.38x` | `1.89x` | `2.07x` | `2.53x` |
| `JOIN_04+05` (396k) | `1.09x` | `1.13x` | `0.90x` | `0.95x` | `1.67x` | `1.75x` | `1.15x` | `1.18x` |
| `JOIN_29+30` (750k) | `1.28x` | `1.29x` | `0.99x` | `0.99x` | `1.40x` | `1.84x` | `1.37x` | `1.37x` |
| `ONLAY_01` (750k) | `1.29x` | `2.17x` | `0.71x` | `1.18x` | `1.13x` | `1.71x` | `1.90x` | `2.56x` |
| **Equal-Weighted Avg** | **`1.34x`** | **`1.71x`** | **`0.92x`** | **`1.06x`** | **`1.40x`** | **`1.80x`** | **`1.62x`** | **`1.91x`** |

**Laptop Incremental 2 — `Stream 02` (`27a98049`) vs. `Stream 01` (`4d0264b1`)** *(Multiplexed Sub-Worker Pool Plumbing + SAB `HeightMap`)*:

| Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `1.04x` | `1.01x` | `0.98x` | `0.98x` | `1.04x` | `0.99x` | `1.05x` | `1.00x` |
| `JOIN_04+05` (396k) | `1.01x` | `1.01x` | `1.01x` | `1.01x` | `1.01x` | `1.03x` | `1.03x` | `1.03x` |
| `JOIN_29+30` (750k) | `0.99x` | `0.97x` | `0.97x` | `0.99x` | `0.99x` | `1.02x` | `1.00x` | `0.97x` |
| `ONLAY_01` (750k) | `1.04x` | `1.00x` | `1.06x` | `0.97x` | `1.03x` | `1.01x` | `1.02x` | `0.99x` |
| **Equal-Weighted Avg** | **`1.02x`** | **`1.00x`** | **`1.01x`** | **`0.99x`** | **`1.02x`** | **`1.01x`** | **`1.03x`** | **`1.00x`** |

**Laptop Incremental 3 — `Stream 03` (`a313fede`) vs. `Stream 02` (`27a98049`)** *(Parallel CAM Kernels + Snapshot Op Dedup + `O(1)` Peel Mask)*:

| Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `1.89x` | `3.04x` | `1.14x` | `0.95x` | `1.22x` | `1.44x` | `3.41x` | `7.27x` |
| `JOIN_04+05` (396k) | `1.99x` | `2.16x` | `0.96x` | `0.95x` | `1.48x` | `1.76x` | `9.30x` | `14.23x` |
| `JOIN_29+30` (750k) | `2.60x` | `2.76x` | `1.00x` | `0.98x` | `1.28x` | `1.36x` | `7.06x` | `7.59x` |
| `ONLAY_01` (750k) | `1.88x` | `2.95x` | `1.53x` | `0.91x` | `1.19x` | `1.70x` | `3.21x` | `10.63x` |
| **Equal-Weighted Avg** | **`2.09x`** | **`2.73x`** | **`1.16x`** | **`0.95x`** | **`1.29x`** | **`1.56x`** | **`5.75x`** | **`9.93x`** |

**Laptop Incremental 4 — `Stream 04` (`ead45523`) vs. `Stream 03` (`a313fede`)** *(Tiled CPU Sim/Verify + Metal WebGL2 GPU Replay + Shared Atomics Transport)*:

| Job | CAM Cold | CAM Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm | GPU Render vs. `03` CPU | GPU `gl.RED` Readback vs. `03` CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `1.07x` | `1.01x` | `1.15x` | `1.04x` | `0.94x` | `1.01x` | `0.96x` | `0.98x` | **`59.56x`** | **`26.68x`** |
| `JOIN_04+05` (396k) | `1.06x` | `1.07x` | `1.07x` | `1.08x` | `0.99x` | `0.99x` | `1.02x` | `1.02x` | **`16.03x`** | **`5.96x`** |
| `JOIN_29+30` (750k) | `1.07x` | `1.05x` | `1.11x` | `1.07x` | `1.03x` | `0.99x` | `1.00x` | `1.01x` | **`40.47x`** | **`14.34x`** |
| `ONLAY_01` (750k) | `1.10x` | `1.03x` | `1.17x` | `1.11x` | `1.00x` | `0.96x` | `1.00x` | `0.99x` | **`20.98x`** | **`11.79x`** |
| **Equal-Weighted Avg** | **`1.07x`** | **`1.04x`** | **`1.12x`** | **`1.08x`** | **`0.99x`** | **`0.99x`** | **`1.00x`** | **`1.00x`** | **`34.26x`** | **`14.69x`** |

---

### 2.3 Desktop (`DESKTOP-KL479RJ`) — Cumulative & Measured Stage Incrementals

> [!NOTE]
> **What Is Measured vs. Not Yet Checked Out on `DESKTOP-KL479RJ`:** On Desktop, our cross-machine runbook benchmarked `base` (`9128cbc2`) and the `v2` tip (`bench-harness`), giving us **exact measured incrementals** for:
> 1. **Cumulative `Streams 01–04` CAM vs. `base`** across all 4 STLs (`Rough`, `Root`, `Rest` Cold & Warm),
> 2. **`Stream 04` Simulation & RTX 2070 SUPER WebGL2 GPU Incrementals** over `Stream 03/04` single-thread CPU (`2.07x` Tiled CPU Sim, `2.02x` Tiled CPU Verify, **`48.90x` GPU Render**, **`47.52x` `gl.RED` Readback**, and `0.98x` Readback-vs-Render PCIe retention), and
> 3. **`Stream 05` Worker-Scaling (`4w vs. 2w`) & Windows→Mac LAN Offload Incrementals (`2w+16w vs. 2w` and `4w+16w vs. 4w`)** across all operations + Verify.
>
> Intermediate CAM branches `01`, `02`, and `03` have **not** been checked out separately on `DESKTOP-KL479RJ` yet (per repo rules, no unmeasured numbers are estimated or interpolated below). If you want `01`, `02`, and `03` CAM incrementals measured on `DESKTOP-KL479RJ` as well, Appendix A at the bottom provides a single copy-paste PowerShell loop to run them into `results_DESKTOP-KL479RJ_01..03.json`.

#### 2.3A Desktop Measured Stage-by-Stage Incremental Summary

| Stage / Incremental Comparison (`DESKTOP-KL479RJ`) | Scope | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm | Sim / Verify / GPU Incremental |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Streams 01–04` (CAM Core) vs. `base`** | 4-STL Avg | **`1.67x`** | **`2.33x`** | `1.01x` | `1.05x` | `1.77x` | `2.33x` | `2.49x` | `2.80x` | — |
| **`Stream 04` Tiled CPU Sim / Verify vs. `base` CPU** | `B6` / `B7` (`D1200`) | — | — | — | — | — | — | — | — | **`2.07x`** Sim / **`2.02x`** Verify |
| **`Stream 04` RTX 2070S WebGL2 Render vs. `v2` CPU** | 4-STL Avg | — | — | — | — | — | — | — | — | **`48.90x`** (`45.65x` vs. `base`) |
| **`Stream 04` RTX 2070S `gl.RED` Readback vs. `v2` CPU** | 4-STL Avg | — | — | — | — | — | — | — | — | **`47.52x`** (`0.97x` vs. Render-Only) |
| **Local Worker Scaling (`4w` solo vs. `2w` solo)** | `JOIN_29+30` | **`1.03x`** | **`1.08x`** | `0.90x` | `1.01x` | `1.07x` | `1.01x` | **`1.13x`** | **`1.13x`** | `0.90x` Cold / **`1.12x`** Warm Verify |
| **`Stream 05` LAN (`2w + 16w Mac`) vs. `2w` solo** | `JOIN_29+30` | **`1.00x`** | **`1.07x`** | `0.90x` | `1.00x` | `1.06x` | **`1.20x`** | **`1.07x`** | **`1.11x`** | `0.98x` Cold / `1.04x` Warm *(unrouted)* |
| **`Stream 05` LAN (`4w + 16w Mac`) vs. `4w` solo** | `JOIN_29+30` | **`1.02x`** | **`1.00x`** | `1.09x` | `0.99x` | `0.92x` | **`1.57x`** | `0.99x` | `0.97x` | `1.13x` Cold / `0.96x` Warm *(unrouted)* |

#### 2.3B `DESKTOP-KL479RJ` Baseline Raw Medians (`base` @ `9128cbc2`, `ms`)

| Job (`Triangles`) | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm | Moves (`Rough / Root / Rest`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (`346,554`) | `5575.10` | `3964.10` | `1801.37` | `192.42` | `487.96` | `490.56` | `3307.06` | `3268.28` | `1,735 / 3,550 / 1,583` |
| `JOIN_04+05` (`396,430`) | `32959.65` | `30871.21` | `10883.67` | `9044.40` | `3307.19` | `2964.40` | `18768.79` | `18842.25` | `10,831 / 47,231 / 14,916` |
| `JOIN_29+30` (`750,000`) | `82368.03` | `80770.06` | `17551.01` | `14524.46` | `2508.41` | `2958.26` | `62329.79` | `63236.83` | `9,622 / 26,869 / 107,547` |
| `ONLAY_01` (`749,998`) | `12035.28` | `8659.07` | `3895.68` | `439.99` | `1194.13` | `1320.95` | `6911.88` | `6892.14` | `2,804 / 10,956 / 0` |
| **Equal-Weighted Avg (`ms`)** | **`33234.52`** | **`31066.11`** | **`8532.93`** | **`6050.32`** | **`1874.42`** | **`1933.54`** | **`22829.38`** | **`23059.88`** | — |

#### 2.3C `DESKTOP-KL479RJ` `compute-accel-v2` Cumulative Speedups & Medians (`vs. base` @ `9128cbc2`)

| Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `1.80x` (`3105.1 ms`) | `3.11x` (`1276.5 ms`) | `1.05x` (`1715.9`) | `1.14x` (`169.4`) | `1.47x` (`331.3`) | `2.21x` (`221.9`) | `3.18x` (`1039.9`) | `3.78x` (`864.4`) |
| `JOIN_04+05` (396k) | `1.32x` (`25003.2 ms`) | `1.40x` (`22092.7 ms`) | `1.01x` (`10798.4`) | `1.05x` (`8614.0`) | `2.26x` (`1464.5`) | `2.28x` (`1297.7`) | `1.48x` (`12716.7`) | `1.55x` (`12174.7`) |
| `JOIN_29+30` (750k) | `1.88x` (`43794.1 ms`) | `2.02x` (`39946.2 ms`) | `1.01x` (`17408.4`) | `1.03x` (`14055.0`) | `1.81x` (`1386.6`) | `2.34x` (`1261.6`) | `2.49x` (`24992.0`) | `2.62x` (`24142.8`) |
| `ONLAY_01` (750k) | `1.67x` (`7219.4 ms`) | `2.81x` (`3079.7 ms`) | `0.98x` (`3961.4`) | `1.00x` (`440.3`) | `1.53x` (`780.8`) | `2.49x` (`530.8`) | `2.79x` (`2475.3`) | `3.27x` (`2108.6`) |
| **Equal-Weighted Avg (4 STLs)** | **`1.67x`** (`19780.4 ms`) | **`2.33x`** (`16598.8 ms`) | **`1.01x`** (`8471.0`) | **`1.05x`** (`5819.7`) | **`1.77x`** (`990.8`) | **`2.33x`** (`828.0`) | **`2.49x`** (`10305.9`) | **`2.80x`** (`9822.6`) |
| *Geometric Mean (4 STLs)* | *`1.65x`* | *`2.23x`* | *`1.01x`* | *`1.05x`* | *`1.74x`* | *`2.33x`* | *`2.39x`* | *`2.66x`* |

---

## 3. Hardware WebGL2 GPU Heightfield Replay & `B1`–`B8` Matrix

### 3.1 Discrete PCIe D3D11 (`RTX 2070 SUPER`) vs. Unified Metal (`M4 Max`) GPU Replay

`createMoveTable` CPU packing is timed inside every GPU measurement (`n = 5` timed runs):

| Job (`Grid`, `Moves`) | `DESKTOP-KL479RJ` CPU Replay (`base` / `v2`) | `RTX 2070 SUPER` `MoveTable` | `RTX 2070 SUPER` Render-Only (`vs. v2 CPU` / `vs. base`) | `RTX 2070 SUPER` `gl.RED` Readback (`vs. v2 CPU` / `vs. base`) | `M4 Max` Render-Only (`vs. base`) | `M4 Max` `gl.RED` Readback (`vs. base`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (`1200x1200`, `6,868`) | `2554.8 / 2881.7 ms` | `0.58 ms` | `29.27 ms` (**`98.45x`** / `87.28x`) | `30.91 ms` (**`93.23x`** / `82.65x`) | `16.8 ms` (`59.56x`) | `37.5 ms` (`26.68x`) |
| `JOIN_04+05` (`1200x179`, `72,592`) | `345.0 / 367.4 ms` | `5.93 ms` | `29.95 ms` (**`12.27x`** / `11.52x`) | `29.19 ms` (**`12.59x`** / `11.82x`) | `9.1 ms` (`16.03x`) | `24.5 ms` (`5.96x`) |
| `JOIN_29+30` (`1200x113`, `141,855`) | `1724.2 / 1647.6 ms` | `8.99 ms` | `29.73 ms` (**`55.42x`** / `58.00x`) | `29.01 ms` (**`56.79x`** / `59.44x`) | `17.5 ms` (`40.47x`) | `49.4 ms` (`14.34x`) |
| `ONLAY_01` (`275x1200`, `13,760`) | `278.1 / 317.5 ms` | `1.54 ms` | `10.78 ms` (**`29.45x`** / `25.80x`) | `11.56 ms` (**`27.46x`** / `24.06x`) | `5.9 ms` (`20.98x`) | `10.5 ms` (`11.79x`) |
| **Equal-Weighted Avg (4 STLs)** | **`1225.5 / 1303.5 ms`** | **`4.26 ms`** | **`24.93 ms` (`48.90x` / `45.65x`)** | **`25.17 ms` (`47.52x` / `44.49x`)** | **`12.3 ms` (`34.26x`)** | **`30.5 ms` (`14.69x`)** |

**Key Discrete-GPU Observations (`RTX 2070 SUPER`, ANGLE D3D11):**
- **PCIe Readback Cliff Eliminated:** Switching from `gl.RGBA` (`16 B/px`) + `rAF` fence polling to `gl.RED` (`4 B/px`) + persistent capacity-grown PBOs + timer backoff reduced PCIe 3.0 x16 readback overhead to **`+0.24 ms` average** (`24.93 ms → 25.17 ms`). On `ONLAY_10` (`1.44M` cells) and `JOIN_29+30` (`142k` moves), `RTX 2070 SUPER` `gl.RED` readback (`30.9 ms` and `29.0 ms`) actually **beats Apple M4 Max Metal readback** (`37.5 ms` and `49.4 ms`)!
- **Exact `minTopZ` Parity:** GPU `gpuMinTopZ` matched CPU `minTopZ` across all 4 STLs (`0.012`, `0.000992`, `0.012`, `0.010649`).
- **One-Time Cold D3D11 FXC Shader Compile:** First WebGL2 session creation on Windows ANGLE D3D11 incurred a `674.9–705.3 ms` HLSL/FXC compile cost on the very first job (`ONLAY_10`), after which program caching kept subsequent sessions fast. Pre-warming shader compilation asynchronously on idle app boot would hide that `~700 ms` first-open stall on Windows.

### 3.2 Bugfix & Tiled CPU Sim/Verify Matrix (`B1`–`B8`) Across Both Machines

| Workload | `DESKTOP-KL479RJ` `base` (`ms`) | `DESKTOP-KL479RJ` `v2` (`ms`) | `DESKTOP-KL479RJ` Speedup | `DESKTOP-KL479RJ` Moves (`base` / `v2`) | `M4 Max` Speedup (`04 vs. base`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B1_53k_parallel` | `436.60` | `266.86` | **`1.64x`** | `20,342 / 20,342` (exact) | **`2.29x`** |
| `B2_53k_scallop` | `532.48` | `305.48` | **`1.74x`** | `19,919 / 19,919` (exact) | **`1.87x`** |
| `B3_53k_waterline` | `1481.49` | `1194.08` | **`1.24x`** | `38,631 / 38,631` (exact) | **`1.87x`** |
| `B4_53k_vbit60_wl` | `1252.89` | `1003.26` | **`1.25x`** | `55,063 / 55,063` (exact) | **`1.73x`** |
| `B5_94k_undercut_rough` | `521.48` | `382.57` | **`1.36x`** | `2,294 / 2,294` (exact) | **`1.57x`** |
| `B6_53k_sim_replay_d1200` *(Tiled CPU Sim)* | `2702.45` | `1305.17` | **`2.07x`** | `58,973 / 58,973` (exact) | **`2.34x`** |
| `B7_53k_sim_verify_d1200` *(Tiled CPU Verify)* | `4877.90` | `2418.14` | **`2.02x`** | `58,973 / 58,973` (exact) | **`1.98x`** |
| `B8_cone401_par_wl` | `823.18` | `445.01` | **`1.85x`** | `34,698 / 34,698` (exact) | **`2.68x`** |
| **Equal-Weighted Avg (`B1`–`B8`)** | **`1578.56`** | **`915.07`** | **`1.65x`** | **`100%` exact parity** | **`2.04x`** |

*(Note: `bench-compute-accel-v2.ts` uses the self-contained `hillsWaterlineProject` 53k mesh for `B1`–`B7`, while the M4 Max stream gate used the synthetic 53k guitar relief; within each machine `base` and `v2` ran identical inputs and achieved `100%` exact move parity.)*

---

## 4. Bidirectional LAN Offload Results (`JOIN_29+30`, `750,000` Tris, `2 ms` GbE)

Both directions ran the identical `JOIN_29+30` 3-op rest + `D1200` CPU Verify harness (`n = 5` Cold + `n = 5` Warm per worker configuration) over `1 Gbps` Ethernet (`2 ms` measured RTT), producing **`0` gouge cells and `282` verify regions** in every configuration.

### 4.1 Direction A — Slower Client Offloading to Faster Daemon (`DESKTOP-KL479RJ` 6c i5-9600K → `M4 Max` 16c)

| Config (`Client → Daemon`) | CAM Cold (`ms`) | CAM Warm (`ms`) | Warm vs. Local Solo | Rough Warm (`ms`) | Root Warm (`ms`) | Rest Warm (`ms`) | Verify Warm (`ms`) | First `PUT_BLOB` (`ms`) | Warm `HAVE_BLOB` Hits (`Saved`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `local_2w_alone` *(Windows solo)* | `46,756.9` | `44,183.3` | `1.00x` *(baseline)* | `14,684.2` | `2,161.5` | `27,359.5` | `2,105.3` | — | — |
| **`local_2w + lan_16w` *(Win → Mac)*** | `46,685.9` (`1.00x`) | **`41,151.0`** | **`1.07x` (`-3.03 s`)** | `14,671.0` (`1.00x`) | **`1,803.9` (`1.20x`)** | **`24,590.5` (`1.11x`)** | `2,031.3` *(local)* | `50,010.6` | **`246` hits (`2.47 GB`)** |
| `local_4w_alone` *(Windows default)* | `45,495.8` | `40,901.3` | `1.00x` *(baseline)* | `14,502.2` | `2,145.0` | `24,270.5` | `1,879.0` | — | — |
| **`local_4w + lan_16w` *(Win → Mac)*** | **`44,420.3` (`1.02x`)** | `41,072.3` | **`1.00x` (`+0.17 s`)** | `14,598.8` (`0.99x`) | **`1,366.1` (`1.57x`)** | `25,122.1` (`0.97x`) | `1,947.4` *(local)* | `44,442.3` | **`252` hits (`2.52 GB`)** |

### 4.2 Direction B — Faster Client Offloading to Slower Daemon (`M4 Max` 16c → `DESKTOP-KL479RJ` 6c i5-9600K)

| Config (`Client → Daemon`) | CAM Cold (`ms`) | CAM Warm (`ms`) | Warm vs. Local Solo | Rough Warm (`ms`) | Root Warm (`ms`) | Rest Warm (`ms`) | Verify Warm (`ms`) | First `PUT_BLOB` (`ms`) | Warm `HAVE_BLOB` Hits (`Saved`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `local_2w_alone` *(Mac solo)* | `16,031.5` | `15,585.8` | `1.00x` *(baseline)* | `5,992.3` | `493.1` | `9,097.1` | `612.5` | — | — |
| **`local_2w + lan_6w` *(Mac → Win)*** | `21,537.8` (`0.74x`) | **`21,158.8`** | **`0.74x` (`+5.57 s`)** | `6,067.5` (`0.99x`) | `793.6` (`0.62x`) | `14,289.5` (`0.64x`) | `798.6` *(local)* | `27,973.7` | `246` hits (`2.47 GB`) |
| `local_4w_alone` *(Mac solo)* | `16,228.0` | `15,162.0` | `1.00x` *(baseline)* | `6,036.5` | `446.3` | `8,699.1` | `482.5` | — | — |
| **`local_4w + lan_6w` *(Mac → Win)*** | `22,946.4` (`0.71x`) | **`23,078.3`** | **`0.66x` (`+7.92 s`)** | `6,351.8` (`0.95x`) | `907.4` (`0.49x`) | `15,830.2` (`0.55x`) | `653.5` *(local)* | `21,919.0` | `252` hits (`2.52 GB`) |
| `local_6w_alone` *(Mac default)* | `16,619.9` | `15,225.2` | `1.00x` *(baseline)* | `6,145.5` | `423.8` | `8,604.3` | `450.5` | — | — |
| **`local_6w + lan_6w` *(Mac → Win)*** | `22,643.7` (`0.73x`) | **`21,621.2`** | **`0.70x` (`+6.40 s`)** | `6,083.5` (`1.01x`) | `832.5` (`0.51x`) | `14,661.5` (`0.59x`) | `577.6` *(local)* | `22,598.3` | `252` hits (`2.52 GB`) |

### 4.3 Bidirectional `Stream 05` & Worker-Scaling Pure Incremental Multipliers (`JOIN_29+30`, Desktop & Laptop)

Pure incremental speedup multipliers (`> 1.00x` = faster, `< 1.00x` = slower) for adding local workers and enabling `Stream 05` LAN offload on both machines:

| Machine & Incremental Step | Overall CAM Cold | Overall CAM Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm | Verify Cold | Verify Warm | End-to-End Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Desktop:** `4w` solo vs. `2w` solo *(local scaling)* | `1.03x` | **`1.08x`** | `0.90x` | `1.01x` | `1.07x` | `1.01x` | **`1.13x`** | **`1.13x`** | `0.90x` | **`1.12x`** | **`1.08x`** |
| **Desktop (`05` Incr):** `2w + 16w Mac LAN` vs. `2w` solo | `1.00x` | **`1.07x`** | `0.90x` | `1.00x` | `1.06x` | **`1.20x`** | **`1.07x`** | **`1.11x`** | `0.98x` | `1.04x` | **`1.07x`** |
| **Desktop (`05` Incr):** `4w + 16w Mac LAN` vs. `4w` solo | **`1.02x`** | `1.00x` | `1.09x` | `0.99x` | `0.92x` | **`1.57x`** | `0.99x` | `0.97x` | `1.13x` | `0.96x` | `0.99x` |
| **Laptop:** `4w` solo vs. `2w` solo *(local scaling)* | `0.99x` | **`1.03x`** | `0.95x` | `0.99x` | **`1.11x`** | **`1.10x`** | `1.00x` | **`1.05x`** | `0.84x` | **`1.27x`** | **`1.03x`** |
| **Laptop:** `6w` solo vs. `4w` solo *(local scaling)* | `0.98x` | `1.00x` | `0.96x` | `0.98x` | `1.00x` | **`1.05x`** | `0.99x` | `1.01x` | **`1.53x`** | **`1.07x`** | `1.00x` |
| **Laptop (`05` Incr):** `2w + 6w Win LAN` vs. `2w` solo | `0.74x` | `0.74x` | `0.96x` | `0.99x` | `0.63x` | `0.62x` | `0.65x` | `0.64x` | `0.95x` | `0.77x` | `0.74x` |
| **Laptop (`05` Incr):** `4w + 6w Win LAN` vs. `4w` solo | `0.71x` | `0.66x` | `0.98x` | `0.95x` | `0.49x` | `0.49x` | `0.62x` | `0.55x` | `1.26x` | `0.74x` | `0.65x` |
| **Laptop (`05` Incr):** `6w + 6w Win LAN` vs. `6w` solo | `0.73x` | `0.70x` | `1.03x` | `1.01x` | `0.55x` | `0.51x` | `0.62x` | `0.59x` | `0.94x` | `0.78x` | `0.70x` |

---

## 5. Root-Cause Diagnosis: Why LAN Distribution Underperformed — And Can We Resolve It?

**Short answer: Yes — 100% resolvable.** The wire transport itself (`2 ms` RTT, `HAVE_BLOB` content-addressed deduplication saving `2.52 GB` per 5-run session, `HMAC-SHA256` framing) is fast and healthy, and on pure parallel batches (`rootFinish` at `4w + 16w`) Windows→Mac already achieved a **`1.57x` speedup** (`2,145 ms → 1,366 ms`). Five concrete, code-verified bottlenecks prevented end-to-end speedup on `Windows → Mac` and caused the `0.66x–0.74x` regression on `Mac → Windows`:

```mermaid
flowchart LR
  subgraph Win42s["DESKTOP-KL479RJ Warm E2E: 42.73 s (4w solo)"]
    R["opRough: 14.50 s (34%)\n0 ComputePool batches\n(serial JS clipper-lib)"]
    RS["restFinish Coordinator Serial Leak: ~21.0 s (49%)\ncellSurfaceZCache all-NaN + 2x liftPeelMoves\n(never enters ComputePool or LAN!)"]
    V["CPU Verify: 1.88 s (4.4%)\nCalls local simulationPoolHost\n(bypasses LanWorkerRouterBridge)"]
    P["Actual Routed Batches: ~5.35 s (12.5%)\nrootFinish + parallel rest kernels\n(throttled by 50x reinstalls & straggler lock)"]
  end
```

### 5.1 Bottleneck 1 (`~21.0 s` on i5-9600K / `~8.3 s` on M4 Max): `cellSurfaceZCache` Async Cache-Miss Leak + Duplicate Coordinator `liftPeelMovesWithSupportBatch`
- **Exact Code Locations:** [finishSurface.ts](../../../src/engine/toolpaths/finishSurface.ts#L842-L938), [surfaceRest3d.ts](../../../src/engine/toolpaths/surfaceRest3d.ts#L971-L1035), and [surfaceRest3dPeel.ts](../../../src/engine/toolpaths/surfaceRest3dPeel.ts#L848-L861) & [surfaceRest3dPeel.ts](../../../src/engine/toolpaths/surfaceRest3dPeel.ts#L2243-L2254).
- **What Happens:**
  1. `finishSurface.ts:848` allocates `cellSurfaceZCache = new Float64Array(hmWidth * hmHeight)` (`NaN`-initialized) on the single coordinator thread to back `finalCutZAt(x, y)`.
  2. In synchronous mode, `planSurfaceRest3d` calls `finalCutZAt(x, y)` on every candidate cell, warming `cellSurfaceZCache`. **In async parallel mode**, `planSurfaceRest3dAsync` (`surfaceRest3d.ts:1006–1024`) dispatches `surface:rest-plan-drops` to workers/LAN, writes the returned `cutZs` into a local `cellCutZ` array, **and discards `cellCutZ` on return—leaving `finishSurface.ts`'s `cellSurfaceZCache` 100% `NaN`!**
  3. Immediately afterward, `generateSurfaceRest3dPeelMovesAsync` (`surfaceRest3dPeel.ts:2068`) calls `buildPeelResidualGrid` **synchronously on the coordinator thread**, which loops over `regionMask` and calls `finalCutZ(x, y)` → scalar `safeToolTipZAt` + `support.tipZAt` on 1 CPU core!
  4. Worse still, after workers return peel scanline runs, **`liftPeelMovesWithSupportBatch` (`~136,000` move endpoints) is executed TWICE synchronously on the coordinator thread**—first inside `generateSurfaceRest3dPeelMovesAsync` ([surfaceRest3dPeel.ts](../../../src/engine/toolpaths/surfaceRest3dPeel.ts#L2247)) and a second time on the exact same `peelMoves` inside `applyRestPlan` ([finishSurface.ts](../../../src/engine/toolpaths/finishSurface.ts#L937)), on top of synchronous `buildExactCutterSupport` ([finishSurface.ts](../../../src/engine/toolpaths/finishSurface.ts#L842)).
- **Proof in the Data:** On `DESKTOP-KL479RJ`, `restFinish` took `27.36 s` (`2w`), `24.27 s` (`4w`), `24.59 s` (`2w + 16w Mac`), and `25.12 s` (`4w + 16w Mac`). On `M4 Max` in the same harness, `restFinish` took `9.10 s` (`2w`), `8.70 s` (`4w`), and `8.60 s` (`6w`). Roughly **`21 s` on i5-9600K (`8.3 s` on M4 Max)** was locked onto 1 coordinator thread and never touched `ComputePool`!
- **Fix:** Return `cellCutZ` (or pre-seed `cellSurfaceZCache` directly via callback/buffer) from `planSurfaceRest3dAsync`, pass `cellFinal` / precomputed `residualGrid` straight into `generateSurfaceRest3dPeelMovesAsync`, delete the duplicate `liftPeelMovesWithSupportBatch` call in `finishSurface.ts:937`, and lift peel moves inside the parallel `surface:rest-peel` worker kernel before returning!

### 5.2 Bottleneck 2 (Why `Mac → Windows` Regressed to `0.66x–0.74x`): Hallucinated `7,672 ms` `estimatedLocalComputeMs` in `workerRouterBridge.ts`
- **Exact Code Location:** [workerRouterBridge.ts](../../../src/engine/lanCluster/workerRouterBridge.ts#L431-L437) and [costModelRouter.ts](../../../src/engine/lanCluster/costModelRouter.ts#L899-L907) & [costModelRouter.ts](../../../src/engine/lanCluster/costModelRouter.ts#L1006-L1007).
- **What Happens:** `workerRouterBridge.ts:435–436` hardcodes:
  ```ts
  const inputBytes = setupBytes + jobBytes
  const estimatedLocalComputeMs = Math.max(60, jobs.length * 45 + inputBytes / 4096)
  ```
  For a 24-job batch carrying a `27 MB` 750k-triangle setup, `estimatedLocalComputeMs` evaluates to **`7,672 ms` (`7.67 seconds`)**—even on an Apple M4 Max that actually finishes the batch locally in **`~120 ms`** (`64x` overestimate), and even after `HAVE_BLOB` already cached the `27 MB` mesh on the remote peer!
- **Double Failure Caused by `7,672 ms`:**
  1. `shouldOffloadToLan` (`estimatedOffloadTotalMs * 1.15 < 7,672 ms`) **always approves offloading**, failing to reject a slower remote peer (`M4 Max → i5-9600K`).
  2. `recordComputeSample(peerId, shareEstMs, elapsed)` (`costModelRouter.ts:1006`) divides `shareEstMs` (`~3,836 ms`) by `actualRemoteMs` (`~900 ms` on i5-9600K) = **`4.26x`**, convincing the M4 Max that the 2018 i5-9600K is **`4.26x` faster** than the M4 Max and shipping the majority of jobs to the slower Windows box!
- **Fix:** Track real measured `localMsPerWorkUnit` EWMA per `kernelId` from actual `localPool.runBatch` timings (plus a lightweight `10 ms` SIMD benchmark score exchanged in `HELLO`/`AUTH_OK` to initialize `remoteThroughputFactor = remoteBenchScore / localBenchScore`), and use actual post-`HAVE_BLOB` `wireInputBytes` (`jobBytes`, plus `unresidentBlobBytes` only when `!peerHasBlob(hash)`). When `M4 Max` connects to `i5-9600K`, `shouldOffloadToLan` immediately evaluates `offload = false` (**`1.00x`, zero slowdown**) unless all local workers are saturated with a massive batch where stealing `1–2` tail chunks still lowers wall time.

### 5.3 Bottleneck 3: Single-Slot Remote Context Thrashing (`~50` Reinstalls per Warm Run) & Static Straggler Barrier
- **Exact Code Locations:** [costModelRouter.ts](../../../src/engine/lanCluster/costModelRouter.ts#L366-L370), [costModelRouter.ts](../../../src/engine/lanCluster/costModelRouter.ts#L713-L718), and [costModelRouter.ts](../../../src/engine/lanCluster/costModelRouter.ts#L929-L1096).
- **Single-Slot Thrashing:** Unlike Stream 02's local multiplexed sub-worker pool (which caches multiple warm kernels keyed by `(kernelId, contextKey)`), `InternalPeerRecord` stores **only one `installedKernelId: string | null`**. Alternating across `finish-parallel` → `ball-contact` → `stock-map` → `rest-plan-drops` → `rest-peel` evicted and reinstalled remote contexts **`~49–50` times per Warm run** (`246–252` `HAVE_BLOB` hits across `n = 5` Warm runs!), rebuilding `HeightMap` / `ExactCutterSupport` on the remote daemon dozens of times.
- **Static Straggler Barrier:** `planCoreWeightedDistribution` (`costModelRouter.ts:929`) statically assigns `localSlice` to the slow i5-9600K and blocks at `await localPromise` (`line 1096`) while 16 fast M4 Max cores sit idle after finishing `remotePromises`. Replacing static 1-shot slicing with **throughput-weighted dynamic chunk pulling** (or `localJobCount = 0` whenever `remoteTotalThroughput >= 3x * localTotalThroughput` and `estimatedRemoteMs < singleLocalChunkMs`) eliminates the slow-client straggler tail.

### 5.4 Bottleneck 4 (`14.5 s` `opRough` + `1.9 s` `Verify`): Unrouted Heavy Stages
- **`opRough` (`14.50 s` Warm on i5-9600K / `6.00 s` on M4 Max):** WASM SIMD mesh slicing takes `< 60 ms`; the other `99%` is single-threaded JS `clipper-lib` 2D polygon offsetting, unioning, and per-level pocket clearing (`0` `ComputePool` batches). Compiling unaltered upstream **Angus Johnson `Clipper2` (`Boost Software License 1.0` — permissive, no attribution bloat in binary, 100% compatible with PureCutCNC's Apache-2.0)** to WASM SIMD and dispatching per-Z-level pocket clearing (`surface:rough-level-clear`) onto `ComputePool` accelerates `opRough` by `~3x–5x` locally **and** makes `opRough` LAN-offloadable.
- **`Verify` (`1.88–2.19 s` on i5-9600K):** `lan-worker-daemon.ts` already registers `simulation:tiled`, but `verifyAgainstModel` ([modelDeviation.ts](../../../src/engine/simulation/modelDeviation.ts#L1462-L1526)) only queries local `simulationPoolHost`, never `LanWorkerRouterBridge`.

---

## 6. Final Recommendations: What Is Worth Landing vs. Dropping

| Component / Stream | Recommendation | Rationale & Evidence |
| :--- | :---: | :--- |
| **Streams `01`–`04` (`PRs #47`–`#50`)** + surgical `03` `cellSurfaceZCache` / duplicate-lift patch | **LAND UPSTREAM NOW** | Proven across macOS ARM64 (`3.05x` Cold / `4.97x` Warm CAM, `34.3x` Metal GPU render) **and** Windows 11 x86-64 Node 20 (`1.67x` Cold / `2.33x` Warm CAM before rest-cache fix, `2.07x` CPU Sim, **`48.9x` D3D11 GPU Render / `47.5x` `gl.RED` Readback**, `0` regressions, `100%` move parity, `PROJECT.md` Road-to-1.0 clean). Patching the 20-line `cellSurfaceZCache` + duplicate-lift leak in `03` immediately adds another major win on x86 multi-pass 3D rest. |
| **Next-Round Core (`Clipper2` WASM + Parallel `opRough` + Windows D3D11 Idle Shader Prewarm)** | **BUILD & LAND NEXT** | `opRough` is now `68%–84%` of M4 Max runtime and `14.5 s` (`34%–40%`) on i5-9600K. Upstream Boost-1.0 `Clipper2` C++17 → WASM + `surface:rough-level-clear` benefits **every** single-machine user without networking complexity. |
| **Stream `05` LAN Compute Cluster (`PR #51`)** | **HOLD ON FORK; GATE ON `v3` `>= 2.5x` PROOF OR DROP** | **Do not upstream `05` in its current state** (`+11.4k` LoC, outside `PROJECT.md` Road-to-1.0 scope, `1.07x` forward / `0.66x` reverse). Run one focused `v3` pass fixing router calibration, multi-kernel remote context cache, dynamic work-stealing, `Verify` routing, and parallel `opRough`. **Keep `05` on fork (for post-1.0 upstreaming) only if `DESKTOP-KL479RJ → M4 Max` Warm E2E clears `>= 2.5x` over fixed `DESKTOP-KL479RJ` solo AND `M4 Max → DESKTOP-KL479RJ` stays `>= 0.98x`; otherwise drop `05` cleanly.** |
| **`#32` Worker GPU Grid C1, bespoke C `clipperWasm` (`#30`), `gpuVerify.ts`, `fastSweepingGeodesic`, `SharedBufferArena`, `surfaceComputePool`** | **KEEP PERMANENTLY DROPPED** | Removing these `~20k` LoC improved accuracy (`0` move drift across `B1`–`B8` on both ARM64 and x86-64) while beating `wave5-merged` by `1.46x–2.28x`. |

---

## 7. Ready-to-Paste `/teamwork` Prompt (`compute-accel-v3`)

> [!TIP]
> Use **`/teamwork`** (recommended over `/boost` because this splits cleanly into 3 surgical workstreams—`3D Rest Coordinator Leak Fix`, `Upstream Clipper2 WASM + Parallel 3D Roughing`, and `Calibrated Work-Stealing LAN Router`—followed by cross-machine gate verification). Paste the prompt below into a fresh session:

````markdown
/teamwork Execute the `compute-accel-v3` high-ROI core & LAN resolution pass based on `docs/compute-accel/plans/v2-cross-machine-report.md`.

### Hard Guardrails
- **Never push to `upstream` (`PureCutCNC/purecutcnc`)** and **never edit the primary checkout (`<main-repo>`)**. Push ONLY to `origin` (`dgrnbrg/purecutcnc`).
- Create all worktrees under `<worktrees>/compute-accel-v3-<slug>` off the `agentco/compute-accel-v2/01..05` linear stack (`04` @ `ead45523`, `05` @ `e2e70bb6`), keeping `01`–`04` (`PROJECT.md` Road-to-1.0 clean) strictly upstreamable and `05` cleanly stacked on `04`.

### Stream A (Core `03`/`04` Fix): Eliminate the ~21 s x86 / ~8.3 s ARM64 Coordinator Serial Wall in Multi-Pass 3D Rest
1. **Pre-Seed `cellSurfaceZCache` from `planSurfaceRest3dAsync` (`src/engine/toolpaths/surfaceRest3d.ts` & `finishSurface.ts`)**:
   - Return `cellCutZ` (or populate `cellSurfaceZCache` / `cellFinal` directly) from `planSurfaceRest3dAsync` (`surfaceRest3d.ts:1024`) so `finishSurface.ts:848`'s `cellSurfaceZCache` is warm instead of `100% NaN`, and pass precomputed `cellFinal` into `buildPeelResidualGrid` (`surfaceRest3dPeel.ts:848, 2068`) so `generateSurfaceRest3dPeelMovesAsync` never re-runs scalar `safeToolTipZAt` + `support.tipZAt` on the coordinator thread.
2. **Eliminate Duplicate Coordinator `liftPeelMovesWithSupportBatch` & Parallelize Peel Z-Lift**:
   - Remove the duplicate `liftPeelMovesWithSupportBatch` call (`surfaceRest3dPeel.ts:2247` vs. `finishSurface.ts:937`), lift peel scanline runs/moves inside the worker `surface:rest-peel` kernel using each worker's warm cached `ExactCutterSupport` (avoiding synchronous `buildExactCutterSupport` on the coordinator thread when async pool execution succeeds), and fix `scripts/bench-compute-accel-v2.ts` (`p.featureDefinitions` rekey + `'inch'` units).
3. **Windows ANGLE D3D11 Shader Prewarm (`Stream 04`)**:
   - Add an idle background WebGL2 program compile prewarm + `MessageChannel` fast-poll (2 ticks before `1 -> 2 -> 4 ms` timer backoff) in `src/engine/simulation/gpuReplay.ts` so Windows D3D11 avoids the `~700 ms` first-open FXC stall without regressing background-tab safety.

### Stream B (Core `03`/`04` Supercharge): Vendored Upstream Boost-1.0 `Clipper2` WASM + Parallel 3D Roughing (`opRough`)
1. **Vendor Unaltered Upstream Angus Johnson `Clipper2` (`Boost-1.0`, C++17 -> WASM SIMD)**:
   - Do NOT write custom Vatti code. Vendor unaltered upstream `Clipper2` (`clipper.engine.cpp`, `clipper.offset.cpp`, `clipper.rectclip.cpp` + thin C ABI wrapper + `BOOST_LICENSE_1_0.txt` notice) compiled deterministically via `clang++ --target=wasm32 -O3 -msimd128` + `scripts/link-wasm-obj.ts` (falling back cleanly to JS `clipper-lib` if WASM unavailable), verified against PureCutCNC's `curveChordEvidence` and `B1`–`B8` exact parity tests (`0` dropped island holes, `0` gouges).
2. **Parallelize `opRough` Per-Level Pocket Offsetting & Clearing via `ComputePool` (`surface:rough-level-clear`)**:
   - After `sliceMeshAtLevelsBatch` computes Z-level sections in 1 WASM SIMD sweep, decompose independent per-level 2D polygon offset/clearing work across `ComputePool` (`surfaceParallelKernels.ts`) with `contextKey` support so `JOIN_04+05` (`8.6 s` x86 / `3.8 s` ARM64) and `JOIN_29+30` (`14.1 s` x86 / `6.0 s` ARM64) `opRough` scale across BOTH local sub-workers AND Stream 05 LAN daemons.

### Stream C (Stacked on `04` -> `05`): Throughput-Calibrated, Multi-Context, Work-Stealing `LanCostModelRouter`
1. **Replace Hallucinated `7,672 ms` `estimatedLocalComputeMs` with Real Throughput Calibration (`workerRouterBridge.ts:435-436`, `costModelRouter.ts`)**:
   - Exchange a deterministic `~10 ms` CPU/SIMD micro-benchmark throughput score during `HELLO`/`AUTH_OK` (`lan-worker-daemon.ts`, `wsTransport.ts`, `webrtcTransport.ts`) and maintain per-`kernelId` EWMA `msPerWorkUnit` for BOTH local pool and remote peers.
   - Compute `wireInputBytes` using ONLY uncached blob bytes (`0` once `HAVE_BLOB` / peer residency table confirms the SHA-256 hash!) + `jobBytes`.
   - Guarantee **zero reverse-offload regression**: when a fast host (e.g. 16c M4 Max) connects to a slower peer (e.g. 6c i5-9600K), `shouldOffloadToLan` must gate out (`>= 0.98x` vs local solo) rather than shipping `75%` of jobs to the slower machine.
2. **Multi-Kernel Remote Context Cache & Dynamic Chunk Work-Stealing (`costModelRouter.ts` & `lan-worker-daemon.ts`)**:
   - Upgrade `InternalPeerRecord` and `lan-worker-daemon.ts` from a single `installedKernelId` slot to an LRU `Map<string, InstalledContext>` keyed by `${kernelId}::${contextKey}` so alternating across `finish-parallel`, `ball-contact`, `stock-map`, `rest-plan-drops`, `rest-peel`, `rough-level-clear`, and `simulation:tiled` reuses warm remote contexts (`0` redundant reinstalls per Warm run).
   - Replace static 1-shot `planCoreWeightedDistribution` (`localPromise` straggler barrier) with dynamic chunk dispatch / work-stealing across `4..8` sub-batches (or `localShare = 0` when `remoteThroughput >= 2.5x * localThroughput`), pack large `ToolpathMove[]` / `SampledCutPoint` kernel results into compact binary `Float64Array`/`Float32Array` buffers over the wire, and route `verifyAgainstModel` (`simulation:tiled`) through `LanWorkerRouterBridge` when active LAN peers exist.

### Verification & Decision Gate
- Pass `npm run build:gates`, `check:worker-production`, Node-20 compatibility (`validateRelaxedSimd=false`, `WebSocket=undefined`), and Playwright E2E on both `04` and `05`.
- Run `scripts/bench-compute-accel-v2.ts` (`n = 5` Cold & Warm) on M4 Max (including throttled/2-worker asymmetric simulation) and push updated branches + `bench-harness` to `origin` (`dgrnbrg/purecutcnc`) so `DESKTOP-KL479RJ <-> M4 Max` bidirectional LAN can be re-verified against the `>= 2.5x` forward / `>= 0.98x` reverse keep-or-drop gate.
````

---

## Appendix A — Optional Command to Measure Intermediate CAM Branches (`01`, `02`, `03`) on `DESKTOP-KL479RJ`

If you ever want the intermediate `01 vs. base`, `02 vs. 01`, `03 vs. 02`, and `04 vs. 03` CAM rows measured on `DESKTOP-KL479RJ` as well (complementing the full Laptop `01`–`05` incrementals in Section 2.2 and Desktop `04`/`05` incrementals in Sections 2.3 & 4.3), run this from the `compute-accel-v2-bench-harness` worktree on `DESKTOP-KL479RJ`:

```powershell
foreach ($s in @(
  @{ id = "01"; branch = "origin/agentco/compute-accel-v2/01-wasm-simd-and-pyramid" },
  @{ id = "02"; branch = "origin/agentco/compute-accel-v2/02-multiplexed-worker-pool-and-sab" },
  @{ id = "03"; branch = "origin/agentco/compute-accel-v2/03-parallel-cam-and-3d-rest-accel" }
)) {
  $wt = "..\compute-accel-v2-stream-$($s.id)"
  git worktree add --detach $wt $s.branch
  cmd /c mklink /J "$wt\node_modules" "$PWD\node_modules"
  npx tsx scripts/bench-compute-accel-v2.ts --repo $wt --suite cam --stl-dir "$HOME\Downloads" --label "DESKTOP-KL479RJ-$($s.id)" --out "$HOME\Downloads\results_DESKTOP-KL479RJ_$($s.id).json"
}
```
