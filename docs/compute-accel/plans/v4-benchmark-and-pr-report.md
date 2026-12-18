# `compute-accel-v2`, `v3` & `v4` Matched Benchmark & PR Report

**Date:** `2026-12-15` | **Hardware:** `m4-voice-fast.localdomain` — Apple M4 Max (`16` logical cores, `48 GiB` RAM, macOS `darwin 27.2.0` ARM64, Node `v26.14.0`, ANGLE Metal WebGL2)  
**Baseline:** `agentco/compute-accel/base` (`9128cbc2`) | **Fork Remote (`origin`):** `dgrnbrg/purecutcnc` (`upstream` `PureCutCNC/purecutcnc` untouched)  
**Harness:** `bench-compute-accel-v2.ts` (fixed `'inch'` units + `p.featureDefinitions` rekeying, `n = 5` timed runs + `1` warmup)  
**Gate Verification:** `npm test` (`685/685` on `04`, `687/687` on `05`), `npm run build:gates` (`10/10`), `npm run check:worker-production` (`17/17` on `03`, `19/19` on `04`/`05`), `build-clipper2-wasm.sh --check`, `build-mesh-simd-wasm.sh --check`, Node-20 SIMD & `WebSocket=undefined` fallbacks, and Playwright E2E (`6/6`) all **`PASS`**.

---

## 1. PR Stack, Commit SHAs & Raw Dataset Inventory (`origin` / `dgrnbrg/purecutcnc`)

### 1.1 Branch Stack & GitHub PRs

| Stream / Role | PR (`dgrnbrg/purecutcnc`) | State | Base Branch | Head Branch | Commit SHA | URL |
| :--- | :---: | :---: | :--- | :--- | :---: | :--- |
| **`base`** | — | — | `main` | `agentco/compute-accel/base` | `9128cbc2` | — |
| **`v2 01`** | `#47` | `OPEN` | `agentco/compute-accel/base` | `agentco/compute-accel-v2/01-wasm-simd-and-pyramid` | `4d0264b1` | https://github.com/dgrnbrg/purecutcnc/pull/47 |
| **`v2 02`** | `#48` | `OPEN` | `agentco/compute-accel-v2/01-wasm-simd-and-pyramid` | `agentco/compute-accel-v2/02-multiplexed-worker-pool-and-sab` | `27a98049` | https://github.com/dgrnbrg/purecutcnc/pull/48 |
| **`v2 03`** | `#49` | `OPEN` | `agentco/compute-accel-v2/02-multiplexed-worker-pool-and-sab` | `agentco/compute-accel-v2/03-parallel-cam-and-3d-rest-accel` | `a313fede` | https://github.com/dgrnbrg/purecutcnc/pull/49 |
| **`v2 04`** | `#50` | `OPEN` | `agentco/compute-accel-v2/03-parallel-cam-and-3d-rest-accel` | `agentco/compute-accel-v2/04-tiled-and-gpu-heightfield-sim` | `ead45523` | https://github.com/dgrnbrg/purecutcnc/pull/50 |
| **`v2 05`** | `#51` | `OPEN` | `agentco/compute-accel-v2/04-tiled-and-gpu-heightfield-sim` | `agentco/compute-accel-v2/05-lan-compute-cluster` | `e2e70bb6` | https://github.com/dgrnbrg/purecutcnc/pull/51 |
| **`v4 03`** *(updates `v3 03` `3ef9cf87`)* | **`#52`** | `OPEN` | `agentco/compute-accel-v2/02-multiplexed-worker-pool-and-sab` | `agentco/compute-accel-v3/03-parallel-cam-and-3d-rest-accel` | `248d4309` | https://github.com/dgrnbrg/purecutcnc/pull/52 |
| **`v4 04`** *(updates `v3 04` `3e472f53`)* | **`#53`** | `OPEN` | `agentco/compute-accel-v3/03-parallel-cam-and-3d-rest-accel` | `agentco/compute-accel-v3/04-tiled-and-gpu-heightfield-sim` | `41d9afc9` | https://github.com/dgrnbrg/purecutcnc/pull/53 |
| **`v4 05`** *(updates `v3 05` `eae69c6d`)* | **`#54`** | `OPEN` | `agentco/compute-accel-v3/04-tiled-and-gpu-heightfield-sim` | `agentco/compute-accel-v3/05-lan-compute-cluster` | `7fb7d20b` | https://github.com/dgrnbrg/purecutcnc/pull/54 |
| **`bench-harness` (`v4`)** | — | Pushed | — | `agentco/compute-accel-v3/bench-harness` | `eab0d2bd` | — |

### 1.2 Matched `n = 5` Raw JSON Datasets

- `bench_base.json` (`9128cbc2`, `suite=cam,matrix`)
- `bench_v2_01.json` (`4d0264b1`, `suite=cam`, `meshSimdTier=relaxed`)
- `bench_v2_02.json` (`27a98049`, `suite=cam`, `meshSimdTier=relaxed`)
- `bench_v2_03.json` (`a313fede`, `suite=cam`, `pool=true`, `snapshotCache=true`)
- `bench_v2_04.json` (`ead45523`, `suite=cam,matrix`, `tiledSim=true`, `gpuReplay=true`)
- `bench_v3_03.json` (`3ef9cf87`, pre-`v4` `03`, `suite=cam`)
- `bench_v3_04.json` (`3e472f53`, pre-`v4` `04`, `suite=cam,matrix,gpu`)
- `bench_v4_03.json` (`248d4309`, `v4` `03`, `suite=cam`)
- `bench_v4_04.json` (`41d9afc9`, `v4` `04`, `suite=cam,matrix,gpu`)
- `bench_v2_05_lan.json` (`e2e70bb6`, `suite=lan --local-workers 2,6`)
- `bench_v3_05_lan.json` (`eae69c6d`, pre-`v4` `05`, `suite=lan --local-workers 2,6`)
- `bench_v4_05_lan.json` (`7fb7d20b`, `v4` `05`, `suite=lan --local-workers 2,6`)

---

## 2. `compute-accel-v4` Surgical Pass — Quantitative Gate Scorecard

| Quantitative Gate (`compute-accel-v4`) | `v2 04` (`ead45523`) | `v3 04` (`3e472f53`) | **`v4 04` / `v4 05`** | Target | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ONLAY_01` Warm Total** (zero light-STL regression vs. `v2 04`) | `1,972.58 ms` | `2,659.03 ms` | **`1,401.00 ms`** (`1.41x` vs. `v2 04`) | `<= 1,972.58 ms` (`<= 2,000 ms`) | **`PASS` (`-571.58 ms`)** |
| **`ONLAY_10` Warm Total** (zero light-STL regression vs. `v2 04`) | `590.73 ms` | `682.17 ms` | **`514.20 ms`** (`1.15x` vs. `v2 04`) | `<= 590.73 ms` (`<= 600 ms`) | **`PASS` (`-76.53 ms`)** |
| **`JOIN_04+05` Warm `opRough`** (`>= 2.0x` vs. `v2 04`) | `3,865.91 ms` | `4,544.20 ms` | **`1,169.92 ms`** (**`3.30x`** vs. `v2 04`) | `<= 1,932.96 ms` (`>= 2.0x`) | **`PASS` (`3.30x`)** |
| **`JOIN_29+30` Warm `opRough`** (`>= 2.0x` vs. `v2 04`) | `6,116.01 ms` | `5,115.73 ms` | **`697.16 ms`** (**`8.77x`** vs. `v2 04`) | `<= 3,058.01 ms` (`>= 2.0x`) | **`PASS` (`8.77x`)** |
| **`JOIN_29+30` Coordinator Serial Floor $S$** (`(3·T_6w - T_2w)/2`) | `22,491.17 ms` | `15,594.71 ms` | **`3,272.75 ms` Warm / `4,537.05 ms` Cold** | `< 6,000 ms` | **`PASS` (`3.27 s`, `4.77x` lower)** |

---

## 3. 4-STL Production CAM Benchmarks — Cumulative & Incremental (`base` → `v2 01..05`, `v3 03..05`, `v4 03..05`)

All 4-STL CAM benchmarks ran the fixed 3-operation rest-machining workload (`opRough` 1/4" Flat + `opRoot` 1/4" Ball + `opRest` 1/16" 5deg TBN, `'inch'` units) on `ONLAY_10` (`346,554` tris), `JOIN_04+05` (`396,430` tris), `JOIN_29+30` (`750,000` tris), and `ONLAY_01` (`749,998` tris).

- **Equal-Weighted Avg:** Arithmetic mean of the 4 per-STL speedup ratios `(r1 + r2 + r3 + r4) / 4`, with **Geometric Mean** `(r1 * r2 * r3 * r4)^(1/4)` in parentheses.
- **4-STL Mean Wall Time (`ms`, Cold / Warm):** Reduced from **`40,286.23 / 40,558.14 ms` (`base`)** → `10,331.70 / 9,733.32 ms` (`v2 04`) → `9,367.80 / 8,634.05 ms` (`v3 04`) → **`3,978.29 / 3,269.74 ms` (`v4 04`)** (**`10.13x` Cold / `12.40x` Warm total wall-time reduction vs. `base`, and `2.60x` Cold / `2.98x` Warm faster total wall time than `v2 04`**).

### 3.1 Laptop (`M4 Max`) 4-STL Rollup — Cumulative (`vs. base`) & Incremental (`Stage N vs. Stage N-1` & `v4 vs. v2 / v3`)

| Comparison (`M4 Max`, `n = 5`) | Mode | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2 01` (`#47`) vs. `base` (`9128cbc2`)** | Cumul / Incr | **`1.64x`** (`1.60x`) | **`1.71x`** (`1.67x`) | `1.01x` (`1.01x`) | `1.19x` (`1.18x`) | `1.36x` (`1.35x`) | `1.93x` (`1.92x`) | `1.70x` (`1.66x`) | `1.73x` (`1.69x`) |
| **`v2 02` (`#48`) vs. `base`** | Cumulative | **`1.65x`** (`1.61x`) | **`1.73x`** (`1.69x`) | `1.02x` (`1.02x`) | `1.20x` (`1.18x`) | `1.40x` (`1.38x`) | `1.91x` (`1.91x`) | `1.72x` (`1.67x`) | `1.76x` (`1.71x`) |
| **`v2 02` vs. `v2 01`** | **Incremental** | **`1.00x`** (`1.00x`) | **`1.01x`** (`1.01x`) | `1.02x` (`1.01x`) | `1.00x` (`1.00x`) | `1.03x` (`1.03x`) | `0.99x` (`0.99x`) | `1.01x` (`1.01x`) | `1.02x` (`1.02x`) |
| **`v2 03` (`#49`) vs. `base`** | Cumulative | **`6.98x`** (`5.84x`) | **`9.69x`** (`7.31x`) | `1.07x` (`1.06x`) | `1.11x` (`1.10x`) | `1.80x` (`1.76x`) | `2.89x` (`2.88x`) | `10.20x` (`8.15x`) | `12.00x` (`9.18x`) |
| **`v2 03` vs. `v2 02`** | **Incremental** | **`3.96x`** (`3.62x`) | **`5.09x`** (`4.33x`) | `1.05x` (`1.04x`) | `0.93x` (`0.93x`) | `1.27x` (`1.27x`) | `1.52x` (`1.51x`) | **`5.48x`** (`4.88x`) | **`6.24x`** (`5.36x`) |
| **`v2 04` (`#50`) vs. `base`** *(CAM)* | Cumulative | **`7.30x`** (`6.05x`) | **`9.88x`** (`7.43x`) | `1.09x` (`1.09x`) | `1.13x` (`1.12x`) | `1.86x` (`1.81x`) | `2.92x` (`2.91x`) | `10.48x` (`8.36x`) | `12.16x` (`9.28x`) |
| **`v2 04` vs. `v2 03`** *(CAM)* | **Incremental** | **`1.04x`** (`1.04x`) | **`1.02x`** (`1.02x`) | `1.02x` (`1.02x`) | `1.02x` (`1.02x`) | `1.03x` (`1.03x`) | `1.01x` (`1.01x`) | `1.03x` (`1.03x`) | `1.01x` (`1.01x`) |
| **`v3 03` (`3ef9cf87`) vs. `base`** *(pre-`v4`)* | Cumulative | **`6.32x`** (`5.68x`) | **`8.82x`** (`7.18x`) | `1.04x` (`1.03x`) | `1.08x` (`0.96x`) | `1.68x` (`1.60x`) | `2.76x` (`2.75x`) | `9.18x` (`8.11x`) | `11.03x` (`9.26x`) |
| **`v3 04` (`3e472f53`) vs. `base`** *(pre-`v4`)* | Cumulative | **`6.28x`** (`5.67x`) | **`8.58x`** (`7.08x`) | `1.04x` (`1.02x`) | `1.07x` (`0.95x`) | `1.68x` (`1.61x`) | `2.81x` (`2.80x`) | `9.12x` (`8.08x`) | `10.96x` (`9.24x`) |
| **`v4 03` (`#52`, `248d4309`) vs. `base`** | **Cumulative** | **`10.73x`** (`10.50x`) | **`16.04x`** (`15.07x`) | **`2.76x`** (`2.41x`) | **`5.15x`** (`4.72x`) | **`1.80x`** (`1.71x`) | **`4.16x`** (`4.03x`) | **`14.71x`** (`14.31x`) | **`17.98x`** (`17.11x`) |
| **`v4 03` vs. `v2 02`** | **Incremental** | **`6.69x`** (`6.52x`) | **`9.15x`** (`8.93x`) | **`2.67x`** (`2.35x`) | **`4.47x`** (`3.99x`) | **`1.26x`** (`1.24x`) | **`2.16x`** (`2.12x`) | **`8.70x`** (`8.56x`) | **`10.17x`** (`9.99x`) |
| **`v4 03` vs. `v2 03`** *(Same-Slot)* | **Delta (`v4/v2`)** | **`2.05x`** (`1.80x`) | **`2.30x`** (`2.06x`) | **`2.64x`** (`2.26x`) | **`4.76x`** (`4.30x`) | `0.99x` (`0.98x`) | **`1.44x`** (`1.40x`) | **`1.99x`** (`1.76x`) | **`2.08x`** (`1.86x`) |
| **`v4 03` vs. `v3 03`** *(Surgical Pass)* | **Delta (`v4/v3`)** | **`1.96x`** (`1.85x`) | **`2.21x`** (`2.10x`) | **`2.64x`** (`2.33x`) | **`5.37x`** (`4.94x`) | **`1.07x`** (`1.07x`) | **`1.51x`** (`1.47x`) | **`1.85x`** (`1.76x`) | **`1.93x`** (`1.85x`) |
| **`v4 04` (`#53`, `41d9afc9`) vs. `base`** *(CAM)* | **Cumulative** | **`11.09x`** (`10.82x`) | **`15.77x`** (`14.85x`) | **`2.83x`** (`2.54x`) | **`5.19x`** (`4.75x`) | **`1.90x`** (`1.86x`) | **`4.11x`** (`3.99x`) | **`14.76x`** (`14.33x`) | **`17.71x`** (`16.94x`) |
| **`v4 04` vs. `v4 03`** *(CAM)* | **Incremental** | **`1.03x`** (`1.03x`) | **`0.99x`** (`0.99x`) | `1.06x` (`1.06x`) | `1.01x` (`1.01x`) | `1.10x` (`1.09x`) | `0.99x` (`0.99x`) | `1.00x` (`1.00x`) | `0.99x` (`0.99x`) |
| **`v4 04` vs. `v2 04`** *(Same-Slot CAM)* | **Delta (`v4/v2`)** | **`2.01x`** (`1.79x`) | **`2.25x`** (`2.00x`) | **`2.64x`** (`2.33x`) | **`4.71x`** (`4.26x`) | `1.03x` (`1.03x`) | **`1.41x`** (`1.37x`) | **`1.94x`** (`1.71x`) | **`2.05x`** (`1.82x`) |
| **`v4 04` vs. `v3 04`** *(Surgical Pass)* | **Delta (`v4/v3`)** | **`1.99x`** (`1.91x`) | **`2.20x`** (`2.10x`) | **`2.72x`** (`2.48x`) | **`5.38x`** (`4.99x`) | **`1.17x`** (`1.15x`) | **`1.47x`** (`1.43x`) | **`1.85x`** (`1.77x`) | **`1.92x`** (`1.83x`) |
| **`v4 04` GPU Replay vs. `v4 04` CPU** *(4-STL)* | **Incremental** | **`34.66x`** render | **`34.23x`** readback | — | — | — | — | — | — |
| **`v2 05` (`#51`, `2w+12w` LAN) vs. `2w` solo** | **Incremental** | `1.01x` | `1.00x` | `0.97x` | `0.98x` | `0.70x` | `0.85x` | `1.04x` | `1.00x` |
| **`v3 05` (`eae69c6d`, `2w+12w` LAN) vs. `2w` solo** | **Incremental** | `1.19x` | `1.20x` | `1.14x` | `1.15x` | `0.96x` | `1.04x` | `1.22x` | `1.22x` |
| **`v4 05` (`#54`, `2w+12w` LAN) vs. `2w` solo** | **Incremental** | **`1.23x`** | **`1.32x`** | `0.96x` | **`1.06x`** | **`1.02x`** | **`1.09x`** | **`1.29x`** | **`1.36x`** |
| **`v4 05` (`#54`, `6w+12w` LAN) vs. `6w` solo** | **Incremental** | **`1.01x`** | **`0.96x`** | `0.99x` | `0.97x` | `0.96x` | `0.94x` | `1.02x` | `0.96x` |
| **`v4 05` vs. `v2 05`** *(`2w+12w` / `6w+12w`)* | **Delta (`v4/v2`)** | **`2.87x / 4.03x`** | **`3.12x / 4.27x`** | `4.94x / 5.81x` | `7.48x / 9.07x` | `1.70x / 1.89x` | `1.48x / 1.56x` | `2.57x / 3.79x` | `2.68x / 3.78x` |
| **`v4 05` vs. `v3 05`** *(`2w+12w` / `6w+12w`)* | **Delta (`v4/v3`)** | **`2.27x / 2.88x`** | **`2.36x / 3.01x`** | `4.17x / 4.68x` | `6.04x / 7.15x` | `1.19x / 1.14x` | `1.19x / 1.20x` | `1.98x / 2.61x` | `1.97x / 2.54x` |

---

### 3.2 Raw Stage Medians (`ms`, Cold / Warm) Across All 9 CAM Checkpoints & Final Cumulative Table

#### Raw Stage Medians (`ms`, Cold / Warm)

| Job (`Tris`) | `base` (`9128cbc2`) | `v2 01` (`4d0264b1`) | `v2 02` (`27a98049`) | `v2 03` (`a313fede`) | `v2 04` (`ead45523`) | `v3 03` (`3ef9cf87`) | `v3 04` (`3e472f53`) | **`v4 03` (`248d4309`)** | **`v4 04` (`41d9afc9`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (`346,554`) | `10857.56 / 10944.79` | `5040.57 / 4695.25` | `4871.45 / 4535.06` | `960.73 / 606.74` | `892.87 / 590.73` | `1158.29 / 648.76` | `1166.05 / 682.17` | **`1029.58 / 507.56`** | **`894.05 / 514.20`** |
| `JOIN_04+05` (`396,430`) | `44979.33 / 45801.27` | `35773.39 / 33524.18` | `34710.59 / 33008.41` | `14381.78 / 13277.43` | `13943.48 / 13147.62` | `14401.85 / 13350.16` | `14292.54 / 13470.22` | **`5943.59 / 5162.12`** | **`6072.07 / 5224.89`** |
| `JOIN_29+30` (`750,000`) | `76943.11 / 77507.68` | `54538.56 / 56813.41` | `56400.04 / 55740.94` | `24091.63 / 23561.97` | `23806.52 / 23222.35` | `18768.77 / 18119.34` | `18695.98 / 17724.77` | **`6834.22 / 5968.03`** | **`6863.43 / 5938.86`** |
| `ONLAY_01` (`749,998`) | `28364.92 / 27978.83` | `16367.49 / 15703.76` | `16581.80 / 16070.87` | `2752.19 / 2000.56` | `2683.94 / 1972.58` | `3272.47 / 2611.93` | `3316.62 / 2659.03` | **`2094.43 / 1348.56`** | **`2083.62 / 1401.00`** |
| **4-STL Mean Time (`ms`)** | **`40286.23 / 40558.14`** | `27930.00 / 27684.15` | `28140.97 / 27338.82` | `10546.58 / 9861.67` | `10331.70 / 9733.32` | `9400.35 / 8682.55` | `9367.80 / 8634.05` | **`3975.45 / 3246.57`** | **`3978.29 / 3269.74`** |

*(Move counts (`Rough / Root / Rest`): `base` = `1,735/3,550/32,086`, `10,831/47,231/422,455`, `9,622/26,869/552,223`, `2,804/10,956/79,768`; `v2 04` = `1,735/3,550/32,086`, `10,831/47,231/419,681`, `9,622/26,869/551,172`, `2,804/10,956/79,759`; `v4 04` = `1,811/3,550/32,085`, `10,996/47,231/423,075`, `9,745/26,869/553,196`, `2,826/10,956/79,713`.)*

#### Cumulative `v4 04` (`#53`, `41d9afc9`) vs. `base` (`9128cbc2`)

| Job (`Triangles`) | `base` Cold / Warm (`ms`) | `v4 04` Cold / Warm (`ms`) | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (`346,554`) | `10857.56 / 10944.79` | `894.05 / 514.20` | `12.14x` | `21.29x` | `1.48x` | `5.14x` | `1.67x` | `4.83x` | `16.87x` | `23.39x` |
| `JOIN_04+05` (`396,430`) | `44979.33 / 45801.27` | `6072.07 / 5224.89` | `7.41x` | `8.77x` | `2.85x` | `3.49x` | `2.50x` | `3.33x` | `9.77x` | `11.08x` |
| `JOIN_29+30` (`750,000`) | `76943.11 / 77507.68` | `6863.43 / 5938.86` | `11.21x` | `13.05x` | `5.00x` | `8.94x` | `1.98x` | `2.98x` | `13.68x` | `14.54x` |
| `ONLAY_01` (`749,998`) | `28364.92 / 27978.83` | `2083.62 / 1401.00` | `13.61x` | `19.97x` | `1.97x` | `3.19x` | `1.45x` | `5.31x` | `18.70x` | `21.85x` |
| **Equal-Weighted Avg** | `40286.23 / 40558.14` | **`3978.29 / 3269.74`** | **`11.09x`** | **`15.77x`** | **`2.83x`** | **`5.19x`** | **`1.90x`** | **`4.11x`** | **`14.76x`** | **`17.71x`** |
| *Geometric Mean (4 STLs)* | — | — | *`10.82x`* | *`14.85x`* | *`2.54x`* | *`4.75x`* | *`1.86x`* | *`3.99x`* | *`14.33x`* | *`16.94x`* |

---

### 3.3 Per-Job Incremental Stage-over-Stage & Same-Slot Delta Tables (`v4`)

**Incremental 3 (`v4` track) — `v4 03` (`248d4309`, `#52`) vs. `v2 02` (`27a98049`, `#48`)** *(Hardened O(1) Clipper2 WASM Free-List + Adaptive 128-bit PIP + Parallel Rough Emission + Zero-Mesh Peel Setup + Packed TypedArray Peel Runs & Parallel Pass Linking + Exact Cache Signatures + Async Ball-Contact Refresh)*:

| Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `4.73x` | `8.94x` | `1.35x` | `3.34x` | `0.91x` | `2.51x` | `6.91x` | `9.67x` |
| `JOIN_04+05` (396k) | `5.84x` | `6.39x` | `2.66x` | `3.07x` | `1.46x` | `1.88x` | `7.53x` | `7.84x` |
| `JOIN_29+30` (750k) | `8.25x` | `9.34x` | `4.91x` | `8.57x` | `1.42x` | `1.59x` | `9.64x` | `9.95x` |
| `ONLAY_01` (750k) | `7.92x` | `11.92x` | `1.74x` | `2.90x` | `1.24x` | `2.67x` | `10.72x` | `13.21x` |
| **Equal-Weighted Avg** | **`6.69x`** | **`9.15x`** | **`2.67x`** | **`4.47x`** | **`1.26x`** | **`2.16x`** | **`8.70x`** | **`10.17x`** |
| *Geometric Mean* | *`6.52x`* | *`8.93x`* | *`2.35x`* | *`3.99x`* | *`1.24x`* | *`2.12x`* | *`8.56x`* | *`9.99x`* |

**Incremental 4 (`v4` track) — `v4 04` (`41d9afc9`, `#53`) vs. `v4 03` (`248d4309`, `#52`)** *(Tiled CPU Sim/Verify + GPU Replay + ANGLE Prewarm + Fast PBO Poll)*:

| Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm | GPU Render vs. CPU | GPU Readback vs. CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (347k) | `1.15x` | `0.99x` | `1.12x` | `1.02x` | `1.47x` | `0.96x` | `1.03x` | `1.00x` | **`66.95x`** | **`64.09x`** |
| `JOIN_04+05` (396k) | `0.98x` | `0.99x` | `0.99x` | `1.00x` | `0.97x` | `0.98x` | `0.98x` | `1.00x` | **`13.30x`** | **`14.35x`** |
| `JOIN_29+30` (750k) | `1.00x` | `1.00x` | `0.98x` | `1.00x` | `0.98x` | `1.01x` | `1.00x` | `1.01x` | **`27.98x`** | **`28.31x`** |
| `ONLAY_01` (750k) | `1.01x` | `0.96x` | `1.14x` | `1.01x` | `0.99x` | `1.01x` | `0.99x` | `0.95x` | **`30.40x`** | **`30.16x`** |
| **Equal-Weighted Avg** | **`1.03x`** | **`0.99x`** | **`1.06x`** | **`1.01x`** | **`1.10x`** | **`0.99x`** | **`1.00x`** | **`0.99x`** | **`34.66x`** | **`34.23x`** |
| *Geometric Mean* | *`1.03x`* | *`0.99x`* | *`1.06x`* | *`1.01x`* | *`1.09x`* | *`0.99x`* | *`1.00x`* | *`0.99x`* | *`29.50x`* | *`29.77x`* |

**Same-Slot Comparison — `v4 03` (`#52`) vs. `v2 03` (`#49`), `v4 04` (`#53`) vs. `v2 04` (`#50`), and `v4 04` vs. `v3 04`**:

| Comparison & Job | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v4 03` vs. `v2 03` — `ONLAY_10`** | `0.93x` | **`1.20x`** | **`1.14x`** | **`3.72x`** | `0.75x` | **`1.79x`** | `0.91x` | `1.03x` |
| **`v4 03` vs. `v2 03` — `JOIN_04+05`** | **`2.42x`** | **`2.57x`** | **`2.76x`** | **`3.33x`** | `1.04x` | `1.05x` | **`2.42x`** | **`2.46x`** |
| **`v4 03` vs. `v2 03` — `JOIN_29+30`** | **`3.53x`** | **`3.95x`** | **`4.99x`** | **`8.84x`** | **`1.11x`** | **`1.17x`** | **`3.37x`** | **`3.42x`** |
| **`v4 03` vs. `v2 03` — `ONLAY_01`** | **`1.31x`** | **`1.48x`** | **`1.65x`** | **`3.14x`** | `1.05x` | **`1.76x`** | **`1.28x`** | **`1.39x`** |
| **`v4 03` vs. `v2 03` — EW Avg (Geom)** | **`2.05x`** (`1.80x`) | **`2.30x`** (`2.06x`) | **`2.64x`** (`2.26x`) | **`4.76x`** (`4.30x`) | `0.99x` (`0.98x`) | **`1.44x`** (`1.40x`) | **`1.99x`** (`1.76x`) | **`2.08x`** (`1.86x`) |
| **`v4 04` vs. `v2 04` — `ONLAY_10`** | `1.00x` | **`1.15x`** | **`1.36x`** | **`3.62x`** | `1.01x` | **`1.67x`** | `0.91x` | `1.01x` |
| **`v4 04` vs. `v2 04` — `JOIN_04+05`** | **`2.30x`** | **`2.52x`** | **`2.73x`** | **`3.30x`** | `0.99x` | `1.04x` | **`2.29x`** | **`2.43x`** |
| **`v4 04` vs. `v2 04` — `JOIN_29+30`** | **`3.47x`** | **`3.91x`** | **`4.82x`** | **`8.77x`** | `1.06x` | **`1.18x`** | **`3.32x`** | **`3.45x`** |
| **`v4 04` vs. `v2 04` — `ONLAY_01`** | **`1.29x`** | **`1.41x`** | **`1.65x`** | **`3.14x`** | `1.05x` | **`1.74x`** | **`1.25x`** | **`1.31x`** |
| **`v4 04` vs. `v2 04` — EW Avg (Geom)** | **`2.01x`** (`1.79x`) | **`2.25x`** (`2.00x`) | **`2.64x`** (`2.33x`) | **`4.71x`** (`4.26x`) | `1.03x` (`1.03x`) | **`1.41x`** (`1.37x`) | **`1.94x`** (`1.71x`) | **`2.05x`** (`1.82x`) |
| **`v4 04` vs. `v3 04` — EW Avg (Geom)** | **`1.99x`** (`1.91x`) | **`2.20x`** (`2.10x`) | **`2.72x`** (`2.48x`) | **`5.38x`** (`4.99x`) | **`1.17x`** (`1.15x`) | **`1.47x`** (`1.43x`) | **`1.85x`** (`1.77x`) | **`1.92x`** (`1.83x`) |

---

## 4. Metal WebGL2 GPU Heightfield Replay & `B1`–`B8` Matrix (`M4 Max`, `n = 5`)

### 4.1 `v4 04` (`41d9afc9`) Metal WebGL2 GPU Heightfield Replay at Detail 1200

Adapter Probe: `ANGLE (Apple, ANGLE Metal Renderer: Apple M4 Max)` (`crossOriginIsolated: true`, `EXT_color_buffer_float: true`, `EXT_float_blend: true` on both Main and Worker `OffscreenCanvas`). `createMoveTable` packing is timed inside every GPU run.

| Job (`Grid`, `Moves`) | CPU Replay (`ms`) | `Cold 1st` (`ms`) | `MoveTable` (`ms`) | GPU Render-Only (`ms`) | GPU `gl.RED` Readback (`ms`) | Render Speedup | Readback Speedup | `minTopZ` Parity (`CPU / GPU`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (`1200x1200`, `37,446`) | `6777.81` | `136.43` | `0.72` | `101.23` | `105.75` | **`66.95x`** | **`64.09x`** | `0.012 / 0.012` (exact) |
| `JOIN_04+05` (`1200x179`, `481,302`) | `1162.40` | `100.56` | `7.84` | `87.38` | `80.99` | **`13.30x`** | **`14.35x`** | `0.000146 / 0.000146` (exact) |
| `JOIN_29+30` (`1200x113`, `589,810`) | `3039.78` | `142.39` | `9.70` | `108.63` | `107.38` | **`27.98x`** | **`28.31x`** | `0.012 / 0.012` (exact) |
| `ONLAY_01` (`275x1200`, `93,495`) | `1123.70` | `49.66` | `0.94` | `36.96` | `37.26` | **`30.40x`** | **`30.16x`** | `0.0045520000000000005 / 0.0045520000000000005` (exact) |
| **Equal-Weighted Avg (4 STLs)** | **`3025.92`** | `107.26` | **`4.80`** | **`83.55`** | **`82.84`** | **`34.66x`** | **`34.23x`** | **`100%` exact** |
| *Geometric Mean (4 STLs)* | — | — | — | — | — | *`29.50x`* | *`29.77x`* | — |

### 4.2 `B1`–`B8` Bugfix & Tiled CPU Sim/Verify Matrix (`base` vs. `v2 04` vs. `v3 04` vs. `v4 04`, `n = 5`)

| Workload | `base` (`ms`) | `v2 04` (`ms`) | `v3 04` (`ms`) | **`v4 04` (`ms`)** | `v4 04` vs. `base` | `v4 04` vs. `v2 04` | `v4 04` vs. `v3 04` | Moves (`base` / `v2` / `v3` / `v4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_53k_parallel` | `140.50` | `77.54` | `81.02` | **`45.75`** | **`3.07x`** | `1.69x` | `1.77x` | `20,342 / 20,342 / 20,342 / 20,342` |
| `B2_53k_scallop` | `176.39` | `89.82` | `91.60` | **`58.48`** | **`3.02x`** | `1.54x` | `1.57x` | `19,919 / 19,919 / 19,919 / 19,919` |
| `B3_53k_waterline` | `540.44` | `403.96` | `394.51` | **`282.02`** | **`1.92x`** | `1.43x` | `1.40x` | `38,631 / 38,631 / 38,631 / 38,631` |
| `B4_53k_vbit60_wl` | `479.81` | `382.04` | `375.03` | **`352.19`** | **`1.36x`** | `1.08x` | `1.06x` | `55,063 / 55,063 / 55,063 / 55,063` |
| `B5_94k_undercut_rough` | `232.33` | `159.84` | `177.38` | **`133.19`** | **`1.74x`** | `1.20x` | `1.33x` | `2,294 / 2,294 / 2,283 / 2,337` |
| `B6_53k_sim_replay_d1200` | `1147.27` | `260.35` | `276.49` | **`257.17`** | **`4.46x`** | `1.01x` | `1.08x` | `58,973 / 58,973 / 58,973 / 58,973` |
| `B7_53k_sim_verify_d1200` | `2060.69` | `667.14` | `663.46` | **`630.12`** | **`3.27x`** | `1.06x` | `1.05x` | `58,973 / 58,973 / 58,973 / 58,973` |
| `B8_cone401_par_wl` | `297.77` | `124.76` | `114.35` | **`112.31`** | **`2.65x`** | `1.11x` | `1.02x` | `34,698 / 34,698 / 34,698 / 34,698` |
| **Equal-Weighted Avg (`B1`–`B8`)** | **`634.40`** | **`270.68`** | **`271.73`** | **`233.90`** | **`2.69x`** | **`1.27x`** | **`1.28x`** | `100%` parity on `B1–B4,B6–B8` |
| *Geometric Mean (`B1`–`B8`)* | — | — | — | — | *`2.52x`* | *`1.25x`* | *`1.26x`* | — |

---

## 5. Matched `v2 05` vs. `v3 05` vs. `v4 05` Asymmetric Loopback LAN Results (`JOIN_29+30`, `750k` Tris, `n = 5`)

`v2 05` (`e2e70bb6`, `#51`), `v3 05` (`eae69c6d`), and `v4 05` (`7fb7d20b`, `#54`) ran the identical fixed `JOIN_29+30` 3-op rest + `D1200` CPU Verify harness against a `12w` daemon on `ws://127.0.0.1:48729` (`localWorkers = 2, 6`). Every configuration preserved **100% exact** local-vs-LAN parity (`v4 05`: `9,745 / 26,869 / 553,196` moves, `484` gouge cells, `62,364` intended leftover cells, `23,156` unintended leftover cells, `0` scrap cells, `484` regions across all `2w`/`6w` Cold & Warm runs).

- **Amdahl Coordinator Serial Floor $S = (3 \cdot T_{6w} - T_{2w}) / 2$:** Dropped from **`22,491.17 ms`** (`v2 05` Warm) → **`15,594.71 ms`** (`v3 05` Warm) → **`3,272.75 ms` Warm (`4,537.05 ms` Cold) in `v4 05`** (**`4.77x` lower serial floor vs. `v3 05`, `6.87x` lower vs. `v2 05`**).

### 5.1 Raw Medians (`ms`) & Telemetry (`v2 05`, `v3 05`, and `v4 05`)

| Stream & Config | CAM Cold / Warm (`ms`) | Rough Cold / Warm (`ms`) | Root Cold / Warm (`ms`) | Rest Cold / Warm (`ms`) | Verify Cold / Warm (`ms`) | E2E Cold / Warm (`ms`) | `HAVE_BLOB` Hits (Cold / Warm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v2 05` `local_2w_alone`** | `26983.28 / 25812.55` | `6687.19 / 6513.42` | `606.75 / 509.95` | `19596.42 / 18796.89` | `2227.49 / 2118.96` | `29333.98 / 27882.85` | Local only |
| **`v2 05` `local_2w_plus_lan_12w`** | `26609.81 / 25860.54` | `6909.43 / 6624.08` | `861.13 / 598.55` | `18785.74 / 18756.94` | `2236.93 / 2231.43` | `28931.37 / 28129.69` | `120` (`1.13 GiB`) / `246` (`2.31 GiB`) |
| **`v2 05` `local_6w_alone`** | `25341.81 / 23598.30` | `7067.74 / 6422.77` | `525.45 / 449.37` | `17770.51 / 16745.53` | `1615.31 / 1221.16` | `27041.58 / 24819.46` | Local only |
| **`v2 05` `local_6w_plus_lan_12w`** | `27262.07 / 25969.77` | `7036.94 / 6598.52` | `871.24 / 599.39` | `19293.80 / 18761.79` | `1729.44 / 1652.46` | `28860.90 / 27501.82` | `126` (`1.18 GiB`) / `252` (`2.35 GiB`) |
| **`v3 05` `local_2w_alone`** | `24978.30 / 23447.20` | `6640.84 / 6157.96` | `578.84 / 500.01` | `17723.42 / 16788.83` | `2166.09 / 1991.26` | `27276.67 / 25371.54` | Local only |
| **`v3 05` `local_2w_plus_lan_12w`** | `21049.23 / 19589.34` | `5828.47 / 5350.77` | `602.24 / 479.04` | `14482.57 / 13755.30` | `1644.71 / 1584.34` | `22654.97 / 21180.02` | `180` (`1.39 GiB`) / `213` (`1.64 GiB`) |
| **`v3 05` `local_6w_alone`** | `19342.39 / 18212.21` | `5693.38 / 5122.56` | `529.39 / 444.25` | `13121.20 / 12656.50` | `1651.88 / 1443.99` | `20889.79 / 19656.20` | Local only |
| **`v3 05` `local_6w_plus_lan_12w`** | `19486.77 / 18328.00` | `5669.40 / 5202.52` | `525.83 / 461.48` | `13294.40 / 12638.23` | `1667.00 / 1247.21` | `21152.97 / 19728.73` | `0 / 0` (cleanly gated out) |
| **`v4 05` `local_2w_alone`** | **`11387.23 / 10949.85`** | `1346.94 / 942.70` | `516.00 / 439.79` | `9430.58 / 9539.89` | `2205.22 / 2223.53` | **`13472.09 / 13032.71`** | Local only |
| **`v4 05` `local_2w_plus_lan_12w`** | **`9259.20 / 8287.51`** | `1398.78 / 886.06` | `507.97 / 403.15` | **`7314.69 / 6995.14`** | `1584.68 / 1575.70` | **`10860.22 / 9863.21`** | **`172` (`1.21 GiB`) / `204` (`1.43 GiB`)** |
| **`v4 05` `local_6w_alone`** | **`6820.44 / 5831.78`** | `1201.87 / 706.36` | `442.60 / 360.90` | **`5201.15 / 4758.67`** | `1552.65 / 1165.21` | **`8373.09 / 6985.78`** | Local only |
| **`v4 05` `local_6w_plus_lan_12w`** | **`6757.47 / 6081.09`** | `1210.59 / 727.49` | `460.70 / 383.67` | **`5086.25 / 4966.02`** | `1596.24 / 1625.31` | **`8356.35 / 7712.35`** | **`0 / 0` (cleanly gated out)** |

### 5.2 Incremental LAN, Worker-Scaling, Same-Slot (`v4 05` vs. `v2 05` & `v3 05`), and Cumulative (`vs. base`) Multipliers

| Comparison (`JOIN_29+30`, `n = 5`) | CAM Cold | CAM Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm | Verify Cold | Verify Warm | E2E Cold | E2E Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2 05` Local Scaling:** `6w` vs. `2w` solo | `1.06x` | `1.09x` | `0.95x` | `1.01x` | `1.15x` | `1.13x` | `1.10x` | `1.12x` | `1.38x` | `1.74x` | `1.08x` | `1.12x` |
| **`v3 05` Local Scaling:** `6w` vs. `2w` solo | `1.29x` | `1.29x` | `1.17x` | `1.20x` | `1.09x` | `1.13x` | `1.35x` | `1.33x` | `1.31x` | `1.38x` | `1.31x` | `1.29x` |
| **`v4 05` Local Scaling:** `6w` vs. `2w` solo | **`1.67x`** | **`1.88x`** | `1.12x` | **`1.33x`** | `1.17x` | **`1.22x`** | **`1.81x`** | **`2.00x`** | **`1.42x`** | **`1.91x`** | **`1.61x`** | **`1.87x`** |
| **`v4 05` LAN Incr:** `2w + 12w` vs. `2w` solo | **`1.23x`** | **`1.32x`** | `0.96x` | **`1.06x`** | **`1.02x`** | **`1.09x`** | **`1.29x`** | **`1.36x`** | **`1.39x`** | **`1.41x`** | **`1.24x`** | **`1.32x`** |
| **`v4 05` LAN Incr:** `6w + 12w` vs. `6w` solo | **`1.01x`** | **`0.96x`** | `0.99x` | `0.97x` | `0.96x` | `0.94x` | `1.02x` | `0.96x` | `0.97x` | `0.72x` | **`1.00x`** | **`0.91x`** |
| **Same-Slot `v4 05` vs. `v2 05` (`2w` solo)** | **`2.37x`** | **`2.36x`** | `4.96x` | `6.91x` | `1.18x` | `1.16x` | `2.08x` | `1.97x` | `1.01x` | `0.95x` | **`2.18x`** | **`2.14x`** |
| **Same-Slot `v4 05` vs. `v2 05` (`2w + 12w`)** | **`2.87x`** | **`3.12x`** | `4.94x` | `7.48x` | `1.70x` | `1.48x` | **`2.57x`** | **`2.68x`** | `1.41x` | `1.42x` | **`2.66x`** | **`2.85x`** |
| **Same-Slot `v4 05` vs. `v2 05` (`6w` solo)** | **`3.72x`** | **`4.05x`** | `5.88x` | `9.09x` | `1.19x` | `1.25x` | **`3.42x`** | **`3.52x`** | `1.04x` | `1.05x` | **`3.23x`** | **`3.55x`** |
| **Same-Slot `v4 05` vs. `v2 05` (`6w + 12w`)** | **`4.03x`** | **`4.27x`** | `5.81x` | `9.07x` | `1.89x` | `1.56x` | **`3.79x`** | **`3.78x`** | `1.08x` | `1.02x` | **`3.45x`** | **`3.57x`** |
| **Same-Slot `v4 05` vs. `v3 05` (`2w + 12w`)** | **`2.27x`** | **`2.36x`** | `4.17x` | `6.04x` | `1.19x` | `1.19x` | **`1.98x`** | **`1.97x`** | `1.04x` | `1.01x` | **`2.09x`** | **`2.15x`** |
| **Same-Slot `v4 05` vs. `v3 05` (`6w + 12w`)** | **`2.88x`** | **`3.01x`** | `4.68x` | `7.15x` | `1.14x` | `1.20x` | **`2.61x`** | **`2.54x`** | `1.04x` | `0.77x` | **`2.53x`** | **`2.56x`** |
| **Cumul vs. `base` (`9128cbc2`) — `v4 05` (`2w+12w`)** | **`8.31x`** | **`9.35x`** | `4.76x` | `7.04x` | `1.79x` | `2.66x` | **`9.48x`** | **`10.05x`** | — | — | — | — |
| **Cumul vs. `base` (`9128cbc2`) — `v4 05` (`6w+12w`)** | **`11.39x`** | **`12.75x`** | `5.50x` | `8.57x` | `1.97x` | `2.79x` | **`13.64x`** | **`14.15x`** | — | — | — | — |
