# Compute Acceleration Benchmarks (Relative Multiples)

All figures below are **relative multiples** against baseline (`agentco/compute-accel/base`, `9128cbc2`) or prior generations, measured at `n = 5` timed iterations (+1 warmup) unless noted. Raw millisecond datasets live in [plans/v4-benchmark-and-pr-report.md](plans/v4-benchmark-and-pr-report.md) and [plans/v2-cross-machine-report.md](plans/v2-cross-machine-report.md).

---

## 1. 4-STL CAM Progression (`base` → `v5`, Apple M4 Max)

Equal-weighted averages (geometric mean in parentheses) across `ONLAY_10`, `JOIN_04+05`, `JOIN_29+30`, and `ONLAY_01`.

| Stage vs. `base` (Apple M4 Max) | Overall Cold | Overall Warm | Total Wall-Time (Cold / Warm) |
| :--- | :---: | :---: | :---: |
| **`v2 01`** (WASM SIMD + unified pyramid) | `1.64x` (`1.60x`) | `1.71x` (`1.67x`) | `1.44x` / `1.46x` |
| **`v2 02`** (Multiplexed `<=6w` pool + SAB) | `1.65x` (`1.61x`) | `1.73x` (`1.69x`) | `1.43x` / `1.48x` |
| **`v2 03`** (Parallel CAM + `O(1)` peel + snapshot cache) | `6.98x` (`5.84x`) | `9.69x` (`7.31x`) | `3.82x` / `4.11x` |
| **`v2 04`** (+ Tiled CPU Sim & GPU Replay) | `7.30x` (`6.05x`) | `9.88x` (`7.43x`) | `3.90x` / `4.17x` |
| **`v3 04`** (Pre-`v4` Clipper2 + peel lift) | `6.28x` (`5.67x`) | `8.58x` (`7.08x`) | `4.30x` / `4.70x` |
| **`v4 04`** (Surgical regression & serial-wall pass) | `11.09x` (`10.82x`) | `15.77x` (`14.85x`) | `10.13x` / `12.40x` |
| **`v5 04`** (Deferred ball-contact offload, parallel SAB heightmap & shared SoA; `ed1e0dbd` / Tier A+B `0597026b`) | **`12.07x`** (`11.69x`) | **`17.34x`** (`16.42x`) | **`11.10x` / `14.24x`** |
| **`v5 04` vs. `v4 04`** *(Incremental delta)* | **`1.08x`** (`1.08x`) | **`1.11x`** (`1.11x`) | **`1.10x` / `1.15x`** |

---

## 2. Per-Operation Speedups (`v4 04`, Apple M4 Max)

| Comparison (4-STL Equal-Weighted Avg) | `opRough` (Cold / Warm) | `opRoot` (Cold / Warm) | `opRest` (Cold / Warm) |
| :--- | :---: | :---: | :---: |
| **`v4 04` vs. `base`** | **`2.83x` / `5.19x`** | **`1.90x` / `4.11x`** | **`14.76x` / `17.71x`** |
| **`v4 04` vs. `v2 04`** (same-slot delta) | **`2.64x` / `4.71x`** | `1.03x` / `1.41x` | **`1.94x` / `2.05x`** |
| **`v4 04` vs. `v3 04`** (surgical pass delta) | **`2.72x` / `5.38x`** | `1.17x` / `1.47x` | **`1.85x` / `1.92x`** |

---

## 3. Per-Model 4-STL Speedups (`v5 04` vs. `base` and `v5 04` vs. `v4 04`, Apple M4 Max)

| Production STL (`Triangles`) | `v5 04` vs. `base` (Cold / Warm) | `v5 04` vs. `v4 04` (Cold / Warm) | Move Parity vs. `v4 04` |
| :--- | :---: | :---: | :---: |
| **`ONLAY_10`** (`347k`) | **`12.34x` / `20.94x`** | `1.02x` / `0.98x` | Exact (`100%`) |
| **`JOIN_04+05`** (`396k`) | **`7.54x` / `9.34x`** | `1.02x` / `1.07x` | Exact (`100%`) |
| **`JOIN_29+30`** (`750k`) | **`13.26x` / `16.36x`** | **`1.18x` / `1.25x`** | Exact (`100%`) |
| **`ONLAY_01`** (`750k`) | **`15.15x` / `22.71x`** | `1.11x` / `1.14x` | Exact (`100%`) |
| **Equal-Weighted Avg (Geom)** | **`12.07x` (`11.69x`) / `17.34x` (`16.42x`)** | **`1.08x` (`1.08x`) / `1.11x` (`1.11x`)** | **Exact (`100%`)** |

### 3.1 Tier A + Tier B (`B1`–`B4`) Final `n = 5` Verification (`0597026b` vs. `73979309` & `00a068b6`, Apple M4 Max)

Sequential uncontended `n = 5` verification of final Stream `04` (`0597026b`) against pre-simplification `73979309` and pre-Tier-A/B `00a068b6` confirmed **`100%` exact move-count parity** across all 4 CAM STLs and all `B1`–`B8` matrix workloads, **`100%` exact `gpuMinTopZ` parity**, and slightly faster overall CAM wall-time (`-2.44%` Cold / `-1.04%` Warm vs. `73979309`; `-1.37%` Cold / `-0.99%` Warm vs. `00a068b6`):

| Workload (`n = 5`, M4 Max) | `0597026b` Median | Delta vs. `73979309` | Delta vs. `00a068b6` | Parity |
| :--- | :---: | :---: | :---: | :---: |
| **`ONLAY_10`** (Cold / Warm) | `875.27 ms` / `525.27 ms` | `-6.88%` / `-0.18%` | `+2.46%` / `+1.31%` | Exact (`1,811 / 3,550 / 32,085`) |
| **`JOIN_04+05`** (Cold / Warm) | `5,779.83 ms` / `5,016.34 ms` | `-2.36%` / `-1.37%` | `-2.80%` / `-1.12%` | Exact (`10,996 / 47,231 / 423,075`) |
| **`JOIN_29+30`** (Cold / Warm) | `5,693.62 ms` / `4,687.04 ms` | `-1.18%` / `-0.71%` | `-0.66%` / `-1.31%` | Exact (`9,745 / 26,869 / 553,196`) |
| **`ONLAY_01`** (Cold / Warm) | `1,982.06 ms` / `1,243.54 ms` | `-4.14%` / `-1.35%` | `-0.84%` / `-0.24%` | Exact (`2,826 / 10,956 / 79,713`) |
| **4-STL CAM Avg (Wall Sum)** | `14,330.8 ms` / `11,472.2 ms` | **`1.04x` / `1.01x`** (`-2.44%` / `-1.04%`) | **`1.01x` / `1.00x`** (`-1.37%` / `-0.99%`) | **Exact (`100%`)** |
| **`B1`–`B5`, `B7`–`B8` Matrix** | `38.55`–`741.37 ms` | `-0.10%` to `-13.69%` | `-5.93%` to `+0.74%` | Exact (`B1`–`B8`) |
| **`B6` Sim Replay D1200** | `451.17 ms` (`256.59` / `256.04 ms` steady) | `+58.93%` median (`~-9.8%` steady) | `+58.53%` median (`~-10.0%` steady) | Exact (`58,973` moves) |
| **GPU Replay (`0597026b` vs. local CPU)** | `29.28x` render / `28.19x` readback avg | Within Metal `n=5` variance (`29.50x` / `29.27x`) | Within Metal `n=5` variance (`31.04x` / `31.02x`) | Exact `gpuMinTopZ` (`4/4`) |

*(Note: `B6_53k_sim_replay_d1200` showed cold-pool bimodal warmup over its 5 sequential samples `[535.53, 483.91, 451.17, 256.59, 256.04] ms`, settling at `256.59` / `256.04 ms` once workers were warm vs. `283.88 ms` on `73979309` and `284.60 ms` on `00a068b6`.)*

---

## 4. Cross-Architecture Comparison (`v4 04` vs. Matched `base`)

100% matched move-count parity across macOS ARM64 (`n = 5`) and Windows 11 x64 (`n = 5` `v4 04` vs. `n = 3` matched `base`).

| Machine & Architecture | Workers / SIMD | Overall Cold (Avg / Wall) | Overall Warm (Avg / Wall) | `opRough` / `opRoot` / `opRest` Warm |
| :--- | :---: | :---: | :---: | :---: |
| **Apple M4 Max** (macOS ARM64, `16` cores) | `6w` / Relaxed | **`11.09x` / `10.13x`** | **`15.77x` / `12.40x`** | `5.19x` / `4.11x` / `17.71x` |
| **Intel Core i5-9600K** (Win11 x64, `6` cores) | `4w` / Relaxed | **`10.71x` / `9.82x`** | **`13.56x` / `11.06x`** | `4.89x` / `4.51x` / `14.96x` |

---

## 5. WebGL2 GPU Heightfield Replay vs. Local CPU (`v5 04` M4 Max / `v4 04` RTX 2070 SUPER, Detail 1200)

| GPU Architecture (Backend) | 4-STL Avg Render | 4-STL Avg Readback (`gl.RED`) | `minTopZ` Parity |
| :--- | :---: | :---: | :---: |
| **Apple M4 Max** (ANGLE Metal, **`v5 04`**) | **`33.40x`** (`28.41x` geom) | **`34.03x`** (`29.35x` geom) | `100%` exact |
| **NVIDIA RTX 2070 SUPER** (ANGLE D3D11) | **`84.85x`** (`154.19x` peak) | **`88.00x`** (`147.70x` peak) | `100%` exact |

---

## 6. Synthetic `B1`–`B8` Matrix (`v5 04` M4 Max / `v4 04` i5-9600K vs. `base`)

| Workload | Apple M4 Max (`6w`, `v5 04`) | Intel Core i5-9600K (`4w`, `v4 04`) | Move Parity |
| :--- | :---: | :---: | :---: |
| `B1` Parallel (`53k`) / `B2` Scallop (`53k`) | `3.30x` / `3.21x` | `2.58x` / `2.77x` | Exact |
| `B3` Waterline (`53k`) / `B4` V-bit 60° WL (`53k`) | `2.04x` / `1.32x` | `1.80x` / `1.31x` | Exact |
| `B5` Undercut Rough (`94k`) / `B8` Cone 401 | `1.67x` / `2.78x` | `1.34x` / `2.13x` | Exact (`B8`) |
| `B6` Sim Replay D1200 / `B7` Sim Verify D1200 | `4.35x` / `3.36x` | `2.03x` / `2.06x` | Exact |
| **Equal-Weighted Avg (`B1`–`B8`)** | **`2.75x`** (`2.58x` geom) | **`2.00x`** (`1.94x` geom) | — |

---

## 7. LAN Cluster Scaling & Bidirectional Physical Gigabit LAN (`JOIN_29+30`)

### 7.1 Loopback Amdahl Progression (`12%` `opRoot` / `15%` `opRest`, Apple M4 Max)

| Metric (`JOIN_29+30` Warm, Apple M4 Max Loopback) | `v2 05` | `v3 05` | **`v4 05`** |
| :--- | :---: | :---: | :---: |
| Local worker scaling (`6w` vs. `2w` solo CAM) | `1.09x` | `1.29x` | **`1.88x`** (`2.00x` `opRest`) |
| LAN offload (`2w + 12w` vs. `2w` solo CAM) | `1.00x` | `1.20x` | **`1.32x`** (`1.36x` `opRest`) |
| LAN overload guard (`6w + 12w` vs. `6w` solo) | `0.91x` (regressed) | `0.99x` (gated) | **`0.96x`–`1.01x`** (`0` blobs) |
| Coordinator serial floor reduction (vs. `v2 05`) | `1.00x` | `1.44x` lower | **`6.87x` lower** (`4.77x` vs. `v3`) |

### 7.2 Bidirectional Physical Gigabit LAN (`7%` `opRoot` / `8%` `opRest`, `1.23M` Moves)

100% exact cross-OS (`Win11 x64` ↔ `macOS ARM64`) move-count and Verify cell parity across every run.

| Direction & Config (`v4 05` Physical LAN) | CAM Cold / Warm | `opRough` / `opRoot` / `opRest` Warm | Verify Warm | E2E Warm |
| :--- | :---: | :---: | :---: | :---: |
| **Desktop `i5-9600K` `2w` → `M4 Max` `12w`** vs. `2w` solo | `0.96x` / **`1.10x`** | `1.22x` / `1.10x` / `1.09x` | `0.94x` | **`1.06x`** |
| **Desktop `i5-9600K` `4w` → `M4 Max` `12w`** vs. `4w` solo | `0.91x` / `0.93x` | `0.99x` / `0.97x` / `0.92x` | **`1.07x`** | `0.96x` |
| **Laptop `M4 Max` `2w` → `i5-9600K` `6w`** vs. `2w` solo | `0.98x` / `0.98x` | gated (`0` blobs) | `1.11x` | **`1.01x`** |
| **Laptop `M4 Max` `6w` → `i5-9600K` `6w`** vs. `6w` solo | **`1.01x` / `1.00x`** | gated (`0` blobs) | `0.82x` | `0.96x` |
| **Local scaling on `1.23M` moves** (`M4 6w/2w` \| `i5 4w/2w`) | `1.73x` \| `1.45x` | `M4` Warm: **`1.83x`** (`1.94x` Rest) | — | `i5` Warm: **`1.57x`** |
