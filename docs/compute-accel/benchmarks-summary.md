# Compute Acceleration Benchmarks (Relative Multiples)

All figures below are **relative multiples** against baseline (`agentco/compute-accel/base`, `9128cbc2`) or prior generations, measured at `n = 5` timed iterations (+1 warmup) unless noted. Raw millisecond datasets live in [plans/v4-benchmark-and-pr-report.md](plans/v4-benchmark-and-pr-report.md) and [plans/v2-cross-machine-report.md](plans/v2-cross-machine-report.md).

---

## 1. 4-STL CAM Progression (`base` → `v4`, Apple M4 Max)

Equal-weighted averages (geometric mean in parentheses) across `ONLAY_10`, `JOIN_04+05`, `JOIN_29+30`, and `ONLAY_01`.

| Stage vs. `base` (Apple M4 Max) | Overall Cold | Overall Warm | Total Wall-Time (Cold / Warm) |
| :--- | :---: | :---: | :---: |
| **`v2 01`** (WASM SIMD + unified pyramid) | `1.64x` (`1.60x`) | `1.71x` (`1.67x`) | `1.44x` / `1.46x` |
| **`v2 02`** (Multiplexed `<=6w` pool + SAB) | `1.65x` (`1.61x`) | `1.73x` (`1.69x`) | `1.43x` / `1.48x` |
| **`v2 03`** (Parallel CAM + `O(1)` peel + snapshot cache) | `6.98x` (`5.84x`) | `9.69x` (`7.31x`) | `3.82x` / `4.11x` |
| **`v2 04`** (+ Tiled CPU Sim & GPU Replay) | `7.30x` (`6.05x`) | `9.88x` (`7.43x`) | `3.90x` / `4.17x` |
| **`v3 04`** (Pre-`v4` Clipper2 + peel lift) | `6.28x` (`5.67x`) | `8.58x` (`7.08x`) | `4.30x` / `4.70x` |
| **`v4 04`** (Surgical regression & serial-wall pass) | **`11.09x`** (`10.82x`) | **`15.77x`** (`14.85x`) | **`10.13x` / `12.40x`** |

---

## 2. Per-Operation Speedups (`v4 04`, Apple M4 Max)

| Comparison (4-STL Equal-Weighted Avg) | `opRough` (Cold / Warm) | `opRoot` (Cold / Warm) | `opRest` (Cold / Warm) |
| :--- | :---: | :---: | :---: |
| **`v4 04` vs. `base`** | **`2.83x` / `5.19x`** | **`1.90x` / `4.11x`** | **`14.76x` / `17.71x`** |
| **`v4 04` vs. `v2 04`** (same-slot delta) | **`2.64x` / `4.71x`** | `1.03x` / `1.41x` | **`1.94x` / `2.05x`** |
| **`v4 04` vs. `v3 04`** (surgical pass delta) | **`2.72x` / `5.38x`** | `1.17x` / `1.47x` | **`1.85x` / `1.92x`** |

---

## 3. Per-Model 4-STL Speedups (`v4 04` vs. `base`, Apple M4 Max)

| Production STL (`Triangles`) | Overall (Cold / Warm) | `opRough` Warm | `opRoot` Warm | `opRest` Warm |
| :--- | :---: | :---: | :---: | :---: |
| **`ONLAY_10`** (`347k`) | `12.14x` / `21.29x` | `5.14x` | `4.83x` | `23.39x` |
| **`JOIN_04+05`** (`396k`) | `7.41x` / `8.77x` | `3.49x` | `3.33x` | `11.08x` |
| **`JOIN_29+30`** (`750k`) | `11.21x` / `13.05x` | `8.94x` | `2.98x` | `14.54x` |
| **`ONLAY_01`** (`750k`) | `13.61x` / `19.97x` | `3.19x` | `5.31x` | `21.85x` |

---

## 4. Cross-Architecture Comparison (`v2 04` vs. `base`)

Measured before the `v4` pass on two distinct CPU/OS tiers (`v4` Windows desktop re-benchmark pending).

| Machine & Architecture | WASM Tier / Workers | Overall Cold | Overall Warm | `opRest` Warm |
| :--- | :---: | :---: | :---: | :---: |
| **Apple M4 Max** (macOS ARM64, `16` cores) | Relaxed SIMD / `6w` | `3.05x` | `4.97x` | `18.06x` |
| **Intel Core i5-9600K** (Win11 x64, `6` cores) | SIMD128 fallback / `4w` | `1.67x` | `2.33x` | `2.80x` |

*(Note: Table 4 reflects the earlier pre-inch-fix `v2` cross-machine baseline harness; see [plans/v2-cross-machine-report.md](plans/v2-cross-machine-report.md) for methodology.)*

---

## 5. WebGL2 GPU Heightfield Replay vs. CPU (Detail 1200)

| GPU Architecture (Backend) | 4-STL Avg Render | 4-STL Avg Readback (`gl.RED`) | `minTopZ` Parity |
| :--- | :---: | :---: | :---: |
| **Apple M4 Max** (ANGLE Metal, `v4 04`) | **`34.66x`** (`29.50x` geom) | **`34.23x`** (`29.77x` geom) | `100%` exact |
| **NVIDIA RTX 2070 SUPER** (ANGLE D3D11, `v2 04`) | **`48.90x`** | **`47.52x`** | `100%` exact |

---

## 6. Synthetic `B1`–`B8` Matrix (`v4 04`, Apple M4 Max)

| Workload | `v4 04` vs. `base` | `v4 04` vs. `v2 04` | Move Parity |
| :--- | :---: | :---: | :---: |
| `B1` Parallel (`53k`) / `B2` Scallop (`53k`) | `3.07x` / `3.02x` | `1.69x` / `1.54x` | Exact |
| `B3` Waterline (`53k`) / `B4` V-bit 60° WL (`53k`) | `1.92x` / `1.36x` | `1.43x` / `1.08x` | Exact |
| `B5` Undercut Rough (`94k`) / `B8` Cone 401 | `1.74x` / `2.65x` | `1.20x` / `1.11x` | Exact (`B8`) |
| `B6` Sim Replay D1200 / `B7` Sim Verify D1200 | `4.46x` / `3.27x` | `1.01x` / `1.06x` | Exact |
| **Equal-Weighted Avg (`B1`–`B8`)** | **`2.69x`** (`2.52x` geom) | **`1.27x`** (`1.25x` geom) | — |

---

## 7. LAN Cluster Scaling & Amdahl Serial Floor (`JOIN_29+30`, Apple M4 Max Loopback)

Measured over single-host loopback against a `12`-worker daemon; physical two-machine Ethernet/Wi-Fi runs (using `7%` `opRoot` / `8%` `opRest` stepovers) are the next validation step.

| Metric (`JOIN_29+30` Warm, Apple M4 Max) | `v2 05` | `v3 05` | **`v4 05`** |
| :--- | :---: | :---: | :---: |
| Local worker scaling (`6w` vs. `2w` solo CAM) | `1.09x` | `1.29x` | **`1.88x`** (`2.00x` `opRest`) |
| LAN offload (`2w + 12w` vs. `2w` solo CAM) | `1.00x` | `1.20x` | **`1.32x`** (`1.36x` `opRest`) |
| LAN overload guard (`6w + 12w` vs. `6w` solo) | `0.91x` (regressed) | `0.99x` (gated) | **`0.96x`–`1.01x`** (0 blobs sent) |
| Coordinator serial floor reduction (vs. `v2 05`) | `1.00x` | `1.44x` lower | **`6.87x` lower** (`4.77x` vs. `v3`) |
| Cumulative CAM (`2w+12w` / `6w+12w` vs. `base`) | `3.00x` / `2.98x` | `3.96x` / `4.23x` | **`9.35x` / `12.75x`** |
