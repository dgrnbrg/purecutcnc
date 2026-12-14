# Cross-Machine & Bidirectional LAN Benchmark Guide (`compute-accel-v2`)

**Benchmark Branch (`dgrnbrg/purecutcnc`):** `agentco/compute-accel-v2/bench-harness` (branched off Stream 05 `e2e70bb6` so PRs `#47`–`#51` stay clean)  
**Harness Entrypoint:** [`bench-compute-accel-v2.ts`](bench-compute-accel-v2.ts) | **Worker Daemon:** [`lan-worker-daemon.ts`](lan-worker-daemon.ts)

---

## 1. How Communication & Sequencing Work

1. **Direct Node-to-Node WebSocket (`ws://<LAN-IP>:48720`) — No Browser Click Required:**
   - For reproducible CLI benchmarks between two computers, they pair directly over TCP port `48720` via [`lan-worker-daemon.ts`](lan-worker-daemon.ts) using a shared `--token`. No browser copy-paste is needed.
   - `--suite gpu` automatically launches headless Playwright Chromium with hardware WebGL2 enabled to measure real GPU heightfield replay and Dual-GPU Optimus `UNMASKED_RENDERER_WEBGL` routing (both main thread and Web Worker `OffscreenCanvas`).
2. **Do NOT Run Both Suites Simultaneously — Take Turns Against an Idle Daemon:**
   - [`lan-worker-daemon.ts`](lan-worker-daemon.ts) uses **`0%` CPU while idle**. If both machines ran their CPU-saturating local benchmarks at the exact same time, the remote worker's cores would be 100% busy when offload batches arrive.
   - Instead:
     1. **Start `lan-worker-daemon.ts` on Machine A (Mac M4 Max, `192.168.20.146`)** and leave Machine A idle.
     2. **Run the Agent Prompt below on Machine B**: it benchmarks `base` (`9128cbc2`) vs `v2` locally (`--suite cam,matrix,gpu`), benchmarks **Machine B -> Machine A** LAN offload (`--suite lan`), prints Machine B's LAN IP, and leaves Machine B's own `lan-worker-daemon.ts` running idle.
     3. **Run the flipped command on Machine A -> Machine B** while Machine B sits idle.

Make sure the 4 production STLs (`ONLAY_10.stl`, `JOIN_04+05.stl`, `JOIN_29+30.stl`, and `ONLAY_01 (2).stl` or `ONLAY_01.stl`) are copied onto Machine B (e.g. `~/Downloads`) and that TCP port `48720` is allowed through any local firewall on the LAN.

---

## 2. Step 1 — Start the Idle Daemon on Machine A (Mac M4 Max)

Run in a terminal on Machine A (`192.168.20.146` — run `npx tsx scripts/bench-compute-accel-v2.ts --print-lan-ips` if your DHCP IP ever changes):

```bash
npx tsx scripts/lan-worker-daemon.ts \
  --host 0.0.0.0 \
  --port 48720 \
  --token purecut-lan-bench-v2-token
```

Keep that terminal open and leave Machine A idle while Machine B runs Step 2.

---

## 3. Step 2 — Ready-to-Paste Prompt for the Agent on Machine B

````markdown
Run the PureCutCNC `compute-accel-v2` local (`base` vs `v2`) and outbound LAN offload benchmark suite on this machine, then leave `lan-worker-daemon.ts` running idle so the Mac (`192.168.20.146`) can run the flipped LAN benchmark against this machine.

### Guardrails
- Never push anything to `PureCutCNC/purecutcnc` (`upstream`) and do not modify existing branches.
- Fetch from `https://github.com/dgrnbrg/purecutcnc.git` (add a `dgrnbrg` remote if `origin` points elsewhere, and never touch existing uncommitted work).

### Steps to Execute
1. **Set up isolated worktrees for `v2` (`bench-harness`) and `base` (`9128cbc2`)**:
   - Fetch `agentco/compute-accel/base` and `agentco/compute-accel-v2/bench-harness` from `https://github.com/dgrnbrg/purecutcnc.git`.
   - Create two clean worktrees outside the primary checkout:
     - `<worktrees-dir>/compute-accel-v2-bench-harness` checked out at `agentco/compute-accel-v2/bench-harness` (read `scripts/compute-accel-v2-bench-guide.md` once checked out!)
     - `<worktrees-dir>/compute-accel-base` checked out at `agentco/compute-accel/base` (`9128cbc2`)
   - Ensure `node_modules` is installed in `compute-accel-v2-bench-harness` (`npm ci` if not symlinkable from an existing checkout with matching `package-lock.json`, and `npx playwright install chromium` if Playwright Chromium is not installed yet), and symlink or install `node_modules` in `compute-accel-base`.
   - Locate the directory containing `ONLAY_10.stl`, `JOIN_04+05.stl`, `JOIN_29+30.stl`, and `ONLAY_01 (2).stl` (check `~/Downloads` first; ask me for the folder path only if they are not in `~/Downloads`).

2. **Print this machine's hardware & LAN IPv4 addresses**:
   ```bash
   cd <worktrees-dir>/compute-accel-v2-bench-harness
   npx tsx scripts/bench-compute-accel-v2.ts --print-lan-ips
   ```

3. **Run the local `base` (`9128cbc2`) benchmark (`n = 5` Cold/Warm CAM, `B1`–`B8` Matrix, CPU Replay D1200)**:
   ```bash
   npx tsx scripts/bench-compute-accel-v2.ts \
     --repo <worktrees-dir>/compute-accel-base \
     --suite cam,matrix,gpu \
     --stl-dir <stl-dir> \
     --label <hostname>-base \
     --out <worktrees-dir>/results_<hostname>_base.json
   ```

4. **Run the local `v2` (`bench-harness`) benchmark (`n = 5` Cold/Warm CAM, `B1`–`B8` Matrix, Hardware WebGL2 GPU Replay D1200) and compare vs `base`**:
   ```bash
   npx tsx scripts/bench-compute-accel-v2.ts \
     --suite cam,matrix,gpu \
     --stl-dir <stl-dir> \
     --label <hostname>-v2 \
     --compare <worktrees-dir>/results_<hostname>_base.json \
     --out <worktrees-dir>/results_<hostname>_v2.json
   ```

5. **Run Outbound LAN Offload (`This Machine` -> `Mac @ 192.168.20.146:48720`)**:
   ```bash
   npx tsx scripts/bench-compute-accel-v2.ts \
     --suite lan \
     --stl-dir <stl-dir> \
     --local-workers 2,4 \
     --lan-url ws://192.168.20.146:48720 \
     --lan-token purecut-lan-bench-v2-token \
     --label <hostname>-to-mac-lan \
     --out <worktrees-dir>/results_<hostname>_to_mac_lan.json
   ```

6. **Start `lan-worker-daemon.ts` on `0.0.0.0:48720` for the Flipped Run (`Mac` -> `This Machine`)**:
   - Launch `npx tsx scripts/lan-worker-daemon.ts --host 0.0.0.0 --port 48720 --token purecut-lan-bench-v2-token` in the background (verify it emits `{"event":"listening",...}`).
   - Report back:
     1. This machine's LAN IPv4 address (and confirm port `48720` is listening),
     2. Main-thread and Web-Worker `UNMASKED_RENDERER_WEBGL` + `EXT_float_blend` from `results_<hostname>_v2.json`,
     3. The `v2 vs. base` CAM Cold/Warm table (with 4-STL equal-weighted averages), `B1`–`B8` speedups, WebGL2 GPU Replay Render/Readback speedups, and Outbound LAN (`local_2w/4w/default` alone vs `+ Mac LAN`) results compared against Section 5 of `scripts/compute-accel-v2-bench-guide.md`, plus paths to all three `.json` files.
````

---

## 4. Step 3 — Run the Flipped LAN Offload (`Mac` -> `Machine B`)

Once Machine B finishes Step 2, leaves its daemon listening, and reports its `<MACHINE-B-LAN-IP>`, run on Machine A:

```bash
npx tsx scripts/bench-compute-accel-v2.ts \
  --suite lan \
  --stl-dir ~/Downloads \
  --local-workers 2,4 \
  --lan-url ws://<MACHINE-B-LAN-IP>:48720 \
  --lan-token purecut-lan-bench-v2-token \
  --label mac-to-other-lan \
  --out results_mac_to_other_lan.json
```

---

## 5. Reference Baseline: Apple M4 Max (`16` Cores, `48 GiB` RAM, `n = 5`)

### 5.1 M4 Max Cumulative `Stream 04/05` (`v2`) vs. `base` (`9128cbc2`) — 4-STL CAM

| Job (`Triangles`) | Overall Cold | Overall Warm | Rough Cold | Rough Warm | Root Cold | Root Warm | Rest Cold | Rest Warm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (`346,554`) | `3.59x` (`451.3 ms`) | `7.02x` (`203.5 ms`) | `1.35x` (`164.3`) | `1.09x` (`64.9`) | `1.64x` (`129.1`) | `2.72x` (`75.7`) | `7.16x` (`166.4`) | `18.01x` (`63.8`) |
| `JOIN_04+05` (`396,430`) | `2.32x` (`5286.6 ms`) | `2.64x` (`4519.4 ms`) | `0.94x` (`4151.0`) | `0.98x` (`3791.2`) | `2.47x` (`486.5`) | `3.12x` (`340.8`) | `11.19x` (`647.8`) | `17.52x` (`408.6`) |
| `JOIN_29+30` (`750,000`) | `3.53x` (`9361.3 ms`) | `3.62x` (`8888.7 ms`) | `1.06x` (`6236.3`) | `1.03x` (`6001.1`) | `1.84x` (`492.1`) | `2.51x` (`422.7`) | `9.70x` (`2624.3`) | `10.16x` (`2450.8`) |
| `ONLAY_01` (`749,998`) | `2.77x` (`1131.5 ms`) | `6.60x` (`406.6 ms`) | `1.35x` (`514.7`) | `1.16x` (`159.3`) | `1.38x` (`303.1`) | `2.81x` (`171.0`) | `6.25x` (`322.3`) | `26.54x` (`76.1`) |
| **Equal-Weighted Avg** | **`3.05x`** | **`4.97x`** | **`1.18x`** | **`1.07x`** | **`1.83x`** | **`2.79x`** | **`8.58x`** | **`18.06x`** |

### 5.2 M4 Max Metal WebGL2 GPU Heightfield Replay (Detail 1200, `MoveTable` Included)

| Job (`Grid`, `Moves`) | `base` CPU Replay | `v2` Render-Only | `v2` `gl.RED` Readback | Render Speedup | Readback Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ONLAY_10` (`1200x1200`, `6,868`) | `1000.6 ms` | `16.8 ms` | `37.5 ms` | **`59.56x`** | **`26.68x`** |
| `JOIN_04+05` (`1200x179`, `72,978`) | `145.9 ms` | `9.1 ms` | `24.5 ms` | **`16.03x`** | **`5.96x`** |
| `JOIN_29+30` (`1200x113`, `144,038`) | `708.2 ms` | `17.5 ms` | `49.4 ms` | **`40.47x`** | **`14.34x`** |
| `ONLAY_01` (`275x1200`, `13,760`) | `123.8 ms` | `5.9 ms` | `10.5 ms` | **`20.98x`** | **`11.79x`** |
| **Equal-Weighted Avg** | **`494.6 ms`** | **`12.3 ms`** | **`30.5 ms`** | **`34.26x`** | **`14.69x`** |
