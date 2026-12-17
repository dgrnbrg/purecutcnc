# INDEX — src/components/settings/

Machine-local compute settings and pairing UI.

## Files
- `LanComputeDialog.tsx` — Coordinator modal (`LanComputeDialog`) for enabling/configuring machine-local LAN compute helpers (`ws://` / `wss://` daemon endpoints with base64url auth tokens and WebRTC P2P `?worker=1` 6-digit PIN pairing) plus the standalone `?worker=1` browser Compute Helper view (`LanComputeHelperView`). Zero `.camj` / project store state; imports no `.css` files (styling lives in `src/styles/lan-compute.css` imported from `src/index.css`) so Node ESM test imports never fail. Initializes WASM SIMD (`initMeshSimdWasm`) and registers both surface-parallel and tiled-simulation/verify kernels.
