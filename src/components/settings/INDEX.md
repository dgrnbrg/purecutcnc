# INDEX — src/components/settings/

Machine-local compute settings and pairing UI.

## Files
- `LanComputeDialog.tsx` — Coordinator modal (`LanComputeDialog`) for enabling/configuring machine-local LAN compute helpers (`ws://` daemon endpoints and WebRTC P2P `?worker=1` pairing) plus the standalone `?worker=1` browser Compute Helper view (`LanComputeHelperView`). Zero `.camj` / project store state.
- `LanComputeDialog.css` — theme-token styling (`var(--*)` only, zero color literals) with tablet-friendly `44px` touch targets.
