# INDEX — src/components/viewport3d/

Three.js 3D preview of the CSG-derived model, fixtures, imported model placement tools, and toolpath overlays.

## Files
- `Viewport3D.tsx` — main Three.js 3D preview canvas, toolpath overlay builder, and HUD mount points
- `toolpathOverlay.ts` — shared toolpath layer partitioning, `stockSpaceToolpath` Around wrapping, and line-position chunking
- `toolpathOverlayColors.ts` — 256-entry linear RGB lookup tables (`255` rapid sentinel), auto-hidden mode discovery, and in-place `LineSegments2` `InstancedInterleavedBuffer` color updater (`toolpathOverlayColors.test.ts`)
- `ToolpathInspectionHud.tsx` / `ToolpathInspectionHud.css` — compact inspection mode toggle pills (`Contact angle`, `Stepover`, `Chip load`, `Stock left`) with ramp legend and coarse-pointer `>= 44px` touch targets
- `arrowBatch.ts` — instanced direction arrow shaft/head batching (`arrowBatch.test.ts`)
- `plasmaKerfObjects.ts` — plasma kerf band and pierce markers (`plasmaKerfObjects.test.ts`)
- `orbitControls.ts` / `viewPresets.ts` / `ViewPresetMenu.tsx` — shared camera orbit controls and view preset menu (`orbitControls.test.ts`, `viewPresets.test.ts`)
- `LightControl.tsx` / `lightExposure.ts` — scene exposure slider
- `webglRenderer.ts` / `webglContextGuard.ts` / `WebglStatusOverlay.tsx` — WebGL2 context creation and context-loss handling (`webglContextGuard.test.ts`)
- `ModelAxisDialog.tsx` / `ModelLayFlatDialog.tsx` / `ModelLiftTool.tsx` / `ModelRotateTool.tsx` / `ModelRotationRings.tsx` / `useModelLayFlat.tsx` / `useModelMeshPreview.ts` — imported model 3D placement and lay-flat tools
