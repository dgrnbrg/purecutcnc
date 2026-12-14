/**
 * Copyright 2026 Franja (Frank) Povazanj
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * Shaders and scalar GLSL helpers for the view-dependent WebGL2 256×256
 * `gl_FragDepth` zoom tile cache (issue #1208).
 *
 * `ZOOM_TILE_SCALAR_GLSL` stays strictly inside the scalar subset compiled by
 * `glslScalar.testSupport.ts` so headless unit tests run the exact GPU
 * coordinate, depth-encoding, activation, and skirt-stitching math.
 */

import * as THREE from 'three'
import { sceneLightUniforms } from '../sceneLighting'
import { DEPTH_DARKEN_GLSL, LIGHTING_GLSL } from './heightfieldShader'
import { MOVE_TABLE_MAX_TOOLS } from './moveTable'
import { MOVE_TABLE_TEXTURE_WIDTH, WINNER_CUT_GLSL } from './winnerShader'

/** Resolution along each axis of one GPU zoom tile (`256 × 256` texels). */
export const ZOOM_TILE_RESOLUTION = 256
/** Coarse base grid cells spanned per zoom tile along X and Y (matches `TileSegmentArena.tileCells`). */
export const ZOOM_TILE_CELLS = 16
/** Maximum resident GPU zoom tiles in the LRU cache (`32 × 512 KiB = 16 MiB` R32F + R32UI). */
export const ZOOM_TILE_MAX_RESIDENT = 32
/** Minimum screen pixels per base grid cell required to activate zoom tile refinement. */
export const ZOOM_TILE_MIN_PIXELS_PER_CELL = 3

/**
 * Scalar GLSL helpers shared between the GPU stamper, the Three.js display
 * shader, and headless Node tests (`glslScalar.testSupport.ts`).
 */
export const ZOOM_TILE_SCALAR_GLSL = /* glsl */ `
  float zoomTileTexelWorldCoord(int texelIndex, int resolution, float tileOrigin, float tileSpan) {
    float denom = float(max(resolution - 1, 1));
    return tileOrigin + (float(texelIndex) / denom) * tileSpan;
  }

  float zoomTileCutDepth(float cutZ, float stockBottomZ, float stockTopZ) {
    float span = max(stockTopZ - stockBottomZ, 0.000001);
    return clamp((cutZ - stockBottomZ) / span, 0.0, 1.0);
  }

  float zoomTileDepthToHeight(float depth, float stockBottomZ, float stockTopZ) {
    float span = max(stockTopZ - stockBottomZ, 0.000001);
    return stockBottomZ + clamp(depth, 0.0, 1.0) * span;
  }

  bool zoomTileShouldCut(float cutZ, float stockTopZ) {
    return cutZ < stockTopZ && cutZ < 1.0e29;
  }

  float zoomTileSkirtHeight(float surfaceZ, float stockBottomZ, float skirtDepth) {
    if (surfaceZ <= stockBottomZ + 0.000001) {
      return stockBottomZ;
    }
    return max(stockBottomZ, surfaceZ - max(skirtDepth, 0.0));
  }

  float zoomTilePixelsPerCell(float cellSize, float cameraDist, float tanHalfFov, float viewportHeight) {
    float worldPerPixel = (2.0 * max(cameraDist, 0.0001) * max(tanHalfFov, 0.0001)) / max(viewportHeight, 1.0);
    return cellSize / max(worldPerPixel, 0.000001);
  }

  float zoomTileSubCellDensity(int tileResolution, int tileCells) {
    return float(max(tileResolution - 1, 1)) / float(max(tileCells, 1));
  }
`

const MOVE_TABLE_LOOKUP_GLSL = /* glsl */ `
  vec4 zoomMoveTableTexel(int texel) {
    int row = texel / ${MOVE_TABLE_TEXTURE_WIDTH};
    return texelFetch(uMoveTable, ivec2(texel - row * ${MOVE_TABLE_TEXTURE_WIDTH}, row), 0);
  }
`

/** Instanced per-move quad vertex shader for the WebGL2 FBO stamper. */
export const ZOOM_TILE_STAMP_VERTEX_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  precision highp int;

  in vec2 aCorner;
  in float aMoveIndex;

  uniform highp sampler2D uMoveTable;
  uniform vec4 uMoveTools[${MOVE_TABLE_MAX_TOOLS}];
  uniform int uMoveCurrent;
  uniform float uMoveElapsed;
  uniform vec2 uTileOrigin;
  uniform vec2 uTileActiveSize;
  uniform int uTileResolution;

  flat out int vMoveIndex;

  ${MOVE_TABLE_LOOKUP_GLSL}

  void main() {
    int moveIdx = int(aMoveIndex + 0.5);
    vMoveIndex = moveIdx;
    if (moveIdx < 0 || moveIdx > uMoveCurrent) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    vec4 from = zoomMoveTableTexel(2 * moveIdx);
    vec4 to = zoomMoveTableTexel(2 * moveIdx + 1);
    vec4 tool = uMoveTools[clamp(int(from.w + 0.5), 0, ${MOVE_TABLE_MAX_TOOLS - 1})];
    float maxT = moveIdx == uMoveCurrent ? uMoveElapsed : 1.0;

    vec2 endXY = mix(from.xy, to.xy, maxT);
    vec2 activeSize = max(uTileActiveSize, vec2(1e-6));
    float maxStep = max(activeSize.x, activeSize.y) / float(max(uTileResolution - 1, 1));
    float reach = tool.y + maxStep * 1.5;

    vec2 aabbMin = min(from.xy, endXY) - vec2(reach);
    vec2 aabbMax = max(from.xy, endXY) + vec2(reach);
    vec2 sheetPos = mix(aabbMin, aabbMax, aCorner);

    vec2 uv = (sheetPos - uTileOrigin) / activeSize;
    vec2 texelPos = uv * float(max(uTileResolution - 1, 1)) + 0.5;
    vec2 ndc = (texelPos / float(uTileResolution)) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
  }
`

/** WebGL2 MRT + `gl_FragDepth` (`GL_LESS`) stamper fragment shader (`R32F` height + `R32UI` winner). */
export const ZOOM_TILE_STAMP_FRAGMENT_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  precision highp int;

  uniform highp sampler2D uMoveTable;
  uniform vec4 uMoveTools[${MOVE_TABLE_MAX_TOOLS}];
  uniform vec4 uMoveToolAux[${MOVE_TABLE_MAX_TOOLS}];
  uniform int uMoveCurrent;
  uniform float uMoveElapsed;
  uniform vec2 uTileOrigin;
  uniform vec2 uTileActiveSize;
  uniform int uTileResolution;
  uniform float uStockBottomZ;
  uniform float uStockTopZ;

  flat in int vMoveIndex;

  layout(location = 0) out float outHeight;
  layout(location = 1) out uint outWinner;

  ${MOVE_TABLE_LOOKUP_GLSL}
  ${ZOOM_TILE_SCALAR_GLSL}
  ${WINNER_CUT_GLSL}

  void main() {
    if (vMoveIndex < 0 || vMoveIndex > uMoveCurrent) {
      discard;
    }
    ivec2 texel = clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), ivec2(uTileResolution - 1));
    float px = zoomTileTexelWorldCoord(texel.x, uTileResolution, uTileOrigin.x, uTileActiveSize.x);
    float py = zoomTileTexelWorldCoord(texel.y, uTileResolution, uTileOrigin.y, uTileActiveSize.y);

    vec4 from = zoomMoveTableTexel(2 * vMoveIndex);
    vec4 to = zoomMoveTableTexel(2 * vMoveIndex + 1);
    int slot = clamp(int(from.w + 0.5), 0, ${MOVE_TABLE_MAX_TOOLS - 1});
    vec4 tool = uMoveTools[slot];
    vec4 aux = uMoveToolAux[slot];
    float maxT = vMoveIndex == uMoveCurrent ? uMoveElapsed : 1.0;

    float cut = winnerCutZAux(
      from.x, from.y, from.z,
      to.x, to.y, to.z,
      tool.x, tool.y, tool.z, tool.w, aux.x, aux.y,
      px, py, uStockBottomZ, maxT
    );
    if (!zoomTileShouldCut(cut, uStockTopZ)) {
      discard;
    }
    gl_FragDepth = zoomTileCutDepth(cut, uStockBottomZ, uStockTopZ);
    outHeight = cut;
    outWinner = uint(vMoveIndex);
  }
`

/** Fullscreen quad vertex shader used to seed the shared depth buffer on incremental stamps. */
export const ZOOM_TILE_DEPTH_SEED_VERTEX_GLSL = /* glsl */ `#version 300 es
  precision highp float;

  in vec2 aCorner;

  void main() {
    gl_Position = vec4(aCorner * 2.0 - 1.0, 0.0, 1.0);
  }
`

/** Restores `gl_FragDepth` from a resident tile's `R32F` height texture for incremental `GL_LESS` stamping. */
export const ZOOM_TILE_DEPTH_SEED_FRAGMENT_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  precision highp int;

  uniform highp sampler2D uTileHeight;
  uniform int uTileResolution;
  uniform float uStockBottomZ;
  uniform float uStockTopZ;

  ${ZOOM_TILE_SCALAR_GLSL}

  void main() {
    ivec2 texel = clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), ivec2(uTileResolution - 1));
    float h = texelFetch(uTileHeight, texel, 0).r;
    gl_FragDepth = zoomTileCutDepth(h, uStockBottomZ, uStockTopZ);
  }
`

const ZOOM_TILE_DISPLAY_VERTEX_GLSL = /* glsl */ `
  uniform highp sampler2D uTileHeight;
  uniform vec2 uTileOrigin;
  uniform vec2 uTileActiveSize;
  uniform int uTileResolution;
  uniform float uStockBottomZ;
  uniform float uSkirtDepth;

  out vec2 vSheet;
  out vec2 vTexelPos;
  out float vHeight;
  out float vSurfaceHeight;
  out float vIsSkirt;
  out vec2 vSkirtOutward;

  ${ZOOM_TILE_SCALAR_GLSL}

  void main() {
    int ix = int(position.x + 0.5);
    int iy = int(position.y + 0.5);
    float surfaceH = texelFetch(uTileHeight, ivec2(ix, iy), 0).r;
    float isSkirt = position.z;
    float y = isSkirt > 0.5 ? zoomTileSkirtHeight(surfaceH, uStockBottomZ, uSkirtDepth) : surfaceH;
    float px = zoomTileTexelWorldCoord(ix, uTileResolution, uTileOrigin.x, uTileActiveSize.x);
    float pz = zoomTileTexelWorldCoord(iy, uTileResolution, uTileOrigin.y, uTileActiveSize.y);

    vec2 outward = vec2(0.0);
    if (ix == 0) outward.x = -1.0;
    else if (ix == uTileResolution - 1) outward.x = 1.0;
    if (iy == 0) outward.y = -1.0;
    else if (iy == uTileResolution - 1) outward.y = 1.0;

    vSheet = vec2(px, pz);
    vTexelPos = position.xy;
    vHeight = y;
    vSurfaceHeight = surfaceH;
    vIsSkirt = isSkirt;
    vSkirtOutward = outward;

    gl_Position = projectionMatrix * modelViewMatrix * vec4(px, y, pz, 1.0);
  }
`

const ZOOM_TILE_DISPLAY_FRAGMENT_GLSL = /* glsl */ `
  uniform highp sampler2D uTileHeight;
  uniform highp usampler2D uTileWinner;
  uniform highp sampler2D uMoveTable;
  uniform vec4 uMoveTools[${MOVE_TABLE_MAX_TOOLS}];
  uniform vec4 uMoveToolAux[${MOVE_TABLE_MAX_TOOLS}];
  uniform int uMoveCount;
  uniform int uMoveCurrent;
  uniform float uMoveElapsed;
  uniform vec2 uTileActiveSize;
  uniform int uTileResolution;
  uniform vec3 uColor;
  uniform float uStockBottomZ;
  uniform float uStockTopZ;

  in vec2 vSheet;
  in vec2 vTexelPos;
  in float vHeight;
  in float vSurfaceHeight;
  in float vIsSkirt;
  in vec2 vSkirtOutward;

  out vec4 fragColor;

  ${LIGHTING_GLSL}
  ${DEPTH_DARKEN_GLSL}
  ${WINNER_CUT_GLSL}
  ${MOVE_TABLE_LOOKUP_GLSL}

  float zoomTileEntryCut(int entry, vec2 p, float bottom) {
    vec4 from = zoomMoveTableTexel(2 * entry);
    vec4 to = zoomMoveTableTexel(2 * entry + 1);
    int slot = clamp(int(from.w + 0.5), 0, ${MOVE_TABLE_MAX_TOOLS - 1});
    vec4 tool = uMoveTools[slot];
    vec4 aux = uMoveToolAux[slot];
    float maxT = entry == uMoveCurrent ? uMoveElapsed : 1.0;
    return winnerCutZAux(from.x, from.y, from.z, to.x, to.y, to.z, tool.x, tool.y, tool.z, tool.w, aux.x, aux.y, p.x, p.y, bottom, maxT);
  }

  vec2 zoomTileEntrySlope(int entry, vec2 p, float bottom) {
    vec4 from = zoomMoveTableTexel(2 * entry);
    vec4 to = zoomMoveTableTexel(2 * entry + 1);
    int slot = clamp(int(from.w + 0.5), 0, ${MOVE_TABLE_MAX_TOOLS - 1});
    vec4 tool = uMoveTools[slot];
    vec4 aux = uMoveToolAux[slot];
    float maxT = entry == uMoveCurrent ? uMoveElapsed : 1.0;
    return vec2(
      winnerCutSlopeAux(from.x, from.y, from.z, to.x, to.y, to.z, tool.x, tool.y, tool.z, tool.w, aux.x, aux.y, p.x, p.y, bottom, maxT, true),
      winnerCutSlopeAux(from.x, from.y, from.z, to.x, to.y, to.z, tool.x, tool.y, tool.z, tool.w, aux.x, aux.y, p.x, p.y, bottom, maxT, false)
    );
  }

  vec3 zoomTileFiniteDiffNormal(ivec2 center) {
    ivec2 maxIdx = ivec2(uTileResolution - 1);
    ivec2 xL = clamp(center + ivec2(-1, 0), ivec2(0), maxIdx);
    ivec2 xR = clamp(center + ivec2(1, 0), ivec2(0), maxIdx);
    ivec2 yD = clamp(center + ivec2(0, -1), ivec2(0), maxIdx);
    ivec2 yU = clamp(center + ivec2(0, 1), ivec2(0), maxIdx);

    float hL = texelFetch(uTileHeight, xL, 0).r;
    float hR = texelFetch(uTileHeight, xR, 0).r;
    float hD = texelFetch(uTileHeight, yD, 0).r;
    float hU = texelFetch(uTileHeight, yU, 0).r;

    vec2 stepWorld = max(uTileActiveSize, vec2(1e-6)) / float(max(uTileResolution - 1, 1));
    float dxSpan = float(max(xR.x - xL.x, 1)) * stepWorld.x;
    float dySpan = float(max(yU.y - yD.y, 1)) * stepWorld.y;
    float dhdx = (hR - hL) / dxSpan;
    float dhdz = (hU - hD) / dySpan;
    return normalize(vec3(-dhdx, 1.0, -dhdz));
  }

  bool zoomTileWinnerSurface(vec2 p, vec2 texelPos, float top, float bottom, out float height, out vec2 slope) {
    height = top;
    slope = vec2(0.0);
    if (uMoveCount <= 0) {
      return false;
    }
    ivec2 maxIdx = ivec2(uTileResolution - 1);
    ivec2 low = ivec2(floor(texelPos));
    int seen[4];
    int seenCount = 0;
    int best = -1;
    bool allEmpty = true;

    for (int corner = 0; corner < 4; corner += 1) {
      ivec2 cell = clamp(low + ivec2(corner & 1, corner >> 1), ivec2(0), maxIdx);
      uint winner = texelFetch(uTileWinner, cell, 0).r;
      if (winner == 0xfffffffeu) {
        return false;
      }
      if (winner == 0xffffffffu) {
        continue;
      }
      allEmpty = false;
      int entry = int(winner);
      bool repeated = false;
      for (int k = 0; k < 4; k += 1) {
        if (k < seenCount && seen[k] == entry) {
          repeated = true;
        }
      }
      if (repeated) {
        continue;
      }
      seen[seenCount] = entry;
      seenCount += 1;
      float slot = zoomMoveTableTexel(2 * entry).w;
      for (int step = -1; step <= 1; step += 1) {
        int candidate = entry + step;
        if (candidate < 0 || candidate >= uMoveCount || candidate > uMoveCurrent) {
          continue;
        }
        if (step != 0 && zoomMoveTableTexel(2 * candidate).w != slot) {
          continue;
        }
        float cut = zoomTileEntryCut(candidate, p, bottom);
        if (cut < height) {
          height = cut;
          best = candidate;
        }
      }
    }
    if (allEmpty) {
      return true;
    }
    if (best >= 0) {
      slope = zoomTileEntrySlope(best, p, bottom);
    }
    return true;
  }

  void main() {
    float threshold = uStockBottomZ + 0.000001;
    if (vIsSkirt > 0.5) {
      if (vSurfaceHeight <= threshold) {
        discard;
      }
      vec2 dir = length(vSkirtOutward) > 1e-4 ? normalize(vSkirtOutward) : vec2(0.0);
      vec3 skirtNormal = normalize(vec3(dir.x, 0.25, dir.y));
      vec3 lighting = calcLighting(skirtNormal);
      fragColor = linearToOutputTexel(vec4(uColor * lighting * depthDarken(vHeight, uStockTopZ), 1.0));
      return;
    }

    float exactHeight;
    vec2 exactSlope;
    if (zoomTileWinnerSurface(vSheet, vTexelPos, uStockTopZ, uStockBottomZ, exactHeight, exactSlope)) {
      if (exactHeight <= threshold) {
        discard;
      }
      vec3 lighting = calcLighting(normalize(vec3(-exactSlope.x, 1.0, -exactSlope.y)));
      fragColor = linearToOutputTexel(vec4(uColor * lighting * depthDarken(exactHeight, uStockTopZ), 1.0));
      return;
    }

    if (vHeight <= threshold) {
      discard;
    }
    ivec2 centerTexel = clamp(ivec2(floor(vTexelPos + 0.5)), ivec2(0), ivec2(uTileResolution - 1));
    vec3 fallbackNormal = zoomTileFiniteDiffNormal(centerTexel);
    vec3 lighting = calcLighting(fallbackNormal);
    fragColor = linearToOutputTexel(vec4(uColor * lighting * depthDarken(vHeight, uStockTopZ), 1.0));
  }
`

export interface ZoomTileDisplayMaterialUniforms {
  uTileHeight: THREE.IUniform<THREE.Texture | null>
  uTileWinner: THREE.IUniform<THREE.Texture | null>
  uMoveTable: THREE.IUniform<THREE.Texture | null>
  uMoveTools: THREE.IUniform<THREE.Vector4[]>
  uMoveToolAux: THREE.IUniform<THREE.Vector4[]>
  uMoveCount: THREE.IUniform<number>
  uMoveCurrent: THREE.IUniform<number>
  uMoveElapsed: THREE.IUniform<number>
  uTileOrigin: THREE.IUniform<THREE.Vector2>
  uTileActiveSize: THREE.IUniform<THREE.Vector2>
  uTileResolution: THREE.IUniform<number>
  uColor: THREE.IUniform<THREE.Color>
  uStockBottomZ: THREE.IUniform<number>
  uStockTopZ: THREE.IUniform<number>
  uSkirtDepth: THREE.IUniform<number>
}

export function createZoomTileDisplayMaterial(params: {
  heightTexture: THREE.Texture
  winnerTexture: THREE.Texture
  moveTableTexture: THREE.Texture
  moveTools: THREE.Vector4[]
  moveToolAux?: THREE.Vector4[]
  moveCount: number
  stockColor: THREE.Color
  stockBottomZ: number
  stockTopZ: number
  skirtDepth: number
}): THREE.ShaderMaterial {
  const moveToolAux = params.moveToolAux
    ?? Array.from({ length: MOVE_TABLE_MAX_TOOLS }, (_, i) => new THREE.Vector4(1e30, params.moveTools[i]?.y ?? 0, 0, 0))
  const uniforms: Record<string, THREE.IUniform> = {
    ...sceneLightUniforms,
    uTileHeight: { value: params.heightTexture },
    uTileWinner: { value: params.winnerTexture },
    uMoveTable: { value: params.moveTableTexture },
    uMoveTools: { value: params.moveTools },
    uMoveToolAux: { value: moveToolAux },
    uMoveCount: { value: params.moveCount },
    uMoveCurrent: { value: params.moveCount },
    uMoveElapsed: { value: 1 },
    uTileOrigin: { value: new THREE.Vector2(0, 0) },
    uTileActiveSize: { value: new THREE.Vector2(1, 1) },
    uTileResolution: { value: ZOOM_TILE_RESOLUTION },
    uColor: { value: params.stockColor },
    uStockBottomZ: { value: params.stockBottomZ },
    uStockTopZ: { value: params.stockTopZ },
    uSkirtDepth: { value: params.skirtDepth },
  }
  return new THREE.ShaderMaterial({
    uniforms,
    vertexShader: ZOOM_TILE_DISPLAY_VERTEX_GLSL,
    fragmentShader: ZOOM_TILE_DISPLAY_FRAGMENT_GLSL,
    glslVersion: THREE.GLSL3,
    side: THREE.DoubleSide,
  })
}
