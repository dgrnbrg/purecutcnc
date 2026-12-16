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
 * The GLSL of winner-move shading (issue #1209). A cell's height is the
 * kernel's sample at its centre; between centres the true surface is the
 * lowest of the cutter surfaces of the moves that cut there. The flat kernel
 * records the move that won each cell (`SimulationGrid.winners`), and the
 * surface shader evaluates those moves — the winners of the 2×2 cells around
 * the fragment, plus each winner's neighbour on either side in cut order (the
 * next segment of the same pass) — exactly at the fragment's position.
 *
 * `WINNER_CUT_GLSL` is the per-move math, kept to the scalar subset so the
 * tests run this text against the kernel (`glslScalar.testSupport.ts`). It is
 * the kernel's own formula: the exact closed-form 3D swept cutter lower
 * envelope over the covered chord `[tLo, tHi] ⊆ [0, maxT]` on sloped moves
 * (reducing to the closest point on the XY segment when horizontal, stationary,
 * or plasma) and the flat, ball, V-bit, torch, or tapered-ball (including
 * `cuttingLength` shank shoulder) profile.
 */

/** The most tool slots one table holds (the shader's uniform array size). */
export const MOVE_TABLE_MAX_TOOLS = 8
/** Texels per row of the move table texture: WebGL2's guaranteed minimum size. */
export const MOVE_TABLE_TEXTURE_WIDTH = 2048
/** The most rows the table may use, for the same reason. */
export const MOVE_TABLE_TEXTURE_MAX_ROWS = 2048
/** Maximum moves representable in a `MOVE_TABLE_TEXTURE_WIDTH × MOVE_TABLE_TEXTURE_MAX_ROWS` texture (2 texels/move). */
export const MOVE_TABLE_MAX_MOVES = (MOVE_TABLE_TEXTURE_WIDTH * MOVE_TABLE_TEXTURE_MAX_ROWS) / 2
/** A cutter height meaning "this move does not reach the point". */
export const WINNER_NO_CUT = 1e30

/** Shared fullscreen unit-quad vertex shader for GPU replay and zoom-tile depth seed passes. */
export const FULLSCREEN_QUAD_VS_GLSL = /* glsl */ `#version 300 es
  precision highp float;
  in vec2 aCorner;
  void main() {
    gl_Position = vec4(aCorner * 2.0 - 1.0, 0.0, 1.0);
  }
`

/**
 * Shared texel lookup into the `RGBA32F` `uMoveTable` texture (2 texels per
 * move). Shared identically between `#1209` surface shading, zoom tiles, and GPU replay.
 */
export const MOVE_TABLE_LOOKUP_GLSL = /* glsl */ `
  vec4 moveTableTexel(int texel) {
    int row = texel / ${MOVE_TABLE_TEXTURE_WIDTH};
    return texelFetch(uMoveTable, ivec2(texel - row * ${MOVE_TABLE_TEXTURE_WIDTH}, row), 0);
  }
`

/**
 * Shared GLSL move-unpacking + tapered-ball `winnerCutZAux` evaluation helper
 * for GPU replay passes and zoom-tile stamping.
 */
export const MOVE_CUT_UNPACK_GLSL = /* glsl */ `
  float evalMoveCutAt(
    int moveIdx,
    vec2 p,
    float bottomZ,
    out vec4 from,
    out vec4 to,
    out vec4 tool,
    out vec4 aux,
    out float maxT
  ) {
    from = moveTableTexel(2 * moveIdx);
    to = moveTableTexel(2 * moveIdx + 1);
    int slot = clamp(int(from.w + 0.5), 0, ${MOVE_TABLE_MAX_TOOLS - 1});
    tool = uMoveTools[slot];
    aux = uMoveToolAux[slot];
    maxT = moveIdx == uMoveCurrent ? uMoveElapsed : 1.0;
    return winnerCutZAux(
      from.x, from.y, from.z,
      to.x, to.y, to.z,
      tool.x, tool.y, tool.z, tool.w, aux.x, aux.y,
      p.x, p.y, bottomZ, maxT
    );
  }
`

/**
 * Lossless IEEE-754 mantissa bit-packing (`DEPTH_COMPONENT32F`) shared between
 * Pass 2 seed and Pass 2 winner evaluation.
 */
export const ENCODE_WINNER_DEPTH_GLSL = /* glsl */ `
  float encodeWinnerDepth(vec2 fromXY, vec2 toXY, float toolRadius, vec2 p, float maxT, float maxToolRadius, uint moveIdx) {
    float txy = winnerMoveT(fromXY.x, fromXY.y, toXY.x, toXY.y, p.x, p.y, maxT);
    vec2 closest = fromXY + (toXY - fromXY) * txy;
    float reach = max(0.0, toolRadius - length(p - closest));
    float normMargin = clamp(reach / max(maxToolRadius, 1e-6), 0.0, 1.0);
    uint marginBand = uint(clamp(floor(normMargin * 7.9999), 0.0, 7.0));
    uint packed = 0x3e800000u + ((7u - marginBand) << 21u) + (moveIdx & 0x1fffffu);
    return uintBitsToFloat(packed);
  }
`

export const WINNER_CUT_GLSL = /* glsl */ `
  // How far along the move's XY segment its closest point to (px, py) lies,
  // clamped to the part of the move that has been cut (maxT < 1 only for the
  // move playback is partway through).
  float winnerMoveT(float x0, float y0, float x1, float y1, float px, float py, float maxT) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    float lengthSq = dx * dx + dy * dy;
    if (lengthSq <= 1e-12) {
      return 0.0;
    }
    float t = ((px - x0) * dx + (py - y0) * dy) / lengthSq;
    return clamp(t, 0.0, maxT);
  }

  // Exact 3D swept-envelope minimizer t* in [0, maxT] on sloped milling moves
  // with tapered-ball cuttingLength / fluteTopRadius shoulder support.
  float winnerSweptTAux(
    float x0, float y0, float z0, float x1, float y1, float z1,
    float toolType, float radius, float invSlope, float tipRadius,
    float cuttingLength, float fluteTopRadius,
    float px, float py, float maxT
  ) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    float lengthSq = dx * dx + dy * dy;
    float dz = z1 - z0;
    if (lengthSq <= 1e-12 || abs(dz) <= 1e-12 || (toolType > 2.5 && toolType < 4.5)) {
      return winnerMoveT(x0, y0, x1, y1, px, py, maxT);
    }
    float segLength = sqrt(lengthSq);
    float invL = 1.0 / segLength;
    float relX = px - x0;
    float relY = py - y0;
    float u = (relX * dx + relY * dy) * invL;
    float crossPerp = (relX * dy - relY * dx) * invL;
    float dPerp = abs(crossPerp);
    float rSec = sqrt(max(radius * radius - crossPerp * crossPerp, 0.0));
    float tLo = clamp((u - rSec) * invL, 0.0, maxT);
    float tHi = clamp((u + rSec) * invL, tLo, maxT);
    float slopeM = dz * invL;
    if (toolType > 4.5) {
      float tFlute = 0.0;
      float cscBeta = sqrt(1.0 + invSlope * invSlope);
      float tanRadius = tipRadius * invSlope / cscBeta;
      if (abs(slopeM) >= invSlope) {
        tFlute = dz > 0.0 ? tLo : tHi;
      } else {
        float sStar = 0.0;
        if (crossPerp * crossPerp * invSlope * invSlope <= tanRadius * tanRadius * (invSlope * invSlope - slopeM * slopeM)) {
          sStar = slopeM / sqrt(1.0 + slopeM * slopeM) * sqrt(max(tipRadius * tipRadius - crossPerp * crossPerp, 0.0));
        } else {
          sStar = slopeM / sqrt(invSlope * invSlope - slopeM * slopeM) * dPerp;
        }
        sStar = clamp(sStar, -rSec, rSec);
        tFlute = clamp((u - sStar) * invL, tLo, tHi);
      }
      if (fluteTopRadius < radius - 1e-9) {
        float tShoulder = dz > 0.0 ? tLo : tHi;
        float fex = px - (x0 + dx * tFlute);
        float fey = py - (y0 + dy * tFlute);
        float fdSq = min(radius * radius, fex * fex + fey * fey);
        float fluteOffset = 0.0;
        if (fdSq <= tanRadius * tanRadius) {
          fluteOffset = tipRadius - sqrt(max(tipRadius * tipRadius - fdSq, 0.0));
        } else {
          float coneOffset = tipRadius * (1.0 - cscBeta);
          fluteOffset = min(cuttingLength, coneOffset + sqrt(fdSq) * invSlope);
        }
        float fluteZ = z0 + dz * tFlute + fluteOffset;
        float shoulderZ = z0 + dz * tShoulder + cuttingLength;
        if (shoulderZ < fluteZ) {
          return tShoulder;
        }
      }
      return tFlute;
    }
    if (toolType > 1.5) {
      if (abs(slopeM) >= invSlope) {
        return dz > 0.0 ? tLo : tHi;
      }
      float sStar = clamp(slopeM / sqrt(invSlope * invSlope - slopeM * slopeM) * dPerp, -rSec, rSec);
      return clamp((u - sStar) * invL, tLo, tHi);
    }
    if (toolType > 0.5) {
      float sStar = slopeM / sqrt(1.0 + slopeM * slopeM) * rSec;
      return clamp((u - sStar) * invL, tLo, tHi);
    }
    return dz > 0.0 ? tLo : tHi;
  }

  float winnerSweptT(
    float x0, float y0, float z0, float x1, float y1, float z1,
    float toolType, float radius, float invSlope, float tipRadius,
    float px, float py, float maxT
  ) {
    return winnerSweptTAux(
      x0, y0, z0, x1, y1, z1,
      toolType, radius, invSlope, tipRadius,
      1.0e30, radius,
      px, py, maxT
    );
  }

  // The move's cutter surface at (px, py), never below the stock bottom, or
  // WINNER_NO_CUT outside its reach. toolType: 0 flat/drill, 1 ball, 2 V-bit,
  // 3 plasma torch (a full-depth kerf), 5 tapered ball nose.
  float winnerCutZAux(
    float x0, float y0, float z0, float x1, float y1, float z1,
    float toolType, float radius, float invSlope, float tipRadius,
    float cuttingLength, float fluteTopRadius,
    float px, float py, float bottom, float maxT
  ) {
    float txy = winnerMoveT(x0, y0, x1, y1, px, py, maxT);
    float dx = x1 - x0;
    float dy = y1 - y0;
    float ddx = px - (x0 + dx * txy);
    float ddy = py - (y0 + dy * txy);
    float reach = radius + 1e-9;
    if (ddx * ddx + ddy * ddy > reach * reach) {
      return ${WINNER_NO_CUT.toExponential()};
    }
    if (toolType > 2.5 && toolType < 3.5) {
      return bottom;
    }
    float t = winnerSweptTAux(
      x0, y0, z0, x1, y1, z1,
      toolType, radius, invSlope, tipRadius,
      cuttingLength, fluteTopRadius,
      px, py, maxT
    );
    float ex = px - (x0 + dx * t);
    float ey = py - (y0 + dy * t);
    float distanceSq = min(radius * radius, ex * ex + ey * ey);
    float lengthSq = dx * dx + dy * dy;
    float dz = z1 - z0;
    float centerZ = lengthSq <= 1e-12 ? min(z0, z0 + dz * maxT) : z0 + dz * t;
    float cut = centerZ;
    if (toolType > 4.5) {
      float cscBeta = sqrt(1.0 + invSlope * invSlope);
      float tanRadius = tipRadius * invSlope / cscBeta;
      if (distanceSq <= tanRadius * tanRadius) {
        cut = centerZ + tipRadius - sqrt(max(tipRadius * tipRadius - distanceSq, 0.0));
      } else {
        float coneOffset = tipRadius * (1.0 - cscBeta);
        cut = centerZ + min(cuttingLength, coneOffset + sqrt(distanceSq) * invSlope);
      }
      if (lengthSq > 1e-12 && abs(dz) > 1e-12 && fluteTopRadius < radius - 1e-9) {
        float segLength = sqrt(lengthSq);
        float invL = 1.0 / segLength;
        float relX = px - x0;
        float relY = py - y0;
        float u = (relX * dx + relY * dy) * invL;
        float crossPerp = (relX * dy - relY * dx) * invL;
        float rSec = sqrt(max(radius * radius - crossPerp * crossPerp, 0.0));
        float tLo = clamp((u - rSec) * invL, 0.0, maxT);
        float tHi = clamp((u + rSec) * invL, tLo, maxT);
        float tShoulder = dz > 0.0 ? tLo : tHi;
        cut = min(cut, z0 + dz * tShoulder + cuttingLength);
      }
    } else if (toolType > 1.5) {
      cut = centerZ + sqrt(distanceSq) * invSlope;
    } else if (toolType > 0.5) {
      cut = centerZ + radius - sqrt(max(radius * radius - distanceSq, 0.0));
    }
    return max(cut, bottom);
  }

  float winnerCutZ(
    float x0, float y0, float z0, float x1, float y1, float z1,
    float toolType, float radius, float invSlope, float tipRadius,
    float px, float py, float bottom, float maxT
  ) {
    return winnerCutZAux(
      x0, y0, z0, x1, y1, z1,
      toolType, radius, invSlope, tipRadius,
      1.0e30, radius,
      px, py, bottom, maxT
    );
  }

  // One component of the cutter surface's slope at (px, py): d/dx when
  // alongX, else d/dy. Zero where the surface sits on the stock bottom or
  // on a flat tapered-ball shank shoulder.
  float winnerCutSlopeAux(
    float x0, float y0, float z0, float x1, float y1, float z1,
    float toolType, float radius, float invSlope, float tipRadius,
    float cuttingLength, float fluteTopRadius,
    float px, float py, float bottom, float maxT, bool alongX
  ) {
    if (winnerCutZAux(
      x0, y0, z0, x1, y1, z1,
      toolType, radius, invSlope, tipRadius,
      cuttingLength, fluteTopRadius,
      px, py, bottom, maxT
    ) <= bottom) {
      return 0.0;
    }
    if (toolType > 2.5 && toolType < 3.5) {
      return 0.0;
    }
    float dx = x1 - x0;
    float dy = y1 - y0;
    float dz = z1 - z0;
    float lengthSq = dx * dx + dy * dy;
    if (lengthSq <= 1e-12 || abs(dz) <= 1e-12) {
      float t = winnerMoveT(x0, y0, x1, y1, px, py, maxT);
      float ex = px - (x0 + dx * t);
      float ey = py - (y0 + dy * t);
      float e = alongX ? ex : ey;
      if (toolType > 4.5) {
        float cscBeta = sqrt(1.0 + invSlope * invSlope);
        float tanRadius = tipRadius * invSlope / cscBeta;
        float dSq = ex * ex + ey * ey;
        if (dSq <= tanRadius * tanRadius) {
          return e / sqrt(max(tipRadius * tipRadius - dSq, 1e-12));
        }
        float d = sqrt(dSq);
        float coneOffset = tipRadius * (1.0 - cscBeta);
        if (d > fluteTopRadius || coneOffset + d * invSlope >= cuttingLength) {
          return 0.0;
        }
        return invSlope * e / max(d, 1e-9);
      }
      if (toolType > 1.5) {
        return invSlope * e / max(sqrt(ex * ex + ey * ey), 1e-9);
      }
      if (toolType > 0.5) {
        return e / sqrt(max(radius * radius - ex * ex - ey * ey, 1e-12));
      }
      return 0.0;
    }
    float segLength = sqrt(lengthSq);
    float invL = 1.0 / segLength;
    float relX = px - x0;
    float relY = py - y0;
    float u = (relX * dx + relY * dy) * invL;
    float crossPerp = (relX * dy - relY * dx) * invL;
    float dPerp = abs(crossPerp);
    float rSec = sqrt(max(radius * radius - crossPerp * crossPerp, 0.0));
    float t = winnerSweptTAux(
      x0, y0, z0, x1, y1, z1,
      toolType, radius, invSlope, tipRadius,
      cuttingLength, fluteTopRadius,
      px, py, maxT
    );
    float ex = px - (x0 + dx * t);
    float ey = py - (y0 + dy * t);
    float e = alongX ? ex : ey;
    if (toolType <= 0.5) {
      if ((dz > 0.0 && (u - rSec <= 0.0 || u - rSec >= segLength * maxT)) || (dz < 0.0 && (u + rSec >= segLength * maxT || u + rSec <= 0.0))) {
        return 0.0;
      }
      return (abs(dz) * invL) * (e / max(rSec, 1e-6));
    }
    if (toolType <= 1.5) {
      return e / sqrt(max(radius * radius - ex * ex - ey * ey, 1e-12));
    }
    if (toolType > 4.5) {
      float cscBeta = sqrt(1.0 + invSlope * invSlope);
      float tanRadius = tipRadius * invSlope / cscBeta;
      float dSq = ex * ex + ey * ey;
      float d = sqrt(dSq);
      float coneOffset = tipRadius * (1.0 - cscBeta);
      if (fluteTopRadius < radius - 1e-9 && (d > fluteTopRadius + 1e-9 || coneOffset + d * invSlope >= cuttingLength - 1e-9)) {
        if ((dz > 0.0 && (u - rSec <= 0.0 || u - rSec >= segLength * maxT)) || (dz < 0.0 && (u + rSec >= segLength * maxT || u + rSec <= 0.0))) {
          return 0.0;
        }
        return (abs(dz) * invL) * (e / max(rSec, 1e-6));
      }
      float m = dz * invL;
      if (t > 0.0 && t < maxT && (abs(m) >= invSlope || abs(m) * dPerp >= sqrt(max(invSlope * invSlope - m * m, 0.0)) * rSec)) {
        return (abs(dz) * invL) * (e / max(rSec, 1e-6));
      }
      if (dSq <= tanRadius * tanRadius) {
        return e / sqrt(max(tipRadius * tipRadius - dSq, 1e-12));
      }
      return invSlope * e / max(d, 1e-9);
    }
    float m = dz * invL;
    if (t > 0.0 && t < maxT && (abs(m) >= invSlope || abs(m) * dPerp >= sqrt(max(invSlope * invSlope - m * m, 0.0)) * rSec)) {
      return (abs(dz) * invL) * (e / max(rSec, 1e-6));
    }
    if (dPerp <= 1e-6 && t > 0.0 && t < maxT) {
      return (dz * (alongX ? dx : dy)) / lengthSq;
    }
    return invSlope * e / max(sqrt(ex * ex + ey * ey), 1e-9);
  }

  float winnerCutSlope(
    float x0, float y0, float z0, float x1, float y1, float z1,
    float toolType, float radius, float invSlope, float tipRadius,
    float px, float py, float bottom, float maxT, bool alongX
  ) {
    return winnerCutSlopeAux(
      x0, y0, z0, x1, y1, z1,
      toolType, radius, invSlope, tipRadius,
      1.0e30, radius,
      px, py, bottom, maxT, alongX
    );
  }
`

/**
 * The fragment-side lookup around `WINNER_CUT_GLSL`: which moves to evaluate,
 * from the winner and move-table textures. Not scalar, so the rendered e2e
 * test covers it.
 */
export const WINNER_SURFACE_GLSL = /* glsl */ `
  uniform highp usampler2D uWinners;
  uniform highp sampler2D uMoveTable;
  // Per tool slot: profile code, radius, V-bit/cone inverse slope, tapered-ball tip radius.
  uniform vec4 uMoveTools[8];
  // Per tool slot auxiliary: (cuttingLength, fluteTopRadius, 0, 0).
  uniform vec4 uMoveToolAux[8];
  uniform int uMoveCount;
  // Playback: entries below uMoveCurrent are complete, uMoveCurrent has reached
  // uMoveElapsed of its length, later ones have not started.
  uniform int uMoveCurrent;
  uniform float uMoveElapsed;

  ${MOVE_TABLE_LOOKUP_GLSL}

  float winnerEntryCut(int entry, vec2 p, float bottom) {
    vec4 from = moveTableTexel(2 * entry);
    vec4 to = moveTableTexel(2 * entry + 1);
    int slot = int(from.w);
    vec4 tool = uMoveTools[slot];
    vec4 aux = uMoveToolAux[slot];
    float maxT = entry == uMoveCurrent ? uMoveElapsed : 1.0;
    return winnerCutZAux(
      from.x, from.y, from.z, to.x, to.y, to.z,
      tool.x, tool.y, tool.z, tool.w, aux.x, aux.y,
      p.x, p.y, bottom, maxT
    );
  }

  vec2 winnerEntrySlope(int entry, vec2 p, float bottom) {
    vec4 from = moveTableTexel(2 * entry);
    vec4 to = moveTableTexel(2 * entry + 1);
    int slot = int(from.w);
    vec4 tool = uMoveTools[slot];
    vec4 aux = uMoveToolAux[slot];
    float maxT = entry == uMoveCurrent ? uMoveElapsed : 1.0;
    return vec2(
      winnerCutSlopeAux(
        from.x, from.y, from.z, to.x, to.y, to.z,
        tool.x, tool.y, tool.z, tool.w, aux.x, aux.y,
        p.x, p.y, bottom, maxT, true
      ),
      winnerCutSlopeAux(
        from.x, from.y, from.z, to.x, to.y, to.z,
        tool.x, tool.y, tool.z, tool.w, aux.x, aux.y,
        p.x, p.y, bottom, maxT, false
      )
    );
  }

  // The exact height and slope at sheet point p (cellPos is p in cell units).
  // False when a nearby cell's winner is unknown: the caller then keeps the
  // cell-sampled surface.
  bool winnerSurface(vec2 p, vec2 cellPos, float top, float bottom, out float height, out vec2 slope) {
    height = top;
    slope = vec2(0.0);
    ivec2 size = textureSize(uWinners, 0);
    ivec2 low = ivec2(floor(cellPos - 0.5));
    int seen[4];
    int seenCount = 0;
    int best = -1;
    for (int corner = 0; corner < 4; corner += 1) {
      ivec2 cell = low + ivec2(corner & 1, corner >> 1);
      if (cell.x < 0 || cell.y < 0 || cell.x >= size.x || cell.y >= size.y) continue;
      uint winner = texelFetch(uWinners, cell, 0).r;
      if (winner == 0xfffffffeu) return false;
      if (winner == 0xffffffffu) continue;
      int entry = int(winner);
      bool repeated = false;
      for (int k = 0; k < 4; k += 1) {
        if (k < seenCount && seen[k] == entry) repeated = true;
      }
      if (repeated) continue;
      seen[seenCount] = entry;
      seenCount += 1;
      float slot = moveTableTexel(2 * entry).w;
      for (int step = -1; step <= 1; step += 1) {
        int candidate = entry + step;
        if (candidate < 0 || candidate >= uMoveCount || candidate > uMoveCurrent) continue;
        if (step != 0 && moveTableTexel(2 * candidate).w != slot) continue;
        float cut = winnerEntryCut(candidate, p, bottom);
        if (cut < height) {
          height = cut;
          best = candidate;
        }
      }
    }
    if (best >= 0) slope = winnerEntrySlope(best, p, bottom);
    return true;
  }
`
