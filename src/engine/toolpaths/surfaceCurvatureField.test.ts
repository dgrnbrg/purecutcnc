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
 * Analytic & quantized curvature oracle tests for `surfaceCurvatureField.ts`:
 * sphere, concave bowl (`R_eff <= 6 * r_tip`), cylinder, saddle, quantized
 * greyscale plateaus, block maxima, and non-mutation of `HeightMap.data`.
 *
 * Run with: npx tsx src/engine/toolpaths/surfaceCurvatureField.test.ts
 */

import assert from 'node:assert/strict'

import {
  adaptiveScallopSpacing,
  buildSurfaceCurvatureField,
  computeCurvatureSigmaCells,
  directionalCurvatureAndCosSlope,
} from './surfaceCurvatureField'

function sampleSurface(
  width: number,
  height: number,
  cellSize: number,
  fn: (x: number, y: number) => number,
): Float32Array {
  const data = new Float32Array(width * height)
  const cx = (width * cellSize) * 0.5
  const cy = (height * cellSize) * 0.5
  for (let r = 0; r < height; r += 1) {
    const y = (r + 0.5) * cellSize - cy
    for (let c = 0; c < width; c += 1) {
      const x = (c + 0.5) * cellSize - cx
      data[r * width + c] = Math.fround(fn(x, y))
    }
  }
  return data
}

// ── 1. Non-mutation of HeightMap.data & sigmaCells clamp ───────────────────

{
  assert.equal(computeCurvatureSigmaCells(0.1, 1.0), 1, 'sigmaCells lower clamp = 1')
  assert.equal(computeCurvatureSigmaCells(10.0, 0.1), 4, 'sigmaCells upper clamp = 4')
  assert.ok(Math.abs(computeCurvatureSigmaCells(2.0, 0.15) - 2.0) < 1e-12)

  const width = 48
  const height = 48
  const cellSize = 0.2
  const data = sampleSurface(width, height, cellSize, (x, y) => 5 + 0.3 * x - 0.1 * y * y)
  data[0] = Number.NEGATIVE_INFINITY
  const snapshot = data.slice()

  const field = buildSurfaceCurvatureField({ data, width, height, cellSize }, 2.0)
  assert.deepEqual(data, snapshot, 'buildSurfaceCurvatureField must NEVER mutate HeightMap.data')
  assert.notEqual(field.smoothedZ, data)
  assert.equal(field.smoothedZ[0], Number.NEGATIVE_INFINITY, 'air cell stays -Infinity')
  assert.equal(field.kappa1[0], 0)
  assert.equal(field.kappa2[0], 0)
  console.log('non-mutation & sigmaCells clamp: verified')
}

// ── 2. Analytic sphere (convex dome): kappa1 ≈ kappa2 ≈ +1/R < 1e-3 ────────

{
  const width = 81
  const height = 81
  const cellSize = 0.1
  const R = 30
  const rTip = 1.5
  const data = sampleSurface(width, height, cellSize, (x, y) => {
    const inside = R * R - x * x - y * y
    return inside > 0 ? Math.sqrt(inside) : Number.NEGATIVE_INFINITY
  })
  const field = buildSurfaceCurvatureField({ data, width, height, cellSize }, rTip)

  const centerRow = 40
  const centerCol = 40
  const centerIdx = centerRow * width + centerCol
  const expectedK = 1 / R
  assert.ok(
    Math.abs(field.kappa1[centerIdx] - expectedK) < 1e-3,
    `sphere apex kappa1=${field.kappa1[centerIdx]} vs ${expectedK}`,
  )
  assert.ok(
    Math.abs(field.kappa2[centerIdx] - expectedK) < 1e-3,
    `sphere apex kappa2=${field.kappa2[centerIdx]} vs ${expectedK}`,
  )

  // Off-center point along +X: x = 2.0 mm, y = 0.
  const offCol = centerCol + 20
  const offIdx = centerRow * width + offCol
  assert.ok(Math.abs(field.kappa1[offIdx] - expectedK) < 1e-3, `sphere off-center kappa1=${field.kappa1[offIdx]}`)
  assert.ok(Math.abs(field.kappa2[offIdx] - expectedK) < 1e-3, `sphere off-center kappa2=${field.kappa2[offIdx]}`)

  // Radial cross-pass u = (1, 0): slope dz/dx = -x / sqrt(R^2 - x^2), kappaPerp = +1/R.
  const radial = directionalCurvatureAndCosSlope(field, offIdx, 1, 0)
  const expectedCos = Math.sqrt(R * R - 4) / R
  assert.ok(Math.abs(radial.cosThetaPerp - expectedCos) < 1e-3, `sphere cosThetaPerp=${radial.cosThetaPerp} vs ${expectedCos}`)
  assert.ok(Math.abs(radial.kappaPerp - expectedK) < 1e-3, `sphere radial kappaPerp=${radial.kappaPerp} vs ${expectedK}`)
  console.log(`analytic sphere (R=${R}): apex kappa=(${field.kappa1[centerIdx].toFixed(5)}, ${field.kappa2[centerIdx].toFixed(5)}), off-center cos=${radial.cosThetaPerp.toFixed(5)}`)
}

// ── 3. Analytic concave bowl & R_eff <= 6 * r_tip saturation ───────────────

{
  const width = 81
  const height = 81
  const cellSize = 0.1
  const R = 16
  const rTip = 3.0
  const data = sampleSurface(width, height, cellSize, (x, y) => {
    const inside = R * R - x * x - y * y
    return inside > 0 ? R - Math.sqrt(inside) : Number.NEGATIVE_INFINITY
  })
  const field = buildSurfaceCurvatureField({ data, width, height, cellSize }, rTip)
  const centerIdx = 40 * width + 40
  const expectedK = -1 / R
  assert.ok(Math.abs(field.kappa1[centerIdx] - expectedK) < 1e-3, `bowl kappa1=${field.kappa1[centerIdx]} vs ${expectedK}`)
  assert.ok(Math.abs(field.kappa2[centerIdx] - expectedK) < 1e-3, `bowl kappa2=${field.kappa2[centerIdx]} vs ${expectedK}`)

  const dir = directionalCurvatureAndCosSlope(field, centerIdx, 1, 0)
  assert.ok(Math.abs(dir.kappaPerp - expectedK) < 1e-3)

  // Adaptive spacing on a concave bowl matching R_eff <= 6 * r_tip cap:
  const hTarget = 0.02
  const bounds = { sFlat: 0.69, sMin: 0.2, sMax: 2.7 }
  const sFlat = adaptiveScallopSpacing(hTarget, rTip, 1, 0, bounds)
  const sBowl = adaptiveScallopSpacing(hTarget, rTip, dir.cosThetaPerp, dir.kappaPerp, bounds)
  assert.ok(sBowl > sFlat, `concave bowl spacing ${sBowl} > flat spacing ${sFlat}`)

  // Near-tool-radius concave fillet where kappaPerp <= -5 / (6 * rTip) hits R_eff = 6 * rTip cap.
  const rEffCap = 6 * rTip
  const hcCap = Math.min(hTarget, 0.95 * rEffCap)
  const s3dMaxCap = 2 * Math.sqrt(2 * rEffCap * hcCap - hcCap * hcCap)
  const sMatchedBowl = adaptiveScallopSpacing(hTarget, rTip, 1, -1 / (rTip * 1.05), {
    sFlat,
    sMin: 0.05,
    sMax: 100,
  })
  assert.ok(
    Math.abs(sMatchedBowl - s3dMaxCap) < 1e-9,
    `concave bowl R_eff must cap at 6*r_tip (${sMatchedBowl} vs ${s3dMaxCap})`,
  )
  // Even more negative kappa (tighter than cutter, invalid physical contact) stays capped at 6*r_tip.
  const sOverTight = adaptiveScallopSpacing(hTarget, rTip, 1, -2 / rTip, {
    sFlat,
    sMin: 0.05,
    sMax: 100,
  })
  assert.ok(Math.abs(sOverTight - s3dMaxCap) < 1e-9, 'concave R_eff cap holds for invReff <= 0')
  console.log(`concave bowl: kappa=${dir.kappaPerp.toFixed(5)}, sBowl=${sBowl.toFixed(4)} > sFlat=${sFlat.toFixed(4)}, R_eff<=6*rTip cap exact`)
}

// ── 4. Analytic cylinder along Y: kappa1 = +1/R, kappa2 = 0 ────────────────

{
  const width = 81
  const height = 81
  const cellSize = 0.1
  const R = 25
  const data = sampleSurface(width, height, cellSize, (x) => Math.sqrt(Math.max(0, R * R - x * x)))
  const field = buildSurfaceCurvatureField({ data, width, height, cellSize }, 1.0)
  const idx = 40 * width + 40
  assert.ok(Math.abs(field.kappa1[idx] - 1 / R) < 1e-3, `cylinder kappa1=${field.kappa1[idx]} vs ${1 / R}`)
  assert.ok(Math.abs(field.kappa2[idx]) < 1e-3, `cylinder kappa2=${field.kappa2[idx]} vs 0`)

  const across = directionalCurvatureAndCosSlope(field, idx, 1, 0)
  const along = directionalCurvatureAndCosSlope(field, idx, 0, 1)
  assert.ok(Math.abs(across.kappaPerp - 1 / R) < 1e-3)
  assert.ok(Math.abs(along.kappaPerp) < 1e-3)
  console.log(`analytic cylinder: across=${across.kappaPerp.toFixed(5)}, along=${along.kappaPerp.toFixed(5)}`)
}

// ── 5. Analytic saddle: kappa1 = +1/A, kappa2 = -1/A ───────────────────────

{
  const width = 81
  const height = 81
  const cellSize = 0.1
  const A = 20
  const data = sampleSurface(width, height, cellSize, (x, y) => (x * x - y * y) / (2 * A))
  const field = buildSurfaceCurvatureField({ data, width, height, cellSize }, 2.0)
  const idx = 40 * width + 40
  // Quadratic surface is exact under any symmetric Gaussian kernel!
  assert.ok(Math.abs(field.kappa1[idx] - 1 / A) < 1e-3, `saddle kappa1=${field.kappa1[idx]} vs ${1 / A}`)
  assert.ok(Math.abs(field.kappa2[idx] + 1 / A) < 1e-3, `saddle kappa2=${field.kappa2[idx]} vs ${-1 / A}`)

  const alongX = directionalCurvatureAndCosSlope(field, idx, 1, 0)
  const alongY = directionalCurvatureAndCosSlope(field, idx, 0, 1)
  assert.ok(Math.abs(alongX.kappaPerp + 1 / A) < 1e-3, `saddle +X curvature=${alongX.kappaPerp}`)
  assert.ok(Math.abs(alongY.kappaPerp - 1 / A) < 1e-3, `saddle +Y curvature=${alongY.kappaPerp}`)
  console.log(`analytic saddle: kappa1=${field.kappa1[idx].toFixed(5)}, kappa2=${field.kappa2[idx].toFixed(5)}`)
}

// ── 6. Quantized greyscale plateaus & staircase smoothing (< 1e-3) ─────────

{
  const width = 96
  const height = 96
  const cellSize = 0.1
  // 8-bit greyscale heightmap over [0, 10 mm] -> quantization step = 10 / 255 = 0.0392 mm.
  const qStep = 10 / 255
  const quantize = (z: number): number => Math.round(z / qStep) * qStep

  // Case A: Stepped greyscale plateaus (flat plateau islands separated by steps).
  const plateauData = sampleSurface(width, height, cellSize, (x, y) => {
    const r = Math.hypot(x, y)
    return quantize(r < 2.2 ? 8.0 : 3.0)
  })
  const plateauField = buildSurfaceCurvatureField({ data: plateauData, width, height, cellSize }, 2.5)
  const plateauCenter = 48 * width + 48
  const plateauOuter = 12 * width + 12
  assert.ok(Math.abs(plateauField.kappa1[plateauCenter]) < 1e-3, 'plateau center kappa1 < 1e-3')
  assert.ok(Math.abs(plateauField.kappa2[plateauCenter]) < 1e-3, 'plateau center kappa2 < 1e-3')
  assert.ok(Math.abs(plateauField.kappa1[plateauOuter]) < 1e-3, 'outer plateau kappa1 < 1e-3')

  // Case B: 8-bit quantized tilted plane z = 0.25 * x (stair-stepped every ~1.57 cells).
  // Unsmoothed central difference z_xx spikes to ~3.9 mm^-1; Gaussian smoothing
  // suppresses quantization staircase noise by >100x (residual 3rd-harmonic Moire < 0.02).
  const rampData = sampleSurface(width, height, cellSize, (x) => quantize(5.0 + 0.25 * x))
  const rampField = buildSurfaceCurvatureField({ data: rampData, width, height, cellSize }, 2.5)
  let maxAbsCurv = 0
  let maxRawZxx = 0
  for (let r = 20; r < height - 20; r += 1) {
    for (let c = 20; c < width - 20; c += 1) {
      const idx = r * width + c
      maxAbsCurv = Math.max(maxAbsCurv, Math.abs(rampField.kappa1[idx]), Math.abs(rampField.kappa2[idx]))
      const rawZxx = Math.abs((rampData[idx + 1] - 2 * rampData[idx] + rampData[idx - 1]) / (cellSize * cellSize))
      maxRawZxx = Math.max(maxRawZxx, rawZxx)
    }
  }
  assert.ok(maxRawZxx > 1.0, `raw quantized ramp must have stair-step spikes (${maxRawZxx})`)
  assert.ok(maxAbsCurv < 0.02, `smoothed quantized ramp curvature ${maxAbsCurv} < 0.02 (>100x suppression)`)

  // Case C: 16-bit / fine-stepped quantized ramp (0.001 mm step) -> < 1e-3 curvature.
  const fineRampData = sampleSurface(width, height, cellSize, (x) => Math.round((5.0 + 0.25 * x) / 0.001) * 0.001)
  const fineRampField = buildSurfaceCurvatureField({ data: fineRampData, width, height, cellSize }, 2.5)
  let maxFineCurv = 0
  for (let r = 20; r < height - 20; r += 1) {
    for (let c = 20; c < width - 20; c += 1) {
      const idx = r * width + c
      maxFineCurv = Math.max(maxFineCurv, Math.abs(fineRampField.kappa1[idx]), Math.abs(fineRampField.kappa2[idx]))
    }
  }
  assert.ok(maxFineCurv < 1e-3, `smoothed fine quantized ramp curvature ${maxFineCurv} < 1e-3`)
  console.log(`quantized greyscale: raw spike=${maxRawZxx.toFixed(3)}, 8-bit max|k|=${maxAbsCurv.toExponential(2)}, fine max|k|=${maxFineCurv.toExponential(2)}`)
}

// ── 7. Block maxima & adaptiveScallopSpacing bounds/monotonicity ───────────

{
  const width = 20
  const height = 20
  const cellSize = 0.1
  const data = sampleSurface(width, height, cellSize, (x, y) => -(x * x + y * y) / 40)
  const field = buildSurfaceCurvatureField({ data, width, height, cellSize }, 1.5)
  const bCols = Math.ceil(width / 4)
  for (let br = 0; br < Math.ceil(height / 4); br += 1) {
    for (let bc = 0; bc < bCols; bc += 1) {
      let expG = 0
      let expK = 0
      for (let r = br * 4; r < Math.min(height, br * 4 + 4); r += 1) {
        for (let c = bc * 4; c < Math.min(width, bc * 4 + 4); c += 1) {
          const idx = r * width + c
          expG = Math.max(expG, Math.hypot(field.gradX[idx], field.gradY[idx]))
          expK = Math.max(expK, Math.abs(field.kappa1[idx]), Math.abs(field.kappa2[idx]))
        }
      }
      assert.ok(Math.abs(field.maxGradBlock[br * bCols + bc] - expG) < 1e-6)
      assert.ok(Math.abs(field.maxCurvBlock[br * bCols + bc] - expK) < 1e-6)
    }
  }

  const bounds = { sFlat: 0.5, sMin: 0.2, sMax: 1.4 }
  const sConvex = adaptiveScallopSpacing(0.02, 2.0, 1.0, 0.2, bounds)
  const sFlat = adaptiveScallopSpacing(0.02, 2.0, 1.0, 0, bounds)
  const sSteep = adaptiveScallopSpacing(0.02, 2.0, 0.5, 0, bounds)
  const sClampHi = adaptiveScallopSpacing(0.5, 2.0, 1.0, -0.4, bounds)
  const sClampLo = adaptiveScallopSpacing(0.0001, 2.0, 0.1, 5.0, bounds)
  assert.ok(sConvex < sFlat, 'convex dome tightens spacing')
  assert.ok(sSteep < sFlat, 'steep cross-pass slope tightens XY spacing')
  assert.equal(sClampHi, bounds.sMax, 'upper bound clamps')
  assert.equal(sClampLo, bounds.sMin, 'lower bound clamps')
  console.log('block maxima & adaptiveScallopSpacing clamps: verified')
}
