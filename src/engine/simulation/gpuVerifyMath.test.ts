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
 * Unit checks for Plan C2 GPU `Verify` `#1268` / `#1307` CPU sub-cell boundary
 * hybrid math:
 * - Thin sub-cell vertical ridges (`0.02 mm` wide vertical fin falling strictly
 *   between adjacent cell centers) are flagged and recovered at exact crest Z
 * - Narrow sliver triangles with zero cell-center hits update touching cells
 * - Unrelated outside cells are never modified
 *
 * Run with: npx tsx src/engine/simulation/gpuVerifyMath.test.ts
 */

import assert from 'node:assert/strict'
import {
  collectSubCellVerifyTriangles,
  evaluateSubCellHybridUpdates,
  triangleMaxZInCell,
} from './gpuVerify'
import type { ModelTargetMeshBuffer } from './tiledReplay'

// Cell (1, 1) with origin (0, 0) and cellSize = 1.0 spans [1.0, 2.0] × [1.0, 2.0],
// with cell center at (1.5, 1.5).
const cellGrid = {
  cols: 4,
  rows: 4,
  originX: 0,
  originY: 0,
  cellSize: 1.0,
  stockBottomZ: 0,
}

// 1. Sub-cell vertical fin (`0.02 mm` wide crest at x ∈ [1.10, 1.12]) inside cell (1, 1),
// missing the cell center (1.5, 1.5) completely!
{
  const mesh: ModelTargetMeshBuffer = {
    stride: 3,
    positions: new Float32Array([
      1.10, 1.05, 10.0,
      1.12, 1.05, 10.0,
      1.12, 1.95, 10.0,
      1.10, 1.95, 10.0,
    ]),
    index: new Uint32Array([0, 1, 2, 0, 2, 3]),
  }

  const hybrid = collectSubCellVerifyTriangles(cellGrid, [mesh])
  assert.equal(hybrid.noCentreTriangles.length, 2, 'both zero-center ridge triangles must be flagged')

  const targetHeights = new Float32Array(cellGrid.cols * cellGrid.rows).fill(cellGrid.stockBottomZ)
  const updates = evaluateSubCellHybridUpdates(cellGrid, [mesh], hybrid, targetHeights)
  assert.ok(updates.length >= 1, 'ridge cell (1, 1) must emit hybrid update')
  const cell11 = updates.find((u) => u.col === 1 && u.row === 1)
  assert.ok(cell11 !== undefined, 'cell (1, 1) must be updated by sub-cell hybrid pass')
  assert.ok(Math.abs(cell11.z - 10.0) <= 1e-6, `expected crest Z=10.0, got ${cell11.z}`)
  assert.ok(Math.abs(targetHeights[1 * cellGrid.cols + 1] - 10.0) <= 1e-6)

  // Neighboring cells outside [1.10, 1.12] × [1.05, 1.95] must NOT be touched.
  assert.equal(updates.some((u) => u.col !== 1 || u.row !== 1), false, 'outside cells must remain untouched')
}

// 2. `#1307` sliver spanning two cells along a cell boundary x ∈ [0.99, 1.01]
// missing both cell centers (0.5, 1.5) and (1.5, 1.5), sloping in Z from 2.0 to 8.0.
{
  const mesh: ModelTargetMeshBuffer = {
    stride: 3,
    positions: new Float32Array([
      0.99, 1.2, 2.0,
      1.01, 1.2, 4.0,
      1.00, 1.8, 8.0,
    ]),
    index: new Uint32Array([0, 1, 2]),
  }

  const hybrid = collectSubCellVerifyTriangles(cellGrid, [mesh])
  assert.equal(hybrid.noCentreTriangles.length, 1)

  const maxCell00 = triangleMaxZInCell(0.99, 1.2, 2.0, 1.01, 1.2, 4.0, 1.00, 1.8, 8.0, 0, 0, 1, 1)
  const maxCell11 = triangleMaxZInCell(0.99, 1.2, 2.0, 1.01, 1.2, 4.0, 1.00, 1.8, 8.0, 1, 1, 2, 2)
  assert.equal(maxCell00, -Infinity, 'cell (0, 0) should not intersect triangle in row 1')
  assert.ok(maxCell11 !== null && Math.abs(maxCell11 - 8.0) <= 1e-5, `cell (1, 1) peak should be 8.0, got ${maxCell11}`)

  const updates = evaluateSubCellHybridUpdates(cellGrid, [mesh], hybrid)
  const u01 = updates.find((u) => u.col === 0 && u.row === 1)
  const u11 = updates.find((u) => u.col === 1 && u.row === 1)
  assert.ok(u01 !== undefined && u01.z > 7.9, `straddling cell (0,1) should preserve peak ~8.0, got ${u01?.z}`)
  assert.ok(u11 !== undefined && u11.z > 7.9, `straddling cell (1,1) should preserve peak ~8.0, got ${u11?.z}`)
}

// 3. Broad triangle covering many cell centers is NOT flagged as sub-cell only.
{
  const mesh: ModelTargetMeshBuffer = {
    stride: 3,
    positions: new Float32Array([
      0.2, 0.2, 5.0,
      3.8, 0.2, 5.0,
      2.0, 3.8, 5.0,
    ]),
    index: new Uint32Array([0, 1, 2]),
  }
  const hybrid = collectSubCellVerifyTriangles(cellGrid, [mesh])
  assert.equal(hybrid.noCentreTriangles.length, 0, 'broad triangle covering cell centers should stay on GPU raster pass')
  assert.equal(hybrid.narrowCentreTriangles.length, 0)
  assert.equal(hybrid.zMin, 5.0)
  assert.equal(hybrid.zMax, 5.0)
}

// 4. Stride > 3 (Manifold numProp >= 4) indexed buffer + single-pass zMin/zMax bounds.
{
  const mesh: ModelTargetMeshBuffer = {
    stride: 5,
    positions: new Float32Array([
      // x, y, z, propA, propB
      0.2, 0.2, 2.0, 99, 88,
      3.8, 0.2, 7.5, 77, 66,
      2.0, 3.8, 4.0, 55, 44,
      1.10, 1.05, 11.25, 1, 2,
      1.12, 1.05, 11.25, 3, 4,
      1.12, 1.95, 11.25, 5, 6,
    ]),
    index: new Uint32Array([0, 1, 2, 3, 4, 5]),
  }
  const hybrid = collectSubCellVerifyTriangles(cellGrid, [mesh])
  assert.equal(hybrid.noCentreTriangles.length, 1)
  assert.equal(hybrid.zMin, 2.0)
  assert.equal(hybrid.zMax, 11.25)
  const updates = evaluateSubCellHybridUpdates(cellGrid, [mesh], hybrid)
  const cell11 = updates.find((u) => u.col === 1 && u.row === 1)
  assert.ok(cell11 !== undefined && Math.abs(cell11.z - 11.25) <= 1e-6)
}

console.log('gpuVerifyMath.test.ts: PASS')
