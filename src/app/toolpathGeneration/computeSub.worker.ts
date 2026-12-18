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
 * Nested ES module compute sub-worker spawned directly inside `toolpath.worker.ts`.
 *
 * Delegates protocol handling, multi-context residency, Web-Lock parent-death
 * teardown, and lease-timer fallback to `src/engine/computePool/subWorkerRunner.ts`.
 */

import { registerComputeKernel } from '../../engine/computePool/protocol'
import {
  attachComputeSubWorkerScope,
  createEchoComputeKernel,
  type ComputeSubWorkerLockManager,
  type ComputeSubWorkerScopeLike,
} from '../../engine/computePool/subWorkerRunner'
import { initMeshSimdWasm, isMeshSimdWasmReady } from '../../engine/meshSimdWasm'
import { initClipper2Wasm, isClipper2WasmReady } from '../../engine/clipper2Wasm'
import { registerAllSimulationKernels } from '../../engine/simulation/tiledReplay'
import { registerAllSurfaceParallelKernels } from '../../engine/toolpaths/surfaceParallelKernels'
import { clearWorkerGeometryCache } from '../../engine/toolpaths/workerGeometryCache'

export type ComputeSubWorkerScope = ComputeSubWorkerScopeLike
export type ComputeSubLockManager = ComputeSubWorkerLockManager

export interface AttachComputeSubWorkerOptions {
  readonly locks?: ComputeSubLockManager | null
  readonly leaseTimeoutMs?: number
}

export const COMPUTE_SUB_WORKER_ECHO_KERNEL_ID = 'compute-pool:echo'

registerComputeKernel(createEchoComputeKernel(COMPUTE_SUB_WORKER_ECHO_KERNEL_ID))
registerAllSurfaceParallelKernels()
registerAllSimulationKernels()

export function attachComputeSubWorker(
  scope: ComputeSubWorkerScope,
  options: AttachComputeSubWorkerOptions = {},
): { readonly dispose: () => void } {
  const wasmInitPromises: Promise<unknown>[] = []
  if (!isMeshSimdWasmReady()) wasmInitPromises.push(initMeshSimdWasm())
  if (!isClipper2WasmReady()) wasmInitPromises.push(initClipper2Wasm())
  const startupPromise = wasmInitPromises.length > 0 ? Promise.all(wasmInitPromises) : null
  return attachComputeSubWorkerScope(scope, {
    label: 'compute sub-worker',
    locks: options.locks,
    leaseTimeoutMs: options.leaseTimeoutMs,
    startupPromise,
    onClearCache: clearWorkerGeometryCache,
  })
}

declare const self: ComputeSubWorkerScope | undefined

if (typeof self !== 'undefined' && typeof self.postMessage === 'function') {
  attachComputeSubWorker(self)
}
