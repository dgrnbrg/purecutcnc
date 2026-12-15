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
 * Dedicated ES module simulation sub-worker running `ComputePool` kernels
 * (`simulation:replayStrip`, `simulation:modelTargetStrip`,
 * `simulation:modelDeviationClassify`, `simulation:modelDeviationRegions`,
 * `simulation:tiled`).
 *
 * Delegates protocol handling, multi-context residency, Web-Lock parent-death
 * teardown, and lease-timer fallback to `src/engine/computePool/subWorkerRunner.ts`.
 */

import { registerComputeKernel } from '../computePool/protocol'
import {
  attachComputeSubWorkerScope,
  createEchoComputeKernel,
  type ComputeSubWorkerLockManager,
  type ComputeSubWorkerScopeLike,
} from '../computePool/subWorkerRunner'
import { clearWorkerGeometryCache } from '../toolpaths/workerGeometryCache'
import { registerAllSimulationKernels } from './tiledReplay'

export type SimulationSubWorkerScope = ComputeSubWorkerScopeLike
export type SimulationSubLockManager = ComputeSubWorkerLockManager

export interface AttachSimulationSubWorkerOptions {
  readonly locks?: SimulationSubLockManager | null
  readonly leaseTimeoutMs?: number
}

export const SIMULATION_SUB_ECHO_KERNEL_ID = 'simulation:echo'

const ECHO_KERNEL = createEchoComputeKernel(SIMULATION_SUB_ECHO_KERNEL_ID)

function registerSimulationSubKernels(): void {
  registerComputeKernel(ECHO_KERNEL)
  registerAllSimulationKernels()
}

registerSimulationSubKernels()

export function attachSimulationSubWorker(
  scope: SimulationSubWorkerScope,
  options: AttachSimulationSubWorkerOptions = {},
): { readonly dispose: () => void } {
  registerSimulationSubKernels()
  return attachComputeSubWorkerScope(scope, {
    label: 'simulation sub-worker',
    locks: options.locks,
    leaseTimeoutMs: options.leaseTimeoutMs,
    onClearCache: clearWorkerGeometryCache,
  })
}

declare const self: SimulationSubWorkerScope | undefined

if (typeof self !== 'undefined' && typeof self.postMessage === 'function') {
  attachSimulationSubWorker(self)
}
