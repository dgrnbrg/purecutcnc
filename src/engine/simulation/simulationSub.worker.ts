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
 * `simulation:modelDeviationClassify`, `simulation:modelDeviationRegions`).
 *
 * Declares a minimal local worker scope locally rather than adding
 * `"WebWorker"` to `tsconfig` `lib`, avoiding DOM/WebWorker global collisions
 * and staying completely free of React, Zustand, Three.js, CSG, and DOM APIs.
 */

import {
  COMPUTE_LEASE_TIMEOUT_MS,
  COMPUTE_POOL_PROTOCOL_VERSION,
  collectTransferables,
  getRegisteredComputeKernel,
  isComputeWorkerRequest,
  registerComputeKernel,
  type ComputeKernel,
  type ComputeKernelInstance,
  type ComputeWorkerReply,
} from '../computePool/protocol'
import {
  MODEL_DEVIATION_CLASSIFY_KERNEL,
  MODEL_DEVIATION_REGIONS_KERNEL,
  MODEL_TARGET_STRIP_KERNEL,
  REPLAY_STRIP_KERNEL,
  SIMULATION_TILED_MULTIPLEX_KERNEL,
} from './tiledReplay'

export interface SimulationSubWorkerScope {
  postMessage(message: unknown, transfer?: Transferable[]): void
  onmessage: ((event: MessageEvent<unknown>) => void) | null
  onmessageerror: ((event: MessageEvent<unknown>) => void) | null
  close(): void
}

export interface SimulationSubLockManager {
  request(name: string, callback: () => void | Promise<void>): Promise<void>
}

export interface AttachSimulationSubWorkerOptions {
  readonly locks?: SimulationSubLockManager | null
  readonly leaseTimeoutMs?: number
}

export const SIMULATION_SUB_ECHO_KERNEL_ID = 'simulation:echo'

const ECHO_KERNEL: ComputeKernel<unknown, unknown, unknown> = {
  kernelId: SIMULATION_SUB_ECHO_KERNEL_ID,
  create() {
    return {
      run(jobs) {
        return jobs.map((job) => ({ jobIndex: job.jobIndex, payload: job.payload }))
      },
    }
  },
}

function registerSimulationSubKernels(): void {
  registerComputeKernel(ECHO_KERNEL)
  registerComputeKernel(REPLAY_STRIP_KERNEL)
  registerComputeKernel(MODEL_TARGET_STRIP_KERNEL)
  registerComputeKernel(MODEL_DEVIATION_CLASSIFY_KERNEL)
  registerComputeKernel(MODEL_DEVIATION_REGIONS_KERNEL)
  registerComputeKernel(SIMULATION_TILED_MULTIPLEX_KERNEL)
}

registerSimulationSubKernels()

function resolveDefaultLocks(): SimulationSubLockManager | null {
  if (typeof navigator === 'undefined') return null
  const locks = (navigator as { locks?: unknown }).locks
  if (locks !== null && typeof locks === 'object' && typeof (locks as SimulationSubLockManager).request === 'function') {
    return locks as SimulationSubLockManager
  }
  return null
}

export function attachSimulationSubWorker(
  scope: SimulationSubWorkerScope,
  options: AttachSimulationSubWorkerOptions = {},
): { readonly dispose: () => void } {
  registerSimulationSubKernels()
  const lockManager = options.locks !== undefined ? options.locks : resolveDefaultLocks()
  const leaseTimeoutMs = options.leaseTimeoutMs ?? COMPUTE_LEASE_TIMEOUT_MS

  let activeFactory: ComputeKernel<unknown, unknown, unknown> | null = null
  let activeKernel: ComputeKernelInstance<unknown, unknown> | null = null
  let installedEpoch = -1
  let leaseTimer: ReturnType<typeof setTimeout> | null = null
  let closed = false
  const watchedLocks = new Set<string>()

  const post = (reply: ComputeWorkerReply, transfer: Transferable[] = []): void => {
    if (closed) return
    scope.postMessage(reply, transfer)
  }

  const clearLeaseTimer = (): void => {
    if (leaseTimer !== null) {
      clearTimeout(leaseTimer)
      leaseTimer = null
    }
  }

  const disposeKernel = (): void => {
    if (activeKernel !== null) {
      try {
        activeKernel.dispose?.()
      } catch {
        // Best-effort kernel cleanup.
      }
    }
    activeKernel = null
    activeFactory = null
    installedEpoch = -1
  }

  const terminateSelf = (): void => {
    if (closed) return
    closed = true
    clearLeaseTimer()
    disposeKernel()
    scope.close()
  }

  const armLeaseTimer = (): void => {
    clearLeaseTimer()
    if (closed) return
    leaseTimer = setTimeout(() => {
      terminateSelf()
    }, leaseTimeoutMs)
    ;(leaseTimer as unknown as { unref?: () => void }).unref?.()
  }

  const watchParentLock = (parentLockName: string | undefined): boolean => {
    if (lockManager === null || typeof parentLockName !== 'string' || parentLockName.length === 0) {
      return false
    }
    if (!watchedLocks.has(parentLockName)) {
      watchedLocks.add(parentLockName)
      clearLeaseTimer()
      try {
        void Promise.resolve(lockManager.request(parentLockName, () => {
          terminateSelf()
        })).catch(() => {
          if (!closed && watchedLocks.size > 0) {
            watchedLocks.delete(parentLockName)
            armLeaseTimer()
          }
        })
      } catch {
        watchedLocks.delete(parentLockName)
        return false
      }
    }
    return true
  }

  const reportError = (
    epoch: number,
    batchId: number,
    phase: 'setup' | 'compute',
    error: unknown,
  ): void => {
    post({
      kind: 'error',
      epoch,
      batchId,
      phase,
      message: error instanceof Error ? (error.stack ?? error.message) : String(error),
    })
  }

  scope.onmessage = (event: MessageEvent<unknown>): void => {
    if (closed) return
    const raw = event.data
    if (!isComputeWorkerRequest(raw)) {
      reportError(-1, -1, 'setup', new Error('simulation sub-worker: unreadable request'))
      return
    }
    try {
      switch (raw.kind) {
        case 'install': {
          if (!watchParentLock(raw.parentLockName)) {
            armLeaseTimer()
          }
          if (raw.protocolVersion !== COMPUTE_POOL_PROTOCOL_VERSION) {
            throw new Error(
              `simulation sub-worker: protocol version ${raw.protocolVersion} is not ${COMPUTE_POOL_PROTOCOL_VERSION}`,
            )
          }
          const nextFactory = getRegisteredComputeKernel(raw.kernelId)
          if (nextFactory === undefined) {
            throw new Error(`simulation sub-worker: unknown kernel ${raw.kernelId}`)
          }
          disposeKernel()
          activeFactory = nextFactory
          activeKernel = nextFactory.create(raw.setup)
          installedEpoch = raw.epoch
          post({
            kind: 'installed',
            protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION,
            epoch: raw.epoch,
          })
          return
        }
        case 'batch': {
          if (watchedLocks.size === 0) {
            armLeaseTimer()
          }
          if (activeKernel === null || installedEpoch !== raw.epoch) {
            reportError(
              raw.epoch,
              raw.batchId,
              'setup',
              new Error('simulation sub-worker: batch arrived without matching installed context'),
            )
            return
          }
          const results = activeKernel.run(raw.jobs)
          const transfer = activeFactory?.resultTransfer
            ? activeFactory.resultTransfer(results)
            : collectTransferables(results)
          post(
            { kind: 'result', epoch: raw.epoch, batchId: raw.batchId, results },
            transfer as Transferable[],
          )
          return
        }
        case 'ping':
          if (watchedLocks.size === 0) {
            armLeaseTimer()
          }
          return
        case 'releaseContext':
          if (raw.epoch === installedEpoch || installedEpoch === -1) {
            disposeKernel()
          }
          return
        case 'dispose':
          terminateSelf()
          return
      }
    } catch (error) {
      const phase = raw.kind === 'install' ? 'setup' : 'compute'
      const epoch = 'epoch' in raw && typeof raw.epoch === 'number' ? raw.epoch : -1
      const batchId = 'batchId' in raw && typeof raw.batchId === 'number' ? raw.batchId : -1
      reportError(epoch, batchId, phase, error)
    }
  }

  scope.onmessageerror = (): void => {
    reportError(-1, -1, 'setup', new Error('simulation sub-worker: failed to deserialise incoming message'))
  }

  post({ kind: 'ready', protocolVersion: COMPUTE_POOL_PROTOCOL_VERSION })

  return {
    dispose: terminateSelf,
  }
}

declare const self: SimulationSubWorkerScope | undefined

if (typeof self !== 'undefined' && typeof self.postMessage === 'function') {
  attachSimulationSubWorker(self)
}
