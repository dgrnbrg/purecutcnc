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
 * Node `worker_threads` transport for `ComputePool` (Seam 1).
 *
 * Mirrors `rotaryAngleNodeTransport.ts`:
 * - Uses an evaluated plain-JS bootstrap importing `tsx/esm/api` so TypeScript
 *   kernel modules load cleanly on Node 20+.
 * - Supports dynamic kernel module registration via `kernelModules` option or
 *   `registerNodeKernelModule()` so downstream waves (e.g. Wave 2 `#28`) can
 *   register `surfaceParallelKernels.ts` without modifying this file.
 * - Reports worker errors and non-zero exits as transport failures so the pool
 *   falls back cleanly to serial execution.
 */

import { availableParallelism } from 'node:os'
import { isAbsolute } from 'node:path'
import { pathToFileURL } from 'node:url'
import { Worker } from 'node:worker_threads'

import type {
  ComputeWorkerPort,
  ComputeWorkerReply,
  ComputeWorkerRequest,
  ComputeWorkerSource,
} from './protocol'
import { isComputeWorkerReply } from './protocol'
import { isSharedMemoryAvailable } from './sharedMemory'

const PROTOCOL_URL = new URL('./protocol.ts', import.meta.url).href
const SHARED_MEMORY_URL = new URL('./sharedMemory.ts', import.meta.url).href
const registeredKernelModules = new Set<string>()

function resolveModuleUrl(moduleSpecifier: string): string {
  if (moduleSpecifier.startsWith('file://')) return moduleSpecifier
  if (isAbsolute(moduleSpecifier)) return pathToFileURL(moduleSpecifier).href
  return new URL(moduleSpecifier, import.meta.url).href
}

/**
 * Register a TypeScript/ESM kernel module to be loaded inside Node
 * `worker_threads` workers before dispatching `install`.
 */
export function registerNodeKernelModule(moduleSpecifier: string): void {
  registeredKernelModules.add(resolveModuleUrl(moduleSpecifier))
}

export interface NodeComputeWorkerSourceOptions {
  readonly availableParallelism?: number
  readonly kernelModules?: readonly string[]
}

const NODE_WORKER_BOOTSTRAP = `
const { parentPort, workerData } = require('node:worker_threads');
import('tsx/esm/api')
  .then(async (tsx) => {
    const protocol = await tsx.tsImport(workerData.protocolUrl, workerData.baseUrl);
    const sharedMemory = await tsx.tsImport(workerData.sharedMemoryUrl, workerData.baseUrl);
    for (const moduleUrl of workerData.kernelModuleUrls) {
      await tsx.tsImport(moduleUrl, workerData.baseUrl);
    }

    let kernel = null;
    let factory = null;
    let installedEpoch = -1;

    const post = (reply, transfer = []) => {
      parentPort.postMessage(reply, transfer);
    };

    const reportError = (epoch, batchId, phase, error) => {
      post({
        kind: 'error',
        epoch,
        batchId,
        phase,
        message: error instanceof Error ? (error.stack || error.message) : String(error),
      });
    };

    post({ kind: 'ready', protocolVersion: protocol.COMPUTE_POOL_PROTOCOL_VERSION });

    parentPort.on('message', (message) => {
      if (!protocol.isComputeWorkerRequest(message)) {
        reportError(-1, -1, 'setup', new Error('compute worker: unreadable request'));
        return;
      }
      try {
        switch (message.kind) {
          case 'install': {
            if (message.protocolVersion !== protocol.COMPUTE_POOL_PROTOCOL_VERSION) {
              throw new Error(
                'compute worker: protocol version ' + message.protocolVersion
                + ' is not ' + protocol.COMPUTE_POOL_PROTOCOL_VERSION,
              );
            }
            const nextFactory = protocol.getRegisteredComputeKernel(message.kernelId);
            if (!nextFactory) {
              throw new Error('compute worker: unknown kernel ' + message.kernelId);
            }
            if (kernel && typeof kernel.dispose === 'function') {
              kernel.dispose();
            }
            factory = nextFactory;
            kernel = nextFactory.create(message.setup);
            installedEpoch = message.epoch;
            post({
              kind: 'installed',
              protocolVersion: protocol.COMPUTE_POOL_PROTOCOL_VERSION,
              epoch: message.epoch,
            });
            return;
          }
          case 'batch': {
            if (!kernel || installedEpoch !== message.epoch) {
              reportError(
                message.epoch,
                message.batchId,
                'setup',
                new Error('compute worker: batch arrived without matching installed context'),
              );
              return;
            }
            let results;
            if (message.workQueue) {
              const queue = sharedMemory.AtomicsWorkQueue.fromBuffer(
                message.workQueue.buffer,
                message.workQueue.totalJobs,
              );
              results = [];
              while (true) {
                const idx = queue.claimNext();
                if (idx < 0) break;
                const job = message.jobs[idx];
                if (!job) continue;
                const one = kernel.run([job]);
                for (let i = 0; i < one.length; i += 1) {
                  results.push(one[i]);
                }
              }
            } else {
              results = kernel.run(message.jobs);
            }
            const transfer = factory && typeof factory.resultTransfer === 'function'
              ? factory.resultTransfer(results)
              : protocol.collectTransferables(results);
            post({
              kind: 'result',
              epoch: message.epoch,
              batchId: message.batchId,
              results,
            }, transfer);
            return;
          }
          case 'releaseContext': {
            if (kernel && typeof kernel.dispose === 'function') {
              kernel.dispose();
            }
            kernel = null;
            factory = null;
            installedEpoch = -1;
            return;
          }
          case 'ping':
            return;
          case 'dispose': {
            if (kernel && typeof kernel.dispose === 'function') {
              kernel.dispose();
            }
            kernel = null;
            factory = null;
            installedEpoch = -1;
            return;
          }
        }
      } catch (error) {
        const phase = message.kind === 'install' ? 'setup' : 'compute';
        const epoch = typeof message.epoch === 'number' ? message.epoch : -1;
        const batchId = typeof message.batchId === 'number' ? message.batchId : -1;
        reportError(epoch, batchId, phase, error);
      }
    });
  })
  .catch((error) => {
    parentPort.postMessage({
      kind: 'error',
      epoch: -1,
      batchId: -1,
      phase: 'setup',
      message: 'compute pool worker bootstrap failed: ' + String(error && error.stack ? error.stack : error),
    });
  });
`

class NodeComputeWorkerPort<TSetup, TJob, TResult> implements ComputeWorkerPort<TSetup, TJob, TResult> {
  private readonly worker: Worker
  private replyHandler: ((reply: ComputeWorkerReply<TResult>) => void) | null = null
  private failureHandler: ((error: Error) => void) | null = null
  private readonly bufferedReplies: ComputeWorkerReply<TResult>[] = []
  private bufferedFailure: Error | null = null
  private terminated = false
  private pendingRefs = 0

  constructor(kernelModuleUrls: readonly string[]) {
    this.worker = new Worker(NODE_WORKER_BOOTSTRAP, {
      eval: true,
      workerData: {
        protocolUrl: PROTOCOL_URL,
        sharedMemoryUrl: SHARED_MEMORY_URL,
        baseUrl: import.meta.url,
        kernelModuleUrls,
      },
    })
    this.worker.unref()
    this.worker.on('message', (data: unknown) => {
      if (isComputeWorkerReply(data)) {
        this.deliver(data as ComputeWorkerReply<TResult>)
      }
    })
    this.worker.on('error', (error: Error) => {
      this.fail(error)
    })
    this.worker.on('exit', (code: number) => {
      if (this.terminated) return
      this.fail(new Error(`compute pool node worker exited with code ${code}`))
    })
  }

  private deliver(reply: ComputeWorkerReply<TResult>): void {
    if (reply.kind === 'installed' || reply.kind === 'result' || reply.kind === 'error') {
      this.pendingRefs = Math.max(0, this.pendingRefs - 1)
      if (this.pendingRefs === 0) this.worker.unref()
    } else if (reply.kind === 'ready') {
      if (this.pendingRefs === 0) this.worker.unref()
    }
    if (this.replyHandler === null) this.bufferedReplies.push(reply)
    else this.replyHandler(reply)
  }

  private fail(error: Error): void {
    if (this.terminated) return
    this.terminated = true
    this.pendingRefs = 0
    this.worker.unref()
    if (this.failureHandler === null) this.bufferedFailure = error
    else this.failureHandler(error)
  }

  post(message: ComputeWorkerRequest<TSetup, TJob>, transfer: readonly ArrayBuffer[]): void {
    if (this.terminated) throw new Error('compute pool node worker is terminated')
    if (message.kind === 'install' || message.kind === 'batch') {
      if (this.pendingRefs === 0) this.worker.ref()
      this.pendingRefs += 1
      try {
        this.worker.postMessage(message, transfer as ArrayBuffer[])
      } catch (error) {
        this.pendingRefs = Math.max(0, this.pendingRefs - 1)
        if (this.pendingRefs === 0) this.worker.unref()
        throw error
      }
      return
    }
    if (message.kind === 'releaseContext' || message.kind === 'dispose') {
      this.pendingRefs = 0
      this.worker.unref()
    }
    this.worker.postMessage(message, transfer as ArrayBuffer[])
  }

  onReply(handler: (reply: ComputeWorkerReply<TResult>) => void): void {
    this.replyHandler = handler
    while (this.bufferedReplies.length > 0) {
      handler(this.bufferedReplies.shift()!)
    }
  }

  onFailure(handler: (error: Error) => void): void {
    this.failureHandler = handler
    if (this.bufferedFailure !== null) {
      const error = this.bufferedFailure
      this.bufferedFailure = null
      handler(error)
    }
  }

  async terminate(): Promise<void> {
    if (this.terminated) return
    this.terminated = true
    this.pendingRefs = 0
    this.worker.unref()
    await this.worker.terminate()
  }
}

export function createNodeComputeWorkerSource<TSetup = unknown, TJob = unknown, TResult = unknown>(
  options: NodeComputeWorkerSourceOptions = {},
): ComputeWorkerSource<TSetup, TJob, TResult> {
  const kernelModuleUrls = [
    ...new Set([
      ...registeredKernelModules,
      ...(options.kernelModules ?? []).map(resolveModuleUrl),
    ]),
  ]
  return {
    availableParallelism: options.availableParallelism ?? availableParallelism(),
    supportsSharedMemory: isSharedMemoryAvailable(),
    create: () => new NodeComputeWorkerPort<TSetup, TJob, TResult>(kernelModuleUrls),
  }
}
