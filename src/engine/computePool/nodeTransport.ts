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
 *   `registerNodeKernelModule()` so downstream waves can register kernels
 *   without modifying this file.
 * - Tracks per-request `activeRequestTokens` (`install:${epoch}`,
 *   `batch:${epoch}:${batchId}`) so `releaseContext` never prematurely unrefs
 *   a worker with an in-flight request.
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

const RUNNER_URL = new URL('./subWorkerRunner.ts', import.meta.url).href
const WORKER_GEOMETRY_CACHE_URL = new URL('../toolpaths/workerGeometryCache.ts', import.meta.url).href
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
    const runner = await tsx.tsImport(workerData.runnerUrl, workerData.baseUrl);
    let onClearCache;
    if (workerData.workerGeometryCacheUrl) {
      try {
        const geomCache = await tsx.tsImport(workerData.workerGeometryCacheUrl, workerData.baseUrl);
        if (typeof geomCache.clearWorkerGeometryCache === 'function') {
          onClearCache = geomCache.clearWorkerGeometryCache;
        }
      } catch {
        // Optional geometry cache module.
      }
    }
    for (const moduleUrl of workerData.kernelModuleUrls) {
      await tsx.tsImport(moduleUrl, workerData.baseUrl);
    }
    const scope = {
      postMessage: (reply, transfer) => parentPort.postMessage(reply, transfer),
      onmessage: null,
      onmessageerror: null,
      close: () => {},
    };
    runner.attachComputeSubWorkerScope(scope, {
      label: 'compute worker',
      locks: null,
      disableLeaseTimer: true,
      closeOnDispose: false,
      onClearCache,
    });
    parentPort.on('message', (data) => {
      if (scope.onmessage) scope.onmessage({ data });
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

export function requestTokenFor(message: ComputeWorkerRequest<unknown, unknown>): string | null {
  if (message.kind === 'install') return `install:${message.epoch}`
  if (message.kind === 'batch') return `batch:${message.epoch}:${message.batchId}`
  return null
}

class NodeComputeWorkerPort<TSetup, TJob, TResult> implements ComputeWorkerPort<TSetup, TJob, TResult> {
  private readonly worker: Worker
  private replyHandler: ((reply: ComputeWorkerReply<TResult>) => void) | null = null
  private failureHandler: ((error: Error) => void) | null = null
  private readonly bufferedReplies: ComputeWorkerReply<TResult>[] = []
  private bufferedFailure: Error | null = null
  private terminated = false
  private readonly activeRequestTokens = new Set<string>()

  constructor(kernelModuleUrls: readonly string[]) {
    this.worker = new Worker(NODE_WORKER_BOOTSTRAP, {
      eval: true,
      workerData: {
        runnerUrl: RUNNER_URL,
        workerGeometryCacheUrl: WORKER_GEOMETRY_CACHE_URL,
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

  private removeTokenForReply(reply: ComputeWorkerReply<TResult>): void {
    if (reply.kind === 'installed') {
      if (reply.epoch !== undefined) {
        this.activeRequestTokens.delete(`install:${reply.epoch}`)
      } else {
        for (const token of this.activeRequestTokens) {
          if (token.startsWith('install:')) {
            this.activeRequestTokens.delete(token)
            break
          }
        }
      }
      return
    }
    if (reply.kind === 'result') {
      this.activeRequestTokens.delete(`batch:${reply.epoch}:${reply.batchId}`)
      return
    }
    if (reply.kind === 'error') {
      if (reply.phase === 'setup' && reply.batchId < 0 && reply.epoch >= 0) {
        this.activeRequestTokens.delete(`install:${reply.epoch}`)
      } else if (reply.epoch >= 0 && reply.batchId >= 0) {
        this.activeRequestTokens.delete(`batch:${reply.epoch}:${reply.batchId}`)
      }
    }
  }

  private deliver(reply: ComputeWorkerReply<TResult>): void {
    if (reply.kind === 'installed' || reply.kind === 'result' || reply.kind === 'error') {
      this.removeTokenForReply(reply)
      if (this.activeRequestTokens.size === 0) this.worker.unref()
    } else if (reply.kind === 'ready') {
      if (this.activeRequestTokens.size === 0) this.worker.unref()
    }
    if (this.replyHandler === null) this.bufferedReplies.push(reply)
    else this.replyHandler(reply)
  }

  private fail(error: Error): void {
    if (this.terminated) return
    this.terminated = true
    this.activeRequestTokens.clear()
    this.worker.unref()
    if (this.failureHandler === null) this.bufferedFailure = error
    else this.failureHandler(error)
  }

  post(message: ComputeWorkerRequest<TSetup, TJob>, transfer: readonly ArrayBuffer[]): void {
    if (this.terminated) throw new Error('compute pool node worker is terminated')
    const token = requestTokenFor(message as ComputeWorkerRequest<unknown, unknown>)
    if (token !== null) {
      if (this.activeRequestTokens.size === 0) this.worker.ref()
      this.activeRequestTokens.add(token)
      try {
        this.worker.postMessage(message, transfer as ArrayBuffer[])
      } catch (error) {
        this.activeRequestTokens.delete(token)
        if (this.activeRequestTokens.size === 0) this.worker.unref()
        throw error
      }
      return
    }
    if (message.kind === 'dispose') {
      this.activeRequestTokens.clear()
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
    this.activeRequestTokens.clear()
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
