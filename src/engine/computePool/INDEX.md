# INDEX — src/engine/computePool/

Transport-agnostic multi-worker `ComputePool` core (Seam 1). Zero DOM and zero WebWorker globals; progressive `SharedArrayBuffer` + `Atomics` work-stealing with automatic `Transferable` fallback when un-isolated.

## Files
- `protocol.ts` — versioned wire contract (`COMPUTE_POOL_PROTOCOL_VERSION = 1`), `ComputeKernel<TSetup, TJob, TResult>`, `ComputeWorkerPort` / `ComputeWorkerSource`, kernel registry (`registerComputeKernel`, `getRegisteredComputeKernel`), byte-accounting (`estimateSetupBytes`, `estimateSetupByteBreakdown`), and recursive `ArrayBuffer` transfer/clone helpers (`copyComputeSetup`, `collectTransferables`) that preserve shared buffers without copying.
- `pool.ts` — `createComputePool()`, `planComputePool()`, and `estimateTotalPoolBytes()`: `min(jobCount, 8, max(1, availableParallelism - 2), budgetWorkers)` governor charging shared buffers `1x` and private per-worker buffers `Nx` in `inflightBytes` under the `512 MiB` budget, unknown-concurrency serial fallback, warm context retention, `AtomicsWorkQueue` dynamic work-stealing dispatch when isolated, strict `jobIndex` deterministic assembly, stale-epoch/stale-batch rejection, `observed()` promise hygiene, and setup-failure serial recovery vs. compute-error propagation.
- `sharedMemory.ts` — `isSharedMemoryAvailable()`, `SharedBufferArena`, `AtomicsWorkQueue` (`Atomics.add` lock-free claiming + `Atomics` instant abort flag), and `toSharedTypedArray()` / `cloneToNonShared()` with graceful non-shared `ArrayBuffer` fallback when `crossOriginIsolated === false`.
- `nodeTransport.ts` — Node `worker_threads` `ComputeWorkerSource` (`tsx/esm/api` bootstrap for Node 20+ compatibility) with `AtomicsWorkQueue` stealing and dynamic kernel module registration (`kernelModules` / `registerNodeKernelModule`).
- `pool.test.ts` — unit, failure-recovery, budget-clamping, ordering, warm-context-reuse, and real `worker_threads` tests.
- `sharedMemory.test.ts` — `SharedBufferArena`, concurrent multi-worker `AtomicsWorkQueue` claiming without drops/duplicates, abort propagation, `1x` `inflightBytes` budget accounting, un-isolated fallback, and non-shared WebGL staging copy tests.
