# INDEX — src/engine/computePool/

Transport-agnostic multi-worker `ComputePool` core (Seam 1). Zero DOM, zero WebWorker globals, and zero `SharedArrayBuffer` dependencies.

## Files
- `protocol.ts` — versioned wire contract (`COMPUTE_POOL_PROTOCOL_VERSION = 1`), `ComputeKernel<TSetup, TJob, TResult>`, `ComputeWorkerPort` / `ComputeWorkerSource`, kernel registry (`registerComputeKernel`, `getRegisteredComputeKernel`), byte-accounting (`estimateSetupBytes`), and recursive `ArrayBuffer` transfer helpers (`copyComputeSetup`, `collectTransferables`).
- `pool.ts` — `createComputePool()` and `planComputePool()`: `min(jobCount, 8, max(1, availableParallelism - 2), floor(512 MiB / perWorkerBytes))` governor, unknown-concurrency serial fallback, warm context retention across `runBatch()` calls until `releaseContext()` / `dispose()`, strict `jobIndex` deterministic assembly, stale-epoch/stale-batch rejection, duplicate/missing/out-of-range index refusal, `observed()` promise hygiene, and setup-failure serial recovery vs. compute-error propagation.
- `nodeTransport.ts` — Node `worker_threads` `ComputeWorkerSource` (`tsx/esm/api` bootstrap for Node 20+ compatibility) with dynamic kernel module registration (`kernelModules` / `registerNodeKernelModule`) so downstream waves register kernels without editing `nodeTransport.ts`.
- `pool.test.ts` — unit, failure-recovery, budget-clamping, ordering, warm-context-reuse, and real `worker_threads` tests.
