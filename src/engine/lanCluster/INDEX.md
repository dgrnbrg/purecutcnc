# INDEX — src/engine/lanCluster/

Opt-in machine-local LAN distributed CPU/GPU compute cluster (Plan E). Integrates directly with Seam 1 (`src/engine/computePool/`) without creating a competing pool or serializing any state into `.camj`.

## Files
- `lz4Codec.ts` — pure-TypeScript deterministic LZ4 block compressor/decompressor (`compressLz4Block`, `decompressLz4Block`) and bounded frame codec (`encodeLz4Frame`, `decodeLz4Frame`) validating magic and uncompressed size before allocation.
- `protocol.ts` — binary wire framing (`PCL1`), `64 KiB` SCTP-safe chunking & reassembly (`chunkLanFrame`, `LanChunkReassembler`), typed-array-preserving binary value serialization, SHA-256 content-addressed `HAVE_BLOB`/`PUT_BLOB` LRU cache (`LanBlobCache`, `extractSetupBlobs`, `hydrateSetupBlobs`), and WebCrypto `HMAC-SHA256` pairing authentication.
- `costModelRouter.ts` — `LanCostModelRouter` with live EWMA RTT/bandwidth/throughput telemetry, `T_tx_in + T_remote + T_tx_out < 0.70 * T_local` offload gate (`shouldOffloadToLan`), core-weighted job splitting, circuit breaker, and hedged local straggler recovery.
- `wsTransport.ts` — browser & Node portable binary `WebSocket` `ComputeWorkerPort` / `LanPeerPort` adapter (`createLanWsClientPort`, `createLanWsWorkerSource`).
- `webrtcTransport.ts` — `RTCDataChannel` `ComputeWorkerPort` / `LanPeerPort` adapter (`createLanWebRtcClientPort`, `attachLanWebRtcWorkerHost`) with `64 KiB` chunking and `bufferedAmountLowThreshold` flow control.
- `lanProtocolAndRouter.test.ts` — unit tests for LZ4 fuzz/bounds/corruption rejection, frame pre-allocation limits, HMAC-SHA256 auth rejection, SHA-256 `HAVE_BLOB` deduplication, `costModelRouter` offload gate, and degraded-peer local fallback.
- `lanDaemonIntegration.test.ts` — real loopback WebSocket integration tests against `scripts/lan-worker-daemon.ts` (auth mismatch rejection, zero-resend mesh cache hit, `SIGKILL` hedged local recovery, and Safari `64 KiB` SCTP chunking verification).
