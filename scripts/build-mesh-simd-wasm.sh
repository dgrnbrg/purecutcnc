#!/usr/bin/env bash
# Copyright 2026 Franja (Frank) Povazanj
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Reproducible build script for:
#   - src/engine/meshSimdWasm/mesh_kernel_simd128.wasm (-msimd128)
# Compiles src/engine/meshSimdWasm/mesh_kernel.c via Clang wasm32 (-O3
# -ffreestanding -nostdlib -fno-builtin) and links deterministically via
# wasm-ld (from pinned wasi-sdk-35.0 or LLVM lld), then checks binary size
# (< 150 KB), WebAssembly.validate(), and SHA-256 parity (--check).
#
# Toolchain prerequisite (for rebuilding or running --check):
#   Install wasi-sdk-35.0 (https://github.com/WebAssembly/wasi-sdk/releases/tag/wasi-sdk-35)
#   to /opt/wasi-sdk or ~/.local/wasi-sdk (or set WASI_SDK_PATH, or set
#   CLANG_WASM + WASM_LD).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SRC="$REPO_ROOT/src/engine/meshSimdWasm/mesh_kernel.c"
OUT_SIMD="$REPO_ROOT/src/engine/meshSimdWasm/mesh_kernel_simd128.wasm"
MAX_BYTES=153600

# shellcheck source=scripts/wasm-build-common.sh
source "$SCRIPT_DIR/wasm-build-common.sh"

wasm_parse_check_flag "$@"
WASI_SDK="$(wasm_find_wasi_sdk || true)"
CLANG="$(wasm_find_tool "build-mesh-simd-wasm" "${CLANG_WASM:-}" "$WASI_SDK" "bin/clang" "clang" "/opt/homebrew/opt/llvm/bin/clang")"
WASM_LD_BIN="$(wasm_find_tool "build-mesh-simd-wasm" "${WASM_LD:-}" "$WASI_SDK" "bin/wasm-ld" "wasm-ld" "/opt/homebrew/opt/lld/bin/wasm-ld" "/opt/homebrew/opt/llvm/bin/wasm-ld")"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

OBJ="$TMP_DIR/simd128.o"
BUILT="$TMP_DIR/simd128.wasm"

"$CLANG" \
  --target=wasm32 \
  -ffreestanding \
  -O3 \
  -nostdlib \
  -fno-builtin \
  -fno-exceptions \
  -fvisibility=hidden \
  -Wall \
  -Wextra \
  -Werror \
  -msimd128 \
  -c "$SRC" \
  -o "$OBJ"

"$WASM_LD_BIN" \
  --no-entry \
  --export-dynamic \
  --export=__heap_base \
  --stack-first \
  -z stack-size=65536 \
  --strip-all \
  --gc-sections \
  "$OBJ" \
  -o "$BUILT"

wasm_verify_and_finalize \
  "build-mesh-simd-wasm (simd128)" \
  "$BUILT" \
  "$OUT_SIMD" \
  "$MAX_BYTES" \
  "$CHECK_ONLY" \
  "$WASM_LD_BIN"
