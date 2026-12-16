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
#   - src/engine/clipper2Wasm/clipper2_simd128.wasm (-msimd128)
# Compiles src/engine/clipper2Wasm/clipper2_wasm.cpp (which includes unaltered
# upstream Boost-1.0 Clipper2 C++17 sources) against pinned wasi-sdk-35.0
# (wasi-libc + noeh libc++ sysroot) and links via wasm-ld into a pure,
# zero-import standalone .wasm binary (no Emscripten or WASI JS glue), then
# checks binary size (< 256 KB), WebAssembly.validate(), zero imports, and
# SHA-256 parity (--check).
#
# Toolchain prerequisite (for rebuilding or running --check):
#   Install wasi-sdk-35.0 (https://github.com/WebAssembly/wasi-sdk/releases/tag/wasi-sdk-35)
#   to /opt/wasi-sdk or ~/.local/wasi-sdk (or set WASI_SDK_PATH).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SRC="$REPO_ROOT/src/engine/clipper2Wasm/clipper2_wasm.cpp"
VENDOR_INCLUDE="$REPO_ROOT/src/engine/clipper2Wasm/vendor/clipper2/include"
OUT_WASM="$REPO_ROOT/src/engine/clipper2Wasm/clipper2_simd128.wasm"
MAX_BYTES=262144

# shellcheck source=scripts/wasm-build-common.sh
source "$SCRIPT_DIR/wasm-build-common.sh"

wasm_parse_check_flag "$@"
WASI_SDK="$(wasm_find_wasi_sdk || true)"
if [[ -z "$WASI_SDK" || ! -d "$WASI_SDK/share/wasi-sysroot" ]]; then
  echo "build-clipper2-wasm: error: wasi-sdk-35.0 not found (install to /opt/wasi-sdk or ~/.local/wasi-sdk, or set WASI_SDK_PATH)" >&2
  exit 1
fi
CLANGXX="$(wasm_find_tool "build-clipper2-wasm" "${CLANGXX_WASM:-}" "$WASI_SDK" "bin/clang++" "clang++")"
WASM_LD_BIN="$(wasm_find_tool "build-clipper2-wasm" "${WASM_LD:-}" "$WASI_SDK" "bin/wasm-ld" "wasm-ld")"
SYSROOT="$WASI_SDK/share/wasi-sysroot"
LIB_DIR="$SYSROOT/lib/wasm32-wasip1"
RT_LIB="$(find "$WASI_SDK/lib/clang/" -name 'libclang_rt.builtins.a' -path '*wasm32-unknown-wasip1/*' 2>/dev/null | head -n 1)"

if [[ -z "$RT_LIB" || ! -f "$RT_LIB" ]]; then
  echo "build-clipper2-wasm: error: libclang_rt.builtins.a not found under $WASI_SDK" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

OBJ="$TMP_DIR/clipper2.o"
BUILT="$TMP_DIR/clipper2_simd128.wasm"

"$CLANGXX" \
  --target=wasm32-wasip1 \
  --sysroot="$SYSROOT" \
  -std=c++17 \
  -O3 \
  -msimd128 \
  -fno-exceptions \
  -fno-rtti \
  -fvisibility=hidden \
  -ffunction-sections \
  -fdata-sections \
  -I "$VENDOR_INCLUDE" \
  -c "$SRC" \
  -o "$OBJ"

"$WASM_LD_BIN" \
  --no-entry \
  --export=__heap_base \
  --stack-first \
  -z stack-size=65536 \
  --strip-all \
  --gc-sections \
  --allow-multiple-definition \
  "$OBJ" \
  "$LIB_DIR/noeh/libc++.a" \
  "$LIB_DIR/noeh/libc++abi.a" \
  "$LIB_DIR/libc.a" \
  "$RT_LIB" \
  -o "$BUILT"

wasm_verify_and_finalize \
  "build-clipper2-wasm (simd128)" \
  "$BUILT" \
  "$OUT_WASM" \
  "$MAX_BYTES" \
  "$CHECK_ONLY" \
  "$WASM_LD_BIN" \
  1
