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

# Reproducible dual-target build script for:
#   - src/engine/meshSimdWasm/mesh_kernel_simd128.wasm (-msimd128)
#   - src/engine/meshSimdWasm/mesh_kernel_relaxed.wasm (-msimd128 -mrelaxed-simd)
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
OUT_RELAXED="$REPO_ROOT/src/engine/meshSimdWasm/mesh_kernel_relaxed.wasm"
MAX_BYTES=153600

CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=1
fi

find_wasi_sdk() {
  if [[ -n "${WASI_SDK_PATH:-}" && -d "$WASI_SDK_PATH" ]]; then
    echo "$WASI_SDK_PATH"
    return 0
  fi
  local candidate
  for candidate in /opt/wasi-sdk "$HOME/.local/wasi-sdk" /usr/local/wasi-sdk; do
    if [[ -d "$candidate" && -x "$candidate/bin/clang" && -x "$candidate/bin/wasm-ld" ]]; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

WASI_SDK="$(find_wasi_sdk || true)"

find_clang() {
  if [[ -n "${CLANG_WASM:-}" && -x "$CLANG_WASM" ]]; then
    echo "$CLANG_WASM"
    return 0
  fi
  if [[ -n "$WASI_SDK" && -x "$WASI_SDK/bin/clang" ]]; then
    echo "$WASI_SDK/bin/clang"
    return 0
  fi
  if [[ -x "/opt/homebrew/opt/llvm/bin/clang" ]]; then
    echo "/opt/homebrew/opt/llvm/bin/clang"
    return 0
  fi
  if command -v clang >/dev/null 2>&1; then
    echo "clang"
    return 0
  fi
  echo "build-mesh-simd-wasm: error: no clang compiler found (install wasi-sdk-35.0 or set CLANG_WASM)" >&2
  return 1
}

find_wasm_ld() {
  if [[ -n "${WASM_LD:-}" && -x "$WASM_LD" ]]; then
    echo "$WASM_LD"
    return 0
  fi
  if [[ -n "$WASI_SDK" && -x "$WASI_SDK/bin/wasm-ld" ]]; then
    echo "$WASI_SDK/bin/wasm-ld"
    return 0
  fi
  if [[ -x "/opt/homebrew/opt/lld/bin/wasm-ld" ]]; then
    echo "/opt/homebrew/opt/lld/bin/wasm-ld"
    return 0
  fi
  if [[ -x "/opt/homebrew/opt/llvm/bin/wasm-ld" ]]; then
    echo "/opt/homebrew/opt/llvm/bin/wasm-ld"
    return 0
  fi
  if command -v wasm-ld >/dev/null 2>&1; then
    command -v wasm-ld
    return 0
  fi
  echo "build-mesh-simd-wasm: error: no wasm-ld linker found (install wasi-sdk-35.0 or lld, or set WASM_LD)" >&2
  return 1
}

sha256_of() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

CLANG="$(find_clang)"
WASM_LD_BIN="$(find_wasm_ld)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

build_target() {
  local label="$1"
  local out_path="$2"
  shift 2
  local obj="$TMP_DIR/${label}.o"
  local built="$TMP_DIR/${label}.wasm"
  local linker_used="$WASM_LD_BIN"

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
    "$@" \
    -c "$SRC" \
    -o "$obj"

  "$WASM_LD_BIN" \
    --no-entry \
    --export-dynamic \
    --export=__heap_base \
    --stack-first \
    -z stack-size=65536 \
    --strip-all \
    --gc-sections \
    "$obj" \
    -o "$built"

  local size_bytes
  size_bytes="$(wc -c < "$built" | tr -d ' ')"
  if (( size_bytes >= MAX_BYTES )); then
    echo "build-mesh-simd-wasm ($label): error: output size ${size_bytes} bytes exceeds ${MAX_BYTES} byte limit" >&2
    exit 1
  fi

  node -e '
const fs = require("fs");
const bytes = fs.readFileSync(process.argv[1]);
if (!WebAssembly.validate(bytes)) {
  console.error("build-mesh-simd-wasm: WebAssembly.validate failed for " + process.argv[2]);
  process.exit(1);
}
' "$built" "$label"

  local built_sha
  built_sha="$(sha256_of "$built")"

  if (( CHECK_ONLY == 1 )); then
    if [[ ! -f "$out_path" ]]; then
      echo "build-mesh-simd-wasm ($label): error: $out_path does not exist" >&2
      exit 1
    fi
    local committed_sha
    committed_sha="$(sha256_of "$out_path")"
    if [[ "$built_sha" != "$committed_sha" ]]; then
      echo "build-mesh-simd-wasm ($label): SHA-256 mismatch: built=$built_sha committed=$committed_sha" >&2
      exit 1
    fi
    echo "build-mesh-simd-wasm ($label): OK (--check matched SHA-256 $built_sha, ${size_bytes} bytes, linker=$linker_used)"
  else
    cp "$built" "$out_path"
    echo "build-mesh-simd-wasm ($label): OK ($out_path, ${size_bytes} bytes, sha256=$built_sha, linker=$linker_used)"
  fi
}

build_target "simd128" "$OUT_SIMD" -msimd128
build_target "relaxed" "$OUT_RELAXED" -msimd128 -mrelaxed-simd
