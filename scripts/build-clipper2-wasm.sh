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
    if [[ -d "$candidate/share/wasi-sysroot" && -x "$candidate/bin/clang++" && -x "$candidate/bin/wasm-ld" ]]; then
      echo "$candidate"
      return 0
    fi
  done
  echo "build-clipper2-wasm: error: wasi-sdk-35.0 not found (install to /opt/wasi-sdk or ~/.local/wasi-sdk, or set WASI_SDK_PATH)" >&2
  return 1
}

sha256_of() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

WASI_SDK="$(find_wasi_sdk)"
CLANGXX="${CLANGXX_WASM:-$WASI_SDK/bin/clang++}"
WASM_LD_BIN="${WASM_LD:-$WASI_SDK/bin/wasm-ld}"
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

SIZE_BYTES="$(wc -c < "$BUILT" | tr -d ' ')"
if (( SIZE_BYTES >= MAX_BYTES )); then
  echo "build-clipper2-wasm: error: output size ${SIZE_BYTES} bytes exceeds ${MAX_BYTES} byte limit" >&2
  exit 1
fi

node -e '
const fs = require("fs");
const bytes = fs.readFileSync(process.argv[1]);
if (!WebAssembly.validate(bytes)) {
  console.error("build-clipper2-wasm: WebAssembly.validate failed");
  process.exit(1);
}
const mod = new WebAssembly.Module(bytes);
const imports = WebAssembly.Module.imports(mod);
if (imports.length !== 0) {
  console.error("build-clipper2-wasm: expected zero imports, got:", imports);
  process.exit(1);
}
' "$BUILT"

BUILT_SHA="$(sha256_of "$BUILT")"

if (( CHECK_ONLY == 1 )); then
  if [[ ! -f "$OUT_WASM" ]]; then
    echo "build-clipper2-wasm: error: $OUT_WASM does not exist" >&2
    exit 1
  fi
  COMMITTED_SHA="$(sha256_of "$OUT_WASM")"
  if [[ "$BUILT_SHA" != "$COMMITTED_SHA" ]]; then
    echo "build-clipper2-wasm: SHA-256 mismatch: built=$BUILT_SHA committed=$COMMITTED_SHA" >&2
    exit 1
  fi
  echo "build-clipper2-wasm (simd128): OK (--check matched SHA-256 $BUILT_SHA, ${SIZE_BYTES} bytes, linker=$WASM_LD_BIN)"
else
  cp "$BUILT" "$OUT_WASM"
  echo "build-clipper2-wasm (simd128): OK ($OUT_WASM, ${SIZE_BYTES} bytes, sha256=$BUILT_SHA, linker=$WASM_LD_BIN)"
fi
