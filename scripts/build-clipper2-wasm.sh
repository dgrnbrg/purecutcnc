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
# upstream Boost-1.0 Clipper2 C++17 sources against the freestanding shim in
# src/engine/clipper2Wasm/shim/) via Clang wasm32 (-std=c++17 -O3 -msimd128
# -nostdlib -fno-builtin -fno-exceptions -fno-rtti -fvisibility=hidden) and
# always links deterministically via scripts/link-wasm-obj.ts, then checks
# binary size, WebAssembly.validate(), and SHA-256 parity (--check).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SRC="$REPO_ROOT/src/engine/clipper2Wasm/clipper2_wasm.cpp"
SHIM_DIR="$REPO_ROOT/src/engine/clipper2Wasm/shim"
VENDOR_INCLUDE="$REPO_ROOT/src/engine/clipper2Wasm/vendor/clipper2/include"
OUT_WASM="$REPO_ROOT/src/engine/clipper2Wasm/clipper2_simd128.wasm"
MAX_BYTES=262144

CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=1
fi

find_clangxx() {
  if [[ -n "${CLANGXX_WASM:-}" && -x "$CLANGXX_WASM" ]]; then
    echo "$CLANGXX_WASM"
    return 0
  fi
  if [[ -x "/opt/homebrew/opt/llvm/bin/clang++" ]]; then
    echo "/opt/homebrew/opt/llvm/bin/clang++"
    return 0
  fi
  if command -v clang++ >/dev/null 2>&1; then
    echo "clang++"
    return 0
  fi
  echo "build-clipper2-wasm: error: no clang++ compiler found (set CLANGXX_WASM)" >&2
  return 1
}

sha256_of() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

CLANGXX="$(find_clangxx)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

OBJ="$TMP_DIR/clipper2.o"
BUILT="$TMP_DIR/clipper2_simd128.wasm"
LINKER_USED="scripts/link-wasm-obj.ts"

"$CLANGXX" \
  --target=wasm32 \
  -std=c++17 \
  -O3 \
  -msimd128 \
  -nostdlib \
  -fno-builtin \
  -fno-exceptions \
  -fno-rtti \
  -fvisibility=hidden \
  -isystem "$SHIM_DIR" \
  -I "$VENDOR_INCLUDE" \
  -c "$SRC" \
  -o "$OBJ"

(cd "$REPO_ROOT" && ./node_modules/.bin/tsx "$REPO_ROOT/scripts/link-wasm-obj.ts" "$OBJ" "$BUILT" --stack-size=65536)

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
  echo "build-clipper2-wasm (simd128): OK (--check matched SHA-256 $BUILT_SHA, ${SIZE_BYTES} bytes, linker=$LINKER_USED)"
else
  cp "$BUILT" "$OUT_WASM"
  echo "build-clipper2-wasm (simd128): OK ($OUT_WASM, ${SIZE_BYTES} bytes, sha256=$BUILT_SHA, linker=$LINKER_USED)"
fi
