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

# Reproducible build script for src/engine/clipperWasm/clipper2_kernel.wasm.
# Compiles src/engine/clipperWasm/clipper2_kernel.c via Clang wasm32 (-O3
# -nostdlib -fno-builtin) and links with wasm-ld (if present) or the
# deterministic single-TU linker scripts/link-wasm-obj.ts, then checks
# binary size (< 150 KB), WebAssembly.validate(), and SHA-256 parity (--check).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SRC="$REPO_ROOT/src/engine/clipperWasm/clipper2_kernel.c"
OUT="$REPO_ROOT/src/engine/clipperWasm/clipper2_kernel.wasm"
MAX_BYTES=153600

CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=1
fi

find_clang() {
  if [[ -n "${CLANG_WASM:-}" && -x "$CLANG_WASM" ]]; then
    echo "$CLANG_WASM"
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
  echo "build-clipper-wasm: error: no clang compiler found (set CLANG_WASM)" >&2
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
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

OBJ="$TMP_DIR/clipper2_kernel.o"
BUILT="$TMP_DIR/clipper2_kernel.wasm"

"$CLANG" \
  --target=wasm32 \
  -O3 \
  -nostdlib \
  -fno-builtin \
  -fno-exceptions \
  -fvisibility=hidden \
  -Wall \
  -Wextra \
  -Werror \
  -c "$SRC" \
  -o "$OBJ"

if command -v wasm-ld >/dev/null 2>&1; then
  wasm-ld \
    --no-entry \
    --export-dynamic \
    --export=__heap_base \
    --strip-all \
    -z stack-size=65536 \
    "$OBJ" \
    -o "$BUILT"
  LINKER_USED="wasm-ld"
else
  (cd "$REPO_ROOT" && ./node_modules/.bin/tsx "$REPO_ROOT/scripts/link-wasm-obj.ts" "$OBJ" "$BUILT" --stack-size=65536)
  LINKER_USED="scripts/link-wasm-obj.ts"
fi

SIZE_BYTES="$(wc -c < "$BUILT" | tr -d ' ')"
if (( SIZE_BYTES >= MAX_BYTES )); then
  echo "build-clipper-wasm: error: output size ${SIZE_BYTES} bytes exceeds ${MAX_BYTES} byte limit" >&2
  exit 1
fi

node -e '
const fs = require("fs");
const bytes = fs.readFileSync(process.argv[1]);
if (!WebAssembly.validate(bytes)) {
  console.error("build-clipper-wasm: WebAssembly.validate failed");
  process.exit(1);
}
' "$BUILT"

BUILT_SHA="$(sha256_of "$BUILT")"

if (( CHECK_ONLY == 1 )); then
  if [[ ! -f "$OUT" ]]; then
    echo "build-clipper-wasm: error: $OUT does not exist" >&2
    exit 1
  fi
  COMMITTED_SHA="$(sha256_of "$OUT")"
  if [[ "$BUILT_SHA" != "$COMMITTED_SHA" ]]; then
    echo "build-clipper-wasm: SHA-256 mismatch: built=$BUILT_SHA committed=$COMMITTED_SHA" >&2
    exit 1
  fi
  echo "build-clipper-wasm: OK (--check matched SHA-256 $BUILT_SHA, ${SIZE_BYTES} bytes, linker=$LINKER_USED)"
else
  cp "$BUILT" "$OUT"
  echo "build-clipper-wasm: OK ($OUT, ${SIZE_BYTES} bytes, sha256=$BUILT_SHA, linker=$LINKER_USED)"
fi
