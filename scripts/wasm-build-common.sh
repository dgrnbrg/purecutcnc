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

# Shared toolchain discovery, size/validation gates, and --check SHA-256
# verification helpers for PureCutCNC WebAssembly build scripts.

wasm_parse_check_flag() {
  CHECK_ONLY=0
  if [[ "${1:-}" == "--check" ]]; then
    CHECK_ONLY=1
  fi
}

wasm_find_wasi_sdk() {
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

wasm_find_tool() {
  local script_tag="$1"
  local env_val="$2"
  local sdk_path="$3"
  local sdk_rel="$4"
  local path_name="$5"
  shift 5

  if [[ -n "$env_val" && -x "$env_val" ]]; then
    echo "$env_val"
    return 0
  fi
  if [[ -n "$sdk_path" && -x "$sdk_path/$sdk_rel" ]]; then
    echo "$sdk_path/$sdk_rel"
    return 0
  fi
  local candidate
  for candidate in "$@"; do
    if [[ -x "$candidate" ]]; then
      echo "$candidate"
      return 0
    fi
  done
  if command -v "$path_name" >/dev/null 2>&1; then
    command -v "$path_name"
    return 0
  fi
  echo "${script_tag}: error: no ${path_name} found (install wasi-sdk-35.0)" >&2
  return 1
}

wasm_sha256_of() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

wasm_verify_and_finalize() {
  local script_tag="$1"
  local built_wasm="$2"
  local out_path="$3"
  local max_bytes="$4"
  local check_only="$5"
  local linker_used="$6"
  local require_zero_imports="${7:-0}"

  local size_bytes
  size_bytes="$(wc -c < "$built_wasm" | tr -d ' ')"
  if (( size_bytes >= max_bytes )); then
    echo "${script_tag}: error: output size ${size_bytes} bytes exceeds ${max_bytes} byte limit" >&2
    exit 1
  fi

  node -e '
const fs = require("fs");
const bytes = fs.readFileSync(process.argv[1]);
const tag = process.argv[2];
const zeroImports = process.argv[3] === "1";
if (!WebAssembly.validate(bytes)) {
  console.error(tag + ": WebAssembly.validate failed");
  process.exit(1);
}
if (zeroImports) {
  const mod = new WebAssembly.Module(bytes);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) {
    console.error(tag + ": expected zero WASM imports, got " + JSON.stringify(imports));
    process.exit(1);
  }
}
' "$built_wasm" "$script_tag" "$require_zero_imports"

  local built_sha
  built_sha="$(wasm_sha256_of "$built_wasm")"

  if (( check_only == 1 )); then
    if [[ ! -f "$out_path" ]]; then
      echo "${script_tag}: error: $out_path does not exist" >&2
      exit 1
    fi
    local committed_sha
    committed_sha="$(wasm_sha256_of "$out_path")"
    if [[ "$built_sha" != "$committed_sha" ]]; then
      echo "${script_tag}: SHA-256 mismatch: built=$built_sha committed=$committed_sha" >&2
      exit 1
    fi
    echo "${script_tag}: OK (--check matched SHA-256 $built_sha, ${size_bytes} bytes, linker=$linker_used)"
  else
    cp "$built_wasm" "$out_path"
    echo "${script_tag}: OK ($out_path, ${size_bytes} bytes, sha256=$built_sha, linker=$linker_used)"
  fi
}
