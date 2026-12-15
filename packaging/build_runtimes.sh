#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
DOWNLOAD_DIR="${BUILD_DIR}/_downloads"

PBS_TAG="20261211"
PBS_PY_VER="3.11.18"
PBS_ARM64_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_TAG}/cpython-${PBS_PY_VER}%2B${PBS_TAG}-aarch64-apple-darwin-install_only_stripped.tar.gz"
PBS_X86_64_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_TAG}/cpython-${PBS_PY_VER}%2B${PBS_TAG}-x86_64-apple-darwin-install_only_stripped.tar.gz"

LLAMA_ARM64_TAG="b13331"
LLAMA_ARM64_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_ARM64_TAG}/llama-${LLAMA_ARM64_TAG}-bin-macos-arm64.tar.gz"
LLAMA_REPO_URL="https://github.com/ggml-org/llama.cpp.git"

ARM64_PY_DIR="${BUILD_DIR}/runtime/arm64/python"
X86_64_PY_DIR="${BUILD_DIR}/runtime/x86_64/python"
ARM64_BIN_DIR="${BUILD_DIR}/bin/arm64"
X86_64_BIN_DIR="${BUILD_DIR}/bin/x86_64"

ARM64_PACKAGES=(
  mlx
  mlx-metal
  mlx-lm
  qwen3-asr-mlx
  sherpa-onnx
  numpy
  scipy
  pyobjc-core
  pyobjc-framework-Cocoa
  pyobjc-framework-Quartz
  pyobjc-framework-ApplicationServices
  cmudict
  pypinyin
  huggingface-hub
  safetensors
  tokenizers
  transformers
  sentencepiece
  pyyaml
  regex
  requests
)

X86_64_PACKAGES=(
  sherpa-onnx
  numpy
  scipy
  pyobjc-core
  pyobjc-framework-Cocoa
  pyobjc-framework-Quartz
  pyobjc-framework-ApplicationServices
  cmudict
  pypinyin
  pyyaml
  regex
  requests
)

ONLY="all"
FORCE=0

usage() {
  cat <<'EOF'
Usage: build_runtimes.sh [--only all|arm64-python|x86_64-python|arm64-llama|x86_64-llama|verify] [--force]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only)
      ONLY="${2:?missing value for --only}"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

log() {
  printf '[build_runtimes] %s\n' "$*"
}

download_file() {
  local url="$1"
  local dest="$2"
  mkdir -p "$(dirname "$dest")"
  if [[ -f "$dest" && "$FORCE" -eq 0 ]]; then
    log "Reusing downloaded archive: $dest"
    return 0
  fi
  local tmp="${dest}.part"
  log "Downloading: $url -> $dest"
  curl -fSL --retry 8 --retry-all-errors --retry-delay 2 -C - -o "$tmp" "$url"
  mv -f "$tmp" "$dest"
}

cleanup_python_tree() {
  local py_dir="$1"
  log "Cleaning caches and unused test trees in $py_dir"
  # Remove bytecode caches
  find "$py_dir" -type d -name '__pycache__' -prune -exec rm -rf {} +
  find "$py_dir" -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
  # Remove stdlib non-runtime bloat
  rm -rf \
    "$py_dir/lib/python3.11/test" \
    "$py_dir/lib/python3.11/idlelib" \
    "$py_dir/lib/python3.11/tkinter" \
    "$py_dir/lib/python3.11/turtledemo" \
    "$py_dir/lib/python3.11/ensurepip" \
    "$py_dir/lib/python3.11/pydoc_data" \
    "$py_dir/lib/python3.11/unittest/test" \
    "$py_dir/lib/python3.11/lib2to3/tests" \
    "$py_dir/lib/python3.11/distutils/tests" \
    "$py_dir/lib/python3.11/ctypes/test" \
    "$py_dir/lib/python3.11/sqlite3/test"
  # Remove heavy package test suites inside site-packages without touching runtime modules
  local sp="$py_dir/lib/python3.11/site-packages"
  if [[ -d "$sp" ]]; then
    find "$sp" -maxdepth 4 -type d -name 'tests' \
      ! -path '*/scipy/_lib/*' \
      -prune -exec rm -rf {} +
    # Strip pip/wheel caches or static archives if any
    find "$sp" -type d -name '__pycache__' -prune -exec rm -rf {} +
    find "$sp" -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
  fi
}

build_arm64_python() {
  local archive="${DOWNLOAD_DIR}/cpython-${PBS_PY_VER}+${PBS_TAG}-aarch64-apple-darwin.tar.gz"
  download_file "$PBS_ARM64_URL" "$archive"

  if [[ "$FORCE" -eq 1 || ! -x "${ARM64_PY_DIR}/bin/python3" ]]; then
    rm -rf "${BUILD_DIR}/runtime/arm64"
    mkdir -p "${BUILD_DIR}/runtime/arm64"
    log "Extracting ARM64 Python to ${BUILD_DIR}/runtime/arm64"
    tar -xzf "$archive" -C "${BUILD_DIR}/runtime/arm64"
  fi

  test -f "${ARM64_PY_DIR}/lib/libpython3.11.dylib"

  local wheel_dir="${DOWNLOAD_DIR}/wheels_arm64"
  rm -rf "$wheel_dir"
  mkdir -p "$wheel_dir"

  log "Downloading ARM64 wheels (macOS 14.0+ compatible for Sonoma/Sequoia/Tahoe)..."
  local attempt=1
  while true; do
    if env -u PYTHONPATH -u PYTHONHOME \
      PYTHONNOUSERSITE=1 \
      PIP_DISABLE_PIP_VERSION_CHECK=1 \
      "${ARM64_PY_DIR}/bin/python3" -m pip download \
        --no-cache-dir \
        --retries 10 \
        --timeout 60 \
        --only-binary=:all: \
        --python-version 3.11 \
        --implementation cp \
        --abi cp311 \
        --abi abi3 \
        --abi none \
        --platform macosx_14_0_arm64 \
        --platform macosx_14_0_universal2 \
        -d "$wheel_dir" \
        "${ARM64_PACKAGES[@]}"; then
      break
    fi
    if [[ "$attempt" -ge 4 ]]; then
      echo "ERROR: ARM64 wheel download failed after ${attempt} attempts" >&2
      exit 1
    fi
    attempt=$((attempt + 1))
    log "Retrying ARM64 wheel download (attempt ${attempt}/4)..."
    sleep 3
  done

  log "Installing ARM64 Python packages from verified wheelhouse..."
  env -u PYTHONPATH -u PYTHONHOME \
    PYTHONNOUSERSITE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    "${ARM64_PY_DIR}/bin/python3" -m pip install \
      --no-cache-dir \
      --no-index \
      --find-links "$wheel_dir" \
      "${ARM64_PACKAGES[@]}"
  rm -rf "$wheel_dir"

  # Guard against unintended bloated packages
  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
    "${ARM64_PY_DIR}/bin/python3" - <<'PY'
import importlib.metadata as m
forbidden = {"opencv-python", "opencv-python-headless", "pandas", "pyarrow"}
installed = {d.metadata["Name"].lower() for d in m.distributions() if d.metadata and d.metadata["Name"]}
hit = sorted(forbidden & installed)
if hit:
    raise SystemExit(f"Forbidden packages detected in ARM64 runtime: {hit}")
print("ARM64 forbidden-package check passed.")
PY

  cleanup_python_tree "$ARM64_PY_DIR"
  verify_arm64_python
}

build_x86_64_python() {
  local archive="${DOWNLOAD_DIR}/cpython-${PBS_PY_VER}+${PBS_TAG}-x86_64-apple-darwin.tar.gz"
  download_file "$PBS_X86_64_URL" "$archive"

  if [[ "$FORCE" -eq 1 || ! -x "${X86_64_PY_DIR}/bin/python3" ]]; then
    rm -rf "${BUILD_DIR}/runtime/x86_64"
    mkdir -p "${BUILD_DIR}/runtime/x86_64"
    log "Extracting x86_64 Python to ${BUILD_DIR}/runtime/x86_64"
    tar -xzf "$archive" -C "${BUILD_DIR}/runtime/x86_64"
  fi

  test -f "${X86_64_PY_DIR}/lib/libpython3.11.dylib"

  local wheel_dir="${DOWNLOAD_DIR}/wheels_x86_64"
  rm -rf "$wheel_dir"
  mkdir -p "$wheel_dir"

  log "Downloading x86_64 wheels (macOS 12.0+ compatible for Monterey..Tahoe Intel Macs)..."
  local attempt=1
  while true; do
    if env -u PYTHONPATH -u PYTHONHOME \
      PYTHONNOUSERSITE=1 \
      PIP_DISABLE_PIP_VERSION_CHECK=1 \
      arch -x86_64 "${X86_64_PY_DIR}/bin/python3" -m pip download \
        --no-cache-dir \
        --retries 10 \
        --timeout 60 \
        --only-binary=:all: \
        --python-version 3.11 \
        --implementation cp \
        --abi cp311 \
        --abi abi3 \
        --abi none \
        --platform macosx_12_0_x86_64 \
        --platform macosx_12_0_universal2 \
        -d "$wheel_dir" \
        "${X86_64_PACKAGES[@]}"; then
      break
    fi
    if [[ "$attempt" -ge 4 ]]; then
      echo "ERROR: x86_64 wheel download failed after ${attempt} attempts" >&2
      exit 1
    fi
    attempt=$((attempt + 1))
    log "Retrying x86_64 wheel download (attempt ${attempt}/4)..."
    sleep 3
  done

  log "Installing x86_64 Python packages via Rosetta 2 from verified wheelhouse..."
  env -u PYTHONPATH -u PYTHONHOME \
    PYTHONNOUSERSITE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    arch -x86_64 "${X86_64_PY_DIR}/bin/python3" -m pip install \
      --no-cache-dir \
      --no-index \
      --find-links "$wheel_dir" \
      "${X86_64_PACKAGES[@]}"
  rm -rf "$wheel_dir"

  cleanup_python_tree "$X86_64_PY_DIR"
  verify_x86_64_python
}

verify_arm64_python() {
  log "Verifying ARM64 Python runtime..."
  file "${ARM64_PY_DIR}/bin/python3" "${ARM64_PY_DIR}/lib/libpython3.11.dylib"
  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    "${ARM64_PY_DIR}/bin/python3" -c "import platform, mlx.core, mlx_lm, qwen3_asr_mlx, sherpa_onnx, AppKit, Quartz, ApplicationServices, numpy, scipy, cmudict, pypinyin, huggingface_hub, safetensors, tokenizers, transformers, sentencepiece, yaml, regex, requests; assert platform.machine()=='arm64'; print('ARM64 OK')"
}

verify_x86_64_python() {
  log "Verifying x86_64 Python runtime under Rosetta 2..."
  file "${X86_64_PY_DIR}/bin/python3" "${X86_64_PY_DIR}/lib/libpython3.11.dylib"
  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    arch -x86_64 "${X86_64_PY_DIR}/bin/python3" -c "import platform, sherpa_onnx, AppKit, Quartz, ApplicationServices, numpy, scipy, cmudict, pypinyin, yaml, regex, requests; assert platform.machine()=='x86_64'; print('X86_64 OK')"

  log "Auditing all .so/.dylib in x86_64 site-packages for x86_64 slice..."
  local sp="${X86_64_PY_DIR}/lib/python3.11/site-packages"
  local bad=0
  local total=0
  while IFS= read -r -d '' bin; do
    total=$((total + 1))
    local info
    info="$(file -b "$bin")"
    if [[ "$info" != *"x86_64"* ]]; then
      echo "ERROR: non-x86_64 binary in x86_64 runtime: $bin -> $info" >&2
      bad=$((bad + 1))
    fi
  done < <(find "$sp" -type f \( -name '*.so' -o -name '*.dylib' \) -print0)
  log "x86_64 native binaries audited: ${total} checked, ${bad} mismatches"
  if [[ "$bad" -ne 0 ]]; then
    return 1
  fi
}

build_arm64_llama() {
  local archive="${DOWNLOAD_DIR}/llama-${LLAMA_ARM64_TAG}-bin-macos-arm64.tar.gz"
  download_file "$LLAMA_ARM64_URL" "$archive"

  local tmp_extract="${BUILD_DIR}/_tmp_llama_arm64"
  rm -rf "$tmp_extract" "$ARM64_BIN_DIR"
  mkdir -p "$tmp_extract" "$ARM64_BIN_DIR"

  log "Extracting ARM64 llama.cpp release (${LLAMA_ARM64_TAG})..."
  tar -xzf "$archive" -C "$tmp_extract"

  local srv_path
  srv_path="$(find "$tmp_extract" -type f -name 'llama-server' | head -n 1)"
  if [[ -z "$srv_path" ]]; then
    echo "ERROR: llama-server not found in ARM64 archive" >&2
    exit 1
  fi
  local src_bin_dir
  src_bin_dir="$(dirname "$srv_path")"

  cp -a "$srv_path" "${ARM64_BIN_DIR}/llama-server"
  chmod +x "${ARM64_BIN_DIR}/llama-server"

  # Copy all .dylib (preserving version symlinks) and Metal shader/resource files
  while IFS= read -r -d '' item; do
    cp -a "$item" "${ARM64_BIN_DIR}/"
  done < <(find "$src_bin_dir" -maxdepth 2 \( -name '*.dylib' -o -name '*.metal' -o -name '*.metallib' \) -print0)

  # Remove sibling CLI tool impl libraries not referenced by llama-server
  rm -f \
    "${ARM64_BIN_DIR}/libllama-batched-bench-impl.dylib" \
    "${ARM64_BIN_DIR}/libllama-bench-impl.dylib" \
    "${ARM64_BIN_DIR}/libllama-cli-impl.dylib" \
    "${ARM64_BIN_DIR}/libllama-completion-impl.dylib" \
    "${ARM64_BIN_DIR}/libllama-fit-params-impl.dylib" \
    "${ARM64_BIN_DIR}/libllama-perplexity-impl.dylib" \
    "${ARM64_BIN_DIR}/libllama-quantize-impl.dylib"

  # Ensure @loader_path rpath is present on llama-server and every real dylib
  if ! otool -l "${ARM64_BIN_DIR}/llama-server" | grep -q '@loader_path'; then
    install_name_tool -add_rpath '@loader_path' "${ARM64_BIN_DIR}/llama-server"
  fi
  for f in "${ARM64_BIN_DIR}"/*.dylib; do
    [[ -e "$f" && ! -L "$f" ]] || continue
    if ! otool -l "$f" | grep -q '@loader_path'; then
      install_name_tool -add_rpath '@loader_path' "$f" || true
    fi
  done

  rm -rf "$tmp_extract"
  verify_arm64_llama
}

verify_arm64_llama() {
  log "Verifying ARM64 llama-server..."
  file "${ARM64_BIN_DIR}/llama-server"
  otool -L "${ARM64_BIN_DIR}/llama-server"
  local ext_bad
  ext_bad="$(otool -L "${ARM64_BIN_DIR}/llama-server" | tail -n +2 | awk '{print $1}' | grep -vE '^(/usr/lib/|/System/Library/|@rpath/|@loader_path/|@executable_path/)' || true)"
  if [[ -n "$ext_bad" ]]; then
    echo "ERROR: ARM64 llama-server has non-relocatable external deps: $ext_bad" >&2
    return 1
  fi
  "${ARM64_BIN_DIR}/llama-server" --version
}

build_x86_64_llama() {
  local src_dir="${BUILD_DIR}/_src_llamacpp"
  local cmake_bin
  cmake_bin="$(command -v cmake || true)"
  if [[ -z "$cmake_bin" ]]; then
    echo "ERROR: cmake not found in PATH" >&2
    exit 1
  fi

  local gen_args=()
  if command -v ninja >/dev/null 2>&1; then
    gen_args=(-G Ninja)
  fi

  if [[ ! -f "${src_dir}/CMakeLists.txt" ]]; then
    rm -rf "$src_dir"
    log "Shallow cloning llama.cpp into $src_dir..."
    git -c http.proxy= -c https.proxy= -c http.https://github.com.proxy= clone --depth 1 "$LLAMA_REPO_URL" "$src_dir"
  else
    log "Reusing existing llama.cpp source tree at $src_dir"
  fi
  rm -rf "${src_dir}/build-x86_64"

  # Ensure Accelerate links macOS 12.0-compatible _cblas_sgemm rather than macOS 13.3+ $NEWLAPACK$ILP64
  if [[ -f "${src_dir}/ggml/src/ggml-blas/CMakeLists.txt" ]]; then
    python3 - "${src_dir}/ggml/src/ggml-blas/CMakeLists.txt" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
txt = p.read_text(encoding="utf-8")
txt = txt.replace("add_compile_definitions(ACCELERATE_NEW_LAPACK)", "# disabled for macOS 12.0 compat: ACCELERATE_NEW_LAPACK")
txt = txt.replace("add_compile_definitions(ACCELERATE_LAPACK_ILP64)", "# disabled for macOS 12.0 compat: ACCELERATE_LAPACK_ILP64")
p.write_text(txt, encoding="utf-8")
PY
  fi

  log "Configuring x86_64 static llama-server (SSE4.2 SIMD + Apple Accelerate BLAS, macOS 12.0+ Intel & Rosetta compatible)..."
  "$cmake_bin" -S "$src_dir" -B "${src_dir}/build-x86_64" \
    "${gen_args[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES=x86_64 \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=12.0 \
    -DGGML_NATIVE=OFF \
    -DGGML_METAL=OFF \
    -DGGML_SSE42=ON \
    -DGGML_AVX=OFF \
    -DGGML_AVX2=OFF \
    -DGGML_AVX512=OFF \
    -DGGML_FMA=OFF \
    -DGGML_F16C=OFF \
    -DGGML_BLAS=ON \
    -DGGML_BLAS_VENDOR=Apple \
    -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_CURL=OFF \
    -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF

  local ncpu
  ncpu="$(sysctl -n hw.ncpu)"
  log "Building x86_64 llama-server with ${ncpu} threads..."
  "$cmake_bin" --build "${src_dir}/build-x86_64" --target llama-server -j "$ncpu"

  local built_srv
  built_srv="$(find "${src_dir}/build-x86_64" -type f -name 'llama-server' -perm +111 | head -n 1)"
  if [[ -z "$built_srv" ]]; then
    echo "ERROR: Built x86_64 llama-server binary not found" >&2
    exit 1
  fi

  mkdir -p "$X86_64_BIN_DIR"
  cp -f "$built_srv" "${X86_64_BIN_DIR}/llama-server"
  chmod +x "${X86_64_BIN_DIR}/llama-server"

  verify_x86_64_llama
  log "Removing temporary llama.cpp source tree: $src_dir"
  rm -rf "$src_dir"
}

verify_x86_64_llama() {
  log "Verifying x86_64 llama-server under Rosetta 2..."
  file "${X86_64_BIN_DIR}/llama-server"
  otool -L "${X86_64_BIN_DIR}/llama-server"
  local ext_bad
  ext_bad="$(otool -L "${X86_64_BIN_DIR}/llama-server" | tail -n +2 | awk '{print $1}' | grep -vE '^(/usr/lib/|/System/Library/)' || true)"
  if [[ -n "$ext_bad" ]]; then
    echo "ERROR: x86_64 llama-server has non-system dylib dependencies: $ext_bad" >&2
    return 1
  fi
  if nm -u "${X86_64_BIN_DIR}/llama-server" | grep -q 'NEWLAPACK'; then
    echo "ERROR: x86_64 llama-server links macOS 13.3+ NEWLAPACK symbols (breaks macOS 12 Monterey)" >&2
    return 1
  fi
  arch -x86_64 "${X86_64_BIN_DIR}/llama-server" --version
}

case "$ONLY" in
  arm64-python)
    build_arm64_python
    ;;
  x86_64-python)
    build_x86_64_python
    ;;
  arm64-llama)
    build_arm64_llama
    ;;
  x86_64-llama)
    build_x86_64_llama
    ;;
  verify)
    verify_arm64_python
    verify_x86_64_python
    verify_arm64_llama
    verify_x86_64_llama
    ;;
  all)
    build_arm64_python
    build_x86_64_python
    build_arm64_llama
    build_x86_64_llama
    rm -rf "$DOWNLOAD_DIR"
    log "All dual-arch runtimes and llama-server binaries built and verified."
    ;;
  *)
    echo "Invalid --only target: $ONLY" >&2
    usage >&2
    exit 1
    ;;
esac
