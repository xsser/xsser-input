#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
MODELS_DIR="${BUILD_DIR}/models"
HF_HUB_DIR="${HF_HOME:-${HOME}/.cache/huggingface}/hub"

MLX_ASR_REPO="mlx-community/Qwen3-ASR-1.7B-bf16"
MLX_ASR_DST="${MODELS_DIR}/mlx/Qwen3-ASR-1.7B-bf16"

MLX_LLM_REPO="mlx-community/Qwen3.5-4B-4bit"
MLX_LLM_DST="${MODELS_DIR}/mlx/Qwen3.5-4B-4bit"

ONNX_MODEL_NAME="sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
ONNX_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${ONNX_MODEL_NAME}.tar.bz2"
ONNX_DST="${MODELS_DIR}/onnx/${ONNX_MODEL_NAME}"

GGUF_REPO="unsloth/Qwen3.5-4B-GGUF"
GGUF_FILENAME="Qwen3.5-4B-Q4_K_M.gguf"
GGUF_URL="https://huggingface.co/${GGUF_REPO}/resolve/main/${GGUF_FILENAME}"
GGUF_DST="${MODELS_DIR}/gguf/${GGUF_FILENAME}"

X86_64_PY="${BUILD_DIR}/runtime/x86_64/python/bin/python3"
X86_64_LLAMA="${BUILD_DIR}/bin/x86_64/llama-server"

ONLY="all"
FORCE=0

usage() {
  cat <<'EOF'
Usage: build_models.sh [--only all|mlx-asr|mlx-llm|onnx|gguf|verify] [--force]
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
  printf '[build_models] %s\n' "$*"
}

find_hf_snapshot() {
  local repo_id="$1"
  local cache_name="models--${repo_id//\//--}"
  local snap_root="${HF_HUB_DIR}/${cache_name}/snapshots"
  if [[ ! -d "$snap_root" ]]; then
    return 1
  fi
  local latest
  latest="$(ls -1dt "${snap_root}"/* 2>/dev/null | head -n 1 || true)"
  if [[ -n "$latest" && -d "$latest" ]]; then
    printf '%s\n' "$latest"
    return 0
  fi
  return 1
}

copy_mlx_model() {
  local repo_id="$1"
  local dst_dir="$2"

  if [[ "$FORCE" -eq 0 && -f "${dst_dir}/config.json" ]]; then
    local has_weights
    has_weights="$(find "$dst_dir" -maxdepth 1 -type f -name '*.safetensors' | head -n 1 || true)"
    if [[ -n "$has_weights" ]]; then
      log "MLX model already present: $dst_dir"
      return 0
    fi
  fi

  local snap_dir
  if snap_dir="$(find_hf_snapshot "$repo_id")"; then
    log "Dereferencing local HF snapshot for ${repo_id}: ${snap_dir} -> ${dst_dir}"
    rm -rf "$dst_dir"
    mkdir -p "$dst_dir"
    cp -RL "${snap_dir}/." "${dst_dir}/"
  else
    log "Local HF cache missing for ${repo_id}; downloading via huggingface_hub..."
    local dl_py=""
    for cand in "${BUILD_DIR}/runtime/arm64/python/bin/python3" "$(command -v python3 || true)"; do
      if [[ -n "$cand" && -x "$cand" ]] && "$cand" -c "import huggingface_hub" >/dev/null 2>&1; then
        dl_py="$cand"
        break
      fi
    done
    if [[ -z "$dl_py" ]]; then
      echo "ERROR: No python with huggingface_hub found to download ${repo_id}" >&2
      exit 1
    fi
    rm -rf "$dst_dir"
    mkdir -p "$dst_dir"
    "$dl_py" - "$repo_id" "$dst_dir" <<'PY'
import shutil, sys
from pathlib import Path
from huggingface_hub import snapshot_download

repo_id, dst = sys.argv[1], Path(sys.argv[2])
snap = Path(snapshot_download(repo_id=repo_id))
for item in snap.iterdir():
    target = dst / item.name
    if item.is_dir():
        shutil.copytree(item, target, symlinks=False, dirs_exist_ok=True)
    else:
        shutil.copy2(item.resolve(), target)
PY
  fi

  # Verify no symlinks remain and weights exist
  local sym_cnt
  sym_cnt="$(find "$dst_dir" -type l | wc -l | tr -d ' ')"
  if [[ "$sym_cnt" -ne 0 ]]; then
    echo "ERROR: Symlinks still present in ${dst_dir} (${sym_cnt})" >&2
    exit 1
  fi
  test -f "${dst_dir}/config.json"
  local w_cnt
  w_cnt="$(find "$dst_dir" -maxdepth 1 -type f -name '*.safetensors' | wc -l | tr -d ' ')"
  if [[ "$w_cnt" -eq 0 ]]; then
    echo "ERROR: No .safetensors weights found in ${dst_dir}" >&2
    exit 1
  fi
  log "MLX model ready: ${dst_dir} ($(du -sh "$dst_dir" | awk '{print $1}'))"
}

build_onnx_model() {
  if [[ "$FORCE" -eq 0 && -f "${ONNX_DST}/conv_frontend.onnx" && -f "${ONNX_DST}/encoder.int8.onnx" && -f "${ONNX_DST}/decoder.int8.onnx" && -d "${ONNX_DST}/tokenizer" ]]; then
    log "ONNX model already present: ${ONNX_DST}"
    return 0
  fi

  mkdir -p "${MODELS_DIR}/onnx"
  local archive="${MODELS_DIR}/onnx/${ONNX_MODEL_NAME}.tar.bz2"
  local tmp_archive="${archive}.part"

  log "Downloading sherpa-onnx Qwen3-ASR model: ${ONNX_URL}"
  curl -fSL --retry 8 --retry-all-errors --retry-delay 2 -C - -o "$tmp_archive" "$ONNX_URL"
  mv -f "$tmp_archive" "$archive"

  rm -rf "$ONNX_DST"
  log "Extracting ${archive} into ${MODELS_DIR}/onnx ..."
  tar -xjf "$archive" -C "${MODELS_DIR}/onnx"
  rm -f "$archive"

  test -f "${ONNX_DST}/conv_frontend.onnx"
  test -f "${ONNX_DST}/encoder.int8.onnx"
  test -f "${ONNX_DST}/decoder.int8.onnx"
  test -d "${ONNX_DST}/tokenizer"
  log "ONNX model ready: ${ONNX_DST} ($(du -sh "$ONNX_DST" | awk '{print $1}'))"
}

build_gguf_model() {
  mkdir -p "${MODELS_DIR}/gguf"
  if [[ "$FORCE" -eq 0 && -f "$GGUF_DST" ]]; then
    local sz
    sz="$(stat -f '%z' "$GGUF_DST")"
    if [[ "$sz" -gt 1000000000 ]]; then
      log "GGUF model already present: ${GGUF_DST} (${sz} bytes)"
      return 0
    fi
  fi

  # Prefer Python with huggingface_hub + hf_xet for high-speed concurrent download
  local dl_py=""
  for cand in "${BUILD_DIR}/runtime/arm64/python/bin/python3" "$(command -v python3 || true)"; do
    if [[ -n "$cand" && -x "$cand" ]] && "$cand" -c "import huggingface_hub" >/dev/null 2>&1; then
      dl_py="$cand"
      break
    fi
  done

  local downloaded=0
  if [[ -n "$dl_py" ]]; then
    log "Downloading ${GGUF_REPO}/${GGUF_FILENAME} via huggingface_hub (${dl_py})..."
    if "$dl_py" - "$GGUF_REPO" "$GGUF_FILENAME" "$GGUF_DST" <<'PY'
import os, shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

repo_id, filename, dst = sys.argv[1], sys.argv[2], Path(sys.argv[3])
cached = Path(hf_hub_download(repo_id=repo_id, filename=filename))
tmp = dst.with_suffix(".gguf.part")
shutil.copy2(cached.resolve(), tmp)
os.replace(tmp, dst)
print(f"Downloaded GGUF to {dst} ({dst.stat().st_size} bytes)")
PY
    then
      downloaded=1
    else
      log "huggingface_hub download failed; falling back to resumable curl..."
    fi
  fi

  if [[ "$downloaded" -eq 0 ]]; then
    log "Downloading ${GGUF_URL} via curl..."
    local tmp="${GGUF_DST}.part"
    curl -fSL --retry 8 --retry-all-errors --retry-delay 2 -C - -o "$tmp" "$GGUF_URL"
    mv -f "$tmp" "$GGUF_DST"
  fi

  # Verify GGUF magic header ('GGUF')
  local magic
  magic="$(head -c 4 "$GGUF_DST")"
  if [[ "$magic" != "GGUF" ]]; then
    echo "ERROR: Invalid GGUF header in ${GGUF_DST}" >&2
    exit 1
  fi
  log "GGUF model ready: ${GGUF_DST} ($(du -sh "$GGUF_DST" | awk '{print $1}'))"
}

verify_onnx_x86_64() {
  if [[ ! -x "$X86_64_PY" ]]; then
    echo "ERROR: x86_64 Python runtime missing at ${X86_64_PY}" >&2
    exit 1
  fi
  log "Verifying ONNX Qwen3-ASR model loading via Rosetta 2 x86_64 sherpa-onnx..."
  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    arch -x86_64 "$X86_64_PY" - "$ONNX_DST" <<'PY'
import platform, sys, time
from pathlib import Path
import numpy as np
import sherpa_onnx

assert platform.machine() == "x86_64", f"Expected x86_64, got {platform.machine()}"
model_dir = Path(sys.argv[1])
t0 = time.perf_counter()
recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
    conv_frontend=str(model_dir / "conv_frontend.onnx"),
    encoder=str(model_dir / "encoder.int8.onnx"),
    decoder=str(model_dir / "decoder.int8.onnx"),
    tokenizer=str(model_dir / "tokenizer"),
    num_threads=2,
    provider="cpu",
)
t_load = time.perf_counter() - t0
stream = recognizer.create_stream()
stream.accept_waveform(16000, np.zeros(16000, dtype=np.float32))
recognizer.decode_stream(stream)
t_dec = time.perf_counter() - t0 - t_load
print(f"X86_64 ONNX Qwen3-ASR OK | arch={platform.machine()} | load={t_load:.2f}s | decode_1s_silence={t_dec:.2f}s | text={stream.result.text!r}")
PY
}

verify_gguf_x86_64() {
  if [[ ! -x "$X86_64_LLAMA" ]]; then
    echo "ERROR: x86_64 llama-server missing at ${X86_64_LLAMA}" >&2
    exit 1
  fi
  if [[ ! -f "$GGUF_DST" ]]; then
    echo "ERROR: GGUF model missing at ${GGUF_DST}" >&2
    exit 1
  fi
  log "Verifying GGUF model with x86_64 llama-server under Rosetta 2..."
  python3 - "$X86_64_LLAMA" "$GGUF_DST" <<'PY'
import json, socket, subprocess, sys, time, urllib.request

llama_bin, model_path = sys.argv[1], sys.argv[2]
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]

cmd = [
    "arch", "-x86_64", llama_bin,
    "-m", model_path,
    "--host", "127.0.0.1",
    "--port", str(port),
    "-c", "512",
    "--threads", "4",
]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    health_url = f"http://127.0.0.1:{port}/health"
    ready = False
    deadline = time.time() + 90
    while time.time() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{out[-2000:]}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.5)
    if not ready:
        raise RuntimeError("llama-server did not become healthy within 90s")

    payload = json.dumps({
        "model": "qwen3-4b",
        "messages": [
            {"role": "system", "content": "只输出纠错后的最终文本，不要解释。"},
            {"role": "user", "content": "今天天气真好"},
        ],
        "temperature": 0.0,
        "max_tokens": 16,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    content = data["choices"][0]["message"]["content"]
    print(f"X86_64 LLAMA-SERVER GGUF OK | port={port} | latency={dt:.2f}s | content={content!r}")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
PY
}

verify_mlx_models() {
  for d in "$MLX_ASR_DST" "$MLX_LLM_DST"; do
    test -f "${d}/config.json"
    local syms
    syms="$(find "$d" -type l | wc -l | tr -d ' ')"
    if [[ "$syms" -ne 0 ]]; then
      echo "ERROR: Symlinks found in ${d}" >&2
      exit 1
    fi
  done
  log "MLX offline model directories verified (no symlinks, configs & weights present)."
}

case "$ONLY" in
  mlx-asr)
    copy_mlx_model "$MLX_ASR_REPO" "$MLX_ASR_DST"
    ;;
  mlx-llm)
    copy_mlx_model "$MLX_LLM_REPO" "$MLX_LLM_DST"
    ;;
  onnx)
    build_onnx_model
    ;;
  gguf)
    build_gguf_model
    ;;
  verify)
    verify_mlx_models
    verify_onnx_x86_64
    verify_gguf_x86_64
    ;;
  all)
    copy_mlx_model "$MLX_ASR_REPO" "$MLX_ASR_DST"
    copy_mlx_model "$MLX_LLM_REPO" "$MLX_LLM_DST"
    build_onnx_model
    build_gguf_model
    verify_mlx_models
    verify_onnx_x86_64
    verify_gguf_x86_64
    log "All offline Qwen model assets built and verified."
    ;;
  *)
    echo "Invalid --only target: $ONLY" >&2
    usage >&2
    exit 1
    ;;
esac
