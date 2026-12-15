#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨芯片通用离线推理后端 (`onnx_gguf_backend.py`) — Intel x86_64 默认主力 + Apple Silicon 兜底/可切换。

架构组成：
1. Stage 1 (`sherpa_onnx.OfflineRecognizer.from_qwen3_asr`):
   自动定位离线目录中的 `conv_frontend.onnx`、`encoder(.int8).onnx`、`decoder(.int8).onnx` 与 `tokenizer` 目录，
   支持逗号分隔 UTF-8 `hotwords` 注入与实时流式快解；
2. Stage 2 (`llama-server` 本地回环受控子进程):
   通过 `runtime_paths.find_llama_server_binary()` 在 `127.0.0.1:<free_port>` 启动 `llama-server` 加载 GGUF 模型
   （`-c 2048 --threads <phys_cores>`），请求 `/v1/chat/completions`（带 `cache_prompt: true`, `temperature: 0.0`,
   `chat_template_kwargs: {"enable_thinking": false}`，支持 `/completion` 兜底），并在 `close()` / `atexit` 时干净回收子进程。
"""
from __future__ import annotations

import atexit
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import weakref
from pathlib import Path
from typing import Any

import numpy as np

try:
    from runtime_paths import (
        find_bundled_or_cached_model,
        find_llama_server_binary,
        get_user_log_dir,
    )
except ImportError:
    from app.runtime_paths import (
        find_bundled_or_cached_model,
        find_llama_server_binary,
        get_user_log_dir,
    )


class OnnxGgufBackendError(RuntimeError):
    """ONNX + GGUF 跨芯片后端异常。"""


def get_physical_cpu_cores() -> int:
    """获取宿主机物理 CPU 核心数，作为 ONNX Runtime 与 llama-server 线程数上限。"""
    try:
        out = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "hw.physicalcpu"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        val = int(out)
        if val >= 1:
            return val
    except Exception:
        pass
    return max(1, (os.cpu_count() or 4) // 2)


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def resolve_qwen3_onnx_files(model_dir: str | Path) -> dict[str, Path]:
    """
    自动解析 sherpa-onnx Qwen3-ASR 离线模型目录，兼容单层嵌套解压目录。
    优先匹配 `encoder.int8.onnx` / `decoder.int8.onnx`，其次回退 `encoder.onnx` / `decoder.onnx`。
    """
    raw_path = Path(model_dir).expanduser()
    if not raw_path.exists():
        found = find_bundled_or_cached_model(str(model_dir))
        if found is not None:
            raw_path = found
    if not raw_path.is_dir():
        raise OnnxGgufBackendError(f"ONNX Qwen3-ASR 模型目录不存在: {model_dir}")

    search_dirs: list[Path] = [raw_path]
    # 兼容归档解压多套一层子目录的情况
    try:
        sub_dirs = [d for d in sorted(raw_path.iterdir()) if d.is_dir() and not d.name.startswith(".")]
        if len(sub_dirs) == 1 and not (raw_path / "conv_frontend.onnx").is_file():
            search_dirs.insert(0, sub_dirs[0])
    except OSError:
        pass

    for root in search_dirs:
        conv = root / "conv_frontend.onnx"
        if not conv.is_file():
            continue

        encoder = root / "encoder.int8.onnx"
        if not encoder.is_file():
            encoder = root / "encoder.onnx"
        if not encoder.is_file():
            continue

        decoder = root / "decoder.int8.onnx"
        if not decoder.is_file():
            decoder = root / "decoder.onnx"
        if not decoder.is_file():
            continue

        tok_dir = root / "tokenizer"
        if not (tok_dir.is_dir() and (tok_dir / "vocab.json").is_file()):
            if (root / "vocab.json").is_file():
                tok_dir = root
            elif tok_dir.is_dir():
                pass
            else:
                continue

        return {
            "root": root,
            "conv_frontend": conv,
            "encoder": encoder,
            "decoder": decoder,
            "tokenizer": tok_dir,
        }

    raise OnnxGgufBackendError(
        f"目录 {raw_path} 中缺少完整 Qwen3-ASR ONNX 资产 "
        f"(需要 conv_frontend.onnx, encoder[.int8].onnx, decoder[.int8].onnx, tokenizer)"
    )


def resolve_gguf_model_path(model_spec: str | Path) -> Path:
    """定位离线 GGUF 模型文件（兼容直接文件路径、相对 models 子路径或目录内单个 .gguf）。"""
    p = Path(model_spec).expanduser()
    if p.is_file():
        return p
    if p.is_dir():
        ggufs = sorted(p.glob("*.gguf"))
        if ggufs:
            return ggufs[0]
    found = find_bundled_or_cached_model(str(model_spec))
    if found is not None:
        if found.is_file():
            return found
        if found.is_dir():
            ggufs = sorted(found.glob("*.gguf"))
            if ggufs:
                return ggufs[0]
    raise OnnxGgufBackendError(f"未找到 GGUF 模型文件: {model_spec}")


def _format_hotwords_csv(hotwords: list[str] | None, max_items: int = 12) -> str:
    if not hotwords:
        return ""
    cleaned: list[str] = []
    seen: set[str] = set()
    for w in hotwords:
        s = (w or "").replace(",", " ").strip()
        if not s:
            continue
        k = s.lower()
        if k not in seen:
            seen.add(k)
            cleaned.append(s)
        if len(cleaned) >= max_items:
            break
    return ",".join(cleaned)


def _atexit_close_weak(ref: weakref.ReferenceType[OnnxGgufEngine]) -> None:
    inst = ref()
    if inst is not None:
        try:
            inst.close()
        except Exception:
            pass


class OnnxGgufEngine:
    """
    跨芯片通用离线 ASR + LLM 引擎：
    - Stage 1: sherpa-onnx Qwen3-ASR (CPU INT8/FP32)
    - Stage 2: 受控本地 127.0.0.1 llama-server (GGUF + prompt cache)
    """

    def __init__(
        self,
        *,
        asr_threads: int | None = None,
        llm_threads: int | None = None,
        llm_ctx_size: int = 2048,
    ) -> None:
        phys = get_physical_cpu_cores()
        self._asr_threads = max(1, min(8, asr_threads if asr_threads is not None else min(6, phys)))
        self._llm_threads = max(1, min(6, llm_threads if llm_threads is not None else min(6, phys)))
        self._llm_batch_threads = max(self._llm_threads, min(8, phys))
        self._llm_ctx_size = max(512, int(llm_ctx_size))

        self._lock = threading.Lock()
        self._recognizer: Any = None
        self._loaded_asr_dir: str | None = None
        self._loaded_hotwords_csv: str = ""

        self._llama_proc: subprocess.Popen | None = None
        self._llama_log_fp: Any = None
        self._llama_port: int | None = None
        self._loaded_gguf_path: str | None = None

        # 显式跳过系统代理（如 Clash Verge），直连本地回环 127.0.0.1
        self._http_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        self._closed = False
        atexit.register(_atexit_close_weak, weakref.ref(self))

    @property
    def llama_base_url(self) -> str | None:
        if self._llama_port is None:
            return None
        return f"http://127.0.0.1:{self._llama_port}"

    def is_asr_loaded(self) -> bool:
        return self._recognizer is not None

    def is_llm_running(self) -> bool:
        return self._llama_proc is not None and self._llama_proc.poll() is None and self._llama_port is not None

    # ------------------------------------------------------------------
    # Stage 1: sherpa-onnx Qwen3-ASR
    # ------------------------------------------------------------------
    def ensure_asr_loaded(
        self,
        model_dir: str | Path,
        *,
        hotwords: list[str] | None = None,
    ) -> None:
        with self._lock:
            self._ensure_asr_loaded_locked(model_dir, hotwords=hotwords)

    def _ensure_asr_loaded_locked(
        self,
        model_dir: str | Path,
        *,
        hotwords: list[str] | None = None,
    ) -> None:
        files = resolve_qwen3_onnx_files(model_dir)
        root_str = str(files["root"])
        hw_csv = _format_hotwords_csv(hotwords)

        if self._recognizer is not None and self._loaded_asr_dir == root_str:
            return

        try:
            import sherpa_onnx
        except ImportError as e:
            raise OnnxGgufBackendError(f"未安装 sherpa-onnx 依赖: {e}") from e

        t0 = time.perf_counter()
        print(f"⏳ 加载 Stage 1 ONNX Qwen3-ASR 模型: {files['root'].name} ...", flush=True)
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(files["conv_frontend"]),
            encoder=str(files["encoder"]),
            decoder=str(files["decoder"]),
            tokenizer=str(files["tokenizer"]),
            num_threads=self._asr_threads,
            sample_rate=16000,
            feature_dim=128,
            decoding_method="greedy_search",
            provider="cpu",
            max_total_len=512,
            max_new_tokens=256,
            temperature=1e-6,
            hotwords=hw_csv,
        )
        self._loaded_asr_dir = root_str
        self._loaded_hotwords_csv = hw_csv
        print(
            f"✅ Stage 1 ONNX Qwen3-ASR 就绪 ({time.perf_counter() - t0:.2f}s | threads={self._asr_threads})",
            flush=True,
        )

    def transcribe_audio(
        self,
        audio: np.ndarray,
        *,
        model_dir: str | Path | None = None,
        language: str | None = None,
        hotwords: list[str] | None = None,
    ) -> tuple[str, str, float]:
        """使用 sherpa-onnx OfflineRecognizer 执行离线语音转写，返回 (text, language, duration)。"""
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(samples) == 0:
            return "", language or "Unknown", 0.0
        duration = len(samples) / 16_000.0

        with self._lock:
            if self._recognizer is None:
                if model_dir is None:
                    raise OnnxGgufBackendError("ONNX Stage 1 尚未加载且未指定 model_dir")
                self._ensure_asr_loaded_locked(model_dir, hotwords=hotwords)
            elif model_dir is not None:
                self._ensure_asr_loaded_locked(model_dir, hotwords=hotwords)

            stream = self._recognizer.create_stream()
            hw_csv = _format_hotwords_csv(hotwords)
            if hw_csv and hasattr(stream, "set_option"):
                try:
                    stream.set_option("hotwords", hw_csv)
                except Exception:
                    pass
            if language and hasattr(stream, "set_option"):
                try:
                    stream.set_option("language", str(language))
                except Exception:
                    pass

            stream.accept_waveform(16000, samples)
            self._recognizer.decode_stream(stream)
            res = stream.result
            txt = str(getattr(res, "text", "") or "").strip()
            det_lang = str(getattr(res, "lang", "") or language or "Chinese").strip() or "Chinese"
            return txt, det_lang, duration

    def transcribe_streaming_partial(
        self,
        audio: np.ndarray,
        *,
        model_dir: str | Path | None = None,
        language: str | None = None,
    ) -> str:
        txt, _, _ = self.transcribe_audio(
            audio,
            model_dir=model_dir,
            language=language,
            hotwords=None,
        )
        return txt

    # ------------------------------------------------------------------
    # Stage 2: 受控本地 127.0.0.1 llama-server 子进程
    # ------------------------------------------------------------------
    def _stop_llama_server_locked(self) -> None:
        proc = self._llama_proc
        self._llama_proc = None
        self._llama_port = None
        self._loaded_gguf_path = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
            except Exception:
                pass
        if self._llama_log_fp is not None:
            try:
                self._llama_log_fp.close()
            except Exception:
                pass
            self._llama_log_fp = None

    def _wait_llama_ready_locked(self, port: int, timeout_secs: float = 45.0) -> None:
        url = f"http://127.0.0.1:{port}/health"
        deadline = time.monotonic() + max(5.0, float(timeout_secs))
        last_err = ""
        while time.monotonic() < deadline:
            if self._llama_proc is None or self._llama_proc.poll() is not None:
                rc = self._llama_proc.poll() if self._llama_proc is not None else -1
                raise OnnxGgufBackendError(f"llama-server 启动后提前退出 (returncode={rc})")
            try:
                req = urllib.request.Request(url, method="GET")
                with self._http_opener.open(req, timeout=1.5) as resp:
                    if resp.status == 200:
                        body = resp.read().decode("utf-8", errors="replace")
                        if "ok" in body.lower() or not body.strip():
                            return
            except urllib.error.HTTPError as e:
                # 503 表示模型权重仍在加载中，继续等待
                last_err = f"HTTP {e.code}"
            except Exception as e:
                last_err = str(e)
            time.sleep(0.15)
        raise OnnxGgufBackendError(f"等待 llama-server 就绪超时 ({timeout_secs:.0f}s, last={last_err})")

    def ensure_llm_loaded(
        self,
        gguf_model: str | Path,
        *,
        startup_timeout: float = 45.0,
    ) -> None:
        with self._lock:
            self._ensure_llm_loaded_locked(gguf_model, startup_timeout=startup_timeout)

    def _ensure_llm_loaded_locked(
        self,
        gguf_model: str | Path,
        *,
        startup_timeout: float = 45.0,
    ) -> None:
        gguf_path = resolve_gguf_model_path(gguf_model)
        gguf_str = str(gguf_path)

        if (
            self._llama_proc is not None
            and self._llama_proc.poll() is None
            and self._loaded_gguf_path == gguf_str
            and self._llama_port is not None
        ):
            return

        self._stop_llama_server_locked()

        server_bin = find_llama_server_binary()
        if server_bin is None:
            raise OnnxGgufBackendError(
                "未找到 llama-server 可执行文件（已检查应用内置 bin/<arch>/llama-server 与 PATH）"
            )

        port = _find_free_loopback_port()
        cmd = [
            str(server_bin),
            "-m",
            gguf_str,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-np",
            "1",
            "-c",
            str(self._llm_ctx_size),
            "--threads",
            str(self._llm_threads),
            "--threads-batch",
            str(self._llm_batch_threads),
        ]

        env = os.environ.copy()
        bin_dir = str(server_bin.parent)
        old_dyld = env.get("DYLD_LIBRARY_PATH", "")
        env["DYLD_LIBRARY_PATH"] = f"{bin_dir}:{old_dyld}" if old_dyld else bin_dir

        log_fp = None
        try:
            log_path = get_user_log_dir() / "llama-server.log"
            log_fp = open(log_path, "ab")
        except Exception:
            log_fp = None

        t0 = time.perf_counter()
        print(
            f"⏳ 启动 Stage 2 llama-server ({gguf_path.name} @ 127.0.0.1:{port}, threads={self._llm_threads}) ...",
            flush=True,
        )
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fp if log_fp is not None else subprocess.DEVNULL,
                stderr=log_fp if log_fp is not None else subprocess.DEVNULL,
                env=env,
                start_new_session=True,
            )
            self._llama_proc = proc
            self._llama_log_fp = log_fp
            self._llama_port = port
            self._loaded_gguf_path = gguf_str
            self._wait_llama_ready_locked(port, timeout_secs=startup_timeout)
            print(f"✅ Stage 2 llama-server 就绪 ({time.perf_counter() - t0:.2f}s)", flush=True)
        except Exception:
            self._stop_llama_server_locked()
            raise

    def _post_json(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        if self._llama_port is None:
            raise OnnxGgufBackendError("llama-server 未启动")
        url = f"http://127.0.0.1:{self._llama_port}{path}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._http_opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)

    def run_stage2_clean(
        self,
        system_prompt: str,
        user_content: str,
        *,
        gguf_model: str | Path | None = None,
        max_tokens: int = 256,
        timeout: float = 75.0,
    ) -> str:
        """
        调用常驻本地 127.0.0.1 llama-server 执行确定性 Stage 2 自检清洗（单槽位 id_slot=0 + cache_prompt=true, temp=0.0）。
        """
        with self._lock:
            if not self.is_llm_running():
                target = gguf_model or self._loaded_gguf_path
                if target is None:
                    raise OnnxGgufBackendError("llama-server 未就绪且未指定 gguf_model")
                self._ensure_llm_loaded_locked(target)
            elif gguf_model is not None:
                self._ensure_llm_loaded_locked(gguf_model)

            chat_payload: dict[str, Any] = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.0,
                "max_tokens": int(max_tokens),
                "id_slot": 0,
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }

            try:
                resp = self._post_json("/v1/chat/completions", chat_payload, timeout=timeout)
                choices = resp.get("choices") or []
                if choices:
                    msg = choices[0].get("message") or {}
                    content = msg.get("content")
                    if isinstance(content, str):
                        return content.strip()
            except urllib.error.HTTPError as e:
                if e.code not in (400, 404, 422, 501):
                    raise OnnxGgufBackendError(f"llama-server /v1/chat/completions 失败: HTTP {e.code}") from e
                # 兼容不识别 chat_template_kwargs 的旧版 llama-server
                try:
                    fallback_chat = dict(chat_payload)
                    fallback_chat.pop("chat_template_kwargs", None)
                    resp = self._post_json("/v1/chat/completions", fallback_chat, timeout=timeout)
                    choices = resp.get("choices") or []
                    if choices:
                        msg = choices[0].get("message") or {}
                        content = msg.get("content")
                        if isinstance(content, str):
                            return content.strip()
                except Exception:
                    pass

            # 兜底 /completion（Qwen ChatML + cache_prompt=true）
            prompt = (
                f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                f"<|im_start|>user\n{user_content}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            comp_payload = {
                "prompt": prompt,
                "temperature": 0.0,
                "n_predict": int(max_tokens),
                "id_slot": 0,
                "cache_prompt": True,
                "stop": ["<|im_end|>", "<|endoftext|>"],
            }
            resp = self._post_json("/completion", comp_payload, timeout=timeout)
            return str(resp.get("content") or "").strip()

    def close(self) -> None:
        if self._closed:
            return
        with self._lock:
            self._closed = True
            self._stop_llama_server_locked()
            self._recognizer = None
            self._loaded_asr_dir = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
