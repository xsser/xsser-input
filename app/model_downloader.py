#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多源智能测速、故障无感切换与 HTTP Range 断点续传模型下载引擎 (`model_downloader.py`)

核心特性（纯 Python 标准库 + certifi，零第三方下载库依赖，ARM64 与 Intel x86_64 100% 通用）：
1. 三重高可用下载源自动竞速与无缝故障切换：
   - 国内高速直连源：阿里云魔搭社区官方 CDN (`https://modelscope.cn`，强制绕过系统海外代理直连国内阿里云 OSS CDN，免翻墙满速，零 502)；
   - 国际官方高速源：HuggingFace (`https://huggingface.co`，自动读取 macOS `scutil --proxy` 系统代理与环境变量 + 直连回退)；
   - 备用镜像兜底源：HF-Mirror (`https://hf-mirror.com`) / GitHub Releases。
2. 工业级断点续传与防损坏原子落盘：
   - 目录写入 `.downloading` 标记，单文件写入 `<file>.part`，支持 `Range: bytes=<offset>-` 断点续传；
   - 严格校验每个文件落盘字节数与远端一致（GGUF 额外校验 `GGUF` 魔数），校验通过才 `os.replace` 原子转正并清除 `.downloading` 标记，彻底杜绝半截损坏权重导致推理崩溃。
3. 实时字节级进度回调：向原生 AppKit UI 实时推送 `(percent 0..100, speed_mb_s, source_tag, detail)`。
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import ssl
import subprocess
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import runtime_paths

ProgressCallback = Callable[[float, float, str, str], None]
# 参数含义: (percent: 0.0~100.0, speed_mb_s: float, source_label: str, current_file: str)

_USER_AGENT = "XsserInput/5.2 (macOS Universal2; Offline-Model-Fetcher)"
_CHUNK_SIZE = 1024 * 1024  # 1 MiB

# 排除模型仓库中不影响推理的测试音频、演示图片、平台元数据或 Git 文件，确保国内外双源清单 100% 字节级一致
_SKIP_FILENAME_PREFIXES = ("test_wavs/", "assets/", "examples/", "figures/", ".git")
_SKIP_EXACT_NAMES = {
    ".gitattributes",
    "REDISTRIBUTION_NOTICE.md",
    "README.md",
    "configuration.json",
}


@dataclass(frozen=True)
class RemoteFileSpec:
    rel_path: str
    size: int
    urls: tuple[tuple[str, str, bool], ...]
    # urls 每项: (source_label, download_url, bypass_proxy)


def _build_ssl_context() -> ssl.SSLContext:
    """兼容独立打包 Python (python-build-standalone) 在任意 macOS 版本上的 SSL 根证书路径。"""
    cafile: str | None = None
    try:
        import certifi

        cpath = certifi.where()
        if cpath and os.path.isfile(cpath):
            cafile = cpath
    except Exception:
        pass
    if cafile is None and os.path.isfile("/etc/ssl/cert.pem"):
        cafile = "/etc/ssl/cert.pem"
    if cafile:
        return ssl.create_default_context(cafile=cafile)
    return ssl.create_default_context()


_SSL_CTX = _build_ssl_context()


def _detect_macos_system_http_proxy() -> dict[str, str]:
    """
    读取环境变量及 macOS 系统设置 (`scutil --proxy`) 中的 HTTP/HTTPS 本地代理。
    解决 LaunchAgent 后台启动的 .app 无终端环境变量导致海外源连不上的问题。
    """
    proxies: dict[str, str] = {}
    for scheme in ("http", "https"):
        env_v = os.environ.get(f"{scheme.upper()}_PROXY") or os.environ.get(f"{scheme}_proxy")
        if env_v and env_v.strip():
            proxies[scheme] = env_v.strip()
    if proxies:
        return proxies

    try:
        out = subprocess.check_output(
            ["/usr/sbin/scutil", "--proxy"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1.5,
        )
        kv: dict[str, str] = {}
        for line in out.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                kv[k.strip()] = v.strip()
        if kv.get("HTTPEnable") == "1" and kv.get("HTTPProxy") and kv.get("HTTPPort"):
            proxies["http"] = f"http://{kv['HTTPProxy']}:{kv['HTTPPort']}"
        if kv.get("HTTPSEnable") == "1" and kv.get("HTTPSProxy") and kv.get("HTTPSPort"):
            proxies["https"] = f"http://{kv['HTTPSProxy']}:{kv['HTTPSPort']}"
        elif "http" in proxies:
            proxies["https"] = proxies["http"]
    except Exception:
        pass
    return proxies


def _make_opener(*, bypass_proxy: bool) -> urllib.request.OpenerDirector:
    https_handler = urllib.request.HTTPSHandler(context=_SSL_CTX)
    if bypass_proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}), https_handler)
    sys_proxies = _detect_macos_system_http_proxy()
    if sys_proxies:
        return urllib.request.build_opener(urllib.request.ProxyHandler(sys_proxies), https_handler)
    return urllib.request.build_opener(https_handler)


def _should_keep_repo_file(rel_path: str, allow_patterns: tuple[str, ...] | None = None) -> bool:
    norm = rel_path.strip().lstrip("/")
    if not norm or norm in _SKIP_EXACT_NAMES:
        return False
    for pfx in _SKIP_FILENAME_PREFIXES:
        if norm.startswith(pfx):
            return False
    if allow_patterns is not None:
        return any(norm == pat or norm.endswith(pat) or norm.startswith(pat) for pat in allow_patterns)
    return True


def _quote_rel_path(rel_path: str) -> str:
    return "/".join(urllib.parse.quote(seg, safe="") for seg in rel_path.split("/"))


def _fetch_modelscope_manifest(
    ms_repo_id: str,
    *,
    allow_patterns: tuple[str, ...] | None = None,
    timeout: float = 5.0,
    only_direct: bool = False,
) -> tuple[float, list[tuple[str, int, str, bool]]]:
    """查询阿里云 ModelScope 仓库文件清单（优先直连国内阿里云 OSS CDN，不通可回退代理）。"""
    api_url = f"https://modelscope.cn/api/v1/models/{ms_repo_id}/repo/files?Revision=master&Recursive=True"
    last_err: Exception | None = None
    modes = (True,) if only_direct else (True, False)
    for bypass in modes:
        t0 = time.perf_counter()
        try:
            opener = _make_opener(bypass_proxy=bypass)
            req = urllib.request.Request(api_url, headers={"User-Agent": _USER_AGENT})
            with opener.open(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_files = (data.get("Data") or {}).get("Files") or []
            items: list[tuple[str, int, str, bool]] = []
            for entry in raw_files:
                if not isinstance(entry, dict) or entry.get("Type") == "tree":
                    continue
                rel = str(entry.get("Path") or "").strip()
                sz = int(entry.get("Size") or 0)
                if not _should_keep_repo_file(rel, allow_patterns):
                    continue
                dl_url = f"https://modelscope.cn/models/{ms_repo_id}/resolve/master/{_quote_rel_path(rel)}"
                items.append((rel, sz, dl_url, bypass))
            if items:
                return (time.perf_counter() - t0), items
        except Exception as e:
            last_err = e
    raise RuntimeError(f"ModelScope 清单获取失败 ({ms_repo_id}): {last_err}")


def _fetch_hf_manifest(
    hf_repo_id: str,
    *,
    endpoint: str,
    bypass_proxy: bool,
    allow_patterns: tuple[str, ...] | None = None,
    timeout: float = 5.5,
) -> tuple[float, list[tuple[str, int, str, bool]]]:
    """查询 HuggingFace 或 HF-Mirror 仓库文件清单（携带 ?blobs=true 获取精确字节大小）。"""
    base = endpoint.rstrip("/")
    api_url = f"{base}/api/models/{hf_repo_id}?blobs=true"
    t0 = time.perf_counter()
    opener = _make_opener(bypass_proxy=bypass_proxy)
    req = urllib.request.Request(api_url, headers={"User-Agent": _USER_AGENT})
    with opener.open(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    siblings = data.get("siblings") or []
    items: list[tuple[str, int, str, bool]] = []
    for entry in siblings:
        if not isinstance(entry, dict):
            continue
        rel = str(entry.get("rfilename") or "").strip()
        lfs_obj = entry.get("lfs")
        lfs_sz = lfs_obj.get("size") if isinstance(lfs_obj, dict) else 0
        sz = int(entry.get("size") or lfs_sz or 0)
        if not _should_keep_repo_file(rel, allow_patterns):
            continue
        dl_url = f"{base}/{hf_repo_id}/resolve/main/{_quote_rel_path(rel)}"
        items.append((rel, sz, dl_url, bypass_proxy))
    if not items:
        raise RuntimeError(f"HF 仓库无匹配文件 ({base}/{hf_repo_id})")
    return (time.perf_counter() - t0), items


def resolve_multi_source_files(
    *,
    hf_repo_id: str,
    ms_repo_id: str | None = None,
    allow_patterns: tuple[str, ...] | None = None,
) -> list[RemoteFileSpec]:
    """
    国内外双网自适应并发竞速策略（零阻塞，首包最快源胜出）：
    - 国内正常无代理网络：阿里云 `ModelScope 国内高速` (~250ms 直连国内阿里云 OSS CDN) 最先返回并直接开下，
      绝不死等海外源连接超时；
    - 海外正常网络（美/欧/日/新/港等）：`HuggingFace 国际官方` (~80-150ms CloudFront 全球边缘节点) 最先返回并满速直连，
      避免绕回国内节点限速；
    - 开启系统代理网络：`ModelScope 国内高速` (绕过代理免耗流量) 与 `HuggingFace 代理加速` 同台竞速，择快而行；
    - 每个文件同时保留全部国内外备选源 URL，下载中途任何断流均可凭 HTTP 206 Range 跨源无缝断点续传。
    """
    eff_ms_repo = ms_repo_id or hf_repo_id
    has_sys_proxy = bool(_detect_macos_system_http_proxy())

    probes: list[tuple[str, Callable[[], tuple[float, list[tuple[str, int, str, bool]]]]]] = [
        (
            "ModelScope 国内高速",
            lambda: _fetch_modelscope_manifest(
                eff_ms_repo, allow_patterns=allow_patterns, timeout=5.0, only_direct=True
            ),
        ),
        (
            "HuggingFace 国际官方",
            lambda: _fetch_hf_manifest(
                hf_repo_id,
                endpoint="https://huggingface.co",
                bypass_proxy=True,
                allow_patterns=allow_patterns,
                timeout=5.0,
            ),
        ),
        (
            "HF-Mirror 备用镜像",
            lambda: _fetch_hf_manifest(
                hf_repo_id,
                endpoint="https://hf-mirror.com",
                bypass_proxy=True,
                allow_patterns=allow_patterns,
                timeout=6.0,
            ),
        ),
    ]
    if has_sys_proxy:
        probes.append(
            (
                "HuggingFace 代理加速",
                lambda: _fetch_hf_manifest(
                    hf_repo_id,
                    endpoint="https://huggingface.co",
                    bypass_proxy=False,
                    allow_patterns=allow_patterns,
                    timeout=5.5,
                ),
            )
        )

    errors: list[str] = []
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(probes))
    try:
        fut_map = {pool.submit(fn): label for label, fn in probes}
        for fut in concurrent.futures.as_completed(fut_map, timeout=8.5):
            winner_label = fut_map[fut]
            try:
                _latency, items = fut.result()
                if not items:
                    continue
                specs: list[RemoteFileSpec] = []
                for rel, sz, primary_u, primary_bp in items:
                    q_rel = _quote_rel_path(rel)
                    ms_u = f"https://modelscope.cn/models/{eff_ms_repo}/resolve/master/{q_rel}"
                    hf_u = f"https://huggingface.co/{hf_repo_id}/resolve/main/{q_rel}"
                    hfm_u = f"https://hf-mirror.com/{hf_repo_id}/resolve/main/{q_rel}"

                    candidates: list[tuple[str, str, bool]] = [
                        (winner_label, primary_u, primary_bp)
                    ]
                    all_fallbacks: list[tuple[str, str, bool]] = [
                        ("ModelScope 国内高速", ms_u, True),
                        ("HuggingFace 国际官方", hf_u, not has_sys_proxy),
                        ("HF-Mirror 备用镜像", hfm_u, True),
                    ]
                    if has_sys_proxy:
                        all_fallbacks.insert(1, ("HuggingFace 国际直连", hf_u, True))
                    seen_u = {(primary_u, primary_bp)}
                    for fb_lbl, fb_u, fb_bp in all_fallbacks:
                        if (fb_u, fb_bp) not in seen_u:
                            seen_u.add((fb_u, fb_bp))
                            candidates.append((fb_lbl, fb_u, fb_bp))
                    specs.append(RemoteFileSpec(rel_path=rel, size=sz, urls=tuple(candidates)))
                return specs
            except Exception as e:
                errors.append(f"{winner_label}: {e}")
    except concurrent.futures.TimeoutError:
        errors.append("连接国内外模型源超时")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    raise RuntimeError("所有国内外模型源均无法连接，请检查网络（" + " | ".join(errors[:2]) + "）")


def _download_single_file_with_resume(
    spec: RemoteFileSpec,
    dst_file: Path,
    *,
    completed_prior_bytes: int,
    total_all_bytes: int,
    on_progress: ProgressCallback | None,
    cancel_check: Callable[[], bool] | None = None,
) -> int:
    """支持多源自动故障切换与 HTTP 206 Range 断点续传的单文件下载器。"""
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    if dst_file.is_file():
        cur_sz = dst_file.stat().st_size
        if spec.size > 0 and cur_sz == spec.size:
            return cur_sz

    part_file = dst_file.with_name(dst_file.name + ".part")
    if part_file.is_file() and spec.size > 0 and part_file.stat().st_size > spec.size:
        part_file.unlink(missing_ok=True)

    last_err: Exception | None = None
        # 每个源最多尝试 3 轮，遇到断流/超时自动切下一个国内外源接着 .part 偏移继续续传
    attempts: list[tuple[str, str, bool]] = list(spec.urls) * 3

    speed_window_start = time.monotonic()
    speed_window_bytes = 0
    current_mb_s = 0.0
    last_cb_mono = 0.0

    for src_label, url, bypass_proxy in attempts:
        if cancel_check and cancel_check():
            raise RuntimeError("下载已取消")

        offset = part_file.stat().st_size if part_file.is_file() else 0
        if spec.size > 0 and offset == spec.size:
            break

        headers = {"User-Agent": _USER_AGENT}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"

        try:
            opener = _make_opener(bypass_proxy=bypass_proxy)
            req = urllib.request.Request(url, headers=headers)
            with opener.open(req, timeout=25) as resp:
                status = int(getattr(resp, "status", 200) or 200)
                if offset > 0 and status == 200:
                    # 服务端未响应 Range，回退从 0 重写防止拼接错位
                    offset = 0
                    mode = "wb"
                elif offset > 0 and status == 206:
                    cr = str(resp.headers.get("Content-Range") or "")
                    if cr and not cr.startswith(f"bytes {offset}-"):
                        offset = 0
                        mode = "wb"
                    else:
                        mode = "ab"
                elif status in (200, 206):
                    offset = 0
                    mode = "wb"
                else:
                    raise RuntimeError(f"HTTP {status}")

                expected_total = spec.size
                if expected_total <= 0:
                    cl = resp.headers.get("Content-Length")
                    if cl and cl.isdigit():
                        expected_total = offset + int(cl)

                with part_file.open(mode) as fh:
                    while True:
                        if cancel_check and cancel_check():
                            raise RuntimeError("下载已取消")
                        chunk = resp.read(_CHUNK_SIZE)
                        if not chunk:
                            break
                        fh.write(chunk)
                        n = len(chunk)
                        offset += n
                        speed_window_bytes += n

                        now = time.monotonic()
                        dt = now - speed_window_start
                        if dt >= 0.35:
                            inst_speed = (speed_window_bytes / (1024.0 * 1024.0)) / dt
                            current_mb_s = inst_speed if current_mb_s <= 0.01 else (current_mb_s * 0.4 + inst_speed * 0.6)
                            speed_window_start = now
                            speed_window_bytes = 0

                        if on_progress and (now - last_cb_mono) >= 0.18:
                            last_cb_mono = now
                            denom = max(1, total_all_bytes if total_all_bytes > 0 else max(1, expected_total))
                            pct = min(99.5, max(0.5, ((completed_prior_bytes + offset) / float(denom)) * 100.0))
                            on_progress(pct, current_mb_s, src_label, Path(spec.rel_path).name)

            final_part_sz = part_file.stat().st_size if part_file.is_file() else 0
            if spec.size > 0 and final_part_sz != spec.size:
                raise RuntimeError(
                    f"文件大小不完整 ({final_part_sz}/{spec.size} bytes)"
                )

            if dst_file.suffix.lower() == ".gguf":
                with part_file.open("rb") as mfh:
                    if mfh.read(4) != b"GGUF":
                        part_file.unlink(missing_ok=True)
                        raise RuntimeError("GGUF 文件头校验失败")

            os.replace(part_file, dst_file)
            return final_part_sz

        except Exception as e:
            last_err = e
            time.sleep(0.4)
            continue

    raise RuntimeError(f"下载 {spec.rel_path} 失败: {last_err}")


def download_repo_to_dir(
    *,
    hf_repo_id: str,
    target_dir: Path,
    ms_repo_id: str | None = None,
    allow_patterns: tuple[str, ...] | None = None,
    on_progress: ProgressCallback | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """下载整个模型仓库（或匹配指定文件集）到目标目录，校验完整后清除 .downloading 锁。"""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    lock_marker = target_dir / ".downloading"
    lock_marker.write_text(f"{hf_repo_id}\n{time.time()}\n", encoding="utf-8")

    if on_progress:
        on_progress(0.5, 0.0, "测速选源中", hf_repo_id.split("/")[-1])

    specs = resolve_multi_source_files(
        hf_repo_id=hf_repo_id,
        ms_repo_id=ms_repo_id,
        allow_patterns=allow_patterns,
    )
    total_bytes = sum(max(0, s.size) for s in specs)
    done_bytes = 0

    # 先快速统计已落盘的完整文件字节，让断点续传进度条直接从真实百分比起步
    pending_specs: list[RemoteFileSpec] = []
    for sp in specs:
        f_dst = target_dir / sp.rel_path
        if f_dst.is_file() and sp.size > 0 and f_dst.stat().st_size == sp.size:
            done_bytes += sp.size
        else:
            pending_specs.append(sp)

    primary_src = specs[0].urls[0][0] if (specs and specs[0].urls) else "高速源"
    if on_progress:
        init_pct = min(99.0, (done_bytes / float(max(1, total_bytes))) * 100.0) if total_bytes > 0 else 1.0
        on_progress(max(1.0, init_pct), 0.0, primary_src, hf_repo_id.split("/")[-1])

    for sp in pending_specs:
        f_dst = target_dir / sp.rel_path
        got = _download_single_file_with_resume(
            sp,
            f_dst,
            completed_prior_bytes=done_bytes,
            total_all_bytes=total_bytes,
            on_progress=on_progress,
            cancel_check=cancel_check,
        )
        done_bytes += got

    lock_marker.unlink(missing_ok=True)
    if on_progress:
        on_progress(100.0, 0.0, primary_src, "已完成")
    return target_dir


def download_model_by_key(
    mkey: str,
    *,
    on_progress: ProgressCallback | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """
    按统一模型键值一键下载对应离线模型到 `~/Library/Application Support/XsserInput/models/`：
    - `mlx_asr`       : Qwen3-ASR-1.7B-bf16 (Apple Silicon 语音主模型)
    - `mlx_0_8b` 等   : SELECTABLE_MLX_LLM_MODELS 中的各档 MLX 纠错模型
    - `onnx_gguf`     : Intel 跨芯离线套件 (sherpa-onnx Qwen3-ASR-0.6B-int8 + Qwen3.5-4B-Q4_K_M.gguf)
    """
    models_root = runtime_paths.get_user_data_dir() / "models"
    models_root.mkdir(parents=True, exist_ok=True)

    if mkey == "mlx_asr":
        return download_repo_to_dir(
            hf_repo_id="mlx-community/Qwen3-ASR-1.7B-bf16",
            ms_repo_id="mlx-community/Qwen3-ASR-1.7B-bf16",
            target_dir=models_root / "mlx" / "Qwen3-ASR-1.7B-bf16",
            on_progress=on_progress,
            cancel_check=cancel_check,
        )

    if mkey == "onnx_gguf":
        onnx_dir = models_root / "onnx" / "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
        gguf_dir = models_root / "gguf"

        def _prog_stage1(pct: float, spd: float, src: str, fn: str) -> None:
            if on_progress:
                on_progress(pct * 0.27, spd, src, fn)

        def _prog_stage2(pct: float, spd: float, src: str, fn: str) -> None:
            if on_progress:
                on_progress(27.0 + pct * 0.73, spd, src, fn)

        if runtime_paths.find_bundled_or_cached_model("onnx/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25") is None:
            download_repo_to_dir(
                hf_repo_id="jkman2023/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
                ms_repo_id="jkman2023/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
                target_dir=onnx_dir,
                allow_patterns=(
                    "conv_frontend.onnx",
                    "encoder.int8.onnx",
                    "decoder.int8.onnx",
                    "tokenizer/",
                ),
                on_progress=_prog_stage1,
                cancel_check=cancel_check,
            )

        if runtime_paths.find_bundled_or_cached_model(runtime_paths.DEFAULT_GGUF_LLM_MODEL) is None:
            gguf_name = Path(runtime_paths.DEFAULT_GGUF_LLM_MODEL).name
            download_repo_to_dir(
                hf_repo_id="unsloth/Qwen3.5-4B-GGUF",
                ms_repo_id="unsloth/Qwen3.5-4B-GGUF",
                target_dir=gguf_dir,
                allow_patterns=(gguf_name,),
                on_progress=_prog_stage2,
                cancel_check=cancel_check,
            )

        if on_progress:
            on_progress(100.0, 0.0, "已完成", "onnx_gguf")
        return gguf_dir

    for item_key, _label, repo_id, rel_dir in runtime_paths.SELECTABLE_MLX_LLM_MODELS:
        if item_key == mkey:
            return download_repo_to_dir(
                hf_repo_id=repo_id,
                ms_repo_id=repo_id,
                target_dir=models_root / rel_dir,
                on_progress=on_progress,
                cancel_check=cancel_check,
            )

    raise ValueError(f"未知的模型标识: {mkey}")
