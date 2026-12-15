#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
离线验证与基准测试工具：复用 asr_pipeline.py 真实引擎，测试 16kHz 单声道 WAV 文件。
全面接入 runtime_paths，支持一步转写与豆包双段式（初稿 -> 全文自检）基准测试。

用法:
  test_asr.py <wav1> [wav2 ...]
  test_asr.py --no-llm <wav1>
  test_asr.py --two-phase <wav1>
"""
from __future__ import annotations

import argparse
import time
import wave
from pathlib import Path

import numpy as np

import runtime_paths
from asr_pipeline import ASRPipeline, get_mlx_cache_mb, get_rss_mb


def read_wave_16k(path: str | Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getnchannels() == 1, f"需单声道, 实际 {w.getnchannels()}"
        assert w.getframerate() == 16000, f"需 16kHz, 实际 {w.getframerate()}"
        assert w.getsampwidth() == 2, f"需 16-bit PCM, 实际 {w.getsampwidth() * 8}-bit"
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def main() -> int:
    parser = argparse.ArgumentParser(description="离线测试千问本地双后端语音识别与自检管线")
    parser.add_argument("wavs", nargs="+", help="一个或多个 16kHz/mono/s16 WAV 文件路径")
    parser.add_argument("--no-llm", action="store_true", help="跳过 Stage 2 全文自检，仅运行 Stage 1 ASR")
    parser.add_argument(
        "--two-phase",
        action="store_true",
        help="测试双段接口 (transcribe_draft -> self_check_and_correct)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="可选自定义 config.json 路径（默认使用 runtime_paths 用户配置）",
    )
    args = parser.parse_args()

    runtime_paths.ensure_user_data_initialized()
    cfg_path = Path(args.config).expanduser() if args.config else runtime_paths.get_config_path()

    pipeline = ASRPipeline(cfg_path)
    pipeline.load_and_warmup(load_llm=not args.no_llm, warmup=True)

    print("=" * 72, flush=True)
    for wav_path in args.wavs:
        p = Path(wav_path)
        samples = read_wave_16k(p)
        dur = len(samples) / 16000.0
        print(f"文件: {p.name} (时长 {dur:.2f}s)", flush=True)

        if args.two_phase and hasattr(pipeline, "transcribe_draft") and hasattr(pipeline, "self_check_and_correct"):
            draft = pipeline.transcribe_draft(samples)
            d_txt = getattr(draft, "draft_text", "") or getattr(draft, "raw_text", "")
            print(f"  [Phase1 初稿] ({getattr(draft, 'asr_time', 0.0):.2f}s) {d_txt}", flush=True)
            res = pipeline.self_check_and_correct(draft, enable_post_process=not args.no_llm)
        else:
            res = pipeline.transcribe(samples, enable_post_process=not args.no_llm)

        total_dt = res.asr_time + res.llm_time
        rtf = total_dt / dur if dur > 0 else 0.0
        guard_info = (
            f"{res.guard_status}({res.guard_reason})"
            if res.guard_reason
            else res.guard_status
        )
        print(
            f"  [Stage1 ASR] ({res.asr_time:.2f}s | lang={res.language}) {res.raw_text}",
            flush=True,
        )
        print(
            f"  [Stage2 自检] ({res.llm_time:.2f}s | guard={guard_info} | "
            f"总耗时 {total_dt:.2f}s | RTF {rtf:.3f}) {res.final_text}",
            flush=True,
        )
        print("-" * 72, flush=True)

    print(
        f"测试完成 | 峰值 RSS: {get_rss_mb():.1f} MB | MLX Cache: {get_mlx_cache_mb():.1f} MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
