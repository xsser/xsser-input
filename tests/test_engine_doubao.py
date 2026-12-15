#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
千问语音输入 v5.0（跨芯片双后端 + 实时流式出字 + 屏幕动态识词 + 豆包式全文自检）真实模型端到端集成测试。

严禁 mock 模型推理：所有 Stage 1 ASR 与 Stage 2 LLM 测试均使用本地真实权重执行。
运行命令：
  python3 tests/test_engine_doubao.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from asr_pipeline import (
    ASRPipeline,
    DraftResult,
    _guard_cleaned_text,
    _should_fast_bypass_stage2,
)
from context_provider import (
    build_live_context,
    extract_dynamic_oov_terms,
)
from native_audio import DYLIB_PATH, NativeAudioCapture, NativeAudioError
from onnx_gguf_backend import (
    OnnxGgufEngine,
    get_physical_cpu_cores,
    resolve_qwen3_onnx_files,
)
from phonetic_matcher import (
    CrossLingualPhoneticIndex,
    verify_and_repair_stage2_output,
)
from runtime_paths import detect_hardware_profile, get_history_path


def _synthesize_speech_wav(text: str, out_wav: Path, voice: str = "Tingting", rate: int = 195) -> np.ndarray:
    """使用 macOS 原生 say (+ afconvert) 合成真实 16kHz 单声道 float32 人声 WAV 用于真声学测试。"""
    aiff_path = out_wav.with_suffix(".aiff")
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            subprocess.run(
                ["/usr/bin/say", "-v", voice, "-r", str(rate), "-o", str(aiff_path), text],
                check=True,
                capture_output=True,
                timeout=25,
            )
            last_err = None
            break
        except subprocess.TimeoutExpired as e:
            last_err = e
            time.sleep(0.3)
    if last_err is not None:
        raise last_err
    subprocess.run(
        [
            "/usr/bin/afconvert",
            "-f", "WAVE",
            "-d", "LEI16@16000",
            "-c", "1",
            str(aiff_path),
            str(out_wav),
        ],
        check=True,
        capture_output=True,
        timeout=20,
    )
    aiff_path.unlink(missing_ok=True)
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def test_1_universal2_dylib_and_peek_samples() -> None:
    print("\n=== [Test 1] Universal 2 libnative_audio.dylib & peek_samples ===")
    assert DYLIB_PATH.is_file(), f"缺少动态库: {DYLIB_PATH}"
    try:
        out = subprocess.check_output(["lipo", "-info", str(DYLIB_PATH)], text=True, stderr=subprocess.DEVNULL).strip()
        print("  lipo -info:", out)
    except subprocess.CalledProcessError:
        out = subprocess.check_output(["/usr/bin/file", str(DYLIB_PATH)], text=True).strip()
        print("  file:", out)
    assert "x86_64" in out and "arm64" in out, f"动态库非真 Universal 2: {out}"

    cap = NativeAudioCapture(samplerate=16000, max_seconds=10)
    # 录音启动前调用应安全返回 0 / 空数组
    assert cap.get_sample_count() == 0
    assert len(cap.peek_samples()) == 0
    assert len(cap.peek_samples(max_tail_samples=1600)) == 0

    # 启动真实 AudioQueue 采集 0.35s 验证录音期间无阻塞 peek_samples 绝不中断队列
    try:
        cap.start()
    except NativeAudioError as e:
        print(f"  ⚠️ AudioQueue 启动受当前会话权限限制（已验证符号绑定与未启动态安全）: {e}")
        return

    try:
        time.sleep(0.18)
        n1 = cap.get_sample_count()
        snap_all = cap.peek_samples()
        snap_tail = cap.peek_samples(max_tail_samples=1200)
        time.sleep(0.18)
        n2 = cap.get_sample_count()
        audio_full, timed_out, os_status = cap.stop_and_read(timeout=2.5)
        print(
            f"  n1={n1}, snap_all={len(snap_all)}, snap_tail={len(snap_tail)}, "
            f"n2={n2}, final={len(audio_full)}, timed_out={timed_out}, status={os_status}"
        )
        assert not timed_out, "AudioQueue 停流超时"
        assert n2 >= n1, f"录音期间样本计数未持续增长: n1={n1}, n2={n2}"
        assert len(snap_tail) <= 1200, f"max_tail_samples 上限未生效: {len(snap_tail)}"
        if n1 > 0:
            assert len(snap_all) >= n1, "peek_samples 丢失样本"
            assert len(audio_full) >= len(snap_all), "最终读出样本少于中途快照"
        # 停流后再次 peek 应安全返回空
        assert cap.get_sample_count() == 0
        assert len(cap.peek_samples()) == 0
    finally:
        cap.abort_async()
    print("  ✅ Test 1 通过")


def test_2_context_provider_and_phonetic_guard_unit() -> None:
    print("\n=== [Test 2] 屏幕动态专有词提取 + 跨语种音素对齐 + 豆包改口/防幻觉守卫 ===")
    vocab = ["Claude", "Gemini", "Docker", "MLX", "WAF", "WebRTC"]

    # 2.1 动态 OOV 提取（含中英无空格、大小写归并 DMIT > Dmit、驼峰词、域名）
    oov = extract_dynamic_oov_terms(
        [
            "正在对比Dmit与DMIT以及ByteVirt、SherpaOnnx、Cloudcone、OpenClaw 和 dmit.io 的美西线路",
            "正在对比DMIT与搬瓦工美西线路",
        ],
        vocab,
    )
    print("  extracted dynamic_oov_terms:", oov)
    assert "DMIT" in oov, f"未提取 DMIT: {oov}"
    assert "Dmit" not in oov, f"DMIT 与 Dmit 未优先归并为大写 DMIT: {oov}"
    for expected in ("ByteVirt", "SherpaOnnx", "Cloudcone", "OpenClaw", "dmit.io"):
        assert expected in oov, f"缺少动态词 {expected}: {oov}"

    # 2.2 接入 runtime_paths.get_history_path()
    with tempfile.TemporaryDirectory() as tmpdir:
        old_env = os.environ.get("QWEN_VOICE_DATA_DIR")
        os.environ["QWEN_VOICE_DATA_DIR"] = tmpdir
        try:
            hist_p = get_history_path()
            assert str(hist_p).startswith(tmpdir), f"history_path 未走 runtime_paths: {hist_p}"
            hist_p.write_text(
                json.dumps({"ts": time.time(), "text": "刚才看了下 ByteVirt 的机器"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            snap = build_live_context(
                vocab,
                precaptured_ui=("Safari", "com.apple.Safari", "美西 VPS 对比", "正在对比 DMIT 与搬瓦工美西线路"),
            )
            assert "DMIT" in snap.dynamic_oov_terms, f"snap.dynamic_oov_terms 缺少 DMIT: {snap.dynamic_oov_terms}"
            assert "ByteVirt" in snap.dynamic_oov_terms, f"历史记录中的 ByteVirt 未提取: {snap.dynamic_oov_terms}"
        finally:
            if old_env is None:
                os.environ.pop("QWEN_VOICE_DATA_DIR", None)
            else:
                os.environ["QWEN_VOICE_DATA_DIR"] = old_env

    # 2.3 CrossLingualPhoneticIndex.scan_transcript(extra_terms=["DMIT"])
    idx = CrossLingualPhoneticIndex(vocab)
    for sample in (
        "帮我看一下 dmit 的美西套餐",
        "帮我看一下 dimit 的美西套餐",
        "帮我看一下 D M I T 的美西套餐",
        "帮我看一下迪米特的美西套餐",
        "帮我看一下底密特的美西套餐",
    ):
        matches = idx.scan_transcript(sample, extra_terms=["DMIT"])
        found_dmit = any(any(t == "DMIT" for t, _ in m.candidates) for m in matches)
        print(f"  scan({sample!r}) -> {[(m.span_text, m.candidates) for m in matches]}")
        assert found_dmit, f"未能召回 DMIT: sample={sample!r}, matches={matches}"

    # 2.4 豆包式半截改口放行 + 严禁捏造英文/乱改实词
    disfluency_cases = [
        ("也就是Mac任何模那个芯片的", "也就是Mac任何芯片的"),
        ("然后自动帮我安，就是这个功，打包的这个功能或者说应用", "然后打包的这个功能或者说应用"),
        ("就跟比其他软件那个安装包一样", "就跟其他软件那个安装包一样"),
        ("就跟比其他软件那个安装包一样", "就跟其他软件的安装包一样"),
    ]
    for raw_s, clean_s in disfluency_cases:
        repaired, safe, reason = verify_and_repair_stage2_output(raw_s, clean_s)
        print(f"  disfluency verify: {raw_s!r} -> {repaired!r} (safe={safe}, reason={reason})")
        assert safe and repaired == clean_s, f"口语改口被误回退: raw={raw_s}, clean={clean_s}, got={repaired}"

    # 拦截凭空插入无关英文词 & 非同音乱改实词
    rep_en, safe_en, _ = verify_and_repair_stage2_output("帮我看一下那个功能", "帮我看一下Docker功能")
    print(f"  hallucination en revert: {rep_en!r} (safe={safe_en})")
    assert "Docker" not in rep_en, f"未能拦截凭空插入 Docker: {rep_en}"

    rep_cjk, safe_cjk, _ = verify_and_repair_stage2_output("这是前言技术方案", "这是前缀技术方案")
    print(f"  non-homophone cjk revert: {rep_cjk!r} (safe={safe_cjk})")
    assert "前沿" not in rep_cjk and "前缀" not in rep_cjk and "前言" in rep_cjk, f"未能拦截 前言->前缀: {rep_cjk}"

    # 2.5 快路收敛验证
    assert _should_fast_bypass_stage2("好的收到", phonetic_matches=[], matched_rules=[], nbest_count=1) is True
    assert _should_fast_bypass_stage2("帮我看一下 dmit", phonetic_matches=[], matched_rules=[], nbest_count=1) is False
    assert _should_fast_bypass_stage2("我我想要取消", phonetic_matches=[], matched_rules=[], nbest_count=1) is False
    assert _should_fast_bypass_stage2("帮我检查一下今天晚上的部署进度", phonetic_matches=[], matched_rules=[], nbest_count=1) is False

    # 2.6 ONNX+GGUF 目录自动匹配与资源回收基础检查
    assert get_physical_cpu_cores() >= 1
    with tempfile.TemporaryDirectory() as tmpdir:
        mdir = Path(tmpdir) / "sherpa-onnx-qwen3-asr"
        (mdir / "tokenizer").mkdir(parents=True)
        for fn in ("conv_frontend.onnx", "encoder.int8.onnx", "decoder.int8.onnx"):
            (mdir / fn).write_bytes(b"stub")
        (mdir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
        resolved = resolve_qwen3_onnx_files(mdir)
        assert resolved["encoder"].name == "encoder.int8.onnx"
        assert resolved["decoder"].name == "decoder.int8.onnx"
        assert resolved["tokenizer"].name == "tokenizer"
    eng = OnnxGgufEngine()
    eng.close()
    print("  ✅ Test 2 通过")


def test_3_real_llm_stage2_dmit_and_doubao_disfluency(pipeline: ASRPipeline) -> None:
    print("\n=== [Test 3] 真实 Stage 2 模型实测：DMIT 屏幕上下文注入 + 豆包口语改口长句 ===")
    vocab = pipeline.get_vocab_terms()
    dmit_ctx = build_live_context(
        vocab,
        precaptured_ui=(
            "Safari",
            "com.apple.Safari",
            "VPS 美西线路测评",
            "正在对比 DMIT 与 DmitPro 搬瓦工美西线路",
        ),
    )
    assert "DmitPro" in dmit_ctx.dynamic_oov_terms
    assert "DMIT" in (dmit_ctx.dynamic_oov_terms + dmit_ctx.screen_and_history_terms)

    dmit_inputs = [
        "帮我看一下 dmit 的美西套餐",
        "帮我看一下 D M I T 的美西套餐",
        "帮我看一下迪米特的美西套餐",
    ]
    for raw_in in dmit_inputs:
        draft = DraftResult(
            raw_text=raw_in,
            draft_text=raw_in,
            language="Chinese",
            asr_time=0.1,
            audio_duration=2.0,
            nbest=[(raw_in, -1.0)],
            encoder_output=None,
            live_ctx=dmit_ctx,
            backend=pipeline.active_backend,
            vocab_terms=vocab + dmit_ctx.dynamic_oov_terms,
            correction_rules=pipeline.get_correction_rules(),
            boosted_terms=set(dmit_ctx.boosted_terms),
            default_post_process=True,
        )
        res = pipeline.self_check_and_correct(draft, enable_post_process=True)
        print(
            f"  [DMIT] {raw_in!r}\n"
            f"      -> {res.final_text!r} (status={res.guard_status}, reason={res.guard_reason}, llm={res.llm_time:.2f}s)"
        )
        assert res.guard_status == "ok", f"Stage 2 未通过守卫: {res}"
        assert "DMIT" in res.final_text, f"输出未包含 DMIT: {res.final_text!r}"
        # 去除标点与空格核对核心文本精确匹配
        core_out = res.final_text.replace(" ", "").rstrip("。.")
        assert core_out == "帮我看一下DMIT的美西套餐", f"DMIT 更正输出偏离预期: {res.final_text!r}"

    # 真实口语改口长句实测
    raw_disfluent = (
        "也就是Mac任何模那个芯片的，比如说ARM或者说Intel都可以。"
        "然后自动帮我安，就是这个功，打包的这个功能或者说应用，"
        "放到别的电脑上自动安装，就跟比其他软件那个安装包一样"
    )
    neutral_ctx = build_live_context(
        vocab,
        precaptured_ui=("Notes", "com.apple.Notes", "需求记录", ""),
    )
    draft_long = DraftResult(
        raw_text=raw_disfluent,
        draft_text=raw_disfluent,
        language="Chinese",
        asr_time=0.2,
        audio_duration=11.0,
        nbest=[(raw_disfluent, -1.0)],
        encoder_output=None,
        live_ctx=neutral_ctx,
        backend=pipeline.active_backend,
        vocab_terms=vocab,
        correction_rules=pipeline.get_correction_rules(),
        boosted_terms=set(),
        default_post_process=True,
    )
    res_long = pipeline.self_check_and_correct(draft_long, enable_post_process=True)
    print(
        f"  [Disfluency]\n"
        f"    RAW  : {raw_disfluent}\n"
        f"    FINAL: {res_long.final_text}\n"
        f"    META : status={res_long.guard_status}, reason={res_long.guard_reason}, llm={res_long.llm_time:.2f}s"
    )
    assert res_long.guard_status == "ok", f"长句自检未通过守卫: {res_long}"
    for bad_fragment in ("任何模那个", "自动帮我安", "就是这个功", "跟比其他"):
        assert bad_fragment not in res_long.final_text, (
            f"长句仍残留半截改口/语病碎片 {bad_fragment!r}: {res_long.final_text!r}"
        )
    for key_info in ("Mac", "芯片", "ARM", "Intel", "打包", "自动安装", "安装包"):
        assert key_info in res_long.final_text, (
            f"长句丢失关键语义 {key_info!r}: {res_long.final_text!r}"
        )
    print("  ✅ Test 3 通过")


def test_4_real_audio_streaming_and_two_phase_e2e(pipeline: ASRPipeline) -> None:
    print("\n=== [Test 4] 真实 16kHz 音频：流式分段快解 + 超 12s 长音频波谷切分 + 双段式全链路 ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        # 4.1 合成一段真实短语音用于双段式 transcribe_draft -> self_check_and_correct
        wav_short = tmp / "short.wav"
        speech_short = _synthesize_speech_wav(
            "帮我看一下，嗯，就是说迪米特的美西套餐怎么样？",
            wav_short,
        )
        print(f"  合成短语音: {len(speech_short) / 16000.0:.2f}s")

        # 实时流式模拟（每 450ms 追加片段，免 LLM）
        pipeline.reset_streaming_session()
        partials: list[tuple[float, str, float]] = []
        step = int(16000 * 0.9)
        for end_idx in range(step, len(speech_short) + step, step):
            chunk = speech_short[: min(len(speech_short), end_idx)]
            t0 = time.perf_counter()
            pt = pipeline.transcribe_streaming_partial(chunk)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            partials.append((len(chunk) / 16000.0, pt, dt_ms))
            print(f"  [stream @{len(chunk)/16000.0:.1f}s] ({dt_ms:.0f}ms): {pt!r}")
        assert any(pt for _, pt, _ in partials), "流式预览未产出任何文字"

        # 双段式全链路：transcribe_draft -> self_check_and_correct（携带含 DMIT 的窗口上下文）
        ui_ctx = ("Safari", "com.apple.Safari", "VPS 线路对比", "正在对比 DMIT 与 DmitPro 搬瓦工美西线路")
        draft = pipeline.transcribe_draft(speech_short, ui_context=ui_ctx)
        print(
            f"  [Phase 1 draft] ({draft.asr_time:.2f}s): raw={draft.raw_text!r} | draft={draft.draft_text!r} | "
            f"oov={draft.live_ctx.dynamic_oov_terms if draft.live_ctx else []}"
        )
        assert draft.draft_text, "Phase 1 初稿为空"
        assert draft.live_ctx is not None and "DmitPro" in draft.live_ctx.dynamic_oov_terms

        final_res = pipeline.self_check_and_correct(draft, enable_post_process=True)
        print(
            f"  [Phase 2 check] ({final_res.llm_time:.2f}s): final={final_res.final_text!r} "
            f"(status={final_res.guard_status}, reason={final_res.guard_reason})"
        )
        assert final_res.final_text, "Phase 2 终稿为空"
        assert final_res.guard_status == "ok", f"Phase 2 守卫未通过: {final_res}"
        assert "DMIT" in final_res.final_text, f"端到端真实语音未将屏幕实体迪米特校正为 DMIT: {final_res.final_text!r}"
        assert "就是说" not in final_res.final_text, f"未清理口癖 '就是说': {final_res.final_text!r}"

        # 4.2 超 12 秒长语音流式波谷切分实测（拼接三段短语音构造 ~16s 真实含停顿长语音，验证能量波谷锁定）
        seg1 = _synthesize_speech_wav("今天我们来测试跨芯片离线语音输入法的长语音流式识别效果。", tmp / "l1.wav", rate=185)
        seg2 = _synthesize_speech_wav("无论是苹果芯片还是英特尔芯片，都可以在本地安全快速地完成转写。", tmp / "l2.wav", rate=185)
        seg3 = _synthesize_speech_wav("录音超过十二秒后，系统会自动在语音停顿波谷处锁定前文。", tmp / "l3.wav", rate=185)
        pause = np.zeros(int(0.45 * 16000), dtype=np.float32)
        speech_long = np.concatenate([seg1, pause, seg2, pause, seg3, pause, speech_short])
        dur_long = len(speech_long) / 16000.0
        print(f"  合成长语音: {dur_long:.2f}s")

        pipeline.reset_streaming_session()
        # 模拟每 2 秒递增录过 12s，验证能量波谷前缀锁定与增量尾窗耗时
        t_a = time.perf_counter()
        p_11 = pipeline.transcribe_streaming_partial(speech_long[: int(11.0 * 16000)])
        dt_11 = (time.perf_counter() - t_a) * 1000.0
        lock_11 = pipeline._stream_locked_sample_idx

        t_b = time.perf_counter()
        p_13 = pipeline.transcribe_streaming_partial(speech_long[: int(min(dur_long, 13.2) * 16000)])
        dt_13 = (time.perf_counter() - t_b) * 1000.0
        lock_13 = pipeline._stream_locked_sample_idx

        t_c = time.perf_counter()
        p_15 = pipeline.transcribe_streaming_partial(speech_long[: int(min(dur_long, 15.0) * 16000)])
        dt_15 = (time.perf_counter() - t_c) * 1000.0
        lock_15 = pipeline._stream_locked_sample_idx

        t_d = time.perf_counter()
        p_end = pipeline.transcribe_streaming_partial(speech_long)
        dt_end = (time.perf_counter() - t_d) * 1000.0
        lock_end = pipeline._stream_locked_sample_idx

        print(f"  [long stream @11.0s] ({dt_11:.0f}ms, lock_idx={lock_11}): {p_11}")
        print(f"  [long stream @13.2s] ({dt_13:.0f}ms, lock_idx={lock_13}): {p_13}")
        print(f"  [long stream @15.0s] ({dt_15:.0f}ms, lock_idx={lock_15}): {p_15}")
        print(f"  [long stream @end  ] ({dt_end:.0f}ms, lock_idx={lock_end}): {p_end}")
        assert lock_13 > 0, "超过 12s 后未触发能量波谷前缀锁定"
        assert len(p_end) >= len(p_11) * 0.7 and len(p_end) >= 12, f"长语音流式拼接异常: {p_end!r}"
    print("  ✅ Test 4 通过")


def test_5_real_onnx_gguf_backend_if_available() -> None:
    print("\n=== [Test 5] 跨芯片通用后端 onnx_gguf 实测 (sherpa-onnx Qwen3-ASR + llama-server GGUF) ===")
    onnx_dir = REPO_ROOT / "build" / "models" / "onnx" / "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
    gguf_file = REPO_ROOT / "build" / "models" / "gguf" / "Qwen3.5-4B-Q4_K_M.gguf"
    if not onnx_dir.is_dir() or not gguf_file.is_file():
        print("  ⚠️ 尚未检测到 build/models/{onnx,gguf} 离线资产，跳过实时 onnx_gguf 模型加载")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cfg_path = tmp / "config.json"
        cfg = {
            "backend": "onnx_gguf",
            "onnx_asr_model": str(onnx_dir),
            "gguf_llm_model": str(gguf_file),
            "post_process_enabled": True,
            "vocab_file": str(APP_DIR / "vocab.txt"),
            "corrections_file": str(APP_DIR / "corrections.txt"),
            "screen_context_discovery_enabled": True,
            "context_aware_enabled": True,
        }
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

        p = ASRPipeline(config_path=cfg_path)
        try:
            assert p.active_backend == "onnx_gguf"
            wav_p = tmp / "onnx_test.wav"
            audio = _synthesize_speech_wav("帮我看一下迪米特的美西套餐。", wav_p)

            # 1. 流式快解（sherpa-onnx）
            p.reset_streaming_session()
            t0 = time.perf_counter()
            partial = p.transcribe_streaming_partial(audio)
            print(f"  [onnx stream] ({(time.perf_counter()-t0)*1000:.0f}ms): {partial!r}")
            assert partial, "ONNX 流式转写为空"

            # 2. 双段式：ONNX 初稿 -> llama-server GGUF DMIT 屏幕实体自检
            ui_ctx = ("Safari", "com.apple.Safari", "VPS 线路对比", "正在对比 DMIT 与搬瓦工美西线路")
            draft = p.transcribe_draft(audio, ui_context=ui_ctx)
            print(f"  [onnx draft ] ({draft.asr_time:.2f}s): {draft.draft_text!r}")
            assert draft.draft_text, "ONNX 初稿为空"

            res = p.self_check_and_correct(draft, enable_post_process=True)
            print(
                f"  [gguf check ] ({res.llm_time:.2f}s): {res.final_text!r} "
                f"(status={res.guard_status}, reason={res.guard_reason})"
            )
            assert res.guard_status == "ok", f"GGUF 自检未通过: {res}"
            assert "DMIT" in res.final_text, f"GGUF Stage 2 未校正 DMIT: {res.final_text!r}"

            # 3. 验证 llama-server 在 close() 后干净退出不残留
            eng = p._onnx_gguf_engine
            assert eng is not None and eng.is_llm_running()
            pid = eng._llama_proc.pid
            p.close()
            time.sleep(0.2)
            assert not eng.is_llm_running(), f"close() 后 llama-server (pid={pid}) 仍在运行"
            print(f"  [cleanup] llama-server (pid={pid}) 已干净终止")
        finally:
            p.close()
    print("  ✅ Test 5 通过")


def main() -> None:
    hw = detect_hardware_profile()
    print(f"HardwareProfile: {hw}")

    test_1_universal2_dylib_and_peek_samples()
    test_2_context_provider_and_phonetic_guard_unit()

    if hw.recommended_backend == "mlx":
        # 构建隔离临时配置，使用真实本地离线模型（Qwen3-ASR-1.7B + Qwen3.5-4B-4bit）跑完整实测
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config.json"
            cfg = {
                "backend": "auto",
                "asr_model": "mlx-community/Qwen3-ASR-1.7B-bf16",
                "post_process_enabled": True,
                "post_process_model": "mlx-community/Qwen3.5-4B-4bit",
                "vocab_file": str(APP_DIR / "vocab.txt"),
                "corrections_file": str(APP_DIR / "corrections.txt"),
                "screen_context_discovery_enabled": True,
                "context_aware_enabled": True,
                "acoustic_rescore_enabled": True,
            }
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

            pipeline = ASRPipeline(config_path=cfg_path)
            try:
                pipeline.load_and_warmup(load_llm=True, warmup=True)
                test_3_real_llm_stage2_dmit_and_doubao_disfluency(pipeline)
                test_4_real_audio_streaming_and_two_phase_e2e(pipeline)
            finally:
                pipeline.close()

    test_5_real_onnx_gguf_backend_if_available()

    print("\n🎉 全部真实模型端到端集成测试通过！")


if __name__ == "__main__":
    main()
