#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
轻量级本地音频信号前端预处理（纯 NumPy / SciPy，耗时 < 3ms）：
1. 80 Hz 二阶巴特沃斯高通滤波：滤除桌面震动、风扇低频底噪与喷麦直流偏移，不损伤人声基频；
2. 自适应能量语音边界裁剪（带 220ms 前导保护垫与 260ms 尾音保护垫）：
   仅裁除过长的纯底噪静音段，绝不截断清辅音起音（/s/, /k/, /t/, /f/）或词尾收音；
3. 受控响度归一化：仅对偏小音量人声做温和增益补偿（上限 +9.5 dB，峰值限幅 <= 0.88），提升梅尔频谱信噪对比度。
"""
from __future__ import annotations

import numpy as np

try:
    from scipy.signal import butter, sosfilt

    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

_SOS_CACHE: dict[tuple[int, float], np.ndarray] = {}


def _get_highpass_sos(sr: int = 16000, cutoff_hz: float = 80.0) -> np.ndarray | None:
    if not _HAS_SCIPY:
        return None
    key = (int(sr), float(cutoff_hz))
    if key not in _SOS_CACHE:
        _SOS_CACHE[key] = butter(2, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return _SOS_CACHE[key]


def preprocess_audio(
    audio: np.ndarray,
    sr: int = 16000,
    *,
    enable_highpass: bool = True,
    enable_trim: bool = True,
    enable_norm: bool = True,
    target_rms: float = 0.045,
    max_gain: float = 3.0,
    peak_ceiling: float = 0.88,
) -> np.ndarray:
    """对 16kHz 单声道 float32 录音做无损保真信号调理。"""
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = len(samples)
    if n == 0:
        return samples

    # 去除直流分量
    samples = samples - float(np.mean(samples))

    # 1. 80 Hz 高通滤波去除低频轰鸣与喷麦冲击
    if enable_highpass and n >= int(sr * 0.1):
        sos = _get_highpass_sos(sr, 80.0)
        if sos is not None:
            try:
                samples = sosfilt(sos, samples).astype(np.float32, copy=False)
            except Exception:
                pass

    # 2. 自适应首尾长静音裁剪（仅在录音 > 0.9s 时启用，保留充足前后安全垫防止吃字）
    if enable_trim and n > int(sr * 0.9):
        frame_len = int(sr * 0.02)  # 20ms
        n_frames = n // frame_len
        if n_frames >= 10:
            framed = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
            frame_rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12)
            noise_floor = float(np.percentile(frame_rms, 12))
            peak_rms = float(np.max(frame_rms))
            # 动态阈值：高于底噪 2.6 倍且至少达到峰值 RMS 的 6%
            thresh = max(noise_floor * 2.6, min(0.0035, peak_rms * 0.15), peak_rms * 0.06)
            active = np.where(frame_rms >= thresh)[0]
            if len(active) > 0:
                pre_pad_frames = 11   # 220ms 前导保护垫（保护清辅音起音）
                post_pad_frames = 13  # 260ms 尾音保护垫（保护英文词尾辅音 -d/-t/-s/-sh）
                start_f = max(0, int(active[0]) - pre_pad_frames)
                end_f = min(n_frames, int(active[-1]) + 1 + post_pad_frames)
                start_idx = start_f * frame_len
                end_idx = n if end_f >= n_frames else end_f * frame_len
                # 仅在确实裁掉超过 160ms 纯静音且剩余 >= 0.35s 时应用裁剪
                if (n - (end_idx - start_idx)) >= int(sr * 0.16) and (end_idx - start_idx) >= int(sr * 0.35):
                    samples = samples[start_idx:end_idx]

    # 3. 温和响度归一化（放大轻声英文词尾，绝不削波）
    if enable_norm and len(samples) > 0:
        peak = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(samples * samples)))
        if peak > 1e-5 and rms > 1e-5:
            if rms < target_rms:
                desired_gain = min(max_gain, target_rms / rms)
                safe_gain = min(desired_gain, peak_ceiling / peak)
                if safe_gain > 1.05:
                    samples = (samples * safe_gain).astype(np.float32, copy=False)
            elif peak > 0.98:
                samples = (samples * (peak_ceiling / peak)).astype(np.float32, copy=False)

    return np.ascontiguousarray(samples, dtype=np.float32)
