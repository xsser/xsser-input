#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
macOS 原生 AudioToolbox (AudioQueue) 录音封装。

设计目标：
1. 彻底移除 PortAudio / sounddevice，避免 macOS CoreAudio 下
   FinishStoppingStream / startStopCallback -> AudioUnitGetProperty 的 AB-BA 死锁。
2. 实时音频回调完全运行在纯 C 层（无 Python GIL 介入、无堆分配），通过原子变量输出 RMS。
3. 停流采用 begin_stop（禁止重入队但保留末尾半满尾音块）+ 带超时隔离的 AudioQueueStop/Dispose
   + finish_stop（封锁缓冲写入），配合 C 侧引用计数，即使极端驱动卡顿也绝不拖死主流程或丢失已采音频。
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC_PATH = HERE / "native_audio.c"
DYLIB_PATH = HERE / "libnative_audio.dylib"

_lib_lock = threading.Lock()
_lib: ctypes.CDLL | None = None


class NativeAudioError(RuntimeError):
    """原生 macOS AudioQueue 录音错误。"""


def _build_dylib_if_needed() -> Path:
    need_build = not DYLIB_PATH.exists()
    if not need_build and SRC_PATH.exists():
        try:
            need_build = SRC_PATH.stat().st_mtime > DYLIB_PATH.stat().st_mtime
        except OSError:
            need_build = False
    if not need_build:
        return DYLIB_PATH
    if not SRC_PATH.exists():
        if DYLIB_PATH.exists():
            return DYLIB_PATH
        raise NativeAudioError(f"缺少原生音频源码: {SRC_PATH}")

    # 若位于只读 .app 包内且已有预编译动态库，直接使用不重编
    if DYLIB_PATH.exists() and not os.access(HERE, os.W_OK):
        return DYLIB_PATH

    fd, tmp_name = tempfile.mkstemp(
        prefix=".libnative_audio.",
        suffix=".dylib.tmp",
        dir=str(HERE),
    )
    os.close(fd)
    tmp_out = Path(tmp_name)
    cmd = [
        "clang",
        "-arch",
        "arm64",
        "-arch",
        "x86_64",
        "-mmacosx-version-min=12.0",
        "-O2",
        "-Wall",
        "-Wextra",
        "-shared",
        "-fPIC",
        "-install_name",
        "@loader_path/libnative_audio.dylib",
        str(SRC_PATH),
        "-o",
        str(tmp_out),
        "-framework",
        "AudioToolbox",
        "-framework",
        "CoreAudio",
        "-framework",
        "CoreFoundation",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if res.returncode != 0:
            raise NativeAudioError(f"编译 libnative_audio.dylib 失败: {res.stderr.strip()}")
        os.chmod(tmp_out, 0o755)
        os.replace(tmp_out, DYLIB_PATH)
    except NativeAudioError:
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    except (subprocess.SubprocessError, OSError) as e:
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass
        raise NativeAudioError(f"调用 clang 编译 libnative_audio.dylib 异常: {e}") from e
    return DYLIB_PATH


def _load_lib() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    with _lib_lock:
        if _lib is not None:
            return _lib
        dylib = _build_dylib_if_needed()
        lib = ctypes.CDLL(str(dylib))

        lib.native_audio_start.argtypes = [
            ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.native_audio_start.restype = ctypes.c_void_p

        lib.native_audio_get_rms.argtypes = [ctypes.c_void_p]
        lib.native_audio_get_rms.restype = ctypes.c_float

        lib.native_audio_begin_stop.argtypes = [ctypes.c_void_p]
        lib.native_audio_begin_stop.restype = None

        lib.native_audio_finish_stop.argtypes = [ctypes.c_void_p]
        lib.native_audio_finish_stop.restype = None

        lib.native_audio_stop_queue.argtypes = [ctypes.c_void_p]
        lib.native_audio_stop_queue.restype = ctypes.c_int

        lib.native_audio_get_sample_count.argtypes = [ctypes.c_void_p]
        lib.native_audio_get_sample_count.restype = ctypes.c_size_t

        lib.native_audio_copy_samples.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.native_audio_copy_samples.restype = ctypes.c_size_t

        lib.native_audio_copy_tail_samples.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.native_audio_copy_tail_samples.restype = ctypes.c_size_t

        lib.native_audio_retain.argtypes = [ctypes.c_void_p]
        lib.native_audio_retain.restype = None

        lib.native_audio_release.argtypes = [ctypes.c_void_p]
        lib.native_audio_release.restype = None

        lib.native_audio_get_default_input_device_name.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.native_audio_get_default_input_device_name.restype = ctypes.c_int

        _lib = lib
        return lib


def get_default_input_device_name() -> str:
    """直接经 CoreAudio HAL 查询当前系统默认输入设备名称（自动感知热插拔）。"""
    try:
        lib = _load_lib()
        buf = ctypes.create_string_buffer(256)
        rc = lib.native_audio_get_default_input_device_name(buf, len(buf))
        if rc == 0:
            name = buf.value.decode("utf-8", errors="replace").strip()
            if name:
                return name
    except Exception:
        pass
    return "unknown"


class NativeAudioCapture:
    """单次录音会话封装，支持无锁 RMS 轮询与超时隔离的安全停流。"""

    def __init__(self, samplerate: int = 16000, max_seconds: int = 60) -> None:
        self._lib = _load_lib()
        self._samplerate = int(samplerate)
        self._max_seconds = min(600, max(5, int(max_seconds)))
        self._state_lock = threading.Lock()
        self._handle: int | None = None
        self._stopped = False

    def __del__(self) -> None:
        try:
            self.abort_async()
        except Exception:
            pass

    def start(self) -> None:
        with self._state_lock:
            if self._handle is not None and not self._stopped:
                raise NativeAudioError("NativeAudioCapture 已经处于运行状态，禁止重复启动")

        err = ctypes.c_int(0)
        handle = self._lib.native_audio_start(
            float(self._samplerate),
            int(self._max_seconds),
            ctypes.byref(err),
        )
        if not handle:
            raise NativeAudioError(f"AudioQueue 启动失败 (OSStatus={err.value})")

        need_discard = False
        with self._state_lock:
            if self._handle is not None and not self._stopped:
                need_discard = True
            else:
                self._handle = int(handle)
                self._stopped = False

        if need_discard:
            self._lib.native_audio_finish_stop(int(handle))
            self._lib.native_audio_stop_queue(int(handle))
            self._lib.native_audio_release(int(handle))
            raise NativeAudioError("NativeAudioCapture 并发重复启动，已安全回滚")

    def get_rms(self) -> float:
        """无锁读取最新一帧音频的 RMS，供 20Hz HUD 主线程安全轮询。"""
        with self._state_lock:
            handle = self._handle
            if handle is None or self._stopped:
                return 0.0
            self._lib.native_audio_retain(handle)
        try:
            return float(self._lib.native_audio_get_rms(handle))
        finally:
            self._lib.native_audio_release(handle)

    def get_sample_count(self) -> int:
        """录音进行中无阻塞读取当前已采集的 float32 样本总数，绝不中断 AudioQueue。"""
        with self._state_lock:
            handle = self._handle
            if handle is None or self._stopped:
                return 0
            self._lib.native_audio_retain(handle)
        try:
            return int(self._lib.native_audio_get_sample_count(handle))
        finally:
            self._lib.native_audio_release(handle)

    def peek_samples(self, max_tail_samples: int | None = None) -> np.ndarray:
        """录音进行中无阻塞拷贝当前已采集音频（或末尾 max_tail_samples 个样本），供实时流式转写每 450ms 拉取。"""
        with self._state_lock:
            handle = self._handle
            if handle is None or self._stopped:
                return np.empty(0, dtype=np.float32)
            self._lib.native_audio_retain(handle)
        try:
            count = int(self._lib.native_audio_get_sample_count(handle))
            if count <= 0:
                return np.empty(0, dtype=np.float32)

            if max_tail_samples is not None:
                req = int(max_tail_samples)
                if req <= 0:
                    return np.empty(0, dtype=np.float32)
                cap = min(count + 2048, req)
                arr = np.empty(cap, dtype=np.float32)
                ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                copied = int(self._lib.native_audio_copy_tail_samples(handle, ptr, cap))
                return arr[:copied] if copied < cap else arr

            cap = count + 2048
            arr = np.empty(cap, dtype=np.float32)
            ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            copied = int(self._lib.native_audio_copy_samples(handle, ptr, cap))
            return arr[:copied] if copied < cap else arr
        finally:
            self._lib.native_audio_release(handle)

    def _copy_audio_locked_handle(self, handle: int) -> np.ndarray:
        count = int(self._lib.native_audio_copy_samples(handle, None, 0))
        if count <= 0:
            return np.empty(0, dtype=np.float32)
        arr = np.empty(count, dtype=np.float32)
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        copied = int(self._lib.native_audio_copy_samples(handle, ptr, count))
        return arr[:copied] if copied < count else arr

    def stop_and_read(self, timeout: float = 2.5) -> tuple[np.ndarray, bool, int]:
        """停止采集并返回 (audio_float32, timed_out, os_status)。

        1. 先调用 begin_stop 禁止继续入队新缓冲，同时允许 AudioQueueStop 冲刷出最后一个尾音块；
        2. 把 AudioQueueStop/Dispose 放到短命线程内限时等待；
        3. 等待返回（或超时）后立即调用 finish_stop 封闭缓冲并安全拷出音频；
        4. 通过 C 侧引用计数保证即使超时线程未退出也绝不发生 UAF 或内存泄漏。
        """
        with self._state_lock:
            handle = self._handle
            if handle is None or self._stopped:
                return np.empty(0, dtype=np.float32), False, 0
            self._stopped = True
            self._handle = None

        self._lib.native_audio_begin_stop(handle)
        self._lib.native_audio_retain(handle)
        status_box = [0]

        def _stop_worker() -> None:
            try:
                status_box[0] = int(self._lib.native_audio_stop_queue(handle))
            finally:
                self._lib.native_audio_release(handle)

        t = threading.Thread(target=_stop_worker, name="native-audio-stop", daemon=True)
        try:
            t.start()
        except Exception:
            self._lib.native_audio_release(handle)
            self._lib.native_audio_finish_stop(handle)
            try:
                status_box[0] = int(self._lib.native_audio_stop_queue(handle))
                audio = self._copy_audio_locked_handle(handle)
            finally:
                self._lib.native_audio_release(handle)
            return audio, False, status_box[0]

        t.join(timeout=max(0.2, float(timeout)))
        timed_out = t.is_alive()
        # 无论正常完成还是超时，此刻彻底封闭音频缓冲写入，再安全拷贝已采样本
        self._lib.native_audio_finish_stop(handle)

        try:
            audio = self._copy_audio_locked_handle(handle)
        finally:
            self._lib.native_audio_release(handle)

        return audio, timed_out, status_box[0]

    def abort_async(self) -> None:
        """非阻塞快速停止并丢弃录音，用于异常清理、GC 兜底或进程退出。"""
        with self._state_lock:
            handle = self._handle
            if handle is None or self._stopped:
                return
            self._stopped = True
            self._handle = None

        self._lib.native_audio_finish_stop(handle)

        def _worker() -> None:
            try:
                self._lib.native_audio_stop_queue(handle)
            finally:
                self._lib.native_audio_release(handle)

        t = threading.Thread(target=_worker, name="native-audio-abort", daemon=True)
        try:
            t.start()
        except Exception:
            try:
                self._lib.native_audio_stop_queue(handle)
            finally:
                self._lib.native_audio_release(handle)
