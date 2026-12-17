#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
千问语音输入 (QwenVoiceInput) — 豆包风实时流式悬浮胶囊、智能双段式原地更正与跨芯守护主程序

核心能力：
1. 全面接入 runtime_paths（无硬编码宿主机路径，兼容独立 .app 打包态与开发态）；
2. 单实例二次唤起：双击 .app 时若后台守护进程已在运行，经 ipc_command.json + SIGUSR1 立即唤起设置中心；
3. 优雅权限引导：缺少辅助功能/输入监控时不崩溃退出循环，自动弹出"状态与权限"页并每 1.5s 静默探测热挂载；
4. 边说边实时流式展示文字 + 豆包式双段上屏（GUI 先上屏初稿再原地无感替换为自检终稿，终端自检完一次上屏）；
5. 内置 --ui-screenshot-tour <dir> 真实 AppKit 渲染截图验收模式。
"""
from __future__ import annotations

import argparse
import collections
import fcntl
import json
import math
import os
import queue
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import AppKit
import Foundation
import numpy as np
import Quartz
from PyObjCTools import AppHelper

import runtime_paths
from asr_pipeline import ASRPipeline, DEFAULT_CONFIG, parse_vocab_text
from context_provider import capture_frontmost_ui_context
from native_audio import NativeAudioCapture, get_default_input_device_name
from personal_learning import PersonalLearningStore, capture_focused_ax_element_and_value
from settings_window import (
    SettingsWindowController,
    check_microphone_permission,
    get_all_permissions_status,
    request_microphone_permission,
    set_launch_agent_enabled,
)
from text_injector import (
    SYNTHETIC_EVENT_TAG,
    can_ax_atomic_replace_focused_element,
    copy_to_clipboard,
    is_terminal_or_non_replaceable_app,
    paste_text,
    replace_just_pasted_text,
    set_shutting_down as set_injector_shutting_down,
)
from ui_hud import (
    MODIFIER_KEYCODES,
    VoiceInputUI,
    hotkey_label,
    language_badge_label,
    language_menu_label,
    normalize_hotkey_modifiers,
)

SR = 16000
DEFAULT_RIGHT_OPTION = 61
DEFAULT_MAX_REC_SECS = 60
DEFAULT_MIN_REC_SECS = 0.25
SILENCE_PEAK_THRESHOLD = 1e-5
TOGGLE_DEBOUNCE_SECS = 0.25
HISTORY_MAX_ENTRIES = 100
LOG_MAX_BYTES = 1024 * 1024  # 1 MB

LAUNCHD_LABEL = runtime_paths.LAUNCHD_LABEL

# 修饰键键码到 CGEventFlags 掩码的映射
_MODIFIER_FLAG_MAP: dict[int, int] = {
    61: Quartz.kCGEventFlagMaskAlternate,    # Right Option
    58: Quartz.kCGEventFlagMaskAlternate,    # Left Option
    54: Quartz.kCGEventFlagMaskCommand,      # Right Command
    55: Quartz.kCGEventFlagMaskCommand,      # Left Command
    62: Quartz.kCGEventFlagMaskControl,      # Right Control
    59: Quartz.kCGEventFlagMaskControl,      # Left Control
    60: Quartz.kCGEventFlagMaskShift,        # Right Shift
    56: Quartz.kCGEventFlagMaskShift,        # Left Shift
    63: Quartz.kCGEventFlagMaskSecondaryFn,  # Fn
    57: Quartz.kCGEventFlagMaskAlphaShift,   # Caps Lock
}

_EVENT_TAP_MASK = (
    Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged)
    | Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown)
    | Quartz.CGEventMaskBit(Quartz.kCGEventKeyUp)
    | Quartz.CGEventMaskBit(Quartz.kCGEventLeftMouseDown)
    | Quartz.CGEventMaskBit(Quartz.kCGEventRightMouseDown)
)


def _rotate_log(path: Path) -> None:
    try:
        if path.exists() and path.stat().st_size > LOG_MAX_BYTES:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            path.write_text("\n".join(lines[-200:]) + "\n", encoding="utf-8")
    except Exception:
        pass


_lock_fd: int | None = None


def _write_ipc_command(cmd: str) -> None:
    ipc_path = runtime_paths.get_ipc_command_file()
    payload = json.dumps({"cmd": cmd, "ts": round(time.time(), 3)}, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(prefix=".ipc.", suffix=".tmp", dir=str(ipc_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
        os.replace(tmp_name, ipc_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass


def _acquire_instance_lock_or_wake() -> None:
    """
    原子获取单实例锁；若已有守护进程持有锁，则写入 ipc_command.json 并向持锁 PID 发送 SIGUSR1
    唤起设置中心窗口，随后当前二次启动进程干净退出 0。
    """
    global _lock_fd
    lock_file = runtime_paths.get_lock_file()
    fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        existing_pid: int | None = None
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            raw = os.read(fd, 64).decode("utf-8", errors="ignore").strip()
            if raw.isdigit():
                existing_pid = int(raw)
        except Exception:
            pass
        os.close(fd)

        _write_ipc_command("open_settings")
        if existing_pid is not None and existing_pid > 1 and existing_pid != os.getpid():
            try:
                os.kill(existing_pid, signal.SIGUSR1)
                print(
                    f"检测到xsser输入法已在后台运行 (PID {existing_pid})，已唤起设置与词库中心。",
                    flush=True,
                )
            except ProcessLookupError:
                print("已写入设置中心唤起指令。", flush=True)
            except PermissionError:
                print(f"后台进程 (PID {existing_pid}) 权限受限，已通过 IPC 文件投递唤起指令。", flush=True)
        else:
            print("检测到后台守护进程正在运行，已投递打开设置中心指令。", flush=True)
        sys.exit(0)

    os.ftruncate(fd, 0)
    os.lseek(fd, 0, os.SEEK_SET)
    os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
    os.fsync(fd)
    _lock_fd = fd


def _release_instance_lock() -> None:
    global _lock_fd
    if _lock_fd is not None:
        try:
            fcntl.flock(_lock_fd, fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            os.close(_lock_fd)
        except Exception:
            pass
        _lock_fd = None


_beep_procs: list[subprocess.Popen] = []
_beep_lock = threading.Lock()


def beep(name: str) -> None:
    try:
        proc = subprocess.Popen(
            ["afplay", f"/System/Library/Sounds/{name}.aiff"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return
    with _beep_lock:
        _beep_procs[:] = [p for p in _beep_procs if p.poll() is None]
        _beep_procs.append(proc)


# ---- 全局运行时状态 ----

_recording = False
_rec_session_id = 0
_capture: NativeAudioCapture | None = None
_live_partial_thread: threading.Thread | None = None
_lock = threading.Lock()
_rec_start = 0.0
_rec_device_name = "unknown"
_rec_ui_context: tuple[str, str, str, str] | None = None

_sandbox_lock = threading.Lock()
_sandbox_recording = False
_sandbox_session_id = 0
_sandbox_capture: NativeAudioCapture | None = None

_worker_state: tuple[str, float] = ("", 0.0)
_stop_timeout_count = 0
_consecutive_stop_timeouts = 0
_auto_stop_last_ts = 0.0
AUDIO_STOP_TIMEOUT_SECS = 2.5
MAX_CONSECUTIVE_STOP_TIMEOUTS = 3
WORKER_STALL_WARN_SECS = 8.0
WORKER_STALL_RESTART_SECS = 15.0
TRANSCRIBE_WARN_SECS = 90.0

_tap_lock = threading.Lock()
_tap_ref = None
_tap_src = None
_tap_ready = False
_need_rebuild = False
_last_perm_probe_mono = 0.0
_last_user_edit_mono = 0.0
_pending_ipc_check = False
_workers_started = False
_model_loading_started = False

_config_write_lock = threading.Lock()
_history_lock = threading.Lock()
_cleanup_lock = threading.Lock()

_shutting_down = False
_model_ready = False
_cleaned_up = False
_exit_code = 0
_cmd_queue: queue.Queue[str | None] = queue.Queue()

_pipeline: ASRPipeline | None = None
_learning_store: PersonalLearningStore | None = None
_train_proc: subprocess.Popen | None = None
_train_lock = threading.Lock()
_last_auto_train_check_mono = 0.0
_ui: VoiceInputUI | None = None
_settings_ctrl: SettingsWindowController | None = None
_current_status = "loading"

# 运行时热加载配置镜像
_hotkey_keycode = DEFAULT_RIGHT_OPTION
_hotkey_modifiers = 0
_max_rec_secs = DEFAULT_MAX_REC_SECS
_min_rec_secs = DEFAULT_MIN_REC_SECS
_hold_tail_pad_secs = 0.10
_trigger_mode = "hold"
_delivery_mode = "after_check"
_language: str | None = None
_hud_enabled = True
_streaming_preview_enabled = True
_streaming_interval_secs = 0.45
_post_process_enabled = True
_screen_context_discovery_enabled = True
_dismiss_ime_with_esc = False
_personal_learning_enabled = True
_auto_train_idle_secs = 180.0
_auto_train_min_s1 = 20
_auto_train_min_s2 = 12

_toggle_key_down = False
_hotkey_phys_down = False
_hotkey_down_mono = 0.0
_hotkey_capture_active = False
_last_toggle_ts = 0.0
_phys_release_streak = 0
_stop_dispatched_session_id = 0
_paste_session_lock = threading.Lock()
_last_pasted_session_id = 0

_history: collections.deque[dict[str, Any]] = collections.deque(maxlen=HISTORY_MAX_ENTRIES)


def _get_frontmost_pid() -> int:
    try:
        fa = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        return int(fa.processIdentifier()) if fa is not None else -1
    except Exception:
        return -1


def _read_config_direct() -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    cfg_path = runtime_paths.get_config_path()
    if cfg_path.exists():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg.update(raw)
        except Exception:
            pass
    return cfg


def _update_config_file(updates: dict[str, Any]) -> dict[str, Any]:
    """原子更新用户配置目录中的 config.json 并立即触发运行时热同步。"""
    cfg_path = runtime_paths.get_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with _config_write_lock:
        cfg = _read_config_direct()
        cfg.update(updates)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".config.", suffix=".tmp", dir=str(cfg_path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(cfg, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, cfg_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    if _pipeline is not None:
        try:
            _pipeline.reload_if_changed(verbose=False)
        except Exception:
            pass
    _sync_runtime_config()
    return cfg


def _resolve_vocab_path() -> Path:
    cfg = _pipeline.get_config() if _pipeline is not None else _read_config_direct()
    vf = cfg.get("vocab_file")
    if vf:
        p = Path(vf)
        if p.is_absolute():
            return p
        cand = runtime_paths.get_user_data_dir() / p
        if cand.exists():
            return cand
    return runtime_paths.get_vocab_path()


def _load_history() -> None:
    hist_file = runtime_paths.get_history_path()
    if not hist_file.exists():
        return
    loaded: list[dict[str, Any]] = []
    try:
        for line in hist_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and obj.get("text"):
                    loaded.append(obj)
            except Exception:
                continue
    except Exception:
        return
    with _history_lock:
        _history.clear()
        for entry in loaded[-HISTORY_MAX_ENTRIES:]:
            _history.append(entry)


def _save_history_snapshot(snapshot: list[dict[str, Any]]) -> None:
    hist_file = runtime_paths.get_history_path()
    hist_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=".voice_hist.", suffix=".tmp", dir=str(hist_file.parent)
        )
        try:
            os.chmod(tmp_name, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                for item in snapshot[-HISTORY_MAX_ENTRIES:]:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                fh.flush()
            os.replace(tmp_name, hist_file)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except Exception as e:
        print(f"history save err: {e}", flush=True)


def _append_history(
    *,
    raw_text: str,
    draft_text: str,
    final_text: str,
    asr_time: float,
    llm_time: float,
    guard_status: str,
    corrected: bool,
) -> None:
    entry = {
        "ts": round(time.time(), 3),
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "text": final_text,
        "draft": draft_text,
        "raw": raw_text,
        "corrected": bool(corrected),
        "asr_time": round(asr_time, 3),
        "llm_time": round(llm_time, 3),
        "guard": guard_status,
    }
    with _history_lock:
        _history.append(entry)
        snapshot = list(_history)
    _save_history_snapshot(snapshot)
    if _settings_ctrl is not None:
        AppHelper.callAfter(_settings_ctrl.refresh_all)


def _clear_history() -> None:
    with _history_lock:
        _history.clear()
    _save_history_snapshot([])


def _get_recent_history(limit: int = 50) -> list[dict[str, Any]]:
    with _history_lock:
        return list(reversed(list(_history)[-limit:]))


def _sync_runtime_config() -> None:
    """从 ASRPipeline 或 config.json 同步运行时参数，避免高频回调内做磁盘 I/O。"""
    global _hotkey_keycode, _hotkey_modifiers, _max_rec_secs, _min_rec_secs, _hold_tail_pad_secs, _trigger_mode
    global _delivery_mode, _language, _hud_enabled, _streaming_preview_enabled, _streaming_interval_secs
    global _post_process_enabled, _screen_context_discovery_enabled, _dismiss_ime_with_esc
    global _personal_learning_enabled, _auto_train_idle_secs, _auto_train_min_s1, _auto_train_min_s2

    cfg = _pipeline.get_config() if _pipeline is not None else _read_config_direct()
    try:
        _hotkey_keycode = int(cfg.get("hotkey_keycode", DEFAULT_RIGHT_OPTION))
    except (TypeError, ValueError):
        _hotkey_keycode = DEFAULT_RIGHT_OPTION
    try:
        raw_mods = int(cfg.get("hotkey_modifiers", 0))
        _hotkey_modifiers = 0 if _hotkey_keycode in MODIFIER_KEYCODES else normalize_hotkey_modifiers(raw_mods)
    except (TypeError, ValueError):
        _hotkey_modifiers = 0
    try:
        _max_rec_secs = min(600, max(5, int(cfg.get("max_rec_secs", DEFAULT_MAX_REC_SECS))))
    except (TypeError, ValueError):
        _max_rec_secs = DEFAULT_MAX_REC_SECS
    try:
        _min_rec_secs = max(0.05, float(cfg.get("min_rec_secs", DEFAULT_MIN_REC_SECS)))
    except (TypeError, ValueError):
        _min_rec_secs = DEFAULT_MIN_REC_SECS
    try:
        _hold_tail_pad_secs = min(0.35, max(0.0, float(cfg.get("hold_tail_pad_secs", 0.10))))
    except (TypeError, ValueError):
        _hold_tail_pad_secs = 0.10

    mode_val = str(cfg.get("trigger_mode", "hold")).strip().lower()
    _trigger_mode = "toggle" if mode_val == "toggle" else "hold"

    deliv_val = str(cfg.get("delivery_mode", "after_check")).strip().lower()
    _delivery_mode = "smart_two_phase" if deliv_val == "smart_two_phase" else "after_check"

    raw_lang = cfg.get("language")
    _language = str(raw_lang).strip().lower() if raw_lang else None

    _hud_enabled = bool(cfg.get("hud_enabled", True))
    _streaming_preview_enabled = bool(cfg.get("streaming_preview_enabled", True))
    try:
        _streaming_interval_secs = min(1.5, max(0.20, float(cfg.get("streaming_interval_secs", 0.45))))
    except (TypeError, ValueError):
        _streaming_interval_secs = 0.45

    _post_process_enabled = bool(cfg.get("post_process_enabled", True))
    _screen_context_discovery_enabled = bool(cfg.get("screen_context_discovery_enabled", True))
    _dismiss_ime_with_esc = bool(cfg.get("dismiss_ime_with_esc", False))
    _personal_learning_enabled = bool(cfg.get("personal_learning_enabled", True))
    try:
        _auto_train_idle_secs = max(30.0, float(cfg.get("auto_train_idle_secs", 180)))
    except (TypeError, ValueError):
        _auto_train_idle_secs = 180.0
    try:
        _auto_train_min_s1 = max(3, int(cfg.get("auto_train_min_stage1_samples", 20)))
    except (TypeError, ValueError):
        _auto_train_min_s1 = 20
    try:
        _auto_train_min_s2 = max(3, int(cfg.get("auto_train_min_stage2_samples", 12)))
    except (TypeError, ValueError):
        _auto_train_min_s2 = 12
    if _ui is not None:
        _ui.set_hud_enabled(_hud_enabled)


def _poll_hold_key_physical_release() -> None:
    """
    20Hz 硬件级 HID 松键兜底检测：
    在按住说话 (hold) 模式下，若因终端焦点切换、GPU 峰值或 EventTap 瞬时恢复导致松开 Option 的
    FlagsChanged/KeyUp 事件丢失，连续 2 次探测到物理按键已松开即自动结束录音并触发 AI 识别上屏，
    彻底消除松开按键后仍需按回车或二次按键的问题。
    """
    global _phys_release_streak, _stop_dispatched_session_id, _hotkey_phys_down
    if not _recording or _shutting_down or _trigger_mode != "hold" or _hotkey_keycode == 57:
        _phys_release_streak = 0
        return
    with _lock:
        if not _recording:
            _phys_release_streak = 0
            return
        sid = _rec_session_id
        rec_age = time.monotonic() - _rec_start
    if rec_age < 0.18 or _stop_dispatched_session_id == sid:
        return
    try:
        key_down = bool(
            Quartz.CGEventSourceKeyState(
                Quartz.kCGEventSourceStateHIDSystemState, int(_hotkey_keycode)
            )
        )
        if key_down and _hotkey_modifiers == 0 and _hotkey_keycode in _MODIFIER_FLAG_MAP:
            hid_flags = int(
                Quartz.CGEventSourceFlagsState(Quartz.kCGEventSourceStateHIDSystemState)
            )
            if not bool(hid_flags & int(_MODIFIER_FLAG_MAP[_hotkey_keycode])):
                key_down = False
        if not key_down:
            _phys_release_streak += 1
            if _phys_release_streak >= 2 and _stop_dispatched_session_id != sid:
                _stop_dispatched_session_id = sid
                _hotkey_phys_down = False
                _phys_release_streak = 0
                print("检测到触发键已物理松开 (HID 兜底)，自动结束录音并启动 AI 识别 ...", flush=True)
                _cmd_queue.put("stop")
        else:
            _phys_release_streak = 0
    except Exception:
        pass


def _paste_once_for_session(session_id: int, text: str, *, is_terminal: bool) -> bool:
    """单次录音会话严格幂等上屏锁：物理阻断同一段语音被任何异步路径重复粘贴两次。"""
    global _last_pasted_session_id
    with _paste_session_lock:
        if session_id <= _last_pasted_session_id:
            return False
        _last_pasted_session_id = session_id
    return paste_text(
        text,
        dismiss_ime=_dismiss_ime_with_esc,
        is_terminal=is_terminal,
    )


def _get_current_audio_rms() -> float:
    _poll_hold_key_physical_release()
    cap = _capture
    if not _recording or cap is None:
        return 0.0
    return cap.get_rms()


def _set_worker_op(op: str) -> None:
    global _worker_state
    _worker_state = (op, time.monotonic()) if op else ("", 0.0)


def _cmd_worker() -> None:
    while not _shutting_down:
        cmd = _cmd_queue.get()
        if cmd is None or _shutting_down:
            break
        _set_worker_op(cmd)
        try:
            if cmd == "start":
                start_recording()
            elif cmd == "stop":
                stop_and_transcribe()
            elif cmd == "cancel":
                cancel_recording(silent=False)
            elif cmd == "cancel_silent":
                cancel_recording(silent=True)
            elif cmd == "toggle":
                if _current_status in ("stopping", "checking", "transcribing"):
                    continue
                if _recording:
                    stop_and_transcribe()
                else:
                    start_recording()
        except Exception as e:
            print(f"cmd_worker err: {e}", flush=True)
            if not _recording and _current_status in ("recording", "stopping", "checking", "transcribing"):
                _set_ready_status(hide_hud=True)
        finally:
            _set_worker_op("")


def _spawn_personal_trainer(*, force: bool = False) -> bool:
    global _train_proc
    with _train_lock:
        if _train_proc is not None and _train_proc.poll() is None:
            return False
        cmd = [
            "nice",
            "-n",
            "10",
            sys.executable,
            str(runtime_paths.APP_CODE_DIR / "personal_trainer.py"),
            "--base-dir",
            str(runtime_paths.get_user_data_dir()),
            "--json",
        ]
        cmd.append("--force" if force else "--auto")
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            _train_proc = proc
        except Exception as e:
            print(f"启动个人模型微调子进程失败: {e}", flush=True)
            return False

    def _wait_and_report(p: subprocess.Popen, manual: bool) -> None:
        try:
            out, err = p.communicate()
            line = (out or "").strip().splitlines()[-1] if (out or "").strip() else ""
            if p.returncode == 0 and line:
                data = json.loads(line)
                if not data.get("skipped"):
                    s1_p = bool(data.get("stage1", {}).get("promoted"))
                    s2_p = bool(data.get("stage2", {}).get("promoted"))
                    print(
                        f"[个人自进化微调完成] 耗时={data.get('elapsed_sec')}s | "
                        f"Stage1晋升={s1_p} | Stage2晋升={s2_p}",
                        flush=True,
                    )
                    if _pipeline is not None:
                        _pipeline.reload_if_changed(verbose=True)
                    if manual and _ui is not None and not _hud_is_busy():
                        if s1_p or s2_p:
                            _ui.show_result("个人模型微调已通过门禁并热挂载生效", elapsed=None, duration=2.4)
                        else:
                            _ui.show_result("微调完成（门禁保持现役最优权重）", elapsed=None, duration=2.2)
                elif manual and _ui is not None and not _hud_is_busy():
                    _ui.show_warning("暂无新增改字习惯样本可供微调", duration=2.0)
            elif p.returncode != 0:
                print(f"个人模型微调子进程退出码={p.returncode}: {(err or '')[-300:]}", flush=True)
                if manual and _ui is not None and not _hud_is_busy():
                    _ui.show_warning("个人模型微调失败，请查看日志", duration=2.0)
        except Exception as exc:
            print(f"解析个人微调结果异常: {exc}", flush=True)

    threading.Thread(target=_wait_and_report, args=(proc, force), daemon=True).start()
    return True


def _watchdog() -> None:
    global _auto_stop_last_ts, _last_auto_train_check_mono
    last_warned_state: tuple[str, float] | None = None
    last_escalated_state: tuple[str, float] | None = None
    while not _shutting_down:
        time.sleep(1.0)
        if _shutting_down:
            break
        try:
            _sync_runtime_config()
        except Exception:
            pass
        now_mono = time.monotonic()

        if (
            _personal_learning_enabled
            and _learning_store is not None
            and _model_ready
            and not _hud_is_busy()
            and (now_mono - _last_auto_train_check_mono) >= 60.0
        ):
            _last_auto_train_check_mono = now_mono
            try:
                idle_secs = float(
                    Quartz.CGEventSourceSecondsSinceLastEventType(
                        Quartz.kCGEventSourceStateHIDSystemState,
                        Quartz.kCGAnyInputEventType,
                    )
                )
                if idle_secs >= _auto_train_idle_secs:
                    summ = _learning_store.get_summary()
                    if (
                        int(summ.get("pending_stage1_samples", 0)) >= _auto_train_min_s1
                        or int(summ.get("pending_stage2_samples", 0)) >= _auto_train_min_s2
                    ):
                        print(
                            f"检测到系统空闲 {idle_secs:.0f}s 且累积新习惯样本达标，启动后台静默微调 ...",
                            flush=True,
                        )
                        _spawn_personal_trainer(force=False)
            except Exception:
                pass

        need_auto_stop = False
        with _lock:
            if _recording and _rec_start > 0.0 and (now_mono - _rec_start) > _max_rec_secs:
                if (now_mono - _auto_stop_last_ts) >= 3.0:
                    _auto_stop_last_ts = now_mono
                    need_auto_stop = True
        if need_auto_stop:
            print(f"录音超过 {_max_rec_secs}s，自动停止", flush=True)
            _cmd_queue.put("stop")

        state = _worker_state
        op, since = state
        if op and since > 0.0:
            elapsed = now_mono - since
            if op in ("start", "stop", "toggle"):
                if elapsed > WORKER_STALL_WARN_SECS and last_warned_state != state:
                    last_warned_state = state
                    print(
                        f"工作线程执行 {op} 已持续 {elapsed:.1f}s "
                        f"(status={_current_status}, recording={_recording})，疑似底层阻塞",
                        flush=True,
                    )
                    if _ui is not None:
                        _ui.show_warning("音频响应异常，正在尝试恢复...")
                if elapsed > WORKER_STALL_RESTART_SECS and last_escalated_state != state:
                    last_escalated_state = state
                    if _is_launchd_managed():
                        print(
                            f"工作线程执行 {op} 卡死超过 {WORKER_STALL_RESTART_SECS:.0f}s，"
                            "主动退出交由 launchd KeepAlive 自动重启恢复",
                            flush=True,
                        )
                        os._exit(2)
                    else:
                        print(
                            f"工作线程执行 {op} 卡死超过 {WORKER_STALL_RESTART_SECS:.0f}s",
                            flush=True,
                        )
                        if _ui is not None:
                            _ui.show_warning("音频线程响应超时，请重启语音服务")
            elif op == "transcribing" and elapsed > TRANSCRIBE_WARN_SECS and last_warned_state != state:
                last_warned_state = state
                print(f"本地转写耗时已超过 {elapsed:.1f}s，请留意系统资源负载", flush=True)


def _destroy_tap(rl) -> None:
    global _tap_ref, _tap_src, _tap_ready
    with _tap_lock:
        old_src = _tap_src
        old_tap = _tap_ref
        _tap_src = None
        _tap_ref = None
        _tap_ready = False
    if old_src is not None:
        try:
            Quartz.CFRunLoopRemoveSource(rl, old_src, Quartz.kCFRunLoopCommonModes)
        except Exception:
            pass
    if old_tap is not None:
        try:
            Quartz.CGEventTapEnable(old_tap, False)
        except Exception:
            pass
        try:
            Quartz.CFMachPortInvalidate(old_tap)
        except Exception:
            pass


def _create_event_tap_locked_install(*, enable_now: bool) -> bool:
    """尝试在主线程创建并可选启用全局 CGEventTap。"""
    global _tap_ref, _tap_src, _tap_ready
    tap = Quartz.CGEventTapCreate(
        Quartz.kCGSessionEventTap,
        Quartz.kCGHeadInsertEventTap,
        Quartz.kCGEventTapOptionDefault,
        _EVENT_TAP_MASK,
        _tap_cb,
        None,
    )
    if not tap:
        return False
    src = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
    if enable_now:
        rl = Quartz.CFRunLoopGetMain()
        Quartz.CFRunLoopAddSource(rl, src, Quartz.kCFRunLoopCommonModes)
        Quartz.CGEventTapEnable(tap, True)
    else:
        Quartz.CGEventTapEnable(tap, False)
    with _tap_lock:
        _tap_ref = tap
        _tap_src = src
        _tap_ready = True
    return True


def _rebuild_tap() -> bool:
    print("正在重建 event tap ...", flush=True)
    rl = Quartz.CFRunLoopGetMain()
    _destroy_tap(rl)
    ok = _create_event_tap_locked_install(enable_now=True)
    if ok:
        print("event tap 重建成功", flush=True)
    else:
        print("重建 event tap 失败，等待系统权限恢复", flush=True)
    return ok


def _health_check() -> None:
    global _need_rebuild
    while not _shutting_down:
        time.sleep(3)
        if _shutting_down:
            break
        with _tap_lock:
            tap = _tap_ref
        if tap is None:
            continue
        try:
            if not Quartz.CGEventTapIsEnabled(tap):
                if not _model_ready:
                    continue
                print("event tap 被禁用，尝试重新激活 ...", flush=True)
                Quartz.CGEventTapEnable(tap, True)
                time.sleep(0.1)
                if not Quartz.CGEventTapIsEnabled(tap):
                    print("重激活失败，请求主线程重建 tap ...", flush=True)
                    _need_rebuild = True
                else:
                    print("event tap 重新激活成功", flush=True)
        except Exception as e:
            print(f"health_check err: {e}", flush=True)


def _set_ready_status(*, hide_hud: bool = False) -> None:
    global _current_status
    _current_status = "ready"
    if _ui is not None:
        if hide_hud:
            _ui.show_ready(hide_hud=True)
        else:
            _ui.set_status("ready")


def _live_partial_worker(
    session_id: int,
    cap: NativeAudioCapture,
    rec_start_mono: float,
    lang_label: str,
) -> None:
    """录音期间后台实时流式出字线程：每 streaming_interval_secs 拉取音频快照更新胶囊文字。"""
    last_samples_n = 0
    while not _shutting_down:
        time.sleep(_streaming_interval_secs)
        if _shutting_down or not _recording or _rec_session_id != session_id:
            break
        if _pipeline is None or not hasattr(cap, "peek_samples"):
            break
        if not hasattr(_pipeline, "transcribe_streaming_partial"):
            break
        try:
            cur_n = int(cap.get_sample_count()) if hasattr(cap, "get_sample_count") else -1
            if cur_n >= 0 and (cur_n < 4000 or (cur_n - last_samples_n) < 1600):
                continue
            samples = cap.peek_samples()
            if samples is None or len(samples) < 4000:
                continue
            if cur_n < 0 and (len(samples) - last_samples_n) < 1600:
                continue
            last_samples_n = len(samples)
            if float(np.max(np.abs(samples))) < SILENCE_PEAK_THRESHOLD:
                continue
            partial = _pipeline.transcribe_streaming_partial(samples, language=_language)
            if not _recording or _rec_session_id != session_id or _shutting_down:
                break
            if partial and partial.strip() and _ui is not None:
                elapsed = max(0.0, time.monotonic() - rec_start_mono)
                _ui.update_live_transcript(partial.strip(), elapsed, lang_label)
        except Exception as e:
            print(f"live partial err: {e}", flush=True)


def start_recording() -> None:
    global _recording, _rec_session_id, _capture, _live_partial_thread, _phys_release_streak
    global _rec_start, _rec_device_name, _rec_ui_context, _current_status, _auto_stop_last_ts
    if not _model_ready or _shutting_down:
        return
    with _lock:
        if _recording:
            return
        _rec_session_id += 1
        session_id = _rec_session_id
        _phys_release_streak = 0
        _rec_start = time.monotonic()
        _auto_stop_last_ts = 0.0
        _rec_device_name = "unknown"
        _rec_ui_context = None
        _recording = True

    lang_badge = language_badge_label(_language)
    _current_status = "recording"
    if _ui is not None:
        _ui.show_recording(
            trigger_mode=_trigger_mode,
            hotkey_keycode=_hotkey_keycode,
            lang_label=lang_badge,
        )

    try:
        cap = NativeAudioCapture(samplerate=SR, max_seconds=_max_rec_secs)
        cap.start()
    except Exception as e:
        print(f"音频设备不可用，跳过本次录音: {e}", flush=True)
        beep("Basso")
        with _lock:
            _recording = False
            _capture = None
        _set_ready_status(hide_hud=False)
        if _ui is not None:
            _ui.show_warning("音频设备不可用，请检查麦克风设置")
        return

    dev_name = get_default_input_device_name()
    ui_ctx = capture_frontmost_ui_context()
    with _lock:
        if not _recording or _rec_session_id != session_id:
            need_abort = True
        else:
            _capture = cap
            _rec_device_name = dev_name
            _rec_ui_context = ui_ctx
            need_abort = False
    if need_abort:
        cap.abort_async()
        return

    if _streaming_preview_enabled and _pipeline is not None:
        if hasattr(_pipeline, "reset_streaming_session"):
            try:
                _pipeline.reset_streaming_session()
            except Exception:
                pass
        t = threading.Thread(
            target=_live_partial_worker,
            args=(session_id, cap, _rec_start, lang_badge),
            name=f"qwen-live-partial-{session_id}",
            daemon=True,
        )
        _live_partial_thread = t
        t.start()

    beep("Tink")
    print(f"录音中 ... (模式={_trigger_mode} | 语种={lang_badge} | 设备={dev_name})", flush=True)


def cancel_recording(*, silent: bool = False) -> None:
    """立即中止当前录音并不执行上屏（用于 Esc 主动取消或修饰键组合快捷键防误触）。"""
    global _recording, _capture, _rec_ui_context
    with _lock:
        if not _recording:
            return
        _recording = False
        cap = _capture
        _capture = None
        _rec_ui_context = None
    if cap is not None:
        try:
            cap.abort_async()
        except Exception:
            pass
    if silent:
        _set_ready_status(hide_hud=True)
    else:
        _set_ready_status(hide_hud=False)
        if _ui is not None:
            _ui.show_warning("已取消本次录音", duration=1.1)
        print("已取消本次录音。", flush=True)


def stop_and_transcribe() -> None:
    global _recording, _capture, _rec_ui_context, _current_status
    global _stop_timeout_count, _consecutive_stop_timeouts

    if _trigger_mode == "hold" and _hold_tail_pad_secs > 0.0 and not _shutting_down:
        with _lock:
            should_pad = (
                _recording
                and _capture is not None
                and (time.monotonic() - _rec_start) >= _min_rec_secs
            )
        if should_pad:
            time.sleep(_hold_tail_pad_secs)

    with _lock:
        if not _recording:
            return
        _recording = False
        session_id = _rec_session_id
        cap = _capture
        _capture = None
        wall_dur = max(0.0, time.monotonic() - _rec_start)
        dev_name = _rec_device_name
        ui_ctx = _rec_ui_context
        _rec_ui_context = None

    _current_status = "stopping"
    audio = np.empty(0, dtype=np.float32)
    timed_out = False
    os_status = 0
    if cap is not None:
        try:
            audio, timed_out, os_status = cap.stop_and_read(timeout=AUDIO_STOP_TIMEOUT_SECS)
        except Exception as e:
            print(f"停止原生音频采集异常: {e}", flush=True)

    need_circuit_restart = False
    if timed_out:
        _stop_timeout_count += 1
        _consecutive_stop_timeouts += 1
        print(
            f"底层音频停止超时 (>{AUDIO_STOP_TIMEOUT_SECS:.1f}s)，"
            f"连续超时={_consecutive_stop_timeouts}/{MAX_CONSECUTIVE_STOP_TIMEOUTS}",
            flush=True,
        )
        if _consecutive_stop_timeouts >= MAX_CONSECUTIVE_STOP_TIMEOUTS:
            need_circuit_restart = True
    else:
        _consecutive_stop_timeouts = 0
        if os_status != 0:
            print(f"AudioQueue 停止返回非零状态码: OSStatus={os_status}", flush=True)

    if not timed_out and dev_name == "unknown":
        dev_name = get_default_input_device_name()

    hud_settled = False
    completed_result = None
    completed_corrected = False
    completed_hud_text: str | None = None
    try:
        if len(audio) == 0:
            if wall_dur < _min_rec_secs:
                print(f"（太短 {wall_dur:.2f}s < {_min_rec_secs:.2f}s，无帧，忽略）", flush=True)
                if _ui is not None:
                    hk = hotkey_label(_hotkey_keycode)
                    _ui.show_warning(f"按住{hk}说话再松开（菜单栏可切单击模式）")
                    hud_settled = True
            else:
                print(f"未采集到音频帧 (device={dev_name} | dur={wall_dur:.2f}s)", flush=True)
                if _ui is not None:
                    _ui.show_warning("未检测到声音，请检查系统设置 → 麦克风权限")
                    hud_settled = True
            return

        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        audio_secs = len(audio) / float(SR)
        peak = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
        rms = float(np.sqrt(np.mean(audio * audio))) if len(audio) > 0 else 0.0

        if audio_secs < _min_rec_secs:
            print(f"（太短 {audio_secs:.2f}s < {_min_rec_secs:.2f}s，忽略）", flush=True)
            if _ui is not None:
                hk = hotkey_label(_hotkey_keycode)
                _ui.show_warning(f"按住{hk}说话再松开（菜单栏可切单击模式）")
                hud_settled = True
            return

        print(
            f"音频采集: device={dev_name} | dur={audio_secs:.2f}s | peak={peak:.6f} | rms={rms:.6f}",
            flush=True,
        )

        if peak < SILENCE_PEAK_THRESHOLD:
            print(f"检测到全零静音 (device={dev_name})，跳过 ASR 推理", flush=True)
            if _ui is not None:
                _ui.show_warning("未检测到声音，请检查系统设置 → 麦克风权限")
                hud_settled = True
            return

        if _pipeline is None or _shutting_down:
            return

        _current_status = "transcribing"
        _set_worker_op("transcribing")

        app_name = ui_ctx[0] if ui_ctx and len(ui_ctx) > 0 else ""
        bundle_id = ui_ctx[1] if ui_ctx and len(ui_ctx) > 1 else ""
        win_title = ui_ctx[2] if ui_ctx and len(ui_ctx) > 2 else ""
        is_terminal = is_terminal_or_non_replaceable_app(bundle_id, app_name)

        has_two_phase = hasattr(_pipeline, "transcribe_draft") and hasattr(
            _pipeline, "self_check_and_correct"
        )

        foc_ax_el = None
        before_paste_val = None
        draft_text = ""

        if has_two_phase:
            try:
                draft = _pipeline.transcribe_draft(audio, ui_context=ui_ctx)
            except Exception as e:
                print(f"初稿转写失败: {e}", flush=True)
                beep("Basso")
                if _ui is not None:
                    _ui.show_warning(f"识别出错: {type(e).__name__}")
                    hud_settled = True
                return

            draft_text = (
                getattr(draft, "draft_text", "") or getattr(draft, "raw_text", "") or ""
            ).strip()
            if not draft_text:
                print("（没识别到内容）", flush=True)
                if _ui is not None:
                    _ui.show_warning("未识别到有效语音内容")
                    hud_settled = True
                return

            draft_pasted = False
            paste_done_mono = 0.0
            paste_front_pid = _get_frontmost_pid()

            if _post_process_enabled:
                _current_status = "checking"
                # 仅当用户显式开启双段式、非终端且当前焦点确认为支持零按键 AX 原子替换的原生输入框时才预贴初稿；
                # 其余所有终端（Terminal/Rex/Ghostty/iTerm2/Warp/IDE内置终端）与 Electron 应用一律自动 AI 识别完成后一次性精准上屏。
                allow_two_phase_here = (
                    _delivery_mode == "smart_two_phase"
                    and not is_terminal
                    and can_ax_atomic_replace_focused_element()
                )
                if allow_two_phase_here:
                    if _personal_learning_enabled and _learning_store is not None:
                        foc_ax_el, before_paste_val = capture_focused_ax_element_and_value()
                    draft_pasted = _paste_once_for_session(
                        session_id, draft_text, is_terminal=False
                    )
                    paste_done_mono = time.monotonic()

                if _ui is not None:
                    _ui.show_checking(draft_text)

                try:
                    res = _pipeline.self_check_and_correct(draft, enable_post_process=True)
                except Exception as e:
                    print(f"全文自检异常，保留初稿: {e}", flush=True)
                    from asr_pipeline import PipelineResult

                    res = PipelineResult(
                        raw_text=getattr(draft, "raw_text", draft_text),
                        final_text=draft_text,
                        language=getattr(draft, "language", "Unknown"),
                        asr_time=float(getattr(draft, "asr_time", 0.0)),
                        llm_time=0.0,
                        guard_status="fallback",
                        guard_reason=f"exception:{type(e).__name__}",
                        audio_duration=float(getattr(draft, "audio_duration", audio_secs)),
                    )

                final_text = (res.final_text or draft_text).strip()
                corrected = final_text != draft_text

                if draft_pasted:
                    if corrected:
                        user_interfered = (_last_user_edit_mono > paste_done_mono) or (
                            _get_frontmost_pid() != paste_front_pid
                        )
                        replaced = replace_just_pasted_text(
                            draft_text,
                            final_text,
                            user_interfered=user_interfered,
                            dismiss_ime=_dismiss_ime_with_esc,
                        )
                        if not replaced:
                            copy_to_clipboard(final_text)
                            completed_hud_text = f"更正稿已复制：{final_text}"
                            print(
                                f"检测到用户干预或无法原地替换，已复制更正稿: {final_text}",
                                flush=True,
                            )
                else:
                    if _personal_learning_enabled and _learning_store is not None:
                        foc_ax_el, before_paste_val = capture_focused_ax_element_and_value()
                    _paste_once_for_session(session_id, final_text, is_terminal=is_terminal)
            else:
                res = _pipeline.self_check_and_correct(draft, enable_post_process=False)
                final_text = (res.final_text or draft_text).strip()
                corrected = False
                if _personal_learning_enabled and _learning_store is not None:
                    foc_ax_el, before_paste_val = capture_focused_ax_element_and_value()
                _paste_once_for_session(session_id, final_text, is_terminal=is_terminal)
        else:
            if _ui is not None:
                _ui.show_transcribing(post_process_enabled=_post_process_enabled)
            try:
                res = _pipeline.transcribe(audio, ui_context=ui_ctx)
            except Exception as e:
                print(f"转写失败: {e}", flush=True)
                beep("Basso")
                if _ui is not None:
                    _ui.show_warning(f"识别出错: {type(e).__name__}")
                    hud_settled = True
                return
            if not res.final_text:
                print("（没识别到内容）", flush=True)
                if _ui is not None:
                    _ui.show_warning("未识别到有效语音内容")
                    hud_settled = True
                return
            draft_text = (res.raw_text or res.final_text).strip()
            final_text = res.final_text.strip()
            corrected = final_text != draft_text
            if _personal_learning_enabled and _learning_store is not None:
                foc_ax_el, before_paste_val = capture_focused_ax_element_and_value()
            _paste_once_for_session(session_id, final_text, is_terminal=is_terminal)

        _append_history(
            raw_text=res.raw_text,
            draft_text=draft_text,
            final_text=final_text,
            asr_time=res.asr_time,
            llm_time=res.llm_time,
            guard_status=res.guard_status,
            corrected=corrected,
        )
        print(
            f"[ASR {res.asr_time:.2f}s | LLM {res.llm_time:.2f}s | guard={res.guard_status} | "
            f"corrected={corrected}] {draft_text} -> {final_text}",
            flush=True,
        )
        beep("Pop")
        completed_result = res
        completed_corrected = corrected

        if _personal_learning_enabled and _learning_store is not None:
            _learning_store.register_dictation_and_observe(
                raw_text=res.raw_text,
                final_text=final_text,
                audio_samples=audio,
                app_name=app_name,
                window_title=win_title,
                before_paste_field=before_paste_val,
                focused_ax_element=foc_ax_el,
            )
    finally:
        if completed_result is not None:
            _set_ready_status(hide_hud=False)
            if _ui is not None:
                _ui.show_result(
                    completed_hud_text or completed_result.final_text,
                    elapsed=(completed_result.asr_time + completed_result.llm_time),
                    corrected=completed_corrected,
                    duration=2.4 if completed_corrected else 2.0,
                )
        else:
            _set_ready_status(hide_hud=not hud_settled)

        if need_circuit_restart and _is_launchd_managed():
            print(
                f"连续 {MAX_CONSECUTIVE_STOP_TIMEOUTS} 次底层音频停止超时，交由 launchd 重启恢复",
                flush=True,
            )
            if completed_result is not None:
                time.sleep(0.6)
            os._exit(3)


def _set_hotkey_capture_active(active: bool) -> None:
    global _hotkey_capture_active, _hotkey_phys_down, _toggle_key_down
    _hotkey_capture_active = bool(active)
    _hotkey_phys_down = False
    _toggle_key_down = False


def process_hotkey_event(
    type_: int,
    kc: int,
    flags: int,
    autorepeat: int = 0,
    *,
    now_mono: float | None = None,
) -> tuple[str | None, bool]:
    """
    核心双模式触发状态机：
    - 模式一 (`hold` 按住说话·松开结束)：按下选定按钮立即开始录音，松开按钮立即结束录音并识别上屏；
    - 模式二 (`toggle` 按一下开始·再按停止)：按一下选定按钮开始录音，再按一下同一按钮立即停止并识别上屏；
    同时完美支持单修饰键（Option/Command/Control/Shift/Fn/CapsLock）、任意单键/功能键（F1~F20 等）与组合键。
    返回 `(command, swallow_event)`。
    """
    global _hotkey_phys_down, _hotkey_down_mono, _toggle_key_down, _last_toggle_ts
    if _hotkey_capture_active:
        return None, False

    now = time.monotonic() if now_mono is None else float(now_mono)
    eff_mods = normalize_hotkey_modifiers(int(flags))
    is_single_mod = (_hotkey_modifiers == 0) and (_hotkey_keycode in _MODIFIER_FLAG_MAP)

    if is_single_mod:
        if type_ == Quartz.kCGEventFlagsChanged and kc == _hotkey_keycode:
            flag_mask = int(_MODIFIER_FLAG_MAP.get(kc, Quartz.kCGEventFlagMaskAlternate))
            pressed = bool(int(flags) & flag_mask)
            # 仅 Fn (63) 吞掉事件以避免弹出系统表情框；其余修饰键放行事件，确保日常组合快捷键不被破坏
            swallow = kc == 63

            if kc == 57:  # Caps Lock 物理翻转键
                if _trigger_mode == "toggle":
                    if _current_status in ("stopping", "checking", "transcribing"):
                        return None, False
                    if now - _last_toggle_ts >= TOGGLE_DEBOUNCE_SECS:
                        _last_toggle_ts = now
                        return "toggle", False
                    return None, False
                _hotkey_phys_down = pressed
                if pressed:
                    _hotkey_down_mono = now
                return ("start" if pressed else "stop"), False

            if _trigger_mode == "toggle":
                if pressed:
                    if not _hotkey_phys_down:
                        _hotkey_phys_down = True
                        _hotkey_down_mono = now
                        if _current_status in ("stopping", "checking", "transcribing"):
                            return None, swallow
                        if now - _last_toggle_ts >= TOGGLE_DEBOUNCE_SECS:
                            _last_toggle_ts = now
                            return "toggle", swallow
                else:
                    _hotkey_phys_down = False
                return None, swallow

            # hold 模式：按住说话，松开即结束识别
            if pressed:
                if not _hotkey_phys_down:
                    _hotkey_phys_down = True
                    _hotkey_down_mono = now
                    return "start", swallow
                return None, swallow
            was_down = _hotkey_phys_down
            _hotkey_phys_down = False
            if was_down or _recording:
                return "stop", swallow
            return None, swallow

        if type_ == Quartz.kCGEventKeyDown:
            if _recording and kc == 53 and eff_mods == 0:
                _hotkey_phys_down = False
                return "cancel", True
            # 若按住单修饰键后 <0.40s 内立即按下另一个普通键（例如按 Command+C），静默取消误触录音并放行组合键
            if _trigger_mode == "hold" and _hotkey_phys_down and _recording and (now - _hotkey_down_mono) < 0.40:
                _hotkey_phys_down = False
                return "cancel_silent", False
        return None, False

    # 非单修饰键：任意功能键（F1~F20）、普通键或修饰组合键（如 Option + Space）
    if type_ == Quartz.kCGEventKeyDown:
        if kc == _hotkey_keycode and eff_mods == _hotkey_modifiers:
            if autorepeat != 0:
                # 过滤长按自动重复事件，绝不重复触发同时吞掉避免输入框打出字符
                return None, True
            _hotkey_phys_down = True
            _hotkey_down_mono = now
            if _trigger_mode == "toggle":
                if _current_status in ("stopping", "checking", "transcribing"):
                    return None, True
                if now - _last_toggle_ts >= TOGGLE_DEBOUNCE_SECS:
                    _last_toggle_ts = now
                    return "toggle", True
                return None, True
            return "start", True

        if _recording and kc == 53 and eff_mods == 0 and not (_hotkey_keycode == 53 and _hotkey_modifiers == 0):
            _hotkey_phys_down = False
            return "cancel", True
        return None, False

    if type_ == Quartz.kCGEventKeyUp:
        if kc == _hotkey_keycode and (_hotkey_phys_down or (_trigger_mode == "hold" and _recording)):
            was_down = _hotkey_phys_down
            _hotkey_phys_down = False
            if _trigger_mode == "hold" and (was_down or _recording):
                return "stop", True
            return None, True
        return None, False

    if type_ == Quartz.kCGEventFlagsChanged:
        if _hotkey_modifiers != 0 and _hotkey_phys_down and (eff_mods & _hotkey_modifiers) != _hotkey_modifiers:
            _hotkey_phys_down = False
            if _trigger_mode == "hold":
                return "stop", False
    return None, False


def _tap_cb(proxy, type_, event, refcon):
    global _toggle_key_down, _hotkey_phys_down, _last_toggle_ts, _last_user_edit_mono, _stop_dispatched_session_id
    if type_ in (
        Quartz.kCGEventTapDisabledByTimeout,
        Quartz.kCGEventTapDisabledByUserInput,
    ):
        with _tap_lock:
            tap = _tap_ref
        if (
            type_ == Quartz.kCGEventTapDisabledByUserInput
            and tap is not None
            and Quartz.CGEventTapIsEnabled(tap)
        ):
            return event
        _toggle_key_down = False
        _hotkey_phys_down = False
        reason = "timeout" if type_ == Quartz.kCGEventTapDisabledByTimeout else "user/system"
        print(f"event tap 被暂停 ({reason})，正在重新激活 ...", flush=True)
        if tap is not None:
            Quartz.CGEventTapEnable(tap, True)
        if _recording:
            _stop_dispatched_session_id = _rec_session_id
            _cmd_queue.put("stop")
        return event

    # 忽略本应用注入器发送的合成按键事件（防止触发 user_interfered 误判）
    try:
        if Quartz.CGEventGetIntegerValueField(event, Quartz.kCGEventSourceUserData) == SYNTHETIC_EVENT_TAG:
            return event
    except Exception:
        pass

    if _model_ready and not _shutting_down:
        try:
            if type_ in (
                Quartz.kCGEventFlagsChanged,
                Quartz.kCGEventKeyDown,
                Quartz.kCGEventKeyUp,
            ):
                kc = int(Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode))
                flags = int(Quartz.CGEventGetFlags(event))
                autorep = (
                    int(Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventAutorepeat))
                    if type_ in (Quartz.kCGEventKeyDown, Quartz.kCGEventKeyUp)
                    else 0
                )
                cmd, swallow = process_hotkey_event(type_, kc, flags, autorep)
                if cmd is not None:
                    if cmd == "stop":
                        _stop_dispatched_session_id = _rec_session_id
                    _cmd_queue.put(cmd)
                if swallow:
                    return None
                if cmd is not None:
                    return event
        except Exception as e:
            print("tap err:", e, flush=True)

    # 监测非触发键的真实键盘按下与鼠标点击，用于判断双段式自检窗口期内用户是否已手动编辑干预
    if type_ in (
        Quartz.kCGEventKeyDown,
        Quartz.kCGEventLeftMouseDown,
        Quartz.kCGEventRightMouseDown,
    ):
        _last_user_edit_mono = time.monotonic()

    return event


def _handle_signal(signum, frame) -> None:
    global _shutting_down
    _shutting_down = True


def _handle_usr1(signum, frame) -> None:
    global _pending_ipc_check
    _pending_ipc_check = True


def _is_launchd_managed() -> bool:
    if os.environ.get("XPC_SERVICE_NAME") == LAUNCHD_LABEL:
        return True
    try:
        out = subprocess.check_output(
            ["launchctl", "print", f"gui/{os.getuid()}/{LAUNCHD_LABEL}"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        return bool(re.search(rf"^\s*pid\s*=\s*{os.getpid()}\b", out, re.MULTILINE))
    except Exception:
        return False


def _resolve_backend_label() -> str:
    cfg = _pipeline.get_config() if _pipeline is not None else _read_config_direct()
    backend = str(cfg.get("backend", "auto")).lower()
    if backend == "auto":
        hw = runtime_paths.detect_hardware_profile()
        backend = hw.recommended_backend
    if backend == "mlx":
        return "MLX GPU"
    return "ONNX+GGUF"


def _get_ui_state() -> dict[str, Any]:
    try:
        _sync_runtime_config()
    except Exception:
        pass
    vocab_count = 0
    try:
        if _pipeline is not None:
            vocab_count = len(_pipeline.get_vocab_terms())
        else:
            vp = _resolve_vocab_path()
            if vp.exists():
                vocab_count = len(parse_vocab_text(vp.read_text(encoding="utf-8", errors="replace")))
    except Exception:
        vocab_count = 0

    with _history_lock:
        hist_total = len(_history)
    return {
        "status": _current_status,
        "trigger_mode": _trigger_mode,
        "delivery_mode": _delivery_mode,
        "language": _language,
        "post_process_enabled": _post_process_enabled,
        "screen_context_discovery_enabled": _screen_context_discovery_enabled,
        "backend_label": _resolve_backend_label(),
        "hud_enabled": _hud_enabled,
        "vocab_count": vocab_count,
        "hotkey_keycode": _hotkey_keycode,
        "hotkey_modifiers": _hotkey_modifiers,
        "history": _get_recent_history(5),
        "history_total": hist_total,
        "model_ready": _model_ready,
    }


def _hud_is_busy() -> bool:
    return bool(_recording) or _current_status in ("recording", "stopping", "checking", "transcribing")


# ---- UI 与设置中心回调 ----


def _on_open_settings(initial_tab: int | None = None) -> None:
    if _settings_ctrl is not None:
        _settings_ctrl.show(initial_tab=initial_tab)


def _on_set_language(lang_code: str | None) -> None:
    try:
        _update_config_file({"language": lang_code})
        lbl = language_menu_label(lang_code)
        print(f"已切换识别语种: {lbl}", flush=True)
        if _ui is not None and not _hud_is_busy():
            _ui.show_result(f"识别语种：{lbl}", elapsed=None, duration=1.5)
        if _settings_ctrl is not None:
            _settings_ctrl.refresh_all()
    except Exception as e:
        print(f"切换识别语种失败: {e}", flush=True)


def _on_set_trigger_mode(mode: str) -> None:
    global _toggle_key_down, _hotkey_phys_down
    target = "toggle" if mode == "toggle" else "hold"
    _toggle_key_down = False
    _hotkey_phys_down = False
    was_busy = _hud_is_busy()
    if _recording:
        _cmd_queue.put("stop")
    try:
        _update_config_file({"trigger_mode": target})
        msg = "触发方式：按一下开始，再按停止" if target == "toggle" else "触发方式：按住说话，松开结束"
        print(msg, flush=True)
        if _ui is not None and not was_busy:
            _ui.show_result(msg, elapsed=None, duration=1.5)
        if _settings_ctrl is not None:
            _settings_ctrl.refresh_all()
    except Exception as e:
        print(f"切换触发模式失败: {e}", flush=True)


def _on_set_delivery_mode(mode: str) -> None:
    target = "after_check" if mode == "after_check" else "smart_two_phase"
    try:
        _update_config_file({"delivery_mode": target})
        msg = "上屏策略：自检完成后一次上屏" if target == "after_check" else "上屏策略：智能双段式"
        print(msg, flush=True)
        if _ui is not None and not _hud_is_busy():
            _ui.show_result(msg, elapsed=None, duration=1.6)
        if _settings_ctrl is not None:
            _settings_ctrl.refresh_all()
    except Exception as e:
        print(f"切换上屏策略失败: {e}", flush=True)


def _on_toggle_llm() -> None:
    new_val = not _post_process_enabled
    try:
        _update_config_file({"post_process_enabled": new_val})
        msg = "已开启全文纠错" if new_val else "已关闭全文纠错（仅转写）"
        print(msg, flush=True)
        if _ui is not None and not _hud_is_busy():
            _ui.show_result(msg, elapsed=None, duration=1.5)
        if _settings_ctrl is not None:
            _settings_ctrl.refresh_all()
    except Exception as e:
        print(f"切换全文自检失败: {e}", flush=True)


def _on_toggle_screen_context() -> None:
    new_val = not _screen_context_discovery_enabled
    try:
        _update_config_file({"screen_context_discovery_enabled": new_val})
        msg = "已开启屏幕上下文自动识词" if new_val else "已关闭屏幕上下文自动识词"
        print(msg, flush=True)
        if _ui is not None and not _hud_is_busy():
            _ui.show_result(msg, elapsed=None, duration=1.5)
        if _settings_ctrl is not None:
            _settings_ctrl.refresh_all()
    except Exception as e:
        print(f"切换屏幕上下文自动识词失败: {e}", flush=True)


def _on_open_vocab() -> None:
    _on_open_settings(initial_tab=2)


def _on_vocab_changed() -> None:
    if _pipeline is not None:
        try:
            _pipeline.reload_if_changed(verbose=True)
        except Exception:
            pass


def _on_copy_history(text: str) -> None:
    if not copy_to_clipboard(text):
        if _ui is not None and not _hud_is_busy():
            _ui.show_warning("复制到剪贴板失败")
        return
    if _ui is not None and not _hud_is_busy():
        preview = " ".join(text.splitlines()).strip()
        if len(preview) > 28:
            preview = preview[:27] + "…"
        _ui.show_result(f"已复制：{preview}", elapsed=None, duration=1.6)


def _on_open_log() -> None:
    log_out = runtime_paths.get_log_out_path()
    log_out.parent.mkdir(parents=True, exist_ok=True)
    if not log_out.exists():
        log_out.touch()
    subprocess.Popen(
        ["open", "-t", str(log_out)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _on_restart() -> None:
    print("菜单栏触发重启语音服务 ...", flush=True)
    if _is_launchd_managed():
        subprocess.Popen(
            ["launchctl", "kickstart", "-k", f"gui/{os.getuid()}/{LAUNCHD_LABEL}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    else:
        global _shutting_down
        _shutting_down = True


def _on_quit() -> None:
    global _shutting_down
    print("菜单栏触发退出语音服务 ...", flush=True)
    if _is_launchd_managed():
        subprocess.Popen(
            ["launchctl", "bootout", f"gui/{os.getuid()}/{LAUNCHD_LABEL}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    else:
        _shutting_down = True


def _on_sandbox_toggle() -> None:
    """设置中心内置实时语音测试沙盒（直接录音并展示实时初稿与自检终稿对比，不粘贴到外部应用）。"""
    global _sandbox_recording, _sandbox_session_id, _sandbox_capture
    if _settings_ctrl is None:
        return

    with _sandbox_lock:
        currently_rec = _sandbox_recording

    if not currently_rec:
        if not _model_ready or _pipeline is None:
            _settings_ctrl.update_sandbox_state(
                status_label="模型加载中",
                status_style="orange",
                button_title="开始测试录音",
                draft_text="请等待本地离线模型加载完成后测试。",
                final_text="",
                corrected=False,
            )
            return
        try:
            cap = NativeAudioCapture(samplerate=SR, max_seconds=30)
            cap.start()
        except Exception as e:
            _settings_ctrl.update_sandbox_state(
                status_label="录音失败",
                status_style="orange",
                button_title="开始测试录音",
                draft_text=f"麦克风不可用：{e}",
                final_text="",
                corrected=False,
            )
            return

        with _sandbox_lock:
            _sandbox_session_id += 1
            sid = _sandbox_session_id
            _sandbox_capture = cap
            _sandbox_recording = True

        _settings_ctrl.update_sandbox_state(
            status_label="录音中",
            status_style="red",
            button_title="停止并自检",
            draft_text="正在聆听...",
            final_text="",
            corrected=False,
        )

        if hasattr(_pipeline, "reset_streaming_session"):
            try:
                _pipeline.reset_streaming_session()
            except Exception:
                pass

        def _sb_stream() -> None:
            last_n = 0
            while not _shutting_down:
                time.sleep(_streaming_interval_secs)
                with _sandbox_lock:
                    if not _sandbox_recording or _sandbox_session_id != sid:
                        break
                if _pipeline is None or not hasattr(cap, "peek_samples") or not hasattr(_pipeline, "transcribe_streaming_partial"):
                    break
                try:
                    samples = cap.peek_samples()
                    if samples is None or len(samples) < 4000 or (len(samples) - last_n) < 1600:
                        continue
                    last_n = len(samples)
                    if float(np.max(np.abs(samples))) < SILENCE_PEAK_THRESHOLD:
                        continue
                    partial = _pipeline.transcribe_streaming_partial(samples, language=_language)
                    with _sandbox_lock:
                        still_on = _sandbox_recording and _sandbox_session_id == sid
                    if still_on and partial and partial.strip():
                        _settings_ctrl.update_sandbox_state(
                            status_label="录音中",
                            status_style="red",
                            button_title="停止并自检",
                            draft_text=partial.strip(),
                            corrected=False,
                        )
                except Exception:
                    pass

        threading.Thread(target=_sb_stream, name="qwen-sandbox-stream", daemon=True).start()
    else:
        with _sandbox_lock:
            _sandbox_recording = False
            cap = _sandbox_capture
            _sandbox_capture = None

        _settings_ctrl.update_sandbox_state(
            status_label="自检中",
            status_style="indigo",
            button_title="识别中...",
            corrected=False,
        )

        def _sb_finish() -> None:
            try:
                audio = np.empty(0, dtype=np.float32)
                if cap is not None:
                    audio, _to, _st = cap.stop_and_read(timeout=AUDIO_STOP_TIMEOUT_SECS)
                audio = np.asarray(audio, dtype=np.float32).reshape(-1)
                if len(audio) < int(SR * 0.2) or float(np.max(np.abs(audio))) < SILENCE_PEAK_THRESHOLD:
                    _settings_ctrl.update_sandbox_state(
                        status_label="未检测到声音",
                        status_style="orange",
                        button_title="开始测试录音",
                        draft_text="未检测到有效人声，请检查麦克风权限后重试。",
                        final_text="",
                        corrected=False,
                    )
                    return

                if _pipeline is None:
                    return
                if hasattr(_pipeline, "transcribe_draft") and hasattr(_pipeline, "self_check_and_correct"):
                    draft = _pipeline.transcribe_draft(audio)
                    d_txt = (getattr(draft, "draft_text", "") or getattr(draft, "raw_text", "")).strip()
                    _settings_ctrl.update_sandbox_state(
                        status_label="自检中",
                        status_style="indigo",
                        button_title="自检中...",
                        draft_text=d_txt,
                        corrected=False,
                    )
                    res = _pipeline.self_check_and_correct(draft, enable_post_process=_post_process_enabled)
                    f_txt = (res.final_text or d_txt).strip()
                else:
                    res = _pipeline.transcribe(audio, enable_post_process=_post_process_enabled)
                    d_txt = (res.raw_text or res.final_text).strip()
                    f_txt = (res.final_text or d_txt).strip()

                corr = bool(f_txt and d_txt and f_txt != d_txt)
                _settings_ctrl.update_sandbox_state(
                    status_label="已完成",
                    status_style="green",
                    button_title="开始测试录音",
                    draft_text=d_txt,
                    final_text=f_txt,
                    corrected=corr,
                )
            except Exception as e:
                _settings_ctrl.update_sandbox_state(
                    status_label="出错",
                    status_style="orange",
                    button_title="开始测试录音",
                    final_text=f"沙盒测试异常：{e}",
                    corrected=False,
                )

        threading.Thread(target=_sb_finish, name="qwen-sandbox-finish", daemon=True).start()


def _probe_microphone_startup(duration: float = 0.25) -> None:
    dev_name = get_default_input_device_name()
    cap: NativeAudioCapture | None = None
    try:
        cap = NativeAudioCapture(samplerate=SR, max_seconds=5)
        cap.start()
        time.sleep(duration)
        arr, _timed_out, _os_status = cap.stop_and_read(timeout=AUDIO_STOP_TIMEOUT_SECS)
        if len(arr) > 0:
            peak = float(np.max(np.abs(arr)))
            print(f"启动麦克风自检: device={dev_name} | peak={peak:.6f}", flush=True)
    except Exception as e:
        if cap is not None:
            cap.abort_async()
        print(f"启动麦克风自检异常 (device={dev_name}): {e}", flush=True)


def _start_background_workers_once() -> None:
    global _workers_started
    if _workers_started:
        return
    _workers_started = True
    threading.Thread(target=_cmd_worker, name="qwen-cmd-worker", daemon=True).start()
    threading.Thread(target=_watchdog, name="qwen-watchdog", daemon=True).start()
    threading.Thread(target=_health_check, name="qwen-health-check", daemon=True).start()


def _activate_after_model_load() -> None:
    global _model_ready, _current_status
    if _shutting_down:
        return
    with _tap_lock:
        tap = _tap_ref
        src = _tap_src
    if tap is not None and src is not None:
        rl = Quartz.CFRunLoopGetMain()
        Quartz.CFRunLoopAddSource(rl, src, Quartz.kCFRunLoopCommonModes)
        Quartz.CGEventTapEnable(tap, True)

    _model_ready = True
    _current_status = "ready"

    if _ui is not None:
        _ui.show_ready(hide_hud=True)
    if _settings_ctrl is not None:
        _settings_ctrl.refresh_all()

    _start_background_workers_once()

    hk = hotkey_label(_hotkey_keycode, _hotkey_modifiers)
    mode_hint = f"按一下 {hk} 开始录音，再按一下停止" if _trigger_mode == "toggle" else f"按住 {hk} 说话，松开结束识别"
    print(
        f"事件监听就绪 (PID {os.getpid()} | 模式={_trigger_mode} | 上屏={_delivery_mode} | "
        f"热键={hk} | 引擎={_resolve_backend_label()})。{mode_hint}。",
        flush=True,
    )


def _missing_required_model_keys() -> list[str]:
    """检测当前硬件后端必需的基础离线模型是否已在本地就绪；返回尚需下载的键值列表。"""
    cfg = _pipeline.get_config() if _pipeline is not None else _read_config_direct()
    backend = str(cfg.get("backend", "auto")).strip().lower()
    if backend == "auto":
        backend = runtime_paths.detect_hardware_profile().recommended_backend

    missing: list[str] = []
    if backend == "mlx":
        if (
            runtime_paths.find_bundled_or_cached_model(
                "mlx/Qwen3-ASR-1.7B-bf16", hf_repo_id="mlx-community/Qwen3-ASR-1.7B-bf16"
            )
            is None
        ):
            missing.append("mlx_asr")
        if bool(cfg.get("post_process_enabled", True)):
            llm_spec = str(cfg.get("post_process_model") or runtime_paths.DEFAULT_MLX_LLM_MODEL).strip()
            matched_key = "mlx_4b"
            matched_repo = runtime_paths.DEFAULT_MLX_LLM_MODEL
            matched_rel = runtime_paths.DEFAULT_MLX_LLM_REL_DIR
            for item_key, _lbl, repo_id, rel_dir in runtime_paths.SELECTABLE_MLX_LLM_MODELS:
                if llm_spec == repo_id or llm_spec == rel_dir or repo_id.split("/")[-1].lower() in llm_spec.lower():
                    matched_key, matched_repo, matched_rel = item_key, repo_id, rel_dir
                    break
            if runtime_paths.find_bundled_or_cached_model(matched_rel, hf_repo_id=matched_repo) is None:
                missing.append(matched_key)
    else:
        has_onnx = (
            runtime_paths.find_bundled_or_cached_model("onnx/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25")
            is not None
        )
        has_gguf = (
            not bool(cfg.get("post_process_enabled", True))
            or runtime_paths.find_bundled_or_cached_model(runtime_paths.DEFAULT_GGUF_LLM_MODEL) is not None
        )
        if not (has_onnx and has_gguf):
            missing.append("onnx_gguf")
    return missing


def _background_load_models() -> None:
    global _pipeline, _shutting_down, _exit_code, _current_status, _model_loading_started
    try:
        pipeline = ASRPipeline(runtime_paths.get_config_path())
        pipeline.load_and_warmup(warmup=True)
        _pipeline = pipeline
        _sync_runtime_config()
        if _shutting_down:
            return
        _probe_microphone_startup(duration=0.25)
        if _shutting_down:
            return
        AppHelper.callAfter(_activate_after_model_load)
    except Exception as e:
        print(f"模型加载失败: {e}", flush=True)
        _model_loading_started = False
        _current_status = "loading"
        if _ui is not None:
            _ui.show_warning(f"本地模型未就绪，请在设置中心下载模型 ({type(e).__name__})", duration=3.0)


def _kickoff_model_load_or_prompt(*, open_models_tab_if_missing: bool = False) -> None:
    """若本地基础模型已就绪则立即加载；若新电脑首次安装尚未下载模型，则打开模型与引擎页供用户一键点击高速下载。"""
    global _current_status
    if _shutting_down:
        return
    missing = _missing_required_model_keys()
    if missing:
        _current_status = "loading" if _tap_ready else "needs_permission"
        if _ui is not None:
            _ui.set_status(_current_status)
        if _settings_ctrl is not None:
            _settings_ctrl.refresh_all()
            if open_models_tab_if_missing:
                _settings_ctrl.show(initial_tab=3)
        return
    if _tap_ready and not _model_loading_started:
        _kickoff_model_load_once()


def _on_models_downloaded() -> None:
    """设置中心下载完任意模型后的回调：若此前等待基础模型则立即热加载上线；若已在运行则通知管线热切换。"""
    global _tap_ready
    if _pipeline is not None:
        try:
            _pipeline.reload_if_changed(verbose=True)
        except Exception:
            pass
    if not _tap_ready:
        _create_event_tap_locked_install(enable_now=False)
    if not _model_ready and not _missing_required_model_keys():
        if _tap_ready:
            _kickoff_model_load_once()
        else:
            # 即使辅助功能尚未勾选，也先在后台把刚下载好的模型预热进内存，用户勾选辅助功能瞬间 0 秒即用
            _kickoff_model_load_once()


def _kickoff_model_load_once() -> None:
    global _model_loading_started, _current_status
    if _model_loading_started or _shutting_down:
        return
    _model_loading_started = True
    _current_status = "loading"
    if _ui is not None:
        _ui.show_loading("正在加载本地语音模型...", show_hud=False)
    if _settings_ctrl is not None:
        _settings_ctrl.refresh_all()
    threading.Thread(target=_background_load_models, name="qwen-model-loader", daemon=True).start()


def _consume_ipc_command_if_present() -> None:
    ipc_path = runtime_paths.get_ipc_command_file()
    if not ipc_path.exists():
        return
    try:
        raw = ipc_path.read_text(encoding="utf-8", errors="replace").strip()
        ipc_path.unlink(missing_ok=True)
        if not raw:
            return
        data = json.loads(raw)
        cmd = str(data.get("cmd", "")).strip()
        if cmd == "open_settings":
            _on_open_settings()
    except Exception as e:
        print(f"处理 IPC 指令失败: {e}", flush=True)


def _on_main_tick() -> None:
    """主线程 4Hz 定时检查：退出信号、HID 松键兜底、二次唤起 IPC、缺失权限自动恢复探测与 event tap 重建。"""
    global _need_rebuild, _pending_ipc_check, _last_perm_probe_mono
    if _shutting_down:
        if _ui is not None:
            _ui.stop()
        return

    _poll_hold_key_physical_release()

    if _pending_ipc_check or runtime_paths.get_ipc_command_file().exists():
        _pending_ipc_check = False
        _consume_ipc_command_if_present()

    if not _tap_ready:
        now_m = time.monotonic()
        if (now_m - _last_perm_probe_mono) >= 1.2:
            _last_perm_probe_mono = now_m
            if _create_event_tap_locked_install(enable_now=_model_ready):
                print("检测到系统辅助功能权限已就绪，自动热挂载全局快捷键！", flush=True)
                if _settings_ctrl is not None:
                    _settings_ctrl.refresh_all()
                if not _model_loading_started:
                    _kickoff_model_load_or_prompt(open_models_tab_if_missing=True)
                elif _model_ready:
                    _activate_after_model_load()
    elif _need_rebuild:
        _need_rebuild = False
        _rebuild_tap()


def _cleanup() -> None:
    global _cleaned_up, _shutting_down, _model_ready, _recording, _capture, _sandbox_capture
    with _cleanup_lock:
        if _cleaned_up:
            return
        _cleaned_up = True

    _shutting_down = True
    set_injector_shutting_down(True)
    _model_ready = False
    _cmd_queue.put(None)

    with _lock:
        _recording = False
        cap = _capture
        _capture = None
    if cap is not None:
        cap.abort_async()

    with _sandbox_lock:
        sb_cap = _sandbox_capture
        _sandbox_capture = None
    if sb_cap is not None:
        sb_cap.abort_async()

    if _pipeline is not None and hasattr(_pipeline, "close"):
        try:
            _pipeline.close()
        except Exception:
            pass

    _destroy_tap(Quartz.CFRunLoopGetMain())
    _release_instance_lock()
    print(f"资源已回收并安全退出 (PID {os.getpid()} | exit_code={_exit_code})", flush=True)


# ---- 真实 AppKit 视觉验收截图模式 ----


def _pump_runloop(seconds: float) -> None:
    end = time.time() + seconds
    while time.time() < end:
        Foundation.NSRunLoop.mainRunLoop().runUntilDate_(
            Foundation.NSDate.dateWithTimeIntervalSinceNow_(0.03)
        )


def _capture_window_png(win_num: int, out_path: Path) -> bool:
    if win_num <= 0:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["screencapture", "-x", "-o", "-l", str(win_num), str(out_path)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    return res.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 1024


def _run_ui_screenshot_tour(output_dir: str) -> int:
    """
    真实启动 AppKit 渲染全套悬浮胶囊状态与原生设置中心各标签页，
    通过 screencapture -x -o -l <windowNumber> 导出高清 PNG 并校验 HUD 零焦点抢占。
    """
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime_paths.ensure_user_data_initialized()

    ws = AppKit.NSWorkspace.sharedWorkspace()
    before_app = ws.frontmostApplication()
    before_pid = before_app.processIdentifier() if before_app else -1

    demo_history = [
        {
            "time": "2026-12-15 20:38:12",
            "draft": "帮我看一下迪米特的美西套餐延迟怎么样",
            "text": "帮我看一下 DMIT 的美西套餐延迟怎么样",
            "corrected": True,
            "asr_time": 0.24,
            "llm_time": 0.42,
        },
        {
            "time": "2026-12-15 20:35:04",
            "draft": "也就是Mac任何模那个芯片的，比如说ARM或者说Intel都可以，然后自动帮我安，就是这个功，打包的这个功能放到别的电脑上自动安装",
            "text": "也就是 Mac 任何芯片的，比如说 ARM 或者 Intel 都可以，然后把打包的这个功能放到别的电脑上自动安装",
            "corrected": True,
            "asr_time": 0.31,
            "llm_time": 0.56,
        },
        {
            "time": "2026-12-15 20:29:47",
            "draft": "重启一下本地语音输入服务并检查日志",
            "text": "重启一下本地语音输入服务并检查日志",
            "corrected": False,
            "asr_time": 0.19,
            "llm_time": 0.0,
        },
    ]

    demo_cfg = _read_config_direct()
    vocab_count = len(parse_vocab_text(runtime_paths.get_vocab_path().read_text(encoding="utf-8", errors="replace"))) if runtime_paths.get_vocab_path().exists() else 91
    demo_state = {
        "status": "ready",
        "trigger_mode": demo_cfg.get("trigger_mode", "hold"),
        "delivery_mode": demo_cfg.get("delivery_mode", "smart_two_phase"),
        "language": demo_cfg.get("language"),
        "post_process_enabled": True,
        "screen_context_discovery_enabled": True,
        "backend_label": _resolve_backend_label(),
        "vocab_count": vocab_count,
        "history": demo_history,
        "history_total": 128,
        "model_ready": True,
    }

    ui = VoiceInputUI(
        get_state=lambda: demo_state,
        hud_enabled=True,
        create_status_bar=True,
    )

    results: list[tuple[str, bool, str]] = []
    settings_ctrl: SettingsWindowController | None = None

    try:
        # 1. 实时流式录音胶囊（含 10 柱活跃声波 + 00:08 秒表 + 中英混输徽标 + 实时多行文字）
        ui.show_recording("hold", 61, "中英混输")
        ui.update_live_transcript(
            "帮我看一下 DMIT 的美西 CN2 线路延迟，顺便把打包好的跨芯片 macOS 安装包放到桌面测试",
            8.0,
            "中英混输",
        )
        ui.update_audio_rms(0.088)
        _pump_runloop(0.32)
        ui._meter.setDirectLevels_([0.28, 0.56, 0.80, 0.96, 0.84, 1.0, 0.74, 0.60, 0.44, 0.26])
        ui._meter.displayIfNeeded()
        fa = ws.frontmostApplication()
        no_steal_1 = (
            (fa.processIdentifier() if fa else -1) == before_pid
            and not ui._panel.isKeyWindow()
            and not ui._app.isActive()
        )
        p1 = out_dir / "01_hud_streaming.png"
        ok1 = _capture_window_png(ui.panel_window_number(), p1) and no_steal_1
        results.append(("01_hud_streaming", ok1, f"path={p1} no_focus_steal={no_steal_1}"))

        # 2. 全文自检态胶囊（蓝紫脉冲点 + 初稿文字 + 自检中徽标）
        ui.show_checking(
            "也就是 Mac 任何模那个芯片的，自动帮我安，就是这个功，打包的这个功能放到别的电脑上"
        )
        _pump_runloop(0.28)
        fa = ws.frontmostApplication()
        no_steal_2 = (
            (fa.processIdentifier() if fa else -1) == before_pid
            and not ui._panel.isKeyWindow()
            and not ui._app.isActive()
        )
        p2 = out_dir / "02_hud_checking.png"
        ok2 = _capture_window_png(ui.panel_window_number(), p2) and no_steal_2
        results.append(("02_hud_checking", ok2, f"path={p2} no_focus_steal={no_steal_2}"))

        # 3. 完成/已自动更正态胶囊（绿勾 + 终稿文字 + 已自动更正青绿徽标 + 耗时）
        ui.show_result(
            "也就是 Mac 任何芯片的，把打包的这个功能放到别的电脑上自动安装",
            elapsed=0.68,
            corrected=True,
            duration=10.0,
        )
        _pump_runloop(0.28)
        fa = ws.frontmostApplication()
        no_steal_3 = (
            (fa.processIdentifier() if fa else -1) == before_pid
            and not ui._panel.isKeyWindow()
            and not ui._app.isActive()
        )
        p3 = out_dir / "03_hud_corrected.png"
        ok3 = _capture_window_png(ui.panel_window_number(), p3) and no_steal_3
        results.append(("03_hud_corrected", ok3, f"path={p3} no_focus_steal={no_steal_3}"))

        ui.hide_hud()
        _pump_runloop(0.10)

        # 4. 原生设置中心各核心页面
        settings_ctrl = SettingsWindowController(
            get_state=lambda: demo_state,
            get_config=lambda: demo_cfg,
            update_config=lambda u: demo_cfg,
            get_history=lambda: demo_history,
            copy_text=lambda t: None,
        )
        settings_ctrl.update_sandbox_state(
            status_label="已完成",
            status_style="green",
            button_title="开始测试录音",
            draft_text="帮我看一下迪米特的美西套餐，就是那个任意模芯片的打包功能",
            final_text="帮我看一下 DMIT 的美西套餐，以及任意芯片的打包功能",
            corrected=True,
        )
        settings_ctrl.show(initial_tab=0)
        _pump_runloop(0.35)
        p4 = out_dir / "04_settings_status.png"
        ok4 = _capture_window_png(settings_ctrl.window_number(), p4)
        results.append(("04_settings_status", ok4, f"path={p4}"))

        settings_ctrl.select_tab(1)
        _pump_runloop(0.28)
        p5 = out_dir / "05_settings_voice.png"
        ok5 = _capture_window_png(settings_ctrl.window_number(), p5)
        results.append(("05_settings_voice", ok5, f"path={p5}"))

        settings_ctrl.select_tab(2)
        _pump_runloop(0.28)
        p6 = out_dir / "06_settings_vocab.png"
        ok6 = _capture_window_png(settings_ctrl.window_number(), p6)
        results.append(("06_settings_vocab", ok6, f"path={p6}"))

        settings_ctrl.select_tab(3)
        _pump_runloop(0.28)
        p7 = out_dir / "07_settings_models.png"
        ok7 = _capture_window_png(settings_ctrl.window_number(), p7)
        results.append(("07_settings_models", ok7, f"path={p7}"))

        settings_ctrl.select_tab(4)
        _pump_runloop(0.28)
        p8 = out_dir / "08_settings_history.png"
        ok8 = _capture_window_png(settings_ctrl.window_number(), p8)
        results.append(("08_settings_history", ok8, f"path={p8}"))
    finally:
        if settings_ctrl is not None:
            settings_ctrl.close()
        ui._cleanup_main()

    all_ok = True
    for name, ok, detail in results:
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {name}: {detail}", flush=True)
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="xsser输入法后台守护与原生界面")
    parser.add_argument("--background", action="store_true", help="静默后台启动（LaunchAgent 模式）")
    parser.add_argument("--open-settings", action="store_true", help="启动后立即打开设置与词库中心")
    parser.add_argument(
        "--ui-screenshot-tour",
        metavar="OUTPUT_DIR",
        default=None,
        help="真实渲染胶囊三态与设置中心各页面并导出 PNG 截图",
    )
    args, _unknown = parser.parse_known_args(argv)
    return args


def main(argv: list[str] | None = None) -> None:
    global _ui, _settings_ctrl, _current_status, _learning_store

    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if args.ui_screenshot_tour:
        raise SystemExit(_run_ui_screenshot_tour(args.ui_screenshot_tour))

    runtime_paths.ensure_user_data_initialized()
    _rotate_log(runtime_paths.get_log_out_path())
    _rotate_log(runtime_paths.get_log_err_path())
    _acquire_instance_lock_or_wake()

    _learning_store = PersonalLearningStore(runtime_paths.get_user_data_dir())
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGUSR1, _handle_usr1)

    try:
        _sync_runtime_config()
        _load_history()

        tap_ok = _create_event_tap_locked_install(enable_now=False)
        _current_status = "loading" if tap_ok else "needs_permission"

        _ui = VoiceInputUI(
            get_state=_get_ui_state,
            on_open_settings=lambda: _on_open_settings(),
            on_set_language=_on_set_language,
            on_set_trigger_mode=_on_set_trigger_mode,
            on_set_delivery_mode=_on_set_delivery_mode,
            on_toggle_llm=_on_toggle_llm,
            on_toggle_screen_context=_on_toggle_screen_context,
            on_open_vocab=_on_open_vocab,
            on_copy_history=_on_copy_history,
            on_open_log=_on_open_log,
            on_restart=_on_restart,
            on_quit=_on_quit,
            on_tick=_on_main_tick,
            on_will_terminate=_cleanup,
            get_audio_rms=_get_current_audio_rms,
            hud_enabled=_hud_enabled,
            create_status_bar=True,
        )

        _settings_ctrl = SettingsWindowController(
            get_state=_get_ui_state,
            get_config=_read_config_direct,
            update_config=_update_config_file,
            get_history=lambda: _get_recent_history(HISTORY_MAX_ENTRIES),
            clear_history=_clear_history,
            copy_text=_on_copy_history,
            on_sandbox_toggle=_on_sandbox_toggle,
            on_vocab_changed=_on_vocab_changed,
            on_hotkey_capture_changed=_set_hotkey_capture_active,
            on_models_downloaded=_on_models_downloaded,
        )

        # 拖拽到 /Applications 首次打开时，免管理员密码自动配置开机自启与 ~/.local/bin/voice
        try:
            init_cfg = _read_config_direct()
            if not init_cfg.get("first_launch_bootstrapped"):
                bundle_p = runtime_paths.get_app_bundle_path()
                if bundle_p is not None and str(bundle_p).startswith("/Applications/"):
                    set_launch_agent_enabled(True)
                    local_bin = Path.home() / ".local" / "bin"
                    local_bin.mkdir(parents=True, exist_ok=True)
                    cli_wrapper = local_bin / "voice"
                    cli_wrapper.write_text(
                        f'#!/bin/bash\nexec "{bundle_p}/Contents/MacOS/XsserInput" --cli "$@"\n',
                        encoding="utf-8",
                    )
                    os.chmod(cli_wrapper, 0o755)
                _update_config_file({"first_launch_bootstrapped": True})
        except Exception:
            pass

        # 若尚未获得麦克风权限，首次启动自动弹出 macOS 原生一键"允许"提示（无需进系统设置）
        mic_granted, mic_st = check_microphone_permission()
        if not mic_granted and mic_st == 0:
            request_microphone_permission()

        if not tap_ok:
            _ui.set_status("needs_permission")
            print(
                "尚未授予辅助功能权限，已打开设置中心引导授权（仅需开启辅助功能 1 项开关，授权后自动热挂载）。",
                flush=True,
            )
            _settings_ctrl.show(initial_tab=0)
        else:
            print(
                f"全局 event tap 创建成功 (PID {os.getpid()})，正在检查并加载本地离线模型 ...",
                flush=True,
            )
            missing_boot = _missing_required_model_keys()
            _kickoff_model_load_or_prompt(open_models_tab_if_missing=True)
            if not missing_boot and (args.open_settings or not args.background):
                _settings_ctrl.show(initial_tab=0)

        if _shutting_down:
            return
        _ui.run()
    except KeyboardInterrupt:
        print("\n再见。", flush=True)
    finally:
        _cleanup()
        if _exit_code != 0:
            sys.exit(_exit_code)


if __name__ == "__main__":
    main()
