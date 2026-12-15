#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
千问语音输入全局控制 CLI (`voice`)
全面基于 runtime_paths 跨架构路径底座，支持独立打包 .app 与开发态无缝运行。
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import runtime_paths

LABEL = runtime_paths.LAUNCHD_LABEL
UID = os.getuid()
DOMAIN = f"gui/{UID}"
SERVICE = f"{DOMAIN}/{LABEL}"

def _format_cli_hotkey(keycode: int, modifiers: int = 0) -> str:
    try:
        from ui_hud import hotkey_label

        return hotkey_label(keycode, modifiers)
    except Exception:
        fallback = {
            61: "右 Option", 58: "左 Option", 54: "右 Command", 55: "左 Command",
            62: "右 Control", 59: "左 Control", 60: "右 Shift", 56: "左 Shift",
            63: "Fn", 57: "Caps Lock", 96: "F5", 97: "F6", 105: "F13", 107: "F14",
        }
        return fallback.get(int(keycode), f"Key {keycode}")

LANGUAGE_MAP: dict[str, tuple[str | None, str]] = {
    "auto": (None, "自动中英混输"),
    "zh": ("zh", "简体中文"),
    "en": ("en", "English"),
    "yue": ("yue", "粤语"),
    "ja": ("ja", "日本語"),
    "ko": ("ko", "한국어"),
}


def _read_config() -> dict[str, Any]:
    return runtime_paths.ensure_user_data_initialized()


def _write_config(updates: dict[str, Any]) -> dict[str, Any]:
    cfg_path = runtime_paths.get_config_path()
    cfg = _read_config()
    cfg.update(updates)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".config.", suffix=".tmp", dir=str(cfg_path.parent))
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
    return cfg


def _resolve_vocab_path(cfg: dict[str, Any]) -> Path:
    vf = cfg.get("vocab_file")
    if vf:
        p = Path(vf)
        if p.is_absolute():
            return p
        cand = runtime_paths.get_user_data_dir() / p
        if cand.exists():
            return cand
    return runtime_paths.get_vocab_path()


def _parse_vocab_terms(path: Path) -> list[str]:
    if not path.exists():
        return []
    terms: list[str] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        item = line.strip()
        if not item or item.startswith("#"):
            continue
        k = item.lower()
        if k not in seen:
            seen.add(k)
            terms.append(item)
    return terms


def _read_history(limit: int = 5) -> list[dict[str, Any]]:
    hist_path = runtime_paths.get_history_path()
    if not hist_path.exists():
        return []
    entries: list[dict[str, Any]] = []
    try:
        for line in hist_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and obj.get("text"):
                    entries.append(obj)
            except Exception:
                continue
    except Exception:
        return []
    return list(reversed(entries[-limit:]))


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _is_voice_process(pid: int) -> bool:
    """兼容识别独立打包的 XsserInput 原生启动器与开发态 voice_input.py 进程。"""
    if pid <= 0:
        return False
    try:
        out = subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "command="],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if not out:
            return False
        if ("XsserInput" in out or "QwenVoiceInput" in out) and "--cli" not in out:
            return True
        parts = out.split()
        if len(parts) < 2:
            return False
        exe_base = os.path.basename(parts[0]).lower()
        if "python" not in exe_base:
            return False
        for tok in parts[1:]:
            if tok in ("-c", "-m"):
                return False
            if tok.startswith("-"):
                continue
            return tok == "voice_input.py" or tok.endswith("/voice_input.py")
        return False
    except Exception:
        return False


def _probe_lock_holder() -> int | None:
    lock_path = runtime_paths.get_lock_file()
    if not lock_path.exists():
        return None
    try:
        fd = os.open(str(lock_path), os.O_RDWR)
    except OSError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.lseek(fd, 0, os.SEEK_SET)
            raw = os.read(fd, 64).decode("utf-8", errors="ignore").strip()
            if raw.isdigit():
                pid = int(raw)
                if _is_voice_process(pid):
                    return pid
            return None
        else:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _get_rss_mb(pid: int) -> float | None:
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return int(out) / 1024.0
    except Exception:
        pass
    return None


def _launchctl_status() -> tuple[int | None, bool, str]:
    proc = subprocess.run(
        ["launchctl", "print", SERVICE],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        out = proc.stdout
        m_pid = re.search(r"^\s*pid\s*=\s*(\d+)", out, re.MULTILINE)
        m_state = re.search(r"^\s*state\s*=\s*(\S+)", out, re.MULTILINE)
        pid = int(m_pid.group(1)) if m_pid else None
        state = m_state.group(1) if m_state else "loaded"
        if pid is not None and not (_pid_alive(pid) and _is_voice_process(pid)):
            pid = None
        return pid, True, state

    holder_pid = _probe_lock_holder()
    if holder_pid is not None:
        return holder_pid, False, "manual"
    return None, False, "stopped"


def _read_log_since(offset: int) -> tuple[str, int]:
    log_out = runtime_paths.get_log_out_path()
    if not log_out.exists():
        return "", 0
    size = log_out.stat().st_size
    if size < offset:
        offset = 0
    with log_out.open("rb") as fh:
        fh.seek(offset)
        data = fh.read()
    return data.decode("utf-8", errors="replace"), size


def _wait_for_ready(
    log_offset: int,
    *,
    old_pid: int | None = None,
    timeout: float = 40.0,
) -> tuple[bool, int | None, str]:
    deadline = time.monotonic() + timeout
    saw_new_pid: int | None = None
    while time.monotonic() < deadline:
        pid, _loaded, _state = _launchctl_status()
        if pid is not None and (old_pid is None or pid != old_pid):
            saw_new_pid = pid
        chunk, log_offset = _read_log_since(log_offset)
        if saw_new_pid is not None:
            if f"事件监听就绪 (PID {saw_new_pid}" in chunk and _pid_alive(saw_new_pid):
                return True, saw_new_pid, "就绪"
        if "尚未授予辅助功能/输入监控权限" in chunk:
            return True, saw_new_pid, "已启动并弹出权限引导窗口"
        if "模型加载失败" in chunk:
            return False, saw_new_pid, "模型加载失败，请运行 voice log 检查"
        if saw_new_pid is not None and not _pid_alive(saw_new_pid):
            if pid is None or pid == old_pid:
                return False, None, "新进程启动后异常退出，请运行 voice log 检查"
        time.sleep(0.25)
    pid, _, _ = _launchctl_status()
    report_pid = saw_new_pid if saw_new_pid is not None else (None if pid == old_pid else pid)
    return False, report_pid, f"等待新进程就绪超时 ({timeout:.0f}s)"


def cmd_status() -> int:
    pid, loaded, state = _launchctl_status()
    cfg = _read_config()
    hw = runtime_paths.detect_hardware_profile()
    vocab_path = _resolve_vocab_path(cfg)
    vocab_terms = _parse_vocab_terms(vocab_path)
    history = _read_history(5)

    kc = int(cfg.get("hotkey_keycode", 61))
    mods = int(cfg.get("hotkey_modifiers", 0))
    hk_name = f"{_format_cli_hotkey(kc, mods)} (keycode={kc}, modifiers={mods})"
    mode = str(cfg.get("trigger_mode", "hold")).lower()
    mode_cn = "按一下开始，再按停止 (toggle)" if mode == "toggle" else "按住说话，松开结束 (hold)"
    deliv = str(cfg.get("delivery_mode", "smart_two_phase")).lower()
    deliv_cn = "自检后一次上屏" if deliv == "after_check" else "智能双段式（先上屏再自动更正）"
    lang_val = cfg.get("language") or "auto"
    lang_cn = LANGUAGE_MAP.get(str(lang_val).lower(), (None, str(lang_val)))[1]
    llm_model = str(cfg.get("post_process_model", runtime_paths.DEFAULT_MLX_LLM_MODEL))
    llm_cn = f"开启 ({llm_model})" if cfg.get("post_process_enabled", True) else "关闭 (仅 ASR)"
    backend_cfg = str(cfg.get("backend", "auto"))

    if pid is not None:
        rss = _get_rss_mb(pid)
        rss_s = f" | RSS {rss:.0f} MB" if rss is not None else ""
        src_s = "LaunchAgent" if loaded else "手动前台"
        svc_line = f"运行中 (PID {pid} | {src_s} | {state}{rss_s})"
    else:
        svc_line = f"未运行 (LaunchAgent={'已加载/' + state if loaded else '未加载'})"

    print(f"服务状态: {svc_line}")
    print(f"芯片硬件: {hw.arch} | {hw.ram_gb:.1f} GB RAM | 后端={backend_cfg} (推荐 {hw.recommended_backend})")
    print(f"识别语种: {lang_cn}")
    print(f"触发模式: {mode_cn}")
    print(f"上屏策略: {deliv_cn}")
    print(f"全文自检: {llm_cn}")
    print(f"全局热键: {hk_name}")
    print(f"专属热词: {len(vocab_terms)} 条 ({vocab_path})")

    if history:
        print("最近识别 (最多 5 条):")
        for idx, item in enumerate(history, 1):
            t_str = str(item.get("time", ""))
            short_t = t_str[-8:] if len(t_str) >= 8 else t_str
            text = " ".join(str(item.get("text", "")).splitlines()).strip()
            if len(text) > 72:
                text = text[:71] + "…"
            tag = "[已更正] " if item.get("corrected") else ""
            print(f"  {idx}. [{short_t}] {tag}{text}")
    else:
        print("最近识别: 暂无记录")
    return 0


def cmd_settings() -> int:
    pid, _, _ = _launchctl_status()
    if pid is not None:
        ipc_path = runtime_paths.get_ipc_command_file()
        ipc_path.write_text(
            json.dumps({"cmd": "open_settings", "ts": round(time.time(), 3)}),
            encoding="utf-8",
        )
        try:
            os.kill(pid, signal.SIGUSR1)
        except Exception:
            pass
        print(f"已向运行中的守护进程 (PID {pid}) 发送打开设置中心指令。")
        return 0

    bundle = runtime_paths.get_app_bundle_path()
    if bundle is not None and bundle.is_dir():
        subprocess.Popen(["open", str(bundle)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"已启动应用并打开设置中心: {bundle}")
        return 0

    subprocess.Popen(
        [sys.executable, str(runtime_paths.APP_CODE_DIR / "voice_input.py"), "--open-settings"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    print("已启动xsser输入法并打开设置中心。")
    return 0


def cmd_start() -> int:
    pid, loaded, _ = _launchctl_status()
    if pid is not None:
        print(f"服务已在运行 (PID {pid})。")
        return 0

    plist_path = runtime_paths.get_launch_agent_plist_path()
    if not plist_path.exists():
        print(f"找不到 LaunchAgent 配置: {plist_path}", file=sys.stderr)
        return 1

    log_out = runtime_paths.get_log_out_path()
    log_offset = log_out.stat().st_size if log_out.exists() else 0
    t0 = time.monotonic()

    if not loaded:
        res = subprocess.run(["launchctl", "bootstrap", DOMAIN, str(plist_path)], capture_output=True, text=True)
        if res.returncode != 0:
            _, now_loaded, _ = _launchctl_status()
            if not now_loaded:
                print(f"launchctl bootstrap 失败: {res.stderr.strip()}", file=sys.stderr)
                return res.returncode
        time.sleep(0.35)
        cur_pid, _, _ = _launchctl_status()
        if cur_pid is None:
            kres = subprocess.run(["launchctl", "kickstart", "-p", SERVICE], capture_output=True, text=True)
            if kres.returncode != 0:
                print(f"launchctl kickstart 失败: {kres.stderr.strip()}", file=sys.stderr)
                return kres.returncode
    else:
        kres = subprocess.run(["launchctl", "kickstart", "-p", SERVICE], capture_output=True, text=True)
        if kres.returncode != 0:
            print(f"launchctl kickstart 失败: {kres.stderr.strip()}", file=sys.stderr)
            return kres.returncode

    ok, new_pid, msg = _wait_for_ready(log_offset, timeout=40.0)
    dt = time.monotonic() - t0
    if ok:
        print(f"语音输入服务已启动 ({msg} | PID {new_pid} | 耗时 {dt:.1f}s)")
        return 0
    print(f"启动未就绪 (PID={new_pid}): {msg}", file=sys.stderr)
    return 1


def cmd_stop() -> int:
    pid, loaded, _ = _launchctl_status()
    if not loaded and pid is None:
        print("服务当前未运行。")
        return 0

    plist_path = runtime_paths.get_launch_agent_plist_path()
    if loaded:
        res = subprocess.run(["launchctl", "bootout", SERVICE], capture_output=True, text=True)
        if res.returncode != 0:
            res2 = subprocess.run(["launchctl", "bootout", DOMAIN, str(plist_path)], capture_output=True, text=True)
            if res2.returncode != 0 and _launchctl_status()[1]:
                print(f"launchctl bootout 失败: {res.stderr.strip() or res2.stderr.strip()}", file=sys.stderr)
                return 1
    elif pid is not None and _is_voice_process(pid):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline:
        cur_pid, cur_loaded, _ = _launchctl_status()
        if cur_pid is None and not cur_loaded:
            print("语音输入服务已停止。")
            return 0
        time.sleep(0.15)

    cur_pid, _, _ = _launchctl_status()
    if cur_pid is None:
        print("语音输入服务已停止。")
        return 0
    print(f"服务仍在退出中 (PID {cur_pid})，请稍后运行 voice status 确认。", file=sys.stderr)
    return 1


def cmd_restart() -> int:
    plist_path = runtime_paths.get_launch_agent_plist_path()
    if not plist_path.exists():
        print(f"找不到 LaunchAgent 配置: {plist_path}", file=sys.stderr)
        return 1

    old_pid, loaded, _ = _launchctl_status()
    log_out = runtime_paths.get_log_out_path()
    log_err = runtime_paths.get_log_err_path()
    log_offset = log_out.stat().st_size if log_out.exists() else 0
    err_offset = log_err.stat().st_size if log_err.exists() else 0
    t0 = time.monotonic()

    if not loaded:
        if old_pid is not None and _is_voice_process(old_pid):
            try:
                os.kill(old_pid, signal.SIGTERM)
                time.sleep(0.5)
            except ProcessLookupError:
                pass
        res = subprocess.run(["launchctl", "bootstrap", DOMAIN, str(plist_path)], capture_output=True, text=True)
        if res.returncode != 0:
            _, now_loaded, _ = _launchctl_status()
            if not now_loaded:
                print(f"launchctl bootstrap 失败: {res.stderr.strip()}", file=sys.stderr)
                return res.returncode
        time.sleep(0.35)
        cur_pid, _, _ = _launchctl_status()
        if cur_pid is None:
            kres = subprocess.run(["launchctl", "kickstart", "-p", SERVICE], capture_output=True, text=True)
            if kres.returncode != 0:
                print(f"launchctl kickstart 失败: {kres.stderr.strip()}", file=sys.stderr)
                return kres.returncode
    else:
        kres = subprocess.run(["launchctl", "kickstart", "-kp", SERVICE], capture_output=True, text=True)
        if kres.returncode != 0:
            print(f"launchctl kickstart 失败: {kres.stderr.strip()}", file=sys.stderr)
            return kres.returncode

    ok, new_pid, msg = _wait_for_ready(log_offset, old_pid=old_pid, timeout=40.0)
    dt = time.monotonic() - t0
    if ok:
        print(f"语音输入服务重启完成 ({msg} | PID {new_pid} | 耗时 {dt:.1f}s)")
        if log_err.exists() and log_err.stat().st_size > err_offset:
            print("检测到新的错误日志，请运行 voice log 检查。", file=sys.stderr)
        return 0
    print(f"重启未就绪 (PID={new_pid}): {msg}", file=sys.stderr)
    return 1


def cmd_mode(args: list[str]) -> int:
    if not args:
        mode = str(_read_config().get("trigger_mode", "hold")).lower()
        cn = "按一下开始，再按停止 (toggle)" if mode == "toggle" else "按住说话，松开结束 (hold)"
        print(f"当前触发方式: {cn}")
        return 0
    target = args[0].strip().lower()
    if target not in ("hold", "toggle"):
        print("用法: voice mode [hold|toggle]  (hold=按住说话松开结束, toggle=按一下开始再按停止)", file=sys.stderr)
        return 2
    _write_config({"trigger_mode": target})
    cn = "按一下开始，再按停止 (toggle)" if target == "toggle" else "按住说话，松开结束 (hold)"
    print(f"已切换触发方式为: {cn}（已热生效）")
    return 0


def cmd_lang(args: list[str]) -> int:
    if not args:
        val = _read_config().get("language") or "auto"
        cn = LANGUAGE_MAP.get(str(val).lower(), (None, str(val)))[1]
        print(f"当前识别语种: {cn} ({val})")
        return 0
    key = args[0].strip().lower()
    if key not in LANGUAGE_MAP:
        print("用法: voice lang [auto|zh|en|yue|ja|ko]", file=sys.stderr)
        return 2
    code, cn = LANGUAGE_MAP[key]
    _write_config({"language": code})
    print(f"已切换识别语种为: {cn}（已热生效）")
    return 0


def cmd_delivery(args: list[str]) -> int:
    if not args:
        val = str(_read_config().get("delivery_mode", "smart_two_phase")).lower()
        cn = "自检后一次上屏" if val == "after_check" else "智能双段式"
        print(f"当前上屏策略: {cn} ({val})")
        return 0
    val = args[0].strip().lower()
    if val not in ("smart_two_phase", "after_check"):
        print("用法: voice delivery [smart_two_phase|after_check]", file=sys.stderr)
        return 2
    _write_config({"delivery_mode": val})
    cn = "自检后一次上屏" if val == "after_check" else "智能双段式"
    print(f"已切换上屏策略为: {cn}（已热生效）")
    return 0


def cmd_llm(args: list[str]) -> int:
    if not args:
        enabled = bool(_read_config().get("post_process_enabled", True))
        print(f"全文纠错: {'开启 (on)' if enabled else '关闭 (off)'}")
        return 0
    val = args[0].strip().lower()
    if val in ("on", "true", "1", "enable"):
        enabled = True
    elif val in ("off", "false", "0", "disable"):
        enabled = False
    else:
        print("用法: voice llm [on|off]", file=sys.stderr)
        return 2
    _write_config({"post_process_enabled": enabled})
    print(f"全文纠错已{'开启' if enabled else '关闭'}（已热生效）")
    return 0


def cmd_vocab(args: list[str]) -> int:
    cfg = _read_config()
    vocab_path = _resolve_vocab_path(cfg)

    if not args or args[0] == "list":
        terms = _parse_vocab_terms(vocab_path)
        print(f"专属热词表 ({len(terms)} 条) — {vocab_path}")
        if terms:
            for i in range(0, len(terms), 6):
                print("  " + "  |  ".join(terms[i : i + 6]))
        return 0

    sub = args[0].lower()
    if sub == "edit":
        subprocess.Popen(["open", "-t", str(vocab_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"已打开热词表: {vocab_path}（保存后自动热生效）")
        return 0

    if sub == "add":
        new_items = [t.strip() for t in args[1:] if t.strip()]
        if not new_items:
            print("用法: voice vocab add <词1> [词2 ...]", file=sys.stderr)
            return 2
        existing = _parse_vocab_terms(vocab_path)
        seen = {t.lower() for t in existing}
        added: list[str] = []
        skipped: list[str] = []
        for item in new_items:
            key = item.lower()
            if key in seen:
                skipped.append(item)
            else:
                seen.add(key)
                added.append(item)
        if added:
            vocab_path.parent.mkdir(parents=True, exist_ok=True)
            old_text = vocab_path.read_text(encoding="utf-8") if vocab_path.exists() else ""
            prefix = "" if (not old_text or old_text.endswith("\n")) else "\n"
            with vocab_path.open("a", encoding="utf-8") as fh:
                fh.write(prefix + "\n".join(added) + "\n")
            print(f"已追加 {len(added)} 条热词（共 {len(existing) + len(added)} 条，热生效）: {', '.join(added)}")
        if skipped:
            print(f"已存在跳过 ({len(skipped)} 条): {', '.join(skipped)}")
        return 0

    print("用法: voice vocab [list | add <词1> [词2...] | edit]", file=sys.stderr)
    return 2


def cmd_test(args: list[str]) -> int:
    if not args:
        print("用法: voice test <wav路径> [--no-llm] [--two-phase]", file=sys.stderr)
        return 2
    resolved_args: list[str] = []
    for arg in args:
        if arg.startswith("-"):
            resolved_args.append(arg)
        else:
            p = Path(arg).expanduser()
            if not p.is_absolute():
                p = Path.cwd() / p
            resolved_args.append(str(p))
    test_script = runtime_paths.APP_CODE_DIR / "test_asr.py"
    return subprocess.call([sys.executable, str(test_script), *resolved_args])


def cmd_log(args: list[str]) -> int:
    follow = False
    lines = 30
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("-f", "--follow"):
            follow = True
        elif a in ("-n", "--lines") and i + 1 < len(args):
            try:
                lines = max(1, int(args[i + 1]))
            except ValueError:
                print("错误: -n 需要正整数参数", file=sys.stderr)
                return 2
            i += 1
        elif a.startswith("-n") and a[2:].isdigit():
            lines = max(1, int(a[2:]))
        else:
            print(f"未知参数: {a}。用法: voice log [-f] [-n 行数]", file=sys.stderr)
            return 2
        i += 1

    log_out = runtime_paths.get_log_out_path()
    log_err = runtime_paths.get_log_err_path()

    if follow:
        log_out.parent.mkdir(parents=True, exist_ok=True)
        if not log_out.exists():
            log_out.touch()
        os.execvp("tail", ["tail", "-n", str(lines), "-f", str(log_out)])

    if log_out.exists():
        content = log_out.read_text(encoding="utf-8", errors="replace").splitlines()
        tail_lines = content[-lines:]
        print("\n".join(tail_lines) if tail_lines else "(标准日志为空)")
    else:
        print(f"(日志文件不存在: {log_out})")

    if log_err.exists() and log_err.stat().st_size > 0:
        err_lines = log_err.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
        if err_lines:
            print(f"\n--- 错误日志 ({log_err}) ---")
            print("\n".join(err_lines))
    return 0


def cmd_help() -> int:
    print(
        """voice — xsser输入法命令行工具 (ARM64 + Intel x86_64 通用离线版)

用法:
  voice / voice status                    查看服务状态、硬件后端、模式、热词数与最近识别记录
  voice settings                          打开原生可视化设置与词库中心窗口
  voice start                             启动后台守护服务 (LaunchAgent)
  voice stop                              停止后台守护服务
  voice restart                           重启后台守护服务
  voice lang [auto|zh|en|yue|ja|ko]       查看或热切换识别语种
  voice mode [hold|toggle]                查看或热切换触发模式
  voice delivery [smart_two_phase|after_check]  查看或切换上屏策略
  voice llm [on|off]                      查看或开关全文纠错
  voice vocab [list|add <词...>|edit]     管理专属热词表
  voice test <wav路径> [--no-llm]         离线测试 16kHz WAV 音频识别
  voice log [-f] [-n 30]                  查看运行日志（-f 实时跟踪）
  voice help                              显示本帮助"""
    )
    return 0


def main(argv: list[str]) -> int:
    if not argv:
        return cmd_status()
    cmd = argv[0].strip().lower()
    rest = argv[1:]
    if cmd in ("status", "st"):
        return cmd_status()
    if cmd in ("settings", "ui", "config"):
        return cmd_settings()
    if cmd == "start":
        return cmd_start()
    if cmd == "stop":
        return cmd_stop()
    if cmd == "restart":
        return cmd_restart()
    if cmd == "mode":
        return cmd_mode(rest)
    if cmd in ("lang", "language"):
        return cmd_lang(rest)
    if cmd == "delivery":
        return cmd_delivery(rest)
    if cmd == "llm":
        return cmd_llm(rest)
    if cmd == "vocab":
        return cmd_vocab(rest)
    if cmd == "test":
        return cmd_test(rest)
    if cmd == "log":
        return cmd_log(rest)
    if cmd in ("help", "-h", "--help"):
        return cmd_help()
    print(f"未知子命令: {cmd}。运行 voice help 查看用法。", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
