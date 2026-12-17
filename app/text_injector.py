#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
豆包式智能双段式文本注入与原地无感更正引擎 (`text_injector.py`)

核心能力：
1. `is_terminal_or_non_replaceable_app(bundle_id, app_name)`：
   精准识别终端模拟器与虚拟机/远程桌面（这些场景不适合二次原地回删，统一采用自检完一次上屏）。
2. `paste_text(text, dismiss_ime=False)`：
   完整备份多 UTI 剪贴板（图片、富文本、HTML、纯文本等），写入目标文本并发送带自定义标记的 Cmd+V，
   随后在 changeCount 未被外界修改的前提下异步安全还原原剪贴板。
3. `replace_just_pasted_text(draft_text, final_text, user_interfered=False)`：
   - 若自检期间用户已按键或切换窗口（`user_interfered=True`）则绝不回删；
   - 方案 A（零按键原子替换）：经 `ApplicationServices` 读取 `AXFocusedUIElement` 的 `AXValue`
     与 `AXSelectedTextRange`，校验光标前紧邻文本精确等于 `draft_text` 后原子写入 `final_text` 并回读验证；
   - 方案 B（通用选区覆盖，兼容 Electron / 浏览器输入框）：按 UTF-16 code units 步数发送快速
     `Shift + LeftArrow` 选中刚贴入的初稿，随即调用 `paste_text(final_text)` 覆盖选区。
"""
from __future__ import annotations

import subprocess
import threading
import time
from typing import Any

import Quartz
from AppKit import NSPasteboard, NSPasteboardItem, NSPasteboardTypeString
from Foundation import NSData

try:
    import ApplicationServices as AX

    _HAS_AX = True
except Exception:
    _HAS_AX = False

# 所有由本注入器合成的 CGEvent 均写入此 UserData 签名，供 voice_input.py 的 event tap 区分真实用户输入
SYNTHETIC_EVENT_TAG: int = 0x5157454E  # "QWEN"

_clipboard_lock = threading.Lock()
_shutdown_event = threading.Event()

# 终端模拟器、虚拟机与远程桌面识别表（精确前缀/段匹配，杜绝 com.todesk 误伤 Cursor 的 com.todesktop）
_NON_REPLACEABLE_BUNDLE_PREFIXES: tuple[str, ...] = (
    "com.superlogical.rex",
    "com.mitchellh.ghostty",
    "com.googlecode.iterm2",
    "com.apple.terminal",
    "dev.warp.warp",
    "org.alacritty",
    "io.alacritty",
    "net.kovidgoyal.kitty",
    "com.github.wez.wezterm",
    "org.tabby",
    "co.zeit.hyper",
    "com.termius",
    "org.electerm",
    "com.electerm",
    "com.kingtoolbox.windterm",
    "com.finalshell",
    "com.vandyke.securecrt",
    "dev.commandline.waveterm",
    "com.waveterm",
    "com.raphaelamorim.rio",
    "sh.blink",
    "com.panic.prompt",
    "com.parallels.desktop",
    "com.vmware.fusion",
    "com.vmware.horizon",
    "com.royalapplications.royaltsx",
    "com.carriez.rustdesk",
    "com.apple.screensharing",
    "com.microsoft.rdc.macos",
    "com.realvnc",
    "com.teamviewer",
    "com.anydesk",
    "com.youqu.todesk",
    "com.todesk.macos",
    "com.oray.sunlogin",
    "com.utmapp.utm",
)

_NON_REPLACEABLE_NAME_EXACT: frozenset[str] = frozenset(
    {
        "rex",
        "ghostty",
        "iterm",
        "iterm2",
        "terminal",
        "终端",
        "warp",
        "alacritty",
        "kitty",
        "wezterm",
        "tabby",
        "hyper",
        "termius",
        "electerm",
        "windterm",
        "finalshell",
        "securecrt",
        "waveterm",
        "rio",
        "rustdesk",
        "royal tsx",
        "royaltsx",
        "screen sharing",
        "屏幕共享",
        "teamviewer",
        "anydesk",
        "todesk",
        "utm",
    }
)

_NON_REPLACEABLE_NAME_CONTAINS: tuple[str, ...] = (
    "iterm",
    "ghostty",
    "alacritty",
    "wezterm",
    "termius",
    "electerm",
    "windterm",
    "finalshell",
    "securecrt",
    "waveterm",
    "parallels",
    "vmware",
    "royal tsx",
    "rustdesk",
    "screen sharing",
    "屏幕共享",
    "remote desktop",
    "teamviewer",
    "anydesk",
    "todesk",
)


def set_shutting_down(shutting_down: bool = True) -> None:
    if shutting_down:
        _shutdown_event.set()
    else:
        _shutdown_event.clear()


def is_focused_element_terminal_like() -> bool:
    """探测 IDE（VS Code / Cursor / Antigravity / JetBrains 等）内置终端 xterm 焦点控件。"""
    if not _HAS_AX:
        return False
    try:
        if not AX.AXIsProcessTrusted():
            return False
        sys_wide = AX.AXUIElementCreateSystemWide()
        foc_el = _ax_copy_attr(sys_wide, "AXFocusedUIElement")
        if foc_el is None:
            return False
        cur = foc_el
        for _ in range(4):
            if cur is None:
                break
            for attr in ("AXDescription", "AXRoleDescription", "AXTitle", "AXIdentifier"):
                val = _ax_copy_attr(cur, attr)
                if isinstance(val, str) and val:
                    low = val.lower()
                    if "terminal" in low or "xterm" in low or "终端" in low:
                        return True
            cur = _ax_copy_attr(cur, "AXParent")
    except Exception:
        return False
    return False


def is_terminal_or_non_replaceable_app(bundle_id: str, app_name: str) -> bool:
    """判断当前前台应用是否为终端、IDE 内置终端、虚拟机或远程桌面（禁止二次回删替换，且单行规整换行）。"""
    bid = (bundle_id or "").strip().lower()
    name = (app_name or "").strip().lower()
    if bid:
        for pref in _NON_REPLACEABLE_BUNDLE_PREFIXES:
            if bid == pref or bid.startswith(pref + ".") or bid.startswith(pref + "-"):
                return True
    if name:
        if name in _NON_REPLACEABLE_NAME_EXACT:
            return True
        for kw in _NON_REPLACEABLE_NAME_CONTAINS:
            if kw in name:
                return True
    if is_focused_element_terminal_like():
        return True
    return False


def can_ax_atomic_replace_focused_element() -> bool:
    """
    在双段式上屏前预先校验当前焦点是否为支持零按键 AX 原子读写的原生文本控件。
    若不支持（如各类终端、Ghostty/Metal 画布、Electron 输入框），绝不发送初稿 + Shift+Left 二次粘贴，
    直接退化为松开即自动 AI 识别后一次性精准上屏，从根源消灭双行重复输出。
    """
    if not _HAS_AX:
        return False
    try:
        if not AX.AXIsProcessTrusted():
            return False
        sys_wide = AX.AXUIElementCreateSystemWide()
        foc_el = _ax_copy_attr(sys_wide, "AXFocusedUIElement")
        if foc_el is None:
            return False
        role = str(_ax_copy_attr(foc_el, "AXRole") or "")
        if "Secure" in role:
            return False
        if is_focused_element_terminal_like():
            return False
        cur_val = _ax_copy_attr(foc_el, "AXValue")
        if not isinstance(cur_val, str):
            return False
        rng_pair = _extract_range_tuple(_ax_copy_attr(foc_el, "AXSelectedTextRange"))
        if rng_pair is None or rng_pair[1] != 0:
            return False
        can_sel_replace = _ax_is_settable(foc_el, "AXSelectedTextRange") and _ax_is_settable(
            foc_el, "AXSelectedText"
        )
        can_val_replace = _ax_is_settable(foc_el, "AXValue")
        return bool(can_sel_replace or can_val_replace)
    except Exception:
        return False


def sanitize_text_for_paste(text: str, *, is_terminal: bool = False) -> str:
    """清理首尾换行；终端环境下将意外多行合并为单行空格，防止触发终端多行粘贴确认或提前执行回车。"""
    clean = (text or "").strip()
    if not clean:
        return ""
    if is_terminal and ("\n" in clean or "\r" in clean):
        lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        return " ".join(lines)
    return clean


def _wait_for_physical_modifiers_released(timeout: float = 0.12) -> None:
    """在发送合成 Cmd+V 前确保刚松开的物理 Option/Ctrl/Shift 键在 HID 层已彻底归零，杜绝串成 Cmd+Option+V。"""
    deadline = time.monotonic() + max(0.0, timeout)
    interfering_mask = int(
        Quartz.kCGEventFlagMaskAlternate
        | Quartz.kCGEventFlagMaskControl
        | Quartz.kCGEventFlagMaskShift
    )
    while time.monotonic() < deadline:
        try:
            hid_flags = int(
                Quartz.CGEventSourceFlagsState(Quartz.kCGEventSourceStateHIDSystemState)
            )
            if (hid_flags & interfering_mask) == 0:
                return
        except Exception:
            return
        time.sleep(0.012)


def _create_event_source():
    src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)
    if src is None:
        src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    return src


def _post_key(src, keycode: int, down: bool, flags: int = 0) -> None:
    ev = Quartz.CGEventCreateKeyboardEvent(src, keycode, down)
    if ev is None:
        return
    # 始终显式覆写修饰位（含 flags=0），彻底隔离物理键盘残留的 Option 等修饰键状态
    Quartz.CGEventSetFlags(ev, int(flags))
    try:
        Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGEventSourceUserData, SYNTHETIC_EVENT_TAG)
    except Exception:
        pass
    Quartz.CGEventPost(Quartz.kCGAnnotatedSessionEventTap, ev)


def _dismiss_ime() -> None:
    src = _create_event_source()
    _post_key(src, 53, True, 0)   # Escape
    _post_key(src, 53, False, 0)
    time.sleep(0.03)


def _cgevent_paste() -> None:
    _wait_for_physical_modifiers_released(timeout=0.12)
    src = _create_event_source()
    _post_key(src, 9, True, Quartz.kCGEventFlagMaskCommand)   # Cmd+V down
    time.sleep(0.04)
    _post_key(src, 9, False, 0)                               # V up & clear modifier flags


def _snapshot_pasteboard(pb) -> list[list[tuple[str, bytes]]]:
    """完整备份剪贴板全部 pasteboardItems（保留图片、富文本、HTML、纯文本等所有 UTI）。"""
    snapshot: list[list[tuple[str, bytes]]] = []
    items = pb.pasteboardItems()
    if not items:
        return snapshot
    for item in items:
        entries: list[tuple[str, bytes]] = []
        for uti in item.types() or []:
            try:
                data = item.dataForType_(uti)
                if data is not None:
                    entries.append((str(uti), bytes(data)))
            except Exception:
                continue
        if entries:
            snapshot.append(entries)
    return snapshot


def _restore_pasteboard_items(pb, snapshot: list[list[tuple[str, bytes]]]) -> bool:
    """将完整备份的剪贴板项写回指定 NSPasteboard。"""
    pb_items = []
    for entries in snapshot:
        pb_item = NSPasteboardItem.alloc().init()
        has_data = False
        for uti, raw_bytes in entries:
            nsdata = NSData.dataWithBytes_length_(raw_bytes, len(raw_bytes))
            if pb_item.setData_forType_(nsdata, uti):
                has_data = True
        if has_data:
            pb_items.append(pb_item)
    if not pb_items:
        return False
    pb.clearContents()
    return bool(pb.writeObjects_(pb_items))


def _schedule_pasteboard_restore(
    snapshot: list[list[tuple[str, bytes]]],
    expected_change_count: int,
    delay: float = 0.5,
) -> None:
    """后台异步还原剪贴板，仅在 changeCount 未被外界改写时还原，避免阻塞主工作线程。"""
    if not snapshot:
        return

    def _worker() -> None:
        time.sleep(delay)
        if _shutdown_event.is_set():
            return
        with _clipboard_lock:
            try:
                pb = NSPasteboard.generalPasteboard()
                if pb.changeCount() != expected_change_count:
                    return
                _restore_pasteboard_items(pb, snapshot)
            except Exception as e:
                print(f"clipboard restore err: {e}", flush=True)

    threading.Thread(target=_worker, name="qwen-pb-restore", daemon=True).start()


def copy_to_clipboard(text: str) -> bool:
    """线程安全地将纯文本写入系统剪贴板（不自动还原）。"""
    with _clipboard_lock:
        try:
            pb = NSPasteboard.generalPasteboard()
            pb.clearContents()
            return bool(pb.setString_forType_(text, NSPasteboardTypeString))
        except Exception as e:
            print(f"copy_to_clipboard failed: {e}", flush=True)
            return False


def paste_text(
    text: str,
    *,
    dismiss_ime: bool = False,
    is_terminal: bool = False,
    restore_delay: float = 0.65,
) -> bool:
    """完整多 UTI 剪贴板快照、Cmd+V 粘贴与异步安全还原。"""
    clean_text = sanitize_text_for_paste(text, is_terminal=is_terminal)
    if not clean_text:
        return False
    snapshot: list[list[tuple[str, bytes]]] = []
    pasted_change_count = -1
    with _clipboard_lock:
        try:
            pb = NSPasteboard.generalPasteboard()
            snapshot = _snapshot_pasteboard(pb)
            pb.clearContents()
            pb.setString_forType_(clean_text, NSPasteboardTypeString)
            pasted_change_count = pb.changeCount()
        except Exception as e:
            print(f"NSPasteboard write failed: {e}", flush=True)
            return False

    # 终端（vim / Claude Code / Codex / zsh 等）严禁发送 Esc，防止中断 CLI Agent 或退出插入模式
    if dismiss_ime and not is_terminal:
        _dismiss_ime()
    time.sleep(0.035)

    ok = False
    try:
        _cgevent_paste()
        ok = True
    except Exception as e:
        print(f"CGEvent paste failed: {e}", flush=True)

    if not ok:
        try:
            subprocess.run(
                [
                    "osascript",
                    "-e",
                    'tell application "System Events" to keystroke "v" using command down',
                ],
                timeout=3,
                check=False,
            )
            ok = True
        except Exception as e2:
            print(f"osascript fallback also failed: {e2}", flush=True)

    if snapshot and pasted_change_count >= 0:
        _schedule_pasteboard_restore(snapshot, pasted_change_count, delay=restore_delay)

    return ok


def _utf16_len(text: str) -> int:
    """计算文本在 macOS NSString / AX / 光标移动下的 UTF-16 code units 长度。"""
    if not text:
        return 0
    return len(text.encode("utf-16-le")) // 2


def _utf16_index_to_py_index(s: str, utf16_pos: int) -> int | None:
    """将 NSString UTF-16 偏移量安全映射回 Python str 索引；越界或落入代理对中部则返回 None。"""
    if utf16_pos < 0:
        return None
    if utf16_pos == 0:
        return 0
    acc = 0
    for idx, ch in enumerate(s):
        acc += 2 if ord(ch) > 0xFFFF else 1
        if acc == utf16_pos:
            return idx + 1
        if acc > utf16_pos:
            return None
    return None


def _extract_range_tuple(ax_val: Any) -> tuple[int, int] | None:
    if not _HAS_AX or ax_val is None:
        return None
    try:
        ok, rng = AX.AXValueGetValue(ax_val, AX.kAXValueCFRangeType, None)
        if not ok or rng is None:
            return None
        if isinstance(rng, (tuple, list)) and len(rng) >= 2:
            return int(rng[0]), int(rng[1])
        loc = getattr(rng, "location", None)
        length = getattr(rng, "length", None)
        if loc is not None and length is not None:
            return int(loc), int(length)
    except Exception:
        pass
    return None


def _make_ax_range(location: int, length: int) -> Any:
    rng = Quartz.CFRange(int(location), int(length))
    return AX.AXValueCreate(AX.kAXValueCFRangeType, rng)


def _ax_is_settable(element: Any, attr_name: str) -> bool:
    try:
        err, settable = AX.AXUIElementIsAttributeSettable(element, attr_name, None)
        return err == 0 and bool(settable)
    except Exception:
        return False


def _ax_copy_attr(element: Any, attr_name: str) -> Any:
    try:
        err, val = AX.AXUIElementCopyAttributeValue(element, attr_name, None)
        if err == 0:
            return val
    except Exception:
        pass
    return None


def _try_ax_atomic_replace(draft_text: str, final_text: str) -> bool:
    """
    方案 A：零按键原子替换。
    校验当前焦点非密码控件光标前紧邻文本精确等于 draft_text，随后优先通过
    AXSelectedTextRange + AXSelectedText（保留 Undo 栈与富文本样式）或直接写 AXValue 替换并回读校验。
    """
    if not _HAS_AX:
        return False
    try:
        if not AX.AXIsProcessTrusted():
            return False
        sys_wide = AX.AXUIElementCreateSystemWide()
        foc_el = _ax_copy_attr(sys_wide, "AXFocusedUIElement")
        if foc_el is None:
            return False

        role = str(_ax_copy_attr(foc_el, "AXRole") or "")
        if "Secure" in role:
            return False

        cur_val = _ax_copy_attr(foc_el, "AXValue")
        if not isinstance(cur_val, str) or not cur_val:
            return False

        rng_val = _ax_copy_attr(foc_el, "AXSelectedTextRange")
        rng_pair = _extract_range_tuple(rng_val)
        if rng_pair is None:
            return False
        sel_loc, sel_len = rng_pair
        # 用户当前若已框选了其他文字，不做覆盖
        if sel_len != 0:
            return False

        draft_u16 = _utf16_len(draft_text)
        start_u16 = sel_loc - draft_u16
        if start_u16 < 0:
            return False

        py_start = _utf16_index_to_py_index(cur_val, start_u16)
        py_end = _utf16_index_to_py_index(cur_val, sel_loc)
        if py_start is None or py_end is None:
            return False

        if cur_val[py_start:py_end] != draft_text:
            return False

        expected_val = cur_val[:py_start] + final_text + cur_val[py_end:]
        new_cursor_u16 = start_u16 + _utf16_len(final_text)

        # 路径 A1：选中初稿范围 + 原子写入 AXSelectedText（对富文本与编辑器 Undo 更友好）
        if _ax_is_settable(foc_el, "AXSelectedTextRange") and _ax_is_settable(foc_el, "AXSelectedText"):
            sel_ax = _make_ax_range(start_u16, draft_u16)
            err_sel = AX.AXUIElementSetAttributeValue(foc_el, "AXSelectedTextRange", sel_ax)
            if err_sel == 0:
                err_txt = AX.AXUIElementSetAttributeValue(foc_el, "AXSelectedText", final_text)
                if err_txt == 0:
                    # 将光标稳妥定位到替换后的末尾
                    end_ax = _make_ax_range(new_cursor_u16, 0)
                    AX.AXUIElementSetAttributeValue(foc_el, "AXSelectedTextRange", end_ax)
                    verify_val = _ax_copy_attr(foc_el, "AXValue")
                    if isinstance(verify_val, str) and verify_val == expected_val:
                        return True
                    # 若部分 App 在写入后略微标准化换行，检查光标前文本是否已为 final_text
                    if isinstance(verify_val, str):
                        v_end = _utf16_index_to_py_index(verify_val, new_cursor_u16)
                        if v_end is not None and verify_val[py_start:v_end] == final_text:
                            return True

        # 路径 A2：直接原子改写 AXValue + 更新光标位置
        if _ax_is_settable(foc_el, "AXValue"):
            err_val = AX.AXUIElementSetAttributeValue(foc_el, "AXValue", expected_val)
            if err_val == 0:
                if _ax_is_settable(foc_el, "AXSelectedTextRange"):
                    end_ax = _make_ax_range(new_cursor_u16, 0)
                    AX.AXUIElementSetAttributeValue(foc_el, "AXSelectedTextRange", end_ax)
                verify_val = _ax_copy_attr(foc_el, "AXValue")
                if isinstance(verify_val, str) and verify_val == expected_val:
                    return True
    except Exception:
        return False
    return False


def _shift_left_select_and_paste(
    draft_text: str,
    final_text: str,
    *,
    dismiss_ime: bool = False,
) -> bool:
    """
    方案 B（通用选区覆盖，兼容 Electron / 浏览器输入框）：
    按 UTF-16 code units 长度快速发送 Shift + LeftArrow (keycode=123) 选中刚贴入的初稿，
    随即调用 paste_text(final_text) 覆盖选区。
    """
    normalized_draft = draft_text.replace("\r\n", "\n")
    steps = _utf16_len(normalized_draft)
    if steps <= 0:
        return False
    # 极端超长文本避免发送过多合成按键导致焦点漂移，安全放弃让上层回退复制提示
    if steps > 600:
        return False

    src = _create_event_source()
    flags = Quartz.kCGEventFlagMaskShift
    for idx in range(steps):
        _post_key(src, 123, True, flags)   # Shift + LeftArrow
        _post_key(src, 123, False, flags)
        # 温和节流，确保 Electron / Chromium 渲染进程事件队列完整消费不漏键
        if (idx + 1) % 8 == 0:
            time.sleep(0.008)
        else:
            time.sleep(0.0012)

    time.sleep(0.03)
    return paste_text(final_text, dismiss_ime=dismiss_ime)


def replace_just_pasted_text(
    draft_text: str,
    final_text: str,
    *,
    user_interfered: bool = False,
    dismiss_ime: bool = False,
) -> bool:
    """
    在刚上屏初稿 `draft_text` 后，将光标前的初稿无感替换为自检终稿 `final_text`。

    保护原则：
    - `draft_text == final_text`、`not final_text` 或 `user_interfered=True` 时绝不回删，立即返回 False；
    - 优先尝试零按键 AX 原子替换；不支持 AX 写回时再降级到 Shift+LeftArrow 选区覆盖。
    """
    if not draft_text or not final_text:
        return False
    if draft_text == final_text:
        return False
    if user_interfered:
        return False

    # 给目标应用极短落地时间，确保前一次 Cmd+V 已刷新进控件缓冲
    time.sleep(0.04)

    # 严格仅执行经 AXValue 回读验证的零按键原子替换；绝不盲发 Shift+LeftArrow + 二次 Cmd+V，彻底杜绝终端与跨进程编辑器双行重复粘贴
    return _try_ax_atomic_replace(draft_text, final_text)
