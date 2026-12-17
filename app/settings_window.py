#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
macOS 纯原生 PyObjC AppKit 可视化设置与词库管理中心 (`settings_window.py`)

核心特性：
1. 左侧干净毛玻璃侧栏（SF Symbols 图标 + 5 项导航：状态与权限 / 语音与快捷键 / 词库与纠错 / 模型与引擎 / 识别历史）；
2. 关闭窗口仅隐藏并自动切回 NSApplicationActivationPolicyAccessory，绝不退出菜单栏守护进程，再次打开无缝复用；
3. 严守界面规范：KPI 指标卡仅保留干净标签、核心主数值与紧凑状态徽标，窗口头部与卡片标题下方零冗余副标题小字；
4. 实时检测 macOS 三项核心权限（麦克风、辅助功能、输入监控），支持一键弹窗请求与跳转隐私设置面板；
5. 内置可视化热词/同音纠错规则原子编辑器与实时语音测试沙盒。
"""
from __future__ import annotations

import math
import os
import plistlib
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

import AppKit
import Foundation
import Quartz
import objc
from PyObjCTools import AppHelper

try:
    import ApplicationServices as AX

    _HAS_AX = True
except Exception:
    _HAS_AX = False

import runtime_paths
from ui_hud import (
    HOTKEY_NAMES,
    LANGUAGE_OPTIONS,
    MODIFIER_KEYCODES,
    hotkey_label,
    make_symbol_image,
    normalize_hotkey_modifiers,
)

# ---- 权限检测与系统设置跳转辅助 ----

_AV_LOADED = False
_AV_LOCK = threading.Lock()

HOTKEY_CODES_ORDER: tuple[int, ...] = (61, 58, 54, 55, 62, 59, 60, 56, 63, 57, 96, 97, 105, 107, 113)

PRIVACY_PANE_URLS: dict[str, str] = {
    "microphone": "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
    "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
    "input_monitoring": "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
}

MODEL_ID_4B_MLX = runtime_paths.DEFAULT_MLX_LLM_MODEL
SELECTABLE_LLM_MODELS = runtime_paths.SELECTABLE_MLX_LLM_MODELS
DOWNLOADABLE_ROW_KEYS: tuple[str, ...] = (
    "mlx_asr",
    "mlx_0_8b",
    "mlx_2b",
    "mlx_4b",
    "mlx_9b",
    "mlx_3_6_27b",
    "mlx_3_8_27b",
    "onnx_gguf",
)


def _ensure_avfoundation_loaded() -> Any | None:
    global _AV_LOADED
    with _AV_LOCK:
        if not _AV_LOADED:
            try:
                bundle = Foundation.NSBundle.bundleWithPath_(
                    "/System/Library/Frameworks/AVFoundation.framework"
                )
                if bundle is not None:
                    bundle.load()
                objc.registerMetaDataForSelector(
                    b"AVCaptureDevice",
                    b"requestAccessForMediaType:completionHandler:",
                    {
                        "arguments": {
                            3: {
                                "callable": {
                                    "retval": {"type": b"v"},
                                    "arguments": {0: {"type": b"^v"}, 1: {"type": b"Z"}},
                                }
                            }
                        }
                    },
                )
                _AV_LOADED = True
            except Exception:
                return None
    try:
        return objc.lookUpClass("AVCaptureDevice")
    except Exception:
        return None


def check_microphone_permission() -> tuple[bool, int]:
    """返回 (已授权, AVAuthorizationStatus)。3 = Authorized。"""
    cls = _ensure_avfoundation_loaded()
    if cls is None:
        return False, -1
    try:
        st = int(cls.authorizationStatusForMediaType_("soun"))
        return st == 3, st
    except Exception:
        return False, -1


def request_microphone_permission(on_done: Callable[[bool], None] | None = None) -> None:
    cls = _ensure_avfoundation_loaded()
    if cls is None:
        open_privacy_pane("microphone")
        return
    granted, st = check_microphone_permission()
    if granted:
        if on_done:
            on_done(True)
        return
    if st in (1, 2):
        # 已被拒绝或受限，系统不再弹窗，直接跳转系统隐私设置页
        open_privacy_pane("microphone")
        return
    try:
        def _handler(ok: bool) -> None:
            if on_done:
                AppHelper.callAfter(on_done, bool(ok))

        cls.requestAccessForMediaType_completionHandler_("soun", _handler)
    except Exception:
        open_privacy_pane("microphone")


def check_accessibility_permission() -> bool:
    if not _HAS_AX:
        return False
    try:
        return bool(AX.AXIsProcessTrusted())
    except Exception:
        return False


def _reset_stale_tcc_entry(service: str) -> None:
    """当权限检测为未生效时，清理覆盖升级或历史拒绝留下的失效 CDHash TCC 记录，确保系统重新弹窗并刷新列表。"""
    try:
        subprocess.run(
            ["/usr/bin/tccutil", "reset", service, runtime_paths.BUNDLE_ID],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
    except Exception:
        pass


def request_accessibility_permission() -> None:
    if check_accessibility_permission():
        return
    _reset_stale_tcc_entry("Accessibility")
    if _HAS_AX:
        try:
            key = getattr(AX, "kAXTrustedCheckOptionPrompt", "AXTrustedCheckOptionPrompt")
            AX.AXIsProcessTrustedWithOptions({key: True})
        except Exception:
            pass
    open_privacy_pane("accessibility")


def check_input_monitoring_permission() -> bool:
    try:
        if hasattr(Quartz, "CGPreflightListenEventAccess"):
            if bool(Quartz.CGPreflightListenEventAccess()):
                return True
    except Exception:
        pass
    # 兜底实测只读 ListenOnly EventTap，避免部分 macOS 版本 CGPreflight 缓存滞后
    try:
        tap = Quartz.CGEventTapCreate(
            Quartz.kCGSessionEventTap,
            Quartz.kCGHeadInsertEventTap,
            Quartz.kCGEventTapOptionListenOnly,
            Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged),
            lambda _p, _t, e, _r: e,
            None,
        )
        if tap:
            Quartz.CFMachPortInvalidate(tap)
            return True
    except Exception:
        pass
    return False


def request_input_monitoring_permission() -> None:
    if check_input_monitoring_permission():
        return
    _reset_stale_tcc_entry("ListenEvent")
    granted = False
    try:
        if hasattr(Quartz, "CGRequestListenEventAccess"):
            granted = bool(Quartz.CGRequestListenEventAccess())
    except Exception:
        granted = False
    if not granted and not check_input_monitoring_permission():
        open_privacy_pane("input_monitoring")


def open_privacy_pane(pane_key: str) -> None:
    url = PRIVACY_PANE_URLS.get(pane_key)
    if not url:
        return
    try:
        subprocess.run(
            ["/usr/bin/open", url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        # 强制将"系统设置"拉到屏幕最前台，防止其停留在后台桌面导致用户觉得点击无响应
        for bid in ("com.apple.systempreferences", "com.apple.Preferences"):
            apps = AppKit.NSRunningApplication.runningApplicationsWithBundleIdentifier_(bid)
            if apps:
                for app in apps:
                    app.activateWithOptions_(AppKit.NSApplicationActivateIgnoringOtherApps)
                break
    except Exception:
        pass


def get_all_permissions_status() -> dict[str, bool]:
    mic_ok, _ = check_microphone_permission()
    ax_ok = check_accessibility_permission()
    return {
        "microphone": mic_ok,
        "accessibility": ax_ok,
    }


def is_launch_agent_enabled() -> bool:
    plist_path = runtime_paths.get_launch_agent_plist_path()
    if not plist_path.is_file():
        return False
    try:
        with plist_path.open("rb") as fh:
            data = plistlib.load(fh)
        return bool(data.get("RunAtLoad", True))
    except Exception:
        return True


def set_launch_agent_enabled(enabled: bool) -> bool:
    """动态读写 ~/Library/LaunchAgents/com.qwen.voiceinput.plist（不强杀当前已打开窗口进程）。"""
    plist_path = runtime_paths.get_launch_agent_plist_path()
    try:
        if enabled:
            plist_path.parent.mkdir(parents=True, exist_ok=True)
            bundle = runtime_paths.get_app_bundle_path()
            exe_name = getattr(runtime_paths, "APP_EXECUTABLE_NAME", "XsserInput")
            if bundle is not None and (bundle / "Contents" / "MacOS" / exe_name).is_file():
                prog_args = [str(bundle / "Contents" / "MacOS" / exe_name), "--background"]
            else:
                prog_args = [
                    sys.executable,
                    str(runtime_paths.APP_CODE_DIR / "voice_input.py"),
                    "--background",
                ]
            payload = {
                "Label": runtime_paths.LAUNCHD_LABEL,
                "ProgramArguments": prog_args,
                "RunAtLoad": True,
                "KeepAlive": True,
                "LimitLoadToSessionType": "Aqua",
                "ProcessType": "Interactive",
                "StandardOutPath": str(runtime_paths.get_log_out_path()),
                "StandardErrorPath": str(runtime_paths.get_log_err_path()),
            }
            fd, tmp_name = tempfile.mkstemp(
                prefix=".launchagent.", suffix=".plist.tmp", dir=str(plist_path.parent)
            )
            try:
                with os.fdopen(fd, "wb") as fh:
                    plistlib.dump(payload, fh)
                os.chmod(tmp_name, 0o644)
                os.replace(tmp_name, plist_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
            return True
        else:
            if plist_path.exists():
                plist_path.unlink()
            return True
    except Exception as e:
        print(f"更新开机自启 plist 失败: {e}", flush=True)
        return False


# ---- 词库与纠错文件原子读写 ----


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".qwen_txt.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_vocab_terms(path: Path) -> list[str]:
    if not path.is_file():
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


def add_vocab_term(path: Path, term: str) -> bool:
    clean = term.strip()
    if not clean:
        return False
    existing = load_vocab_terms(path)
    if any(t.lower() == clean.lower() for t in existing):
        return False
    old_text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    prefix = "" if (not old_text or old_text.endswith("\n")) else "\n"
    _atomic_write_text(path, old_text + prefix + clean + "\n")
    return True


def remove_vocab_term(path: Path, term: str) -> bool:
    if not path.is_file():
        return False
    target_low = term.strip().lower()
    if not target_low:
        return False
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    new_lines: list[str] = []
    removed = False
    for line in lines:
        s = line.strip()
        if s and not s.startswith("#") and s.lower() == target_low:
            removed = True
            continue
        new_lines.append(line)
    if removed:
        _atomic_write_text(path, "\n".join(new_lines).rstrip("\n") + "\n")
    return removed


def load_correction_rules(path: Path) -> list[tuple[str, str]]:
    if not path.is_file():
        return []
    rules: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        item = line.strip()
        if not item or item.startswith("#") or "=>" not in item:
            continue
        left, right = item.split("=>", 1)
        wrong = left.strip()
        correct = right.split("|", 1)[0].strip()
        if not wrong or not correct or wrong == correct:
            continue
        k = wrong.lower()
        if k not in seen:
            seen.add(k)
            rules.append((wrong, correct))
    return rules


def add_correction_rule(path: Path, wrong: str, correct: str) -> bool:
    w = wrong.strip()
    c = correct.strip()
    if not w or not c or w == c:
        return False
    existing = load_correction_rules(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines() if path.is_file() else []
    replaced = False
    if any(rw.lower() == w.lower() for rw, _ in existing):
        new_lines: list[str] = []
        for line in lines:
            s = line.strip()
            if s and not s.startswith("#") and "=>" in s:
                lw = s.split("=>", 1)[0].strip()
                if lw.lower() == w.lower():
                    new_lines.append(f"{w} => {c}")
                    replaced = True
                    continue
            new_lines.append(line)
        if replaced:
            _atomic_write_text(path, "\n".join(new_lines).rstrip("\n") + "\n")
            return True
    old_text = "\n".join(lines)
    prefix = "" if (not old_text or old_text.endswith("\n")) else "\n"
    _atomic_write_text(path, old_text + prefix + f"{w} => {c}\n")
    return True


def remove_correction_rule(path: Path, wrong: str) -> bool:
    if not path.is_file():
        return False
    w_low = wrong.strip().lower()
    if not w_low:
        return False
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    new_lines: list[str] = []
    removed = False
    for line in lines:
        s = line.strip()
        if s and not s.startswith("#") and "=>" in s:
            lw = s.split("=>", 1)[0].strip()
            if lw.lower() == w_low:
                removed = True
                continue
        new_lines.append(line)
    if removed:
        _atomic_write_text(path, "\n".join(new_lines).rstrip("\n") + "\n")
    return removed


# ---- 原生 AppKit 自定义轻量控件 ----


def _rgba(r: float, g: float, b: float, a: float = 1.0) -> Any:
    return AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(r, g, b, a)


class FlippedView(AppKit.NSView):
    """自顶向下坐标系基础容器，避免原生 AppKit 底部坐标系倒置错位。"""

    def isFlipped(self) -> bool:
        return True


class CardView(FlippedView):
    """现代 macOS 自适应浅/深色圆角卡片容器。"""

    def initWithFrame_(self, frame):
        self = objc.super(CardView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._radius = 12.0
        return self

    def drawRect_(self, dirtyRect) -> None:
        bounds = self.bounds()
        inset = Foundation.NSInsetRect(bounds, 0.5, 0.5)
        path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            inset, self._radius, self._radius
        )
        AppKit.NSColor.controlBackgroundColor().setFill()
        path.fill()
        AppKit.NSColor.separatorColor().colorWithAlphaComponent_(0.45).setStroke()
        path.setLineWidth_(1.0)
        path.stroke()


class HairlineView(AppKit.NSView):
    """1px 系统分隔细线。"""

    def drawRect_(self, dirtyRect) -> None:
        AppKit.NSColor.separatorColor().colorWithAlphaComponent_(0.40).setFill()
        AppKit.NSBezierPath.fillRect_(self.bounds())


class PillBadgeView(AppKit.NSView):
    """紧凑圆角状态胶囊徽标（绿色已授权/已就绪、橙色待授权/未下载、蓝紫/青绿状态）。"""

    _STYLES: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
        "green": ((0.14, 0.74, 0.42, 0.16), (0.09, 0.56, 0.30, 1.0)),
        "orange": ((0.96, 0.56, 0.10, 0.18), (0.78, 0.40, 0.02, 1.0)),
        "indigo": ((0.36, 0.40, 0.96, 0.16), (0.28, 0.32, 0.86, 1.0)),
        "teal": ((0.06, 0.68, 0.60, 0.16), (0.04, 0.52, 0.46, 1.0)),
        "red": ((0.94, 0.25, 0.24, 0.16), (0.80, 0.16, 0.16, 1.0)),
        "gray": ((0.50, 0.52, 0.58, 0.15), (0.42, 0.44, 0.50, 1.0)),
    }
    _DARK_FG: dict[str, tuple[float, ...]] = {
        "green": (0.38, 0.92, 0.62, 1.0),
        "orange": (1.0, 0.74, 0.32, 1.0),
        "indigo": (0.64, 0.68, 1.0, 1.0),
        "teal": (0.34, 0.92, 0.82, 1.0),
        "red": (1.0, 0.48, 0.46, 1.0),
        "gray": (0.78, 0.80, 0.85, 1.0),
    }

    def initWithFrame_(self, frame):
        self = objc.super(PillBadgeView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._text = ""
        self._style = "gray"
        self._font = AppKit.NSFont.systemFontOfSize_weight_(11.0, AppKit.NSFontWeightSemibold)
        return self

    def setText_style_(self, text: str, style: str) -> float:
        self._text = str(text or "")
        self._style = style if style in self._STYLES else "gray"
        attrs = {AppKit.NSFontAttributeName: self._font}
        sz = Foundation.NSString.stringWithString_(self._text).sizeWithAttributes_(attrs)
        w = max(46.0, math.ceil(float(sz.width)) + 16.0)
        self.setNeedsDisplay_(True)
        return w

    def _is_dark(self) -> bool:
        try:
            eff = self.effectiveAppearance()
            if eff is not None:
                name = str(eff.name() or "")
                return "Dark" in name
        except Exception:
            pass
        return False

    def drawRect_(self, dirtyRect) -> None:
        if not self._text:
            return
        bounds = self.bounds()
        inset = Foundation.NSInsetRect(bounds, 0.5, 0.5)
        radius = inset.size.height * 0.5
        bg_rgba, light_fg = self._STYLES.get(self._style, self._STYLES["gray"])
        fg_rgba = self._DARK_FG.get(self._style, light_fg) if self._is_dark() else light_fg

        path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            inset, radius, radius
        )
        _rgba(*bg_rgba).setFill()
        path.fill()

        attrs = {
            AppKit.NSFontAttributeName: self._font,
            AppKit.NSForegroundColorAttributeName: _rgba(*fg_rgba),
        }
        ns_str = Foundation.NSString.stringWithString_(self._text)
        sz = ns_str.sizeWithAttributes_(attrs)
        tx = (bounds.size.width - sz.width) * 0.5
        ty = (bounds.size.height - sz.height) * 0.5 - 0.5
        ns_str.drawAtPoint_withAttributes_(Foundation.NSMakePoint(tx, ty), attrs)


class SidebarNavItemView(AppKit.NSControl):
    """左侧栏单行导航项（原生 SF Symbol + 简体中文标题 + 柔和选中态高亮）。"""

    def initWithFrame_title_symbol_index_target_action_(
        self, frame, title: str, symbol: str, idx: int, target, action
    ):
        self = objc.super(SidebarNavItemView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._title = str(title)
        self._symbol = str(symbol)
        self._index = int(idx)
        self._selected = False
        self._target = target
        self._action = action
        self._icon = make_symbol_image(self._symbol, point_size=14.0, template=True)
        return self

    def tag(self) -> int:
        return self._index

    def setSelected_(self, selected: bool) -> None:
        self._selected = bool(selected)
        self.setNeedsDisplay_(True)

    def mouseDown_(self, event) -> None:
        if self._target is not None and self._action:
            try:
                getattr(self._target, self._action)(self)
            except Exception as e:
                print(f"sidebar click err: {e}", flush=True)

    def drawRect_(self, dirtyRect) -> None:
        bounds = self.bounds()
        if self._selected:
            bg = AppKit.NSColor.controlAccentColor().colorWithAlphaComponent_(0.16)
            path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                Foundation.NSInsetRect(bounds, 4.0, 1.0), 8.0, 8.0
            )
            bg.setFill()
            path.fill()

        fg = (
            AppKit.NSColor.controlAccentColor()
            if self._selected
            else AppKit.NSColor.labelColor()
        )
        font = AppKit.NSFont.systemFontOfSize_weight_(
            13.5,
            AppKit.NSFontWeightSemibold if self._selected else AppKit.NSFontWeightRegular,
        )
        icon_x = 14.0
        if self._icon is not None:
            tinted = make_symbol_image(
                self._symbol, point_size=14.0, color=fg, template=False
            ) or self._icon
            img_sz = tinted.size()
            iw = min(18.0, float(img_sz.width) or 16.0)
            ih = min(18.0, float(img_sz.height) or 16.0)
            iy = (bounds.size.height - ih) * 0.5
            tinted.drawInRect_fromRect_operation_fraction_(
                Foundation.NSMakeRect(icon_x, iy, iw, ih),
                Foundation.NSZeroRect,
                AppKit.NSCompositingOperationSourceOver,
                1.0,
            )

        attrs = {
            AppKit.NSFontAttributeName: font,
            AppKit.NSForegroundColorAttributeName: fg,
        }
        ns_str = Foundation.NSString.stringWithString_(self._title)
        sz = ns_str.sizeWithAttributes_(attrs)
        ty = (bounds.size.height - sz.height) * 0.5 - 0.5
        ns_str.drawAtPoint_withAttributes_(Foundation.NSMakePoint(40.0, ty), attrs)


def _make_label(
    text: str,
    *,
    size: float = 13.0,
    weight: Any = None,
    color: Any | None = None,
    align: Any = AppKit.NSTextAlignmentLeft,
    single_line: bool = True,
) -> Any:
    lbl = AppKit.NSTextField.labelWithString_(str(text)) if single_line else AppKit.NSTextField.wrappingLabelWithString_(str(text))
    lbl.setEditable_(False)
    lbl.setSelectable_(False)
    lbl.setBezeled_(False)
    lbl.setDrawsBackground_(False)
    wgt = weight if weight is not None else AppKit.NSFontWeightRegular
    lbl.setFont_(AppKit.NSFont.systemFontOfSize_weight_(size, wgt))
    lbl.setTextColor_(color if color is not None else AppKit.NSColor.labelColor())
    lbl.setAlignment_(align)
    if single_line:
        lbl.setUsesSingleLineMode_(True)
        lbl.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
    return lbl


def _make_button(
    title: str,
    target,
    action: str,
    *,
    symbol: str | None = None,
    bezel: Any = AppKit.NSBezelStyleRounded,
    control_size: Any = AppKit.NSControlSizeRegular,
) -> Any:
    btn = AppKit.NSButton.alloc().initWithFrame_(Foundation.NSMakeRect(0.0, 0.0, 90.0, 28.0))
    btn.setTitle_(title)
    btn.setBezelStyle_(bezel)
    btn.setControlSize_(control_size)
    btn.setTarget_(target)
    btn.setAction_(action)
    if symbol:
        img = make_symbol_image(symbol, point_size=12.5, template=True)
        if img is not None:
            btn.setImage_(img)
            btn.setImagePosition_(AppKit.NSImageLeading)
    return btn


# ---- 表格 DataSource / Delegate 适配器 ----


class _VocabTableAdapter(Foundation.NSObject):
    def init(self):
        self = objc.super(_VocabTableAdapter, self).init()
        if self is None:
            return None
        self._items: list[str] = []
        return self

    def setItems_(self, items: list[str]) -> None:
        self._items = list(items)

    def itemAt_(self, row: int) -> str | None:
        if 0 <= row < len(self._items):
            return self._items[row]
        return None

    def numberOfRowsInTableView_(self, tableView) -> int:
        return len(self._items)

    def tableView_objectValueForTableColumn_row_(self, tableView, col, row):
        if 0 <= row < len(self._items):
            return self._items[row]
        return ""


class _CorrectionsTableAdapter(Foundation.NSObject):
    def init(self):
        self = objc.super(_CorrectionsTableAdapter, self).init()
        if self is None:
            return None
        self._items: list[tuple[str, str]] = []
        return self

    def setItems_(self, items: list[tuple[str, str]]) -> None:
        self._items = list(items)

    def itemAt_(self, row: int) -> tuple[str, str] | None:
        if 0 <= row < len(self._items):
            return self._items[row]
        return None

    def numberOfRowsInTableView_(self, tableView) -> int:
        return len(self._items)

    def tableView_objectValueForTableColumn_row_(self, tableView, col, row):
        if 0 <= row < len(self._items):
            ident = str(col.identifier())
            w, c = self._items[row]
            return w if ident == "wrong" else c
        return ""


class _HistoryTableAdapter(Foundation.NSObject):
    def init(self):
        self = objc.super(_HistoryTableAdapter, self).init()
        if self is None:
            return None
        self._items: list[dict[str, Any]] = []
        return self

    def setItems_(self, items: list[dict[str, Any]]) -> None:
        self._items = list(items)

    def itemAt_(self, row: int) -> dict[str, Any] | None:
        if 0 <= row < len(self._items):
            return self._items[row]
        return None

    def numberOfRowsInTableView_(self, tableView) -> int:
        return len(self._items)

    def tableView_objectValueForTableColumn_row_(self, tableView, col, row):
        if not (0 <= row < len(self._items)):
            return ""
        item = self._items[row]
        ident = str(col.identifier())
        if ident == "time":
            ts = str(item.get("time", ""))
            return ts[-8:] if len(ts) >= 8 else ts
        if ident == "draft":
            return str(item.get("draft") or item.get("raw") or item.get("text") or "")
        if ident == "final":
            return str(item.get("text") or "")
        if ident == "elapsed":
            tot = float(item.get("asr_time", 0.0) or 0.0) + float(item.get("llm_time", 0.0) or 0.0)
            return f"{tot:.1f}s" if tot > 0 else "-"
        return ""


class _SettingsDelegate(Foundation.NSObject):
    """承接窗口关闭、按钮点击、控件切换、搜索过滤与定时刷新回调。"""

    def initWithOwner_(self, owner):
        self = objc.super(_SettingsDelegate, self).init()
        if self is None:
            return None
        self._owner = owner
        return self

    def windowWillClose_(self, notification) -> None:
        self._owner._handle_window_will_close()

    def onSelectTab_(self, sender) -> None:
        self._owner.select_tab(int(sender.tag()))

    def onRefreshPermissions_(self, sender) -> None:
        self._owner.refresh_all()

    def onRequestMic_(self, sender) -> None:
        request_microphone_permission(lambda _ok: self._owner.refresh_all())

    def onOpenMicPane_(self, sender) -> None:
        open_privacy_pane("microphone")

    def onRequestAX_(self, sender) -> None:
        request_accessibility_permission()

    def onOpenAXPane_(self, sender) -> None:
        open_privacy_pane("accessibility")

    def onRequestInput_(self, sender) -> None:
        request_input_monitoring_permission()

    def onOpenInputPane_(self, sender) -> None:
        open_privacy_pane("input_monitoring")

    def onSandboxToggle_(self, sender) -> None:
        self._owner._handle_sandbox_toggle()

    def onLanguageChanged_(self, sender) -> None:
        self._owner._handle_language_changed()

    def onHotkeyChanged_(self, sender) -> None:
        self._owner._handle_hotkey_changed()

    def onRecordHotkey_(self, sender) -> None:
        self._owner._toggle_hotkey_capture()

    def onTriggerModeChanged_(self, sender) -> None:
        self._owner._handle_trigger_mode_changed()

    def onDeliveryModeChanged_(self, sender) -> None:
        self._owner._handle_delivery_mode_changed()

    def onStreamingSwitchChanged_(self, sender) -> None:
        self._owner._handle_bool_config_changed("streaming_preview_enabled", sender)

    def onSelfCheckSwitchChanged_(self, sender) -> None:
        self._owner._handle_bool_config_changed("post_process_enabled", sender)

    def onArabicSwitchChanged_(self, sender) -> None:
        self._owner._handle_bool_config_changed("arabic_numerals_enabled", sender)

    def onLaunchAgentSwitchChanged_(self, sender) -> None:
        self._owner._handle_launch_agent_changed(sender)

    def onScreenContextSwitchChanged_(self, sender) -> None:
        self._owner._handle_bool_config_changed("screen_context_discovery_enabled", sender)

    def controlTextDidChange_(self, notification) -> None:
        self._owner._refresh_vocab_table()

    def onVocabSearchChanged_(self, sender) -> None:
        self._owner._refresh_vocab_table()

    def onAddVocab_(self, sender) -> None:
        self._owner._handle_add_vocab()

    def onDeleteVocab_(self, sender) -> None:
        self._owner._handle_delete_vocab()

    def onAddCorrection_(self, sender) -> None:
        self._owner._handle_add_correction()

    def onDeleteCorrection_(self, sender) -> None:
        self._owner._handle_delete_correction()

    def onBackendChanged_(self, sender) -> None:
        self._owner._handle_backend_changed()

    def onModelTierChanged_(self, sender) -> None:
        self._owner._handle_model_tier_changed()

    def onDownloadModel_(self, sender) -> None:
        tag_idx = int(sender.tag())
        if 0 <= tag_idx < len(DOWNLOADABLE_ROW_KEYS):
            self._owner._start_download_by_key(DOWNLOADABLE_ROW_KEYS[tag_idx])

    def onDownloadRecommended_(self, sender) -> None:
        self._owner.select_tab(3)
        self._owner._handle_download_recommended()

    def onCopyHistoryRow_(self, sender) -> None:
        self._owner._handle_copy_history_row()

    def onRefreshHistory_(self, sender) -> None:
        self._owner._refresh_history_table()

    def onClearHistory_(self, sender) -> None:
        self._owner._handle_clear_history()

    def onPermTimer_(self, timer) -> None:
        self._owner._refresh_status_and_permissions()


class SettingsWindowController:
    """原生可视化设置与词库管理中心控制器。"""

    NAV_ITEMS: tuple[tuple[str, str], ...] = (
        ("状态与权限", "checkmark.shield"),
        ("语音与快捷键", "slider.horizontal.3"),
        ("词库与纠错", "book.closed"),
        ("模型与引擎", "cpu"),
        ("识别历史", "clock.arrow.circlepath"),
    )

    def __init__(
        self,
        *,
        get_state: Callable[[], dict[str, Any]],
        get_config: Callable[[], dict[str, Any]],
        update_config: Callable[[dict[str, Any]], dict[str, Any]],
        get_history: Callable[[], list[dict[str, Any]]],
        clear_history: Callable[[], None] | None = None,
        copy_text: Callable[[str], None] | None = None,
        on_sandbox_toggle: Callable[[], None] | None = None,
        on_vocab_changed: Callable[[], None] | None = None,
        on_hotkey_capture_changed: Callable[[bool], None] | None = None,
        on_models_downloaded: Callable[[], None] | None = None,
    ) -> None:
        self._get_state = get_state
        self._get_config = get_config
        self._update_config = update_config
        self._get_history = get_history
        self._clear_history = clear_history
        self._copy_text = copy_text
        self._on_sandbox_toggle = on_sandbox_toggle
        self._on_vocab_changed = on_vocab_changed
        self._on_hotkey_capture_changed = on_hotkey_capture_changed
        self._on_models_downloaded = on_models_downloaded

        self._window = None
        self._delegate = _SettingsDelegate.alloc().initWithOwner_(self)
        self._current_tab = 0
        self._nav_views: list[Any] = []
        self._tab_views: list[Any] = []
        self._perm_timer = None
        self._dl_lock = threading.Lock()
        self._active_dl_key: str | None = None
        self._dl_queue: list[str] = []
        self._downloading_model_keys: set[str] = set()
        self._download_progress: dict[str, tuple[float, float, str]] = {}
        self._download_failed_keys: set[str] = set()
        self._dl_worker_running = False
        self._pending_switch_repo: dict[str, str] = {}
        self._capturing_hotkey = False
        self._hotkey_monitor = None
        self._pending_capture_mod_kc: int | None = None

        self._vocab_adapter = _VocabTableAdapter.alloc().init()
        self._corr_adapter = _CorrectionsTableAdapter.alloc().init()
        self._hist_adapter = _HistoryTableAdapter.alloc().init()

        self._refs: dict[str, Any] = {}
        self._build_window()

    def _build_window(self) -> None:
        win_w, win_h = 880.0, 600.0
        style = (
            AppKit.NSWindowStyleMaskTitled
            | AppKit.NSWindowStyleMaskClosable
            | AppKit.NSWindowStyleMaskMiniaturizable
            | AppKit.NSWindowStyleMaskFullSizeContentView
        )
        win = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            Foundation.NSMakeRect(0.0, 0.0, win_w, win_h),
            style,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        win.setTitle_("xsser输入法")
        win.setTitleVisibility_(AppKit.NSWindowTitleHidden)
        win.setTitlebarAppearsTransparent_(True)
        win.setReleasedWhenClosed_(False)
        win.setDelegate_(self._delegate)
        win.center()

        root = FlippedView.alloc().initWithFrame_(Foundation.NSMakeRect(0.0, 0.0, win_w, win_h))
        win.setContentView_(root)

        sidebar_w = 204.0
        content_w = win_w - sidebar_w

        # 左侧原生毛玻璃导航栏
        sidebar_fx = AppKit.NSVisualEffectView.alloc().initWithFrame_(
            Foundation.NSMakeRect(0.0, 0.0, sidebar_w, win_h)
        )
        sidebar_fx.setMaterial_(AppKit.NSVisualEffectMaterialSidebar)
        sidebar_fx.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
        sidebar_fx.setState_(AppKit.NSVisualEffectStateActive)
        root.addSubview_(sidebar_fx)

        sidebar_content = FlippedView.alloc().initWithFrame_(
            Foundation.NSMakeRect(0.0, 0.0, sidebar_w, win_h)
        )
        sidebar_fx.addSubview_(sidebar_content)

        # 品牌栏（严格仅图标 + 品牌主名称，严禁任何副标题/小字）
        brand_icon_view = AppKit.NSImageView.alloc().initWithFrame_(
            Foundation.NSMakeRect(18.0, 44.0, 24.0, 24.0)
        )
        brand_img = None
        try:
            raw_sym = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(
                "waveform.circle.fill", None
            )
            if raw_sym is not None:
                cfg = AppKit.NSImageSymbolConfiguration.configurationWithPointSize_weight_(
                    21.0, AppKit.NSFontWeightMedium
                )
                pal = AppKit.NSImageSymbolConfiguration.configurationWithPaletteColors_(
                    [AppKit.NSColor.whiteColor(), AppKit.NSColor.controlAccentColor()]
                )
                brand_img = raw_sym.imageWithSymbolConfiguration_(
                    cfg.configurationByApplyingConfiguration_(pal)
                )
                if brand_img is not None:
                    brand_img.setTemplate_(False)
        except Exception:
            brand_img = make_symbol_image("waveform.circle.fill", point_size=21.0, template=True)
        if brand_img is not None:
            brand_icon_view.setImage_(brand_img)
        sidebar_content.addSubview_(brand_icon_view)

        brand_title = _make_label(
            "xsser输入法",
            size=15.0,
            weight=AppKit.NSFontWeightBold,
        )
        brand_title.setFrame_(Foundation.NSMakeRect(48.0, 45.0, 140.0, 22.0))
        sidebar_content.addSubview_(brand_title)

        # 5 项侧栏导航
        nav_y = 90.0
        self._nav_views = []
        for idx, (title, symbol) in enumerate(self.NAV_ITEMS):
            item_v = SidebarNavItemView.alloc().initWithFrame_title_symbol_index_target_action_(
                Foundation.NSMakeRect(8.0, nav_y, sidebar_w - 16.0, 36.0),
                title,
                symbol,
                idx,
                self._delegate,
                "onSelectTab:",
            )
            sidebar_content.addSubview_(item_v)
            self._nav_views.append(item_v)
            nav_y += 40.0

        # 纵向分割线
        v_div = HairlineView.alloc().initWithFrame_(
            Foundation.NSMakeRect(sidebar_w, 0.0, 1.0, win_h)
        )
        root.addSubview_(v_div)

        # 右侧主内容区背景
        right_bg = FlippedView.alloc().initWithFrame_(
            Foundation.NSMakeRect(sidebar_w + 1.0, 0.0, content_w - 1.0, win_h)
        )
        right_bg.setWantsLayer_(True)
        root.addSubview_(right_bg)
        self._right_container = right_bg

        # 构建 5 个页面
        pw = content_w - 1.0
        self._tab_views = [
            self._build_tab_status(pw, win_h),
            self._build_tab_voice(pw, win_h),
            self._build_tab_vocab(pw, win_h),
            self._build_tab_models(pw, win_h),
            self._build_tab_history(pw, win_h),
        ]
        for tv in self._tab_views:
            tv.setHidden_(True)
            right_bg.addSubview_(tv)

        self._window = win
        self.select_tab(0)

    def _build_kpi_card(
        self,
        frame,
        title: str,
        initial_val: str,
        badge_text: str,
        badge_style: str,
    ) -> tuple[Any, Any, Any]:
        """构建严格合规的干净 KPI 指标卡：仅标签 + 紧凑状态徽标 + 核心主数值，绝无副标题。"""
        card = CardView.alloc().initWithFrame_(frame)
        w = frame.size.width

        lbl = _make_label(
            title,
            size=12.0,
            weight=AppKit.NSFontWeightMedium,
            color=AppKit.NSColor.secondaryLabelColor(),
        )
        lbl.setFrame_(Foundation.NSMakeRect(14.0, 13.0, w - 92.0, 18.0))
        card.addSubview_(lbl)

        pill = PillBadgeView.alloc().initWithFrame_(
            Foundation.NSMakeRect(w - 76.0, 11.0, 62.0, 20.0)
        )
        pw = pill.setText_style_(badge_text, badge_style)
        pill.setFrame_(Foundation.NSMakeRect(w - pw - 12.0, 11.0, pw, 20.0))
        card.addSubview_(pill)

        val_lbl = _make_label(
            initial_val,
            size=21.0,
            weight=AppKit.NSFontWeightBold,
        )
        val_lbl.setFrame_(Foundation.NSMakeRect(14.0, 44.0, w - 28.0, 28.0))
        card.addSubview_(val_lbl)

        return card, val_lbl, pill

    def _build_tab_status(self, pw: float, ph: float) -> Any:
        page = FlippedView.alloc().initWithFrame_(Foundation.NSMakeRect(0.0, 0.0, pw, ph))
        pad = 24.0
        inner_w = pw - pad * 2

        # 顶部页面标题（无任何副标题小字）
        hdr = _make_label("状态与权限", size=20.0, weight=AppKit.NSFontWeightBold)
        hdr.setFrame_(Foundation.NSMakeRect(pad, 24.0, 260.0, 28.0))
        page.addSubview_(hdr)

        refresh_btn = _make_button(
            "刷新检测", self._delegate, "onRefreshPermissions:", symbol="arrow.clockwise"
        )
        refresh_btn.setFrame_(Foundation.NSMakeRect(pw - pad - 104.0, 24.0, 104.0, 28.0))
        page.addSubview_(refresh_btn)

        quick_dl_btn = _make_button(
            "下载离线模型", self._delegate, "onDownloadRecommended:", symbol="arrow.down.circle"
        )
        quick_dl_btn.setFrame_(Foundation.NSMakeRect(pw - pad - 236.0, 24.0, 124.0, 28.0))
        quick_dl_btn.setHidden_(True)
        page.addSubview_(quick_dl_btn)
        self._refs["status_quick_dl_btn"] = quick_dl_btn

        # 3 张紧凑 KPI 指标卡
        gap = 12.0
        card_w = (inner_w - gap * 2) / 3.0
        kpi_y = 66.0
        kpi_h = 84.0

        c1, v1, p1 = self._build_kpi_card(
            Foundation.NSMakeRect(pad, kpi_y, card_w, kpi_h),
            "推理引擎",
            "MLX GPU",
            "就绪",
            "green",
        )
        c2, v2, p2 = self._build_kpi_card(
            Foundation.NSMakeRect(pad + card_w + gap, kpi_y, card_w, kpi_h),
            "专属热词",
            "0 条",
            "热加载",
            "indigo",
        )
        c3, v3, p3 = self._build_kpi_card(
            Foundation.NSMakeRect(pad + (card_w + gap) * 2, kpi_y, card_w, kpi_h),
            "累计识别",
            "0 次",
            "本地离线",
            "teal",
        )
        for c in (c1, c2, c3):
            page.addSubview_(c)
        self._refs["kpi_engine_val"] = v1
        self._refs["kpi_engine_pill"] = p1
        self._refs["kpi_vocab_val"] = v2
        self._refs["kpi_vocab_pill"] = p2
        self._refs["kpi_count_val"] = v3
        self._refs["kpi_count_pill"] = p3

        # 中部：macOS 权限就绪检测卡（精简为仅必需的 2 项：麦克风 + 辅助功能，无需多余的输入监控权限）
        perm_y = kpi_y + kpi_h + 16.0
        perm_h = 142.0
        perm_card = CardView.alloc().initWithFrame_(
            Foundation.NSMakeRect(pad, perm_y, inner_w, perm_h)
        )
        page.addSubview_(perm_card)

        perm_title = _make_label("macOS 权限检测", size=14.0, weight=AppKit.NSFontWeightSemibold)
        perm_title.setFrame_(Foundation.NSMakeRect(16.0, 14.0, 200.0, 20.0))
        perm_card.addSubview_(perm_title)

        perm_specs = [
            ("microphone", "麦克风", "mic.fill", "onRequestMic:", "onOpenMicPane:"),
            ("accessibility", "辅助功能", "accessibility", "onRequestAX:", "onOpenAXPane:"),
        ]
        row_y = 46.0
        for idx, (key, label_cn, sym, req_act, open_act) in enumerate(perm_specs):
            if idx > 0:
                div = HairlineView.alloc().initWithFrame_(
                    Foundation.NSMakeRect(16.0, row_y - 1.0, inner_w - 32.0, 1.0)
                )
                perm_card.addSubview_(div)

            icon_v = AppKit.NSImageView.alloc().initWithFrame_(
                Foundation.NSMakeRect(16.0, row_y + 13.0, 18.0, 18.0)
            )
            img = make_symbol_image(sym, point_size=14.0, template=True)
            if img is not None:
                icon_v.setImage_(img)
            perm_card.addSubview_(icon_v)

            rlbl = _make_label(label_cn, size=13.5, weight=AppKit.NSFontWeightMedium)
            rlbl.setFrame_(Foundation.NSMakeRect(42.0, row_y + 12.0, 120.0, 20.0))
            perm_card.addSubview_(rlbl)

            st_pill = PillBadgeView.alloc().initWithFrame_(
                Foundation.NSMakeRect(172.0, row_y + 12.0, 62.0, 20.0)
            )
            st_pill.setText_style_("检测中", "gray")
            perm_card.addSubview_(st_pill)
            self._refs[f"perm_pill_{key}"] = st_pill

            open_btn = _make_button("打开设置", self._delegate, open_act, symbol="gearshape")
            open_btn.setFrame_(Foundation.NSMakeRect(inner_w - 110.0, row_y + 8.0, 94.0, 28.0))
            perm_card.addSubview_(open_btn)

            req_btn = _make_button("请求授权", self._delegate, req_act, symbol="checkmark.shield")
            req_btn.setFrame_(Foundation.NSMakeRect(inner_w - 212.0, row_y + 8.0, 94.0, 28.0))
            perm_card.addSubview_(req_btn)
            self._refs[f"perm_req_{key}"] = req_btn

            row_y += 45.0

        # 底部：实时语音测试沙盒
        sb_y = perm_y + perm_h + 16.0
        sb_h = ph - sb_y - 20.0
        sb_card = CardView.alloc().initWithFrame_(
            Foundation.NSMakeRect(pad, sb_y, inner_w, sb_h)
        )
        page.addSubview_(sb_card)

        sb_title = _make_label("实时语音测试沙盒", size=14.0, weight=AppKit.NSFontWeightSemibold)
        sb_title.setFrame_(Foundation.NSMakeRect(16.0, 14.0, 140.0, 20.0))
        sb_card.addSubview_(sb_title)

        sb_pill = PillBadgeView.alloc().initWithFrame_(
            Foundation.NSMakeRect(156.0, 14.0, 64.0, 20.0)
        )
        sb_pill.setText_style_("待命", "gray")
        sb_card.addSubview_(sb_pill)
        self._refs["sandbox_pill"] = sb_pill

        sb_btn = _make_button("开始测试录音", self._delegate, "onSandboxToggle:", symbol="mic.fill")
        sb_btn.setFrame_(Foundation.NSMakeRect(inner_w - 148.0, 10.0, 132.0, 28.0))
        sb_card.addSubview_(sb_btn)
        self._refs["sandbox_btn"] = sb_btn

        col_gap = 12.0
        box_w = (inner_w - 32.0 - col_gap) * 0.5
        box_y = 48.0
        box_h = max(92.0, sb_h - box_y - 16.0)

        for col_idx, (title_cn, ref_key, pill_key) in enumerate(
            [("实时初稿", "sandbox_draft", None), ("自检终稿", "sandbox_final", "sandbox_corrected_pill")]
        ):
            bx = 16.0 + col_idx * (box_w + col_gap)
            box_hdr = _make_label(
                title_cn,
                size=12.0,
                weight=AppKit.NSFontWeightMedium,
                color=AppKit.NSColor.secondaryLabelColor(),
            )
            box_hdr.setFrame_(Foundation.NSMakeRect(bx, box_y, 80.0, 18.0))
            sb_card.addSubview_(box_hdr)

            if pill_key:
                cpill = PillBadgeView.alloc().initWithFrame_(
                    Foundation.NSMakeRect(bx + box_w - 78.0, box_y - 1.0, 78.0, 19.0)
                )
                cpill.setText_style_("已自动更正", "teal")
                cpill.setHidden_(True)
                sb_card.addSubview_(cpill)
                self._refs[pill_key] = cpill

            scroll = AppKit.NSScrollView.alloc().initWithFrame_(
                Foundation.NSMakeRect(bx, box_y + 22.0, box_w, box_h - 22.0)
            )
            scroll.setHasVerticalScroller_(True)
            scroll.setBorderType_(AppKit.NSBezelBorder)
            tv = AppKit.NSTextView.alloc().initWithFrame_(
                Foundation.NSMakeRect(0.0, 0.0, box_w - 4.0, box_h - 26.0)
            )
            tv.setEditable_(False)
            tv.setSelectable_(True)
            tv.setFont_(AppKit.NSFont.systemFontOfSize_weight_(13.0, AppKit.NSFontWeightRegular))
            tv.setTextContainerInset_(Foundation.NSMakeSize(6.0, 6.0))
            scroll.setDocumentView_(tv)
            sb_card.addSubview_(scroll)
            self._refs[ref_key] = tv

        return page

    def _build_tab_voice(self, pw: float, ph: float) -> Any:
        page = FlippedView.alloc().initWithFrame_(Foundation.NSMakeRect(0.0, 0.0, pw, ph))
        pad = 24.0
        inner_w = pw - pad * 2

        hdr = _make_label("语音与快捷键", size=20.0, weight=AppKit.NSFontWeightBold)
        hdr.setFrame_(Foundation.NSMakeRect(pad, 24.0, 260.0, 28.0))
        page.addSubview_(hdr)

        row_h = 52.0
        rows_count = 8
        card = CardView.alloc().initWithFrame_(
            Foundation.NSMakeRect(pad, 68.0, inner_w, row_h * rows_count + 8.0)
        )
        page.addSubview_(card)

        def _add_row_label(idx: int, title: str) -> float:
            ry = 4.0 + idx * row_h
            if idx > 0:
                div = HairlineView.alloc().initWithFrame_(
                    Foundation.NSMakeRect(16.0, ry, inner_w - 32.0, 1.0)
                )
                card.addSubview_(div)
            lbl = _make_label(title, size=13.5, weight=AppKit.NSFontWeightMedium)
            lbl.setFrame_(Foundation.NSMakeRect(18.0, ry + 16.0, 220.0, 20.0))
            card.addSubview_(lbl)
            return ry

        # 0. 识别语种
        ry = _add_row_label(0, "识别语种")
        lang_pop = AppKit.NSPopUpButton.alloc().initWithFrame_pullsDown_(
            Foundation.NSMakeRect(inner_w - 208.0, ry + 13.0, 190.0, 26.0), False
        )
        for _code, menu_name, _badge in LANGUAGE_OPTIONS:
            lang_pop.addItemWithTitle_(menu_name)
        lang_pop.setTarget_(self._delegate)
        lang_pop.setAction_("onLanguageChanged:")
        card.addSubview_(lang_pop)
        self._refs["voice_lang_pop"] = lang_pop

        # 1. 全局触发按键（预设选单 + 自由录制任意单键/功能键/组合键）
        ry = _add_row_label(1, "触发按键")
        hk_pop = AppKit.NSPopUpButton.alloc().initWithFrame_pullsDown_(
            Foundation.NSMakeRect(inner_w - 344.0, ry + 13.0, 186.0, 26.0), False
        )
        for kc in HOTKEY_CODES_ORDER:
            hk_pop.addItemWithTitle_(HOTKEY_NAMES.get(kc, f"Key {kc}"))
        hk_pop.setTarget_(self._delegate)
        hk_pop.setAction_("onHotkeyChanged:")
        card.addSubview_(hk_pop)
        self._refs["voice_hotkey_pop"] = hk_pop

        rec_hk_btn = _make_button("录制按键", self._delegate, "onRecordHotkey:", symbol="record.circle")
        rec_hk_btn.setFrame_(Foundation.NSMakeRect(inner_w - 150.0, ry + 12.0, 132.0, 28.0))
        card.addSubview_(rec_hk_btn)
        self._refs["voice_hotkey_rec_btn"] = rec_hk_btn

        # 2. 触发方式（按住松开结束 vs 按一下开始再按停止）
        ry = _add_row_label(2, "触发方式")
        trig_seg = AppKit.NSSegmentedControl.segmentedControlWithLabels_trackingMode_target_action_(
            ["按住说话·松开结束", "按一下开·再按停止"],
            AppKit.NSSegmentSwitchTrackingSelectOne,
            self._delegate,
            "onTriggerModeChanged:",
        )
        trig_seg.setFrame_(Foundation.NSMakeRect(inner_w - 294.0, ry + 13.0, 276.0, 26.0))
        card.addSubview_(trig_seg)
        self._refs["voice_trigger_seg"] = trig_seg

        # 3. 上屏方式
        ry = _add_row_label(3, "上屏方式")
        deliv_seg = AppKit.NSSegmentedControl.segmentedControlWithLabels_trackingMode_target_action_(
            ["自动识别后上屏", "智能双段式"],
            AppKit.NSSegmentSwitchTrackingSelectOne,
            self._delegate,
            "onDeliveryModeChanged:",
        )
        deliv_seg.setFrame_(Foundation.NSMakeRect(inner_w - 268.0, ry + 13.0, 250.0, 26.0))
        card.addSubview_(deliv_seg)
        self._refs["voice_delivery_seg"] = deliv_seg

        # 4~7 开关组
        switch_rows = [
            (4, "边说边实时展示文字", "voice_sw_streaming", "onStreamingSwitchChanged:"),
            (5, "全文纠错", "voice_sw_selfcheck", "onSelfCheckSwitchChanged:"),
            (6, "阿拉伯数字规范化", "voice_sw_arabic", "onArabicSwitchChanged:"),
            (7, "登录时自动启动", "voice_sw_launchagent", "onLaunchAgentSwitchChanged:"),
        ]
        for idx, title, ref_key, act in switch_rows:
            ry = _add_row_label(idx, title)
            sw = AppKit.NSSwitch.alloc().initWithFrame_(
                Foundation.NSMakeRect(inner_w - 58.0, ry + 14.0, 40.0, 24.0)
            )
            sw.setTarget_(self._delegate)
            sw.setAction_(act)
            card.addSubview_(sw)
            self._refs[ref_key] = sw

        return page

    def _build_tab_vocab(self, pw: float, ph: float) -> Any:
        page = FlippedView.alloc().initWithFrame_(Foundation.NSMakeRect(0.0, 0.0, pw, ph))
        pad = 24.0
        inner_w = pw - pad * 2

        hdr = _make_label("词库与纠错", size=20.0, weight=AppKit.NSFontWeightBold)
        hdr.setFrame_(Foundation.NSMakeRect(pad, 24.0, 260.0, 28.0))
        page.addSubview_(hdr)

        # 顶部开关卡：屏幕上下文自动识词
        top_card = CardView.alloc().initWithFrame_(
            Foundation.NSMakeRect(pad, 64.0, inner_w, 48.0)
        )
        page.addSubview_(top_card)

        sc_lbl = _make_label("屏幕上下文自动识词", size=13.5, weight=AppKit.NSFontWeightMedium)
        sc_lbl.setFrame_(Foundation.NSMakeRect(16.0, 14.0, 220.0, 20.0))
        top_card.addSubview_(sc_lbl)

        sc_sw = AppKit.NSSwitch.alloc().initWithFrame_(
            Foundation.NSMakeRect(inner_w - 56.0, 12.0, 40.0, 24.0)
        )
        sc_sw.setTarget_(self._delegate)
        sc_sw.setAction_("onScreenContextSwitchChanged:")
        top_card.addSubview_(sc_sw)
        self._refs["vocab_sw_screen_ctx"] = sc_sw

        # 上半区：专属热词管理
        v_card_y = 124.0
        v_card_h = 218.0
        v_card = CardView.alloc().initWithFrame_(
            Foundation.NSMakeRect(pad, v_card_y, inner_w, v_card_h)
        )
        page.addSubview_(v_card)

        v_title = _make_label("专属热词", size=14.0, weight=AppKit.NSFontWeightSemibold)
        v_title.setFrame_(Foundation.NSMakeRect(16.0, 13.0, 90.0, 20.0))
        v_card.addSubview_(v_title)

        v_pill = PillBadgeView.alloc().initWithFrame_(
            Foundation.NSMakeRect(92.0, 13.0, 56.0, 20.0)
        )
        v_pill.setText_style_("0 条", "indigo")
        v_card.addSubview_(v_pill)
        self._refs["vocab_count_pill"] = v_pill

        search_field = AppKit.NSSearchField.alloc().initWithFrame_(
            Foundation.NSMakeRect(inner_w - 196.0, 11.0, 180.0, 24.0)
        )
        search_field.setPlaceholderString_("搜索热词")
        search_field.setDelegate_(self._delegate)
        search_field.setTarget_(self._delegate)
        search_field.setAction_("onVocabSearchChanged:")
        v_card.addSubview_(search_field)
        self._refs["vocab_search"] = search_field

        # 输入新增栏
        v_input = AppKit.NSTextField.alloc().initWithFrame_(
            Foundation.NSMakeRect(16.0, 44.0, inner_w - 224.0, 26.0)
        )
        v_input.setPlaceholderString_("输入新热词，如 DMIT / ByteVirt")
        v_input.setBezeled_(True)
        v_input.setBezelStyle_(AppKit.NSTextFieldRoundedBezel)
        v_card.addSubview_(v_input)
        self._refs["vocab_input"] = v_input

        v_add_btn = _make_button("新增", self._delegate, "onAddVocab:", symbol="plus")
        v_add_btn.setFrame_(Foundation.NSMakeRect(inner_w - 200.0, 43.0, 76.0, 28.0))
        v_card.addSubview_(v_add_btn)

        v_del_btn = _make_button("删除选中", self._delegate, "onDeleteVocab:", symbol="trash")
        v_del_btn.setFrame_(Foundation.NSMakeRect(inner_w - 118.0, 43.0, 102.0, 28.0))
        v_card.addSubview_(v_del_btn)

        # 热词表格
        v_scroll = AppKit.NSScrollView.alloc().initWithFrame_(
            Foundation.NSMakeRect(16.0, 78.0, inner_w - 32.0, v_card_h - 90.0)
        )
        v_scroll.setHasVerticalScroller_(True)
        v_scroll.setBorderType_(AppKit.NSBezelBorder)
        v_table = AppKit.NSTableView.alloc().initWithFrame_(
            Foundation.NSMakeRect(0.0, 0.0, inner_w - 34.0, v_card_h - 92.0)
        )
        v_col = AppKit.NSTableColumn.alloc().initWithIdentifier_("term")
        v_col.setTitle_("热词条目")
        v_col.setWidth_(inner_w - 54.0)
        v_col.setEditable_(False)
        v_table.addTableColumn_(v_col)
        v_table.setUsesAlternatingRowBackgroundColors_(True)
        v_table.setRowHeight_(24.0)
        v_table.setDataSource_(self._vocab_adapter)
        v_scroll.setDocumentView_(v_table)
        v_card.addSubview_(v_scroll)
        self._refs["vocab_table"] = v_table

        # 下半区：同音误听纠错规则管理
        c_card_y = v_card_y + v_card_h + 12.0
        c_card_h = ph - c_card_y - 18.0
        c_card = CardView.alloc().initWithFrame_(
            Foundation.NSMakeRect(pad, c_card_y, inner_w, c_card_h)
        )
        page.addSubview_(c_card)

        c_title = _make_label("同音误听纠错规则", size=14.0, weight=AppKit.NSFontWeightSemibold)
        c_title.setFrame_(Foundation.NSMakeRect(16.0, 13.0, 140.0, 20.0))
        c_card.addSubview_(c_title)

        c_pill = PillBadgeView.alloc().initWithFrame_(
            Foundation.NSMakeRect(148.0, 13.0, 56.0, 20.0)
        )
        c_pill.setText_style_("0 条", "teal")
        c_card.addSubview_(c_pill)
        self._refs["corr_count_pill"] = c_pill

        field_w = (inner_w - 278.0) * 0.5
        c_wrong = AppKit.NSTextField.alloc().initWithFrame_(
            Foundation.NSMakeRect(16.0, 44.0, field_w, 26.0)
        )
        c_wrong.setPlaceholderString_("误识别词，如 迪米特")
        c_wrong.setBezeled_(True)
        c_wrong.setBezelStyle_(AppKit.NSTextFieldRoundedBezel)
        c_card.addSubview_(c_wrong)
        self._refs["corr_wrong_input"] = c_wrong

        arrow_icon = AppKit.NSImageView.alloc().initWithFrame_(
            Foundation.NSMakeRect(16.0 + field_w + 8.0, 49.0, 16.0, 16.0)
        )
        arr_img = make_symbol_image("arrow.right", point_size=12.0, template=True)
        if arr_img is not None:
            arrow_icon.setImage_(arr_img)
        c_card.addSubview_(arrow_icon)

        c_right = AppKit.NSTextField.alloc().initWithFrame_(
            Foundation.NSMakeRect(16.0 + field_w + 32.0, 44.0, field_w, 26.0)
        )
        c_right.setPlaceholderString_("正确写法，如 DMIT")
        c_right.setBezeled_(True)
        c_right.setBezelStyle_(AppKit.NSTextFieldRoundedBezel)
        c_card.addSubview_(c_right)
        self._refs["corr_right_input"] = c_right

        c_add_btn = _make_button("新增规则", self._delegate, "onAddCorrection:", symbol="plus")
        c_add_btn.setFrame_(Foundation.NSMakeRect(inner_w - 224.0, 43.0, 100.0, 28.0))
        c_card.addSubview_(c_add_btn)

        c_del_btn = _make_button("删除选中", self._delegate, "onDeleteCorrection:", symbol="trash")
        c_del_btn.setFrame_(Foundation.NSMakeRect(inner_w - 118.0, 43.0, 102.0, 28.0))
        c_card.addSubview_(c_del_btn)

        c_scroll = AppKit.NSScrollView.alloc().initWithFrame_(
            Foundation.NSMakeRect(16.0, 78.0, inner_w - 32.0, max(96.0, c_card_h - 90.0))
        )
        c_scroll.setHasVerticalScroller_(True)
        c_scroll.setBorderType_(AppKit.NSBezelBorder)
        c_table = AppKit.NSTableView.alloc().initWithFrame_(
            Foundation.NSMakeRect(0.0, 0.0, inner_w - 34.0, max(94.0, c_card_h - 92.0))
        )
        col_w = (inner_w - 56.0) * 0.5
        col1 = AppKit.NSTableColumn.alloc().initWithIdentifier_("wrong")
        col1.setTitle_("误识别词")
        col1.setWidth_(col_w)
        col1.setEditable_(False)
        col2 = AppKit.NSTableColumn.alloc().initWithIdentifier_("correct")
        col2.setTitle_("正确写法")
        col2.setWidth_(col_w)
        col2.setEditable_(False)
        c_table.addTableColumn_(col1)
        c_table.addTableColumn_(col2)
        c_table.setUsesAlternatingRowBackgroundColors_(True)
        c_table.setRowHeight_(24.0)
        c_table.setDataSource_(self._corr_adapter)
        c_scroll.setDocumentView_(c_table)
        c_card.addSubview_(c_scroll)
        self._refs["corr_table"] = c_table

        return page

    def _build_tab_models(self, pw: float, ph: float) -> Any:
        page = FlippedView.alloc().initWithFrame_(Foundation.NSMakeRect(0.0, 0.0, pw, ph))
        pad = 24.0
        inner_w = pw - pad * 2

        hdr = _make_label("模型与引擎", size=20.0, weight=AppKit.NSFontWeightBold)
        hdr.setFrame_(Foundation.NSMakeRect(pad, 24.0, 260.0, 28.0))
        page.addSubview_(hdr)

        rec_dl_btn = _make_button(
            "一键下载基础模型",
            self._delegate,
            "onDownloadRecommended:",
            symbol="arrow.down.circle.fill",
        )
        rec_dl_btn.setFrame_(Foundation.NSMakeRect(pw - pad - 152.0, 24.0, 152.0, 28.0))
        rec_dl_btn.setHidden_(True)
        page.addSubview_(rec_dl_btn)
        self._refs["btn_dl_recommended"] = rec_dl_btn

        # 硬件概览 2 张干净 KPI 指标卡
        gap = 12.0
        hw_w = (inner_w - gap) * 0.5
        c_arch, v_arch, p_arch = self._build_kpi_card(
            Foundation.NSMakeRect(pad, 66.0, hw_w, 84.0),
            "处理器架构",
            "Apple Silicon",
            "ARM64",
            "indigo",
        )
        c_ram, v_ram, p_ram = self._build_kpi_card(
            Foundation.NSMakeRect(pad + hw_w + gap, 66.0, hw_w, 84.0),
            "物理内存",
            "16.0 GB",
            "推荐 MLX",
            "teal",
        )
        page.addSubview_(c_arch)
        page.addSubview_(c_ram)
        self._refs["hw_arch_val"] = v_arch
        self._refs["hw_arch_pill"] = p_arch
        self._refs["hw_ram_val"] = v_ram
        self._refs["hw_ram_pill"] = p_ram

        # 后端与档位选择卡
        cfg_y = 166.0
        cfg_card = CardView.alloc().initWithFrame_(
            Foundation.NSMakeRect(pad, cfg_y, inner_w, 108.0)
        )
        page.addSubview_(cfg_card)

        b_lbl = _make_label("推理引擎后端", size=13.5, weight=AppKit.NSFontWeightMedium)
        b_lbl.setFrame_(Foundation.NSMakeRect(16.0, 17.0, 160.0, 20.0))
        cfg_card.addSubview_(b_lbl)

        backend_seg = AppKit.NSSegmentedControl.segmentedControlWithLabels_trackingMode_target_action_(
            ["自动匹配", "Apple MLX", "通用 ONNX+GGUF"],
            AppKit.NSSegmentSwitchTrackingSelectOne,
            self._delegate,
            "onBackendChanged:",
        )
        backend_seg.setFrame_(Foundation.NSMakeRect(inner_w - 344.0, 14.0, 328.0, 26.0))
        cfg_card.addSubview_(backend_seg)
        self._refs["model_backend_seg"] = backend_seg

        div = HairlineView.alloc().initWithFrame_(
            Foundation.NSMakeRect(16.0, 54.0, inner_w - 32.0, 1.0)
        )
        cfg_card.addSubview_(div)

        t_lbl = _make_label("自检纠错模型（自选）", size=13.5, weight=AppKit.NSFontWeightMedium)
        t_lbl.setFrame_(Foundation.NSMakeRect(16.0, 71.0, 175.0, 20.0))
        cfg_card.addSubview_(t_lbl)

        tier_pop = AppKit.NSPopUpButton.alloc().initWithFrame_pullsDown_(
            Foundation.NSMakeRect(inner_w - 344.0, 67.0, 328.0, 28.0), False
        )
        for _mkey, mlabel, _repo_id, _rel_dir in SELECTABLE_LLM_MODELS:
            tier_pop.addItemWithTitle_(mlabel)
        tier_pop.setTarget_(self._delegate)
        tier_pop.setAction_("onModelTierChanged:")
        cfg_card.addSubview_(tier_pop)
        self._refs["model_tier_pop"] = tier_pop

        # 本地离线模型就绪与按需下载清单卡
        list_y = cfg_y + 124.0
        list_h = ph - list_y - 20.0
        list_card = CardView.alloc().initWithFrame_(
            Foundation.NSMakeRect(pad, list_y, inner_w, list_h)
        )
        page.addSubview_(list_card)

        lt = _make_label("模型清单与按需下载", size=14.0, weight=AppKit.NSFontWeightSemibold)
        lt.setFrame_(Foundation.NSMakeRect(16.0, 14.0, 220.0, 20.0))
        list_card.addSubview_(lt)

        model_rows = [
            ("mlx_asr", "Qwen3-ASR-1.7B 语音主模型 (~3.5GB)", "MLX", 0),
            ("mlx_0_8b", "Qwen3.5-0.8B 超轻纠错 (~0.6GB)", "MLX", 1),
            ("mlx_2b", "Qwen3.5-2B 轻量纠错 (~1.6GB)", "MLX", 2),
            ("mlx_4b", "Qwen3.5-4B 极速纠错 (~2.8GB 默认)", "MLX", 3),
            ("mlx_9b", "Qwen3.5-9B 增强纠错 (~5.6GB)", "MLX", 4),
            ("mlx_3_6_27b", "Qwen3.6-27B 专业纠错 (~15GB)", "MLX", 5),
            ("mlx_3_8_27b", "Qwen3.8-27B 旗舰纠错 (~15GB 最新)", "MLX", 6),
            ("onnx_gguf", "Intel 跨芯 Qwen3-ASR + Qwen3.5-4B", "ONNX+GGUF", 7),
        ]
        ry = 38.0
        row_h = 30.0
        for idx, (mkey, mname, mtag, dl_idx) in enumerate(model_rows):
            if idx > 0:
                d = HairlineView.alloc().initWithFrame_(
                    Foundation.NSMakeRect(16.0, ry - 1.0, inner_w - 32.0, 1.0)
                )
                list_card.addSubview_(d)

            mlbl = _make_label(mname, size=12.8, weight=AppKit.NSFontWeightMedium)
            mlbl.setFrame_(Foundation.NSMakeRect(16.0, ry + 5.0, 248.0, 19.0))
            list_card.addSubview_(mlbl)

            tpill = PillBadgeView.alloc().initWithFrame_(
                Foundation.NSMakeRect(268.0, ry + 5.0, 84.0, 20.0)
            )
            tpill.setText_style_(mtag, "indigo" if mtag == "MLX" else "gray")
            list_card.addSubview_(tpill)

            spill = PillBadgeView.alloc().initWithFrame_(
                Foundation.NSMakeRect(inner_w - 86.0, ry + 5.0, 70.0, 20.0)
            )
            spill.setText_style_("检测中", "gray")
            list_card.addSubview_(spill)
            self._refs[f"model_pill_{mkey}"] = spill

            if dl_idx is not None:
                dl_btn = _make_button(
                    "一键下载",
                    self._delegate,
                    "onDownloadModel:",
                    symbol="arrow.down.circle",
                )
                dl_btn.setTag_(dl_idx)
                dl_btn.setFrame_(Foundation.NSMakeRect(inner_w - 220.0, ry + 2.0, 102.0, 25.0))
                dl_btn.setHidden_(True)
                list_card.addSubview_(dl_btn)
                self._refs[f"btn_dl_{mkey}"] = dl_btn

                prog = AppKit.NSProgressIndicator.alloc().initWithFrame_(
                    Foundation.NSMakeRect(inner_w - 224.0, ry + 7.0, 100.0, 16.0)
                )
                prog.setStyle_(AppKit.NSProgressIndicatorStyleBar)
                prog.setIndeterminate_(False)
                prog.setMinValue_(0.0)
                prog.setMaxValue_(100.0)
                prog.setDoubleValue_(0.0)
                prog.setHidden_(True)
                list_card.addSubview_(prog)
                self._refs[f"prog_dl_{mkey}"] = prog

            ry += row_h

        return page

    def _build_tab_history(self, pw: float, ph: float) -> Any:
        page = FlippedView.alloc().initWithFrame_(Foundation.NSMakeRect(0.0, 0.0, pw, ph))
        pad = 24.0
        inner_w = pw - pad * 2

        hdr = _make_label("识别历史", size=20.0, weight=AppKit.NSFontWeightBold)
        hdr.setFrame_(Foundation.NSMakeRect(pad, 24.0, 160.0, 28.0))
        page.addSubview_(hdr)

        copied_pill = PillBadgeView.alloc().initWithFrame_(
            Foundation.NSMakeRect(pad + 100.0, 28.0, 62.0, 20.0)
        )
        copied_pill.setText_style_("已复制", "green")
        copied_pill.setHidden_(True)
        page.addSubview_(copied_pill)
        self._refs["hist_copied_pill"] = copied_pill

        clear_btn = _make_button("清空历史", self._delegate, "onClearHistory:", symbol="trash")
        clear_btn.setFrame_(Foundation.NSMakeRect(pw - pad - 96.0, 24.0, 96.0, 28.0))
        page.addSubview_(clear_btn)

        refresh_btn = _make_button("刷新", self._delegate, "onRefreshHistory:", symbol="arrow.clockwise")
        refresh_btn.setFrame_(Foundation.NSMakeRect(pw - pad - 176.0, 24.0, 74.0, 28.0))
        page.addSubview_(refresh_btn)

        copy_btn = _make_button("复制终稿", self._delegate, "onCopyHistoryRow:", symbol="doc.on.doc")
        copy_btn.setFrame_(Foundation.NSMakeRect(pw - pad - 282.0, 24.0, 100.0, 28.0))
        page.addSubview_(copy_btn)

        card = CardView.alloc().initWithFrame_(
            Foundation.NSMakeRect(pad, 66.0, inner_w, ph - 86.0)
        )
        page.addSubview_(card)

        scroll = AppKit.NSScrollView.alloc().initWithFrame_(
            Foundation.NSMakeRect(12.0, 12.0, inner_w - 24.0, ph - 110.0)
        )
        scroll.setHasVerticalScroller_(True)
        scroll.setBorderType_(AppKit.NSBezelBorder)
        table = AppKit.NSTableView.alloc().initWithFrame_(
            Foundation.NSMakeRect(0.0, 0.0, inner_w - 26.0, ph - 112.0)
        )
        cols_spec = [
            ("time", "时间", 68.0),
            ("draft", "初稿", 214.0),
            ("final", "自检更正终稿", 224.0),
            ("elapsed", "耗时", 58.0),
        ]
        for ident, title, cw in cols_spec:
            col = AppKit.NSTableColumn.alloc().initWithIdentifier_(ident)
            col.setTitle_(title)
            col.setWidth_(cw)
            col.setEditable_(False)
            table.addTableColumn_(col)
        table.setColumnAutoresizingStyle_(AppKit.NSTableViewUniformColumnAutoresizingStyle)
        table.setUsesAlternatingRowBackgroundColors_(True)
        table.setRowHeight_(28.0)
        table.setDataSource_(self._hist_adapter)
        table.setTarget_(self._delegate)
        table.setDoubleAction_("onCopyHistoryRow:")
        scroll.setDocumentView_(table)
        card.addSubview_(scroll)
        self._refs["hist_table"] = table

        return page

    # ---- 窗口显隐与生命周期 ----

    def select_tab(self, index: int) -> None:
        self._stop_hotkey_capture()
        idx = max(0, min(len(self._tab_views) - 1, int(index)))
        self._current_tab = idx
        for i, nav in enumerate(self._nav_views):
            nav.setSelected_(i == idx)
        for i, tv in enumerate(self._tab_views):
            tv.setHidden_(i != idx)
        self.refresh_all()

    def show(self, initial_tab: int | None = None) -> None:
        def _do() -> None:
            if initial_tab is not None:
                self.select_tab(initial_tab)
            else:
                self.refresh_all()
            app = AppKit.NSApplication.sharedApplication()
            app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyRegular)
            app.activateIgnoringOtherApps_(True)
            self._window.makeKeyAndOrderFront_(None)
            self._start_perm_timer()

        if Foundation.NSThread.isMainThread():
            _do()
        else:
            AppHelper.callAfter(_do)

    def _start_perm_timer(self) -> None:
        if self._perm_timer is not None:
            return
        timer = Foundation.NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            1.5, self._delegate, "onPermTimer:", None, True
        )
        Foundation.NSRunLoop.mainRunLoop().addTimer_forMode_(
            timer, Foundation.NSRunLoopCommonModes
        )
        self._perm_timer = timer

    def _stop_perm_timer(self) -> None:
        if self._perm_timer is not None:
            try:
                self._perm_timer.invalidate()
            except Exception:
                pass
            self._perm_timer = None

    def _handle_window_will_close(self) -> None:
        self._stop_hotkey_capture()
        self._stop_perm_timer()
        try:
            app = AppKit.NSApplication.sharedApplication()
            app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
        except Exception:
            pass

    def window_number(self) -> int:
        if self._window is None:
            return -1
        return int(self._window.windowNumber())

    def close(self) -> None:
        if self._window is not None:
            self._window.orderOut_(None)
            self._handle_window_will_close()

    # ---- 实时数据刷新 ----

    def refresh_all(self) -> None:
        self._refresh_status_and_permissions()
        self._refresh_voice_controls()
        self._refresh_vocab_table()
        self._refresh_corrections_table()
        self._refresh_models_tab()
        self._refresh_history_table()

    def _set_pill_right_aligned(self, pill: Any, text: str, style: str, right_x: float, y: float) -> None:
        w = pill.setText_style_(text, style)
        pill.setFrame_(Foundation.NSMakeRect(right_x - w, y, w, 20.0))

    def _refresh_status_and_permissions(self) -> None:
        state = self._get_state() or {}
        status = str(state.get("status", "ready"))
        backend_label = str(state.get("backend_label", "MLX GPU"))
        vocab_count = int(state.get("vocab_count", 0))
        total_history = int(state.get("history_total", len(self._get_history() or [])))

        self._refs["kpi_engine_val"].setStringValue_(backend_label)
        st_map = {
            "ready": ("运行中", "green"),
            "recording": ("录音中", "red"),
            "checking": ("自检中", "indigo"),
            "transcribing": ("识别中", "indigo"),
            "loading": ("加载中", "indigo"),
            "needs_permission": ("待授权", "orange"),
        }
        st_txt, st_col = st_map.get(status, ("就绪", "green"))
        p1 = self._refs["kpi_engine_pill"]
        p1_parent_w = p1.superview().bounds().size.width
        self._set_pill_right_aligned(p1, st_txt, st_col, p1_parent_w - 12.0, 11.0)

        self._refs["kpi_vocab_val"].setStringValue_(f"{vocab_count} 条")
        self._refs["kpi_count_val"].setStringValue_(f"{total_history} 次")

        perms = get_all_permissions_status()
        for key in ("microphone", "accessibility"):
            ok = bool(perms.get(key, False))
            pill = self._refs[f"perm_pill_{key}"]
            pw = pill.setText_style_("已授权" if ok else "待授权", "green" if ok else "orange")
            f = pill.frame()
            pill.setFrame_(Foundation.NSMakeRect(f.origin.x, f.origin.y, pw, 20.0))
            self._refs[f"perm_req_{key}"].setEnabled_(not ok)

        quick_dl = self._refs.get("status_quick_dl_btn")
        if quick_dl is not None:
            missing_req = self._compute_missing_base_keys()
            quick_dl.setHidden_(len(missing_req) == 0)

    def _refresh_voice_controls(self) -> None:
        cfg = self._get_config() or {}
        cur_lang = cfg.get("language")
        cur_lang_norm = str(cur_lang).strip().lower() if cur_lang else None
        lang_idx = 0
        for idx, (code, _name, _badge) in enumerate(LANGUAGE_OPTIONS):
            if code == cur_lang_norm:
                lang_idx = idx
                break
        self._refs["voice_lang_pop"].selectItemAtIndex_(lang_idx)

        kc = int(cfg.get("hotkey_keycode", 61))
        mods = normalize_hotkey_modifiers(int(cfg.get("hotkey_modifiers", 0)))
        hk_pop = self._refs["voice_hotkey_pop"]
        while hk_pop.numberOfItems() > len(HOTKEY_CODES_ORDER):
            hk_pop.removeItemAtIndex_(hk_pop.numberOfItems() - 1)
        if mods == 0 and kc in HOTKEY_CODES_ORDER:
            hk_idx = HOTKEY_CODES_ORDER.index(kc)
            hk_pop.selectItemAtIndex_(hk_idx)
        else:
            custom_title = f"自定义：{hotkey_label(kc, mods)}"
            hk_pop.addItemWithTitle_(custom_title)
            hk_pop.selectItemAtIndex_(hk_pop.numberOfItems() - 1)

        trig = str(cfg.get("trigger_mode", "hold")).lower()
        self._refs["voice_trigger_seg"].setSelectedSegment_(1 if trig == "toggle" else 0)

        deliv = str(cfg.get("delivery_mode", "after_check")).lower()
        self._refs["voice_delivery_seg"].setSelectedSegment_(1 if deliv == "smart_two_phase" else 0)

        self._refs["voice_sw_streaming"].setState_(
            AppKit.NSControlStateValueOn if cfg.get("streaming_preview_enabled", True) else AppKit.NSControlStateValueOff
        )
        self._refs["voice_sw_selfcheck"].setState_(
            AppKit.NSControlStateValueOn if cfg.get("post_process_enabled", True) else AppKit.NSControlStateValueOff
        )
        self._refs["voice_sw_arabic"].setState_(
            AppKit.NSControlStateValueOn if cfg.get("arabic_numerals_enabled", True) else AppKit.NSControlStateValueOff
        )
        self._refs["voice_sw_launchagent"].setState_(
            AppKit.NSControlStateValueOn if is_launch_agent_enabled() else AppKit.NSControlStateValueOff
        )
        self._refs["vocab_sw_screen_ctx"].setState_(
            AppKit.NSControlStateValueOn
            if cfg.get("screen_context_discovery_enabled", True)
            else AppKit.NSControlStateValueOff
        )

    def _refresh_vocab_table(self) -> None:
        vp = runtime_paths.get_vocab_path()
        all_terms = load_vocab_terms(vp)
        query = str(self._refs["vocab_search"].stringValue() or "").strip().lower()
        filtered = [t for t in all_terms if (not query or query in t.lower())]
        self._vocab_adapter.setItems_(filtered)
        self._refs["vocab_table"].reloadData()

        pill = self._refs["vocab_count_pill"]
        pw = pill.setText_style_(f"{len(all_terms)} 条", "indigo")
        f = pill.frame()
        pill.setFrame_(Foundation.NSMakeRect(f.origin.x, f.origin.y, pw, 20.0))

    def _refresh_corrections_table(self) -> None:
        cp = runtime_paths.get_corrections_path()
        rules = load_correction_rules(cp)
        self._corr_adapter.setItems_(rules)
        self._refs["corr_table"].reloadData()

        pill = self._refs["corr_count_pill"]
        pw = pill.setText_style_(f"{len(rules)} 条", "teal")
        f = pill.frame()
        pill.setFrame_(Foundation.NSMakeRect(f.origin.x, f.origin.y, pw, 20.0))

    def _refresh_models_tab(self) -> None:
        hw = runtime_paths.detect_hardware_profile()
        cfg = self._get_config() or {}

        arch_str = "Apple Silicon ARM64" if hw.arch == "arm64" else "Intel x86_64"
        self._refs["hw_arch_val"].setStringValue_(arch_str)
        p_arch = self._refs["hw_arch_pill"]
        self._set_pill_right_aligned(
            p_arch,
            "ARM64" if hw.arch == "arm64" else "x86_64",
            "indigo",
            p_arch.superview().bounds().size.width - 12.0,
            11.0,
        )

        self._refs["hw_ram_val"].setStringValue_(f"{hw.ram_gb:.1f} GB")
        p_ram = self._refs["hw_ram_pill"]
        rec_tag = "推荐 MLX" if hw.recommended_backend == "mlx" else "推荐 ONNX"
        self._set_pill_right_aligned(
            p_ram, rec_tag, "teal", p_ram.superview().bounds().size.width - 12.0, 11.0
        )

        backend = str(cfg.get("backend", "auto")).lower()
        b_idx = 0 if backend == "auto" else (1 if backend == "mlx" else 2)
        self._refs["model_backend_seg"].setSelectedSegment_(b_idx)

        llm_id = str(cfg.get("post_process_model", MODEL_ID_4B_MLX)).strip()
        sel_idx = 2  # 默认 Qwen3.5-4B
        for idx, (_mkey, _mlabel, repo_id, rel_dir) in enumerate(SELECTABLE_LLM_MODELS):
            if llm_id == repo_id or llm_id == rel_dir or repo_id.split("/")[-1].lower() in llm_id.lower():
                sel_idx = idx
                break
        self._refs["model_tier_pop"].selectItemAtIndex_(sel_idx)

        checks: dict[str, bool] = {
            "mlx_asr": runtime_paths.find_bundled_or_cached_model(
                "mlx/Qwen3-ASR-1.7B-bf16", hf_repo_id="mlx-community/Qwen3-ASR-1.7B-bf16"
            )
            is not None,
            "onnx_gguf": (
                runtime_paths.find_bundled_or_cached_model(
                    "onnx/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
                )
                is not None
                and runtime_paths.find_bundled_or_cached_model(
                    runtime_paths.DEFAULT_GGUF_LLM_MODEL
                )
                is not None
            ),
        }
        for mkey, _mlabel, repo_id, rel_dir in SELECTABLE_LLM_MODELS:
            checks[mkey] = (
                runtime_paths.find_bundled_or_cached_model(rel_dir, hf_repo_id=repo_id)
                is not None
            )

        for mkey, ready in checks.items():
            pill = self._refs[f"model_pill_{mkey}"]
            parent_w = pill.superview().bounds().size.width
            is_active_dl = (mkey == self._active_dl_key)
            is_queued_dl = (mkey in self._downloading_model_keys) and not is_active_dl
            is_failed = (mkey in self._download_failed_keys) and not ready and not (is_active_dl or is_queued_dl)
            if is_active_dl:
                pct, spd, _src = self._download_progress.get(mkey, (0.0, 0.0, ""))
                if spd >= 0.1:
                    badge_txt = f"{pct:.0f}% {spd:.1f}M/s"
                elif pct > 0.0:
                    badge_txt = f"下载 {pct:.0f}%"
                else:
                    badge_txt = "测速选源"
                self._set_pill_right_aligned(pill, badge_txt, "indigo", parent_w - 16.0, pill.frame().origin.y)
            elif is_queued_dl:
                self._set_pill_right_aligned(pill, "排队等待", "indigo", parent_w - 16.0, pill.frame().origin.y)
            elif is_failed:
                self._set_pill_right_aligned(pill, "待重试", "orange", parent_w - 16.0, pill.frame().origin.y)
            else:
                self._set_pill_right_aligned(
                    pill,
                    "已就绪" if ready else "可下载",
                    "green" if ready else "orange",
                    parent_w - 16.0,
                    pill.frame().origin.y,
                )
            dl_btn = self._refs.get(f"btn_dl_{mkey}")
            prog = self._refs.get(f"prog_dl_{mkey}")
            if dl_btn is not None and prog is not None:
                if is_active_dl:
                    dl_btn.setHidden_(True)
                    pct, _spd, _src = self._download_progress.get(mkey, (0.0, 0.0, ""))
                    prog.setIndeterminate_(pct <= 1.0)
                    if pct <= 1.0:
                        prog.startAnimation_(None)
                    else:
                        prog.stopAnimation_(None)
                        prog.setDoubleValue_(min(100.0, max(1.0, pct)))
                    prog.setHidden_(False)
                elif is_queued_dl:
                    dl_btn.setHidden_(True)
                    prog.stopAnimation_(None)
                    prog.setHidden_(True)
                else:
                    prog.stopAnimation_(None)
                    prog.setHidden_(True)
                    dl_btn.setTitle_("继续下载" if is_failed else "一键下载")
                    is_mlx_row = mkey != "onnx_gguf"
                    hide_for_arch = (hw.arch != "arm64" and is_mlx_row)
                    dl_btn.setHidden_(ready or hide_for_arch)

        rec_btn = self._refs.get("btn_dl_recommended")
        if rec_btn is not None:
            missing_base = self._compute_missing_base_keys()
            any_base_downloading = any(k in self._downloading_model_keys for k in missing_base)
            rec_btn.setHidden_(len(missing_base) == 0 or any_base_downloading)
        quick_dl = self._refs.get("status_quick_dl_btn")
        if quick_dl is not None:
            missing_base = self._compute_missing_base_keys()
            quick_dl.setHidden_(len(missing_base) == 0)

    def _refresh_history_table(self) -> None:
        items = list(self._get_history() or [])
        self._hist_adapter.setItems_(items)
        self._refs["hist_table"].reloadData()

    # ---- 外部沙盒状态更新接口（线程安全）----

    def update_sandbox_state(
        self,
        *,
        status_label: str,
        status_style: str = "gray",
        button_title: str = "开始测试录音",
        draft_text: str | None = None,
        final_text: str | None = None,
        corrected: bool = False,
    ) -> None:
        def _do() -> None:
            pill = self._refs["sandbox_pill"]
            pw = pill.setText_style_(status_label, status_style)
            f = pill.frame()
            pill.setFrame_(Foundation.NSMakeRect(f.origin.x, f.origin.y, pw, 20.0))
            self._refs["sandbox_btn"].setTitle_(button_title)
            if draft_text is not None:
                self._refs["sandbox_draft"].setString_(draft_text)
            if final_text is not None:
                self._refs["sandbox_final"].setString_(final_text)
            self._refs["sandbox_corrected_pill"].setHidden_(not corrected)

        if Foundation.NSThread.isMainThread():
            _do()
        else:
            AppHelper.callAfter(_do)

    # ---- 控件事件处理器 ----

    def _handle_sandbox_toggle(self) -> None:
        if self._on_sandbox_toggle is not None:
            self._on_sandbox_toggle()

    def _handle_language_changed(self) -> None:
        idx = int(self._refs["voice_lang_pop"].indexOfSelectedItem())
        if 0 <= idx < len(LANGUAGE_OPTIONS):
            code = LANGUAGE_OPTIONS[idx][0]
            self._update_config({"language": code})

    def _handle_hotkey_changed(self) -> None:
        self._stop_hotkey_capture()
        idx = int(self._refs["voice_hotkey_pop"].indexOfSelectedItem())
        if 0 <= idx < len(HOTKEY_CODES_ORDER):
            self._update_config({"hotkey_keycode": HOTKEY_CODES_ORDER[idx], "hotkey_modifiers": 0})
            self._refresh_voice_controls()

    def _toggle_hotkey_capture(self) -> None:
        if self._capturing_hotkey:
            self._stop_hotkey_capture()
            return
        self._capturing_hotkey = True
        self._pending_capture_mod_kc = None
        if self._on_hotkey_capture_changed is not None:
            self._on_hotkey_capture_changed(True)
        btn = self._refs.get("voice_hotkey_rec_btn")
        if btn is not None:
            btn.setTitle_("请按键(Esc取消)")

        mask = int(AppKit.NSEventMaskKeyDown | AppKit.NSEventMaskFlagsChanged)

        def _monitor_cb(event):
            if not self._capturing_hotkey:
                return event
            ev_type = int(event.type())
            kc = int(event.keyCode())
            raw_flags = int(event.modifierFlags())

            if ev_type == int(AppKit.NSEventTypeKeyDown):
                mods = normalize_hotkey_modifiers(raw_flags)
                if kc == 53 and mods == 0:
                    # Esc 取消录制
                    self._stop_hotkey_capture()
                    return None
                self._finish_hotkey_capture(kc, mods)
                return None

            if ev_type == int(AppKit.NSEventTypeFlagsChanged):
                if kc == 57:
                    # Caps Lock 按下即确定
                    self._finish_hotkey_capture(57, 0)
                    return None
                if kc in MODIFIER_KEYCODES:
                    mod_flag_map = {
                        61: int(Quartz.kCGEventFlagMaskAlternate),
                        58: int(Quartz.kCGEventFlagMaskAlternate),
                        54: int(Quartz.kCGEventFlagMaskCommand),
                        55: int(Quartz.kCGEventFlagMaskCommand),
                        62: int(Quartz.kCGEventFlagMaskControl),
                        59: int(Quartz.kCGEventFlagMaskControl),
                        60: int(Quartz.kCGEventFlagMaskShift),
                        56: int(Quartz.kCGEventFlagMaskShift),
                        63: int(Quartz.kCGEventFlagMaskSecondaryFn),
                    }
                    fmask = mod_flag_map.get(kc, 0)
                    is_down = bool(raw_flags & fmask) if fmask else False
                    if is_down:
                        self._pending_capture_mod_kc = kc
                    elif self._pending_capture_mod_kc == kc:
                        self._finish_hotkey_capture(kc, 0)
                    return None
            return event

        self._hotkey_monitor = AppKit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
            mask, _monitor_cb
        )

    def _finish_hotkey_capture(self, keycode: int, modifiers: int) -> None:
        eff_mods = 0 if int(keycode) in MODIFIER_KEYCODES else normalize_hotkey_modifiers(int(modifiers))
        self._stop_hotkey_capture()
        self._update_config({"hotkey_keycode": int(keycode), "hotkey_modifiers": int(eff_mods)})
        self._refresh_voice_controls()

    def _stop_hotkey_capture(self) -> None:
        if self._hotkey_monitor is not None:
            try:
                AppKit.NSEvent.removeMonitor_(self._hotkey_monitor)
            except Exception:
                pass
            self._hotkey_monitor = None
        was_capturing = self._capturing_hotkey
        self._capturing_hotkey = False
        self._pending_capture_mod_kc = None
        btn = self._refs.get("voice_hotkey_rec_btn")
        if btn is not None:
            btn.setTitle_("录制按键")
        if was_capturing and self._on_hotkey_capture_changed is not None:
            self._on_hotkey_capture_changed(False)

    def _handle_trigger_mode_changed(self) -> None:
        seg = int(self._refs["voice_trigger_seg"].selectedSegment())
        self._update_config({"trigger_mode": "toggle" if seg == 1 else "hold"})

    def _handle_delivery_mode_changed(self) -> None:
        seg = int(self._refs["voice_delivery_seg"].selectedSegment())
        self._update_config({"delivery_mode": "smart_two_phase" if seg == 1 else "after_check"})

    def _handle_bool_config_changed(self, key: str, sender) -> None:
        enabled = sender.state() == AppKit.NSControlStateValueOn
        self._update_config({key: enabled})

    def _handle_launch_agent_changed(self, sender) -> None:
        enabled = sender.state() == AppKit.NSControlStateValueOn
        ok = set_launch_agent_enabled(enabled)
        if not ok:
            sender.setState_(
                AppKit.NSControlStateValueOff if enabled else AppKit.NSControlStateValueOn
            )

    def _handle_add_vocab(self) -> None:
        inp = self._refs["vocab_input"]
        term = str(inp.stringValue() or "").strip()
        if not term:
            return
        if add_vocab_term(runtime_paths.get_vocab_path(), term):
            inp.setStringValue_("")
            self._refresh_vocab_table()
            self._refresh_status_and_permissions()
            if self._on_vocab_changed:
                self._on_vocab_changed()

    def _handle_delete_vocab(self) -> None:
        table = self._refs["vocab_table"]
        row = int(table.selectedRow())
        term = self._vocab_adapter.itemAt_(row)
        if term and remove_vocab_term(runtime_paths.get_vocab_path(), term):
            self._refresh_vocab_table()
            self._refresh_status_and_permissions()
            if self._on_vocab_changed:
                self._on_vocab_changed()

    def _handle_add_correction(self) -> None:
        w_inp = self._refs["corr_wrong_input"]
        c_inp = self._refs["corr_right_input"]
        w = str(w_inp.stringValue() or "").strip()
        c = str(c_inp.stringValue() or "").strip()
        if not w or not c or w == c:
            return
        if add_correction_rule(runtime_paths.get_corrections_path(), w, c):
            w_inp.setStringValue_("")
            c_inp.setStringValue_("")
            self._refresh_corrections_table()
            if self._on_vocab_changed:
                self._on_vocab_changed()

    def _handle_delete_correction(self) -> None:
        table = self._refs["corr_table"]
        row = int(table.selectedRow())
        pair = self._corr_adapter.itemAt_(row)
        if pair and remove_correction_rule(runtime_paths.get_corrections_path(), pair[0]):
            self._refresh_corrections_table()
            if self._on_vocab_changed:
                self._on_vocab_changed()

    def _handle_backend_changed(self) -> None:
        seg = int(self._refs["model_backend_seg"].selectedSegment())
        val = "auto" if seg == 0 else ("mlx" if seg == 1 else "onnx_gguf")
        self._update_config({"backend": val})
        self._refresh_status_and_permissions()

    def _handle_model_tier_changed(self) -> None:
        idx = int(self._refs["model_tier_pop"].indexOfSelectedItem())
        if not (0 <= idx < len(SELECTABLE_LLM_MODELS)):
            return
        mkey, _mlabel, repo_id, rel_dir = SELECTABLE_LLM_MODELS[idx]
        is_ready = (
            runtime_paths.find_bundled_or_cached_model(rel_dir, hf_repo_id=repo_id)
            is not None
        )
        self._update_config({"post_process_model": repo_id})
        if not is_ready and runtime_paths.get_cpu_arch() == "arm64":
            self._start_download_by_key(mkey, auto_switch_repo=repo_id)
        else:
            self._refresh_models_tab()
            if self._on_models_downloaded is not None:
                self._on_models_downloaded()

    def _compute_missing_base_keys(self) -> list[str]:
        """计算当前芯片后端尚缺的必需离线基础模型键值（ARM64: mlx_asr + 当前纠错模型；Intel: onnx_gguf）。"""
        cfg = self._get_config() or {}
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
                llm_spec = str(cfg.get("post_process_model") or MODEL_ID_4B_MLX).strip()
                matched_key = "mlx_4b"
                matched_repo = MODEL_ID_4B_MLX
                matched_rel = runtime_paths.DEFAULT_MLX_LLM_REL_DIR
                for item_key, _lbl, repo_id, rel_dir in SELECTABLE_LLM_MODELS:
                    if llm_spec == repo_id or llm_spec == rel_dir or repo_id.split("/")[-1].lower() in llm_spec.lower():
                        matched_key, matched_repo, matched_rel = item_key, repo_id, rel_dir
                        break
                if runtime_paths.find_bundled_or_cached_model(matched_rel, hf_repo_id=matched_repo) is None:
                    missing.append(matched_key)
        else:
            has_onnx = (
                runtime_paths.find_bundled_or_cached_model(
                    "onnx/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
                )
                is not None
            )
            has_gguf = (
                not bool(cfg.get("post_process_enabled", True))
                or runtime_paths.find_bundled_or_cached_model(runtime_paths.DEFAULT_GGUF_LLM_MODEL)
                is not None
            )
            if not (has_onnx and has_gguf):
                missing.append("onnx_gguf")
        return missing

    def _handle_download_recommended(self) -> None:
        missing = self._compute_missing_base_keys()
        if missing:
            self.ensure_models_downloading(missing)
        else:
            self._refresh_models_tab()

    def ensure_models_downloading(self, keys: list[str]) -> None:
        """将一组离线模型加入统一顺序下载队列（国内外双源并发竞速 + HTTP 206 断点续传），完成后立即热加载。"""
        added = False
        with self._dl_lock:
            for k in keys:
                if not k or k in self._downloading_model_keys:
                    continue
                self._downloading_model_keys.add(k)
                self._download_failed_keys.discard(k)
                self._dl_queue.append(k)
                added = True
            should_spawn = not self._dl_worker_running and bool(self._dl_queue)
            if should_spawn:
                self._dl_worker_running = True

        if added:
            if Foundation.NSThread.isMainThread():
                self._refresh_models_tab()
            else:
                AppHelper.callAfter(self._refresh_models_tab)

        if not should_spawn:
            return

        def _queue_worker() -> None:
            from model_downloader import download_model_by_key

            while True:
                with self._dl_lock:
                    if not self._dl_queue:
                        self._active_dl_key = None
                        self._dl_worker_running = False
                        break
                    cur_key = self._dl_queue.pop(0)
                    self._active_dl_key = cur_key
                    self._download_progress[cur_key] = (0.5, 0.0, "测速选源")
                    switch_repo = self._pending_switch_repo.pop(cur_key, None)

                AppHelper.callAfter(self._refresh_models_tab)
                ok = False
                try:
                    def _on_prog(pct: float, spd: float, src: str, _fn: str, _k: str = cur_key) -> None:
                        self._download_progress[_k] = (pct, spd, src)
                        AppHelper.callAfter(self._refresh_models_tab)

                    print(f"⬇️  开始下载离线模型 [{cur_key}] (国内外多源自动测速竞速 + 断点续传) ...", flush=True)
                    dst = download_model_by_key(cur_key, on_progress=_on_prog)
                    print(f"✅ 离线模型 [{cur_key}] 下载并完整性校验完成: {dst}", flush=True)
                    ok = True
                except Exception as e:
                    print(f"❌ 下载离线模型 [{cur_key}] 失败: {e}", flush=True)
                    with self._dl_lock:
                        self._download_failed_keys.add(cur_key)
                finally:
                    with self._dl_lock:
                        self._downloading_model_keys.discard(cur_key)
                        self._download_progress.pop(cur_key, None)
                        if self._active_dl_key == cur_key:
                            self._active_dl_key = None

                    def _on_item_done(_ok: bool = ok, _repo: str | None = switch_repo) -> None:
                        if _ok and _repo:
                            self._update_config({"post_process_model": _repo})
                        self._refresh_models_tab()
                        if _ok and self._on_models_downloaded is not None:
                            self._on_models_downloaded()

                    AppHelper.callAfter(_on_item_done)

        threading.Thread(target=_queue_worker, name="xsser-dl-queue", daemon=True).start()

    def _start_download_by_key(self, mkey: str, auto_switch_repo: str | None = None) -> None:
        target_llm_repo: str | None = auto_switch_repo
        if target_llm_repo is None:
            for item_key, _lbl, repo_id, _rel in SELECTABLE_LLM_MODELS:
                if item_key == mkey:
                    target_llm_repo = repo_id
                    break

        keys_to_queue: list[str] = []
        # 新电脑首次安装点击任意一档 MLX 纠错模型"一键下载"时，若底层语音主模型尚未就绪则自动联动一并下载
        if (
            mkey != "mlx_asr"
            and mkey != "onnx_gguf"
            and runtime_paths.get_cpu_arch() == "arm64"
            and runtime_paths.find_bundled_or_cached_model(
                "mlx/Qwen3-ASR-1.7B-bf16", hf_repo_id="mlx-community/Qwen3-ASR-1.7B-bf16"
            )
            is None
        ):
            keys_to_queue.append("mlx_asr")
        keys_to_queue.append(mkey)

        if target_llm_repo:
            with self._dl_lock:
                self._pending_switch_repo[mkey] = target_llm_repo
        self.ensure_models_downloading(keys_to_queue)

    def _handle_copy_history_row(self) -> None:
        table = self._refs["hist_table"]
        row = int(table.selectedRow())
        item = self._hist_adapter.itemAt_(row)
        if not item:
            return
        txt = str(item.get("text") or "").strip()
        if not txt:
            return
        if self._copy_text is not None:
            self._copy_text(txt)
        pill = self._refs["hist_copied_pill"]
        pill.setHidden_(False)
        AppHelper.callLater(1.6, lambda: pill.setHidden_(True))

    def _handle_clear_history(self) -> None:
        if self._clear_history is not None:
            self._clear_history()
        self._refresh_history_table()
        self._refresh_status_and_permissions()
